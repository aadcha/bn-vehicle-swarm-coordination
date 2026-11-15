"""Real-time interactive God-Mode 3D WebGL2 & live SUMO/DBN sandbox server.

Exposes :class:`LiveGodModeServer` and :func:`run_live_server` using purely Python's
standard library (`asyncio` TCP streams + RFC-6455 WebSocket framing + `threading`),
connected directly to the live closed-loop :class:`~swarm.env.sumo_adapter.SumoSimulationAdapter`,
:class:`~swarm.env.belief.CityBeliefTracker`, and :func:`~swarm.control.build_policy_controller`.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import queue
import signal
import struct
import threading
import time
from typing import Any
import webbrowser

import torch

from ..config import (
    ControlConfig,
    DBNConfig,
    ScenarioConfig,
    load_scenario_config,
    validate_sumo_backend,
)
from ..contracts import (
    JUNCTION_CONTROL_MODES,
    NEURAL_POLICY_NAMES,
    POLICY_NAMES,
    RoadTopology,
    SCHEMA_VERSION,
    TRAFFIC_REGIMES,
)
from ..control import build_policy_controller
from ..dbn.calibration import TemperatureScales
from ..dbn.features import FeatureNormalizer
from ..dbn.transformer import STGraphTransformerDBN
from ..dbn.updater import DBNCheckpointBundle, NeuralDBNUpdater, load_dbn_checkpoint
from ..env.belief import CityBeliefTracker
from ..env.network_builder import default_scenario_configs
from ..env.sumo_adapter import SumoSimulationAdapter
from ..logging_utils import (
    CheckpointIntegrityError,
    ConfigValidationError,
    SimulationLifecycleError,
    get_logger,
)
from .plots_2d import POLICY_LABELS, SCENARIO_LABELS
from .scene_builder import export_scene_3d
from .trace_recorder import EpisodeTraceRecorder

_LOG = get_logger("viz.live_server")
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_VIZ_DIR = Path(__file__).resolve().parent
_TEMPLATE_HTML_PATH = _VIZ_DIR / "templates" / "godmode_live.html"
_ENGINE_JS_PATH = _VIZ_DIR / "assets" / "city_engine_webgl2.js"
_GODMODE_JS_PATH = _VIZ_DIR / "assets" / "godmode_live.js"

_PREFERRED_SCENARIO_ORDER: tuple[str, ...] = (
    "palo_alto_mixed_events",
    "palo_alto_unregulated_weave",
    "palo_alto_pure_av_peds",
    "osm_palo_alto_rush",
    "sf_fidi_mixed_canyon_events",
    "sf_fidi_unregulated_weave",
    "cambridge_harvard_mixed_rain",
    "cambridge_harvard_unregulated_peds",
    "manhattan_village_mixed_rush",
    "manhattan_village_unregulated_weave",
    "grid4x4_incident",
    "grid3x3_unregulated_weave",
    "grid3x3_rush_asymmetric",
    "grid3x3_noisy_dropout",
    "grid3x3_nominal",
)

_PREFERRED_POLICY_ORDER: tuple[str, ...] = (
    "neural_dbn",
    "max_pressure_signal",
    "actuated_signal",
    "fixed_signal",
    "fcfs_reservation",
    "unregulated_unsignalized",
    "online_bic_dbn",
    "heuristic_radius_dbn",
    "independent_belief",
    "no_temporal_prior",
    "static_cpd",
    "fixed_route",
)


_UI_SCENARIO_LABELS: dict[str, str] = {
    "palo_alto_mixed_events": "Palo Alto · Mixed + Events",
    "palo_alto_unregulated_weave": "Palo Alto · Signal-Free Weave",
    "palo_alto_pure_av_peds": "Palo Alto · 100% AV + Peds",
    "osm_palo_alto_rush": "Palo Alto · 100% AV Rush",
    "sf_fidi_mixed_canyon_events": "SF FiDi · Urban Canyon Mixed",
    "sf_fidi_unregulated_weave": "SF FiDi · Signal-Free Weave",
    "cambridge_harvard_mixed_rain": "Cambridge Harvard Sq · Wet Rain",
    "cambridge_harvard_unregulated_peds": "Cambridge · Signal-Free + Peds",
    "manhattan_village_mixed_rush": "Manhattan Village · Mixed Rush",
    "manhattan_village_unregulated_weave": "Manhattan · Signal-Free Weave",
    "grid4x4_incident": "4x4 Urban Grid · Incident",
    "grid3x3_unregulated_weave": "3x3 Urban Grid · Signal-Free Weave",
    "grid3x3_rush_asymmetric": "3x3 Urban Grid · Rush Wave",
    "grid3x3_noisy_dropout": "3x3 Urban Grid · V2X Dropout",
    "grid3x3_nominal": "3x3 Urban Grid · Nominal",
}


def _humanize_scenario_id(scenario_id: str) -> str:
    if scenario_id in _UI_SCENARIO_LABELS:
        return _UI_SCENARIO_LABELS[scenario_id]
    if scenario_id in SCENARIO_LABELS:
        return SCENARIO_LABELS[scenario_id].split("\n", 1)[0]
    tokens = scenario_id.replace("_", " ").split()
    acro = {"sf": "SF", "fidi": "FiDi", "av": "AV", "osm": "OSM", "v2x": "V2X"}
    return " ".join(acro.get(t.lower(), t.capitalize()) for t in tokens)


def _humanize_policy_name(policy_name: str) -> str:
    if policy_name in POLICY_LABELS:
        return POLICY_LABELS[policy_name]
    return policy_name.replace("_", " ").title()


def _discover_available_scenarios(repo_root: Path) -> dict[str, ScenarioConfig]:
    """Discover existing runnable ScenarioConfig presets under ``configs/scenarios`` + defaults."""
    found: dict[str, ScenarioConfig] = {}
    scen_dir = repo_root / "configs" / "scenarios"
    if scen_dir.is_dir():
        for json_path in sorted(scen_dir.glob("*.json")):
            cfg = load_scenario_config(json_path, must_exist_network_files=False)
            net_path = Path(cfg.net_xml_path)
            if not net_path.is_absolute():
                net_path = repo_root / net_path
            if net_path.is_file():
                found[cfg.scenario_id] = cfg

    for sid, cfg in default_scenario_configs().items():
        if sid in found:
            continue
        net_path = Path(cfg.net_xml_path)
        if not net_path.is_absolute():
            net_path = repo_root / net_path
        if net_path.is_file():
            found[sid] = cfg
    return found


def _resolve_initial_scenario(
    scenario: str | Path | ScenarioConfig,
    *,
    repo_root: Path,
    sumo_backend: str,
    catalog: dict[str, ScenarioConfig],
) -> ScenarioConfig:
    if isinstance(scenario, ScenarioConfig):
        cfg = scenario
    else:
        cand = Path(scenario)
        if not cand.is_absolute() and not cand.is_file():
            rel_cand = repo_root / cand
            if rel_cand.is_file():
                cand = rel_cand
        if cand.is_file():
            cfg = load_scenario_config(cand, must_exist_network_files=True)
        else:
            key = str(scenario)
            if key in catalog:
                cfg = catalog[key]
            else:
                scen_json = repo_root / "configs" / "scenarios" / f"{key}.json"
                if scen_json.is_file():
                    cfg = load_scenario_config(scen_json, must_exist_network_files=True)
                else:
                    raise ConfigValidationError(
                        f"Unknown live scenario {key!r}; available scenarios: {sorted(catalog)}.",
                        context={"scenario": key, "available": sorted(catalog)},
                    )
    cfg = replace(cfg, sumo_backend=sumo_backend)  # type: ignore[arg-type]
    catalog[cfg.scenario_id] = cfg
    return cfg


def _resolve_dbn_bundle(
    checkpoint_path: str | Path | None,
    *,
    repo_root: Path,
) -> tuple[DBNCheckpointBundle, str]:
    """Load an explicit or discovered v0.3 DBN checkpoint, or build a clean sandbox bundle."""
    if checkpoint_path is not None:
        ckpt_p = Path(checkpoint_path).expanduser()
        if ckpt_p.is_dir() and (ckpt_p / "neural_dbn.pt").is_file():
            ckpt_p = ckpt_p / "neural_dbn.pt"
        bundle = load_dbn_checkpoint(ckpt_p, require_calibrated=False, device="cpu")
        status = "calibrated" if bundle.temperatures.calibrated else "uncalibrated"
        return bundle, status

    models_dir = repo_root / "models"
    if models_dir.is_dir():
        for pt_file in sorted(models_dir.rglob("*.pt")):
            if not pt_file.is_file() or pt_file.stat().st_size == 0:
                continue
            sidecar = pt_file.with_name(f"{pt_file.name}.sha256.json")
            if sidecar.is_file():
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(meta, Mapping) and meta.get("schema_version") != SCHEMA_VERSION:
                    continue
            raw_obj = torch.load(pt_file, map_location="cpu", weights_only=True)
            if isinstance(raw_obj, Mapping) and raw_obj.get("schema_version") == SCHEMA_VERSION:
                bundle = load_dbn_checkpoint(pt_file, require_calibrated=False, device="cpu")
                status = "calibrated" if bundle.temperatures.calibrated else "uncalibrated"
                return bundle, status

    torch.manual_seed(2026)
    sandbox_model = STGraphTransformerDBN(preset="sota_local")
    sandbox_model.eval()
    sandbox_bundle = DBNCheckpointBundle(
        model=sandbox_model,
        normalizer=FeatureNormalizer.identity(),
        temperatures=TemperatureScales(calibrated=True),
        checkpoint_sha256="sandbox_init",
        model_metadata=sandbox_model.metadata_dict(),
        training_metadata={"mode": "sandbox_init"},
    )
    return sandbox_bundle, "sandbox_init"


def _encode_ws_frame(opcode: int, payload: bytes) -> bytes:
    """Encode an unmasked server-to-client RFC-6455 WebSocket frame."""
    b0 = 0x80 | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        return bytes((b0, length)) + payload
    if length < 65536:
        return struct.pack("!BBH", b0, 126, length) + payload
    return struct.pack("!BBQ", b0, 127, length) + payload


def _encode_ws_text(text: str) -> bytes:
    return _encode_ws_frame(0x1, text.encode("utf-8"))


async def _read_exact_or_none(reader: asyncio.StreamReader, num_bytes: int) -> bytes | None:
    """Read exact ``num_bytes`` from ``reader``, returning ``None`` cleanly on EOF."""
    if num_bytes == 0:
        return b""
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = await reader.read(num_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


async def _read_ws_message(
    reader: asyncio.StreamReader,
    out_queue: asyncio.Queue[bytes | None],
) -> str | None:
    """Read one RFC-6455 client message, responding to PINGs and returning ``None`` on CLOSE/EOF."""
    fragments: list[bytes] = []
    msg_opcode: int | None = None

    while True:
        hdr = await _read_exact_or_none(reader, 2)
        if hdr is None:
            return None
        b0, b1 = hdr[0], hdr[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F

        if length == 126:
            ext = await _read_exact_or_none(reader, 2)
            if ext is None:
                return None
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            ext = await _read_exact_or_none(reader, 8)
            if ext is None:
                return None
            length = struct.unpack("!Q", ext)[0]

        if length > 4 * 1024 * 1024:
            return None

        mask_key = b""
        if masked:
            mk = await _read_exact_or_none(reader, 4)
            if mk is None:
                return None
            mask_key = mk

        raw_payload = await _read_exact_or_none(reader, length)
        if raw_payload is None:
            return None

        if masked and raw_payload:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(raw_payload))
        else:
            payload = raw_payload

        if opcode == 0x8:  # CLOSE
            if not out_queue.full():
                out_queue.put_nowait(_encode_ws_frame(0x8, b""))
            return None
        if opcode == 0x9:  # PING -> PONG
            if not out_queue.full():
                out_queue.put_nowait(_encode_ws_frame(0xA, payload[:125]))
            continue
        if opcode == 0xA:  # PONG
            continue

        if opcode in (0x1, 0x2):
            msg_opcode = opcode
            fragments = [payload]
        elif opcode == 0x0 and msg_opcode is not None:
            fragments.append(payload)
        else:
            return None

        if fin:
            joined = b"".join(fragments)
            if msg_opcode == 0x1:
                return joined.decode("utf-8", errors="replace")
            fragments.clear()
            msg_opcode = None


def _is_valid_json_object(text: str) -> bool:
    s = text.strip()
    return len(s) >= 2 and s[0] == "{" and s[-1] == "}"


class _SimEngineWorker:
    """Single-thread live closed-loop SUMO + DBN simulation engine & God-Mode mutator."""

    def __init__(
        self,
        *,
        initial_scenario: ScenarioConfig,
        scenario_catalog: dict[str, ScenarioConfig],
        policy_name: str,
        dbn_bundle: DBNCheckpointBundle,
        checkpoint_status: str,
        sumo_backend: str,
        seed: int,
        repo_root: Path,
        initial_paused: bool,
        initial_speed: float,
        broadcast_fn: Any,
    ) -> None:
        self._scenario_cfg = initial_scenario
        self._scenario_catalog = scenario_catalog
        self._policy_name = policy_name
        self._dbn_bundle = dbn_bundle
        self._checkpoint_status = checkpoint_status
        self._sumo_backend = sumo_backend
        self._seed = seed
        self._repo_root = repo_root
        self._paused = bool(initial_paused)
        self._speed = max(0.25, min(8.0, float(initial_speed)))
        self._broadcast = broadcast_fn

        self._cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None
        self._steps_streamed = 0

        self._scene_cache: dict[str, dict[str, Any]] = {}
        self._current_scene: dict[str, Any] = {}
        self._pax_rel_by_lane_id: dict[str, tuple[str, int]] = {}
        self._lane_id_by_edge_rel: dict[tuple[str, int], str] = {}
        self._valid_edges: set[str] = set()

        self._adapter: SumoSimulationAdapter | None = None
        self._belief_tracker: CityBeliefTracker | None = None
        self._controller: Any = None
        self._recorder: EpisodeTraceRecorder | None = None
        self._episode_step_idx: int = 0
        self._pending_action: Any = None

        self._last_obs: Any = None
        self._last_gt: Any = None
        self._latest_frame: dict[str, Any] | None = None
        self._latest_telemetry: dict[str, Any] = {}
        self._snapshot_lock = threading.Lock()
        self._cached_scene_init_json: str = ""

        # Live runtime state mirrored for instant HUD state_sync
        self._signal_free = False
        self._regime = initial_scenario.traffic_regime
        self._av_share = float(initial_scenario.av_share)
        self._ped_rate = float(initial_scenario.pedestrian_rate_per_min)
        self._jaywalk_prob = float(initial_scenario.jaywalk_prob)
        self._grip_mu = 0.85
        self._wireless_dropout = False
        self._active_roadblock_lanes: dict[str, tuple[str, int]] = {}
        self._active_curb_expiries: dict[str, float] = {}
        self._status_text = "Ready"

        # Rolling episode telemetry accumulators
        self._arrival_timestamps: deque[tuple[float, int]] = deque()
        self._cum_arrivals = 0
        self._cum_collisions = 0
        self._cum_junc_traversals = 0
        self._cum_weave_nonstop = 0

    @property
    def steps_streamed(self) -> int:
        return self._steps_streamed

    def enqueue_command(self, cmd: dict[str, Any]) -> None:
        self._cmd_queue.put(cmd)

    def get_scene_init_json(self) -> str:
        with self._snapshot_lock:
            return self._cached_scene_init_json

    def get_health_dict(self) -> dict[str, Any]:
        with self._snapshot_lock:
            return {
                "ok": self._startup_error is None and not self._stop_event.is_set(),
                "scenario_id": self._scenario_cfg.scenario_id,
                "policy_name": self._policy_name,
                "steps_streamed": self._steps_streamed,
                "paused": self._paused,
                "speed": self._speed,
            }

    def request_stop(self) -> None:
        self._stop_event.set()

    def wait_until_ready(self, timeout_s: float = 45.0) -> None:
        if not self._ready_event.wait(timeout=timeout_s):
            raise SimulationLifecycleError(
                f"LiveGodModeServer timed out waiting {timeout_s}s for SUMO startup.",
                context={"scenario_id": self._scenario_cfg.scenario_id},
            )
        if self._startup_error is not None:
            raise self._startup_error

    def _build_controller(self, policy_name: str, topology: RoadTopology, scenario_cfg: ScenarioConfig) -> Any:
        dbn_cfg = DBNConfig(model_preset=self._dbn_bundle.model.preset_name, require_calibrated=False)
        ctrl_cfg = ControlConfig()
        dbn_updater = None
        if policy_name in NEURAL_POLICY_NAMES:
            dbn_updater = NeuralDBNUpdater(
                model=self._dbn_bundle.model,
                normalizer=self._dbn_bundle.normalizer,
                temperatures=self._dbn_bundle.temperatures,
                dbn_cfg=dbn_cfg,
                policy_name=policy_name,
            )
        return build_policy_controller(
            policy_name=policy_name,
            topology=topology,
            control_config=ctrl_cfg,
            observation_config=scenario_cfg.observation,
            dbn_config=dbn_cfg,
            belief_tracker=self._belief_tracker,
            dbn_updater=dbn_updater,
            seed=self._seed,
        )

    def _index_scene_lanes(self, scene: dict[str, Any]) -> None:
        self._pax_rel_by_lane_id.clear()
        self._lane_id_by_edge_rel.clear()
        self._valid_edges.clear()

        edges_By_id: dict[str, list[tuple[int, str]]] = {}
        for ln in scene.get("lanes", ()):
            lid = str(ln.get("lane_id") or ln.get("id") or "")
            eid = str(ln.get("edge_id", ""))
            raw_idx = int(ln.get("lane_index", ln.get("index", 0)))
            if lid and eid:
                edges_By_id.setdefault(eid, []).append((raw_idx, lid))
                self._valid_edges.add(eid)

        for eid, pairs in edges_By_id.items():
            pairs.sort(key=lambda item: item[0])
            for pax_rel_idx, (_raw_idx, lid) in enumerate(pairs):
                self._pax_rel_by_lane_id[lid] = (eid, pax_rel_idx)
                self._lane_id_by_edge_rel[(eid, pax_rel_idx)] = lid

    def _active_closed_lane_ids(self, sim_time: float) -> list[str]:
        expired = [lid for lid, exp_t in self._active_curb_expiries.items() if sim_time >= exp_t]
        for lid in expired:
            self._active_curb_expiries.pop(lid, None)
        merged = set(self._active_roadblock_lanes.keys()) | set(self._active_curb_expiries.keys())
        return sorted(merged)

    def _load_and_reset_scenario(self, scenario_cfg: ScenarioConfig, *, status_msg: str) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None

        self._scenario_cfg = scenario_cfg
        adapter = SumoSimulationAdapter(
            scenario=scenario_cfg,
            policy_name=self._policy_name,
            seed=self._seed,
            repo_root=self._repo_root,
        )
        self._adapter = adapter

        net_id = adapter.topology.network_id
        cache_key = f"{net_id}:{scenario_cfg.junction_control_mode}"
        if cache_key not in self._scene_cache:
            self._scene_cache[cache_key] = export_scene_3d(adapter.topology)
        self._current_scene = self._scene_cache[cache_key]
        self._index_scene_lanes(self._current_scene)

        self._belief_tracker = CityBeliefTracker(
            topology=adapter.topology,
            observation_config=scenario_cfg.observation,
        )
        self._controller = self._build_controller(self._policy_name, adapter.topology, scenario_cfg)

        self._recorder = EpisodeTraceRecorder(
            scenario_id=scenario_cfg.scenario_id,
            policy_name=self._policy_name,
            seed=self._seed,
            topology=adapter.topology,
        )

        self._active_roadblock_lanes.clear()
        self._active_curb_expiries.clear()
        self._arrival_timestamps.clear()
        self._episode_step_idx = 0
        self._pending_action = None
        self._cum_arrivals = 0
        self._cum_collisions = 0
        self._cum_junc_traversals = 0
        self._cum_weave_nonstop = 0

        self._signal_free = (
            scenario_cfg.junction_control_mode == "unregulated"
            or self._policy_name == "unregulated_unsignalized"
        )
        self._regime = scenario_cfg.traffic_regime
        self._av_share = float(scenario_cfg.av_share)
        self._ped_rate = float(scenario_cfg.pedestrian_rate_per_min)
        self._jaywalk_prob = float(scenario_cfg.jaywalk_prob)
        self._wireless_dropout = False
        self._status_text = status_msg

        obs_batch, gt_rec = adapter.reset(seed=self._seed)
        if self._signal_free and scenario_cfg.junction_control_mode != "unregulated":
            adapter.set_junction_control_mode("unregulated")

        self._last_obs = obs_batch
        self._last_gt = gt_rec
        self._grip_mu = float(gt_rec.grip_mu)

        self._pending_action = self._controller.act(obs_batch)
        self._record_and_cache_step(obs_batch, gt_rec, self._pending_action)
        self._refresh_scene_init_cache()

    def _record_and_cache_step(self, obs_batch: Any, gt_rec: Any, action: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self._recorder is not None
        assert self._controller is not None

        sim_t = float(obs_batch.sim_time)
        n_arr = len(obs_batch.arrived_veh_ids)
        if n_arr > 0:
            self._cum_arrivals += n_arr
            self._arrival_timestamps.append((sim_t, n_arr))
        while self._arrival_timestamps and sim_t - self._arrival_timestamps[0][0] > 90.0:
            self._arrival_timestamps.popleft()

        self._cum_collisions += int(gt_rec.collisions)
        self._cum_junc_traversals += int(gt_rec.junction_traversals_total)
        self._cum_weave_nonstop += int(gt_rec.weaving_traversals_nonstop)
        self._grip_mu = float(gt_rec.grip_mu)

        closed_ids = self._active_closed_lane_ids(sim_t)
        belief = self._controller.last_belief_state
        dbn_snap = self._controller.last_dbn_snapshot

        self._recorder.record_step(
            gt_record=gt_rec,
            belief=belief,
            dbn_snapshot=dbn_snap,
            action=action,
            tls_states=obs_batch.tls_states,
            closed_lanes=closed_ids,
            grip_mu=self._grip_mu,
            signal_free=self._signal_free,
        )
        frame = self._recorder._frames[-1]
        if len(self._recorder._frames) > 4:
            del self._recorder._frames[:-2]

        raw_vehs = gt_rec.raw_vehicles
        n_veh = len(raw_vehs)
        av_cnt = sum(1 for rv in raw_vehs if rv.is_autonomous)
        hum_cnt = max(0, n_veh - av_cnt)
        ped_cnt = len(gt_rec.raw_pedestrians)
        mean_delay = sum(float(rv.time_loss) for rv in raw_vehs) / n_veh if n_veh > 0 else 0.0

        win_arrivals = sum(cnt for _ts, cnt in self._arrival_timestamps)
        win_span = min(90.0, max(5.0, sim_t))
        if win_arrivals > 0:
            tput_hr = (win_arrivals * 3600.0) / win_span
        elif self._cum_arrivals > 0:
            tput_hr = (self._cum_arrivals * 3600.0) / max(5.0, sim_t)
        else:
            moving_cnt = sum(1 for rv in raw_vehs if rv.speed >= 1.5)
            tput_hr = moving_cnt * 18.0

        weave_pct: float | None = None
        if self._cum_junc_traversals > 0:
            weave_pct = round((self._cum_weave_nonstop * 100.0) / self._cum_junc_traversals, 1)
        elif dbn_snap is not None and dbn_snap.conflict_clearance_probs:
            vals = list(dbn_snap.conflict_clearance_probs.values())
            weave_pct = round((sum(vals) / len(vals)) * 100.0, 1)

        telemetry = {
            "sim_time": round(sim_t, 3),
            "step_idx": int(self._episode_step_idx),
            "av_count": av_cnt,
            "human_count": hum_cnt,
            "ped_count": ped_cnt,
            "throughput_veh_per_hr": round(tput_hr, 1),
            "mean_delay_s": round(mean_delay, 2),
            "weaving_clearance_pct": weave_pct,
            "total_collisions": self._cum_collisions,
            "grip_mu": round(self._grip_mu, 3),
            "signal_free": self._signal_free,
        }
        self._latest_frame = frame
        self._latest_telemetry = telemetry
        return frame, telemetry

    def _build_state_dict(self) -> dict[str, Any]:
        sim_t = float(self._last_obs.sim_time) if self._last_obs is not None else 0.0
        return {
            "scenario_id": self._scenario_cfg.scenario_id,
            "network_id": self._scenario_cfg.network_id,
            "policy_name": self._policy_name,
            "seed": self._seed,
            "step_dt": float(self._scenario_cfg.step_length_s),
            "paused": self._paused,
            "speed": self._speed,
            "signal_free": self._signal_free,
            "regime": self._regime,
            "av_share": round(self._av_share, 3),
            "ped_rate_per_min": round(self._ped_rate, 1),
            "jaywalk_prob": round(self._jaywalk_prob, 3),
            "grip_mu": round(self._grip_mu, 3),
            "wireless_dropout": self._wireless_dropout,
            "closed_lanes": self._active_closed_lane_ids(sim_t),
            "checkpoint_status": self._checkpoint_status,
            "status_text": self._status_text,
        }

    def _ordered_scenario_options(self) -> list[dict[str, str]]:
        ordered_ids: list[str] = []
        for sid in _PREFERRED_SCENARIO_ORDER:
            if sid in self._scenario_catalog:
                ordered_ids.append(sid)
        for sid in sorted(self._scenario_catalog):
            if sid not in ordered_ids:
                ordered_ids.append(sid)
        return [{"id": sid, "label": _humanize_scenario_id(sid)} for sid in ordered_ids]

    def _ordered_policy_options(self) -> list[dict[str, str]]:
        ordered_ids: list[str] = []
        for pid in _PREFERRED_POLICY_ORDER:
            if pid in POLICY_NAMES:
                ordered_ids.append(pid)
        for pid in sorted(POLICY_NAMES):
            if pid not in ordered_ids:
                ordered_ids.append(pid)
        return [{"id": pid, "label": _humanize_policy_name(pid)} for pid in ordered_ids]

    def _refresh_scene_init_cache(self) -> str:
        payload = {
            "type": "scene_init",
            "scene": self._current_scene,
            "state": self._build_state_dict(),
            "available_scenarios": self._ordered_scenario_options(),
            "available_policies": self._ordered_policy_options(),
            "initial_frame": self._latest_frame,
            "telemetry": self._latest_telemetry,
        }
        encoded = json.dumps(payload, separators=(",", ":"))
        with self._snapshot_lock:
            self._cached_scene_init_json = encoded
        return encoded

    def _broadcast_state_sync(self) -> None:
        self._refresh_scene_init_cache()
        msg = json.dumps(
            {
                "type": "state_sync",
                "state": self._build_state_dict(),
                "telemetry": self._latest_telemetry,
            },
            separators=(",", ":"),
        )
        self._broadcast(msg)

    def _broadcast_error(self, message: str) -> None:
        self._broadcast(json.dumps({"type": "error", "message": message}, separators=(",", ":")))

    def _step_simulation_once(self) -> None:
        assert self._adapter is not None
        assert self._controller is not None
        assert self._belief_tracker is not None

        # Seamlessly restart episode if total_steps horizon is reached during a long sandbox session
        if self._episode_step_idx >= int(self._scenario_cfg.total_steps):
            self._load_and_reset_scenario(
                self._scenario_cfg,
                status_msg=f"Episode horizon reached; restarted {self._scenario_cfg.scenario_id}",
            )
            self._broadcast(self.get_scene_init_json())
            return

        action = self._pending_action if self._pending_action is not None else self._controller.act(self._last_obs)
        obs_batch, gt_rec = self._adapter.step(action)
        self._episode_step_idx += 1
        self._last_obs = obs_batch
        self._last_gt = gt_rec

        self._pending_action = self._controller.act(obs_batch)
        frame, telemetry = self._record_and_cache_step(obs_batch, gt_rec, self._pending_action)
        self._steps_streamed += 1
        self._refresh_scene_init_cache()

        step_msg = json.dumps(
            {
                "type": "step",
                "frame": frame,
                "telemetry": telemetry,
            },
            separators=(",", ":"),
        )
        self._broadcast(step_msg)

    def _resolve_clicked_lane(self, cmd: Mapping[str, Any]) -> tuple[str, int, str] | None:
        lane_id = str(cmd.get("lane_id", "")).strip()
        if lane_id and lane_id in self._pax_rel_by_lane_id:
            eid, pax_rel = self._pax_rel_by_lane_id[lane_id]
            return eid, pax_rel, lane_id

        edge_id = str(cmd.get("edge_id", "")).strip()
        raw_lidx = cmd.get("lane_index", 0)
        if edge_id in self._valid_edges and isinstance(raw_lidx, int) and not isinstance(raw_lidx, bool):
            cand_lid = f"{edge_id}_{raw_lidx}"
            if cand_lid in self._pax_rel_by_lane_id:
                eid, pax_rel = self._pax_rel_by_lane_id[cand_lid]
                return eid, pax_rel, cand_lid
            if (edge_id, raw_lidx) in self._lane_id_by_edge_rel:
                lid = self._lane_id_by_edge_rel[(edge_id, raw_lidx)]
                return edge_id, raw_lidx, lid
            if (edge_id, 0) in self._lane_id_by_edge_rel:
                return edge_id, 0, self._lane_id_by_edge_rel[(edge_id, 0)]
        return None

    def _handle_command(self, cmd: Mapping[str, Any]) -> None:
        assert self._adapter is not None
        cmd_type = str(cmd.get("type", ""))

        if cmd_type == "set_playback":
            if "paused" in cmd:
                self._paused = bool(cmd["paused"])
            if "speed" in cmd:
                spd = cmd["speed"]
                if isinstance(spd, (int, float)) and not isinstance(spd, bool) and math.isfinite(float(spd)):
                    self._speed = max(0.25, min(8.0, float(spd)))
            self._status_text = "Simulation paused" if self._paused else f"Running at {self._speed:g}x"
            self._broadcast_state_sync()
            return

        if cmd_type == "step_once":
            self._paused = True
            self._step_simulation_once()
            self._status_text = f"Stepped to t={float(self._last_obs.sim_time):.1f}s"
            self._broadcast_state_sync()
            return

        if cmd_type == "reset_episode":
            self._load_and_reset_scenario(
                self._scenario_cfg,
                status_msg=f"Restarted {self._scenario_cfg.scenario_id}",
            )
            self._broadcast(self.get_scene_init_json())
            return

        if cmd_type == "set_scenario":
            scen_id = str(cmd.get("scenario_id", "")).strip()
            if scen_id not in self._scenario_catalog:
                self._broadcast_error(f"Unknown scenario_id={scen_id!r}")
                return
            next_cfg = replace(self._scenario_catalog[scen_id], sumo_backend=self._sumo_backend)  # type: ignore[arg-type]
            self._load_and_reset_scenario(next_cfg, status_msg=f"Loaded {_humanize_scenario_id(scen_id)}")
            self._broadcast(self.get_scene_init_json())
            return

        if cmd_type == "set_policy":
            pol = str(cmd.get("policy_name", "")).strip()
            if pol not in POLICY_NAMES:
                self._broadcast_error(f"Unknown policy_name={pol!r}")
                return
            self._policy_name = pol
            self._adapter._policy_name = pol
            if self._recorder is not None:
                self._recorder.policy_name = pol
            self._controller = self._build_controller(pol, self._adapter.topology, self._scenario_cfg)
            if self._last_obs is not None and hasattr(self._controller, "_has_stepped"):
                self._controller._has_stepped = True
                self._controller._prev_sim_time = float(self._last_obs.sim_time)

            if pol == "unregulated_unsignalized" and not self._signal_free:
                self._signal_free = True
                self._adapter.set_junction_control_mode("unregulated")
            elif not self._signal_free:
                self._adapter.set_junction_control_mode("regulated")

            self._status_text = f"Active policy: {_humanize_policy_name(pol)}"
            self._broadcast_state_sync()
            return

        if cmd_type == "set_signal_free":
            enabled = bool(cmd.get("enabled", False))
            mode = "unregulated" if enabled else "regulated"
            if mode not in JUNCTION_CONTROL_MODES:
                return
            self._adapter.set_junction_control_mode(mode)
            self._signal_free = enabled
            if enabled:
                self._status_text = "Signal-free pure weaving enabled (all TLS & stop signs off)"
            else:
                has_phys_tls = bool(self._current_scene.get("signals"))
                self._status_text = (
                    "Regulated traffic signals restored"
                    if has_phys_tls
                    else "Regulated mode set (topology has zero physical TLS heads)"
                )
            self._broadcast_state_sync()
            return

        if cmd_type == "set_regime":
            reg = str(cmd.get("regime", "")).strip()
            if reg not in TRAFFIC_REGIMES:
                self._broadcast_error(f"Unknown regime={reg!r}")
                return
            if reg == "pure_av_no_peds":
                av_s, ped_r, jw_p = 1.0, 0.0, 0.0
            elif reg == "pure_av_with_peds":
                av_s = 1.0
                ped_r = max(24.0, self._ped_rate)
                jw_p = max(0.08, self._jaywalk_prob)
            else:
                av_s = 0.65 if self._av_share >= 0.99 else self._av_share
                ped_r = max(24.0, self._ped_rate)
                jw_p = max(0.12, self._jaywalk_prob)

            self._adapter.set_traffic_mix(
                regime=reg,  # type: ignore[arg-type]
                av_share=av_s,
                pedestrian_rate_per_min=ped_r,
                jaywalk_prob=jw_p,
            )
            self._regime = reg  # type: ignore[assignment]
            self._av_share = av_s
            self._ped_rate = ped_r
            self._jaywalk_prob = jw_p
            self._status_text = f"Regime: {reg} ({round(av_s * 100)}% AV, {round(ped_r)} peds/min)"
            self._broadcast_state_sync()
            return

        if cmd_type == "set_traffic_mix":
            raw_av = cmd.get("av_share", self._av_share)
            raw_ped = cmd.get("ped_rate_per_min", self._ped_rate)
            raw_jw = cmd.get("jaywalk_prob", self._jaywalk_prob)
            if not (
                isinstance(raw_av, (int, float))
                and isinstance(raw_ped, (int, float))
                and isinstance(raw_jw, (int, float))
            ):
                return
            av_s = max(0.0, min(1.0, float(raw_av)))
            ped_r = max(0.0, min(180.0, float(raw_ped)))
            jw_p = max(0.0, min(0.95, float(raw_jw)))
            if not (math.isfinite(av_s) and math.isfinite(ped_r) and math.isfinite(jw_p)):
                return

            if av_s >= 0.999 and ped_r <= 1e-3:
                reg = "pure_av_no_peds"
            elif av_s >= 0.999:
                reg = "pure_av_with_peds"
            else:
                reg = "mixed_human_av_peds"

            self._adapter.set_traffic_mix(
                regime=reg,  # type: ignore[arg-type]
                av_share=av_s,
                pedestrian_rate_per_min=ped_r,
                jaywalk_prob=jw_p,
            )
            self._regime = reg  # type: ignore[assignment]
            self._av_share = av_s
            self._ped_rate = ped_r
            self._jaywalk_prob = jw_p
            self._status_text = (
                f"Mix updated: {round(av_s * 100)}% AV · {round(ped_r)} peds/min · {round(jw_p * 100)}% jaywalk"
            )
            self._broadcast_state_sync()
            return

        if cmd_type == "set_weather":
            rain = bool(cmd.get("rain", False))
            raw_mu = cmd.get("grip_mu", 0.50 if rain else 0.85)
            mu = float(raw_mu) if isinstance(raw_mu, (int, float)) and math.isfinite(float(raw_mu)) else 0.85
            mu = max(0.20, min(1.05, mu))
            self._adapter.set_weather_grip(mu)
            self._grip_mu = mu
            self._status_text = f"Wet rain grip mu={mu:.2f}" if mu < 0.70 else f"Dry asphalt grip mu={mu:.2f}"
            self._broadcast_state_sync()
            return

        if cmd_type == "set_wireless_dropout":
            enabled = bool(cmd.get("enabled", False))
            if enabled:
                self._adapter.set_wireless_dropout(
                    v2x_dropout_prob=0.45,
                    sensor_dropout_prob=0.25,
                    burst_active=True,
                )
                self._wireless_dropout = True
                self._status_text = "Wireless V2X & canyon sensor dropout active (45%)"
            else:
                self._adapter.set_wireless_dropout(
                    v2x_dropout_prob=self._scenario_cfg.observation.v2x_dropout_prob,
                    sensor_dropout_prob=0.0,
                    burst_active=False,
                )
                self._wireless_dropout = False
                self._status_text = "Nominal V2X wireless link restored"
            self._broadcast_state_sync()
            return

        if cmd_type == "trigger_rush_wave":
            raw_cnt = cmd.get("count", 12)
            cnt = int(raw_cnt) if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) else 12
            cnt = max(1, min(40, cnt))
            spawned = self._adapter.trigger_rush_wave(count=cnt)
            self._status_text = f"Rush wave injected {spawned} vehicles"
            self._broadcast_state_sync()
            return

        if cmd_type == "clear_roadblocks":
            for _lid, (eid, pax_rel) in list(self._active_roadblock_lanes.items()):
                self._adapter.set_lane_roadblock(eid, pax_rel, blocked=False)
            self._active_roadblock_lanes.clear()
            self._status_text = "Cleared all lane roadblocks"
            self._broadcast_state_sync()
            return

        if cmd_type == "map_tool":
            tool = str(cmd.get("tool", ""))
            resolved = self._resolve_clicked_lane(cmd)

            if tool == "roadblock":
                if resolved is None:
                    self._broadcast_error("Roadblock click missed valid passenger lane")
                    return
                eid, pax_rel, lid = resolved
                currently_blocked = lid in self._active_roadblock_lanes
                next_blocked = not currently_blocked
                self._adapter.set_lane_roadblock(eid, pax_rel, blocked=next_blocked)
                if next_blocked:
                    self._active_roadblock_lanes[lid] = (eid, pax_rel)
                    self._status_text = f"Roadblock placed on {lid}"
                else:
                    self._active_roadblock_lanes.pop(lid, None)
                    self._status_text = f"Roadblock cleared on {lid}"
                self._broadcast_state_sync()
                return

            if tool == "delivery":
                if resolved is None:
                    self._broadcast_error("Curb delivery click missed valid passenger lane")
                    return
                eid, pax_rel, lid = resolved
                dur_s = 55.0
                deliv_id = self._adapter.spawn_curb_delivery(eid, pax_rel, duration_s=dur_s)
                now_t = float(self._last_obs.sim_time) if self._last_obs is not None else 0.0
                self._active_curb_expiries[lid] = now_t + dur_s
                self._status_text = f"Curb delivery van ({deliv_id}) parked on {lid}"
                self._broadcast_state_sync()
                return

            if tool == "emergency":
                from_eid: str | None = None
                if resolved is not None:
                    cand_eid = resolved[0]
                    # Check whether cand_eid has a connected passenger route; otherwise let adapter pick entry edge
                    if any(
                        cand_eid != dst_e and len(self._adapter._shortest_passenger_edge_chain(cand_eid, dst_e)) >= 2
                        for dst_e in self._adapter._exit_edges[:8]
                    ):
                        from_eid = cand_eid
                veh_id = self._adapter.dispatch_emergency_vehicle(from_edge_id=from_eid)
                self._status_text = f"Dispatched emergency responder {veh_id}"
                self._broadcast_state_sync()
                return

    def run(self) -> None:
        try:
            self._load_and_reset_scenario(
                self._scenario_cfg,
                status_msg=f"Live: {_humanize_scenario_id(self._scenario_cfg.scenario_id)}",
            )
            self._ready_event.set()

            next_step_wall = time.perf_counter()
            while not self._stop_event.is_set():
                # Drain queued commands promptly
                processed_any = False
                while not self._cmd_queue.empty():
                    cmd = self._cmd_queue.get_nowait()
                    self._handle_command(cmd)
                    processed_any = True

                if self._paused:
                    next_step_wall = time.perf_counter()
                    time.sleep(0.015)
                    continue

                now_wall = time.perf_counter()
                step_interval_s = float(self._scenario_cfg.step_length_s) / max(0.25, self._speed)
                if now_wall >= next_step_wall:
                    self._step_simulation_once()
                    next_step_wall = max(now_wall + 0.004, next_step_wall + step_interval_s)
                else:
                    sleep_s = min(0.015, max(0.002, next_step_wall - now_wall))
                    if not processed_any:
                        time.sleep(sleep_s)
        except BaseException as exc:
            _LOG.error("LiveGodModeServer simulation worker failed: %s", exc)
            self._startup_error = exc
            self._ready_event.set()
            raise
        finally:
            if self._adapter is not None:
                self._adapter.close()
                self._adapter = None


class LiveGodModeServer:
    """Zero-bloat stdlib HTTP + RFC-6455 WebSocket server streaming live SUMO + DBN steps."""

    def __init__(
        self,
        scenario: str | Path | ScenarioConfig = "palo_alto_mixed_events",
        *,
        policy_name: str = "neural_dbn",
        checkpoint_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        sumo_backend: str = "libsumo",
        seed: int = 3000,
        repo_root: str | Path | None = None,
        initial_paused: bool = False,
        initial_speed: float = 1.0,
    ) -> None:
        validate_sumo_backend(sumo_backend)
        if policy_name not in POLICY_NAMES:
            raise ConfigValidationError(
                f"Unknown policy_name {policy_name!r}; expected one of {sorted(POLICY_NAMES)}.",
                context={"policy_name": policy_name},
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigValidationError(f"seed must be a non-negative int, got {seed!r}.")
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise ConfigValidationError(f"port must lie in [0, 65535], got {port!r}.")

        for asset_p in (_TEMPLATE_HTML_PATH, _ENGINE_JS_PATH, _GODMODE_JS_PATH):
            if not asset_p.is_file():
                raise ConfigValidationError(
                    f"Missing required live UI asset: {asset_p}",
                    context={"asset_path": str(asset_p)},
                )

        resolved_root = Path(repo_root).expanduser().resolve() if repo_root is not None else Path.cwd().resolve()
        catalog = _discover_available_scenarios(resolved_root)
        initial_cfg = _resolve_initial_scenario(
            scenario,
            repo_root=resolved_root,
            sumo_backend=sumo_backend,
            catalog=catalog,
        )
        dbn_bundle, ckpt_status = _resolve_dbn_bundle(checkpoint_path, repo_root=resolved_root)

        self._host = str(host)
        self._requested_port = int(port)
        self._bound_port: int = int(port)
        self._html_bytes = _TEMPLATE_HTML_PATH.read_bytes()
        self._engine_js_bytes = _ENGINE_JS_PATH.read_bytes()
        self._godmode_js_bytes = _GODMODE_JS_PATH.read_bytes()

        self._io_loop: asyncio.AbstractEventLoop | None = None
        self._tcp_server: asyncio.AbstractServer | None = None
        self._ws_clients: set[asyncio.Queue[bytes | None]] = set()
        self._io_ready = threading.Event()
        self._io_thread: threading.Thread | None = None
        self._sim_thread: threading.Thread | None = None
        self._running = False

        self._worker = _SimEngineWorker(
            initial_scenario=initial_cfg,
            scenario_catalog=catalog,
            policy_name=policy_name,
            dbn_bundle=dbn_bundle,
            checkpoint_status=ckpt_status,
            sumo_backend=sumo_backend,
            seed=seed,
            repo_root=resolved_root,
            initial_paused=initial_paused,
            initial_speed=initial_speed,
            broadcast_fn=self._broadcast_ws_text_threadsafe,
        )

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def url(self) -> str:
        disp_host = "127.0.0.1" if self._host in ("0.0.0.0", "::") else self._host
        return f"http://{disp_host}:{self._bound_port}/"

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def steps_streamed(self) -> int:
        return self._worker.steps_streamed

    def __enter__(self) -> LiveGodModeServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _broadcast_ws_text_threadsafe(self, text: str) -> None:
        loop = self._io_loop
        if loop is None or loop.is_closed():
            return
        frame_bytes = _encode_ws_text(text)
        loop.call_soon_threadsafe(self._fanout_frame_on_io_loop, frame_bytes)

    def _fanout_frame_on_io_loop(self, frame_bytes: bytes) -> None:
        for client_q in list(self._ws_clients):
            if client_q.full():
                # Drop oldest queued step frame for a slow tab so real-time latency never balloons
                _ = client_q.get_nowait()
            client_q.put_nowait(frame_bytes)

    async def _send_http_response(
        self,
        writer: asyncio.StreamWriter,
        status_line: str,
        content_type: str,
        body: bytes,
    ) -> None:
        if writer.is_closing():
            return
        hdr = (
            f"HTTP/1.1 {status_line}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(hdr + body)
        await writer.drain()

    async def _ws_sender_loop(
        self,
        writer: asyncio.StreamWriter,
        out_q: asyncio.Queue[bytes | None],
    ) -> None:
        while True:
            frame = await out_q.get()
            if frame is None or writer.is_closing():
                break
            writer.write(frame)
            await writer.drain()

    async def _handle_tcp_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        out_q: asyncio.Queue[bytes | None] | None = None
        sender_task: asyncio.Task[None] | None = None
        try:
            raw_hdr = bytearray()
            while b"\r\n\r\n" not in raw_hdr:
                if len(raw_hdr) > 32768:
                    return
                chunk = await reader.read(4096)
                if not chunk:
                    return
                raw_hdr.extend(chunk)

            hdr_end = raw_hdr.index(b"\r\n\r\n")
            header_text = bytes(raw_hdr[:hdr_end]).decode("latin-1")
            lines = header_text.split("\r\n")
            if not lines:
                return
            parts = lines[0].split(" ")
            if len(parts) < 2:
                return
            method, raw_target = parts[0].upper(), parts[1]
            path = raw_target.split("?", 1)[0]

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if method == "GET" and path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                ws_key = headers.get("sec-websocket-key", "")
                if not ws_key:
                    await self._send_http_response(
                        writer,
                        "400 Bad Request",
                        "text/plain; charset=utf-8",
                        b"Missing Sec-WebSocket-Key",
                    )
                    return

                accept_token = base64.b64encode(
                    hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
                ).decode("ascii")
                handshake = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept_token}\r\n"
                    "\r\n"
                ).encode("ascii")
                writer.write(handshake)
                await writer.drain()

                out_q = asyncio.Queue(maxsize=64)
                self._ws_clients.add(out_q)
                init_json = self._worker.get_scene_init_json()
                if init_json:
                    out_q.put_nowait(_encode_ws_text(init_json))

                sender_task = asyncio.create_task(self._ws_sender_loop(writer, out_q))

                while True:
                    msg_text = await _read_ws_message(reader, out_q)
                    if msg_text is None:
                        break
                    if _is_valid_json_object(msg_text):
                        parsed = json.loads(msg_text)
                        if isinstance(parsed, dict):
                            self._worker.enqueue_command(parsed)
                return

            if method != "GET":
                await self._send_http_response(
                    writer,
                    "405 Method Not Allowed",
                    "text/plain; charset=utf-8",
                    b"Method Not Allowed",
                )
                return

            if path in ("/", "/index.html"):
                await self._send_http_response(
                    writer,
                    "200 OK",
                    "text/html; charset=utf-8",
                    self._html_bytes,
                )
            elif path == "/assets/city_engine_webgl2.js":
                await self._send_http_response(
                    writer,
                    "200 OK",
                    "application/javascript; charset=utf-8",
                    self._engine_js_bytes,
                )
            elif path == "/assets/godmode_live.js":
                await self._send_http_response(
                    writer,
                    "200 OK",
                    "application/javascript; charset=utf-8",
                    self._godmode_js_bytes,
                )
            elif path == "/healthz":
                health_bytes = json.dumps(self._worker.get_health_dict()).encode("utf-8")
                await self._send_http_response(
                    writer,
                    "200 OK",
                    "application/json; charset=utf-8",
                    health_bytes,
                )
            elif path == "/favicon.ico":
                await self._send_http_response(writer, "204 No Content", "image/x-icon", b"")
            else:
                await self._send_http_response(
                    writer,
                    "404 Not Found",
                    "text/plain; charset=utf-8",
                    b"Not Found",
                )
        finally:
            if out_q is not None:
                self._ws_clients.discard(out_q)
                if out_q.full():
                    _ = out_q.get_nowait()
                out_q.put_nowait(None)
            if sender_task is not None:
                await sender_task
            if not writer.is_closing():
                writer.close()

    def _run_io_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        def _quiet_conn_reset_handler(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
            exc = context.get("exception")
            if isinstance(exc, ConnectionError):
                return
            _LOG.error("Asyncio transport error: %s", context.get("message", exc))

        loop.set_exception_handler(_quiet_conn_reset_handler)
        self._io_loop = loop

        async def _boot() -> None:
            srv = await asyncio.start_server(
                self._handle_tcp_client,
                self._host,
                self._requested_port,
            )
            self._tcp_server = srv
            if srv.sockets:
                self._bound_port = int(srv.sockets[0].getsockname()[1])
            self._io_ready.set()

        loop.run_until_complete(_boot())
        loop.run_forever()

        async def _shutdown() -> None:
            for client_q in list(self._ws_clients):
                if client_q.full():
                    _ = client_q.get_nowait()
                client_q.put_nowait(None)
            if self._tcp_server is not None:
                self._tcp_server.close()
                await self._tcp_server.wait_closed()

        loop.run_until_complete(_shutdown())
        loop.close()

    def start(self) -> LiveGodModeServer:
        """Start the live SUMO simulation thread and HTTP/WebSocket server."""
        if self._running:
            raise SimulationLifecycleError("LiveGodModeServer is already running.")

        self._sim_thread = threading.Thread(
            target=self._worker.run,
            name="swarm-live-sim",
            daemon=True,
        )
        self._sim_thread.start()
        self._worker.wait_until_ready()

        self._io_thread = threading.Thread(
            target=self._run_io_thread,
            name="swarm-live-io",
            daemon=True,
        )
        self._io_thread.start()
        if not self._io_ready.wait(timeout=10.0):
            self._worker.request_stop()
            self._sim_thread.join(timeout=5.0)
            raise SimulationLifecycleError("Timed out starting LiveGodModeServer HTTP/WS listener.")

        self._running = True
        _LOG.info("Swarm God-Mode 3D Live Server listening at %s", self.url)
        return self

    def stop(self) -> None:
        """Cleanly stop WebSocket clients, HTTP listener, and active SUMO simulation."""
        self._worker.request_stop()
        if self._sim_thread is not None and self._sim_thread.is_alive():
            self._sim_thread.join(timeout=10.0)
        self._sim_thread = None

        if self._io_loop is not None and not self._io_loop.is_closed():
            self._io_loop.call_soon_threadsafe(self._io_loop.stop)
        if self._io_thread is not None and self._io_thread.is_alive():
            self._io_thread.join(timeout=5.0)
        self._io_thread = None
        self._running = False


def run_live_server(
    scenario: str | Path | ScenarioConfig = "palo_alto_mixed_events",
    *,
    policy_name: str = "neural_dbn",
    checkpoint_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    sumo_backend: str = "libsumo",
    seed: int = 3000,
    repo_root: str | Path | None = None,
    open_browser: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run the interactive 3D God-Mode web sandbox until interrupted or ``max_steps`` completes."""
    if max_steps is not None and (isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1):
        raise ConfigValidationError(f"max_steps must be a positive int or None, got {max_steps!r}.")

    stop_requested = threading.Event()
    prev_sigint = None
    prev_sigterm = None
    is_main_thread = threading.current_thread() is threading.main_thread()

    if is_main_thread:
        def _on_signal(_signum: int, _frame: Any) -> None:
            stop_requested.set()

        prev_sigint = signal.signal(signal.SIGINT, _on_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)

    server = LiveGodModeServer(
        scenario=scenario,
        policy_name=policy_name,
        checkpoint_path=checkpoint_path,
        host=host,
        port=port,
        sumo_backend=sumo_backend,
        seed=seed,
        repo_root=repo_root,
    )
    try:
        server.start()
        if open_browser:
            webbrowser.open(server.url)
        while not stop_requested.is_set():
            if max_steps is not None and server.steps_streamed >= max_steps:
                break
            time.sleep(0.05)
        health = server._worker.get_health_dict()
        return {
            "url": server.url,
            "scenario_id": health["scenario_id"],
            "policy_name": health["policy_name"],
            "steps_streamed": server.steps_streamed,
        }
    finally:
        server.stop()
        if is_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


__all__ = [
    "LiveGodModeServer",
    "run_live_server",
]
