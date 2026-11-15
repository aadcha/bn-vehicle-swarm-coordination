"""Real headless SUMO urban traffic adapter, 3 regimes, pedestrians, road events, and Live God-Mode API.

Boundary Lock C & Honesty Guarantees:
- ``libsumo`` / ``traci`` and ground-truth contracts (:class:`VehicleRawTelemetry`,
  :class:`PedestrianRawTelemetry`, :class:`GroundTruthStepRecord`, :class:`EpisodeMetrics`) are
  strictly confined to this module within ``swarm/env/*``.
- ``--collision.check-junctions true`` and ``--time-to-teleport -1`` are ALWAYS ON, reinforced by
  an exact 2D Separating Axis Theorem (SAT) Oriented Bounding Box (OBB) overlap detector for
  vehicles and pedestrians so even SUMO ``type="unregulated"`` (``MSNoLogicJunction``) boxes never
  miss a physical collision.
- HARD HUMAN-DRIVER HONESTY GUARD: Non-autonomous human vehicles (``is_autonomous == False``) NEVER
  receive ``vehicle.setSpeed`` commands, onboard ``broadcast_edge_costs`` reroutes, or V2X polls.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import heapq
import importlib
import math
from pathlib import Path
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

from ..config import (
    ControlConfig,
    HUMAN_DRIVER_VEHICLE_TYPES,
    PURE_AV_VEHICLE_TYPES,
    ScenarioConfig,
    VehicleTypeSpec,
    build_regime_vehicle_types,
    config_sha256,
    file_sha256,
    validate_sumo_backend,
)
from ..contracts import (
    DBNStateSnapshot,
    DepartedVehicleEvent,
    EpisodeMetrics,
    GroundTruthStepRecord,
    JUNCTION_CONTROL_MODES,
    JunctionControlMode,
    JunctionSpec,
    ObservationBatch,
    PedestrianRawTelemetry,
    RoadTopology,
    SwarmControlAction,
    TRAFFIC_REGIMES,
    TrafficRegime,
    VehicleRawTelemetry,
)
from ..logging_utils import (
    CausalityFirewallError,
    ConfigValidationError,
    EpisodeExecutionError,
    NumericalInvariantError,
    RoutingIntegrityError,
    SimulationLifecycleError,
    TopologyIntegrityError,
    get_logger,
    require_finite,
    update_crash_context,
)
from .corridors import (
    InternalEdgeMapping,
    build_internal_edge_lookup,
    connection_allows_passenger,
    load_or_build_topology,
)
from .network_builder import generate_episode_routes, resolve_sumo_bin_dir
from .observations import ObservableSourceCrosswalk, ObservableSourceVehicle, ObservationChannel

_LOGGER = get_logger("env.sumo_adapter")

# Process-wide guard for SUMO's C++ in-process singleton (libsumo)
_ACTIVE_LIBSUMO_INSTANCE: SumoSimulationAdapter | None = None
_TRACI_LABEL_COUNTER: int = 0


@dataclass(frozen=True)
class _TripInfoRecord:
    """Parsed per-vehicle SUMO ``<tripinfo>`` record (completed, unfinished, or undeparted)."""

    veh_id: str
    depart: float
    depart_delay: float
    arrival: float
    duration: float
    time_loss: float
    waiting_time: float
    waiting_count: int
    reroute_no: int


@dataclass(frozen=True)
class _PersonInfoRecord:
    """Parsed per-pedestrian SUMO ``<personinfo>`` record across ``<walk>`` stages."""

    ped_id: str
    depart: float
    arrival: float
    waiting_time: float
    time_loss: float


@dataclass
class _RuntimeCurbDelivery:
    """Scheduled or live commercial curb-lane stop / obstruction."""

    delivery_id: str
    edge_id: str
    raw_lane_index: int
    start_time_s: float
    end_time_s: float
    stop_pos_fraction: float
    passable_speed_mps: float
    spawned_veh_id: str | None = None
    spawn_attempted: bool = False


def _parse_tripinfo_and_personinfo_xml(
    tripinfo_path: Path,
) -> tuple[dict[str, _TripInfoRecord], dict[str, _PersonInfoRecord]]:
    """Parse SUMO ``tripinfo.xml`` (both ``<tripinfo>`` and ``<personinfo>``) written upon close."""
    if not tripinfo_path.is_file():
        raise EpisodeExecutionError(
            f"Expected SUMO tripinfo output file does not exist: {tripinfo_path}",
            context={"tripinfo_path": str(tripinfo_path)},
        )
    try:
        root = ET.parse(tripinfo_path).getroot()
    except ET.ParseError as exc:
        _LOGGER.error("Malformed SUMO tripinfo XML %s: %s", tripinfo_path, exc)
        raise EpisodeExecutionError(
            f"Malformed SUMO tripinfo XML at {tripinfo_path}: {exc}",
            context={"tripinfo_path": str(tripinfo_path)},
        ) from exc

    veh_records: dict[str, _TripInfoRecord] = {}
    for elem in root.findall("tripinfo"):
        vid = elem.attrib.get("id", "")
        if not vid:
            continue
        veh_records[vid] = _TripInfoRecord(
            veh_id=vid,
            depart=float(elem.attrib.get("depart", "-1.0")),
            depart_delay=float(elem.attrib.get("departDelay", "0.0")),
            arrival=float(elem.attrib.get("arrival", "-1.0")),
            duration=float(elem.attrib.get("duration", "0.0")),
            time_loss=float(elem.attrib.get("timeLoss", "0.0")),
            waiting_time=float(elem.attrib.get("waitingTime", "0.0")),
            waiting_count=int(float(elem.attrib.get("waitingCount", "0"))),
            reroute_no=int(float(elem.attrib.get("rerouteNo", "0"))),
        )

    ped_records: dict[str, _PersonInfoRecord] = {}
    for pelem in root.findall("personinfo"):
        pid = pelem.attrib.get("id", "")
        if not pid:
            continue
        dep = float(pelem.attrib.get("depart", "-1.0"))
        wait_sum = float(pelem.attrib.get("waitingTime", "0.0"))
        loss_sum = 0.0
        last_arr = -1.0
        walks = pelem.findall("walk")
        for wk in walks:
            loss_sum += max(0.0, float(wk.attrib.get("timeLoss", "0.0")))
            w_arr = float(wk.attrib.get("arrival", "-1.0"))
            last_arr = w_arr
        ped_records[pid] = _PersonInfoRecord(
            ped_id=pid,
            depart=dep,
            arrival=last_arr,
            waiting_time=max(0.0, wait_sum),
            time_loss=max(0.0, loss_sum),
        )

    return veh_records, ped_records


def _normalize_ryg_char(ch: str) -> str:
    if ch in ("G", "g", "O"):
        return "G"
    if ch in ("y", "Y"):
        return "y"
    return "r"


def _obb_overlap_2d(
    cx1: float,
    cy1: float,
    yaw1: float,
    hl1: float,
    hw1: float,
    cx2: float,
    cy2: float,
    yaw2: float,
    hl2: float,
    hw2: float,
) -> bool:
    """Exact 2D Separating Axis Theorem (SAT) overlap test for two oriented rectangles."""
    dx = cx2 - cx1
    dy = cy2 - cy1
    c1, s1 = math.cos(yaw1), math.sin(yaw1)
    c2, s2 = math.cos(yaw2), math.sin(yaw2)

    axes = (
        (c1, s1),
        (-s1, c1),
        (c2, s2),
        (-s2, c2),
    )
    for ax, ay in axes:
        proj_d = abs(dx * ax + dy * ay)
        r1 = hl1 * abs(c1 * ax + s1 * ay) + hw1 * abs(-s1 * ax + c1 * ay)
        r2 = hl2 * abs(c2 * ax + s2 * ay) + hw2 * abs(-s2 * ax + c2 * ay)
        if proj_d > r1 + r2:
            return False
    return True


def _point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / max(1e-12, yj - yi) + xi):
            inside = not inside
        j = i
    return inside


class SumoSimulationAdapter:
    """Headless Eclipse SUMO microscopic simulator implementing :class:`LiveGodModeAdapterProtocol`.

    Enforces:
    - Mandatory junction collision detection (``--collision.check-junctions true``), zero teleports
      (``--time-to-teleport -1``), 2D striping pedestrians (``--pedestrian.model striping``),
      exact 2D OBB vehicle-vehicle & vehicle-pedestrian collision verification, and ``speedMode=31``.
    - Hard human-driver honesty guard: non-autonomous human vehicles NEVER receive ``setSpeed``,
      onboard ``broadcast_edge_costs`` reroutes, or V2X polls.
    - ``3.0s`` yellow clearance transition guard before conflicting TLS foe links open.
    - Scheduled & live God-Mode mutations: regulated <-> signal-free ``unregulated`` toggle,
      human/AV/pedestrian traffic mix, lane roadblocks, commercial curb deliveries, priority
      emergency vehicle dispatches, weather ``grip_mu`` deceleration scaling, wireless dropout
      bursts, and commuter rush waves.
    """

    def __init__(
        self,
        scenario: ScenarioConfig,
        *,
        control_config: ControlConfig | None = None,
        policy_name: str = "actuated_signal",
        seed: int = 0,
        work_dir: Path | str | None = None,
        repo_root: Path | str | None = None,
        topology: RoadTopology | None = None,
    ) -> None:
        if not isinstance(scenario, ScenarioConfig):
            raise ConfigValidationError(
                f"SumoSimulationAdapter expected ScenarioConfig, got {type(scenario).__name__}."
            )
        self._backend_name = validate_sumo_backend(scenario.sumo_backend)
        self._backend_mod: Any = importlib.import_module(self._backend_name)
        self._tc: Any = self._backend_mod.constants

        self._scenario = scenario
        self._control_config = control_config if control_config is not None else ControlConfig()
        self._policy_name = str(policy_name)
        self._seed = int(seed)
        self._repo_root = Path(repo_root) if repo_root is not None else None
        self._explicit_work_dir = Path(work_dir) if work_dir is not None else None
        self._net_xml_path, self._poly_xml_path = scenario.resolve_paths(
            repo_root=self._repo_root, must_exist=True
        )
        self._sumo_bin_dir = resolve_sumo_bin_dir()

        self._topology = (
            topology
            if topology is not None
            else load_or_build_topology(scenario, repo_root=self._repo_root)
        )
        self._internal_edge_lookup: dict[str, InternalEdgeMapping] = build_internal_edge_lookup(
            self._topology
        )

        # Build complete lookup of VehicleTypeSpecs (scenario + canonical AV/Human profiles)
        self._vtype_specs: dict[str, VehicleTypeSpec] = {
            vt.vtype_id: vt for vt in (*PURE_AV_VEHICLE_TYPES, *HUMAN_DRIVER_VEHICLE_TYPES)
        }
        for vt in scenario.vehicle_types:
            self._vtype_specs[vt.vtype_id] = vt
        self._default_av_vtype: VehicleTypeSpec = PURE_AV_VEHICLE_TYPES[1]
        self._vtype_specs["curb_parked_van"] = self._vtype_specs.get(
            "av_delivery_van", self._default_av_vtype
        )

        # Static sumolib geometry, passenger connectivity, lane counts, pedestrian edges, & minGaps
        self._lane_lengths: dict[str, float] = {}
        self._edge_num_lanes: dict[str, int] = {}
        self._passenger_lanes_by_edge: dict[str, tuple[int, ...]] = {}
        self._pedestrian_edges: tuple[str, ...] = ()
        self._entry_edges: tuple[str, ...] = ()
        self._exit_edges: tuple[str, ...] = ()
        self._base_open_lanes: dict[str, int] = {}
        self._base_edge_max_speed: dict[str, float] = {}
        self._base_lane_max_speed: dict[str, float] = {}
        self._base_lane_allows_passenger: dict[tuple[str, int], bool] = {}
        self._base_lane_allows_delivery: dict[tuple[str, int], bool] = {}
        self._base_lane_disallowed: dict[str, tuple[str, ...]] = {}
        self._incoming_edge_target_lanes: dict[str, dict[str, frozenset[int]]] = {}
        self._outgoing_edge_source_lanes: dict[str, dict[str, frozenset[int]]] = {}
        self._exclusive_pocket_target_lanes: dict[str, tuple[frozenset[int], ...]] = {}
        self._edge_free_tt: dict[str, float] = {}
        self._edge_adj: dict[str, tuple[str, ...]] = {}
        self._reverse_edge_adj: dict[str, tuple[str, ...]] = {}
        self._edge_coords_from: dict[str, tuple[float, float]] = {}
        self._edge_coords_to: dict[str, tuple[float, float]] = {}
        self._preindex_static_network()

        self._min_gap_by_vtype: dict[str, float] = {
            vid_t: float(vt.min_gap_m) for vid_t, vt in self._vtype_specs.items()
        }
        self._validate_scenario_road_events()

        self._tls_to_junction: dict[str, JunctionSpec] = {}
        self._tls_foe_matrices: dict[str, np.ndarray] = {}
        self._tls_foe_lists: dict[str, tuple[tuple[int, ...], ...]] = {}
        for junc in self._topology.junctions.values():
            if junc.tls_id is not None:
                self._tls_to_junction[junc.tls_id] = junc
                cur_mat = np.asarray(junc.tls_link_foe_matrix, dtype=bool)
                if junc.tls_id in self._tls_foe_matrices:
                    merged_mat = np.logical_or(self._tls_foe_matrices[junc.tls_id], cur_mat)
                    np.fill_diagonal(merged_mat, False)
                    self._tls_foe_matrices[junc.tls_id] = merged_mat
                else:
                    self._tls_foe_matrices[junc.tls_id] = cur_mat.copy()
        for tls_id_k, foe_mat_k in self._tls_foe_matrices.items():
            n_links_k = int(foe_mat_k.shape[0])
            self._tls_foe_lists[tls_id_k] = tuple(
                tuple(
                    int(k2)
                    for k2 in range(n_links_k)
                    if k2 != k1 and bool(foe_mat_k[k1, k2])
                )
                for k1 in range(n_links_k)
            )

        self._obs_channel = ObservationChannel(
            config=scenario.observation,
            topology=self._topology,
            seed=self._seed,
        )

        self._sub_vars: tuple[int, ...] = (
            int(self._tc.VAR_POSITION),
            int(self._tc.VAR_ANGLE),
            int(self._tc.VAR_SPEED),
            int(self._tc.VAR_ACCELERATION),
            int(self._tc.VAR_SIGNALS),
            int(self._tc.VAR_LENGTH),
            int(self._tc.VAR_WIDTH),
            int(self._tc.VAR_TYPE),
            int(self._tc.VAR_ROAD_ID),
            int(self._tc.VAR_LANE_ID),
            int(self._tc.VAR_LANE_INDEX),
            int(self._tc.VAR_LANEPOSITION),
            int(self._tc.VAR_ROUTE_INDEX),
            int(self._tc.VAR_TIMELOSS),
            int(self._tc.VAR_WAITING_TIME),
            int(self._tc.VAR_CO2EMISSION),
        )
        self._leader_sub_dist: float = max(100.0, float(scenario.observation.radar_range_m))

        # Per-episode mutable runtime state
        self._conn: Any = None
        self._traci_label: str | None = None
        self._is_active: bool = False
        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        self._tripinfo_xml_path: Path | None = None
        self._parsed_tripinfos: dict[str, _TripInfoRecord] | None = None
        self._parsed_personinfos: dict[str, _PersonInfoRecord] | None = None
        self._scheduled_departs: dict[str, float] = {}
        self._scheduled_vtypes: dict[str, str] = {}
        self._scheduled_ped_departs: dict[str, tuple[float, bool]] = {}

        self._sim_time: float = 0.0
        self._step_idx: int = 0
        self._episode_start_wall: float = 0.0
        self._episode_elapsed_wall_s: float = 0.0

        self._subscribed_vehs: set[str] = set()
        self._veh_vtype_by_id: dict[str, str] = {}
        self._parked_curb_vans: set[str] = set()
        self._route_cache: dict[str, tuple[str, ...]] = {}
        self._last_source_by_id: dict[str, ObservableSourceVehicle] = {}
        self._last_reroute_time: dict[str, float] = {}

        self._open_lanes_by_edge: dict[str, int] = dict(self._base_open_lanes)
        self._curb_blockages_by_edge: dict[str, float] = {}
        self._runtime_curb_deliveries: list[_RuntimeCurbDelivery] = []
        self._live_roadblocks: set[tuple[str, int]] = set()
        self._last_closure_signature: tuple[Any, ...] | None = None

        self._current_grip_mu: float = 0.85
        self._current_sensor_range_scale: float = 1.0
        self._applied_grip_mu: float = -1.0
        self._live_grip_mu_override: float | None = None
        self._has_live_wireless_override: bool = False

        self._live_junction_mode: JunctionControlMode = scenario.junction_control_mode
        self._junction_control_modes: dict[str, JunctionControlMode] = {
            jid: jspec.control_mode for jid, jspec in self._topology.junctions.items()
        }
        self._live_regime: TrafficRegime = scenario.traffic_regime
        self._live_av_share: float = scenario.av_share
        self._live_ped_rate_per_min: float = scenario.pedestrian_rate_per_min
        self._live_jaywalk_prob: float = scenario.jaywalk_prob
        self._live_fleet_vtypes: tuple[VehicleTypeSpec, ...] = scenario.vehicle_types
        self._has_live_mix_override: bool = False
        self._live_rng: np.random.Generator = np.random.default_rng(0)
        self._live_curb_counter: int = 0
        self._live_emerg_counter: int = 0
        self._live_rush_counter: int = 0
        self._live_ped_counter: int = 0

        self._tls_guard_state: dict[str, list[str]] = {}
        self._tls_guard_elapsed_s: dict[str, np.ndarray] = {}

        # Collision, pedestrian, & weaving traversal trackers
        self._active_overlapping_veh_pairs: set[tuple[str, str]] = set()
        self._active_overlapping_ped_pairs: set[tuple[str, str]] = set()
        self._seen_ped_ids: set[str] = set()
        self._completed_ped_ids: set[str] = set()
        self._ped_max_wait_s: dict[str, float] = defaultdict(float)
        self._ped_timeloss_s: dict[str, float] = defaultdict(float)
        self._veh_approach_min_speed: dict[str, float] = {}
        self._veh_in_junc_speeds: dict[str, tuple[str, float, list[float]]] = {}

        # Episode-level ground-truth telemetry accumulators
        self._total_collisions: int = 0
        self._total_ped_collisions: int = 0
        self._total_ped_near_misses: int = 0
        self._total_teleports: int = 0
        self._total_emergency_stops: int = 0
        self._total_emergency_brakes: int = 0
        self._total_ttc_near_misses: int = 0
        self._episode_min_ttc_s: float = 999.0
        self._total_veh_meters: float = 0.0
        self._total_reroutes: int = 0
        self._spillback_corridor_seconds: float = 0.0
        self._co2_mg_by_veh: dict[str, float] = defaultdict(float)
        self._total_safety_clamps: int = 0
        self._total_cbf_clamps: int = 0
        self._total_control_decisions: int = 0
        self._total_zero_speed_deadzones: int = 0
        self._total_v2x_polls_requested: int = 0
        self._blocked_human_speed_cmds: int = 0
        self._total_junction_traversals: int = 0
        self._total_weaving_nonstop: int = 0
        self._junction_crossing_speeds: list[float] = []
        self._control_latencies_ms: list[float] = []

    @property
    def topology(self) -> RoadTopology:
        """Static road topology, 2D conflict cells, and crosswalk specification."""
        return self._topology

    @property
    def is_active(self) -> bool:
        """Whether an underlying SUMO simulation process/singleton is currently open."""
        return self._is_active

    @property
    def sim_time(self) -> float:
        """Current simulation timestamp in seconds."""
        return self._sim_time

    @property
    def scheduled_departs(self) -> Mapping[str, float]:
        """Privileged map ``veh_id -> scheduled_depart_s`` for offline cohort accounting only."""
        return self._scheduled_departs

    def __enter__(self) -> SumoSimulationAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _preindex_static_network(self) -> None:
        net = sumolib.net.readNet(str(self._net_xml_path), withInternal=True)
        ped_edges_list: list[str] = []

        for edge in net.getEdges():
            for lane in edge.getLanes():
                self._lane_lengths[lane.getID()] = float(lane.getLength())

            if edge.isSpecial():
                continue
            eid = edge.getID()
            lanes = edge.getLanes()
            if edge.allows("pedestrian") and float(edge.getLength()) >= 18.0:
                ped_edges_list.append(eid)

            pax_indices = tuple(int(ln.getIndex()) for ln in lanes if ln.allows("passenger"))
            open_cnt = len(pax_indices)
            if open_cnt == 0 and eid not in self._topology.edge_to_corridor:
                continue

            self._edge_num_lanes[eid] = len(lanes)
            self._passenger_lanes_by_edge[eid] = pax_indices
            self._base_open_lanes[eid] = open_cnt
            self._base_edge_max_speed[eid] = float(edge.getSpeed())
            fc = edge.getFromNode().getCoord()
            tc = edge.getToNode().getCoord()
            self._edge_coords_from[eid] = (float(fc[0]), float(fc[1]))
            self._edge_coords_to[eid] = (float(tc[0]), float(tc[1]))

            for ln in lanes:
                lid = ln.getID()
                lidx = int(ln.getIndex())
                allows_pax = bool(ln.allows("passenger"))
                allows_ped = bool(ln.allows("pedestrian"))
                self._base_lane_max_speed[lid] = float(ln.getSpeed())
                self._base_lane_allows_passenger[(eid, lidx)] = allows_pax
                self._base_lane_allows_delivery[(eid, lidx)] = bool(ln.allows("delivery"))
                if not allows_pax and allows_ped:
                    self._base_lane_disallowed[lid] = ("passenger", "bus", "emergency", "delivery")
                elif allows_pax and not allows_ped:
                    self._base_lane_disallowed[lid] = ("pedestrian",)
                else:
                    self._base_lane_disallowed[lid] = ()

            free_tt = float(edge.getLength()) / max(0.5, float(edge.getSpeed()))
            self._edge_free_tt[eid] = free_tt

        self._pedestrian_edges = tuple(sorted(ped_edges_list))

        entry_e = [
            c.edges[0]
            for c in self._topology.corridors.values()
            if c.is_entry_fringe and c.edges[0] in self._edge_free_tt
        ]
        exit_e = [
            c.edges[-1]
            for c in self._topology.corridors.values()
            if c.is_exit_fringe and c.edges[-1] in self._edge_free_tt
        ]
        long_e = [eid for eid, tt in self._edge_free_tt.items() if tt * self._base_edge_max_speed[eid] >= 35.0]
        self._entry_edges = tuple(sorted(entry_e if len(entry_e) >= 4 else (long_e or list(self._edge_free_tt))))
        self._exit_edges = tuple(sorted(exit_e if len(exit_e) >= 4 else (long_e or list(self._edge_free_tt))))

        adj_sets: dict[str, set[str]] = {eid: set() for eid in self._edge_free_tt}
        rev_sets: dict[str, set[str]] = {eid: set() for eid in self._edge_free_tt}
        inc_targets_by_edge: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        out_sources_by_edge: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        excl_pockets_by_edge: dict[str, list[frozenset[int]]] = defaultdict(list)

        for edge in net.getEdges():
            if edge.isSpecial():
                continue
            eid = edge.getID()
            if eid not in adj_sets:
                continue
            lane_out_targets: dict[int, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
            for out_edge, conns in edge.getOutgoing().items():
                if out_edge.isSpecial():
                    continue
                oid = out_edge.getID()
                if oid not in adj_sets:
                    continue
                pax_conns = [c for c in conns if connection_allows_passenger(c)]
                if pax_conns:
                    adj_sets[eid].add(oid)
                    rev_sets[oid].add(eid)
                    for c in pax_conns:
                        from_idx = int(c.getFromLane().getIndex())
                        to_idx = int(c.getToLane().getIndex())
                        inc_targets_by_edge[oid][eid].add(to_idx)
                        out_sources_by_edge[eid][oid].add(from_idx)
                        lane_out_targets[from_idx][oid].add(to_idx)

            for targets_by_oid in lane_out_targets.values():
                if len(targets_by_oid) == 1:
                    only_oid, target_lanes = next(iter(targets_by_oid.items()))
                    excl_pockets_by_edge[only_oid].append(frozenset(target_lanes))

        self._edge_adj = {eid: tuple(sorted(targets)) for eid, targets in adj_sets.items()}
        self._reverse_edge_adj = {eid: tuple(sorted(srcs)) for eid, srcs in rev_sets.items()}
        self._incoming_edge_target_lanes = {
            eid: {src_eid: frozenset(t_set) for src_eid, t_set in src_map.items()}
            for eid, src_map in inc_targets_by_edge.items()
        }
        self._outgoing_edge_source_lanes = {
            eid: {dst_eid: frozenset(s_set) for dst_eid, s_set in dst_map.items()}
            for eid, dst_map in out_sources_by_edge.items()
        }
        self._exclusive_pocket_target_lanes = {
            eid: tuple(dict.fromkeys(p_list))
            for eid, p_list in excl_pockets_by_edge.items()
        }

    def _resolve_passenger_lane_index(self, edge_id: str, lane_index: int) -> int:
        """Resolve a passenger-relative or raw passenger lane index on ``edge_id`` cleanly."""
        if edge_id not in self._edge_num_lanes:
            raise TopologyIntegrityError(
                f"Unknown passenger edge {edge_id!r} in network {self._scenario.network_id!r}.",
                context={"edge_id": edge_id, "network_id": self._scenario.network_id},
            )
        if isinstance(lane_index, bool) or not isinstance(lane_index, int) or lane_index < 0:
            raise ConfigValidationError(
                f"lane_index must be a non-negative int, got {lane_index!r}.",
                context={"edge_id": edge_id, "lane_index": repr(lane_index)},
            )
        pax_lanes = self._passenger_lanes_by_edge.get(edge_id, ())
        if lane_index < len(pax_lanes):
            return int(pax_lanes[lane_index])
        if lane_index < self._edge_num_lanes[edge_id] and lane_index in pax_lanes:
            return int(lane_index)
        raise ConfigValidationError(
            f"lane_index={lane_index} out of bounds for passenger lanes on edge {edge_id!r} "
            f"(num_passenger_lanes={len(pax_lanes)}, total_lanes={self._edge_num_lanes[edge_id]}).",
            context={"edge_id": edge_id, "lane_index": lane_index, "passenger_lanes": list(pax_lanes)},
        )

    def _validate_scenario_road_events(self) -> None:
        for idx, inc in enumerate(self._scenario.incidents):
            for eid in inc.edge_ids:
                for lidx in inc.closed_lane_indices:
                    self._resolve_passenger_lane_index(eid, lidx)
        for idx, cd in enumerate(self._scenario.curb_deliveries):
            if cd.edge_id not in self._edge_num_lanes:
                raise TopologyIntegrityError(
                    f"CurbDeliverySpec[{idx}] references unknown passenger edge {cd.edge_id!r}.",
                    context={"curb_delivery_idx": idx, "edge_id": cd.edge_id},
                )
            self._resolve_passenger_lane_index(cd.edge_id, cd.lane_index)
        for idx, ev in enumerate(self._scenario.emergency_vehicles):
            if ev.from_edge_id is not None and ev.from_edge_id not in self._edge_num_lanes:
                raise TopologyIntegrityError(
                    f"EmergencyVehicleSpec[{idx}] references unknown from_edge_id={ev.from_edge_id!r}.",
                    context={"emergency_idx": idx, "from_edge_id": ev.from_edge_id},
                )
            if ev.to_edge_id is not None and ev.to_edge_id not in self._edge_num_lanes:
                raise TopologyIntegrityError(
                    f"EmergencyVehicleSpec[{idx}] references unknown to_edge_id={ev.to_edge_id!r}.",
                    context={"emergency_idx": idx, "to_edge_id": ev.to_edge_id},
                )

    def _vtype_spec_for(self, vtype_id: str) -> VehicleTypeSpec:
        spec = self._vtype_specs.get(vtype_id)
        if spec is not None:
            return spec
        if vtype_id.startswith("human"):
            return HUMAN_DRIVER_VEHICLE_TYPES[1]
        return self._default_av_vtype

    def _is_vtype_autonomous(self, vtype_id: str) -> bool:
        if vtype_id.startswith("human"):
            return False
        return bool(self._vtype_spec_for(vtype_id).is_autonomous)

    def _is_veh_autonomous(self, veh_id: str) -> bool:
        if veh_id in self._parked_curb_vans:
            return False
        vt = self._veh_vtype_by_id.get(veh_id)
        if vt is None and self._is_active and self._conn is not None:
            if veh_id in self._conn.vehicle.getIDList():
                vt = str(self._conn.vehicle.getTypeID(veh_id))
                self._veh_vtype_by_id[veh_id] = vt
        if vt is None:
            return False
        return self._is_vtype_autonomous(vt)

    def _reset_accumulators(self) -> None:
        self._sim_time = 0.0
        self._step_idx = 0
        self._subscribed_vehs.clear()
        self._veh_vtype_by_id.clear()
        self._parked_curb_vans.clear()
        self._route_cache.clear()
        self._last_source_by_id.clear()
        self._last_reroute_time.clear()

        self._open_lanes_by_edge = dict(self._base_open_lanes)
        self._curb_blockages_by_edge.clear()
        self._runtime_curb_deliveries = [
            _RuntimeCurbDelivery(
                delivery_id=f"sched_curb_{idx:04d}",
                edge_id=cd.edge_id,
                raw_lane_index=self._resolve_passenger_lane_index(cd.edge_id, cd.lane_index),
                start_time_s=cd.start_time_s,
                end_time_s=cd.start_time_s + cd.duration_s,
                stop_pos_fraction=cd.stop_pos_fraction,
                passable_speed_mps=cd.passable_speed_mps,
            )
            for idx, cd in enumerate(self._scenario.curb_deliveries)
        ]
        self._live_roadblocks.clear()
        self._last_closure_signature = None

        self._current_grip_mu = 0.85
        self._current_sensor_range_scale = 1.0
        self._applied_grip_mu = -1.0
        self._live_grip_mu_override = None
        self._has_live_wireless_override = False

        self._live_junction_mode = self._scenario.junction_control_mode
        self._junction_control_modes = {
            jid: self._scenario.junction_control_mode for jid in self._topology.junctions
        }
        self._live_regime = self._scenario.traffic_regime
        self._live_av_share = self._scenario.av_share
        self._live_ped_rate_per_min = self._scenario.pedestrian_rate_per_min
        self._live_jaywalk_prob = self._scenario.jaywalk_prob
        self._live_fleet_vtypes = self._scenario.vehicle_types
        self._has_live_mix_override = False
        self._live_rng = np.random.default_rng(np.random.SeedSequence([self._seed, 909]))
        self._live_curb_counter = 0
        self._live_emerg_counter = 0
        self._live_rush_counter = 0
        self._live_ped_counter = 0

        self._tls_guard_state.clear()
        self._tls_guard_elapsed_s.clear()
        self._parsed_tripinfos = None
        self._parsed_personinfos = None

        self._active_overlapping_veh_pairs.clear()
        self._active_overlapping_ped_pairs.clear()
        self._seen_ped_ids.clear()
        self._completed_ped_ids.clear()
        self._ped_max_wait_s.clear()
        self._ped_timeloss_s.clear()
        self._veh_approach_min_speed.clear()
        self._veh_in_junc_speeds.clear()

        self._total_collisions = 0
        self._total_ped_collisions = 0
        self._total_ped_near_misses = 0
        self._total_teleports = 0
        self._total_emergency_stops = 0
        self._total_emergency_brakes = 0
        self._total_ttc_near_misses = 0
        self._episode_min_ttc_s = 999.0
        self._total_veh_meters = 0.0
        self._total_reroutes = 0
        self._spillback_corridor_seconds = 0.0
        self._co2_mg_by_veh.clear()
        self._total_safety_clamps = 0
        self._total_cbf_clamps = 0
        self._total_control_decisions = 0
        self._total_zero_speed_deadzones = 0
        self._total_v2x_polls_requested = 0
        self._blocked_human_speed_cmds = 0
        self._total_junction_traversals = 0
        self._total_weaving_nonstop = 0
        self._junction_crossing_speeds.clear()
        self._control_latencies_ms.clear()

    def start(self, seed: int | None = None) -> tuple[ObservationBatch, GroundTruthStepRecord]:
        """Explicitly start SUMO, raising :class:`SimulationLifecycleError` if already active."""
        if self._is_active:
            raise SimulationLifecycleError(
                "SumoSimulationAdapter.start() called while simulation is already active; "
                "call close() first or use reset().",
                context={"scenario_id": self._scenario.scenario_id, "backend": self._backend_name},
            )
        return self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> tuple[ObservationBatch, GroundTruthStepRecord]:
        """Launch a fresh deterministic SUMO episode for ``seed`` and advance to first step."""
        global _ACTIVE_LIBSUMO_INSTANCE, _TRACI_LABEL_COUNTER

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ConfigValidationError(
                    f"reset(seed=...) requires a non-negative int, got {seed!r}.",
                    context={"seed": repr(seed)},
                )
            self._seed = seed

        if self._backend_name == "libsumo":
            if _ACTIVE_LIBSUMO_INSTANCE is not None and _ACTIVE_LIBSUMO_INSTANCE is not self:
                raise SimulationLifecycleError(
                    "Cannot start a second libsumo SumoSimulationAdapter while another instance is active "
                    "in the same process (libsumo is a process-global C++ singleton).",
                    context={
                        "active_scenario": _ACTIVE_LIBSUMO_INSTANCE._scenario.scenario_id,
                        "requested_scenario": self._scenario.scenario_id,
                    },
                )

        if self._is_active:
            self.close()

        self._reset_accumulators()
        self._obs_channel.reset(self._seed)

        if self._explicit_work_dir is not None:
            run_dir = self._explicit_work_dir / f"{self._scenario.scenario_id}_seed{self._seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir_obj = tempfile.TemporaryDirectory(
                prefix=f"sumo_{self._scenario.scenario_id}_s{self._seed}_"
            )
            run_dir = Path(self._temp_dir_obj.name)

        rou_path, scheduled_departs = generate_episode_routes(
            self._scenario,
            self._seed,
            run_dir,
            topology=self._topology,
            repo_root=self._repo_root,
        )
        self._scheduled_departs = scheduled_departs
        self._scheduled_vtypes.clear()
        self._scheduled_ped_departs.clear()

        routed_root = ET.parse(rou_path).getroot()
        for v_el in routed_root.findall("vehicle"):
            vid = v_el.attrib.get("id", "")
            vt = v_el.attrib.get("type", "av_sedan")
            if vid:
                self._scheduled_vtypes[vid] = vt
                self._veh_vtype_by_id[vid] = vt
        for p_el in routed_root.findall("person"):
            pid = p_el.attrib.get("id", "")
            pdep = float(p_el.attrib.get("depart", "0.0"))
            ptype = p_el.attrib.get("type", "ped_compliant")
            if pid:
                self._scheduled_ped_departs[pid] = (pdep, ptype == "ped_jaywalk" or "_jw_" in pid)

        self._tripinfo_xml_path = run_dir / f"{self._scenario.scenario_id}_seed{self._seed}.tripinfo.xml"

        sumo_cmd = [
            str(self._sumo_bin_dir / "sumo"),
            "--net-file",
            str(self._net_xml_path),
            "--route-files",
            str(rou_path),
            "--step-length",
            f"{self._scenario.step_length_s:.4f}",
            "--seed",
            str(self._seed),
            "--pedestrian.model",
            "striping",
            "--collision.check-junctions",
            "true",
            "--collision.action",
            "warn",
            "--time-to-teleport",
            "-1",
            "--tripinfo-output",
            str(self._tripinfo_xml_path),
            "--tripinfo-output.write-unfinished",
            "true",
            "--tripinfo-output.write-undeparted",
            "true",
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]

        self._episode_start_wall = time.perf_counter()
        if self._backend_name == "libsumo":
            self._backend_mod.start(sumo_cmd)
            self._conn = self._backend_mod
            _ACTIVE_LIBSUMO_INSTANCE = self
        else:
            _TRACI_LABEL_COUNTER += 1
            label = f"swarm_traci_{self._scenario.scenario_id}_{_TRACI_LABEL_COUNTER}"
            self._backend_mod.start(sumo_cmd, label=label)
            self._traci_label = label
            self._conn = self._backend_mod.getConnection(label)

        self._is_active = True

        try:
            for lid in self._base_lane_max_speed:
                self._base_lane_disallowed[lid] = tuple(self._conn.lane.getDisallowed(lid))

            tls_ids = tuple(self._conn.trafficlight.getIDList())
            target_prog = "fixed" if self._policy_name == "fixed_signal" else "0"
            min_hold = self._control_config.tls_min_green_hold_s
            for tls_id in tls_ids:
                avail_progs = {
                    str(lg.programID)
                    for lg in self._conn.trafficlight.getAllProgramLogics(tls_id)
                }
                if target_prog in avail_progs:
                    self._conn.trafficlight.setProgram(tls_id, target_prog)
                ryg = str(self._conn.trafficlight.getRedYellowGreenState(tls_id))
                self._tls_guard_state[tls_id] = [_normalize_ryg_char(c) for c in ryg]
                self._tls_guard_elapsed_s[tls_id] = np.full((len(ryg),), min_hold, dtype=np.float64)

            if self._scenario.junction_control_mode == "unregulated" and tls_ids:
                self.set_junction_control_mode("unregulated")

            self._sync_environment_events(0.0)

            self._conn.simulationStep()
            self._step_idx = 1
            self._sim_time = float(self._conn.simulation.getTime())
            self._sync_environment_events(self._sim_time)

            obs_batch, gt_record = self._collect_step_outputs(reroutes_applied=0, v2x_sent=0)
        except Exception as exc:
            _LOGGER.error("SUMO reset failed after startup: %s", exc)
            self.close()
            raise

        update_crash_context(
            scenario_id=self._scenario.scenario_id,
            policy_name=self._policy_name,
            seed=self._seed,
            sim_time=self._sim_time,
            step_idx=self._step_idx,
            active_veh_count=len(obs_batch.active_veh_ids),
        )
        return obs_batch, gt_record

    def _can_disallow_lane_safely(self, eid: str, trial_open_lanes: set[int]) -> bool:
        """Verify passenger connectivity stays legal for all incoming/outgoing edges and turn pockets."""
        if not trial_open_lanes:
            return False
        for target_lanes in self._incoming_edge_target_lanes.get(eid, {}).values():
            if target_lanes.isdisjoint(trial_open_lanes):
                return False
        for source_lanes in self._outgoing_edge_source_lanes.get(eid, {}).values():
            if source_lanes.isdisjoint(trial_open_lanes):
                return False
        for pocket_targets in self._exclusive_pocket_target_lanes.get(eid, ()):
            if pocket_targets.isdisjoint(trial_open_lanes):
                return False
        return True

    def _sync_weather_physics(self, sim_time: float) -> None:
        """Apply physical tire-road friction ``grip_mu`` deceleration scaling to SUMO vTypes & vehicles."""
        w = self._scenario.weather
        if self._live_grip_mu_override is not None:
            mu = float(self._live_grip_mu_override)
            r_scale = 1.0 if mu >= 0.75 else (0.90 if mu >= 0.50 else 0.78)
        elif w.start_time_s <= sim_time and (w.end_time_s is None or sim_time < w.end_time_s):
            mu = float(w.grip_mu)
            r_scale = float(w.sensor_range_scale)
        else:
            mu = 0.85
            r_scale = 1.0

        self._current_grip_mu = mu
        self._current_sensor_range_scale = r_scale

        if abs(mu - self._applied_grip_mu) <= 1e-5:
            return

        ratio = min(1.15, mu / 0.85)
        known_sumo_vtypes = set(self._conn.vehicletype.getIDList())
        for vt_id, vt_spec in self._vtype_specs.items():
            if vt_id in known_sumo_vtypes:
                eff_dec = max(0.60, vt_spec.decel_mps2 * ratio)
                eff_emg = max(1.20, vt_spec.emergency_decel_mps2 * ratio)
                self._conn.vehicletype.setDecel(vt_id, eff_dec)
                self._conn.vehicletype.setEmergencyDecel(vt_id, eff_emg)

        for vid in self._conn.vehicle.getIDList():
            vt_spec = self._vtype_spec_for(self._veh_vtype_by_id.get(str(vid), "av_sedan"))
            self._conn.vehicle.setDecel(vid, max(0.60, vt_spec.decel_mps2 * ratio))
            self._conn.vehicle.setEmergencyDecel(vid, max(1.20, vt_spec.emergency_decel_mps2 * ratio))

        self._applied_grip_mu = mu

    def _sync_wireless_bursts(self, sim_time: float) -> None:
        """Synchronize scheduled urban-canyon wireless dropout bursts unless overridden live."""
        if self._has_live_wireless_override:
            return
        active_bursts = [
            b for b in self._scenario.wireless_bursts if b.start_time_s <= sim_time < b.end_time_s
        ]
        if active_bursts:
            max_v2x = max(b.v2x_dropout_prob for b in active_bursts)
            max_sen = max(b.sensor_dropout_prob for b in active_bursts)
            self._obs_channel.set_wireless_overrides(
                v2x_dropout_prob=max_v2x,
                sensor_dropout_prob=max_sen,
                burst_active=True,
            )
        else:
            self._obs_channel.set_wireless_overrides(burst_active=False)

    def _try_spawn_curb_van(self, cd: _RuntimeCurbDelivery) -> None:
        """Attempt to place a physical stopped delivery van on ``cd.edge_id`` for 3D realism."""
        if cd.spawn_attempted or self._conn is None:
            return
        cd.spawn_attempted = True
        eid = cd.edge_id
        if not self._base_lane_allows_delivery.get((eid, cd.raw_lane_index), False):
            cd.spawned_veh_id = None
            return
        lane_id = f"{eid}_{cd.raw_lane_index}"
        lane_len = self._lane_lengths.get(lane_id, 40.0)
        if lane_len < 18.0:
            return
        stop_pos = float(np.clip(cd.stop_pos_fraction * lane_len, 12.0, lane_len - 2.0))
        depart_pos = max(7.0, stop_pos - 4.0)
        # Verify target curb berth is physically unoccupied before placing stopped delivery van
        for occ_vid in self._conn.lane.getLastStepVehicleIDs(lane_id):
            occ_pos = float(self._conn.vehicle.getLanePosition(occ_vid))
            if depart_pos - 12.0 <= occ_pos <= stop_pos + 10.0:
                cd.spawned_veh_id = None
                return

        dur = max(1.0, cd.end_time_s - self._sim_time)
        van_id = f"curb_van_{cd.delivery_id}"
        route_id = f"route_{van_id}"
        self._conn.route.add(route_id, [eid])
        self._conn.vehicle.add(
            van_id,
            route_id,
            typeID="curb_parked_van",
            depart="now",
            departLane=str(cd.raw_lane_index),
            departPos=f"{depart_pos:.2f}",
            departSpeed="0",
        )
        self._conn.vehicle.setStop(
            van_id,
            eid,
            pos=stop_pos,
            laneIndex=cd.raw_lane_index,
            duration=dur,
        )
        self._conn.vehicle.setSignals(van_id, 3)  # Hazard blinkers
        self._parked_curb_vans.add(van_id)
        self._veh_vtype_by_id[van_id] = "curb_parked_van"
        cd.spawned_veh_id = van_id

    def _sync_road_closures_and_curbs(self, sim_time: float) -> None:
        """Synchronize scheduled incidents, curb deliveries, and live roadblocks in SUMO."""
        active_inc_indices = tuple(
            idx
            for idx, inc in enumerate(self._scenario.incidents)
            if inc.start_time_s <= sim_time < inc.end_time_s
        )
        active_curbs = [
            cd for cd in self._runtime_curb_deliveries if cd.start_time_s <= sim_time < cd.end_time_s
        ]
        for cd in active_curbs:
            if not cd.spawn_attempted and sim_time > 0.0:
                self._try_spawn_curb_van(cd)

        self._curb_blockages_by_edge = {cd.edge_id: float(cd.stop_pos_fraction) for cd in active_curbs}

        sig = (
            active_inc_indices,
            tuple((cd.delivery_id, cd.edge_id, cd.raw_lane_index) for cd in active_curbs),
            tuple(sorted(self._live_roadblocks)),
        )
        if sig == self._last_closure_signature:
            return

        closed_lanes_by_edge: dict[str, set[int]] = defaultdict(set)
        closed_lane_speed_by_edge: dict[tuple[str, int], float] = {}
        speed_override_by_edge: dict[str, float] = {}

        affected_edges: set[str] = set()
        for inc in self._scenario.incidents:
            affected_edges.update(inc.edge_ids)
        for cd in self._runtime_curb_deliveries:
            affected_edges.add(cd.edge_id)
        if self._last_closure_signature is not None:
            for prev_eid, _ in self._last_closure_signature[2]:
                affected_edges.add(prev_eid)
        for rb_eid, _ in self._live_roadblocks:
            affected_edges.add(rb_eid)

        for idx in active_inc_indices:
            inc = self._scenario.incidents[idx]
            bottleneck_spd = max(0.8, float(inc.reduced_speed_mps)) if inc.reduced_speed_mps is not None else 0.8
            for eid in inc.edge_ids:
                for req_lidx in inc.closed_lane_indices:
                    raw_lidx = self._resolve_passenger_lane_index(eid, req_lidx)
                    closed_lanes_by_edge[eid].add(raw_lidx)
                    prev_b = closed_lane_speed_by_edge.get((eid, raw_lidx), bottleneck_spd)
                    closed_lane_speed_by_edge[(eid, raw_lidx)] = min(prev_b, bottleneck_spd)
                if inc.reduced_speed_mps is not None:
                    prev_spd = speed_override_by_edge.get(eid, self._base_edge_max_speed[eid])
                    speed_override_by_edge[eid] = min(prev_spd, float(inc.reduced_speed_mps))

        for cd in active_curbs:
            eid = cd.edge_id
            raw_lidx = cd.raw_lane_index
            closed_lanes_by_edge[eid].add(raw_lidx)
            c_spd = max(0.8, float(cd.passable_speed_mps)) if cd.passable_speed_mps > 0.0 else 0.8
            closed_lane_speed_by_edge[(eid, raw_lidx)] = min(
                closed_lane_speed_by_edge.get((eid, raw_lidx), c_spd),
                c_spd,
            )
            if cd.passable_speed_mps > 0.0:
                prev_spd = speed_override_by_edge.get(eid, self._base_edge_max_speed[eid])
                speed_override_by_edge[eid] = min(prev_spd, max(2.0, float(cd.passable_speed_mps) * 1.35))

        for rb_eid, rb_raw_lidx in self._live_roadblocks:
            closed_lanes_by_edge[rb_eid].add(rb_raw_lidx)
            closed_lane_speed_by_edge[(rb_eid, rb_raw_lidx)] = 0.8

        for eid in sorted(affected_edges):
            n_lanes = self._edge_num_lanes[eid]
            closed_set = closed_lanes_by_edge.get(eid, set())
            target_spd = speed_override_by_edge.get(eid, self._base_edge_max_speed[eid])
            self._conn.edge.setMaxSpeed(eid, float(target_spd))

            physically_open = {
                lidx for lidx in range(n_lanes) if self._base_lane_allows_passenger.get((eid, lidx), False)
            }
            open_count = 0
            for lidx in range(n_lanes):
                lane_id = f"{eid}_{lidx}"
                base_disallowed = list(self._base_lane_disallowed.get(lane_id, ()))
                base_allows = self._base_lane_allows_passenger.get((eid, lidx), False)
                lane_open_spd = float(
                    speed_override_by_edge.get(eid, self._base_lane_max_speed.get(lane_id, target_spd))
                    if base_allows
                    else self._base_lane_max_speed.get(lane_id, target_spd)
                )
                if lidx in closed_set and base_allows:
                    trial_open = physically_open - {lidx}
                    if self._can_disallow_lane_safely(eid, trial_open):
                        physically_open = trial_open
                        dis_list = sorted(set(base_disallowed) | {"passenger"})
                        self._conn.lane.setDisallowed(lane_id, dis_list)
                        self._conn.lane.setMaxSpeed(lane_id, lane_open_spd)
                    else:
                        self._conn.lane.setDisallowed(lane_id, base_disallowed)
                        inc_lane_spd = max(0.8, closed_lane_speed_by_edge.get((eid, lidx), 0.8))
                        self._conn.lane.setMaxSpeed(lane_id, float(inc_lane_spd))
                else:
                    self._conn.lane.setDisallowed(lane_id, base_disallowed)
                    self._conn.lane.setMaxSpeed(lane_id, lane_open_spd)
                    if base_allows:
                        open_count += 1
            self._open_lanes_by_edge[eid] = open_count

        self._last_closure_signature = sig

    def _sync_environment_events(self, sim_time: float) -> None:
        self._sync_weather_physics(sim_time)
        self._sync_wireless_bursts(sim_time)
        self._sync_road_closures_and_curbs(sim_time)

    # =========================================================================
    # LiveGodModeAdapterProtocol Implementation (8 Live Runtime Mutations)
    # =========================================================================

    def set_junction_control_mode(self, mode: JunctionControlMode) -> None:
        """Toggle live junctions between ``'regulated'`` signals and ``'unregulated'`` signal-free weaving."""
        if mode not in JUNCTION_CONTROL_MODES:
            raise ConfigValidationError(
                f"Invalid JunctionControlMode {mode!r}; expected {list(JUNCTION_CONTROL_MODES)}.",
                context={"mode": mode},
            )
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("set_junction_control_mode called while adapter is inactive.")

        self._live_junction_mode = mode
        for jid in self._junction_control_modes:
            self._junction_control_modes[jid] = mode

        tls_ids = tuple(self._conn.trafficlight.getIDList())
        target_prog = "fixed" if self._policy_name == "fixed_signal" else "0"
        min_hold = self._control_config.tls_min_green_hold_s

        for tls_id in tls_ids:
            cur_ryg = str(self._conn.trafficlight.getRedYellowGreenState(tls_id))
            n_links = len(cur_ryg)
            if mode == "unregulated":
                # Uppercase 'O' switches off signal priority completely (equal unregulated pass, zero red/stop)
                self._conn.trafficlight.setRedYellowGreenState(tls_id, "O" * n_links)
            else:
                avail_progs = {
                    str(lg.programID)
                    for lg in self._conn.trafficlight.getAllProgramLogics(tls_id)
                }
                if target_prog in avail_progs:
                    self._conn.trafficlight.setProgram(tls_id, target_prog)
                ryg = str(self._conn.trafficlight.getRedYellowGreenState(tls_id))
                self._tls_guard_state[tls_id] = [_normalize_ryg_char(c) for c in ryg]
                self._tls_guard_elapsed_s[tls_id] = np.full((len(ryg),), min_hold, dtype=np.float64)

    def set_traffic_mix(
        self,
        *,
        regime: TrafficRegime | None = None,
        av_share: float | None = None,
        pedestrian_rate_per_min: float | None = None,
        jaywalk_prob: float | None = None,
    ) -> None:
        """Mutate live AV/human fleet autonomy mix and pedestrian/jaywalking arrival rates."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("set_traffic_mix called while adapter is inactive.")

        new_regime = regime if regime is not None else self._live_regime
        if new_regime not in TRAFFIC_REGIMES:
            raise ConfigValidationError(f"Unknown traffic_regime {new_regime!r}.")

        if av_share is not None:
            require_finite(av_share, "av_share")
            new_av = float(av_share)
            if new_av < 0.0 or new_av > 1.0:
                raise ConfigValidationError(f"av_share must lie in [0, 1], got {new_av}.")
            if new_av < 1.0 - 1e-6 and regime is None and new_regime != "mixed_human_av_peds":
                new_regime = "mixed_human_av_peds"
        else:
            new_av = 1.0 if new_regime in ("pure_av_no_peds", "pure_av_with_peds") else self._live_av_share

        if new_regime in ("pure_av_no_peds", "pure_av_with_peds"):
            new_av = 1.0

        if pedestrian_rate_per_min is not None:
            require_finite(pedestrian_rate_per_min, "pedestrian_rate_per_min")
            new_ped_rate = float(pedestrian_rate_per_min)
            if new_ped_rate < 0.0:
                raise ConfigValidationError("pedestrian_rate_per_min must be >= 0.")
        else:
            if new_regime == "pure_av_no_peds":
                new_ped_rate = 0.0
            elif new_regime == "pure_av_with_peds" and self._live_ped_rate_per_min <= 0.0:
                new_ped_rate = 30.0
            else:
                new_ped_rate = self._live_ped_rate_per_min

        if new_regime == "pure_av_no_peds":
            new_ped_rate = 0.0

        if jaywalk_prob is not None:
            require_finite(jaywalk_prob, "jaywalk_prob")
            new_jw = float(jaywalk_prob)
            if new_jw < 0.0 or new_jw >= 1.0:
                raise ConfigValidationError("jaywalk_prob must lie in [0, 1).")
        else:
            new_jw = 0.0 if new_regime == "pure_av_no_peds" else self._live_jaywalk_prob

        self._live_regime = new_regime
        self._live_av_share = new_av
        self._live_ped_rate_per_min = new_ped_rate
        self._live_jaywalk_prob = new_jw
        self._live_fleet_vtypes = build_regime_vehicle_types(new_regime, av_share=new_av)
        self._has_live_mix_override = True

    def set_lane_roadblock(
        self,
        edge_id: str,
        lane_index: int = 0,
        *,
        blocked: bool = True,
    ) -> None:
        """Add or clear a live physical lane roadblock on ``edge_id``."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("set_lane_roadblock called while adapter is inactive.")
        raw_lidx = self._resolve_passenger_lane_index(edge_id, lane_index)
        if blocked:
            self._live_roadblocks.add((edge_id, raw_lidx))
        else:
            self._live_roadblocks.discard((edge_id, raw_lidx))
        self._sync_road_closures_and_curbs(self._sim_time)

    def spawn_curb_delivery(
        self,
        edge_id: str,
        lane_index: int = 0,
        duration_s: float = 52.0,
    ) -> str:
        """Spawn a commercial curb-lane delivery stop & blockage on ``edge_id``, returning delivery ID."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("spawn_curb_delivery called while adapter is inactive.")
        require_finite(duration_s, "duration_s")
        if duration_s <= 0.0:
            raise ConfigValidationError(f"duration_s must be > 0, got {duration_s}.")
        raw_lidx = self._resolve_passenger_lane_index(edge_id, lane_index)
        deliv_id = f"live_curb_{self._live_curb_counter:04d}"
        self._live_curb_counter += 1
        cd = _RuntimeCurbDelivery(
            delivery_id=deliv_id,
            edge_id=edge_id,
            raw_lane_index=raw_lidx,
            start_time_s=self._sim_time,
            end_time_s=self._sim_time + float(duration_s),
            stop_pos_fraction=0.55,
            passable_speed_mps=4.5,
        )
        self._runtime_curb_deliveries.append(cd)
        self._sync_road_closures_and_curbs(self._sim_time)
        return deliv_id

    def _shortest_passenger_edge_chain(self, src_edge: str, dst_edge: str) -> list[str]:
        dist_map, next_hop = self._compute_reverse_shortest_paths(dst_edge, self._edge_free_tt)
        if src_edge not in dist_map:
            return []
        chain = [src_edge]
        cur = src_edge
        max_hops = len(self._edge_free_tt) + 2
        while cur != dst_edge and len(chain) <= max_hops:
            nxt = next_hop.get(cur)
            if nxt is None:
                return []
            chain.append(nxt)
            cur = nxt
        return chain if chain[-1] == dst_edge else []

    def dispatch_emergency_vehicle(
        self,
        from_edge_id: str | None = None,
        to_edge_id: str | None = None,
    ) -> str:
        """Dispatch a live priority emergency vehicle with active siren beacon, returning ``veh_id``."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("dispatch_emergency_vehicle called while adapter is inactive.")

        if from_edge_id is not None and from_edge_id not in self._edge_free_tt:
            raise TopologyIntegrityError(f"Unknown from_edge_id={from_edge_id!r}.")
        if to_edge_id is not None and to_edge_id not in self._edge_free_tt:
            raise TopologyIntegrityError(f"Unknown to_edge_id={to_edge_id!r}.")

        src_candidates = [from_edge_id] if from_edge_id is not None else list(self._entry_edges)
        self._live_rng.shuffle(src_candidates)

        chosen_chain: list[str] = []
        for cand_src in src_candidates[:12]:
            sx, sy = self._edge_coords_from[cand_src]
            dst_cands = (
                [to_edge_id]
                if to_edge_id is not None
                else sorted(
                    [e for e in self._exit_edges if e != cand_src],
                    key=lambda e: math.hypot(self._edge_coords_to[e][0] - sx, self._edge_coords_to[e][1] - sy),
                    reverse=True,
                )
            )
            for cand_dst in dst_cands[:8]:
                chain = self._shortest_passenger_edge_chain(cand_src, cand_dst)
                if len(chain) >= 2:
                    chosen_chain = chain
                    break
            if chosen_chain:
                break

        if not chosen_chain:
            raise RoutingIntegrityError(
                "Unable to find a connected passenger route for live emergency vehicle dispatch.",
                context={"from_edge_id": from_edge_id, "to_edge_id": to_edge_id},
            )

        veh_id = f"emerg_live_{self._live_emerg_counter:04d}"
        route_id = f"route_{veh_id}"
        self._live_emerg_counter += 1
        self._conn.route.add(route_id, chosen_chain)
        self._conn.vehicle.add(
            veh_id,
            route_id,
            typeID="av_emergency",
            depart="now",
            departLane="best",
            departSpeed="max",
        )
        self._veh_vtype_by_id[veh_id] = "av_emergency"
        self._route_cache[veh_id] = tuple(chosen_chain)
        return veh_id

    def set_weather_grip(self, grip_mu: float) -> None:
        """Update live tire-road friction ``grip_mu in [0.15, 1.20]`` and rescale SUMO braking limits."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("set_weather_grip called while adapter is inactive.")
        require_finite(grip_mu, "grip_mu")
        mu = float(grip_mu)
        if mu < 0.15 or mu > 1.20:
            raise ConfigValidationError(f"grip_mu must lie in [0.15, 1.20], got {mu}.")
        self._live_grip_mu_override = mu
        self._sync_weather_physics(self._sim_time)

    def set_wireless_dropout(
        self,
        *,
        v2x_dropout_prob: float | None = None,
        sensor_dropout_prob: float | None = None,
        burst_active: bool | None = None,
    ) -> None:
        """Mutate live V2X packet loss, roadside sensor dropout, or urban-canyon burst state."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("set_wireless_dropout called while adapter is inactive.")
        for pname, pval in (("v2x_dropout_prob", v2x_dropout_prob), ("sensor_dropout_prob", sensor_dropout_prob)):
            if pval is not None:
                require_finite(pval, pname)
                if float(pval) < 0.0 or float(pval) >= 1.0:
                    raise ConfigValidationError(f"{pname} must lie in [0, 1), got {pval}.")
        self._has_live_wireless_override = True
        self._obs_channel.set_wireless_overrides(
            v2x_dropout_prob=v2x_dropout_prob,
            sensor_dropout_prob=sensor_dropout_prob,
            burst_active=burst_active,
        )

    def trigger_rush_wave(self, count: int = 12) -> int:
        """Inject a burst of ``count`` connected commuter vehicles matching the active fleet mix."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError("trigger_rush_wave called while adapter is inactive.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ConfigValidationError(f"trigger_rush_wave requires count >= 1, got {count!r}.")

        fleet = self._live_fleet_vtypes
        shares = np.array([vt.share for vt in fleet], dtype=np.float64)
        shares /= shares.sum()

        spawned = 0
        attempts = 0
        while spawned < count and attempts < count * 5:
            attempts += 1
            src_eid = self._entry_edges[int(self._live_rng.integers(len(self._entry_edges)))]
            dst_eid = self._exit_edges[int(self._live_rng.integers(len(self._exit_edges)))]
            if src_eid == dst_eid:
                continue
            chain = self._shortest_passenger_edge_chain(src_eid, dst_eid)
            if len(chain) < 2:
                continue
            vt_spec = fleet[int(self._live_rng.choice(len(fleet), p=shares))]
            vid = f"rush_{self._live_rush_counter:04d}"
            rid = f"route_{vid}"
            self._live_rush_counter += 1
            self._conn.route.add(rid, chain)
            self._conn.vehicle.add(
                vid,
                rid,
                typeID=vt_spec.vtype_id,
                depart="now",
                departLane="best",
                departSpeed="max",
            )
            self._veh_vtype_by_id[vid] = vt_spec.vtype_id
            self._route_cache[vid] = tuple(chain)
            spawned += 1
        return spawned

    def _step_live_pedestrian_injections(self, dt: float) -> None:
        """Spawn incremental live pedestrians when God-Mode increases pedestrian rate above baseline."""
        if not self._has_live_mix_override or len(self._pedestrian_edges) < 2:
            return
        extra_rate_per_s = max(
            0.0, (self._live_ped_rate_per_min - self._scenario.pedestrian_rate_per_min) / 60.0
        )
        if extra_rate_per_s <= 1e-6:
            return
        n_new = int(self._live_rng.poisson(extra_rate_per_s * dt))
        ped_cfg = self._scenario.pedestrian
        for _ in range(n_new):
            p_src = self._pedestrian_edges[int(self._live_rng.integers(len(self._pedestrian_edges)))]
            sx, sy = self._edge_coords_to.get(p_src, (0.0, 0.0))
            near_dsts = [
                e
                for e in self._pedestrian_edges
                if e != p_src
                and 50.0 <= math.hypot(self._edge_coords_from[e][0] - sx, self._edge_coords_from[e][1] - sy) <= 260.0
            ]
            if not near_dsts:
                near_dsts = [e for e in self._pedestrian_edges if e != p_src]
            p_dst = near_dsts[int(self._live_rng.integers(len(near_dsts)))]
            is_jw = float(self._live_rng.random()) < self._live_jaywalk_prob
            ptype = "ped_jaywalk" if is_jw else "ped_compliant"
            base_v = float(
                np.clip(
                    self._live_rng.normal(ped_cfg.walk_speed_mean_mps, ped_cfg.walk_speed_std_mps),
                    ped_cfg.walk_speed_min_mps,
                    ped_cfg.walk_speed_max_mps,
                )
            )
            walk_v = base_v * (ped_cfg.jaywalk_speed_multiplier if is_jw else 1.0)
            stages = self._conn.simulation.findIntermodalRoute(p_src, p_dst, pType=ptype)
            walk_edges = [list(st.edges) for st in stages if int(st.type) == 2 and st.edges]
            if not walk_edges:
                continue
            first_e = walk_edges[0][0]
            last_e = walk_edges[0][-1]
            first_len = self._lane_lengths.get(f"{first_e}_0", 0.0)
            last_len = self._lane_lengths.get(f"{last_e}_0", 0.0)
            if first_len < 5.0 or last_len < 5.0:
                continue
            pid = f"ped_live_{'jw_' if is_jw else ''}{self._live_ped_counter:04d}"
            self._live_ped_counter += 1
            arr_pos = min(15.0, 0.5 * last_len)
            self._conn.person.add(
                pid,
                first_e,
                pos=2.0,
                depart=self._tc.DEPARTFLAG_NOW,
                typeID=ptype,
            )
            self._conn.person.appendWalkingStage(pid, walk_edges[0], arrivalPos=arr_pos, speed=walk_v)

    # =========================================================================
    # TLS Guard, Rerouting, Step Execution, & Telemetry Collection
    # =========================================================================

    def _apply_tls_guard(self, desired_greens: Mapping[str, Any], dt: float) -> None:
        """Enforce ``3.0s`` yellow clearance transition before granting conflicting foe links."""
        min_green = self._control_config.tls_min_green_hold_s
        yellow_dur = self._control_config.tls_yellow_clearance_s

        for tls_id, req_links_raw in desired_greens.items():
            junc = self._tls_to_junction.get(tls_id)
            if junc is None or tls_id not in self._tls_guard_state:
                raise TopologyIntegrityError(
                    f"Controller requested TLS state for unknown tls_id={tls_id!r}.",
                    context={"tls_id": tls_id, "known_tls_ids": sorted(self._tls_to_junction)},
                )

            # If junction is currently in live unregulated signal-free mode, keep TLS switched off ('O')
            if self._junction_control_modes.get(junc.junction_id) == "unregulated":
                continue

            n_links = junc.num_tls_links
            req_links: set[int] = set()
            for l_idx in req_links_raw:
                if isinstance(l_idx, bool) or not isinstance(l_idx, int) or l_idx < 0 or l_idx >= n_links:
                    raise TopologyIntegrityError(
                        f"Invalid TLS link index {l_idx!r} for tls_id={tls_id!r} (num_tls_links={n_links}).",
                        context={"tls_id": tls_id, "link_index": repr(l_idx), "num_tls_links": n_links},
                    )
                req_links.add(l_idx)

            ordered_req = sorted(req_links)
            foe_mat = self._tls_foe_matrices[tls_id]
            for i_pos, l1 in enumerate(ordered_req):
                for l2 in ordered_req[i_pos + 1 :]:
                    if bool(foe_mat[l1, l2]):
                        raise TopologyIntegrityError(
                            f"Conflicting simultaneous green links ({l1}, {l2}) requested at tls_id={tls_id!r}.",
                            context={"tls_id": tls_id, "conflicting_pair": [l1, l2], "desired": ordered_req},
                        )

            cur_state = self._tls_guard_state[tls_id]
            elapsed = self._tls_guard_elapsed_s[tls_id]
            elapsed += dt
            foes_of = self._tls_foe_lists[tls_id]

            for l_idx in range(n_links):
                if cur_state[l_idx] == "y" and float(elapsed[l_idx]) >= yellow_dur - 1e-9:
                    cur_state[l_idx] = "r"
                    elapsed[l_idx] = 0.0

            for l_idx in range(n_links):
                if cur_state[l_idx] == "G" and l_idx not in req_links:
                    if float(elapsed[l_idx]) >= min_green - 1e-9:
                        cur_state[l_idx] = "y"
                        elapsed[l_idx] = 0.0

            for l_idx in ordered_req:
                if cur_state[l_idx] == "r":
                    if all(cur_state[foe_idx] == "r" for foe_idx in foes_of[l_idx]):
                        cur_state[l_idx] = "G"
                        elapsed[l_idx] = 0.0

            self._conn.trafficlight.setRedYellowGreenState(tls_id, "".join(cur_state))

    def validate_and_apply_route(self, veh_id: str, new_edges: Sequence[str]) -> None:
        """Strictly validate passenger connectivity of ``new_edges`` and apply ``vehicle.setRoute``."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError(
                "validate_and_apply_route called when SumoSimulationAdapter is not active.",
                context={"veh_id": veh_id},
            )
        if not new_edges:
            raise RoutingIntegrityError(
                f"Cannot assign empty route to vehicle {veh_id!r}.",
                context={"veh_id": veh_id},
            )

        active_ids = set(self._conn.vehicle.getIDList())
        if veh_id not in active_ids:
            raise RoutingIntegrityError(
                f"Cannot reroute non-active vehicle {veh_id!r}.",
                context={"veh_id": veh_id},
            )

        if not self._is_veh_autonomous(veh_id):
            raise CausalityFirewallError(
                f"Cannot reroute human-driven vehicle {veh_id!r}: human destinations and routes are uncontrollable.",
                context={"veh_id": veh_id},
            )

        current_road = str(self._conn.vehicle.getRoadID(veh_id))
        if current_road.startswith(":"):
            raise RoutingIntegrityError(
                f"Cannot reroute vehicle {veh_id!r} while inside internal junction edge {current_road!r}.",
                context={"veh_id": veh_id, "current_road": current_road},
            )

        current_route = tuple(self._conn.vehicle.getRoute(veh_id))
        if not current_route:
            raise RoutingIntegrityError(
                f"Vehicle {veh_id!r} has an empty existing route in SUMO.",
                context={"veh_id": veh_id},
            )
        route_goal = current_route[-1]

        edge_chain = [str(e) for e in new_edges]
        if edge_chain[0] != current_road:
            raise RoutingIntegrityError(
                f"New route for {veh_id!r} must start at current road {current_road!r}, got {edge_chain[0]!r}.",
                context={"veh_id": veh_id, "current_road": current_road, "new_start": edge_chain[0]},
            )
        if edge_chain[-1] != route_goal:
            raise RoutingIntegrityError(
                f"New route for {veh_id!r} must preserve destination {route_goal!r}, got {edge_chain[-1]!r}.",
                context={"veh_id": veh_id, "expected_goal": route_goal, "new_goal": edge_chain[-1]},
            )

        for idx, eid in enumerate(edge_chain):
            if eid not in self._edge_adj:
                raise RoutingIntegrityError(
                    f"Route for {veh_id!r} contains unknown or non-passenger edge {eid!r} at index {idx}.",
                    context={"veh_id": veh_id, "edge_id": eid, "index": idx},
                )
            if idx + 1 < len(edge_chain):
                nxt = edge_chain[idx + 1]
                if nxt not in self._edge_adj[eid]:
                    raise RoutingIntegrityError(
                        f"Disconnected passenger edge transition {eid!r} -> {nxt!r} in route for {veh_id!r}.",
                        context={"veh_id": veh_id, "from_edge": eid, "to_edge": nxt, "route": edge_chain},
                    )

        try:
            self._conn.vehicle.setRoute(veh_id, edge_chain)
        except Exception as exc:
            _LOGGER.error("SUMO setRoute failed for %s on %s: %s", veh_id, edge_chain, exc)
            raise RoutingIntegrityError(
                f"SUMO rejected route assignment for {veh_id!r}: {exc}",
                context={"veh_id": veh_id, "route": edge_chain},
            ) from exc

        r_idx = max(0, int(self._conn.vehicle.getRouteIndex(veh_id)))
        prefix = current_route[:r_idx] if r_idx <= len(current_route) else ()
        self._route_cache[veh_id] = tuple(prefix) + tuple(edge_chain)

    def _compute_reverse_shortest_paths(
        self,
        goal_edge: str,
        edge_costs: Mapping[str, float],
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Run backward Dijkstra from ``goal_edge`` over passenger-open edges."""
        dist: dict[str, float] = {goal_edge: float(edge_costs[goal_edge])}
        next_hop: dict[str, str] = {}
        pq: list[tuple[float, str]] = [(dist[goal_edge], goal_edge)]

        while pq:
            d_cur, cur = heapq.heappop(pq)
            if d_cur > dist.get(cur, math.inf) + 1e-12:
                continue
            for pred in self._reverse_edge_adj.get(cur, ()):
                step_cost = float(edge_costs[pred])
                if self._open_lanes_by_edge.get(pred, 1) <= 0:
                    step_cost += 1.0e6
                cand = d_cur + step_cost
                if cand + 1e-12 < dist.get(pred, math.inf):
                    dist[pred] = cand
                    next_hop[pred] = cur
                    heapq.heappush(pq, (cand, pred))
        return dist, next_hop

    def _apply_broadcast_rerouting(
        self,
        broadcast_edge_costs: Mapping[str, float],
        reroute_hysteresis_s: float,
    ) -> int:
        """Execute decentralized onboard shortest-path rerouting (AVs only)."""
        require_finite(reroute_hysteresis_s, "SwarmControlAction.reroute_hysteresis_s")
        effective_costs: dict[str, float] = dict(self._edge_free_tt)
        for eid, val in broadcast_edge_costs.items():
            require_finite(val, f"broadcast_edge_costs[{eid}]")
            fval = float(val)
            if fval <= 0.0:
                raise NumericalInvariantError(
                    f"broadcast_edge_costs[{eid!r}] must be strictly positive, got {fval}.",
                    context={"edge_id": eid, "cost": fval},
                )
            if eid in effective_costs:
                effective_costs[eid] = fval

        min_stopline_dist = self._control_config.reroute_min_stopline_dist_m
        cooldown = self._control_config.reroute_interval_s
        sp_cache: dict[str, tuple[dict[str, float], dict[str, str]]] = {}
        reroutes_applied = 0

        for vid in tuple(self._conn.vehicle.getIDList()):
            if not self._is_veh_autonomous(vid):
                continue
            if self._sim_time - self._last_reroute_time.get(vid, -1e9) < cooldown - 1e-9:
                continue
            src = self._last_source_by_id.get(vid)
            if src is None or src.in_junction_id is not None:
                continue
            road_id = str(self._conn.vehicle.getRoadID(vid))
            if road_id.startswith(":") or road_id not in self._topology.edge_to_corridor:
                continue

            cid = self._topology.edge_to_corridor[road_id]
            spec = self._topology.corridors[cid]
            if road_id != spec.edges[0]:
                continue
            lane_pos = float(self._conn.vehicle.getLanePosition(vid))
            corridor_pos = self._topology.edge_offset_in_corridor[road_id] + lane_pos
            if spec.length_m - corridor_pos <= min_stopline_dist:
                continue

            cur_route = tuple(self._conn.vehicle.getRoute(vid))
            r_idx = int(self._conn.vehicle.getRouteIndex(vid))
            if not cur_route or r_idx < 0 or r_idx >= len(cur_route) - 1:
                continue
            rem_route = cur_route[r_idx:]
            if rem_route[0] != road_id:
                continue
            goal_edge = cur_route[-1]
            if road_id == goal_edge or goal_edge not in effective_costs:
                continue

            if goal_edge not in sp_cache:
                sp_cache[goal_edge] = self._compute_reverse_shortest_paths(goal_edge, effective_costs)
            dist_map, next_hop = sp_cache[goal_edge]
            if road_id not in dist_map:
                continue

            best_cost = dist_map[road_id]
            cur_cost = 0.0
            for idx_e, r_edge in enumerate(rem_route):
                c_val = effective_costs.get(r_edge, 30.0)
                if idx_e > 0 and self._open_lanes_by_edge.get(r_edge, 1) <= 0:
                    c_val += 1.0e6
                cur_cost += c_val

            if cur_cost - best_cost <= float(reroute_hysteresis_s):
                continue

            new_chain: list[str] = [road_id]
            cursor = road_id
            max_hops = len(effective_costs) + 2
            while cursor != goal_edge and len(new_chain) <= max_hops:
                nxt = next_hop.get(cursor)
                if nxt is None:
                    break
                new_chain.append(nxt)
                cursor = nxt

            if new_chain[-1] != goal_edge or tuple(new_chain) == rem_route:
                continue

            self.validate_and_apply_route(vid, new_chain)
            self._last_reroute_time[vid] = self._sim_time
            reroutes_applied += 1
            self._total_reroutes += 1

        return reroutes_applied

    def step(self, action: SwarmControlAction) -> tuple[ObservationBatch, GroundTruthStepRecord]:
        """Apply ``action``, advance SUMO by ``step_length_s``, and return observations + ground truth."""
        if not self._is_active or self._conn is None:
            raise SimulationLifecycleError(
                "SumoSimulationAdapter.step() called before reset() or after close().",
                context={"scenario_id": self._scenario.scenario_id},
            )

        dt = self._scenario.step_length_s
        require_finite(action.sim_time, "SwarmControlAction.sim_time")
        require_finite(action.control_latency_ms, "SwarmControlAction.control_latency_ms")

        # 1. Enqueue budgeted V2X queries (HARD HONESTY GUARD: strictly filter to AVs only!)
        av_polled_ids = tuple(vid for vid in action.v2x_polls if self._is_veh_autonomous(vid))
        self._total_v2x_polls_requested += len(av_polled_ids)
        v2x_sent = self._obs_channel.enqueue_v2x_polls(
            av_polled_ids,
            sim_time=self._sim_time,
            step_idx=self._step_idx,
            dt=dt,
            source_by_id=self._last_source_by_id,
        )

        # 2. Apply per-vehicle target & weaving speeds (HARD HONESTY GUARD: NEVER setSpeed on human vehicles!)
        active_now = set(self._conn.vehicle.getIDList())
        combined_speeds: dict[str, float] = dict(action.target_speeds)
        if action.weaving_target_speeds:
            combined_speeds.update(action.weaving_target_speeds)

        for vid, raw_v_cmd in combined_speeds.items():
            require_finite(raw_v_cmd, f"target_speeds[{vid}]")
            if vid not in active_now:
                continue
            if not self._is_veh_autonomous(vid):
                self._blocked_human_speed_cmds += 1
                continue
            v_cmd = float(raw_v_cmd)
            if v_cmd < 0.0:
                self._conn.vehicle.setSpeed(vid, -1.0)
            else:
                self._conn.vehicle.setSpeed(vid, max(0.0, v_cmd))

        # 3. Apply TLS link grants through 3.0s yellow clearance transition guard
        if action.tls_desired_greens is not None:
            self._apply_tls_guard(action.tls_desired_greens, dt)

        # 4. Apply public edge-cost onboard rerouting (AVs only)
        reroutes_applied = 0
        if action.broadcast_edge_costs is not None:
            reroutes_applied = self._apply_broadcast_rerouting(
                action.broadcast_edge_costs,
                action.reroute_hysteresis_s,
            )

        self._total_safety_clamps += max(0, int(action.safety_clamp_count))
        self._total_cbf_clamps += max(0, int(action.cbf_clamp_count))
        self._total_control_decisions += max(1, len(action.modes) if action.modes else len(active_now))
        self._total_zero_speed_deadzones += max(0, int(action.zero_speed_deadzone_count))
        self._control_latencies_ms.append(max(0.0, float(action.control_latency_ms)))

        # 5. Spawn any live incremental God-Mode pedestrians & advance microscopic physics by 1 step
        self._step_live_pedestrian_injections(dt)
        self._conn.simulationStep()
        self._step_idx += 1
        self._sim_time = float(self._conn.simulation.getTime())
        self._sync_environment_events(self._sim_time)

        obs_batch, gt_record = self._collect_step_outputs(
            reroutes_applied=reroutes_applied,
            v2x_sent=v2x_sent,
        )
        update_crash_context(
            sim_time=self._sim_time,
            step_idx=self._step_idx,
            active_veh_count=len(obs_batch.active_veh_ids),
        )
        return obs_batch, gt_record

    def _resolve_corridor_coordinates(
        self,
        veh_id: str,
        road_id: str,
        lane_pos: float,
    ) -> tuple[str, str, float, str | None]:
        """Map SUMO ``(road_id, lane_pos)`` onto ``(corridor_id, anchor_edge_id, corridor_pos_m, in_junc)``."""
        if road_id in self._topology.edge_to_corridor:
            cid = self._topology.edge_to_corridor[road_id]
            spec = self._topology.corridors[cid]
            offset = self._topology.edge_offset_in_corridor[road_id]
            c_pos = float(np.clip(offset + lane_pos, 0.0, spec.length_m))
            return cid, road_id, c_pos, None

        imap = self._internal_edge_lookup.get(road_id)
        if imap is not None:
            spec = self._topology.corridors[imap.corridor_id]
            c_pos = float(np.clip(imap.corridor_pos_m, 0.0, spec.length_m))
            return imap.corridor_id, imap.anchor_edge_id, c_pos, imap.in_junction_id

        raise TopologyIntegrityError(
            f"Active vehicle {veh_id!r} occupies unmapped SUMO road_id={road_id!r}.",
            context={"veh_id": veh_id, "road_id": road_id, "network_id": self._scenario.network_id},
        )

    def _infer_true_turn_index(
        self,
        corridor_id: str,
        route_edges: tuple[str, ...],
        route_index: int,
    ) -> int | None:
        spec = self._topology.corridors[corridor_id]
        if not spec.turn_options or not route_edges:
            return None
        start_i = max(0, min(route_index, len(route_edges) - 1))
        for next_edge in route_edges[start_i:]:
            next_cid = self._topology.edge_to_corridor.get(next_edge)
            if next_cid is not None and next_cid != corridor_id:
                for opt in spec.turn_options:
                    if opt.to_corridor == next_cid:
                        return opt.turn_idx
                return None
        return None

    def _collect_pedestrians_and_crosswalks(
        self,
        dt: float,
    ) -> tuple[list[PedestrianRawTelemetry], list[ObservableSourceCrosswalk]]:
        """Collect privileged pedestrian telemetry and physical crosswalk/jaywalk sensor targets."""
        ped_ids = tuple(sorted(str(p) for p in self._conn.person.getIDList()))

        # If live mix set pedestrian rate to 0.0 (pure_av_no_peds), remove newly departing .rou.xml peds
        if self._has_live_mix_override and self._live_ped_rate_per_min <= 1e-6 and ped_ids:
            for pid in ped_ids:
                if pid not in self._seen_ped_ids:
                    self._conn.person.remove(pid)
            ped_ids = tuple(sorted(str(p) for p in self._conn.person.getIDList()))

        active_ped_set = set(ped_ids)
        for prev_pid in list(self._seen_ped_ids):
            if prev_pid not in active_ped_set:
                self._completed_ped_ids.add(prev_pid)
        self._seen_ped_ids.update(active_ped_set)

        ped_cfg = self._scenario.pedestrian
        raw_peds: list[PedestrianRawTelemetry] = []
        peds_on_crosswalk: dict[str, list[PedestrianRawTelemetry]] = defaultdict(list)
        approaching_by_cw: dict[str, int] = defaultdict(int)
        midblock_jaywalkers_by_edge: dict[str, list[PedestrianRawTelemetry]] = defaultdict(list)

        for pid in ped_ids:
            px, py = self._conn.person.getPosition(pid)
            ang_deg = float(self._conn.person.getAngle(pid))
            ang_rad = math.radians(ang_deg)
            yaw_ccw = float(math.atan2(math.cos(ang_rad), math.sin(ang_rad)))
            spd = max(0.0, float(self._conn.person.getSpeed(pid)))
            road_id = str(self._conn.person.getRoadID(pid))
            lpos = max(0.0, float(self._conn.person.getLanePosition(pid)))
            wait_s = max(0.0, float(self._conn.person.getWaitingTime(pid)))
            ptype = str(self._conn.person.getTypeID(pid))

            is_jw = ptype == "ped_jaywalk" or "_jw_" in pid
            v_des = ped_cfg.walk_speed_mean_mps * (ped_cfg.jaywalk_speed_multiplier if is_jw else 1.0)
            if spd < v_des - 0.15:
                self._ped_timeloss_s[pid] += max(0.0, (v_des - spd) / max(0.5, v_des)) * dt
            if wait_s > self._ped_max_wait_s[pid]:
                self._ped_max_wait_s[pid] = wait_s

            cw_id: str | None = road_id if road_id in self._topology.crosswalks else None
            ped_tel = PedestrianRawTelemetry(
                ped_id=pid,
                center_xy=(float(px), float(py)),
                yaw_ccw_rad=yaw_ccw,
                speed_mps=spd,
                edge_id=road_id,
                lane_pos_m=lpos,
                waiting_time_s=wait_s,
                time_loss_s=float(self._ped_timeloss_s[pid]),
                is_jaywalking=is_jw,
                crosswalk_id=cw_id,
                elevation_z_m=0.0,
            )
            raw_peds.append(ped_tel)

            if cw_id is not None:
                peds_on_crosswalk[cw_id].append(ped_tel)
            elif is_jw and road_id in self._topology.edge_to_corridor:
                midblock_jaywalkers_by_edge[road_id].append(ped_tel)

        # Build physical crosswalk sensor inputs
        cw_sources: list[ObservableSourceCrosswalk] = []
        if raw_peds or self._scenario.pedestrian_rate_per_min > 0.0 or self._live_ped_rate_per_min > 0.0:
            for cw_id, cw_spec in sorted(self._topology.crosswalks.items()):
                occ_peds = peds_on_crosswalk.get(cw_id, [])
                cx, cy = cw_spec.center_xy
                app_cnt = 0
                for pt in raw_peds:
                    if pt.crosswalk_id == cw_id:
                        continue
                    dist = math.hypot(pt.center_xy[0] - cx, pt.center_xy[1] - cy)
                    if dist <= 7.5:
                        app_cnt += 1
                approaching_by_cw[cw_id] = app_cnt

                # Only emit sensor targets for crosswalks with nearby/active activity or TLS junctions
                # to keep ObservationBatch compact on 300-crosswalk OSM maps when empty
                if not occ_peds and app_cnt == 0 and len(self._topology.crosswalks) > 48:
                    continue

                has_jw = any(p.is_jaywalking for p in occ_peds)
                if occ_peds:
                    max_rem_eta = max(
                        max(0.0, cw_spec.length_m - p.lane_pos_m) / max(0.6, p.speed_mps, 1.1)
                        for p in occ_peds
                    )
                else:
                    max_rem_eta = 0.0

                cw_sources.append(
                    ObservableSourceCrosswalk(
                        crosswalk_id=cw_id,
                        junction_id=cw_spec.junction_id,
                        edge_id=cw_spec.edge_id,
                        corridor_pos_m=None,
                        true_ped_count=len(occ_peds),
                        approaching_count=app_cnt,
                        has_jaywalker=has_jw,
                        true_clear_eta_s=float(max_rem_eta),
                    )
                )

            for eid, jw_list in sorted(midblock_jaywalkers_by_edge.items()):
                cid = self._topology.edge_to_corridor[eid]
                spec = self._topology.corridors[cid]
                offset = self._topology.edge_offset_in_corridor[eid]
                mean_lpos = float(np.mean([p.lane_pos_m for p in jw_list]))
                c_pos = float(np.clip(offset + mean_lpos, 0.0, spec.length_m))
                # Only trigger mid-block jaywalk hazard when jaywalker is near approach/stopline (< 45m)
                if spec.length_m - c_pos <= 45.0:
                    road_w = 3.2 * max(1, spec.base_lanes)
                    cw_sources.append(
                        ObservableSourceCrosswalk(
                            crosswalk_id=f"jaywalk:{eid}",
                            junction_id=spec.to_junction,
                            edge_id=eid,
                            corridor_pos_m=c_pos,
                            true_ped_count=len(jw_list),
                            approaching_count=0,
                            has_jaywalker=True,
                            true_clear_eta_s=float(road_w / 1.45),
                        )
                    )

        return raw_peds, cw_sources

    def _detect_exact_obb_collisions_and_ped_hazards(
        self,
        raw_vehicles: Sequence[VehicleRawTelemetry],
        corridor_coords_by_id: Mapping[str, tuple[str, str, float, str | None]],
        raw_pedestrians: Sequence[PedestrianRawTelemetry],
    ) -> tuple[int, int, int]:
        """Compute exact 2D OBB vehicle-vehicle & vehicle-pedestrian collisions + ped near-misses."""
        sumo_cols = self._conn.simulation.getCollisions()
        sumo_veh_pairs: set[tuple[str, str]] = set()
        sumo_ped_pairs: set[tuple[str, str]] = set()

        ped_id_set = {p.ped_id for p in raw_pedestrians}
        for col in sumo_cols:
            c_id = str(getattr(col, "collider", ""))
            v_id = str(getattr(col, "victim", ""))
            if not c_id or not v_id:
                continue
            if c_id in ped_id_set or v_id in ped_id_set:
                veh_k = v_id if c_id in ped_id_set else c_id
                ped_k = c_id if c_id in ped_id_set else v_id
                sumo_ped_pairs.add((veh_k, ped_k))
            else:
                pair = (c_id, v_id) if c_id < v_id else (v_id, c_id)
                sumo_veh_pairs.add(pair)

        # 1. Exact 2D OBB vehicle-vehicle overlap for vehicles inside/entering/exiting junctions
        junc_candidates: list[VehicleRawTelemetry] = []
        for rv in raw_vehicles:
            if rv.veh_id in self._parked_curb_vans:
                continue
            cid, _, c_pos, in_junc = corridor_coords_by_id[rv.veh_id]
            spec = self._topology.corridors[cid]
            if in_junc is not None or c_pos >= spec.length_m - 6.0 or (not spec.is_entry_fringe and c_pos <= 6.0):
                junc_candidates.append(rv)

        current_veh_overlaps: set[tuple[str, str]] = set(sumo_veh_pairs)
        n_cand = len(junc_candidates)
        for i in range(n_cand):
            va = junc_candidates[i]
            xa, ya = va.center_xy
            hla = max(0.35, 0.5 * va.length - 0.18)
            hwa = max(0.25, 0.5 * va.width - 0.14)
            for j in range(i + 1, n_cand):
                vb = junc_candidates[j]
                xb, yb = vb.center_xy
                max_r = hla + max(0.35, 0.5 * vb.length - 0.18) + 1.0
                if abs(xa - xb) > max_r or abs(ya - yb) > max_r:
                    continue
                hlb = max(0.35, 0.5 * vb.length - 0.18)
                hwb = max(0.25, 0.5 * vb.width - 0.14)
                if _obb_overlap_2d(xa, ya, va.yaw_ccw_rad, hla, hwa, xb, yb, vb.yaw_ccw_rad, hlb, hwb):
                    pair = (va.veh_id, vb.veh_id) if va.veh_id < vb.veh_id else (vb.veh_id, va.veh_id)
                    current_veh_overlaps.add(pair)

        new_veh_cols = len(current_veh_overlaps - self._active_overlapping_veh_pairs)
        # Ensure we never report fewer vehicle collisions than SUMO's native step event list
        step_veh_cols = max(len(sumo_veh_pairs), new_veh_cols)
        self._active_overlapping_veh_pairs = current_veh_overlaps

        # 2. Exact 2D OBB vehicle-pedestrian collisions + near-miss clearance (< 1.5m while moving)
        current_ped_overlaps: set[tuple[str, str]] = set(sumo_ped_pairs)
        ped_near_misses = 0

        exposed_peds: list[PedestrianRawTelemetry] = []
        for pt in raw_pedestrians:
            if pt.crosswalk_id is not None:
                exposed_peds.append(pt)
            elif pt.edge_id.startswith(":"):
                # Pedestrian in walkingarea / internal junction polygon
                jid_cand = pt.edge_id[1:].split("_")[0]
                j_spec = self._topology.junctions.get(jid_cand)
                if j_spec is not None and j_spec.polygon_xy and _point_in_polygon(
                    pt.center_xy[0], pt.center_xy[1], j_spec.polygon_xy
                ):
                    exposed_peds.append(pt)

        if exposed_peds:
            ped_hl = 0.5 * self._scenario.pedestrian.length_m
            ped_hw = 0.5 * self._scenario.pedestrian.width_m
            for rv in raw_vehicles:
                vx, vy = rv.center_xy
                v_hl = max(0.35, 0.5 * rv.length - 0.08)
                v_hw = max(0.25, 0.5 * rv.width - 0.08)
                reach = v_hl + 3.0
                for pt in exposed_peds:
                    px, py = pt.center_xy
                    if abs(vx - px) > reach or abs(vy - py) > reach:
                        continue
                    if _obb_overlap_2d(
                        vx, vy, rv.yaw_ccw_rad, v_hl, v_hw, px, py, pt.yaw_ccw_rad, ped_hl, ped_hw
                    ):
                        current_ped_overlaps.add((rv.veh_id, pt.ped_id))
                    elif rv.speed >= 1.0:
                        center_dist = math.hypot(vx - px, vy - py)
                        approx_clearance = center_dist - (0.5 * rv.width + ped_hw)
                        if approx_clearance < 1.5:
                            hx, hy = math.cos(rv.yaw_ccw_rad), math.sin(rv.yaw_ccw_rad)
                            rel_fwd = (px - vx) * hx + (py - vy) * hy
                            if rel_fwd > -0.5 * rv.length:
                                ped_near_misses += 1

        new_ped_cols = len(current_ped_overlaps - self._active_overlapping_ped_pairs)
        step_ped_cols = max(len(sumo_ped_pairs), new_ped_cols)
        self._active_overlapping_ped_pairs = current_ped_overlaps

        total_step_cols = step_veh_cols + step_ped_cols
        return total_step_cols, step_ped_cols, ped_near_misses

    def _collect_step_outputs(
        self,
        *,
        reroutes_applied: int,
        v2x_sent: int,
    ) -> tuple[ObservationBatch, GroundTruthStepRecord]:
        tc = self._tc
        dt = self._scenario.step_length_s

        departed_ids = tuple(str(v) for v in self._conn.simulation.getDepartedIDList())
        arrived_ids = tuple(str(v) for v in self._conn.simulation.getArrivedIDList())

        for arrived_id in arrived_ids:
            self._subscribed_vehs.discard(arrived_id)
            self._route_cache.pop(arrived_id, None)
            self._last_reroute_time.pop(arrived_id, None)
            self._veh_approach_min_speed.pop(arrived_id, None)
            self._veh_in_junc_speeds.pop(arrived_id, None)

        grip_ratio = min(1.15, self._current_grip_mu / 0.85)
        fleet_shares = np.array([vt.share for vt in self._live_fleet_vtypes], dtype=np.float64)
        fleet_shares /= fleet_shares.sum()

        for dep_id in departed_ids:
            # Apply live God-Mode fleet mix mutation on newly departing regular OD trips
            if (
                self._has_live_mix_override
                and dep_id.startswith("veh_")
                and dep_id not in self._parked_curb_vans
            ):
                sampled_vt = self._live_fleet_vtypes[
                    int(self._live_rng.choice(len(self._live_fleet_vtypes), p=fleet_shares))
                ]
                self._conn.vehicle.setType(dep_id, sampled_vt.vtype_id)
                self._veh_vtype_by_id[dep_id] = sampled_vt.vtype_id
                self._scheduled_vtypes[dep_id] = sampled_vt.vtype_id

            vt_id = str(self._conn.vehicle.getTypeID(dep_id))
            self._veh_vtype_by_id[dep_id] = vt_id
            vt_spec = self._vtype_spec_for(vt_id)

            self._conn.vehicle.setSpeedMode(dep_id, 31)
            self._conn.vehicle.setDecel(dep_id, max(0.60, vt_spec.decel_mps2 * grip_ratio))
            self._conn.vehicle.setEmergencyDecel(dep_id, max(1.20, vt_spec.emergency_decel_mps2 * grip_ratio))
            self._conn.vehicle.subscribe(dep_id, self._sub_vars)
            self._conn.vehicle.subscribeLeader(dep_id, self._leader_sub_dist)
            self._route_cache[dep_id] = tuple(str(e) for e in self._conn.vehicle.getRoute(dep_id))
            self._subscribed_vehs.add(dep_id)

        active_ids = tuple(
            sorted(
                str(v)
                for v in self._conn.vehicle.getIDList()
                if str(v) not in self._parked_curb_vans
            )
        )
        for vid in active_ids:
            if vid not in self._subscribed_vehs:
                vt_id = str(self._conn.vehicle.getTypeID(vid))
                self._veh_vtype_by_id[vid] = vt_id
                vt_spec = self._vtype_spec_for(vt_id)
                self._conn.vehicle.setSpeedMode(vid, 31)
                self._conn.vehicle.setDecel(vid, max(0.60, vt_spec.decel_mps2 * grip_ratio))
                self._conn.vehicle.setEmergencyDecel(vid, max(1.20, vt_spec.emergency_decel_mps2 * grip_ratio))
                self._conn.vehicle.subscribe(vid, self._sub_vars)
                self._conn.vehicle.subscribeLeader(vid, self._leader_sub_dist)
                self._route_cache[vid] = tuple(str(e) for e in self._conn.vehicle.getRoute(vid))
                self._subscribed_vehs.add(vid)

        all_subs: Mapping[str, Mapping[int, Any]] = self._conn.vehicle.getAllSubscriptionResults()

        raw_list: list[VehicleRawTelemetry] = []
        raw_by_id: dict[str, VehicleRawTelemetry] = {}
        corridor_coords_by_id: dict[str, tuple[str, str, float, str | None]] = {}
        step_junction_traversals = 0
        step_weaving_nonstop = 0

        for vid in active_ids:
            subs = all_subs.get(vid)
            if subs is None or tc.VAR_POSITION not in subs:
                fx, fy = self._conn.vehicle.getPosition(vid)
                ang_deg = float(self._conn.vehicle.getAngle(vid))
                speed = float(self._conn.vehicle.getSpeed(vid))
                accel = float(self._conn.vehicle.getAcceleration(vid))
                sig = int(self._conn.vehicle.getSignals(vid))
                length = float(self._conn.vehicle.getLength(vid))
                width = float(self._conn.vehicle.getWidth(vid))
                vtype = str(self._conn.vehicle.getTypeID(vid))
                road_id = str(self._conn.vehicle.getRoadID(vid))
                lane_id = str(self._conn.vehicle.getLaneID(vid))
                lane_index = max(0, int(self._conn.vehicle.getLaneIndex(vid)))
                lane_pos = float(self._conn.vehicle.getLanePosition(vid))
                route_index = max(0, int(self._conn.vehicle.getRouteIndex(vid)))
                route_edges = self._route_cache.get(vid) or tuple(
                    str(e) for e in self._conn.vehicle.getRoute(vid)
                )
                self._route_cache[vid] = route_edges
                time_loss = float(self._conn.vehicle.getTimeLoss(vid))
                wait_time = float(self._conn.vehicle.getWaitingTime(vid))
                co2_mg_s = float(self._conn.vehicle.getCO2Emission(vid))
                raw_leader = self._conn.vehicle.getLeader(vid, self._leader_sub_dist)
            else:
                fx, fy = subs[tc.VAR_POSITION]
                ang_deg = float(subs[tc.VAR_ANGLE])
                speed = float(subs[tc.VAR_SPEED])
                accel = float(subs[tc.VAR_ACCELERATION])
                sig = int(subs[tc.VAR_SIGNALS])
                length = float(subs[tc.VAR_LENGTH])
                width = float(subs[tc.VAR_WIDTH])
                vtype = str(subs[tc.VAR_TYPE])
                road_id = str(subs[tc.VAR_ROAD_ID])
                lane_id = str(subs[tc.VAR_LANE_ID])
                lane_index = max(0, int(subs[tc.VAR_LANE_INDEX]))
                lane_pos = float(subs[tc.VAR_LANEPOSITION])
                route_index = max(0, int(subs[tc.VAR_ROUTE_INDEX]))
                route_edges = self._route_cache.get(vid)
                if route_edges is None:
                    route_edges = tuple(str(e) for e in self._conn.vehicle.getRoute(vid))
                    self._route_cache[vid] = route_edges
                time_loss = float(subs[tc.VAR_TIMELOSS])
                wait_time = float(subs[tc.VAR_WAITING_TIME])
                co2_mg_s = float(subs[tc.VAR_CO2EMISSION])
                raw_leader = subs.get(tc.VAR_LEADER)

            self._veh_vtype_by_id[vid] = vtype
            vt_spec = self._vtype_spec_for(vtype)
            is_auto = self._is_vtype_autonomous(vtype)
            is_emg = bool(vt_spec.is_emergency or vid.startswith("emerg_"))

            ang_rad = math.radians(ang_deg)
            hx = math.sin(ang_rad)
            hy = math.cos(ang_rad)
            cx = float(fx) - 0.5 * length * hx
            cy = float(fy) - 0.5 * length * hy
            yaw_ccw = float(math.atan2(hy, hx))

            brake_light = bool(sig & 8)
            turn_signal = -1 if (sig & 1) else (1 if (sig & 2) else 0)

            leader_id: str | None = None
            leader_gap: float | None = None
            if raw_leader is not None and str(raw_leader[0]) != "":
                leader_id = str(raw_leader[0])
                min_gap = self._min_gap_by_vtype.get(vtype, 2.0)
                leader_gap = max(0.05, float(raw_leader[1]) + min_gap)

            lane_len = self._lane_lengths.get(lane_id, max(1.0, lane_pos))
            route_goal = route_edges[-1] if route_edges else road_id

            cid, anchor_edge, c_pos, in_junc = self._resolve_corridor_coordinates(vid, road_id, lane_pos)
            corridor_coords_by_id[vid] = (cid, anchor_edge, c_pos, in_junc)

            # Track junction traversal speeds & non-stop weaving rate
            c_spec = self._topology.corridors[cid]
            clean_spd = max(0.0, speed)
            if in_junc is not None:
                prev_j = self._veh_in_junc_speeds.get(vid)
                app_min = self._veh_approach_min_speed.get(vid, clean_spd)
                if prev_j is None or prev_j[0] != in_junc:
                    self._veh_in_junc_speeds[vid] = (in_junc, min(app_min, clean_spd), [clean_spd])
                else:
                    prev_j[2].append(clean_spd)
                    self._veh_in_junc_speeds[vid] = (in_junc, min(prev_j[1], clean_spd), prev_j[2])
            else:
                if vid in self._veh_in_junc_speeds:
                    _, min_tr_spd, j_spds = self._veh_in_junc_speeds.pop(vid)
                    self._veh_approach_min_speed.pop(vid, None)
                    step_junction_traversals += 1
                    self._total_junction_traversals += 1
                    if j_spds:
                        self._junction_crossing_speeds.append(float(np.mean(j_spds)))
                    if min_tr_spd >= 1.5:
                        step_weaving_nonstop += 1
                        self._total_weaving_nonstop += 1
                if c_spec.length_m - c_pos <= 25.0:
                    prev_a = self._veh_approach_min_speed.get(vid, clean_spd)
                    self._veh_approach_min_speed[vid] = min(prev_a, clean_spd)
                else:
                    self._veh_approach_min_speed.pop(vid, None)

            raw_veh = VehicleRawTelemetry(
                veh_id=vid,
                vtype=vtype,
                center_xy=(cx, cy),
                yaw_ccw_rad=yaw_ccw,
                speed=clean_spd,
                accel=accel,
                road_id=road_id,
                lane_id=lane_id,
                lane_index=lane_index,
                lane_pos=max(0.0, lane_pos),
                lane_length=lane_len,
                route_edges=route_edges,
                route_index=route_index,
                route_goal=route_goal,
                length=length,
                width=width,
                brake_light=brake_light,
                turn_signal=turn_signal,
                leader_id=leader_id,
                leader_gap=leader_gap,
                time_loss=max(0.0, time_loss),
                waiting_time=max(0.0, wait_time),
                co2_mg_s=max(0.0, co2_mg_s),
                scheduled_depart=float(self._scheduled_departs.get(vid, self._sim_time)),
                wheelbase_m=vt_spec.wheelbase_m,
                is_autonomous=is_auto,
                is_emergency=is_emg,
                elevation_z_m=0.0,
                lateral_speed_mps=0.0,
            )
            raw_list.append(raw_veh)
            raw_by_id[vid] = raw_veh
            self._co2_mg_by_veh[vid] += raw_veh.co2_mg_s * dt
            self._total_veh_meters += raw_veh.speed * dt

        # Build DepartedVehicleEvents strictly at current sim_time (zero departDelay or human aggressiveness leak!)
        departed_events: list[DepartedVehicleEvent] = []
        for dep_id in departed_ids:
            rv = raw_by_id.get(dep_id)
            if rv is None:
                continue
            _, anchor_edge, _, _ = corridor_coords_by_id[dep_id]
            vt_spec = self._vtype_spec_for(rv.vtype)
            if rv.is_autonomous:
                obs_vtype_id = rv.vtype
                obs_wb = vt_spec.wheelbase_m
                obs_max_acc = vt_spec.accel_mps2
                obs_comf_dec = vt_spec.decel_mps2
                obs_max_dec = vt_spec.emergency_decel_mps2
                obs_lat_acc = vt_spec.max_lat_accel_mps2
                obs_jerk = vt_spec.max_jerk_mps3
            else:
                obs_vtype_id = "human_passenger"
                obs_wb = 2.75
                obs_max_acc = 1.90
                obs_comf_dec = 2.80
                obs_max_dec = 7.50
                obs_lat_acc = 2.60
                obs_jerk = 2.40
            departed_events.append(
                DepartedVehicleEvent(
                    veh_id=dep_id,
                    entry_sim_time=float(self._sim_time),
                    entry_edge_id=anchor_edge,
                    entry_lane_index=rv.lane_index,
                    length_m=rv.length,
                    width_m=rv.width,
                    vtype_id=obs_vtype_id,
                    wheelbase_m=obs_wb,
                    is_v2x_av=rv.is_autonomous,
                    is_emergency=rv.is_emergency,
                    max_accel_mps2=obs_max_acc,
                    comfort_decel_mps2=obs_comf_dec,
                    max_decel_mps2=obs_max_dec,
                    max_lat_accel_mps2=obs_lat_acc,
                    max_jerk_mps3=obs_jerk,
                )
            )

        # Build ObservableSourceVehicles for range-limited radar & delayed V2X channel
        source_by_id: dict[str, ObservableSourceVehicle] = {}
        corridor_veh_counts: dict[str, int] = defaultdict(int)
        corridor_speed_sums: dict[str, float] = defaultdict(float)
        corridor_tail_blocked: set[str] = set()

        for rv in raw_list:
            vid = rv.veh_id
            cid, anchor_edge, c_pos, in_junc = corridor_coords_by_id[vid]
            corridor_spec = self._topology.corridors[cid]
            corridor_veh_counts[cid] += 1
            corridor_speed_sums[cid] += rv.speed
            if not corridor_spec.is_entry_fringe and c_pos <= 22.0 and rv.speed < 1.5:
                corridor_tail_blocked.add(cid)

            raw_turn_idx = self._infer_true_turn_index(cid, rv.route_edges, rv.route_index)
            if rv.is_autonomous:
                obs_turn_idx = raw_turn_idx
            else:
                # Boundary Lock C: human route intent is strictly hidden until physical blinker, junction entry, or final 35m pocket commitment
                obs_turn_idx = (
                    raw_turn_idx
                    if (rv.turn_signal != 0 or in_junc is not None or (corridor_spec.length_m - c_pos <= 35.0))
                    else None
                )

            lead_spd: float | None = None
            if rv.leader_id is not None and rv.leader_id in raw_by_id:
                lead_spd = raw_by_id[rv.leader_id].speed

            vt_spec = self._vtype_spec_for(rv.vtype)
            if rv.is_autonomous:
                src_vtype_id = rv.vtype
                src_wb = vt_spec.wheelbase_m
                src_max_acc = vt_spec.accel_mps2
                src_comf_dec = vt_spec.decel_mps2
                src_max_dec = vt_spec.emergency_decel_mps2
                src_lat_acc = vt_spec.max_lat_accel_mps2
                src_jerk = vt_spec.max_jerk_mps3
            else:
                src_vtype_id = "human_passenger"
                src_wb = 2.75
                src_max_acc = 1.90
                src_comf_dec = 2.80
                src_max_dec = 7.50
                src_lat_acc = 2.60
                src_jerk = 2.40
            source_by_id[vid] = ObservableSourceVehicle(
                veh_id=vid,
                edge_id=anchor_edge,
                corridor_id=cid,
                in_junction_id=in_junc,
                lane_index=rv.lane_index,
                corridor_pos_m=c_pos,
                speed_mps=rv.speed,
                turn_signal=rv.turn_signal,
                true_turn_idx=obs_turn_idx,
                leader_id=rv.leader_id if lead_spd is not None else None,
                leader_gap_m=rv.leader_gap if lead_spd is not None else None,
                leader_speed_mps=lead_spd,
                vtype_id=src_vtype_id,
                wheelbase_m=src_wb,
                is_v2x_av=rv.is_autonomous,
                is_emergency=rv.is_emergency,
                max_accel_mps2=src_max_acc,
                comfort_decel_mps2=src_comf_dec,
                max_decel_mps2=src_max_dec,
                max_lat_accel_mps2=src_lat_acc,
                max_jerk_mps3=src_jerk,
            )

        self._last_source_by_id = source_by_id

        # Collect pedestrian telemetry & crosswalk sensor targets
        raw_peds, cw_sources = self._collect_pedestrians_and_crosswalks(dt)

        tls_states = {
            str(tls_id): str(self._conn.trafficlight.getRedYellowGreenState(tls_id))
            for tls_id in self._conn.trafficlight.getIDList()
        }

        obs_batch, v2x_delivered = self._obs_channel.step_observations(
            sim_time=self._sim_time,
            step_idx=self._step_idx,
            dt=dt,
            active_veh_ids=active_ids,
            departed=departed_events,
            arrived_veh_ids=tuple(a for a in arrived_ids if a not in self._parked_curb_vans),
            source_by_id=source_by_id,
            open_lanes_by_edge=self._open_lanes_by_edge,
            tls_states=tls_states,
            crosswalk_sources=cw_sources,
            grip_mu=self._current_grip_mu,
            sensor_range_scale=self._current_sensor_range_scale,
            junction_control_modes=self._junction_control_modes,
            curb_blockages_by_edge=self._curb_blockages_by_edge,
        )

        # Compute physical step safety & congestion counters (SUMO native + exact 2D OBB)
        collisions, ped_collisions, ped_near_misses = self._detect_exact_obb_collisions_and_ped_hazards(
            raw_list,
            corridor_coords_by_id,
            raw_peds,
        )
        teleports = int(self._conn.simulation.getStartingTeleportNumber())
        emergency_stops = int(self._conn.simulation.getEmergencyStoppingVehiclesNumber())
        emergency_brakes = sum(1 for rv in raw_list if rv.accel < -4.5)

        near_misses_ttc = 0
        step_min_ttc = 999.0
        for rv in raw_list:
            if rv.leader_id is not None and rv.leader_gap is not None and rv.leader_id in raw_by_id:
                closing_v = rv.speed - raw_by_id[rv.leader_id].speed
                if closing_v > 0.1:
                    ttc = max(0.0, rv.leader_gap) / closing_v
                    if ttc < step_min_ttc:
                        step_min_ttc = ttc
                    if ttc < 1.5:
                        near_misses_ttc += 1

        spillback_corridors = set(corridor_tail_blocked)
        for cid, cnt in corridor_veh_counts.items():
            spec = self._topology.corridors[cid]
            if spec.is_entry_fringe or cnt == 0:
                continue
            cap = self._topology.effective_capacity(cid, self._open_lanes_by_edge)
            mean_v = corridor_speed_sums[cid] / float(cnt)
            if (cnt / float(cap)) >= 0.85 and mean_v < 2.0:
                spillback_corridors.add(cid)
        spillback_count = len(spillback_corridors)

        step_co2_mg = sum(rv.co2_mg_s * dt for rv in raw_list)

        self._total_collisions += collisions
        self._total_ped_collisions += ped_collisions
        self._total_ped_near_misses += ped_near_misses
        self._total_teleports += teleports
        self._total_emergency_stops += emergency_stops
        self._total_emergency_brakes += emergency_brakes
        self._total_ttc_near_misses += near_misses_ttc
        if step_min_ttc < self._episode_min_ttc_s:
            self._episode_min_ttc_s = step_min_ttc
        if self._sim_time >= self._scenario.warmup_duration_s - 1e-9:
            self._spillback_corridor_seconds += float(spillback_count) * dt

        gt_record = GroundTruthStepRecord(
            sim_time=float(self._sim_time),
            raw_vehicles=tuple(raw_list),
            collisions=collisions,
            teleports=teleports,
            emergency_stops=emergency_stops,
            emergency_brakes=emergency_brakes,
            near_misses_ttc=near_misses_ttc,
            min_ttc_s=float(step_min_ttc),
            reroutes_applied=reroutes_applied,
            v2x_sent=v2x_sent,
            v2x_delivered=v2x_delivered,
            step_co2_mg=float(step_co2_mg),
            spillback_corridor_count=spillback_count,
            raw_pedestrians=tuple(raw_peds),
            pedestrian_near_misses=ped_near_misses,
            pedestrian_collisions=ped_collisions,
            weaving_traversals_nonstop=step_weaving_nonstop,
            junction_traversals_total=step_junction_traversals,
            grip_mu=float(self._current_grip_mu),
        )
        return obs_batch, gt_record

    def close(self) -> None:
        """Close the active SUMO session, flush & parse ``tripinfo.xml``, and release temp dirs."""
        global _ACTIVE_LIBSUMO_INSTANCE

        if self._is_active and self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._is_active = False
                self._conn = None
                self._traci_label = None
                if self._backend_name == "libsumo" and _ACTIVE_LIBSUMO_INSTANCE is self:
                    _ACTIVE_LIBSUMO_INSTANCE = None
                self._episode_elapsed_wall_s = max(1e-6, time.perf_counter() - self._episode_start_wall)

            if self._tripinfo_xml_path is not None and self._tripinfo_xml_path.is_file():
                self._parsed_tripinfos, self._parsed_personinfos = _parse_tripinfo_and_personinfo_xml(
                    self._tripinfo_xml_path
                )

        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def compute_episode_metrics(
        self,
        *,
        policy_name: str | None = None,
        dbn_snapshots: Sequence[DBNStateSnapshot] | None = None,
        mean_dbn_update_latency_ms: float | None = None,
        mean_dbn_inference_latency_ms: float | None = None,
        mean_control_latency_ms: float | None = None,
        edge_churn_hamming_rate: float | None = None,
        wall_time_s: float | None = None,
        checkpoint_sha256: str | None = None,
        experiment_config: Any | None = None,
    ) -> EpisodeMetrics:
        """Flush SUMO ``tripinfo.xml`` (closing if still open) and compute exact cohort ``EpisodeMetrics``."""
        if self._step_idx <= 0:
            raise SimulationLifecycleError(
                "compute_episode_metrics() called before any episode was started via reset().",
                context={"scenario_id": self._scenario.scenario_id},
            )

        if self._is_active:
            self.close()

        if self._parsed_tripinfos is None:
            if self._tripinfo_xml_path is None or not self._tripinfo_xml_path.is_file():
                raise EpisodeExecutionError(
                    "Tripinfo records unavailable when computing EpisodeMetrics.",
                    context={"scenario_id": self._scenario.scenario_id, "seed": self._seed},
                )
            self._parsed_tripinfos, self._parsed_personinfos = _parse_tripinfo_and_personinfo_xml(
                self._tripinfo_xml_path
            )

        warmup_s = self._scenario.warmup_duration_s
        cohort_end_s = self._scenario.cohort_end_s
        cohort_ids = sorted(
            vid for vid, t_sched in self._scheduled_departs.items() if warmup_s <= t_sched < cohort_end_s
        )
        cohort_size = len(cohort_ids)
        if cohort_size == 0:
            raise EpisodeExecutionError(
                f"Scheduled cohort [{warmup_s}, {cohort_end_s}) contains zero vehicles.",
                context={"scenario_id": self._scenario.scenario_id, "seed": self._seed},
            )

        completed_count = 0
        unfinished_count = 0
        undeparted_count = 0
        total_delays: list[float] = []
        completed_delays: list[float] = []
        av_delays: list[float] = []
        human_delays: list[float] = []
        emerg_delays: list[float] = []
        stops_per_departed: list[float] = []
        reroutes_per_departed: list[float] = []
        cohort_co2_g: list[float] = []

        for vid in cohort_ids:
            t_sched = self._scheduled_departs[vid]
            vt_id = self._scheduled_vtypes.get(vid, self._veh_vtype_by_id.get(vid, "av_sedan"))
            is_auto = self._is_vtype_autonomous(vt_id)
            is_emg = bool(self._vtype_spec_for(vt_id).is_emergency or vid.startswith("emerg_"))

            ti = self._parsed_tripinfos.get(vid)
            if ti is None or ti.depart < 0.0:
                undeparted_count += 1
                dep_delay = ti.depart_delay if ti is not None else 0.0
                d_val = max(0.0, dep_delay, self._sim_time - t_sched)
                total_delays.append(d_val)
            elif ti.arrival < 0.0:
                unfinished_count += 1
                d_val = max(0.0, ti.depart_delay) + max(0.0, ti.time_loss)
                total_delays.append(d_val)
                stops_per_departed.append(float(ti.waiting_count))
                reroutes_per_departed.append(float(ti.reroute_no))
                cohort_co2_g.append(self._co2_mg_by_veh.get(vid, 0.0) / 1000.0)
            else:
                completed_count += 1
                d_val = max(0.0, ti.depart_delay) + max(0.0, ti.time_loss)
                total_delays.append(d_val)
                completed_delays.append(d_val)
                stops_per_departed.append(float(ti.waiting_count))
                reroutes_per_departed.append(float(ti.reroute_no))
                cohort_co2_g.append(self._co2_mg_by_veh.get(vid, 0.0) / 1000.0)

            if is_auto:
                av_delays.append(d_val)
            else:
                human_delays.append(d_val)
            if is_emg:
                emerg_delays.append(d_val)

        # Include live-dispatched emergency vehicles in emergency delay summary if any
        for vid, ti in self._parsed_tripinfos.items():
            if vid.startswith("emerg_live_") and ti.depart >= 0.0:
                emerg_delays.append(max(0.0, ti.depart_delay) + max(0.0, ti.time_loss))

        if completed_count + unfinished_count + undeparted_count != cohort_size:
            raise EpisodeExecutionError(
                "Cohort partition accounting mismatch.",
                context={
                    "cohort_size": cohort_size,
                    "completed": completed_count,
                    "unfinished": unfinished_count,
                    "undeparted": undeparted_count,
                },
            )

        # Pedestrian cohort accounting
        ped_cohort_ids = sorted(
            pid
            for pid, (p_dep, _) in self._scheduled_ped_departs.items()
            if warmup_s <= p_dep < cohort_end_s
        )
        ped_cohort_count = len(ped_cohort_ids)
        ped_completed_count = 0
        ped_waits: list[float] = []
        ped_losses: list[float] = []
        p_infos = self._parsed_personinfos or {}

        for pid in ped_cohort_ids:
            pi = p_infos.get(pid)
            if pi is not None and pi.depart >= 0.0:
                if pi.arrival >= 0.0 or pid in self._completed_ped_ids:
                    ped_completed_count += 1
                ped_waits.append(max(pi.waiting_time, self._ped_max_wait_s.get(pid, 0.0)))
                ped_losses.append(max(pi.time_loss, self._ped_timeloss_s.get(pid, 0.0)))
            elif pid in self._seen_ped_ids:
                if pid in self._completed_ped_ids:
                    ped_completed_count += 1
                ped_waits.append(self._ped_max_wait_s.get(pid, 0.0))
                ped_losses.append(self._ped_timeloss_s.get(pid, 0.0))

        completion_rate = float(completed_count) / float(cohort_size)
        mean_total_delay = float(np.mean(total_delays))
        p95_total_delay = float(np.percentile(total_delays, 95.0))
        mean_completed_delay = float(np.mean(completed_delays)) if completed_delays else mean_total_delay

        throughput_vph = float(completed_count) * (3600.0 / self._scenario.cohort_duration_s)
        mean_stops = float(np.mean(stops_per_departed)) if stops_per_departed else 0.0
        mean_co2_g = (
            float(np.mean(cohort_co2_g))
            if cohort_co2_g
            else (sum(self._co2_mg_by_veh.values()) / 1000.0) / max(1, len(self._co2_mg_by_veh))
        )
        reroutes_pv = (
            float(np.mean(reroutes_per_departed))
            if reroutes_per_departed
            else float(self._total_reroutes) / float(cohort_size)
        )

        veh_km = max(1e-3, self._total_veh_meters / 1000.0)
        ebrake_rate = float(self._total_emergency_brakes) / veh_km
        clamp_rate = float(self._total_safety_clamps) / float(max(1, self._total_control_decisions))
        v2x_eff = (
            float(self._obs_channel.total_v2x_delivered) / float(self._obs_channel.total_v2x_sent)
            if self._obs_channel.total_v2x_sent > 0
            else 1.0
        )

        if dbn_snapshots is not None and len(dbn_snapshots) > 0:
            if mean_dbn_update_latency_ms is None:
                mean_dbn_update_latency_ms = float(np.mean([s.update_latency_ms for s in dbn_snapshots]))
            if mean_dbn_inference_latency_ms is None:
                mean_dbn_inference_latency_ms = float(
                    np.mean([s.inference_latency_ms for s in dbn_snapshots])
                )
            if edge_churn_hamming_rate is None:
                churn_vals: list[float] = []
                for idx in range(1, len(dbn_snapshots)):
                    prev_s = dbn_snapshots[idx - 1]
                    cur_s = dbn_snapshots[idx]
                    common_vehs = set(prev_s.veh_ids) & set(cur_s.veh_ids)
                    if not common_vehs:
                        continue
                    prev_e = {
                        (e.src_id, e.dst_id)
                        for e in prev_s.edges
                        if e.src_id in common_vehs and e.dst_id in common_vehs
                    }
                    cur_e = {
                        (e.src_id, e.dst_id)
                        for e in cur_s.edges
                        if e.src_id in common_vehs and e.dst_id in common_vehs
                    }
                    union_n = len(prev_e | cur_e)
                    churn_vals.append(float(len(prev_e ^ cur_e)) / float(union_n) if union_n > 0 else 0.0)
                edge_churn_hamming_rate = float(np.mean(churn_vals)) if churn_vals else 0.0

        upd_ms = float(mean_dbn_update_latency_ms) if mean_dbn_update_latency_ms is not None else 0.0
        inf_ms = float(mean_dbn_inference_latency_ms) if mean_dbn_inference_latency_ms is not None else 0.0
        ctrl_ms = (
            float(mean_control_latency_ms)
            if mean_control_latency_ms is not None
            else (float(np.mean(self._control_latencies_ms)) if self._control_latencies_ms else 0.0)
        )
        churn_rate = float(edge_churn_hamming_rate) if edge_churn_hamming_rate is not None else 0.0

        elapsed_wall = float(wall_time_s) if wall_time_s is not None else max(1e-6, self._episode_elapsed_wall_s)
        sps = float(self._step_idx) / max(1e-6, elapsed_wall)

        cfg_target = experiment_config if experiment_config is not None else self._scenario
        cfg_hash = config_sha256(cfg_target)
        net_hash = file_sha256(self._net_xml_path)

        weaving_nonstop_rate = (
            float(self._total_weaving_nonstop) / float(self._total_junction_traversals)
            if self._total_junction_traversals > 0
            else 0.0
        )
        mean_junc_spd = (
            float(np.mean(self._junction_crossing_speeds)) if self._junction_crossing_speeds else 0.0
        )

        metrics = EpisodeMetrics(
            scenario_id=self._scenario.scenario_id,
            policy_name=policy_name if policy_name is not None else self._policy_name,
            seed=self._seed,
            cohort_size=cohort_size,
            cohort_completed_count=completed_count,
            cohort_unfinished_count=unfinished_count,
            cohort_undeparted_count=undeparted_count,
            cohort_completion_rate=completion_rate,
            cohort_mean_total_delay_s=mean_total_delay,
            cohort_p95_total_delay_s=p95_total_delay,
            cohort_mean_completed_delay_s=mean_completed_delay,
            throughput_veh_per_hr=throughput_vph,
            mean_stops_per_veh=mean_stops,
            spillback_corridor_seconds=float(self._spillback_corridor_seconds),
            mean_co2_g_per_veh=mean_co2_g,
            reroutes_per_veh=reroutes_pv,
            collision_count=self._total_collisions,
            teleport_count=self._total_teleports,
            emergency_stop_count=self._total_emergency_stops,
            emergency_brake_count=self._total_emergency_brakes,
            emergency_brake_rate_per_veh_km=ebrake_rate,
            ttc_near_miss_count=self._total_ttc_near_misses,
            min_ttc_s=float(self._episode_min_ttc_s),
            safety_filter_clamp_count=self._total_safety_clamps,
            safety_filter_clamp_rate=clamp_rate,
            zero_speed_deadzone_count=self._total_zero_speed_deadzones,
            v2x_polls_requested=self._total_v2x_polls_requested,
            v2x_packets_delivered=self._obs_channel.total_v2x_delivered,
            v2x_delivery_efficiency=v2x_eff,
            mean_dbn_update_latency_ms=upd_ms,
            mean_dbn_inference_latency_ms=inf_ms,
            mean_control_latency_ms=ctrl_ms,
            edge_churn_hamming_rate=churn_rate,
            wall_time_s=elapsed_wall,
            sim_steps=self._step_idx,
            steps_per_sec=sps,
            checkpoint_sha256=checkpoint_sha256,
            config_sha256=cfg_hash,
            net_xml_sha256=net_hash,
            traffic_regime=self._live_regime,
            junction_control_mode=self._live_junction_mode,
            av_cohort_count=len(av_delays),
            human_cohort_count=len(human_delays),
            av_mean_total_delay_s=float(np.mean(av_delays)) if av_delays else 0.0,
            human_mean_total_delay_s=float(np.mean(human_delays)) if human_delays else 0.0,
            emergency_mean_total_delay_s=float(np.mean(emerg_delays)) if emerg_delays else 0.0,
            pedestrian_cohort_count=ped_cohort_count,
            pedestrian_completed_count=ped_completed_count,
            pedestrian_mean_waiting_time_s=float(np.mean(ped_waits)) if ped_waits else 0.0,
            pedestrian_mean_time_loss_s=float(np.mean(ped_losses)) if ped_losses else 0.0,
            pedestrian_near_miss_count=self._total_ped_near_misses,
            pedestrian_collision_count=self._total_ped_collisions,
            weaving_nonstop_traversal_rate=weaving_nonstop_rate,
            mean_junction_crossing_speed_mps=mean_junc_spd,
            cbf_clamp_count=self._total_cbf_clamps,
        )
        return metrics


__all__ = [
    "SumoSimulationAdapter",
]
