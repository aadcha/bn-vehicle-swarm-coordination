#!/usr/bin/env python3
"""Master v0.3 closed-loop evaluation, cross-mode weaving vs TLS, ablation, scaling, & 3D replay suite.

Orchestrates six deterministic, resumable evaluation stages strictly on held-out ``TEST_SEEDS``
(``3000..3014``) for ``bn-vehicle-swarm-coordination`` v0.3.0 (``SCHEMA_VERSION = 3``):

1. ``main``: Multi-city, 3-regime (``pure_av_no_peds``, ``pure_av_with_peds``, ``mixed_human_av_peds``),
   regulated + 100% signal-free ``unregulated`` weaving, and diverse road-event closed-loop evaluation
   across ``grid3x3``, ``cambridge_harvard``, ``manhattan_village``, Zero-Shot OOD ``grid4x4_incident``,
   Zero-Shot OOD ``palo_alto``, and Zero-Shot OOD ``sf_fidi`` against strong traffic-engineering and
   Bayesian coordination baselines.
2. ``crossmode``: Apples-to-apples **Matched-City-Seed Cross-Mode Comparison** comparing 100%
   signal-free ``unregulated`` ``neural_dbn`` continuous 2D conflict-cell weaving against ``regulated``
   ``max_pressure_signal``, ``actuated_signal``, ``fixed_signal``, and ``regulated`` ``neural_dbn``
   (plus ``unregulated`` ``fcfs_reservation`` and ``unregulated_unsignalized``) on the exact same city
   networks (``grid3x3``, ``cambridge_harvard``, OOD ``palo_alto``, OOD ``sf_fidi``) and bit-identical
   per-seed vehicle/pedestrian arrival cohorts, with 10,000-resample paired bootstrap 95% CIs,
   two-sided Wilcoxon signed-rank tests, and step-down Holm-Bonferroni corrections.
3. ``ablations``: Surgical architectural ablations (``neural_dbn`` vs ``no_temporal_prior``,
   ``static_cpd``, ``fixed_route``, ``independent_belief``) across regulated, signal-free weaving,
   mixed human+AV+pedestrian wet-weather, and Zero-Shot OOD incident regimes.
4. ``scaling``: Warmed single-thread CPU DBN structure-update + division-free LBP latency scaling
   across ``N in {16, 32, 64, 128, 256}`` plus closed-loop ``sota_local`` (3.6M) vs ``sota_cloud_xl``
   (26.5M) parameter-scaling comparison when both GPU checkpoints are present.
5. ``plots``: 300-DPI camera-ready publication figures (``fig1``..``fig7``) isolated via
   ``FigureCanvasAgg`` and ``MPLCONFIGDIR`` in ``tempfile.gettempdir()``.
6. ``replays``: Self-contained offline 3D WebGL2 synchronized split-screen HTML comparison replays
   (``outputs/replays/*.html``) plus raw ``EpisodeTraceRecorder`` JSON traces for downstream 60 fps
   Blender Cycles rendering.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

# Prevent multi-process OpenMP / Accelerate CPU thread contention across parallel SUMO workers
# and isolate Matplotlib font cache strictly inside system temp dir BEFORE scientific imports.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
_MPL_CACHE_DIR = Path(tempfile.gettempdir()) / "swarm_mplconfig"
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR))

import argparse  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
import csv  # noqa: E402
from dataclasses import dataclass, fields, replace  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from typing import Any, Final  # noqa: E402

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swarm.config import (  # noqa: E402
    ControlConfig,
    DBNConfig,
    ExperimentConfig,
    ScenarioConfig,
    TEST_SEEDS,
    config_sha256,
    file_sha256,
    load_scenario_config,
)
from swarm.contracts import (  # noqa: E402
    ABLATION_POLICY_NAMES,
    JUNCTION_CONTROL_MODES,
    MAIN_POLICY_NAMES,
    NEURAL_POLICY_NAMES,
    POLICY_NAMES,
    SCHEMA_VERSION,
    TRAFFIC_REGIMES,
    EpisodeMetrics,
)
from swarm.dbn.updater import load_dbn_checkpoint  # noqa: E402
from swarm.env import load_or_build_topology  # noqa: E402
from swarm.logging_utils import (  # noqa: E402
    CheckpointIntegrityError,
    ConfigValidationError,
    EpisodeExecutionError,
    NumericalInvariantError,
    configure_logging,
    fail_loud_entrypoint,
    get_logger,
    require_finite,
)
from swarm.pipelines.benchmark import DEFAULT_BENCHMARK_METHODS, run_scaling_benchmark  # noqa: E402
from swarm.pipelines.evaluator import (  # noqa: E402
    run_single_episode,
    validate_and_hash_checkpoint,
    validate_eval_seeds,
)
from swarm.pipelines.statistics import DEFAULT_SUMMARY_METRICS, compute_paired_statistics  # noqa: E402
from swarm.viz import (  # noqa: E402
    POLICY_COLORS,
    POLICY_LABELS,
    SCENARIO_LABELS,
    export_scene_3d,
    plot_latency_scaling,
    plot_paired_forest,
    plot_scenario_comparison,
    render_publication_plots,
    write_city_3d_viewer,
)

_LOG = get_logger("scripts.run_v03_eval")

VALID_STAGES: Final[tuple[str, ...]] = (
    "main",
    "crossmode",
    "ablations",
    "scaling",
    "plots",
    "replays",
)

# Extended v0.3 metrics tracked in statistical comparisons (covering all 3 regimes + weaving + safety)
V03_STAT_METRICS: Final[tuple[str, ...]] = (
    *DEFAULT_SUMMARY_METRICS,
    "av_mean_total_delay_s",
    "human_mean_total_delay_s",
    "emergency_mean_total_delay_s",
    "pedestrian_mean_waiting_time_s",
    "pedestrian_mean_time_loss_s",
    "pedestrian_near_miss_count",
    "pedestrian_collision_count",
    "weaving_nonstop_traversal_rate",
    "mean_junction_crossing_speed_mps",
    "cbf_clamp_count",
    "collision_count",
)

# Core 13-scenario multi-city, 3-regime, regulated + unregulated weaving, & road-event flagship suite
CORE_REGULATED_SCENARIOS: Final[tuple[str, ...]] = (
    "grid3x3_nominal",
    "grid3x3_noisy_dropout",
    "cambridge_harvard_mixed_rain",
    "manhattan_village_mixed_rush",
    "grid4x4_incident",
    "palo_alto_pure_av_peds",
    "palo_alto_mixed_events",
    "sf_fidi_mixed_canyon_events",
)

CORE_UNREGULATED_SCENARIOS: Final[tuple[str, ...]] = (
    "grid3x3_unregulated_weave",
    "cambridge_harvard_unregulated_peds",
    "manhattan_village_unregulated_weave",
    "palo_alto_unregulated_weave",
    "sf_fidi_unregulated_weave",
)

EXTRA_SCENARIOS_FOR_ALL_17: Final[tuple[tuple[str, str], ...]] = (
    ("grid3x3_rush_asymmetric", "regulated"),
    ("grid3x3_mixed_events", "regulated"),
    ("osm_palo_alto_rush", "regulated"),
    ("grid3x3_unregulated_peds", "unregulated"),
)

REGULATED_MAIN_POLICIES: Final[tuple[str, ...]] = (
    "neural_dbn",
    "online_bic_dbn",
    "heuristic_radius_dbn",
    "independent_belief",
    "fcfs_reservation",
    "max_pressure_signal",
    "actuated_signal",
    "fixed_signal",
)

UNREGULATED_MAIN_POLICIES: Final[tuple[str, ...]] = (
    "neural_dbn",
    "online_bic_dbn",
    "heuristic_radius_dbn",
    "independent_belief",
    "fcfs_reservation",
    "unregulated_unsignalized",
)

ABLATION_SCENARIOS: Final[tuple[str, ...]] = (
    "grid3x3_noisy_dropout",
    "grid3x3_unregulated_weave",
    "cambridge_harvard_mixed_rain",
    "grid4x4_incident",
    "palo_alto_unregulated_weave",
    "sf_fidi_mixed_canyon_events",
)

ABLATION_SUITE_POLICIES: Final[tuple[str, ...]] = (
    "neural_dbn",
    "no_temporal_prior",
    "static_cpd",
    "fixed_route",
    "independent_belief",
)

ARCH_SCALING_SCENARIOS: Final[tuple[str, ...]] = (
    "grid4x4_incident",
    "palo_alto_unregulated_weave",
    "palo_alto_mixed_events",
    "sf_fidi_mixed_canyon_events",
)

# Matched-City-Seed Cross-Mode specs: identical city .net.xml & (scenario_id, network_id) -> bit-identical cohorts
CROSSMODE_CITY_SPECS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        "crossmode_grid3x3",
        "grid3x3_unregulated_weave",
        "configs/networks/grid3x3.net.xml",
        "3x3 Urban Grid\n[100% AV]",
    ),
    (
        "crossmode_cambridge_harvard",
        "cambridge_harvard_unregulated_peds",
        "configs/networks/cambridge_harvard.net.xml",
        "Cambridge Harvard Sq\n[AV + Peds]",
    ),
    (
        "crossmode_palo_alto",
        "palo_alto_unregulated_weave",
        "configs/networks/palo_alto_clean.net.xml",
        "Downtown Palo Alto\n[Zero-Shot OOD]",
    ),
    (
        "crossmode_sf_fidi",
        "sf_fidi_unregulated_weave",
        "configs/networks/sf_fidi.net.xml",
        "SF Financial District\n[Angled 5/6-Way OOD]",
    ),
)

CROSSMODE_ARMS: Final[tuple[tuple[str, str, str], ...]] = (
    # (arm_label, junction_control_mode, underlying_policy_name)
    ("neural_dbn_unregulated", "unregulated", "neural_dbn"),
    ("fcfs_reservation_unregulated", "unregulated", "fcfs_reservation"),
    ("unregulated_unsignalized", "unregulated", "unregulated_unsignalized"),
    ("neural_dbn_regulated", "regulated", "neural_dbn"),
    ("max_pressure_signal_regulated", "regulated", "max_pressure_signal"),
    ("actuated_signal_regulated", "regulated", "actuated_signal"),
    ("fixed_signal_regulated", "regulated", "fixed_signal"),
)

CROSSMODE_LABELS: Final[dict[str, str]] = {
    "neural_dbn_unregulated": "Signal-Free Neural DBN Weave (Ours)",
    "fcfs_reservation_unregulated": "Signal-Free AIM FCFS Reservation",
    "unregulated_unsignalized": "Signal-Free Uncoordinated IDM",
    "neural_dbn_regulated": "Regulated TLS Neural DBN",
    "max_pressure_signal_regulated": "Regulated Max-Pressure TLS",
    "actuated_signal_regulated": "Regulated Gap-Actuated TLS",
    "fixed_signal_regulated": "Regulated Fixed-Time TLS",
}

CROSSMODE_COLORS: Final[dict[str, str]] = {
    "neural_dbn_unregulated": "#0b3c5d",
    "fcfs_reservation_unregulated": "#e69f00",
    "unregulated_unsignalized": "#b45309",
    "neural_dbn_regulated": "#009e73",
    "max_pressure_signal_regulated": "#882255",
    "actuated_signal_regulated": "#5c6bc0",
    "fixed_signal_regulated": "#7f8c8d",
}

REPLAY_SPECS: Final[tuple[tuple[str, str, str, str, str], ...]] = (
    # (output_stem, scenario_id, primary_policy, compare_policy, viewer_title)
    (
        "palo_alto_unregulated_weave_neural_vs_fcfs_seed3000",
        "palo_alto_unregulated_weave",
        "neural_dbn",
        "fcfs_reservation",
        "Downtown Palo Alto (Zero-Shot OOD) — Signal-Free Neural DBN Weaving vs AIM FCFS Reservation",
    ),
    (
        "sf_fidi_unregulated_weave_neural_vs_unsignalized_seed3000",
        "sf_fidi_unregulated_weave",
        "neural_dbn",
        "unregulated_unsignalized",
        "SF Financial District (Angled 5/6-Way OOD) — Signal-Free Neural DBN Weaving vs Uncoordinated",
    ),
    (
        "sf_fidi_mixed_canyon_events_neural_vs_maxpressure_seed3000",
        "sf_fidi_mixed_canyon_events",
        "neural_dbn",
        "max_pressure_signal",
        "SF Financial District Mixed Fleet + Peds + Urban Canyon Events — Neural DBN vs Max-Pressure TLS",
    ),
    (
        "cambridge_harvard_mixed_rain_neural_vs_maxpressure_seed3000",
        "cambridge_harvard_mixed_rain",
        "neural_dbn",
        "max_pressure_signal",
        "Cambridge Harvard Square Heavy Rain (grip_mu=0.40) Mixed Fleet — Neural DBN vs Max-Pressure TLS",
    ),
)


@dataclass(frozen=True)
class EpisodeTaskSpec:
    """Single deterministic closed-loop evaluation task specification."""

    task_key: tuple[str, str, int]
    output_policy_label: str
    exp_cfg: ExperimentConfig
    underlying_policy_name: str
    seed: int
    checkpoint_path: Path | None
    expected_ckpt_sha: str | None
    expected_cfg_sha: str


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as deterministic sorted JSON atomically via ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.pid{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, episodes: Sequence[EpisodeMetrics]) -> None:
    """Write sorted ``EpisodeMetrics`` rows as CSV atomically via ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(EpisodeMetrics)]
    tmp = path.parent / f".{path.name}.pid{os.getpid()}.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        for ep in episodes:
            writer.writerow(ep.to_dict())
    os.replace(tmp, path)


def _resolve_git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        sha = proc.stdout.strip()
        if proc.returncode == 0 and len(sha) >= 7:
            return sha
    except Exception as exc:
        _LOG.error("Failed to query git commit SHA: %s", exc)
        raise
    return "unknown"


def _resolve_checkpoint_file(raw_path: Path | str) -> Path:
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = (REPO_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    if cand.is_dir() and (cand / "neural_dbn.pt").is_file():
        return (cand / "neural_dbn.pt").resolve()
    return cand


def _load_scenario_by_id(scenario_id: str, *, backend: str | None = None) -> ScenarioConfig:
    json_path = REPO_ROOT / "configs" / "scenarios" / f"{scenario_id}.json"
    if not json_path.is_file():
        raise ConfigValidationError(
            f"Scenario JSON does not exist: {json_path}",
            context={"scenario_id": scenario_id, "path": str(json_path)},
        )
    scen = load_scenario_config(json_path, must_exist_network_files=True, repo_root=REPO_ROOT)
    net_abs, poly_abs = scen.resolve_paths(repo_root=REPO_ROOT, must_exist=True)
    scen = replace(
        scen,
        net_xml_path=str(net_abs),
        poly_xml_path=str(poly_abs) if poly_abs is not None else None,
    )
    if backend is not None and backend != scen.sumo_backend:
        scen = replace(scen, sumo_backend=backend)  # type: ignore[arg-type]
    return scen


def _subprocess_episode_worker(
    exp_cfg: ExperimentConfig,
    underlying_policy_name: str,
    output_policy_label: str,
    seed: int,
    ckpt_str: str | None,
    allow_ci_micro: bool,
    out_dir_str: str,
) -> EpisodeMetrics:
    """Isolated worker entry point with single-thread PyTorch & SWIG-safe exception wrapping."""
    torch.set_num_threads(1)
    out_dir = Path(out_dir_str)

    @fail_loud_entrypoint(out_dir)
    def _run() -> EpisodeMetrics:
        metrics, _ = run_single_episode(
            exp_cfg=exp_cfg,
            policy_name=underlying_policy_name,
            seed=seed,
            checkpoint_path=Path(ckpt_str) if ckpt_str is not None else None,
            record_trace=False,
            allow_ci_micro=allow_ci_micro,
        )
        if output_policy_label != underlying_policy_name:
            metrics = replace(metrics, policy_name=output_policy_label)
        return metrics

    try:
        return _run()
    except Exception as exc:
        _LOG.error(
            "Worker failed on scenario=%s policy=%s (raw=%s) seed=%d: %s: %s",
            exp_cfg.scenario.scenario_id,
            output_policy_label,
            underlying_policy_name,
            seed,
            type(exc).__name__,
            exc,
        )
        raise EpisodeExecutionError(
            f"{type(exc).__name__}: {exc}",
            context={
                "scenario_id": exp_cfg.scenario.scenario_id,
                "policy_name": output_policy_label,
                "underlying_policy": underlying_policy_name,
                "seed": seed,
            },
        ) from None


def _load_existing_episodes(
    episodes_json_path: Path,
) -> dict[tuple[str, str, int], EpisodeMetrics]:
    """Load previously flushed ``EpisodeMetrics`` keyed by ``(scenario_id, policy_name, seed)``."""
    if not episodes_json_path.is_file():
        return {}
    try:
        raw_list = json.loads(episodes_json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _LOG.error("Failed reading existing episodes cache at %s: %s", episodes_json_path, exc)
        raise
    if not isinstance(raw_list, list):
        raise ConfigValidationError(f"Expected JSON list in {episodes_json_path}, got {type(raw_list).__name__}.")
    valid_fields = {f.name for f in fields(EpisodeMetrics)}
    cached: dict[tuple[str, str, int], EpisodeMetrics] = {}
    for row in raw_list:
        if not isinstance(row, Mapping):
            continue
        filtered_kwargs = {k: v for k, v in row.items() if k in valid_fields}
        ep = EpisodeMetrics(**filtered_kwargs)
        cached[(ep.scenario_id, ep.policy_name, int(ep.seed))] = ep
    return cached


def _execute_resumable_tasks(
    suite_name: str,
    tasks: Sequence[EpisodeTaskSpec],
    out_dir: Path,
    *,
    max_workers: int,
    allow_ci_micro: bool,
    resume: bool,
) -> list[EpisodeMetrics]:
    """Execute ``tasks`` across ``ProcessPoolExecutor``, reusing verified cached rows when ``resume``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_json = out_dir / "episodes.json"
    episodes_csv = out_dir / "episodes.csv"

    completed_by_key: dict[tuple[str, str, int], EpisodeMetrics] = {}
    if resume:
        cached = _load_existing_episodes(episodes_json)
        for t in tasks:
            prev = cached.get(t.task_key)
            if prev is None:
                continue
            ckpt_ok = t.expected_ckpt_sha is None or prev.checkpoint_sha256 == t.expected_ckpt_sha
            cfg_ok = prev.config_sha256 == t.expected_cfg_sha
            if ckpt_ok and cfg_ok:
                completed_by_key[t.task_key] = prev

    pending = [t for t in tasks if t.task_key not in completed_by_key]
    _LOG.info(
        "[%s] Total tasks=%d | Cached=%d | Pending=%d | Workers=%d",
        suite_name,
        len(tasks),
        len(completed_by_key),
        len(pending),
        max_workers,
    )

    def _flush() -> None:
        ordered = sorted(completed_by_key.values(), key=lambda m: (m.scenario_id, m.policy_name, m.seed))
        _atomic_write_json(episodes_json, [m.to_dict() for m in ordered])
        _atomic_write_csv(episodes_csv, ordered)

    if not pending:
        ordered_cached = sorted(completed_by_key.values(), key=lambda m: (m.scenario_id, m.policy_name, m.seed))
        _flush()
        return ordered_cached

    t_suite0 = time.perf_counter()
    if max_workers == 1 or len(pending) == 1:
        for t in pending:
            ep = _subprocess_episode_worker(
                t.exp_cfg,
                t.underlying_policy_name,
                t.output_policy_label,
                t.seed,
                str(t.checkpoint_path) if t.checkpoint_path is not None else None,
                allow_ci_micro,
                str(out_dir),
            )
            if ep.teleport_count != 0:
                raise NumericalInvariantError(
                    f"Non-zero SUMO teleport_count={ep.teleport_count} in {suite_name}: "
                    f"{ep.scenario_id} | {ep.policy_name} | seed={ep.seed}",
                    context=ep.to_dict(),
                )
            completed_by_key[t.task_key] = ep
            _flush()
            _LOG.info(
                "[%s %d/%d] %s | %s | seed=%d | delay=%.2fs | stops=%.2f | weave=%.2f | coll=%d",
                suite_name,
                len(completed_by_key),
                len(tasks),
                ep.scenario_id,
                ep.policy_name,
                ep.seed,
                ep.cohort_mean_total_delay_s,
                ep.mean_stops_per_veh,
                ep.weaving_nonstop_traversal_rate,
                ep.collision_count,
            )
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(max_workers, len(pending)), mp_context=ctx) as pool:
            fut_map = {
                pool.submit(
                    _subprocess_episode_worker,
                    t.exp_cfg,
                    t.underlying_policy_name,
                    t.output_policy_label,
                    t.seed,
                    str(t.checkpoint_path) if t.checkpoint_path is not None else None,
                    allow_ci_micro,
                    str(out_dir),
                ): t
                for t in pending
            }
            for fut in as_completed(fut_map):
                t_spec = fut_map[fut]
                try:
                    ep = fut.result()
                except Exception as exc:
                    for p_fut in fut_map:
                        p_fut.cancel()
                    _LOG.error(
                        "[%s] Worker failed on %s | %s | seed=%d: %s",
                        suite_name,
                        t_spec.task_key[0],
                        t_spec.task_key[1],
                        t_spec.seed,
                        exc,
                    )
                    raise EpisodeExecutionError(
                        f"[{suite_name}] Failed on scenario={t_spec.task_key[0]!r}, "
                        f"policy={t_spec.task_key[1]!r}, seed={t_spec.seed}: {exc}",
                        context={
                            "suite": suite_name,
                            "scenario_id": t_spec.task_key[0],
                            "policy_name": t_spec.task_key[1],
                            "seed": t_spec.seed,
                        },
                    ) from exc

                if ep.teleport_count != 0:
                    for p_fut in fut_map:
                        p_fut.cancel()
                    raise NumericalInvariantError(
                        f"Non-zero SUMO teleport_count={ep.teleport_count} in {suite_name}: "
                        f"{ep.scenario_id} | {ep.policy_name} | seed={ep.seed}",
                        context=ep.to_dict(),
                    )
                completed_by_key[t_spec.task_key] = ep
                _flush()
                elapsed_s = time.perf_counter() - t_suite0
                _LOG.info(
                    "[%s %d/%d | %.1fs] %s | %s | seed=%d | delay=%.2fs | weave=%.2f | coll=%d",
                    suite_name,
                    len(completed_by_key),
                    len(tasks),
                    elapsed_s,
                    ep.scenario_id,
                    ep.policy_name,
                    ep.seed,
                    ep.cohort_mean_total_delay_s,
                    ep.weaving_nonstop_traversal_rate,
                    ep.collision_count,
                )

    ordered_final = sorted(completed_by_key.values(), key=lambda m: (m.scenario_id, m.policy_name, m.seed))
    _flush()
    return ordered_final


def _build_suite_summary_payload(
    *,
    episodes: Sequence[EpisodeMetrics],
    scenarios: Sequence[ScenarioConfig],
    policies: Sequence[str],
    reference_policy: str,
    seeds: Sequence[int],
    bootstrap_resamples: int,
    ckpt_path: Path | None,
    ckpt_sha: str | None,
    dbn_cfg: DBNConfig,
    control_cfg: ControlConfig,
    require_test_seeds: bool,
) -> dict[str, Any]:
    """Build ``summary.json`` compatible with ``swarm.viz.plots_2d`` & ``statistics``."""
    stat_res = compute_paired_statistics(
        episodes,
        reference_policy=reference_policy,
        metrics=V03_STAT_METRICS,
        n_resamples=bootstrap_resamples,
        rng_seed=202611,
    )
    scenarios_map = stat_res["scenarios"]
    scen_ids = [s.scenario_id for s in scenarios if s.scenario_id in scenarios_map]
    ordered_scenarios = {sid: scenarios_map[sid] for sid in scen_ids}

    by_regime: dict[str, dict[str, Any]] = {}
    for reg in TRAFFIC_REGIMES:
        r_ids = [s.scenario_id for s in scenarios if s.traffic_regime == reg and s.scenario_id in ordered_scenarios]
        if r_ids:
            by_regime[reg] = {sid: ordered_scenarios[sid] for sid in r_ids}

    by_mode: dict[str, dict[str, Any]] = {}
    for mode in JUNCTION_CONTROL_MODES:
        m_ids = [
            s.scenario_id
            for s in scenarios
            if s.junction_control_mode == mode and s.scenario_id in ordered_scenarios
        ]
        if m_ids:
            by_mode[mode] = {sid: ordered_scenarios[sid] for sid in m_ids}

    by_city: dict[str, dict[str, Any]] = {}
    for city in sorted({s.city_name for s in scenarios}):
        c_ids = [s.scenario_id for s in scenarios if s.city_name == city and s.scenario_id in ordered_scenarios]
        if c_ids:
            by_city[city] = {sid: ordered_scenarios[sid] for sid in c_ids}

    net_shas: dict[str, str] = {}
    scen_shas: dict[str, str] = {}
    for scen in scenarios:
        scen_shas[scen.scenario_id] = config_sha256(scen)
        net_p = Path(scen.net_xml_path)
        if net_p.is_file():
            net_shas[scen.scenario_id] = file_sha256(net_p)

    provenance: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "git_commit": _resolve_git_commit_sha(),
        "checkpoint_path": str(ckpt_path) if ckpt_path is not None else None,
        "checkpoint_sha256": ckpt_sha,
        "model_preset": dbn_cfg.model_preset,
        "dbn_config_sha256": config_sha256(dbn_cfg),
        "control_config_sha256": config_sha256(control_cfg),
        "scenario_config_sha256s": scen_shas,
        "network_xml_sha256s": net_shas,
        "require_test_seeds": require_test_seeds,
        "seeds": [int(s) for s in seeds],
        "policies": list(policies),
        "scenarios": scen_ids,
        "traffic_regimes": {s.scenario_id: s.traffic_regime for s in scenarios},
        "junction_control_modes": {s.scenario_id: s.junction_control_mode for s in scenarios},
        "cities": {s.scenario_id: s.city_name for s in scenarios},
        "ood_flags": {s.scenario_id: bool(s.is_ood_regime) for s in scenarios},
        "bootstrap_resamples": bootstrap_resamples,
        "num_episodes": len(episodes),
        "total_teleports": int(sum(m.teleport_count for m in episodes)),
        "total_collisions": int(sum(m.collision_count for m in episodes)),
        "total_pedestrian_collisions": int(sum(m.pedestrian_collision_count for m in episodes)),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "primary_policy": reference_policy,
        "scenario_ids": scen_ids,
        "scenarios": ordered_scenarios,
        "by_traffic_regime": by_regime,
        "by_junction_control_mode": by_mode,
        "by_city": by_city,
        "policies": list(policies),
        "seeds": [int(s) for s in seeds],
        "num_episodes": len(episodes),
        "provenance": provenance,
    }


# =============================================================================
# Stage 1: Main Multi-City, 3-Regime, Regulated + Unregulated Weaving, & Events
# =============================================================================


def run_stage_main(
    *,
    ckpt_path: Path,
    ckpt_sha: str,
    dbn_cfg: DBNConfig,
    control_cfg: ControlConfig,
    seeds: Sequence[int],
    output_root: Path,
    max_workers: int,
    bootstrap_resamples: int,
    all_17_scenarios: bool,
    backend: str | None,
    allow_ci_micro: bool,
    require_test_seeds: bool,
    resume: bool,
) -> tuple[dict[str, Any], list[EpisodeMetrics]]:
    """Run Stage 1 multi-city, 3-regime, regulated + unregulated weaving evaluation."""
    suite_dir = output_root / "main"
    reg_ids = list(CORE_REGULATED_SCENARIOS)
    unreg_ids = list(CORE_UNREGULATED_SCENARIOS)
    if all_17_scenarios:
        for sid, mode in EXTRA_SCENARIOS_FOR_ALL_17:
            if mode == "regulated" and sid not in reg_ids:
                reg_ids.append(sid)
            elif mode == "unregulated" and sid not in unreg_ids:
                unreg_ids.append(sid)

    reg_scenarios = [_load_scenario_by_id(sid, backend=backend) for sid in reg_ids]
    unreg_scenarios = [_load_scenario_by_id(sid, backend=backend) for sid in unreg_ids]
    all_scenarios = [*reg_scenarios, *unreg_scenarios]

    tasks: list[EpisodeTaskSpec] = []
    for scen in reg_scenarios:
        exp_cfg = ExperimentConfig(
            scenario=scen,
            dbn=dbn_cfg,
            control=control_cfg,
            max_parallel_workers=8,
            bootstrap_resamples=bootstrap_resamples,
        )
        cfg_sha = config_sha256(exp_cfg)
        for pol in REGULATED_MAIN_POLICIES:
            uses_neural = pol in NEURAL_POLICY_NAMES
            for seed in seeds:
                tasks.append(
                    EpisodeTaskSpec(
                        task_key=(scen.scenario_id, pol, int(seed)),
                        output_policy_label=pol,
                        exp_cfg=exp_cfg,
                        underlying_policy_name=pol,
                        seed=int(seed),
                        checkpoint_path=ckpt_path if uses_neural else None,
                        expected_ckpt_sha=ckpt_sha if uses_neural else None,
                        expected_cfg_sha=cfg_sha,
                    )
                )

    for scen in unreg_scenarios:
        exp_cfg = ExperimentConfig(
            scenario=scen,
            dbn=dbn_cfg,
            control=control_cfg,
            max_parallel_workers=8,
            bootstrap_resamples=bootstrap_resamples,
        )
        cfg_sha = config_sha256(exp_cfg)
        for pol in UNREGULATED_MAIN_POLICIES:
            uses_neural = pol in NEURAL_POLICY_NAMES
            for seed in seeds:
                tasks.append(
                    EpisodeTaskSpec(
                        task_key=(scen.scenario_id, pol, int(seed)),
                        output_policy_label=pol,
                        exp_cfg=exp_cfg,
                        underlying_policy_name=pol,
                        seed=int(seed),
                        checkpoint_path=ckpt_path if uses_neural else None,
                        expected_ckpt_sha=ckpt_sha if uses_neural else None,
                        expected_cfg_sha=cfg_sha,
                    )
                )

    episodes = _execute_resumable_tasks(
        "Stage1-Main",
        tasks,
        suite_dir,
        max_workers=max_workers,
        allow_ci_micro=allow_ci_micro,
        resume=resume,
    )

    union_policies = [p for p in MAIN_POLICY_NAMES if p in (*REGULATED_MAIN_POLICIES, *UNREGULATED_MAIN_POLICIES)]
    summary = _build_suite_summary_payload(
        episodes=episodes,
        scenarios=all_scenarios,
        policies=union_policies,
        reference_policy="neural_dbn",
        seeds=seeds,
        bootstrap_resamples=bootstrap_resamples,
        ckpt_path=ckpt_path,
        ckpt_sha=ckpt_sha,
        dbn_cfg=dbn_cfg,
        control_cfg=control_cfg,
        require_test_seeds=require_test_seeds,
    )
    _atomic_write_json(suite_dir / "summary.json", summary)
    _atomic_write_json(suite_dir / "provenance.json", summary["provenance"])

    reg_eps = [m for m in episodes if m.scenario_id in set(reg_ids)]
    reg_summary = _build_suite_summary_payload(
        episodes=reg_eps,
        scenarios=reg_scenarios,
        policies=REGULATED_MAIN_POLICIES,
        reference_policy="neural_dbn",
        seeds=seeds,
        bootstrap_resamples=bootstrap_resamples,
        ckpt_path=ckpt_path,
        ckpt_sha=ckpt_sha,
        dbn_cfg=dbn_cfg,
        control_cfg=control_cfg,
        require_test_seeds=require_test_seeds,
    )
    _atomic_write_json(suite_dir / "regulated_summary.json", reg_summary)

    unreg_eps = [m for m in episodes if m.scenario_id in set(unreg_ids)]
    unreg_summary = _build_suite_summary_payload(
        episodes=unreg_eps,
        scenarios=unreg_scenarios,
        policies=UNREGULATED_MAIN_POLICIES,
        reference_policy="neural_dbn",
        seeds=seeds,
        bootstrap_resamples=bootstrap_resamples,
        ckpt_path=ckpt_path,
        ckpt_sha=ckpt_sha,
        dbn_cfg=dbn_cfg,
        control_cfg=control_cfg,
        require_test_seeds=require_test_seeds,
    )
    _atomic_write_json(suite_dir / "unregulated_summary.json", unreg_summary)

    return summary, episodes


# =============================================================================
# Stage 2: Matched-City-Seed Cross-Mode Comparison (Signal-Free Weaving vs TLS)
# =============================================================================


def run_stage_crossmode(
    *,
    ckpt_path: Path,
    ckpt_sha: str,
    dbn_cfg: DBNConfig,
    control_cfg: ControlConfig,
    seeds: Sequence[int],
    output_root: Path,
    max_workers: int,
    bootstrap_resamples: int,
    backend: str | None,
    allow_ci_micro: bool,
    require_test_seeds: bool,
    resume: bool,
) -> dict[str, Any]:
    """Run Stage 2 Matched-City-Seed Cross-Mode Comparison on bit-identical per-seed cohorts."""
    suite_dir = output_root / "crossmode"
    tasks: list[EpisodeTaskSpec] = []
    canonical_scenarios: list[ScenarioConfig] = []

    for cross_id, template_scen_id, reg_net_rel, _ in CROSSMODE_CITY_SPECS:
        base_scen = _load_scenario_by_id(template_scen_id, backend=backend)
        reg_net_abs = (REPO_ROOT / reg_net_rel).resolve()
        if not reg_net_abs.is_file():
            raise ConfigValidationError(f"Missing regulated city network XML for cross-mode: {reg_net_abs}")

        # Shared scenario_id & network_id guarantee 100% bit-identical .rou.xml departures & OD routes per seed!
        scen_unreg = replace(
            base_scen,
            scenario_id=cross_id,
            network_id=cross_id,
            net_xml_path=str(reg_net_abs),
            junction_control_mode="unregulated",
        )
        scen_reg = replace(
            base_scen,
            scenario_id=cross_id,
            network_id=cross_id,
            net_xml_path=str(reg_net_abs),
            junction_control_mode="regulated",
        )
        canonical_scenarios.append(scen_unreg)

        for arm_label, arm_mode, raw_pol in CROSSMODE_ARMS:
            scen_obj = scen_unreg if arm_mode == "unregulated" else scen_reg
            exp_cfg = ExperimentConfig(
                scenario=scen_obj,
                dbn=dbn_cfg,
                control=control_cfg,
                max_parallel_workers=8,
                bootstrap_resamples=bootstrap_resamples,
            )
            cfg_sha = config_sha256(exp_cfg)
            uses_neural = raw_pol in NEURAL_POLICY_NAMES
            for seed in seeds:
                tasks.append(
                    EpisodeTaskSpec(
                        task_key=(cross_id, arm_label, int(seed)),
                        output_policy_label=arm_label,
                        exp_cfg=exp_cfg,
                        underlying_policy_name=raw_pol,
                        seed=int(seed),
                        checkpoint_path=ckpt_path if uses_neural else None,
                        expected_ckpt_sha=ckpt_sha if uses_neural else None,
                        expected_cfg_sha=cfg_sha,
                    )
                )

    episodes = _execute_resumable_tasks(
        "Stage2-CrossMode",
        tasks,
        suite_dir,
        max_workers=max_workers,
        allow_ci_micro=allow_ci_micro,
        resume=resume,
    )

    # Strictly verify bit-identical scheduled cohort sizes across all 7 cross-mode arms per (city, seed)
    by_city_seed: dict[tuple[str, int], list[EpisodeMetrics]] = {}
    for ep in episodes:
        by_city_seed.setdefault((ep.scenario_id, int(ep.seed)), []).append(ep)
    for (cid, s_val), group_eps in sorted(by_city_seed.items()):
        cohort_sizes = {m.cohort_size for m in group_eps}
        if len(cohort_sizes) != 1:
            raise NumericalInvariantError(
                f"Cross-mode cohort_size mismatch on ({cid}, seed={s_val}): {cohort_sizes}",
                context={"scenario_id": cid, "seed": s_val, "cohort_sizes": sorted(cohort_sizes)},
            )

    arm_labels = [a[0] for a in CROSSMODE_ARMS]
    summary = _build_suite_summary_payload(
        episodes=episodes,
        scenarios=canonical_scenarios,
        policies=arm_labels,
        reference_policy="neural_dbn_unregulated",
        seeds=seeds,
        bootstrap_resamples=bootstrap_resamples,
        ckpt_path=ckpt_path,
        ckpt_sha=ckpt_sha,
        dbn_cfg=dbn_cfg,
        control_cfg=control_cfg,
        require_test_seeds=require_test_seeds,
    )
    summary["crossmode_arms"] = [
        {"arm_label": a_lbl, "junction_control_mode": a_mode, "underlying_policy": a_pol}
        for a_lbl, a_mode, a_pol in CROSSMODE_ARMS
    ]
    summary["cohort_parity_verified"] = True
    _atomic_write_json(suite_dir / "summary.json", summary)
    _atomic_write_json(suite_dir / "provenance.json", summary["provenance"])
    return summary


# =============================================================================
# Stage 3: Surgical Component Ablations
# =============================================================================


def run_stage_ablations(
    *,
    ckpt_path: Path,
    ckpt_sha: str,
    dbn_cfg: DBNConfig,
    control_cfg: ControlConfig,
    seeds: Sequence[int],
    output_root: Path,
    max_workers: int,
    bootstrap_resamples: int,
    backend: str | None,
    allow_ci_micro: bool,
    require_test_seeds: bool,
    resume: bool,
    main_episodes_cache: Sequence[EpisodeMetrics] | None = None,
) -> dict[str, Any]:
    """Run Stage 3 surgical component ablations, reusing verified ``neural_dbn`` & ``independent_belief`` rows."""
    suite_dir = output_root / "ablations"
    suite_dir.mkdir(parents=True, exist_ok=True)
    ablation_scenarios = [_load_scenario_by_id(sid, backend=backend) for sid in ABLATION_SCENARIOS]

    # Seed ablations/episodes.json from Stage 1 cache for shared policies when available
    if resume:
        existing_abl = _load_existing_episodes(suite_dir / "episodes.json")
        source_rows: list[EpisodeMetrics] = list(main_episodes_cache or ())
        if not source_rows and (output_root / "main" / "episodes.json").is_file():
            source_rows = list(_load_existing_episodes(output_root / "main" / "episodes.json").values())
        abl_scen_set = set(ABLATION_SCENARIOS)
        shared_pols = {"neural_dbn", "independent_belief"}
        updated_seed_cache = False
        for m in source_rows:
            if m.scenario_id in abl_scen_set and m.policy_name in shared_pols:
                key = (m.scenario_id, m.policy_name, int(m.seed))
                if key not in existing_abl:
                    existing_abl[key] = m
                    updated_seed_cache = True
        if updated_seed_cache:
            ordered_pre = sorted(existing_abl.values(), key=lambda x: (x.scenario_id, x.policy_name, x.seed))
            _atomic_write_json(suite_dir / "episodes.json", [x.to_dict() for x in ordered_pre])

    tasks: list[EpisodeTaskSpec] = []
    for scen in ablation_scenarios:
        exp_cfg = ExperimentConfig(
            scenario=scen,
            dbn=dbn_cfg,
            control=control_cfg,
            max_parallel_workers=8,
            bootstrap_resamples=bootstrap_resamples,
        )
        cfg_sha = config_sha256(exp_cfg)
        for pol in ABLATION_SUITE_POLICIES:
            uses_neural = pol in NEURAL_POLICY_NAMES
            for seed in seeds:
                tasks.append(
                    EpisodeTaskSpec(
                        task_key=(scen.scenario_id, pol, int(seed)),
                        output_policy_label=pol,
                        exp_cfg=exp_cfg,
                        underlying_policy_name=pol,
                        seed=int(seed),
                        checkpoint_path=ckpt_path if uses_neural else None,
                        expected_ckpt_sha=ckpt_sha if uses_neural else None,
                        expected_cfg_sha=cfg_sha,
                    )
                )

    episodes = _execute_resumable_tasks(
        "Stage3-Ablations",
        tasks,
        suite_dir,
        max_workers=max_workers,
        allow_ci_micro=allow_ci_micro,
        resume=resume,
    )

    summary = _build_suite_summary_payload(
        episodes=episodes,
        scenarios=ablation_scenarios,
        policies=ABLATION_SUITE_POLICIES,
        reference_policy="neural_dbn",
        seeds=seeds,
        bootstrap_resamples=bootstrap_resamples,
        ckpt_path=ckpt_path,
        ckpt_sha=ckpt_sha,
        dbn_cfg=dbn_cfg,
        control_cfg=control_cfg,
        require_test_seeds=require_test_seeds,
    )
    _atomic_write_json(suite_dir / "summary.json", summary)
    _atomic_write_json(suite_dir / "provenance.json", summary["provenance"])
    return summary


# =============================================================================
# Stage 4: CPU Latency Scaling & sota_local vs sota_cloud_xl Architecture Scaling
# =============================================================================


def run_stage_scaling(
    *,
    ckpt_path: Path,
    ckpt_sha: str,
    dbn_cfg: DBNConfig,
    control_cfg: ControlConfig,
    local_ckpt_path: Path | None,
    xl_ckpt_path: Path | None,
    seeds: Sequence[int],
    output_root: Path,
    max_workers: int,
    bootstrap_resamples: int,
    backend: str | None,
    allow_ci_micro: bool,
    require_test_seeds: bool,
    resume: bool,
    main_episodes_cache: Sequence[EpisodeMetrics] | None = None,
) -> dict[str, Any]:
    """Run CPU DBN latency scaling (N=16..256) and closed-loop 3.6M vs 26.5M preset scaling."""
    torch.set_num_threads(1)
    suite_dir = output_root / "scaling"
    suite_dir.mkdir(parents=True, exist_ok=True)

    primary_latency_path = suite_dir / "cpu_latency_scaling.json"
    latency_report = run_scaling_benchmark(
        output_path=primary_latency_path,
        swarm_sizes=(16, 32, 64, 128, 256),
        methods=DEFAULT_BENCHMARK_METHODS,
        checkpoint_path=ckpt_path,
        model_preset=dbn_cfg.model_preset,
        dbn_cfg=replace(dbn_cfg, inference_device="cpu"),
        warmup_repeats=5,
        repeats=25,
        allow_ci_micro=allow_ci_micro,
        seed=202611,
    )
    _atomic_write_json(REPO_ROOT / "outputs" / "benchmark" / "cpu_latency_scaling_v03.json", latency_report)

    preset_comparison: dict[str, Any] = {
        "primary_latency_report_path": str(primary_latency_path),
        "primary_preset": dbn_cfg.model_preset,
    }

    has_both_gpu_presets = (
        local_ckpt_path is not None
        and local_ckpt_path.is_file()
        and xl_ckpt_path is not None
        and xl_ckpt_path.is_file()
    )
    if has_both_gpu_presets:
        assert local_ckpt_path is not None and xl_ckpt_path is not None
        local_sha = validate_and_hash_checkpoint(
            local_ckpt_path,
            allow_ci_micro=allow_ci_micro,
            require_calibrated=True,
        )
        xl_sha = validate_and_hash_checkpoint(
            xl_ckpt_path,
            allow_ci_micro=allow_ci_micro,
            require_calibrated=True,
        )
        local_lat = run_scaling_benchmark(
            output_path=suite_dir / "cpu_latency_sota_local.json",
            swarm_sizes=(16, 32, 64, 128, 256),
            methods=("neural_dbn",),
            checkpoint_path=local_ckpt_path,
            model_preset="sota_local",
            dbn_cfg=replace(dbn_cfg, model_preset="sota_local", inference_device="cpu"),
            warmup_repeats=5,
            repeats=25,
            allow_ci_micro=allow_ci_micro,
            seed=202611,
        )
        xl_lat = run_scaling_benchmark(
            output_path=suite_dir / "cpu_latency_sota_cloud_xl.json",
            swarm_sizes=(16, 32, 64, 128, 256),
            methods=("neural_dbn",),
            checkpoint_path=xl_ckpt_path,
            model_preset="sota_cloud_xl",
            dbn_cfg=replace(dbn_cfg, model_preset="sota_cloud_xl", inference_device="cpu"),
            warmup_repeats=5,
            repeats=25,
            allow_ci_micro=allow_ci_micro,
            seed=202611,
        )

        # Closed-loop OOD comparison between 3.6M sota_local and 26.5M sota_cloud_xl
        arch_dir = suite_dir / "arch_closed_loop"
        arch_dir.mkdir(parents=True, exist_ok=True)
        arch_scenarios = [_load_scenario_by_id(sid, backend=backend) for sid in ARCH_SCALING_SCENARIOS]

        if resume:
            existing_arch = _load_existing_episodes(arch_dir / "episodes.json")
            src_eps = list(main_episodes_cache or ())
            if not src_eps and (output_root / "main" / "episodes.json").is_file():
                src_eps = list(_load_existing_episodes(output_root / "main" / "episodes.json").values())
            matched_label = (
                "neural_dbn_sota_cloud_xl"
                if ckpt_sha == xl_sha
                else ("neural_dbn_sota_local" if ckpt_sha == local_sha else None)
            )
            if matched_label is not None:
                arch_set = set(ARCH_SCALING_SCENARIOS)
                seeded_any = False
                for m in src_eps:
                    if m.scenario_id in arch_set and m.policy_name == "neural_dbn" and m.checkpoint_sha256 == ckpt_sha:
                        relabeled = replace(m, policy_name=matched_label)
                        key = (relabeled.scenario_id, relabeled.policy_name, int(relabeled.seed))
                        if key not in existing_arch:
                            existing_arch[key] = relabeled
                            seeded_any = True
                if seeded_any:
                    ordered_arch = sorted(
                        existing_arch.values(), key=lambda x: (x.scenario_id, x.policy_name, x.seed)
                    )
                    _atomic_write_json(arch_dir / "episodes.json", [x.to_dict() for x in ordered_arch])

        arch_tasks: list[EpisodeTaskSpec] = []
        for scen in arch_scenarios:
            for preset_name, p_label, p_ckpt, p_sha in (
                ("sota_cloud_xl", "neural_dbn_sota_cloud_xl", xl_ckpt_path, xl_sha),
                ("sota_local", "neural_dbn_sota_local", local_ckpt_path, local_sha),
            ):
                p_dbn = replace(dbn_cfg, model_preset=preset_name)  # type: ignore[arg-type]
                exp_cfg = ExperimentConfig(
                    scenario=scen,
                    dbn=p_dbn,
                    control=control_cfg,
                    max_parallel_workers=8,
                    bootstrap_resamples=bootstrap_resamples,
                )
                for seed in seeds:
                    arch_tasks.append(
                        EpisodeTaskSpec(
                            task_key=(scen.scenario_id, p_label, int(seed)),
                            output_policy_label=p_label,
                            exp_cfg=exp_cfg,
                            underlying_policy_name="neural_dbn",
                            seed=int(seed),
                            checkpoint_path=p_ckpt,
                            expected_ckpt_sha=p_sha,
                            expected_cfg_sha=config_sha256(exp_cfg),
                        )
                    )

        arch_eps = _execute_resumable_tasks(
            "Stage4-ArchScaling",
            arch_tasks,
            arch_dir,
            max_workers=max_workers,
            allow_ci_micro=allow_ci_micro,
            resume=resume,
        )
        arch_stats = compute_paired_statistics(
            arch_eps,
            reference_policy="neural_dbn_sota_cloud_xl",
            metrics=V03_STAT_METRICS,
            n_resamples=bootstrap_resamples,
            rng_seed=202611,
        )
        arch_summary = {
            "schema_version": SCHEMA_VERSION,
            "sota_local_checkpoint": str(local_ckpt_path),
            "sota_local_sha256": local_sha,
            "sota_cloud_xl_checkpoint": str(xl_ckpt_path),
            "sota_cloud_xl_sha256": xl_sha,
            "cpu_latency_sota_local": local_lat["methods"]["neural_dbn"],
            "cpu_latency_sota_cloud_xl": xl_lat["methods"]["neural_dbn"],
            "closed_loop_comparison": arch_stats,
        }
        _atomic_write_json(suite_dir / "arch_scaling_summary.json", arch_summary)
        preset_comparison["arch_scaling_summary"] = arch_summary

    return {
        "latency_report": latency_report,
        "preset_comparison": preset_comparison,
    }


# =============================================================================
# Stage 5: 300-DPI Publication Figures (fig1..fig7)
# =============================================================================


def _save_fig_atomic(fig: Figure, out_path: Path, *, dpi: int = 300) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = FigureCanvasAgg(fig)
    tmp = out_path.parent / f".{out_path.stem}.pid{os.getpid()}.tmp.png"
    canvas.print_figure(str(tmp), dpi=dpi, format="png", bbox_inches="tight", facecolor="white")
    os.replace(tmp, out_path)
    return out_path


def _style_journal_ax(ax: Any, *, grid_axis: str = "y") -> None:
    ax.set_facecolor("#fbfcfe")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#1e293b", labelsize=8.5)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color="#cbd5e1", alpha=0.75, zorder=0)


def _render_fig6_crossmode(crossmode_summary: Mapping[str, Any], out_path: Path, *, dpi: int = 300) -> Path:
    """Render Figure 6: Matched-City-Seed Cross-Mode Signal-Free Weaving vs Regulated TLS."""
    scenarios = crossmode_summary["scenarios"]
    city_order = [spec[0] for spec in CROSSMODE_CITY_SPECS if spec[0] in scenarios]
    city_labels = {spec[0]: spec[3] for spec in CROSSMODE_CITY_SPECS}
    arms = [a[0] for a in CROSSMODE_ARMS]

    fig = Figure(figsize=(13.6, 7.2), dpi=dpi)
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0.22, top=0.82, bottom=0.11, left=0.08, right=0.98)

    n_cities = len(city_order)
    n_arms = len(arms)
    group_w = 0.84
    bar_w = group_w / max(1, n_arms)
    x_centers = np.arange(n_cities, dtype=np.float64)

    panels = (
        (
            "cohort_mean_total_delay_s",
            "Cohort Mean Total Delay [s]\n(Bit-Identical Cohorts)",
            "(a) Matched-Cohort Travel Delay: Signal-Free 2D Weaving vs Regulated Traffic Signals",
            1.0,
        ),
        (
            "weaving_nonstop_traversal_rate",
            "Non-Stop Junction Traversal\n[% Without Stopping]",
            "(b) Continuous Non-Stop Intersection Weaving Rate Across Identical City Topologies",
            100.0,
        ),
    )

    for ax_i, (m_key, ylabel, title_str, scale) in enumerate(panels):
        ax = axes[ax_i]
        _style_journal_ax(ax, grid_axis="y")
        for c_i, cid in enumerate(city_order):
            if "palo_alto" in cid or "sf_fidi" in cid:
                ax.axvspan(c_i - 0.46, c_i + 0.46, color="#eef2ff", alpha=0.65, zorder=0)

        for a_i, arm in enumerate(arms):
            offset = (a_i - 0.5 * (n_arms - 1)) * bar_w
            xs: list[float] = []
            means: list[float] = []
            lo_err: list[float] = []
            hi_err: list[float] = []
            for c_i, cid in enumerate(city_order):
                pols = scenarios[cid]["policies"]
                if arm not in pols or m_key not in pols[arm]:
                    continue
                st = pols[arm][m_key]
                m_v = float(st["mean"]) * scale
                lo_v = float(st["ci95_low"]) * scale
                hi_v = float(st["ci95_high"]) * scale
                require_finite(m_v, f"fig6.{cid}.{arm}.{m_key}")
                xs.append(float(x_centers[c_i] + offset))
                means.append(m_v)
                lo_err.append(max(0.0, m_v - lo_v))
                hi_err.append(max(0.0, hi_v - m_v))

            if not xs:
                continue
            is_ref = arm == "neural_dbn_unregulated"
            ax.bar(
                xs,
                means,
                width=bar_w * 0.90,
                color=CROSSMODE_COLORS.get(arm, "#334155"),
                edgecolor="#091e3a" if is_ref else "#ffffff",
                linewidth=1.2 if is_ref else 0.45,
                alpha=0.97 if is_ref else 0.86,
                hatch="//" if arm.endswith("_regulated") and arm != "neural_dbn_regulated" else None,
                label=CROSSMODE_LABELS.get(arm, arm) if ax_i == 0 else None,
                zorder=3 if is_ref else 2,
            )
            ax.errorbar(
                xs,
                means,
                yerr=[lo_err, hi_err],
                fmt="none",
                ecolor="#0f172a",
                elinewidth=0.9,
                capsize=2.2,
                capthick=0.8,
                zorder=4,
            )

        ax.set_ylabel(ylabel, fontsize=9.0, fontweight="bold", color="#0f172a")
        ax.set_title(title_str, loc="left", fontsize=10.0, fontweight="bold", color="#0f172a", pad=5)
        ax.set_ylim(bottom=0.0)

    axes[-1].set_xticks(x_centers)
    axes[-1].set_xticklabels([city_labels.get(cid, cid) for cid in city_order], fontsize=9.0)
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.36),
        ncol=4,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=8.1,
    )
    fig.suptitle(
        "Matched-City-Seed Cross-Mode Evaluation: Signal-Free Neural DBN Weaving vs Regulated Max-Pressure & Actuated TLS",
        fontsize=11.3,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    return _save_fig_atomic(fig, out_path, dpi=dpi)


def _is_true_zero_shot_ood(scen_id: str) -> bool:
    """Return True strictly for held-out Zero-Shot OOD topologies (never seen in train/val)."""
    s_low = scen_id.lower()
    return any(tok in s_low for tok in ("4x4", "palo_alto", "sf_fidi", "osm_", "ood"))


def _render_fig1_wide_overview(
    summary_map: Mapping[str, Any],
    out_path: Path,
    *,
    suptitle: str,
    dpi: int = 300,
) -> Path:
    """Render crisp wide-format multi-scenario delay & spillback overview with exact OOD shading."""
    scenarios = summary_map["scenarios"]
    canonical_pool = (
        *CORE_REGULATED_SCENARIOS,
        *CORE_UNREGULATED_SCENARIOS,
        *(s for s, _ in EXTRA_SCENARIOS_FOR_ALL_17),
    )
    canonical_order = [s for s in canonical_pool if s in scenarios]
    extra = sorted(s for s in scenarios if s not in canonical_order)
    scen_ids = [*canonical_order, *extra]
    if not scen_ids:
        raise ConfigValidationError("No scenarios found for _render_fig1_wide_overview.")

    all_pols: set[str] = set()
    for sid in scen_ids:
        all_pols.update(str(k) for k in scenarios[sid].get("policies", {}).keys())
    ordered_policies = [p for p in MAIN_POLICY_NAMES if p in all_pols] or sorted(all_pols)

    n_scen = len(scen_ids)
    n_pol = len(ordered_policies)
    wide = n_scen >= 9
    fig_w = 16.6 if wide else 13.8
    fig_h = 7.6 if wide else 7.0
    fig = Figure(figsize=(fig_w, fig_h), dpi=dpi)
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(
        hspace=0.22,
        top=0.81,
        bottom=0.20 if wide else 0.14,
        left=0.065 if wide else 0.08,
        right=0.985,
    )

    group_w = min(0.84, 0.13 * n_pol)
    bar_w = group_w / max(1, n_pol)
    x_centers = np.arange(n_scen, dtype=np.float64)

    panel_specs = (
        (
            "cohort_mean_total_delay_s",
            "Cohort Mean Total Delay [s]\n(incl. unfinished & undeparted)",
            "(a) Multi-Scenario Travel Delay (Shaded Bands = Held-Out Zero-Shot OOD Topologies)",
        ),
        (
            "spillback_corridor_seconds",
            "Queue Spillback Exposure\n[corridor · s]",
            "(b) Upstream Corridor Spillback Cascades",
        ),
    )

    for ax_idx, (metric_key, ylabel, panel_title) in enumerate(panel_specs):
        ax = axes[ax_idx]
        _style_journal_ax(ax, grid_axis="y")
        for s_idx, sid in enumerate(scen_ids):
            if _is_true_zero_shot_ood(sid):
                ax.axvspan(s_idx - 0.46, s_idx + 0.46, color="#eef2ff", alpha=0.72, zorder=0)

        for p_idx, pol in enumerate(ordered_policies):
            offset = (p_idx - 0.5 * (n_pol - 1)) * bar_w
            xs, means, lo_err, hi_err = [], [], [], []
            for s_idx, sid in enumerate(scen_ids):
                pmap = scenarios[sid].get("policies", {})
                if pol not in pmap or metric_key not in pmap[pol]:
                    continue
                st = pmap[pol][metric_key]
                mv = float(st["mean"])
                xs.append(float(x_centers[s_idx] + offset))
                means.append(mv)
                lo_err.append(max(0.0, mv - float(st["ci95_low"])))
                hi_err.append(max(0.0, float(st["ci95_high"]) - mv))
            if not xs:
                continue
            is_ours = pol == "neural_dbn"
            ax.bar(
                xs,
                means,
                width=bar_w * 0.90,
                color=POLICY_COLORS.get(pol, "#334155"),
                edgecolor="#091e3a" if is_ours else "#ffffff",
                linewidth=1.15 if is_ours else 0.45,
                alpha=0.96 if is_ours else 0.86,
                label=POLICY_LABELS.get(pol, pol) if ax_idx == 0 else None,
                zorder=3 if is_ours else 2,
            )
            ax.errorbar(
                xs,
                means,
                yerr=[lo_err, hi_err],
                fmt="none",
                ecolor="#0f172a",
                elinewidth=0.9,
                capsize=2.2,
                capthick=0.8,
                zorder=4,
            )
        ax.set_ylabel(ylabel, fontsize=9.0, fontweight="bold", color="#0f172a")
        ax.set_title(panel_title, loc="left", fontsize=10.0, fontweight="bold", color="#0f172a", pad=5)
        ax.set_ylim(bottom=0.0)

    axes[-1].set_xticks(x_centers)
    if wide:
        axes[-1].set_xticklabels(
            [SCENARIO_LABELS.get(sid, sid) for sid in scen_ids],
            fontsize=8.0,
            rotation=22,
            ha="right",
        )
    else:
        axes[-1].set_xticklabels([SCENARIO_LABELS.get(sid, sid) for sid in scen_ids], fontsize=8.3)

    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.34),
        ncol=min(5, max(3, (n_pol + 1) // 2)),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=8.3,
    )
    fig.suptitle(suptitle, fontsize=11.6, fontweight="bold", color="#0f172a", y=0.99)
    return _save_fig_atomic(fig, out_path, dpi=dpi)


def _render_fig7_multiregime_human_av_peds(
    main_summary: Mapping[str, Any],
    out_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    """Render Figure 7: Mixed Human+AV Delay, Crosswalk Waiting Time, & Collision Safety Frontier."""
    scenarios = main_summary["scenarios"]
    mixed_ids = [
        sid
        for sid in (
            "cambridge_harvard_mixed_rain",
            "manhattan_village_mixed_rush",
            "palo_alto_mixed_events",
            "sf_fidi_mixed_canyon_events",
            "grid3x3_mixed_events",
        )
        if sid in scenarios
    ]
    ped_ids = [
        sid
        for sid in (
            "cambridge_harvard_unregulated_peds",
            "palo_alto_pure_av_peds",
            *mixed_ids,
        )
        if sid in scenarios
    ]
    if not mixed_ids and not ped_ids:
        raise ConfigValidationError("Main summary contains no mixed-fleet or pedestrian scenarios for Figure 7.")

    fig = Figure(figsize=(16.6, 7.2), dpi=dpi)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(wspace=0.23, top=0.79, bottom=0.24, left=0.055, right=0.985)

    focus_pols = [
        p
        for p in ("neural_dbn", "online_bic_dbn", "fcfs_reservation", "max_pressure_signal", "actuated_signal")
        if any(p in scenarios[sid]["policies"] for sid in (*mixed_ids, *ped_ids))
    ]

    # Panel A: AV vs Uncontrolled Human Driver Mean Delay across Mixed-Traffic Scenarios
    ax_a = axes[0]
    _style_journal_ax(ax_a, grid_axis="y")
    if mixed_ids:
        x_a = np.arange(len(mixed_ids), dtype=np.float64)
        bar_w = 0.80 / max(1, len(focus_pols))
        for p_i, pol in enumerate(focus_pols):
            offset = (p_i - 0.5 * (len(focus_pols) - 1)) * bar_w
            xs_av, av_means, human_means = [], [], []
            for s_i, sid in enumerate(mixed_ids):
                pmap = scenarios[sid]["policies"]
                if pol not in pmap:
                    continue
                av_m = float(pmap[pol]["av_mean_total_delay_s"]["mean"])
                hu_m = float(pmap[pol]["human_mean_total_delay_s"]["mean"])
                xs_av.append(float(x_a[s_i] + offset))
                av_means.append(av_m)
                human_means.append(hu_m)
            if xs_av:
                col = POLICY_COLORS.get(pol, "#334155")
                ax_a.bar(
                    xs_av,
                    av_means,
                    width=bar_w * 0.88,
                    color=col,
                    alpha=0.94,
                    edgecolor="#091e3a" if pol == "neural_dbn" else "#ffffff",
                    linewidth=1.0 if pol == "neural_dbn" else 0.4,
                    label=f"{POLICY_LABELS.get(pol, pol)} (AV)",
                    zorder=3,
                )
                ax_a.scatter(
                    xs_av,
                    human_means,
                    marker="D",
                    s=22,
                    color="#0f172a",
                    facecolor="#ffffff",
                    linewidths=1.15,
                    zorder=5,
                    label="Uncontrolled Human Cohort Mean" if p_i == 0 else None,
                )
        ax_a.set_xticks(x_a)
        ax_a.set_xticklabels(
            [SCENARIO_LABELS.get(sid, sid) for sid in mixed_ids],
            fontsize=7.8,
            rotation=25,
            ha="right",
        )
    ax_a.set_ylabel("Mean Cohort Delay [s] (Bars = AV, Diamonds = Human)", fontsize=8.6, fontweight="bold")
    ax_a.set_title("(a) Mixed-Autonomy AV & Human Delay", loc="left", fontsize=9.6, fontweight="bold")
    ax_a.set_ylim(bottom=0.0)

    # Panel B: Pedestrian Waiting Time across Crosswalk & Jaywalking Scenarios
    ax_b = axes[1]
    _style_journal_ax(ax_b, grid_axis="y")
    ped_pols = [
        p
        for p in (
            "neural_dbn",
            "online_bic_dbn",
            "fcfs_reservation",
            "max_pressure_signal",
            "unregulated_unsignalized",
        )
        if any(p in scenarios[sid]["policies"] for sid in ped_ids)
    ]
    x_b = np.arange(len(ped_ids), dtype=np.float64)
    bar_wb = 0.80 / max(1, len(ped_pols))
    for p_i, pol in enumerate(ped_pols):
        offset = (p_i - 0.5 * (len(ped_pols) - 1)) * bar_wb
        xs_p, p_means, p_lo, p_hi = [], [], [], []
        for s_i, sid in enumerate(ped_ids):
            pmap = scenarios[sid]["policies"]
            if pol not in pmap or "pedestrian_mean_waiting_time_s" not in pmap[pol]:
                continue
            st = pmap[pol]["pedestrian_mean_waiting_time_s"]
            mv = float(st["mean"])
            xs_p.append(float(x_b[s_i] + offset))
            p_means.append(mv)
            p_lo.append(max(0.0, mv - float(st["ci95_low"])))
            p_hi.append(max(0.0, float(st["ci95_high"]) - mv))
        if xs_p:
            ax_b.bar(
                xs_p,
                p_means,
                width=bar_wb * 0.88,
                color=POLICY_COLORS.get(pol, "#334155"),
                alpha=0.93,
                edgecolor="#091e3a" if pol == "neural_dbn" else "#ffffff",
                linewidth=1.0 if pol == "neural_dbn" else 0.4,
                label=POLICY_LABELS.get(pol, pol),
                zorder=3,
            )
            ax_b.errorbar(
                xs_b if False else xs_p,
                p_means,
                yerr=[p_lo, p_hi],
                fmt="none",
                ecolor="#0f172a",
                elinewidth=0.85,
                capsize=2.0,
                zorder=4,
            )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(
        [SCENARIO_LABELS.get(sid, sid) for sid in ped_ids],
        fontsize=7.6,
        rotation=25,
        ha="right",
    )
    ax_b.set_ylabel("Pedestrian Mean Waiting Time [s]", fontsize=8.6, fontweight="bold")
    ax_b.set_title("(b) Crosswalk & Jaywalker Waiting Time", loc="left", fontsize=9.6, fontweight="bold")
    ax_b.set_ylim(bottom=0.0)

    # Panel C: Collision Count per Episode (Safety vs Throughput Frontier, symlog)
    ax_c = axes[2]
    _style_journal_ax(ax_c, grid_axis="y")
    for p_i, pol in enumerate(ped_pols):
        offset = (p_i - 0.5 * (len(ped_pols) - 1)) * bar_wb
        xs_c, c_means, c_lo, c_hi = [], [], [], []
        for s_i, sid in enumerate(ped_ids):
            pmap = scenarios[sid]["policies"]
            if pol not in pmap or "collision_count" not in pmap[pol]:
                continue
            st = pmap[pol]["collision_count"]
            mv = float(st["mean"])
            xs_c.append(float(x_b[s_i] + offset))
            c_means.append(mv)
            c_lo.append(max(0.0, mv - float(st["ci95_low"])))
            c_hi.append(max(0.0, float(st["ci95_high"]) - mv))
        if xs_c:
            ax_c.bar(
                xs_c,
                c_means,
                width=bar_wb * 0.88,
                color=POLICY_COLORS.get(pol, "#334155"),
                alpha=0.93,
                edgecolor="#091e3a" if pol == "neural_dbn" else "#ffffff",
                linewidth=1.0 if pol == "neural_dbn" else 0.4,
                zorder=3,
            )
            ax_c.errorbar(
                xs_c,
                c_means,
                yerr=[c_lo, c_hi],
                fmt="none",
                ecolor="#0f172a",
                elinewidth=0.85,
                capsize=2.0,
                zorder=4,
            )
    ax_c.set_yscale("symlog", linthresh=5.0)
    ax_c.set_xticks(x_b)
    ax_c.set_xticklabels(
        [SCENARIO_LABELS.get(sid, sid) for sid in ped_ids],
        fontsize=7.6,
        rotation=25,
        ha="right",
    )
    ax_c.set_ylabel("Episode Collisions [count, symlog]", fontsize=8.6, fontweight="bold")
    ax_c.set_title("(c) Episode Collision Events [count, symlog]", loc="left", fontsize=9.6, fontweight="bold")
    ax_c.set_ylim(bottom=0.0)

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    seen_lbls: set[str] = set()
    merged_h, merged_l = [], []
    for h, lbl in [*zip(handles_b, labels_b, strict=True), *zip(handles_a, labels_a, strict=True)]:
        clean_l = lbl.replace(" (AV)", "")
        if clean_l not in seen_lbls:
            seen_lbls.add(clean_l)
            merged_h.append(h)
            merged_l.append(clean_l)
    fig.legend(
        merged_h,
        merged_l,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=min(7, len(merged_l)),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=8.2,
    )
    fig.suptitle(
        "Multi-Regime Fleet & Safety Frontier: Uncontrolled Human Drivers, Crosswalk Yielding, & Active CBF Collision Prevention",
        fontsize=11.3,
        fontweight="bold",
        color="#0f172a",
        y=0.99,
    )
    return _save_fig_atomic(fig, out_path, dpi=dpi)


def _discover_predictive_report(explicit_path: Path | None) -> Path | None:
    if explicit_path is not None and explicit_path.is_file():
        return explicit_path
    eval_dir = REPO_ROOT / "outputs" / "evaluation"
    for cand_name in (
        "predictive_primary.json",
        "predictive_sota_cloud_xl.json",
        "predictive_sota_local.json",
        "predictive_report.json",
    ):
        cand = eval_dir / cand_name
        if cand.is_file():
            return cand
    matches = sorted(eval_dir.glob("predictive_*.json")) if eval_dir.is_dir() else []
    return matches[0] if matches else None


def run_stage_plots(
    *,
    output_root: Path,
    plots_dir: Path,
    predictive_report_path: Path | None,
    dpi: int = 300,
) -> list[str]:
    """Render all 300-DPI camera-ready v0.3 figures into ``plots_dir``."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    main_summary_p = output_root / "main" / "summary.json"
    reg_summary_p = output_root / "main" / "regulated_summary.json"
    unreg_summary_p = output_root / "main" / "unregulated_summary.json"
    cross_summary_p = output_root / "crossmode" / "summary.json"
    abl_summary_p = output_root / "ablations" / "summary.json"
    scale_p = output_root / "scaling" / "cpu_latency_scaling.json"
    pred_p = _discover_predictive_report(predictive_report_path)

    written: list[Path] = []
    if any(p is not None and p.is_file() for p in (main_summary_p, abl_summary_p, pred_p, scale_p)):
        written.extend(
            render_publication_plots(
                eval_report=main_summary_p if main_summary_p.is_file() else None,
                ablation_report=abl_summary_p if abl_summary_p.is_file() else None,
                predictive_report=pred_p,
                scaling_report=scale_p if scale_p.is_file() else None,
                output_dir=plots_dir,
                dpi=dpi,
            )
        )

    if main_summary_p.is_file():
        main_map = json.loads(main_summary_p.read_text(encoding="utf-8"))
        fig1_p = _render_fig1_wide_overview(
            main_map,
            plots_dir / "fig1_scenario_delay_spillback.png",
            suptitle="Multi-City & 3-Regime Swarm Coordination: In-Distribution & Zero-Shot OOD Performance (95% Bootstrap CIs)",
            dpi=dpi,
        )
        if fig1_p not in written:
            written.append(fig1_p)
    if reg_summary_p.is_file():
        reg_map = json.loads(reg_summary_p.read_text(encoding="utf-8"))
        written.append(
            _render_fig1_wide_overview(
                reg_map,
                plots_dir / "fig1a_regulated_multicity_delay_spillback.png",
                suptitle="Regulated Multi-City & Mixed-Autonomy Scenarios: Travel Delay & Spillback Cascades (95% Bootstrap CIs)",
                dpi=dpi,
            )
        )
    if unreg_summary_p.is_file():
        unreg_map = json.loads(unreg_summary_p.read_text(encoding="utf-8"))
        written.append(
            _render_fig1_wide_overview(
                unreg_map,
                plots_dir / "fig1b_unregulated_weaving_delay_spillback.png",
                suptitle="100% Signal-Free Unregulated 2D Weaving Scenarios: Travel Delay & Spillback Cascades (95% Bootstrap CIs)",
                dpi=dpi,
            )
        )
    if cross_summary_p.is_file():
        cross_map = json.loads(cross_summary_p.read_text(encoding="utf-8"))
        written.append(_render_fig6_crossmode(cross_map, plots_dir / "fig6_crossmode_weaving_vs_signals.png", dpi=dpi))
        written.append(
            plot_paired_forest(cross_map, plots_dir / "fig6b_crossmode_paired_forest_ci.png", dpi=dpi)
        )
    if main_summary_p.is_file():
        main_map = json.loads(main_summary_p.read_text(encoding="utf-8"))
        written.append(
            _render_fig7_multiregime_human_av_peds(
                main_map, plots_dir / "fig7_multiregime_human_av_ped_safety.png", dpi=dpi
            )
        )

    # Also ensure latency scaling plot is updated if run standalone
    if scale_p.is_file() and (plots_dir / "fig5_latency_scaling_loglog.png") not in written:
        scale_map = json.loads(scale_p.read_text(encoding="utf-8"))
        written.append(plot_latency_scaling(scale_map, plots_dir / "fig5_latency_scaling_loglog.png", dpi=dpi))

    _LOG.info("[Stage5-Plots] Wrote %d 300-DPI figures to %s", len(written), plots_dir)
    return [str(p) for p in written]


# =============================================================================
# Stage 6: Minimalist 3D WebGL2 Split-Screen HTML Replays + Blender Traces
# =============================================================================


def run_stage_replays(
    *,
    ckpt_path: Path,
    dbn_cfg: DBNConfig,
    control_cfg: ControlConfig,
    replays_dir: Path,
    replay_seed: int,
    backend: str | None,
    allow_ci_micro: bool,
    resume: bool,
) -> list[dict[str, Any]]:
    """Generate self-contained offline 3D WebGL2 split-screen HTML replays & trace JSONs."""
    torch.set_num_threads(1)
    replays_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = replays_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for stem, scen_id, primary_pol, compare_pol, title in REPLAY_SPECS:
        out_html = replays_dir / f"{stem}.html"
        primary_trace_p = traces_dir / f"{scen_id}_{primary_pol}_seed{replay_seed}.trace.json"
        compare_trace_p = traces_dir / f"{scen_id}_{compare_pol}_seed{replay_seed}.trace.json"

        if resume and out_html.is_file() and primary_trace_p.is_file() and compare_trace_p.is_file():
            _LOG.info("[Stage6-Replays] Reusing cached 3D replay %s", out_html)
            manifest.append(
                {
                    "scenario_id": scen_id,
                    "seed": replay_seed,
                    "primary_policy": primary_pol,
                    "comparison_policy": compare_pol,
                    "html_path": str(out_html),
                    "html_bytes": out_html.stat().st_size,
                    "primary_trace_path": str(primary_trace_p),
                    "comparison_trace_path": str(compare_trace_p),
                }
            )
            continue

        scen = _load_scenario_by_id(scen_id, backend=backend)
        exp_cfg = ExperimentConfig(scenario=scen, dbn=dbn_cfg, control=control_cfg)

        p_metrics, p_trace = run_single_episode(
            exp_cfg=exp_cfg,
            policy_name=primary_pol,
            seed=replay_seed,
            checkpoint_path=ckpt_path if primary_pol in NEURAL_POLICY_NAMES else None,
            record_trace=True,
            trace_output_path=primary_trace_p,
            allow_ci_micro=allow_ci_micro,
        )
        c_metrics, c_trace = run_single_episode(
            exp_cfg=exp_cfg,
            policy_name=compare_pol,
            seed=replay_seed,
            checkpoint_path=ckpt_path if compare_pol in NEURAL_POLICY_NAMES else None,
            record_trace=True,
            trace_output_path=compare_trace_p,
            allow_ci_micro=allow_ci_micro,
        )
        if p_trace is None or c_trace is None:
            raise EpisodeExecutionError(f"Missing recorded trajectory trace for replay {stem}.")

        topology = load_or_build_topology(scen)
        scene_data = export_scene_3d(topology)
        written_html = write_city_3d_viewer(
            scene_data=scene_data,
            primary_trace=p_trace,
            comparison_trace=c_trace,
            output_html=out_html,
            title=title,
        )
        entry = {
            "scenario_id": scen_id,
            "seed": replay_seed,
            "primary_policy": primary_pol,
            "comparison_policy": compare_pol,
            "primary_delay_s": p_metrics.cohort_mean_total_delay_s,
            "comparison_delay_s": c_metrics.cohort_mean_total_delay_s,
            "primary_nonstop_weave_rate": p_metrics.weaving_nonstop_traversal_rate,
            "comparison_nonstop_weave_rate": c_metrics.weaving_nonstop_traversal_rate,
            "html_path": str(written_html),
            "html_bytes": written_html.stat().st_size,
            "primary_trace_path": str(primary_trace_p),
            "comparison_trace_path": str(compare_trace_p),
        }
        manifest.append(entry)
        _LOG.info(
            "[Stage6-Replays] Wrote %s (%.2f MB) | %s=%.2fs vs %s=%.2fs",
            written_html.name,
            written_html.stat().st_size / (1024.0 * 1024.0),
            primary_pol,
            p_metrics.cohort_mean_total_delay_s,
            compare_pol,
            c_metrics.cohort_mean_total_delay_s,
        )

    _atomic_write_json(replays_dir / "replays_manifest.json", {"schema_version": SCHEMA_VERSION, "replays": manifest})
    return manifest


# =============================================================================
# Compact Master Digest (< 100 KB for examples/validation/ & RESULTS.md)
# =============================================================================


def _compact_scenario_digest(scen_entry: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact headline table numbers & paired tests per scenario (< 2 KB per scenario)."""
    key_metrics = (
        "cohort_mean_total_delay_s",
        "spillback_corridor_seconds",
        "throughput_veh_per_hr",
        "weaving_nonstop_traversal_rate",
        "av_mean_total_delay_s",
        "human_mean_total_delay_s",
        "pedestrian_mean_waiting_time_s",
        "collision_count",
        "pedestrian_collision_count",
        "cbf_clamp_count",
    )
    pol_digest: dict[str, Any] = {}
    for pol_name, p_stats in scen_entry.get("policies", {}).items():
        pol_digest[pol_name] = {
            mk: {
                "mean": round(float(p_stats[mk]["mean"]), 4),
                "ci95_low": round(float(p_stats[mk]["ci95_low"]), 4),
                "ci95_high": round(float(p_stats[mk]["ci95_high"]), 4),
            }
            for mk in key_metrics
            if mk in p_stats
        }

    paired_digest: dict[str, Any] = {}
    for base_pol, b_map in scen_entry.get("paired_comparisons", {}).items():
        if "cohort_mean_total_delay_s" in b_map:
            d = b_map["cohort_mean_total_delay_s"]
            paired_digest[base_pol] = {
                "mean_diff_s": round(float(d["mean_diff"]), 4),
                "relative_change_pct": (
                    round(float(d["relative_change_pct"]), 2) if d.get("relative_change_pct") is not None else None
                ),
                "ci95_low": round(float(d["ci95_low"]), 4),
                "ci95_high": round(float(d["ci95_high"]), 4),
                "p_value_holm": float(d["p_value_holm"]),
                "stars": str(d["significance_stars"]),
                "wtl": str(d["wtl_summary"]),
            }
    return {
        "traffic_regime": scen_entry.get("traffic_regime"),
        "junction_control_mode": scen_entry.get("junction_control_mode"),
        "policies": pol_digest,
        "delay_paired_vs_reference": paired_digest,
    }


def write_compact_master_digest(
    *,
    output_root: Path,
    ckpt_path: Path,
    ckpt_sha: str,
    model_preset: str,
    plots_written: Sequence[str],
    replays_manifest: Sequence[Mapping[str, Any]],
) -> Path:
    """Compile compact <100 KB ground-truth master digest across all completed stages."""
    digest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "git_commit": _resolve_git_commit_sha(),
        "primary_checkpoint_path": str(ckpt_path),
        "primary_checkpoint_sha256": ckpt_sha,
        "primary_model_preset": model_preset,
    }

    for key, rel in (
        ("main_evaluation", "main/summary.json"),
        ("crossmode_weaving_vs_signals", "crossmode/summary.json"),
        ("surgical_ablations", "ablations/summary.json"),
    ):
        p = output_root / rel
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            digest[key] = {
                "reference_policy": raw.get("primary_policy"),
                "seeds": raw.get("seeds"),
                "num_episodes": raw.get("num_episodes"),
                "total_teleports": raw.get("provenance", {}).get("total_teleports", 0),
                "total_collisions": raw.get("provenance", {}).get("total_collisions", 0),
                "total_pedestrian_collisions": raw.get("provenance", {}).get("total_pedestrian_collisions", 0),
                "scenarios": {
                    sid: _compact_scenario_digest(s_obj) for sid, s_obj in raw.get("scenarios", {}).items()
                },
            }

    scale_p = output_root / "scaling" / "cpu_latency_scaling.json"
    if scale_p.is_file():
        s_raw = json.loads(scale_p.read_text(encoding="utf-8"))
        digest["cpu_latency_scaling"] = {
            "model_preset": s_raw.get("model_preset"),
            "swarm_sizes": s_raw.get("swarm_sizes"),
            "methods": s_raw.get("methods"),
        }

    arch_p = output_root / "scaling" / "arch_scaling_summary.json"
    if arch_p.is_file():
        a_raw = json.loads(arch_p.read_text(encoding="utf-8"))
        digest["architecture_scaling"] = {
            "sota_local_sha256": a_raw.get("sota_local_sha256"),
            "sota_cloud_xl_sha256": a_raw.get("sota_cloud_xl_sha256"),
            "cpu_latency_sota_local": a_raw.get("cpu_latency_sota_local"),
            "cpu_latency_sota_cloud_xl": a_raw.get("cpu_latency_sota_cloud_xl"),
            "closed_loop_ood": {
                sid: _compact_scenario_digest(s_obj)
                for sid, s_obj in a_raw.get("closed_loop_comparison", {}).get("scenarios", {}).items()
            },
        }

    digest["plots"] = list(plots_written)
    digest["replays"] = list(replays_manifest)

    out_p = output_root / "v03_master_summary.json"
    _atomic_write_json(out_p, digest)
    _LOG.info("Wrote compact v0.3 master summary (%d bytes) to %s", out_p.stat().st_size, out_p)
    return out_p


# =============================================================================
# CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run full v0.3 multi-city, 3-regime, cross-mode weaving vs TLS, ablation, scaling, & replay suite."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/neural_dbn.pt"),
        help="Primary calibrated v0.3 Neural DBN checkpoint path (default: models/neural_dbn.pt).",
    )
    parser.add_argument(
        "--local-checkpoint",
        type=Path,
        default=Path("models/sota_local_gpu/neural_dbn.pt"),
        help="Optional sota_local (3.6M) GPU checkpoint for Stage 4 preset scaling comparison.",
    )
    parser.add_argument(
        "--xl-checkpoint",
        type=Path,
        default=Path("models/sota_cloud_xl_gpu/neural_dbn.pt"),
        help="Optional sota_cloud_xl (26.5M) GPU checkpoint for Stage 4 preset scaling comparison.",
    )
    parser.add_argument(
        "--predictive-report",
        type=Path,
        default=None,
        help="Optional predictive evaluation JSON path for Figure 4 calibration/ROC/PR.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/evaluation/v03"),
        help="Root directory for Stage 1..4 evaluation outputs & master summary.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("outputs/plots"),
        help="Destination directory for 300-DPI publication figures.",
    )
    parser.add_argument(
        "--replays-dir",
        type=Path,
        default=Path("outputs/replays"),
        help="Destination directory for 3D WebGL2 split-screen HTML replays & traces.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel SUMO evaluation subprocesses (default: 8).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=None,
        help="Held-out evaluation seeds (defaults strictly to TEST_SEEDS = 3000..3014).",
    )
    parser.add_argument(
        "--replay-seed",
        type=int,
        default=3000,
        help="Deterministic test seed for 3D split-screen HTML replays (default: 3000).",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=10_000,
        help="Paired bootstrap resamples for 95%% confidence intervals (default: 10000).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=VALID_STAGES,
        default=list(VALID_STAGES),
        help="Ordered subset of stages to execute (default: all 6 stages).",
    )
    parser.add_argument(
        "--all-17-scenarios",
        action="store_true",
        help="Expand Stage 1 from the 13 core multi-city/3-regime scenarios to all 17 scenarios.",
    )
    parser.add_argument(
        "--backend",
        choices=("libsumo", "traci"),
        default=None,
        help="Optional SUMO backend override.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-execute all episodes from scratch instead of resuming verified cached episodes.",
    )
    parser.add_argument(
        "--allow-non-test-seeds",
        action="store_true",
        help="Permit non-TEST_SEEDS (smoke/debug checks only; NEVER for reported results).",
    )
    parser.add_argument(
        "--allow-ci-micro",
        action="store_true",
        help="Permit ci_micro preset (unit tests only; NEVER for reported results).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    configure_logging()

    if args.workers < 1:
        raise ConfigValidationError(f"--workers must be >= 1, got {args.workers}.")

    require_test = not bool(args.allow_non_test_seeds)
    raw_seeds = tuple(args.seeds) if args.seeds else TEST_SEEDS
    clean_seeds = validate_eval_seeds(raw_seeds, require_test_seeds=require_test)
    validate_eval_seeds((int(args.replay_seed),), require_test_seeds=require_test)

    ckpt_path = _resolve_checkpoint_file(args.checkpoint)
    if not ckpt_path.is_file():
        raise CheckpointIntegrityError(
            f"Primary Neural DBN checkpoint not found at {ckpt_path}.",
            context={"checkpoint": str(ckpt_path)},
        )
    ckpt_sha = validate_and_hash_checkpoint(
        ckpt_path,
        allow_ci_micro=bool(args.allow_ci_micro),
        require_calibrated=True,
    )
    bundle = load_dbn_checkpoint(ckpt_path, require_calibrated=True, device="cpu")
    preset_name = bundle.model.preset_name
    dbn_cfg = DBNConfig(model_preset=preset_name, inference_device="cpu", require_calibrated=True)  # type: ignore[arg-type]
    control_cfg = ControlConfig()

    output_root = args.output_root.resolve() if args.output_root.is_absolute() else (REPO_ROOT / args.output_root).resolve()
    plots_dir = args.plots_dir.resolve() if args.plots_dir.is_absolute() else (REPO_ROOT / args.plots_dir).resolve()
    replays_dir = args.replays_dir.resolve() if args.replays_dir.is_absolute() else (REPO_ROOT / args.replays_dir).resolve()
    local_ckpt = _resolve_checkpoint_file(args.local_checkpoint) if args.local_checkpoint is not None else None
    xl_ckpt = _resolve_checkpoint_file(args.xl_checkpoint) if args.xl_checkpoint is not None else None
    pred_report = (
        (args.predictive_report.resolve() if args.predictive_report.is_absolute() else (REPO_ROOT / args.predictive_report).resolve())
        if args.predictive_report is not None
        else None
    )
    resume = not bool(args.no_resume)
    stages = list(dict.fromkeys(args.stages))

    _LOG.info(
        "Starting v0.3 Evaluation Suite | preset=%s | sha256=%s | seeds=%d..%d (n=%d) | stages=%s | workers=%d",
        preset_name,
        ckpt_sha[:12],
        min(clean_seeds),
        max(clean_seeds),
        len(clean_seeds),
        stages,
        args.workers,
    )

    t0 = time.perf_counter()
    main_eps: list[EpisodeMetrics] | None = None
    plots_written: list[str] = []
    replays_manifest: list[dict[str, Any]] = []

    if "main" in stages:
        _, main_eps = run_stage_main(
            ckpt_path=ckpt_path,
            ckpt_sha=ckpt_sha,
            dbn_cfg=dbn_cfg,
            control_cfg=control_cfg,
            seeds=clean_seeds,
            output_root=output_root,
            max_workers=args.workers,
            bootstrap_resamples=args.bootstrap_resamples,
            all_17_scenarios=bool(args.all_17_scenarios),
            backend=args.backend,
            allow_ci_micro=bool(args.allow_ci_micro),
            require_test_seeds=require_test,
            resume=resume,
        )

    if "crossmode" in stages:
        run_stage_crossmode(
            ckpt_path=ckpt_path,
            ckpt_sha=ckpt_sha,
            dbn_cfg=dbn_cfg,
            control_cfg=control_cfg,
            seeds=clean_seeds,
            output_root=output_root,
            max_workers=args.workers,
            bootstrap_resamples=args.bootstrap_resamples,
            backend=args.backend,
            allow_ci_micro=bool(args.allow_ci_micro),
            require_test_seeds=require_test,
            resume=resume,
        )

    if "ablations" in stages:
        run_stage_ablations(
            ckpt_path=ckpt_path,
            ckpt_sha=ckpt_sha,
            dbn_cfg=dbn_cfg,
            control_cfg=control_cfg,
            seeds=clean_seeds,
            output_root=output_root,
            max_workers=args.workers,
            bootstrap_resamples=args.bootstrap_resamples,
            backend=args.backend,
            allow_ci_micro=bool(args.allow_ci_micro),
            require_test_seeds=require_test,
            resume=resume,
            main_episodes_cache=main_eps,
        )

    if "scaling" in stages:
        run_stage_scaling(
            ckpt_path=ckpt_path,
            ckpt_sha=ckpt_sha,
            dbn_cfg=dbn_cfg,
            control_cfg=control_cfg,
            local_ckpt_path=local_ckpt,
            xl_ckpt_path=xl_ckpt,
            seeds=clean_seeds,
            output_root=output_root,
            max_workers=args.workers,
            bootstrap_resamples=args.bootstrap_resamples,
            backend=args.backend,
            allow_ci_micro=bool(args.allow_ci_micro),
            require_test_seeds=require_test,
            resume=resume,
            main_episodes_cache=main_eps,
        )

    if "plots" in stages:
        plots_written = run_stage_plots(
            output_root=output_root,
            plots_dir=plots_dir,
            predictive_report_path=pred_report,
            dpi=300,
        )

    if "replays" in stages:
        replays_manifest = run_stage_replays(
            ckpt_path=ckpt_path,
            dbn_cfg=dbn_cfg,
            control_cfg=control_cfg,
            replays_dir=replays_dir,
            replay_seed=int(args.replay_seed),
            backend=args.backend,
            allow_ci_micro=bool(args.allow_ci_micro),
            resume=resume,
        )
    elif (replays_dir / "replays_manifest.json").is_file():
        replays_manifest = json.loads((replays_dir / "replays_manifest.json").read_text(encoding="utf-8")).get(
            "replays", []
        )

    master_path = write_compact_master_digest(
        output_root=output_root,
        ckpt_path=ckpt_path,
        ckpt_sha=ckpt_sha,
        model_preset=preset_name,
        plots_written=plots_written,
        replays_manifest=replays_manifest,
    )
    _LOG.info(
        "Completed v0.3 Evaluation Suite in %.1fs -> master digest at %s",
        time.perf_counter() - t0,
        master_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
