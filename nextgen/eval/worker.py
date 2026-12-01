"""Worker pool state, closed-loop episode execution, and cryptographically bound trace export."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Literal

import torch

from nextgen.data.dataset import file_sha256
from nextgen.data.splits import ALL_TOPOLOGIES
from nextgen.dbn.graph import R_COMM_DEFAULT_M
from nextgen.env import DemandCohort, RoadNetwork, TrafficSimulator, generate_random_demand
from nextgen.env.pedestrians import PedestrianCohort, PedMode, generate_pedestrian_demand
from nextgen.eval.metrics import (
    assert_episode_metrics_finite,
    diagnose_collisions,
    sanitize_episode_metrics,
)
from nextgen.eval.suites import (
    V22_DBN_SNAPSHOT_ARMS,
    _to_portable_relpath,
    build_arm_controller,
    build_suite_d_controller,
    validate_zero_shot_test_spec,
)
from nextgen.policy import EmergentDBNCoordinator, MEUConfig
from nextgen.realworld import MunicipalScenarioBundle, load_municipal_benchmark
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy

_WORKER_STATE: dict[str, Any] = {}


def load_meu_config_from_meta(pol_meta: Mapping[str, Any]) -> MEUConfig:
    """Parse and validate `MEUConfig` fields from a policy metadata dict."""
    if "meu_config" not in pol_meta or not isinstance(pol_meta["meu_config"], Mapping):
        raise ValueError("Policy metadata missing required 'meu_config' mapping.")
    raw_cfg = pol_meta["meu_config"]
    kwargs: dict[str, Any] = {}
    for key in ("lambda_coll", "gamma_dev", "effort_weight", "j_max_mps3", "mu_lat"):
        if key in raw_cfg:
            val = float(raw_cfg[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite MEU config value for {key!r}: {raw_cfg[key]!r}.")
            kwargs[key] = val
    return MEUConfig(**kwargs)


def worker_init(
    dbn_ckpt_str: str,
    dbn_meta_str: str,
    pol_ckpt_str: str,
    pol_meta_str: str,
) -> None:
    """Keep each spawned worker single-threaded so 4 workers don't oversubscribe BLAS/OMP."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    dbn, dbn_meta = load_trained_dbn(dbn_ckpt_str, dbn_meta_str, verify_sha256=True, device="cpu")
    pol, pol_meta = load_trained_policy(pol_ckpt_str, pol_meta_str, verify_sha256=True, device="cpu")

    _WORKER_STATE.clear()
    _WORKER_STATE["dbn"] = dbn
    _WORKER_STATE["dbn_meta"] = dbn_meta
    _WORKER_STATE["pol"] = pol
    _WORKER_STATE["pol_meta"] = pol_meta
    _WORKER_STATE["meu_cfg"] = load_meu_config_from_meta(pol_meta)
    _WORKER_STATE["grid_nets"] = {}
    _WORKER_STATE["rw_bundles"] = {}


def _get_worker_grid_network(topology_name: str) -> RoadNetwork:
    cache: dict[str, RoadNetwork] = _WORKER_STATE["grid_nets"]
    net = cache.get(topology_name)
    if net is None:
        net = ALL_TOPOLOGIES[topology_name].build_network()
        cache[topology_name] = net
    return net


def _get_worker_rw_bundle(benchmark_id: str) -> MunicipalScenarioBundle:
    cache: dict[str, MunicipalScenarioBundle] = _WORKER_STATE["rw_bundles"]
    bundle = cache.get(benchmark_id)
    if bundle is None:
        bundle = load_municipal_benchmark(
            benchmark_id,
            verify_sha256=True,
            ensure_valid_protected_signals=True,
        )
        cache[benchmark_id] = bundle
    return bundle


def export_bound_trace(
    sim: TrafficSimulator,
    ctrl: Any,
    *,
    trace_out_str: str,
    snaps_out_str: str | None,
    record_snaps: bool,
    meta_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Write lossless `sim.export_trace()` JSON + optional DBN snapshots with SHA-256 bindings."""
    trace_obj = sim.export_trace()
    if not trace_obj.get("frames"):
        raise RuntimeError(f"Exported trace {trace_out_str!r} contains zero frames.")

    trace_path = Path(trace_out_str)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(
        json.dumps(trace_obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
        encoding="utf-8",
    )
    metrics = trace_obj["metrics"]
    min_obb = float(metrics["min_obb_clearance_m"])
    trace_meta: dict[str, Any] = {
        **dict(meta_fields),
        "cohort_sha256": str(trace_obj["cohort_sha256"]),
        "trace_sha256": str(trace_obj["trace_sha256"]),
        "frames_sha256": str(trace_obj["frames_sha256"]),
        "file_sha256": file_sha256(trace_path),
        "file_name": trace_path.name,
        "rel_path": _to_portable_relpath(trace_path),
        "n_frames": len(trace_obj["frames"]),
        "collision_pairs": int(metrics["collision_pairs"]),
        "min_obb_clearance_m": round(min_obb, 6) if math.isfinite(min_obb) else None,
        "mean_delay_all_s": round(float(metrics["mean_delay_all_s"]), 4),
        "nonstop_rate": round(float(metrics["nonstop_rate"]), 4),
        "completion_rate": round(float(metrics["completion_rate"]), 4),
        "curve_auto_brake_steps": int(metrics["curve_auto_brake_steps"]),
    }
    if "ped_cohort_sha256" in trace_obj:
        min_ped = float(metrics.get("min_ped_clearance_m", float("inf")))
        trace_meta["ped_cohort_sha256"] = str(trace_obj["ped_cohort_sha256"])
        trace_meta["ped_collision_pairs"] = int(metrics.get("ped_collision_pairs", 0))
        trace_meta["min_ped_clearance_m"] = round(min_ped, 6) if math.isfinite(min_ped) else None
        trace_meta["ped_mean_wait_s"] = round(float(metrics.get("ped_mean_wait_s", 0.0)), 4)
        trace_meta["ped_completion_rate"] = round(float(metrics.get("ped_completion_rate", 0.0)), 4)

    if record_snaps and snaps_out_str is not None and isinstance(ctrl, EmergentDBNCoordinator):
        if not ctrl.snapshots:
            raise RuntimeError(
                f"Expected recorded DBN snapshots for {trace_path.name}, got 0 snapshots."
            )
        snaps_path = Path(snaps_out_str)
        snaps_path.parent.mkdir(parents=True, exist_ok=True)
        snaps_payload: dict[str, Any] = {
            **dict(meta_fields),
            "cohort_sha256": str(trace_obj["cohort_sha256"]),
            "trace_sha256": str(trace_obj["trace_sha256"]),
            "n_snapshots": len(ctrl.snapshots),
            "snapshots": ctrl.snapshots,
        }
        if "ped_cohort_sha256" in trace_obj:
            snaps_payload["ped_cohort_sha256"] = str(trace_obj["ped_cohort_sha256"])
        snaps_path.write_text(
            json.dumps(snaps_payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
            encoding="utf-8",
        )
        trace_meta["dbn_snapshots_file_name"] = snaps_path.name
        trace_meta["dbn_snapshots_rel_path"] = _to_portable_relpath(snaps_path)
        trace_meta["dbn_snapshots_sha256"] = file_sha256(snaps_path)
        trace_meta["dbn_n_snapshots"] = len(ctrl.snapshots)
    return trace_meta


def _execute_episode(
    *,
    network: RoadNetwork,
    demand: DemandCohort,
    sig_mode: Literal["none", "fixed", "external"],
    ctrl: Any,
    scenario: str,
    episode_key: str,
    arm: str,
    max_time_s: float,
    extra_fields: Mapping[str, Any],
    trace_out_str: str | None,
    snaps_out_str: str | None,
    record_snaps: bool,
    trace_meta_fields: Mapping[str, Any] | None,
    ped_cohort: PedestrianCohort | None = None,
    ped_mode: PedMode = "lightless_curb_assertive",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run one closed-loop episode, validate finiteness, diagnose collisions, and export trace."""
    record_trace = trace_out_str is not None
    sim_kwargs: dict[str, Any] = {
        "dt_ctrl": 0.10,
        "dt_phys": 0.02,
        "signal_mode": sig_mode,
        "record_trace": record_trace,
        "r_comm_m": R_COMM_DEFAULT_M,
    }
    if ped_cohort is not None:
        sim_kwargs["pedestrian_cohort"] = ped_cohort
        sim_kwargs["ped_mode"] = ped_mode

    t0 = time.perf_counter()
    sim = TrafficSimulator(network, demand, **sim_kwargs)
    ctrl.reset(network)
    raw_metrics = sim.run(ctrl, max_time_s=max_time_s)
    wall_s = time.perf_counter() - t0

    assert_episode_metrics_finite(raw_metrics, episode_key, arm)

    mod_dist = (
        float(ctrl.mean_upstream_mod_dist_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0.0
    )
    mod_events = (
        len(ctrl.upstream_mod_distances_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0
    )
    diag = diagnose_collisions(sim)

    merged_extra: dict[str, Any] = {
        **dict(extra_fields),
        "max_time_s": max_time_s,
        "coordinator_mode": ctrl.mode if isinstance(ctrl, EmergentDBNCoordinator) else "baseline",
        "ablation_mode": ctrl.ablation if isinstance(ctrl, EmergentDBNCoordinator) else "none",
    }
    if ped_cohort is not None:
        min_ped_clr = float(raw_metrics.get("min_ped_clearance_m", float("inf")))
        veh_cols = int(raw_metrics["collision_pairs"])
        ped_cols = int(raw_metrics.get("ped_collision_pairs", 0))
        merged_extra.update(
            {
                "ped_mode": ped_mode,
                "ped_cohort_sha256": str(
                    raw_metrics.get("ped_cohort_sha256", ped_cohort.ped_cohort_sha256)
                ),
                "ped_total": int(raw_metrics.get("ped_total", len(ped_cohort.pedestrians))),
                "ped_completed": int(raw_metrics.get("ped_completed", 0)),
                "ped_completion_rate": round(float(raw_metrics.get("ped_completion_rate", 0.0)), 6),
                "ped_mean_wait_s": round(float(raw_metrics.get("ped_mean_wait_s", 0.0)), 6),
                "ped_p95_wait_s": round(float(raw_metrics.get("ped_p95_wait_s", 0.0)), 6),
                "ped_mean_crossing_delay_s": round(
                    float(raw_metrics.get("ped_mean_crossing_delay_s", 0.0)), 6
                ),
                "ped_collision_pairs": ped_cols,
                "ped_collision_events": int(raw_metrics.get("ped_collision_events", 0)),
                "min_ped_clearance_m": round(min_ped_clr, 6) if math.isfinite(min_ped_clr) else None,
                "total_collision_pairs": veh_cols + ped_cols,
            }
        )

    ep_record = sanitize_episode_metrics(
        raw_metrics,
        scenario=scenario,
        episode_key=episode_key,
        arm=arm,
        wall_time_s=wall_s,
        mean_upstream_mod_dist_m=mod_dist,
        n_upstream_mod_events=mod_events,
        collision_diagnostics=diag,
        extra=merged_extra,
    )

    trace_meta: dict[str, Any] | None = None
    if record_trace and trace_out_str is not None and trace_meta_fields is not None:
        trace_meta = export_bound_trace(
            sim,
            ctrl,
            trace_out_str=trace_out_str,
            snaps_out_str=snaps_out_str,
            record_snaps=record_snaps,
            meta_fields=trace_meta_fields,
        )
    return ep_record, trace_meta


def run_suite_a_task(
    task: dict[str, Any], *, demand: DemandCohort | None = None
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run a grid episode, optionally with a fixed cohort shared across layouts."""
    scenario_id = str(task["scenario_id"])
    topology_name = str(task["topology_name"])
    seed = int(task["seed"])
    duration_s = float(task["duration_s"])
    rate = float(task["arrival_rate_veh_per_s"])
    max_time_s = float(task["max_time_s"])
    arm = str(task["arm"])
    ablation_default_mode: Literal["pure", "meu"] = task.get("ablation_default_mode", "pure")
    trace_out_str: str | None = task.get("trace_out_path")
    snaps_out_str: str | None = task.get("snapshots_out_path")
    trace_key: str | None = task.get("trace_key")

    validate_zero_shot_test_spec(topology_name, seed)
    network = _get_worker_grid_network(topology_name)
    if demand is None:
        demand = generate_random_demand(
            network, seed=seed, duration_s=duration_s, arrival_rate_veh_per_s=rate
        )
    record_snaps = snaps_out_str is not None and arm in V22_DBN_SNAPSHOT_ARMS
    sig_mode, ctrl = build_arm_controller(
        arm,
        _WORKER_STATE["dbn"],
        _WORKER_STATE["pol"],
        _WORKER_STATE["meu_cfg"],
        seed=seed,
        record_snapshots=record_snaps,
        ablation_default_mode=ablation_default_mode,
    )
    return _execute_episode(
        network=network,
        demand=demand,
        sig_mode=sig_mode,
        ctrl=ctrl,
        scenario=scenario_id,
        episode_key=f"{scenario_id}:seed={seed}",
        arm=arm,
        max_time_s=max_time_s,
        extra_fields={
            "topology_name": topology_name,
            "duration_s": duration_s,
            "arrival_rate_veh_per_s": rate,
        },
        trace_out_str=trace_out_str,
        snaps_out_str=snaps_out_str,
        record_snaps=record_snaps,
        trace_meta_fields={
            "scenario_id": scenario_id,
            "topology_name": topology_name,
            "seed": seed,
            "arm": arm,
            "trace_kind": "phase1_grid",
            "trace_key": trace_key if trace_key is not None else arm,
        },
    )


def run_suite_c_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Worker entrypoint for one `(benchmark_id, window_index, arm)` episode in Suite C."""
    benchmark_id = str(task["benchmark_id"])
    window_index = int(task["window_index"])
    arm = str(task["arm"])
    ablation_default_mode: Literal["pure", "meu"] = task.get("ablation_default_mode", "pure")
    drain_buffer_s = float(task.get("drain_buffer_s", 200.0))
    trace_out_str: str | None = task.get("trace_out_path")
    snaps_out_str: str | None = task.get("snapshots_out_path")
    trace_key: str | None = task.get("trace_key")

    bundle = _get_worker_rw_bundle(benchmark_id)
    win = bundle.windows[window_index]
    demand = win.cohort
    max_time_override = task.get("max_time_s")
    max_time_s = (
        float(max_time_override)
        if max_time_override is not None
        else float(demand.duration_s) + drain_buffer_s
    )
    record_snaps = snaps_out_str is not None and arm in V22_DBN_SNAPSHOT_ARMS
    sig_mode, ctrl = build_arm_controller(
        arm,
        _WORKER_STATE["dbn"],
        _WORKER_STATE["pol"],
        _WORKER_STATE["meu_cfg"],
        seed=100 + window_index,
        record_snapshots=record_snaps,
        ablation_default_mode=ablation_default_mode,
    )
    return _execute_episode(
        network=bundle.network,
        demand=demand,
        sig_mode=sig_mode,
        ctrl=ctrl,
        scenario=benchmark_id,
        episode_key=f"{benchmark_id}:W{window_index}",
        arm=arm,
        max_time_s=max_time_s,
        extra_fields={
            "window_index": window_index,
            "source_t_start_s": float(win.source_t_start_s),
            "source_t_end_s": float(win.source_t_end_s),
            "n_raw_trips_in_window": int(win.n_raw_trips_in_window),
            "n_routed_vehicles": int(win.n_routed_vehicles),
        },
        trace_out_str=trace_out_str,
        snaps_out_str=snaps_out_str,
        record_snaps=record_snaps,
        trace_meta_fields={
            "scenario_id": benchmark_id,
            "benchmark_id": benchmark_id,
            "window_index": window_index,
            "arm": arm,
            "trace_kind": "realworld_municipal",
            "trace_key": (
                trace_key if trace_key is not None else f"{benchmark_id}_W{window_index}_{arm}"
            ),
        },
    )


def run_suite_d_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Worker entrypoint for one `(scenario, seed, arm)` pedestrian episode in Suite D."""
    scenario_id = str(task["scenario_id"])
    topology_name = str(task["topology_name"])
    seed = int(task["seed"])
    duration_s = float(task["duration_s"])
    veh_rate = float(task["arrival_rate_veh_per_s"])
    ped_rate = float(task["ped_rate_per_junction_s"])
    max_time_s = float(task["max_time_s"])
    arm = str(task["arm"])
    ablation_default_mode: Literal["pure", "meu"] = task.get("ablation_default_mode", "pure")
    trace_out_str: str | None = task.get("trace_out_path")
    snaps_out_str: str | None = task.get("snapshots_out_path")
    trace_key: str | None = task.get("trace_key")

    validate_zero_shot_test_spec(topology_name, seed)
    network = _get_worker_grid_network(topology_name)
    demand = generate_random_demand(
        network, seed=seed, duration_s=duration_s, arrival_rate_veh_per_s=veh_rate
    )
    ped_cohort = generate_pedestrian_demand(
        network, seed=seed, duration_s=duration_s, arrival_rate_per_junction_s=ped_rate
    )
    record_snaps = snaps_out_str is not None and arm in V22_DBN_SNAPSHOT_ARMS
    sig_mode, ped_mode, ctrl = build_suite_d_controller(
        arm,
        _WORKER_STATE["dbn"],
        _WORKER_STATE["pol"],
        _WORKER_STATE["meu_cfg"],
        seed=seed,
        record_snapshots=record_snaps,
        ablation_default_mode=ablation_default_mode,
    )
    return _execute_episode(
        network=network,
        demand=demand,
        sig_mode=sig_mode,
        ctrl=ctrl,
        scenario=scenario_id,
        episode_key=f"{scenario_id}:seed={seed}",
        arm=arm,
        max_time_s=max_time_s,
        extra_fields={
            "topology_name": topology_name,
            "duration_s": duration_s,
            "arrival_rate_veh_per_s": veh_rate,
            "ped_rate_per_junction_s": ped_rate,
        },
        trace_out_str=trace_out_str,
        snaps_out_str=snaps_out_str,
        record_snaps=record_snaps,
        trace_meta_fields={
            "scenario_id": scenario_id,
            "topology_name": topology_name,
            "seed": seed,
            "arm": arm,
            "trace_kind": "phase2_pedestrians",
            "trace_key": trace_key if trace_key is not None else f"phase2_{arm}",
        },
        ped_cohort=ped_cohort,
        ped_mode=ped_mode,
    )


__all__ = [
    "export_bound_trace",
    "load_meu_config_from_meta",
    "run_suite_a_task",
    "run_suite_c_task",
    "run_suite_d_task",
    "worker_init",
]
