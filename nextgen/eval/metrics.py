"""Episode metrics sanitization, collision diagnostics, and Suite D aggregation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import logging
import math
from typing import Any

import numpy as np

from nextgen.env import RoadNetwork, TrafficSimulator
from nextgen.eval.statistics import aggregate_episode_metrics, compare_reference_against_arms
from nextgen.eval.suites import PAIRED_METRICS_SPEC

logger = logging.getLogger(__name__)


# =============================================================================
# Network Geometry Profiling & Collision Root-Cause Diagnostics
# =============================================================================


def profile_network_geometry(network: RoadNetwork) -> dict[str, Any]:
    """Summarize structural geometry features (multi-lane edges, short stubs, merge nodes)."""
    edge_lanes: dict[str, list[str]] = {}
    for lid, lane in network.lanes.items():
        edge_lanes.setdefault(lane.edge_id, []).append(lid)

    n_multilane_edges = sum(1 for lids in edge_lanes.values() if len(lids) > 1)
    max_lanes_per_edge = max((len(lids) for lids in edge_lanes.values()), default=0)

    interior_lens = [
        float(lane.length_m)
        for lane in network.lanes.values()
        if not lane.is_entry and not lane.is_exit
    ]
    n_short_stubs = sum(1 for length in interior_lens if length < 15.0)
    n_tiny_stubs = sum(1 for length in interior_lens if length < 5.0)

    n_non_inter_conflicts = sum(
        1
        for junc in network.junctions.values()
        if not junc.is_intersection
        and any(cz.conflict_type in ("crossing", "merging") for cz in junc.conflicts)
    )

    return {
        "n_intersections": len(network.intersections),
        "n_all_junctions": len(network.junctions),
        "n_signalized_intersections": sum(
            1 for j in network.intersections if j.signal_plan is not None
        ),
        "n_unsignalized_intersections": sum(
            1 for j in network.intersections if j.signal_plan is None
        ),
        "n_non_intersection_conflict_nodes": n_non_inter_conflicts,
        "n_lanes": len(network.lanes),
        "n_edges": len(edge_lanes),
        "n_multilane_edges": n_multilane_edges,
        "max_lanes_per_edge": max_lanes_per_edge,
        "n_movements": len(network.movements),
        "min_interior_lane_len_m": round(min(interior_lens), 2) if interior_lens else None,
        "n_short_stub_lanes_lt_15m": n_short_stubs,
        "n_tiny_stub_lanes_lt_5m": n_tiny_stubs,
    }


def _classify_collision_pair(
    net: RoadNetwork,
    first_event: Any,
    spec_i: Any,
    spec_j: Any,
) -> str:
    """Classify one colliding vehicle pair structurally from network topology and routes."""
    if spec_i is None or spec_j is None:
        return "unknown"

    junc = (
        net.junctions.get(first_event.junction_id)
        if first_event.junction_id is not None
        else None
    )
    if first_event.in_junction and junc is not None:
        if not junc.is_intersection:
            return "non_intersection_merge_or_split_node"

        movs_i = [
            net.movement_between(spec_i.route_lane_ids[k], spec_i.route_lane_ids[k + 1])
            for k in range(len(spec_i.route_lane_ids) - 1)
        ]
        movs_j = [
            net.movement_between(spec_j.route_lane_ids[k], spec_j.route_lane_ids[k + 1])
            for k in range(len(spec_j.route_lane_ids) - 1)
        ]
        jmovs_i = [m for m in movs_i if m is not None and m.junction_id == junc.junction_id]
        jmovs_j = [m for m in movs_j if m is not None and m.junction_id == junc.junction_id]

        if not (jmovs_i and jmovs_j):
            # One vehicle is inside the junction while the other is on an adjacent stub/approach.
            return "inter_junction_short_stub_or_adjacent_approach"

        cz_types: set[str] = set()
        same_mov = False
        for mi in jmovs_i:
            for mj in jmovs_j:
                if mi.movement_id == mj.movement_id:
                    same_mov = True
                cz = net.conflict_between(mi.movement_id, mj.movement_id)
                if cz is not None:
                    cz_types.add(str(cz.conflict_type))
        if same_mov:
            return "in_junction_same_movement_follow"
        if "crossing" in cz_types:
            return "in_junction_crossing"
        if "merging" in cz_types:
            return "in_junction_merging"
        if "diverging" in cz_types:
            return "in_junction_diverging"
        return "in_junction_unregistered_multilane_overlap"

    if set(spec_i.route_lane_ids) & set(spec_j.route_lane_ids):
        return "midblock_same_lane_follow"
    if set(spec_i.route_edges) & set(spec_j.route_edges):
        return "midblock_parallel_multilane_overlap"
    return "midblock_adjacent_osm_geometry_overlap"


def diagnose_collisions(sim: TrafficSimulator) -> dict[str, Any]:
    """Programmatic root-cause breakdown for every colliding pair in `sim`."""
    if not sim.colliding_pairs:
        return {
            "n_colliding_pairs": 0,
            "n_collision_events": 0,
            "in_junction_pairs": 0,
            "out_of_junction_pairs": 0,
            "category_counts": {},
            "junction_pair_counts": {},
            "sample_pairs": [],
        }

    spec_by_id = {v.veh_id: v for v in sim.demand.vehicles}
    net = sim.network

    pair_events: dict[tuple[str, str], list[Any]] = {}
    for evt in sim.collision_events:
        pair_events.setdefault((evt.veh_i, evt.veh_j), []).append(evt)

    category_counts: Counter[str] = Counter()
    junc_pair_counts: Counter[str] = Counter()
    in_junc_pairs = 0
    out_junc_pairs = 0
    sample_pairs: list[dict[str, Any]] = []

    for pair in sorted(pair_events.keys(), key=lambda p: (pair_events[p][0].t, p)):
        evts = pair_events[pair]
        first = evts[0]
        min_sd = min(float(e.signed_dist_m) for e in evts)
        vi, vj = pair

        if first.in_junction:
            in_junc_pairs += 1
        else:
            out_junc_pairs += 1
        if first.junction_id is not None:
            junc_pair_counts[str(first.junction_id)] += 1

        junc = net.junctions.get(first.junction_id) if first.junction_id is not None else None
        category = _classify_collision_pair(net, first, spec_by_id.get(vi), spec_by_id.get(vj))
        category_counts[category] += 1

        if len(sample_pairs) < 8:
            sample_pairs.append(
                {
                    "veh_i": vi,
                    "veh_j": vj,
                    "first_t_s": round(float(first.t), 3),
                    "min_signed_dist_m": round(min_sd, 4),
                    "n_events": len(evts),
                    "in_junction": bool(first.in_junction),
                    "junction_id": first.junction_id,
                    "junction_is_intersection": (
                        bool(junc.is_intersection) if junc is not None else None
                    ),
                    "category": category,
                }
            )

    return {
        "n_colliding_pairs": len(pair_events),
        "n_collision_events": len(sim.collision_events),
        "in_junction_pairs": in_junc_pairs,
        "out_of_junction_pairs": out_junc_pairs,
        "category_counts": dict(sorted(category_counts.items())),
        "junction_pair_counts": dict(sorted(junc_pair_counts.items())),
        "sample_pairs": sample_pairs,
    }


def aggregate_collision_root_causes(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    arms: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Roll up per-episode collision root-cause diagnostics across each arm."""
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        cat_tot: Counter[str] = Counter()
        junc_tot: Counter[str] = Counter()
        in_j = 0
        out_j = 0
        for ep in arm_episodes[arm]:
            diag = ep.get("collision_diagnostics", {})
            in_j += int(diag.get("in_junction_pairs", 0))
            out_j += int(diag.get("out_of_junction_pairs", 0))
            for k_cat, v_cnt in diag.get("category_counts", {}).items():
                cat_tot[k_cat] += int(v_cnt)
            for k_junc, v_cnt in diag.get("junction_pair_counts", {}).items():
                junc_tot[k_junc] += int(v_cnt)
        out[arm] = {
            "total_colliding_pairs": int(in_j + out_j),
            "in_junction_pairs": in_j,
            "out_of_junction_pairs": out_j,
            "category_counts": dict(sorted(cat_tot.items(), key=lambda kv: (-kv[1], kv[0]))),
            "top_colliding_junctions": dict(
                sorted(junc_tot.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            ),
        }
    return out


# =============================================================================
# Episode Validation, JSON Sanitization, Suite D Aggregation, & Paired Packaging
# =============================================================================


def assert_episode_metrics_finite(raw_metrics: Mapping[str, Any], ep_key: str, arm: str) -> None:
    """Fail loudly on any NaN or non-finite scalar emitted by simulation."""
    if bool(raw_metrics.get("nan_detected", False)):
        msg = f"NaN detected in simulator metrics for {ep_key} arm={arm!r}."
        logger.error(msg)
        raise RuntimeError(msg)
    for key in (
        "mean_delay_all_s",
        "p95_delay_all_s",
        "completion_rate",
        "throughput_veh_per_hr",
        "nonstop_rate",
        "max_v_violation_mps",
        "max_a_violation_mps2",
        "max_jerk_violation_mps3",
        "max_friction_violation_mps2",
    ):
        val = float(raw_metrics[key])
        if not math.isfinite(val):
            msg = f"Non-finite metric {key}={val!r} for {ep_key} arm={arm!r}."
            logger.error(msg)
            raise RuntimeError(msg)


def sanitize_episode_metrics(
    raw_metrics: Mapping[str, Any],
    *,
    scenario: str,
    episode_key: str,
    arm: str,
    wall_time_s: float,
    mean_upstream_mod_dist_m: float = 0.0,
    n_upstream_mod_events: int = 0,
    collision_diagnostics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert raw `TrafficSimulator.episode_metrics()` into an RFC-8259-safe record."""
    min_clr = float(raw_metrics["min_obb_clearance_m"])
    out: dict[str, Any] = {
        "scenario": scenario,
        "episode_key": episode_key,
        "arm": arm,
        "network_name": str(raw_metrics["network_name"]),
        "cohort_sha256": str(raw_metrics["cohort_sha256"]),
        "seed": int(raw_metrics["seed"]),
        "signal_mode": str(raw_metrics["signal_mode"]),
        "sim_time_s": round(float(raw_metrics["sim_time_s"]), 4),
        "wall_time_s": round(float(wall_time_s), 3),
        "n_total": int(raw_metrics["n_total"]),
        "n_completed": int(raw_metrics["n_completed"]),
        "n_active_end": int(raw_metrics["n_active_end"]),
        "n_queued_end": int(raw_metrics["n_queued_end"]),
        "completion_rate": round(float(raw_metrics["completion_rate"]), 6),
        "throughput_veh_per_hr": round(float(raw_metrics["throughput_veh_per_hr"]), 3),
        "mean_delay_completed_s": round(float(raw_metrics["mean_delay_completed_s"]), 6),
        "p95_delay_completed_s": round(float(raw_metrics["p95_delay_completed_s"]), 6),
        "mean_delay_all_s": round(float(raw_metrics["mean_delay_all_s"]), 6),
        "p95_delay_all_s": round(float(raw_metrics["p95_delay_all_s"]), 6),
        "mean_depart_delay_s": round(float(raw_metrics["mean_depart_delay_s"]), 6),
        "max_depart_delay_s": round(float(raw_metrics["max_depart_delay_s"]), 6),
        "nonstop_rate": round(float(raw_metrics["nonstop_rate"]), 6),
        "nonstop_rate_completed": round(float(raw_metrics["nonstop_rate_completed"]), 6),
        "collision_pairs": int(raw_metrics["collision_pairs"]),
        "collision_events": int(raw_metrics["collision_events"]),
        "min_obb_clearance_m": round(min_clr, 6) if math.isfinite(min_clr) else None,
        "teleport_count": int(raw_metrics["teleport_count"]),
        "max_v_violation_mps": float(raw_metrics["max_v_violation_mps"]),
        "max_a_violation_mps2": float(raw_metrics["max_a_violation_mps2"]),
        "max_jerk_violation_mps3": float(raw_metrics["max_jerk_violation_mps3"]),
        "max_friction_violation_mps2": float(raw_metrics["max_friction_violation_mps2"]),
        "max_kinematic_violation": float(
            max(
                float(raw_metrics["max_v_violation_mps"]),
                float(raw_metrics["max_a_violation_mps2"]),
                float(raw_metrics["max_jerk_violation_mps3"]),
                float(raw_metrics["max_friction_violation_mps2"]),
            )
        ),
        "curve_auto_brake_steps": int(raw_metrics["curve_auto_brake_steps"]),
        "nan_detected": bool(raw_metrics["nan_detected"]),
        "mean_upstream_mod_dist_m": round(float(mean_upstream_mod_dist_m), 3),
        "n_upstream_mod_events": int(n_upstream_mod_events),
    }
    if collision_diagnostics is not None:
        out["collision_diagnostics"] = dict(collision_diagnostics)
    if extra:
        out.update(extra)
    return out


def assert_ped_cohort_parity(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_keys: Sequence[str] | None = None,
) -> dict[str, str]:
    """Verify 100% `ped_cohort_sha256` and episode-key parity across all Suite D arms."""
    if not arm_episodes:
        raise ValueError("No arms provided for pedestrian cohort parity verification.")
    canonical: dict[str, str] = {}
    errors: list[str] = []
    arm_key_sets: dict[str, set[str]] = {}
    for arm in sorted(arm_episodes.keys()):
        seen: set[str] = set()
        for ep in arm_episodes[arm]:
            key = str(ep["episode_key"])
            if key in seen:
                errors.append(f"Duplicate Suite D key {key!r} in arm {arm!r}.")
            seen.add(key)
            psha = ep.get("ped_cohort_sha256")
            if not isinstance(psha, str) or len(psha) != 64:
                errors.append(
                    f"Malformed ped_cohort_sha256 in arm {arm!r} for {key!r}: {psha!r}."
                )
                continue
            if key not in canonical:
                canonical[key] = psha
            elif canonical[key] != psha:
                errors.append(
                    f"Pedestrian cohort SHA-256 mismatch for {key!r}: arm {arm!r} has "
                    f"{psha[:12]}... vs canonical {canonical[key][:12]}..."
                )
        arm_key_sets[arm] = seen
    if expected_keys is not None:
        exp_set = set(expected_keys)
        for arm, seen in arm_key_sets.items():
            if seen != exp_set:
                errors.append(f"Arm {arm!r} key set mismatch vs pre-registered Suite D keys.")
    if errors:
        raise ValueError(
            "Suite D pedestrian cohort parity check failed:\n  - " + "\n  - ".join(errors)
        )
    return canonical


def aggregate_suite_d_metrics(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate both vehicle and pedestrian metrics for Suite D episodes."""
    agg = aggregate_episode_metrics(episodes)
    n_ep = len(episodes)
    ped_totals = [int(ep.get("ped_total", 0)) for ep in episodes]
    ped_comps = [int(ep.get("ped_completed", 0)) for ep in episodes]
    ped_comp_rates = [float(ep.get("ped_completion_rate", 0.0)) for ep in episodes]
    ped_waits = [float(ep.get("ped_mean_wait_s", 0.0)) for ep in episodes]
    ped_p95s = [float(ep.get("ped_p95_wait_s", 0.0)) for ep in episodes]
    ped_cdelays = [float(ep.get("ped_mean_crossing_delay_s", 0.0)) for ep in episodes]
    ped_cols = [int(ep.get("ped_collision_pairs", 0)) for ep in episodes]
    ped_col_evts = [int(ep.get("ped_collision_events", 0)) for ep in episodes]
    tot_cols = [
        int(ep.get("collision_pairs", 0)) + int(ep.get("ped_collision_pairs", 0))
        for ep in episodes
    ]
    finite_pclr = [
        float(ep["min_ped_clearance_m"])
        for ep in episodes
        if ep.get("min_ped_clearance_m") is not None
        and math.isfinite(float(ep["min_ped_clearance_m"]))
    ]
    agg.update(
        {
            "total_pedestrians": int(sum(ped_totals)),
            "total_ped_completed": int(sum(ped_comps)),
            "ped_completion_rate": round(float(np.mean(ped_comp_rates)), 4),
            "ped_mean_wait_s": round(float(np.mean(ped_waits)), 4),
            "ped_std_wait_s": round(float(np.std(ped_waits, ddof=1)) if n_ep > 1 else 0.0, 4),
            "ped_median_wait_s": round(float(np.median(ped_waits)), 4),
            "ped_p95_wait_s": round(float(np.mean(ped_p95s)), 4),
            "ped_mean_crossing_delay_s": round(float(np.mean(ped_cdelays)), 4),
            "total_ped_collision_pairs": int(sum(ped_cols)),
            "total_ped_collision_events": int(sum(ped_col_evts)),
            "mean_ped_collisions_per_ep": round(float(np.mean(ped_cols)), 4),
            "zero_ped_collision_episodes": int(sum(1 for c in ped_cols if c == 0)),
            "total_combined_collision_pairs": int(sum(tot_cols)),
            "zero_any_collision_episodes": int(sum(1 for c in tot_cols if c == 0)),
            "min_ped_clearance_m": round(float(min(finite_pclr)), 4) if finite_pclr else None,
            "mean_min_ped_clearance_m": (
                round(float(np.mean(finite_pclr)), 4) if finite_pclr else None
            ),
        }
    )
    return agg


def mean_t_ci95(values: Sequence[float]) -> dict[str, float]:
    """Compute sample mean, std, 95% Student-t CI half-width, min, and max."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0}
    # Two-sided t_{0.975, df} critical values for small cohorts; normal 1.96 beyond df=9.
    t_crit = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
    }.get(n - 1, 1.96)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = t_crit * (std_v / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "ci95": round(ci, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def compute_paired_stats_block(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    reference_arm: str = "neural_dbn_pure",
    metrics_spec: Sequence[tuple[str, bool]] = PAIRED_METRICS_SPEC,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute paired bootstrap CIs, Wilcoxon, Holm-Bonferroni, and Cliff's delta per metric."""
    # Sort by episode_key so every arm vector lines up pair-by-pair.
    ref_eps = sorted(arm_episodes[reference_arm], key=lambda ep: str(ep["episode_key"]))
    ordered_keys = [str(ep["episode_key"]) for ep in ref_eps]

    by_arm_and_key: dict[str, dict[str, Mapping[str, Any]]] = {
        arm: {str(ep["episode_key"]): ep for ep in eps}
        for arm, eps in arm_episodes.items()
    }

    stats_by_metric: dict[str, dict[str, Any]] = {}
    for metric_name, lower_is_better in metrics_spec:
        series = {
            arm: [float(by_arm_and_key[arm][k][metric_name]) for k in ordered_keys]
            for arm in arm_episodes.keys()
        }
        stats_by_metric[metric_name] = compare_reference_against_arms(
            reference_arm,
            series,
            lower_is_better=lower_is_better,
            n_boot=n_boot,
            seed=seed,
        )
    return stats_by_metric


__all__ = [
    "aggregate_collision_root_causes",
    "aggregate_suite_d_metrics",
    "assert_episode_metrics_finite",
    "assert_ped_cohort_parity",
    "compute_paired_stats_block",
    "diagnose_collisions",
    "mean_t_ci95",
    "profile_network_geometry",
    "sanitize_episode_metrics",
]
