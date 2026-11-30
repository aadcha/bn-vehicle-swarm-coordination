"""Suites A, B, C, and D benchmark orchestrator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Literal

import torch

from nextgen.data.dataset import file_sha256
from nextgen.data.splits import ALL_TOPOLOGIES, assert_split_disjoint
from nextgen.eval.calibration import run_suite_b_zero_shot_calibration
from nextgen.eval.metrics import (
    aggregate_collision_root_causes,
    aggregate_suite_d_metrics,
    assert_ped_cohort_parity,
    compute_paired_stats_block,
    profile_network_geometry,
)
from nextgen.eval.reporting import export_phase2_results_and_figure, render_markdown_report
from nextgen.eval.statistics import aggregate_episode_metrics, assert_arm_cohort_parity
from nextgen.eval.suites import (
    DBN_CKPT_REL,
    DBN_META_REL,
    POL_CKPT_REL,
    POL_META_REL,
    REALWORLD_BENCHMARK_IDS,
    REALWORLD_TRACE_DEFAULT,
    SUITE_B_SEEDS,
    SUITE_D_PAIRED_METRICS_SPEC,
    SuiteAScenarioSpec,
    SuiteDScenarioSpec,
    V22_DBN_SNAPSHOT_ARMS,
    V22_MAIN_6_ARMS,
    V22_PREREGISTERED_SUITE_A_TRACES,
    V22_PREREGISTERED_SUITE_C_TRACE_ARMS,
    V22_PREREGISTERED_SUITE_D_TRACE_ARMS,
    V22_REALWORLD_5_ARMS,
    V22_SUITE_A_10_ARMS,
    V22_SUITE_D_8_ARMS,
    _assert_portable_text,
    _to_portable_relpath,
    build_suite_a_scenarios,
    validate_zero_shot_test_spec,
)
from nextgen.eval.worker import (
    load_meu_config_from_meta,
    run_suite_a_task,
    run_suite_c_task,
    run_suite_d_task,
    worker_init,
)
from nextgen.policy import resolve_artifact_path
from nextgen.realworld import load_municipal_benchmark, verify_windows_disjoint
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy


def infer_meta_path(
    ckpt_path: str | Path,
    explicit_meta: str | Path | None,
    default_ckpt: str,
    default_meta: str,
) -> str | Path:
    """Resolve checkpoint metadata path from an explicit override, default, or `<stem>_meta.json`."""
    if explicit_meta is not None and str(explicit_meta).strip():
        return explicit_meta
    if str(ckpt_path) == default_ckpt:
        return default_meta
    p = Path(ckpt_path)
    return p.with_name(f"{p.stem}_meta.json")


def parse_realworld_trace_spec(spec: str | None) -> tuple[str, int] | None:
    """Parse `<benchmark_id>:<window_index>` into `(benchmark_id, window_index)`."""
    if not spec or not spec.strip():
        return None
    parts = spec.strip().split(":")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid --realworld-trace {spec!r}; expected '<benchmark_id>:<window_index>'."
        )
    return parts[0].strip(), int(parts[1].strip())


def _register_trace(traces_out: dict[str, Any], trace_meta: dict[str, Any]) -> None:
    tkey = str(trace_meta["trace_key"])
    if tkey in traces_out:
        raise RuntimeError(f"Duplicate trace_key collision: {tkey!r}")
    traces_out[tkey] = trace_meta


def _run_suite_a(
    pool: ProcessPoolExecutor,
    scenarios: Sequence[SuiteAScenarioSpec],
    *,
    traces_dir: Path,
    traces_out: dict[str, Any],
    ablation_default_mode: Literal["pure", "meu"],
    n_boot: int,
    verbose: bool,
) -> dict[str, Any]:
    t_a0 = time.perf_counter()
    scenarios_out: dict[str, Any] = {}
    all_primary_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in V22_SUITE_A_10_ARMS}
    all_main_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in V22_MAIN_6_ARMS}
    all_full_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in V22_SUITE_A_10_ARMS}

    for sc in scenarios:
        t_sc0 = time.perf_counter()
        topo_spec = ALL_TOPOLOGIES[sc.topology_name]
        for s in sc.seeds:
            validate_zero_shot_test_spec(sc.topology_name, s)

        tasks: list[dict[str, Any]] = []
        for seed in sc.seeds:
            req_trace_arms = V22_PREREGISTERED_SUITE_A_TRACES.get((sc.scenario_id, int(seed)), ())
            for arm in sc.arms:
                trace_out_path = None
                snaps_out_path = None
                trace_key = None
                if arm in req_trace_arms:
                    stem = f"{sc.scenario_id}_seed{seed}_{arm}"
                    trace_out_path = str(traces_dir / f"{stem}.json")
                    trace_key = stem
                    if arm in V22_DBN_SNAPSHOT_ARMS:
                        snaps_out_path = str(traces_dir / f"{stem}_dbn_snapshots.json")
                tasks.append(
                    {
                        "scenario_id": sc.scenario_id,
                        "topology_name": sc.topology_name,
                        "seed": int(seed),
                        "duration_s": float(sc.duration_s),
                        "arrival_rate_veh_per_s": float(sc.arrival_rate_veh_per_s),
                        "max_time_s": float(sc.max_time_s),
                        "arm": arm,
                        "ablation_default_mode": ablation_default_mode,
                        "trace_out_path": trace_out_path,
                        "snapshots_out_path": snaps_out_path,
                        "trace_key": trace_key,
                    }
                )

        if verbose:
            print(
                f"\n[Suite A] Launching {sc.scenario_id}: "
                f"{len(sc.seeds)} seeds x {len(sc.arms)} arms = {len(tasks)} episodes "
                f"(max_time_s={sc.max_time_s:.1f}s)...",
                flush=True,
            )

        arm_episodes: dict[str, list[dict[str, Any]]] = {arm: [] for arm in sc.arms}
        futures = [pool.submit(run_suite_a_task, t) for t in tasks]
        for done_cnt, fut in enumerate(as_completed(futures), start=1):
            ep_rec, trace_meta = fut.result()
            arm_episodes[ep_rec["arm"]].append(ep_rec)
            if trace_meta is not None:
                _register_trace(traces_out, trace_meta)
            if verbose and (done_cnt % 10 == 0 or done_cnt == len(tasks)):
                print(
                    f"  [{sc.scenario_id}] {done_cnt}/{len(tasks)} completed "
                    f"({time.perf_counter() - t_sc0:.1f}s elapsed)",
                    flush=True,
                )

        for arm in sc.arms:
            arm_episodes[arm].sort(key=lambda ep: int(ep["seed"]))

        expected_keys = [f"{sc.scenario_id}:seed={s}" for s in sc.seeds]
        cohort_sha_map = assert_arm_cohort_parity(arm_episodes, expected_keys=expected_keys)
        agg_by_arm = {arm: aggregate_episode_metrics(arm_episodes[arm]) for arm in sc.arms}
        paired_pure = compute_paired_stats_block(
            arm_episodes, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
        )
        paired_meu = compute_paired_stats_block(
            arm_episodes, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
        )
        col_rc_a = aggregate_collision_root_causes(arm_episodes, sc.arms)

        if sc.scenario_id in ("unseen_grid3x3_asym", "unseen_grid4x4_city"):
            for arm in V22_SUITE_A_10_ARMS:
                all_primary_by_arm[arm].extend(arm_episodes[arm])
        if set(V22_SUITE_A_10_ARMS).issubset(arm_episodes.keys()):
            for arm in V22_SUITE_A_10_ARMS:
                all_full_by_arm[arm].extend(arm_episodes[arm])
        for arm in V22_MAIN_6_ARMS:
            all_main_by_arm[arm].extend(arm_episodes[arm])

        arm_modes = {
            arm: {
                "coordinator_mode": arm_episodes[arm][0]["coordinator_mode"],
                "ablation_mode": arm_episodes[arm][0]["ablation_mode"],
            }
            for arm in sc.arms
        }
        scenarios_out[sc.scenario_id] = {
            "scenario_id": sc.scenario_id,
            "description": sc.description,
            "topology_name": sc.topology_name,
            "split": topo_spec.split,
            "rows": topo_spec.rows,
            "cols": topo_spec.cols,
            "num_junctions": topo_spec.num_junctions,
            "block_lengths_x": list(topo_spec.block_lengths_x),
            "block_lengths_y": list(topo_spec.block_lengths_y),
            "fringe_length_m": float(topo_spec.fringe_length),
            "speed_limit_mps": topo_spec.speed_limit,
            "seeds": list(sc.seeds),
            "duration_s": float(sc.duration_s),
            "arrival_rate_veh_per_s": float(sc.arrival_rate_veh_per_s),
            "max_time_s": float(sc.max_time_s),
            "arms": list(sc.arms),
            "arm_modes": arm_modes,
            "cohort_parity_verified": True,
            "cohort_sha256_by_episode": cohort_sha_map,
            "wall_time_s": round(time.perf_counter() - t_sc0, 2),
            "summary_by_arm": agg_by_arm,
            "collision_root_cause_by_arm": col_rc_a,
            "paired_stats_vs_neural_dbn_pure": paired_pure,
            "paired_stats_vs_neural_dbn_meu": paired_meu,
            "episodes_by_arm": arm_episodes,
        }

        if verbose:
            print(
                f"\n=== Suite A Summary: {sc.scenario_id} ({time.perf_counter() - t_sc0:.1f}s) ===",
                flush=True,
            )
            for arm in sc.arms:
                s_a = agg_by_arm[arm]
                print(
                    f"  {arm:28s} | cols={s_a['total_collision_pairs']:3d} "
                    f"(0-col {s_a['zero_collision_episodes']:2d}/{s_a['n_episodes']:2d}) | "
                    f"clr={str(s_a['min_obb_clearance_m']):>7s}m | "
                    f"delay={s_a['mean_delay_s']:6.2f}s (med={s_a['median_delay_s']:6.2f}s, "
                    f"p95={s_a['p95_delay_s']:6.2f}s) | nonstop={s_a['nonstop_rate']:.3f} "
                    f"comp={s_a['completion_rate']:.3f} c_brk={s_a['total_curve_auto_brake_steps']:6d} "
                    f"mod={s_a['mean_upstream_mod_dist_m']:5.1f}m",
                    flush=True,
                )

    def _pooled_block(
        by_arm: Mapping[str, list[dict[str, Any]]],
        arms_list: Sequence[str],
        included_scenarios: list[str],
    ) -> dict[str, Any]:
        assert_arm_cohort_parity(by_arm)
        return {
            "n_episodes": len(by_arm["neural_dbn_pure"]),
            "included_scenarios": included_scenarios,
            "summary_by_arm": {arm: aggregate_episode_metrics(by_arm[arm]) for arm in arms_list},
            "paired_stats_vs_neural_dbn_pure": compute_paired_stats_block(
                by_arm, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
            ),
            "paired_stats_vs_neural_dbn_meu": compute_paired_stats_block(
                by_arm, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
            ),
        }

    n_primary = len(all_primary_by_arm["neural_dbn_pure"])
    n_all = len(all_main_by_arm["neural_dbn_pure"])
    n_arms_p = len(V22_SUITE_A_10_ARMS)
    all_sc_ids = [sc.scenario_id for sc in scenarios]

    suite_a_out: dict[str, Any] = {
        "wall_time_s": round(time.perf_counter() - t_a0, 2),
        "scenarios": scenarios_out,
        f"pooled_primary_{n_primary}_all_{n_arms_p}_arms": _pooled_block(
            all_primary_by_arm, V22_SUITE_A_10_ARMS, ["unseen_grid3x3_asym", "unseen_grid4x4_city"]
        ),
        f"pooled_all_{n_all}_main_6_arms": _pooled_block(all_main_by_arm, V22_MAIN_6_ARMS, all_sc_ids),
    }
    if len(all_full_by_arm["neural_dbn_pure"]) == n_all:
        suite_a_out[f"pooled_all_{n_all}_all_{n_arms_p}_arms"] = _pooled_block(
            all_full_by_arm, V22_SUITE_A_10_ARMS, all_sc_ids
        )
    return suite_a_out


def _run_suite_d(
    pool: ProcessPoolExecutor,
    *,
    n_seeds_ped: int,
    max_time_s: float,
    ablation_default_mode: Literal["pure", "meu"],
    models_meta: Mapping[str, Any],
    out_root: Path,
    traces_dir: Path,
    traces_out: dict[str, Any],
    n_boot: int,
    verbose: bool,
) -> dict[str, Any]:
    t_d0 = time.perf_counter()
    d_seeds = tuple(range(5000, 5000 + int(n_seeds_ped)))
    d_spec = SuiteDScenarioSpec(
        seeds=d_seeds,
        max_time_s=float(max_time_s),
        arms=V22_SUITE_D_8_ARMS,
        description=(
            f"Unseen 3x3 asymmetric grid with crosswalk pedestrians "
            f"(9 intersections, 0.75 veh/s, 0.15 ped/j/s, {len(d_seeds)} seeds)"
        ),
    )
    topo_spec_d = ALL_TOPOLOGIES[d_spec.topology_name]
    for s in d_spec.seeds:
        validate_zero_shot_test_spec(d_spec.topology_name, s)

    tasks_d: list[dict[str, Any]] = []
    for seed in d_spec.seeds:
        for arm in d_spec.arms:
            trace_out_path = None
            snaps_out_path = None
            trace_key = None
            if seed == d_spec.trace_seed and arm in V22_PREREGISTERED_SUITE_D_TRACE_ARMS:
                stem = f"phase2_{d_spec.topology_name}_seed{seed}_{arm}"
                trace_out_path = str(traces_dir / f"{stem}.json")
                trace_key = stem
                if arm in V22_DBN_SNAPSHOT_ARMS:
                    snaps_out_path = str(traces_dir / f"{stem}_dbn_snapshots.json")
            tasks_d.append(
                {
                    "scenario_id": d_spec.scenario_id,
                    "topology_name": d_spec.topology_name,
                    "seed": int(seed),
                    "duration_s": float(d_spec.duration_s),
                    "arrival_rate_veh_per_s": float(d_spec.arrival_rate_veh_per_s),
                    "ped_rate_per_junction_s": float(d_spec.ped_rate_per_junction_s),
                    "max_time_s": float(d_spec.max_time_s),
                    "arm": arm,
                    "ablation_default_mode": ablation_default_mode,
                    "trace_out_path": trace_out_path,
                    "snapshots_out_path": snaps_out_path,
                    "trace_key": trace_key,
                }
            )

    if verbose:
        print(
            f"\n[Suite D] Launching {d_spec.scenario_id}: "
            f"{len(d_spec.seeds)} seeds x {len(d_spec.arms)} arms = {len(tasks_d)} episodes "
            f"(max_time_s={d_spec.max_time_s:.1f}s)...",
            flush=True,
        )

    arm_eps_d: dict[str, list[dict[str, Any]]] = {arm: [] for arm in d_spec.arms}
    futs_d = [pool.submit(run_suite_d_task, t) for t in tasks_d]
    phase2_trace_metas: dict[str, Any] = {}
    for done_d, fut in enumerate(as_completed(futs_d), start=1):
        ep_rec, trace_meta = fut.result()
        arm_eps_d[ep_rec["arm"]].append(ep_rec)
        if trace_meta is not None:
            _register_trace(traces_out, trace_meta)
            phase2_trace_metas[str(trace_meta["arm"])] = trace_meta
        if verbose and (done_d % 8 == 0 or done_d == len(tasks_d)):
            print(
                f"  [{d_spec.scenario_id}] {done_d}/{len(tasks_d)} completed "
                f"({time.perf_counter() - t_d0:.1f}s elapsed)",
                flush=True,
            )

    for arm in d_spec.arms:
        arm_eps_d[arm].sort(key=lambda ep: int(ep["seed"]))

    exp_keys_d = [f"{d_spec.scenario_id}:seed={s}" for s in d_spec.seeds]
    veh_sha_d = assert_arm_cohort_parity(arm_eps_d, expected_keys=exp_keys_d)
    ped_sha_d = assert_ped_cohort_parity(arm_eps_d, expected_keys=exp_keys_d)

    agg_d = {arm: aggregate_suite_d_metrics(arm_eps_d[arm]) for arm in d_spec.arms}
    paired_d_pure = compute_paired_stats_block(
        arm_eps_d,
        reference_arm="neural_dbn_pure",
        metrics_spec=SUITE_D_PAIRED_METRICS_SPEC,
        n_boot=n_boot,
        seed=42,
    )
    paired_d_meu = compute_paired_stats_block(
        arm_eps_d,
        reference_arm="neural_dbn_meu",
        metrics_spec=SUITE_D_PAIRED_METRICS_SPEC,
        n_boot=n_boot,
        seed=42,
    )
    arm_modes_d = {
        arm: {
            "coordinator_mode": arm_eps_d[arm][0]["coordinator_mode"],
            "ablation_mode": arm_eps_d[arm][0]["ablation_mode"],
        }
        for arm in d_spec.arms
    }

    suite_d_out: dict[str, Any] = {
        "scenario_id": d_spec.scenario_id,
        "description": d_spec.description,
        "topology_name": d_spec.topology_name,
        "split": topo_spec_d.split,
        "rows": topo_spec_d.rows,
        "cols": topo_spec_d.cols,
        "num_junctions": topo_spec_d.num_junctions,
        "seeds": list(d_spec.seeds),
        "duration_s": float(d_spec.duration_s),
        "arrival_rate_veh_per_s": float(d_spec.arrival_rate_veh_per_s),
        "ped_rate_per_junction_s": float(d_spec.ped_rate_per_junction_s),
        "max_time_s": float(d_spec.max_time_s),
        "arms": list(d_spec.arms),
        "arm_modes": arm_modes_d,
        "cohort_parity_verified": True,
        "ped_cohort_parity_verified": True,
        "cohort_sha256_by_episode": veh_sha_d,
        "ped_cohort_sha256_by_episode": ped_sha_d,
        "wall_time_s": round(time.perf_counter() - t_d0, 2),
        "summary_by_arm": agg_d,
        "paired_stats_vs_neural_dbn_pure": paired_d_pure,
        "paired_stats_vs_neural_dbn_meu": paired_d_meu,
        "episodes_by_arm": arm_eps_d,
    }
    p2_artifacts = export_phase2_results_and_figure(
        suite_d_out, models_meta, phase2_trace_metas, out_root
    )
    suite_d_out["artifacts"] = p2_artifacts

    if verbose:
        print(
            f"\n=== Suite D Summary: {d_spec.scenario_id} ({time.perf_counter() - t_d0:.1f}s) ===",
            flush=True,
        )
        for arm in d_spec.arms:
            sd = agg_d[arm]
            print(
                f"  {arm:30s} | v_col={sd['total_collision_pairs']:3d} p_col={sd['total_ped_collision_pairs']:3d} "
                f"(0-col {sd['zero_any_collision_episodes']:2d}/{sd['n_episodes']:2d}) | "
                f"v_clr={str(sd['min_obb_clearance_m']):>7s}m p_clr={str(sd['min_ped_clearance_m']):>7s}m | "
                f"v_del={sd['mean_delay_s']:6.2f}s p_wait={sd['ped_mean_wait_s']:5.2f}s (p95={sd['ped_p95_wait_s']:5.2f}s) | "
                f"ns={sd['nonstop_rate']:.3f} comp={sd['completion_rate']:.3f}/{sd['ped_completion_rate']:.3f} "
                f"c_brk={sd['total_curve_auto_brake_steps']:6d}",
                flush=True,
            )
        print(
            f"  Phase 2 JSON: {p2_artifacts['phase2_json_path']} (SHA-256: {p2_artifacts['phase2_json_sha256']})",
            flush=True,
        )
        print(
            f"  Phase 2 Fig4: {p2_artifacts['fig4_path']} (SHA-256: {p2_artifacts['fig4_sha256']})",
            flush=True,
        )

    return suite_d_out


def _run_suite_c(
    pool: ProcessPoolExecutor,
    *,
    max_time_s: float | None,
    ablation_default_mode: Literal["pure", "meu"],
    rw_trace_spec: tuple[str, int] | None,
    traces_dir: Path,
    traces_out: dict[str, Any],
    n_boot: int,
    verbose: bool,
) -> dict[str, Any]:
    t_c0 = time.perf_counter()
    cities_out: dict[str, Any] = {}
    pooled_rw_20_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in V22_REALWORLD_5_ARMS}

    for bid in REALWORLD_BENCHMARK_IDS:
        t_b0 = time.perf_counter()
        bundle = load_municipal_benchmark(
            bid, verify_sha256=True, ensure_valid_protected_signals=True
        )
        ok_disj, disj_errs = verify_windows_disjoint(bundle.windows)
        if not ok_disj:
            raise ValueError(f"Suite C window disjointness failed for {bid}: {disj_errs}")
        if len(bundle.windows) != 5:
            raise ValueError(f"Expected 5 disjoint windows for {bid}, got {len(bundle.windows)}.")

        geom_profile = profile_network_geometry(bundle.network)
        tasks_c: list[dict[str, Any]] = []
        for w in bundle.windows:
            for arm in V22_REALWORLD_5_ARMS:
                trace_out_path = None
                snaps_out_path = None
                trace_key = None
                if (
                    rw_trace_spec is not None
                    and bid == rw_trace_spec[0]
                    and w.window_index == rw_trace_spec[1]
                    and arm in V22_PREREGISTERED_SUITE_C_TRACE_ARMS
                ):
                    stem = f"{bid}_W{w.window_index}_{arm}"
                    trace_out_path = str(traces_dir / f"{stem}.json")
                    trace_key = stem
                    if arm in V22_DBN_SNAPSHOT_ARMS:
                        snaps_out_path = str(traces_dir / f"{stem}_dbn_snapshots.json")
                tasks_c.append(
                    {
                        "benchmark_id": bid,
                        "window_index": w.window_index,
                        "arm": arm,
                        "ablation_default_mode": ablation_default_mode,
                        "drain_buffer_s": 200.0,
                        "max_time_s": float(max_time_s) if max_time_s is not None else None,
                        "trace_out_path": trace_out_path,
                        "snapshots_out_path": snaps_out_path,
                        "trace_key": trace_key,
                    }
                )

        if verbose:
            mt_lbl = f"{max_time_s:.1f}s" if max_time_s is not None else "380.0s"
            print(
                f"\n[Suite C] Launching {bid}: 5 disjoint windows x {len(V22_REALWORLD_5_ARMS)} arms = "
                f"{len(tasks_c)} episodes (max_time_s={mt_lbl})...",
                flush=True,
            )

        arm_eps_c: dict[str, list[dict[str, Any]]] = {arm: [] for arm in V22_REALWORLD_5_ARMS}
        futs_c = [pool.submit(run_suite_c_task, t) for t in tasks_c]
        for done_c, fut in enumerate(as_completed(futs_c), start=1):
            ep_rec, trace_meta = fut.result()
            arm_eps_c[ep_rec["arm"]].append(ep_rec)
            if trace_meta is not None:
                _register_trace(traces_out, trace_meta)
            if verbose and (done_c % 5 == 0 or done_c == len(tasks_c)):
                print(
                    f"  [{bid}] {done_c}/{len(tasks_c)} completed ({time.perf_counter() - t_b0:.1f}s elapsed)",
                    flush=True,
                )

        for arm in V22_REALWORLD_5_ARMS:
            arm_eps_c[arm].sort(key=lambda ep: int(ep["window_index"]))
            pooled_rw_20_by_arm[arm].extend(arm_eps_c[arm])

        exp_keys_c = [f"{bid}:W{w.window_index}" for w in bundle.windows]
        cohort_sha_c = assert_arm_cohort_parity(arm_eps_c, expected_keys=exp_keys_c)
        if len(set(cohort_sha_c.values())) != 5:
            raise ValueError(f"{bid} does not have 5 unique window cohort SHA-256 hashes!")

        agg_c = {arm: aggregate_episode_metrics(arm_eps_c[arm]) for arm in V22_REALWORLD_5_ARMS}
        paired_vs_pure = compute_paired_stats_block(
            arm_eps_c, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
        )
        paired_vs_meu = compute_paired_stats_block(
            arm_eps_c, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
        )
        paired_vs_mp = compute_paired_stats_block(
            arm_eps_c, reference_arm="signal_matched_maxpressure", n_boot=n_boot, seed=42
        )
        col_rc_c = aggregate_collision_root_causes(arm_eps_c, V22_REALWORLD_5_ARMS)

        spec_rw = bundle.spec
        cities_out[bid] = {
            "benchmark_id": bid,
            "arms": list(V22_REALWORLD_5_ARMS),
            "provenance": {
                "display_name": spec_rw.display_name,
                "city_name": spec_rw.city_name,
                "country": spec_rw.country,
                "citation": spec_rw.citation,
                "license_name": spec_rw.license_name,
                "demand_source_type": spec_rw.demand_source_type,
                "source_time_bounds_s": list(spec_rw.source_time_bounds_s),
                "real_components": list(spec_rw.real_components),
                "derived_or_engineered_components": list(spec_rw.derived_or_engineered_components),
                "provenance_summary": spec_rw.provenance_summary,
                "verified_file_sha256": dict(bundle.verified_file_sha256),
                "signal_adaptation_log": bundle.signal_adaptation_log,
            },
            "network_geometry_profile": geom_profile,
            "windows_disjoint_verified": True,
            "cohort_parity_verified": True,
            "windows_metadata": [
                {
                    "window_index": w.window_index,
                    "source_t_start_s": float(w.source_t_start_s),
                    "source_t_end_s": float(w.source_t_end_s),
                    "cohort_duration_s": float(w.cohort.duration_s),
                    "n_raw_trips_in_window": int(w.n_raw_trips_in_window),
                    "n_routed_vehicles": int(w.n_routed_vehicles),
                    "cohort_sha256": w.cohort.cohort_sha256,
                }
                for w in bundle.windows
            ],
            "cohort_sha256_by_episode": cohort_sha_c,
            "wall_time_s": round(time.perf_counter() - t_b0, 2),
            "summary_by_arm": agg_c,
            "collision_root_cause_by_arm": col_rc_c,
            "paired_stats_vs_neural_dbn_pure": paired_vs_pure,
            "paired_stats_vs_neural_dbn_meu": paired_vs_meu,
            "paired_stats_vs_signal_matched_maxpressure": paired_vs_mp,
            "episodes_by_arm": arm_eps_c,
        }

        if verbose:
            print(
                f"\n=== Suite C Summary: {bid} (W0..W4, {time.perf_counter() - t_b0:.1f}s) ===",
                flush=True,
            )
            for arm in V22_REALWORLD_5_ARMS:
                s_c = agg_c[arm]
                print(
                    f"  {arm:28s} | cols={s_c['total_collision_pairs']:3d} "
                    f"(0-col {s_c['zero_collision_episodes']}/5) | "
                    f"clr={str(s_c['min_obb_clearance_m']):>7s}m | "
                    f"delay={s_c['mean_delay_s']:6.2f}s (p95={s_c['p95_delay_s']:6.2f}s) | "
                    f"nonstop={s_c['nonstop_rate']:.3f} comp={s_c['completion_rate']:.3f} "
                    f"c_brk={s_c['total_curve_auto_brake_steps']:7d} kin={s_c['max_kinematic_violation']:.2e}",
                    flush=True,
                )
            for dbn_arm in ("neural_dbn_pure", "neural_dbn_meu"):
                if col_rc_c[dbn_arm]["total_colliding_pairs"] > 0:
                    print(
                        f"    [Collision causes ({dbn_arm})]: {col_rc_c[dbn_arm]['category_counts']}",
                        flush=True,
                    )

    assert_arm_cohort_parity(pooled_rw_20_by_arm)
    pooled_c_block = {
        "n_episodes": 20,
        "included_benchmarks": list(REALWORLD_BENCHMARK_IDS),
        "arms": list(V22_REALWORLD_5_ARMS),
        "summary_by_arm": {
            arm: aggregate_episode_metrics(pooled_rw_20_by_arm[arm]) for arm in V22_REALWORLD_5_ARMS
        },
        "paired_stats_vs_neural_dbn_pure": compute_paired_stats_block(
            pooled_rw_20_by_arm, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
        ),
        "paired_stats_vs_neural_dbn_meu": compute_paired_stats_block(
            pooled_rw_20_by_arm, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
        ),
        "paired_stats_vs_signal_matched_maxpressure": compute_paired_stats_block(
            pooled_rw_20_by_arm, reference_arm="signal_matched_maxpressure", n_boot=n_boot, seed=42
        ),
    }
    return {
        "wall_time_s": round(time.perf_counter() - t_c0, 2),
        "arms": list(V22_REALWORLD_5_ARMS),
        "benchmarks": cities_out,
        "pooled_all_20_windows": pooled_c_block,
    }


def run_benchmark(
    *,
    output_dir: str | Path = "outputs/nextgen/eval_v22",
    dbn_checkpoint: str | Path = DBN_CKPT_REL,
    dbn_meta: str | Path | None = None,
    policy_checkpoint: str | Path = POL_CKPT_REL,
    policy_meta: str | Path | None = None,
    suites: Sequence[str] = ("A", "B", "C", "D"),
    n_seeds_3x3: int = 10,
    n_seeds_hd: int = 10,
    n_seeds_4x4: int = 10,
    n_seeds_ped: int = 10,
    max_time_s: float | None = 420.0,
    realworld_trace: str | None = REALWORLD_TRACE_DEFAULT,
    ablation_default_mode: Literal["pure", "meu"] = "pure",
    max_workers: int = 4,
    n_boot: int = 5000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the pre-registered zero-shot, calibration, pedestrian, & real-world benchmark."""
    assert_split_disjoint()
    t_total0 = time.perf_counter()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    traces_dir = out_root / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    dbn_meta_arg = infer_meta_path(dbn_checkpoint, dbn_meta, DBN_CKPT_REL, DBN_META_REL)
    pol_meta_arg = infer_meta_path(policy_checkpoint, policy_meta, POL_CKPT_REL, POL_META_REL)
    dbn_ckpt_p = resolve_artifact_path(dbn_checkpoint, must_exist=True)
    dbn_meta_p = resolve_artifact_path(dbn_meta_arg, must_exist=True)
    pol_ckpt_p = resolve_artifact_path(policy_checkpoint, must_exist=True)
    pol_meta_p = resolve_artifact_path(pol_meta_arg, must_exist=True)

    n_workers = max(1, min(4, int(max_workers)))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    torch.set_num_threads(n_workers)

    dbn_model, _ = load_trained_dbn(dbn_ckpt_p, dbn_meta_p, verify_sha256=True, device="cpu")
    pol_model, pol_meta_dict = load_trained_policy(
        pol_ckpt_p, pol_meta_p, verify_sha256=True, device="cpu"
    )
    meu_cfg = load_meu_config_from_meta(pol_meta_dict)

    suite_set = {s.strip().upper() for s in suites}
    suite_a_scenarios = build_suite_a_scenarios(
        n_seeds_3x3=n_seeds_3x3,
        n_seeds_hd=n_seeds_hd,
        n_seeds_4x4=n_seeds_4x4,
        max_time_s=max_time_s,
        arms_primary=V22_SUITE_A_10_ARMS,
        arms_hd=V22_SUITE_A_10_ARMS,
    )
    rw_trace_spec = parse_realworld_trace_spec(realworld_trace)

    results: dict[str, Any] = {
        "benchmark_version": "v22_zero_shot_v1",
        "primary_arm": "neural_dbn_pure",
        "secondary_arm": "neural_dbn_meu",
        "splits_disjoint_verified": True,
        "models": {
            "dbn_checkpoint_path": _to_portable_relpath(dbn_ckpt_p),
            "dbn_meta_path": _to_portable_relpath(dbn_meta_p),
            "dbn_checkpoint_sha256": file_sha256(dbn_ckpt_p),
            "dbn_num_parameters": dbn_model.num_parameters,
            "policy_checkpoint_path": _to_portable_relpath(pol_ckpt_p),
            "policy_meta_path": _to_portable_relpath(pol_meta_p),
            "policy_checkpoint_sha256": file_sha256(pol_ckpt_p),
            "policy_num_parameters": pol_model.num_parameters,
            "meu_config": {
                "lambda_coll": meu_cfg.lambda_coll,
                "gamma_dev": meu_cfg.gamma_dev,
                "effort_weight": meu_cfg.effort_weight,
                "j_max_mps3": meu_cfg.j_max_mps3,
                "mu_lat": meu_cfg.mu_lat,
            },
        },
        "execution_config": {
            "ablation_default_mode": ablation_default_mode,
            "max_workers": n_workers,
            "worker_threads_per_process": 1,
            "main_process_torch_threads": n_workers,
            "n_boot": int(n_boot),
            "n_seeds_3x3": int(n_seeds_3x3),
            "n_seeds_hd": int(n_seeds_hd),
            "n_seeds_4x4": int(n_seeds_4x4),
            "n_seeds_ped": int(n_seeds_ped),
            "unified_max_time_s": float(max_time_s) if max_time_s is not None else None,
            "suites_requested": sorted(suite_set),
        },
        "suite_a": {},
        "suite_b": {},
        "suite_c": {},
        "suite_d": {},
        "traces": {},
    }

    if "B" in suite_set:
        results["suite_b"] = run_suite_b_zero_shot_calibration(
            dbn_model,
            pol_model,
            meu_cfg,
            seeds=SUITE_B_SEEDS,
            on_policy_mode="pure",
            include_pedestrians=True,
            verbose=verbose,
        )

    if suite_set & {"A", "C", "D"}:
        # Use spawn so PyTorch threadpools never deadlock after fork on macOS.
        mp_ctx = multiprocessing.get_context("spawn")
        init_args = (str(dbn_ckpt_p), str(dbn_meta_p), str(pol_ckpt_p), str(pol_meta_p))
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
            initializer=worker_init,
            initargs=init_args,
        ) as pool:
            if "A" in suite_set:
                results["suite_a"] = _run_suite_a(
                    pool,
                    suite_a_scenarios,
                    traces_dir=traces_dir,
                    traces_out=results["traces"],
                    ablation_default_mode=ablation_default_mode,
                    n_boot=n_boot,
                    verbose=verbose,
                )
            if "D" in suite_set:
                results["suite_d"] = _run_suite_d(
                    pool,
                    n_seeds_ped=n_seeds_ped,
                    max_time_s=float(max_time_s) if max_time_s is not None else 420.0,
                    ablation_default_mode=ablation_default_mode,
                    models_meta=results["models"],
                    out_root=out_root,
                    traces_dir=traces_dir,
                    traces_out=results["traces"],
                    n_boot=n_boot,
                    verbose=verbose,
                )
            if "C" in suite_set:
                results["suite_c"] = _run_suite_c(
                    pool,
                    max_time_s=max_time_s,
                    ablation_default_mode=ablation_default_mode,
                    rw_trace_spec=rw_trace_spec,
                    traces_dir=traces_dir,
                    traces_out=results["traces"],
                    n_boot=n_boot,
                    verbose=verbose,
                )

    results["total_wall_time_s"] = round(time.perf_counter() - t_total0, 2)

    json_name = "v22_benchmark_results.json"
    md_name = "V22_RESULTS.md"
    json_path = out_root / json_name
    json_text = json.dumps(results, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    _assert_portable_text(json_text, json_name)
    json_path.write_text(json_text, encoding="utf-8")
    json_sha = file_sha256(json_path)

    md_text = render_markdown_report(results, json_sha256=json_sha)
    _assert_portable_text(md_text, md_name)
    md_path = out_root / md_name
    md_path.write_text(md_text, encoding="utf-8")
    md_sha = file_sha256(md_path)

    if verbose:
        print(f"\n=== Benchmark Complete ({results['total_wall_time_s']:.1f}s) ===", flush=True)
        print(f"  JSON: {_to_portable_relpath(json_path)} (SHA-256: {json_sha})", flush=True)
        print(f"  MD  : {_to_portable_relpath(md_path)} (SHA-256: {md_sha})", flush=True)
        for arm_t, tmeta in sorted(results["traces"].items()):
            snap_s = (
                f", snaps={tmeta['dbn_snapshots_file_name']}({tmeta['dbn_snapshots_sha256'][:12]}...)"
                if "dbn_snapshots_file_name" in tmeta
                else ""
            )
            print(
                f"  Trace[{arm_t}]: {tmeta['rel_path']} "
                f"(trace_sha256={tmeta['trace_sha256'][:16]}..., file_sha256={tmeta['file_sha256'][:16]}...{snap_s})",
                flush=True,
            )

    return results


# Backward-compatible alias for earlier callers/imports.
run_stage5_benchmark = run_benchmark


__all__ = [
    "infer_meta_path",
    "parse_realworld_trace_spec",
    "run_benchmark",
    "run_stage5_benchmark",
]
