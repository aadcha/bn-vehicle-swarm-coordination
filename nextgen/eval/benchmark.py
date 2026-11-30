"""Public facade and CLI entrypoint (`python -m nextgen.eval.benchmark`) for Suites A-D.

The implementation lives in cohesive submodules under `nextgen/eval/`:
- `suites.py`: pre-registered scenarios, arm rosters, zero-shot split guard, controller factories
- `metrics.py`: geometry profiling, collision diagnostics, sanitization, Suite D aggregation
- `calibration.py`: Suite B zero-shot DBN probabilistic calibration
- `worker.py`: Mac-safe worker pool, episode execution, and bound trace export
- `runner.py`: Suites A/C/D orchestrators and top-level benchmark runner
- `reporting.py`: Markdown report renderer and Phase 2 JSON/figure exporter
- `statistics.py`: paired bootstrap CIs, Wilcoxon, Holm-Bonferroni, Cliff's delta, parity checks
"""

from __future__ import annotations

import argparse

from nextgen.eval.calibration import (
    check_calibration_gates,
    check_pedestrian_root_gates,
    record_zero_shot_dbn_episode,
    run_suite_b_zero_shot_calibration,
)
from nextgen.eval.metrics import (
    aggregate_collision_root_causes,
    aggregate_suite_d_metrics,
    assert_episode_metrics_finite,
    assert_ped_cohort_parity,
    compute_paired_stats_block,
    diagnose_collisions,
    mean_t_ci95,
    profile_network_geometry,
    sanitize_episode_metrics,
)
from nextgen.eval.reporting import export_phase2_results_and_figure, render_markdown_report
from nextgen.eval.runner import (
    infer_meta_path,
    parse_realworld_trace_spec,
    run_benchmark,
    run_stage5_benchmark,
)
from nextgen.eval.worker import export_bound_trace, load_meu_config_from_meta
from nextgen.eval.suites import (
    ALL_9_ARMS,
    DBN_CKPT_REL,
    DBN_META_REL,
    MAIN_6_ARMS,
    PAIRED_METRICS_SPEC,
    POL_CKPT_REL,
    POL_META_REL,
    PREREGISTERED_TRACE_ARMS,
    PREREGISTERED_TRACE_SCENARIO,
    PREREGISTERED_TRACE_SEED,
    REALWORLD_4_ARMS,
    REALWORLD_BENCHMARK_IDS,
    REALWORLD_TRACE_DEFAULT,
    SUITE_A_SCENARIOS,
    SUITE_B_SEEDS,
    SUITE_B_TOPOLOGY,
    SUITE_D_6_ARMS,
    SUITE_D_PAIRED_METRICS_SPEC,
    SUITE_D_SEEDS,
    SUITE_D_TOPOLOGY,
    SuiteAScenarioSpec,
    SuiteDScenarioSpec,
    V22_DBN_CKPT_REL,
    V22_DBN_META_REL,
    V22_DBN_SNAPSHOT_ARMS,
    V22_MAIN_6_ARMS,
    V22_POL_CKPT_REL,
    V22_POL_META_REL,
    V22_PREREGISTERED_SUITE_A_TRACES,
    V22_PREREGISTERED_SUITE_C_TRACE_ARMS,
    V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK,
    V22_PREREGISTERED_SUITE_C_TRACE_WINDOW,
    V22_PREREGISTERED_SUITE_D_TRACE_ARMS,
    V22_REALWORLD_5_ARMS,
    V22_SUITE_A_10_ARMS,
    V22_SUITE_A_SCENARIOS,
    V22_SUITE_D_8_ARMS,
    V22_SUITE_D_SPEC,
    _assert_portable_text,
    _to_portable_relpath,
    build_arm_controller,
    build_suite_a_scenarios,
    build_suite_d_controller,
    validate_zero_shot_test_spec,
)

# Back-compat private alias preserved for tests importing directly from benchmark.
_assert_episode_metrics_finite = assert_episode_metrics_finite


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Zero-Shot, Calibration, Pedestrian, & Real-World Benchmark Suite (A-D)."
    )
    parser.add_argument("--output-dir", type=str, default="outputs/nextgen/eval_v22")
    parser.add_argument("--dbn-checkpoint", type=str, default=DBN_CKPT_REL)
    parser.add_argument("--dbn-meta", type=str, default=None)
    parser.add_argument("--policy-checkpoint", type=str, default=POL_CKPT_REL)
    parser.add_argument("--policy-meta", type=str, default=None)
    parser.add_argument(
        "--suites", type=str, default="A,B,C,D", help="Comma-separated subset of A,B,C,D."
    )
    parser.add_argument(
        "--n-seeds-3x3", type=int, default=10, help="Seeds for unseen_grid3x3_asym (5000..)."
    )
    parser.add_argument(
        "--n-seeds-hd",
        type=int,
        default=10,
        help="Seeds for unseen_grid3x3_asym_high_density (5010..).",
    )
    parser.add_argument(
        "--n-seeds-4x4", type=int, default=10, help="Seeds for unseen_grid4x4_city (6000..)."
    )
    parser.add_argument(
        "--n-seeds-ped", type=int, default=10, help="Seeds for Suite D pedestrians (5000..)."
    )
    parser.add_argument(
        "--max-time-s",
        type=float,
        default=420.0,
        help="Unified max_time_s across Suites A, C, and D.",
    )
    parser.add_argument(
        "--realworld-trace",
        type=str,
        default=REALWORLD_TRACE_DEFAULT,
        help="Optional '<benchmark_id>:<window_index>' trace export.",
    )
    parser.add_argument(
        "--ablation-mode",
        type=str,
        choices=("pure", "meu"),
        default="pure",
        help="Coordinator mode for primary causal ablations.",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Worker processes (capped at 4 for Mac safety)."
    )
    parser.add_argument(
        "--n-boot", type=int, default=5000, help="Bootstrap resamples for paired 95%% CIs."
    )
    args = parser.parse_args()

    suites = [s.strip().upper() for s in args.suites.split(",") if s.strip()]
    run_benchmark(
        output_dir=args.output_dir,
        dbn_checkpoint=args.dbn_checkpoint,
        dbn_meta=args.dbn_meta,
        policy_checkpoint=args.policy_checkpoint,
        policy_meta=args.policy_meta,
        suites=suites,
        n_seeds_3x3=args.n_seeds_3x3,
        n_seeds_hd=args.n_seeds_hd,
        n_seeds_4x4=args.n_seeds_4x4,
        n_seeds_ped=args.n_seeds_ped,
        max_time_s=args.max_time_s,
        realworld_trace=args.realworld_trace,
        ablation_default_mode=args.ablation_mode,
        max_workers=args.workers,
        n_boot=args.n_boot,
        verbose=True,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "ALL_9_ARMS",
    "DBN_CKPT_REL",
    "DBN_META_REL",
    "MAIN_6_ARMS",
    "PAIRED_METRICS_SPEC",
    "POL_CKPT_REL",
    "POL_META_REL",
    "PREREGISTERED_TRACE_ARMS",
    "PREREGISTERED_TRACE_SCENARIO",
    "PREREGISTERED_TRACE_SEED",
    "REALWORLD_4_ARMS",
    "REALWORLD_BENCHMARK_IDS",
    "REALWORLD_TRACE_DEFAULT",
    "SUITE_A_SCENARIOS",
    "SUITE_B_SEEDS",
    "SUITE_B_TOPOLOGY",
    "SUITE_D_6_ARMS",
    "SUITE_D_PAIRED_METRICS_SPEC",
    "SUITE_D_SEEDS",
    "SUITE_D_TOPOLOGY",
    "SuiteAScenarioSpec",
    "SuiteDScenarioSpec",
    "V22_DBN_CKPT_REL",
    "V22_DBN_META_REL",
    "V22_DBN_SNAPSHOT_ARMS",
    "V22_MAIN_6_ARMS",
    "V22_POL_CKPT_REL",
    "V22_POL_META_REL",
    "V22_PREREGISTERED_SUITE_A_TRACES",
    "V22_PREREGISTERED_SUITE_C_TRACE_ARMS",
    "V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK",
    "V22_PREREGISTERED_SUITE_C_TRACE_WINDOW",
    "V22_PREREGISTERED_SUITE_D_TRACE_ARMS",
    "V22_REALWORLD_5_ARMS",
    "V22_SUITE_A_10_ARMS",
    "V22_SUITE_A_SCENARIOS",
    "V22_SUITE_D_8_ARMS",
    "V22_SUITE_D_SPEC",
    "aggregate_collision_root_causes",
    "aggregate_suite_d_metrics",
    "assert_episode_metrics_finite",
    "assert_ped_cohort_parity",
    "build_arm_controller",
    "build_suite_a_scenarios",
    "build_suite_d_controller",
    "check_calibration_gates",
    "check_pedestrian_root_gates",
    "compute_paired_stats_block",
    "diagnose_collisions",
    "export_bound_trace",
    "export_phase2_results_and_figure",
    "infer_meta_path",
    "load_meu_config_from_meta",
    "main",
    "mean_t_ci95",
    "parse_realworld_trace_spec",
    "profile_network_geometry",
    "record_zero_shot_dbn_episode",
    "render_markdown_report",
    "run_benchmark",
    "run_stage5_benchmark",
    "run_suite_b_zero_shot_calibration",
    "sanitize_episode_metrics",
    "validate_zero_shot_test_spec",
]
