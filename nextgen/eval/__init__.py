"""Stage 5 zero-shot evaluation benchmarks and paired statistical testing toolkit."""

from __future__ import annotations

import importlib
from typing import Any

from nextgen.eval.statistics import (
    aggregate_episode_metrics,
    assert_arm_cohort_parity,
    cliffs_delta,
    compare_reference_against_arms,
    holm_bonferroni,
    holm_bonferroni_dict,
    paired_bootstrap_ci,
    paired_comparison,
    paired_wilcoxon,
    verify_arm_cohort_parity,
)

_BENCHMARK_EXPORTS = frozenset(
    {
        "ALL_9_ARMS",
        "DBN_CKPT_REL",
        "DBN_META_REL",
        "MAIN_6_ARMS",
        "POL_CKPT_REL",
        "POL_META_REL",
        "PREREGISTERED_TRACE_ARMS",
        "PREREGISTERED_TRACE_SCENARIO",
        "PREREGISTERED_TRACE_SEED",
        "REALWORLD_4_ARMS",
        "REALWORLD_BENCHMARK_IDS",
        "SUITE_A_SCENARIOS",
        "SUITE_B_SEEDS",
        "SUITE_B_TOPOLOGY",
        "SuiteAScenarioSpec",
        "build_arm_controller",
        "render_markdown_report",
        "run_stage5_benchmark",
        "run_suite_b_zero_shot_calibration",
        "validate_zero_shot_test_spec",
    }
)

__all__ = [
    "ALL_9_ARMS",
    "DBN_CKPT_REL",
    "DBN_META_REL",
    "MAIN_6_ARMS",
    "POL_CKPT_REL",
    "POL_META_REL",
    "PREREGISTERED_TRACE_ARMS",
    "PREREGISTERED_TRACE_SCENARIO",
    "PREREGISTERED_TRACE_SEED",
    "REALWORLD_4_ARMS",
    "REALWORLD_BENCHMARK_IDS",
    "SUITE_A_SCENARIOS",
    "SUITE_B_SEEDS",
    "SUITE_B_TOPOLOGY",
    "SuiteAScenarioSpec",
    "aggregate_episode_metrics",
    "assert_arm_cohort_parity",
    "build_arm_controller",
    "cliffs_delta",
    "compare_reference_against_arms",
    "holm_bonferroni",
    "holm_bonferroni_dict",
    "paired_bootstrap_ci",
    "paired_comparison",
    "paired_wilcoxon",
    "render_markdown_report",
    "run_stage5_benchmark",
    "run_suite_b_zero_shot_calibration",
    "validate_zero_shot_test_spec",
    "verify_arm_cohort_parity",
]


def __getattr__(name: str) -> Any:
    if name in _BENCHMARK_EXPORTS:
        mod = importlib.import_module("nextgen.eval.benchmark")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
