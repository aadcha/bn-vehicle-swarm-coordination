"""Comprehensive unit tests & end-to-end artifact verification for Stage 5 evaluation suite."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from nextgen.data.dataset import file_sha256
from nextgen.data.splits import TRAIN_TOPOLOGIES, VAL_TOPOLOGIES
from nextgen.eval import (
    ALL_9_ARMS,
    MAIN_6_ARMS,
    PREREGISTERED_TRACE_ARMS,
    PREREGISTERED_TRACE_SCENARIO,
    PREREGISTERED_TRACE_SEED,
    REALWORLD_4_ARMS,
    REALWORLD_BENCHMARK_IDS,
    SUITE_A_SCENARIOS,
    SUITE_B_SEEDS,
    SUITE_B_TOPOLOGY,
    aggregate_episode_metrics,
    assert_arm_cohort_parity,
    cliffs_delta,
    compare_reference_against_arms,
    holm_bonferroni,
    holm_bonferroni_dict,
    paired_bootstrap_ci,
    paired_comparison,
    paired_wilcoxon,
    validate_zero_shot_test_spec,
    verify_arm_cohort_parity,
)
from nextgen.eval.benchmark import (
    SUITE_D_6_ARMS,
    SUITE_D_SEEDS,
    SUITE_D_TOPOLOGY,
    V21_SUITE_A_SCENARIOS,
    V22_DBN_SNAPSHOT_ARMS,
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
    _assert_episode_metrics_finite,
    _assert_portable_text,
    _to_portable_relpath,
    aggregate_suite_d_metrics,
    assert_ped_cohort_parity,
    build_arm_controller,
    build_suite_a_scenarios,
    build_suite_d_controller,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.policy import DBNWeavingPolicy, MEUConfig, resolve_artifact_path

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE5_RESULTS_REL = "outputs/nextgen/eval/stage5_benchmark_results.json"
STAGE5_MD_REL = "outputs/nextgen/eval/STAGE5_RESULTS.md"
V21_RESULTS_REL = "outputs/nextgen/eval_v21/v21_benchmark_results.json"
V21_MD_REL = "outputs/nextgen/eval_v21/V21_RESULTS.md"
V21_DBN_SHA256 = "0b76ee07e3291790bc644504780c0cb2344a209603e3ee17a1d266286d5dcfb0"
V21_POL_SHA256 = "eb4599b837d38480d05b05eab13dbd76cdb9e9556671feea414d6c85abc9b09b"
V22_RESULTS_REL = "outputs/nextgen/eval_v22/v22_benchmark_results.json"
V22_MD_REL = "outputs/nextgen/eval_v22/V22_RESULTS.md"
V22_DBN_SHA256 = "15e85acb0f341badd8b04ab4a15f5fb2121808bb1418b1f0b84132391f275257"
V22_POL_SHA256 = "f420d1329a5a01a4074ab6fd48a3f1128839418982c3f9eec5d044cfe6ad3ceb"


# =============================================================================
# 1. Clean Isolation: Zero Legacy `swarm/` Imports
# =============================================================================


def test_eval_package_has_zero_legacy_swarm_imports() -> None:
    eval_dir = REPO_ROOT / "nextgen" / "eval"
    py_files = sorted(eval_dir.glob("*.py"))
    assert len(py_files) >= 3
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("swarm"), f"{py_file.name} imports legacy {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("swarm"), f"{py_file.name} imports from legacy {mod}"


# =============================================================================
# 2. Paired Bootstrap CI, Wilcoxon Signed-Rank, Holm-Bonferroni, Cliff's Delta
# =============================================================================


def test_paired_bootstrap_ci_determinism_and_coverage() -> None:
    x = [1.5, 1.8, 1.4, 2.0, 1.6, 1.9, 1.7, 1.5, 1.8, 1.6]
    y = [35.0, 40.2, 33.8, 42.1, 37.5, 39.0, 36.4, 34.2, 41.0, 38.0]

    r1 = paired_bootstrap_ci(x, y, n_boot=5000, alpha=0.05, seed=42, stat="mean")
    r2 = paired_bootstrap_ci(x, y, n_boot=5000, alpha=0.05, seed=42, stat="mean")
    assert r1 == r2, "Seeded paired bootstrap CI must be bit-for-bit deterministic."

    true_delta = float(np.mean(np.array(x) - np.array(y)))
    assert r1["point"] == pytest.approx(true_delta, abs=1e-12)
    assert r1["ci_low"] < r1["point"] < r1["ci_high"] < 0.0

    # Constant paired difference collapses CI tightly to point estimate
    r_const = paired_bootstrap_ci([2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 5.0, 7.0], n_boot=1000, seed=7)
    assert r_const["point"] == pytest.approx(1.0)
    assert r_const["ci_low"] == pytest.approx(1.0)
    assert r_const["ci_high"] == pytest.approx(1.0)

    # Median statistic supported
    r_med = paired_bootstrap_ci(x, y, n_boot=2000, seed=42, stat="median")
    assert r_med["ci_low"] <= r_med["point"] <= r_med["ci_high"] < 0.0

    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, float("nan")], [1.0, 2.0])


def test_paired_wilcoxon_exact_and_edge_cases() -> None:
    x = [1.2, 1.5, 1.8, 1.3, 1.9, 1.4, 1.7, 1.6, 1.1, 2.0]
    y = [30.0, 35.2, 28.9, 31.4, 38.1, 29.7, 33.5, 34.8, 27.6, 36.2]

    res = paired_wilcoxon(x, y)
    ref = stats.wilcoxon(np.array(x) - np.array(y), alternative="two-sided", method="exact")
    assert res["method"] == "exact"
    assert res["statistic"] == pytest.approx(float(ref.statistic), abs=1e-12)
    assert res["p_value"] == pytest.approx(float(ref.pvalue), abs=1e-12)
    assert res["p_value"] < 0.005

    # All-zero differences must return p=1.0 cleanly without raising
    res_zero = paired_wilcoxon([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    assert res_zero["p_value"] == 1.0
    assert res_zero["n_nonzero"] == 0
    assert res_zero["method"] == "all_zero"

    # Ties handled cleanly without raising or NaN
    res_ties = paired_wilcoxon([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 4.0, 4.0, 4.0])
    assert 0.0 <= res_ties["p_value"] <= 1.0
    assert res_ties["method"] == "approx"


def test_holm_bonferroni_exact_step_down() -> None:
    # Analytical check: sorted [0.005, 0.01, 0.03, 0.04] -> scaled [0.02, 0.03, 0.06, 0.04] -> step-down [0.02, 0.03, 0.06, 0.06]
    raw = [0.01, 0.04, 0.03, 0.005]
    adj = holm_bonferroni(raw)
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)

    # Caps cleanly at 1.0
    adj_cap = holm_bonferroni([0.4, 0.6, 0.8])
    assert adj_cap == pytest.approx([1.0, 1.0, 1.0], abs=1e-12)

    # Dict wrapper preserves keys
    pmap = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}
    amap = holm_bonferroni_dict(pmap)
    assert amap["d"] == pytest.approx(0.02)
    assert amap["a"] == pytest.approx(0.03)
    assert amap["c"] == pytest.approx(0.06)
    assert amap["b"] == pytest.approx(0.06)

    with pytest.raises(ValueError):
        holm_bonferroni([-0.01, 0.5])
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, 1.2])


def test_cliffs_delta_and_compare_reference_against_arms() -> None:
    d_neg, mag_neg = cliffs_delta([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
    assert d_neg == pytest.approx(-1.0)
    assert mag_neg == "large"

    d_zero, mag_zero = cliffs_delta([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert d_zero == pytest.approx(0.0)
    assert mag_zero == "negligible"

    comp = paired_comparison([1.0, 2.0, 1.5, 1.8, 1.2, 1.6], [20.0, 25.0, 22.0, 24.0, 19.0, 21.0], n_boot=1000)
    assert comp["n_a_better"] == 6
    assert comp["n_b_better"] == 0
    assert comp["cliffs_delta"] == pytest.approx(-1.0)

    arm_series = {
        "neural_dbn_meu": [1.5, 1.7, 1.6, 1.4, 1.8, 1.5, 1.9, 1.6, 1.7, 1.5],
        "baseline_a": [30.0, 32.0, 31.0, 29.0, 34.0, 33.0, 35.0, 31.5, 32.5, 30.5],
        "baseline_b": [1.5, 1.7, 1.6, 1.4, 1.8, 1.5, 1.9, 1.6, 1.7, 1.5],
    }
    family = compare_reference_against_arms("neural_dbn_meu", arm_series, lower_is_better=True, n_boot=1000)
    assert set(family.keys()) == {"baseline_a", "baseline_b"}
    assert family["baseline_a"]["significant_holm_05"] is True
    assert family["baseline_a"]["p_value_holm"] >= family["baseline_a"]["p_value_raw"]
    assert family["baseline_b"]["p_value_raw"] == 1.0
    assert family["baseline_b"]["p_value_holm"] == 1.0
    assert family["baseline_b"]["significant_holm_05"] is False


def test_exact_wilcoxon_n30_and_n10_preserves_full_precision_no_zero_truncation() -> None:
    """Guard S1: exact discrete Wilcoxon p-values at n=30 (2*2^-30) must never truncate to 0.0."""
    n30_ref = [float(i) * 0.1 for i in range(1, 31)]
    n30_arms = {
        "neural_dbn_meu": n30_ref,
        **{f"comp_{k}": [v + 10.0 + k + 0.07 * idx for idx, v in enumerate(n30_ref)] for k in range(5)},
    }
    fam30 = compare_reference_against_arms("neural_dbn_meu", n30_arms, lower_is_better=True, n_boot=500)
    expected_raw = 2.0 * (2.0 ** -30)
    expected_holm = 5.0 * expected_raw
    for comp in fam30.values():
        assert comp["wilcoxon_method"] == "exact"
        assert comp["p_value_raw"] > 0.0
        assert comp["p_value_raw"] == pytest.approx(expected_raw, rel=1e-12)
        assert comp["p_value_holm"] > 0.0
        assert comp["p_value_holm"] == pytest.approx(expected_holm, rel=1e-12)

    # Also verify exact n=10 Holm scaling (8 * 2 * 2^-10 == 0.015625 exactly, zero 8th-decimal drift)
    n10_ref = [float(i) * 0.1 for i in range(1, 11)]
    n10_arms = {
        "neural_dbn_meu": n10_ref,
        **{f"comp_{k}": [v + 20.0 + k + 0.13 * idx for idx, v in enumerate(n10_ref)] for k in range(8)},
    }
    fam10 = compare_reference_against_arms("neural_dbn_meu", n10_arms, lower_is_better=True, n_boot=500)
    for comp in fam10.values():
        assert comp["wilcoxon_method"] == "exact"
        assert comp["p_value_raw"] == pytest.approx(2.0 * (2.0 ** -10), rel=1e-12)
        assert comp["p_value_holm"] == pytest.approx(8.0 * 2.0 * (2.0 ** -10), rel=1e-12)


# =============================================================================
# 3. Episode Aggregation & Cohort SHA-256 Parity Mismatch Detection
# =============================================================================


def test_aggregate_episode_metrics_all_cohort_fields() -> None:
    eps = [
        {
            "n_total": 70,
            "n_completed": 70,
            "collision_pairs": 0,
            "collision_events": 0,
            "min_obb_clearance_m": 0.65,
            "mean_delay_all_s": 1.50,
            "p95_delay_all_s": 4.00,
            "mean_depart_delay_s": 0.0,
            "completion_rate": 1.0,
            "throughput_veh_per_hr": 1700.0,
            "nonstop_rate": 1.0,
            "mean_upstream_mod_dist_m": 60.0,
            "max_v_violation_mps": 0.0,
            "max_a_violation_mps2": 1e-15,
            "max_jerk_violation_mps3": 1e-12,
            "max_friction_violation_mps2": 0.0,
            "nan_detected": False,
            "teleport_count": 0,
        },
        {
            "n_total": 80,
            "n_completed": 76,
            "collision_pairs": 2,
            "collision_events": 14,
            "min_obb_clearance_m": -0.45,
            "mean_delay_all_s": 3.50,
            "p95_delay_all_s": 8.00,
            "mean_depart_delay_s": 0.2,
            "completion_rate": 0.95,
            "throughput_veh_per_hr": 1500.0,
            "nonstop_rate": 0.90,
            "mean_upstream_mod_dist_m": 50.0,
            "max_v_violation_mps": 0.0,
            "max_a_violation_mps2": 2e-15,
            "max_jerk_violation_mps3": 2e-12,
            "max_friction_violation_mps2": 0.0,
            "nan_detected": False,
            "teleport_count": 0,
        },
    ]
    agg = aggregate_episode_metrics(eps)
    required_keys = {
        "n_episodes",
        "total_vehicles",
        "total_collision_pairs",
        "mean_collisions_per_ep",
        "zero_collision_episodes",
        "min_obb_clearance_m",
        "mean_delay_s",
        "median_delay_s",
        "p95_delay_s",
        "completion_rate",
        "throughput_veh_per_hr",
        "nonstop_rate",
        "mean_upstream_mod_dist_m",
        "max_kinematic_violation",
    }
    assert required_keys.issubset(agg.keys())
    assert agg["n_episodes"] == 2
    assert agg["total_vehicles"] == 150
    assert agg["total_collision_pairs"] == 2
    assert agg["mean_collisions_per_ep"] == pytest.approx(1.0)
    assert agg["zero_collision_episodes"] == 1
    assert agg["min_obb_clearance_m"] == pytest.approx(-0.45)
    assert agg["mean_delay_s"] == pytest.approx(2.5)
    assert agg["median_delay_s"] == pytest.approx(2.5)
    assert agg["p95_delay_s"] == pytest.approx(6.0)
    assert agg["completion_rate"] == pytest.approx(0.975)
    assert agg["throughput_veh_per_hr"] == pytest.approx(1600.0)
    assert agg["nonstop_rate"] == pytest.approx(0.95)
    assert agg["mean_upstream_mod_dist_m"] == pytest.approx(55.0)
    assert agg["max_kinematic_violation"] == pytest.approx(2e-12)


def test_cohort_sha256_parity_detection_and_missing_seed_guard() -> None:
    sha_0 = "a" * 64
    sha_1 = "b" * 64
    sha_bad = "c" * 64

    good_arms = {
        "neural_dbn_meu": [
            {"episode_key": "s:seed=5000", "cohort_sha256": sha_0},
            {"episode_key": "s:seed=5001", "cohort_sha256": sha_1},
        ],
        "signal_matched_fixed": [
            {"episode_key": "s:seed=5000", "cohort_sha256": sha_0},
            {"episode_key": "s:seed=5001", "cohort_sha256": sha_1},
        ],
    }
    sha_map = assert_arm_cohort_parity(good_arms, expected_keys=["s:seed=5000", "s:seed=5001"])
    assert sha_map == {"s:seed=5000": sha_0, "s:seed=5001": sha_1}

    # Tampered SHA-256 on one arm MUST be detected and raise ValueError
    mismatch_arms = {
        "neural_dbn_meu": good_arms["neural_dbn_meu"],
        "signal_matched_fixed": [
            {"episode_key": "s:seed=5000", "cohort_sha256": sha_0},
            {"episode_key": "s:seed=5001", "cohort_sha256": sha_bad},
        ],
    }
    ok, errs, _ = verify_arm_cohort_parity(mismatch_arms)
    assert not ok
    assert any("SHA-256 mismatch" in e for e in errs)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        assert_arm_cohort_parity(mismatch_arms)

    # Dropped pre-registered seed MUST be detected
    dropped_arms = {
        "neural_dbn_meu": [good_arms["neural_dbn_meu"][0]],
        "signal_matched_fixed": [good_arms["signal_matched_fixed"][0]],
    }
    with pytest.raises(ValueError, match="missing pre-registered"):
        assert_arm_cohort_parity(dropped_arms, expected_keys=["s:seed=5000", "s:seed=5001"])


def test_zero_shot_split_guard_rejects_train_and_val() -> None:
    # Valid ZERO_SHOT_TEST topologies & seeds pass
    assert validate_zero_shot_test_spec("unseen_grid3x3_asym", 5000).split == "zero_shot_test"
    assert validate_zero_shot_test_spec("unseen_grid4x4_city", 6005).split == "zero_shot_test"

    # Train/Val topologies and seeds strictly rejected
    for spec in TRAIN_TOPOLOGIES + VAL_TOPOLOGIES:
        with pytest.raises(ValueError):
            validate_zero_shot_test_spec(spec.name, spec.seed_min)
    with pytest.raises(ValueError):
        validate_zero_shot_test_spec("unseen_grid3x3_asym", 1000)
    with pytest.raises(ValueError):
        validate_zero_shot_test_spec("unseen_grid4x4_city", 5000)


# =============================================================================
# 4. End-to-End Stage 5 Benchmark Artifact Verification
# =============================================================================


def test_stage5_benchmark_artifacts_parity_completeness_and_trace_hashes() -> None:
    """Verify `stage5_benchmark_results.json`, `STAGE5_RESULTS.md`, cohort parity, and trace SHA-256s."""
    json_p = resolve_artifact_path(STAGE5_RESULTS_REL)
    md_p = resolve_artifact_path(STAGE5_MD_REL)
    assert json_p.exists(), f"Missing Stage 5 benchmark JSON: {json_p}"
    assert md_p.exists(), f"Missing Stage 5 Markdown report: {md_p}"
    assert len(md_p.read_text(encoding="utf-8")) > 500

    raw_text = json_p.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    # Re-serialize with allow_nan=False to verify strict RFC 8259 compliance
    json.dumps(data, allow_nan=False)

    assert data["splits_disjoint_verified"] is True
    assert data["models"]["dbn_checkpoint_sha256"] == "be89a364c53e6a0c661dd74c0c75c52cdf99898c2d109a11a0058867a051c87d"
    assert data["models"]["policy_checkpoint_sha256"] == "6cee7a8cee1b4261a042555f69711a27fbcc950dd0043b50a0e858737f99bdc5"

    # --- Suite A Verification ---
    suite_a = data["suite_a"]
    scenarios = suite_a["scenarios"]
    for sc in SUITE_A_SCENARIOS:
        assert sc.scenario_id in scenarios, f"Missing Suite A scenario {sc.scenario_id}"
        sc_data = scenarios[sc.scenario_id]
        assert sc_data["split"] == "zero_shot_test"
        assert sc_data["cohort_parity_verified"] is True
        assert sc_data["seeds"] == list(sc.seeds)
        assert sc_data["arms"] == list(sc.arms)

        exp_keys = [f"{sc.scenario_id}:seed={s}" for s in sc.seeds]
        assert_arm_cohort_parity(sc_data["episodes_by_arm"], expected_keys=exp_keys)

        # Verify zero NaNs, zero teleports, strict kinematic feasibility across every arm
        for arm in sc.arms:
            agg = sc_data["summary_by_arm"][arm]
            assert agg["n_episodes"] == len(sc.seeds)
            assert agg["any_nan"] is False
            assert agg["total_teleports"] == 0
            assert agg["max_kinematic_violation"] <= 1e-4

        # Verify paired stats exist for all non-reference arms with valid Holm p-values
        p_delay = sc_data["paired_stats_vs_neural_dbn_meu"]["mean_delay_all_s"]
        expected_comparators = {a for a in sc.arms if a != "neural_dbn_meu"}
        assert set(p_delay.keys()) == expected_comparators
        for comp in p_delay.values():
            assert 0.0 <= comp["p_value_raw"] <= comp["p_value_holm"] <= 1.0
            assert comp["ci95_mean_delta"][0] <= comp["ci95_mean_delta"][1]

    # --- Pre-Registered Traces Verification (Bit-for-Bit SHA-256 Binding) ---
    traces = data["traces"]
    assert set(traces.keys()) == set(PREREGISTERED_TRACE_ARMS)
    trace_cohorts: set[str] = set()
    traces_dir = json_p.parent / "traces"
    for arm in PREREGISTERED_TRACE_ARMS:
        tmeta = traces[arm]
        assert tmeta["scenario_id"] == PREREGISTERED_TRACE_SCENARIO
        assert tmeta["seed"] == PREREGISTERED_TRACE_SEED
        tpath = traces_dir / tmeta["file_name"]
        assert tpath.exists(), f"Missing pre-registered trace file: {tpath}"
        assert file_sha256(tpath) == tmeta["file_sha256"]

        # Recompute canonical trace_sha256 & frames_sha256 from trace JSON directly
        t_obj = json.loads(tpath.read_text(encoding="utf-8"))
        assert t_obj["trace_sha256"] == tmeta["trace_sha256"]
        assert t_obj["frames_sha256"] == tmeta["frames_sha256"]
        frames_bytes = json.dumps(t_obj["frames"], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        assert hashlib.sha256(frames_bytes).hexdigest() == tmeta["frames_sha256"]
        bundle = {k: v for k, v in t_obj.items() if k not in ("frames_sha256", "trace_sha256")}
        bundle_bytes = json.dumps(bundle, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
        assert hashlib.sha256(bundle_bytes).hexdigest() == tmeta["trace_sha256"]
        trace_cohorts.add(t_obj["cohort_sha256"])

    assert len(trace_cohorts) == 1, "Pre-registered seed=5000 traces must share identical cohort_sha256!"

    # --- Suite B Verification (Zero-Shot DBN Calibration I-D3) ---
    suite_b = data["suite_b"]
    assert suite_b["topology_name"] == SUITE_B_TOPOLOGY
    assert suite_b["seeds"] == list(SUITE_B_SEEDS)
    expected_b_arms = {
        "neural_dbn_full",
        "neural_dbn_empty_edges",
        "neural_dbn_shuffled_parents",
        "unlearned_prior_dbn",
        "neural_dbn_uniform_cpd",
    }
    assert set(suite_b["behavioral_rollout_arms"].keys()) == expected_b_arms
    assert all(suite_b["behavioral_id3_gates"].values()), (
        f"Suite B zero-shot I-D3 gates failed: {suite_b['behavioral_id3_gates']}"
    )

    # --- Suite C Verification (Real-World Municipal Flows I-R3) ---
    suite_c = data["suite_c"]
    bmarks = suite_c["benchmarks"]
    assert set(bmarks.keys()) == set(REALWORLD_BENCHMARK_IDS)
    for bid in REALWORLD_BENCHMARK_IDS:
        b = bmarks[bid]
        assert b["windows_disjoint_verified"] is True
        assert b["cohort_parity_verified"] is True
        assert len(b["windows_metadata"]) == 5
        win_shas = [w["cohort_sha256"] for w in b["windows_metadata"]]
        assert len(set(win_shas)) == 5, f"I-R3 violation: duplicate window SHA-256 in {bid}"
        assert len(b["provenance"]["verified_file_sha256"]) >= 2

        exp_keys_c = [f"{bid}:W{i}" for i in range(5)]
        assert_arm_cohort_parity(b["episodes_by_arm"], expected_keys=exp_keys_c)

        for arm in REALWORLD_4_ARMS:
            agg_c = b["summary_by_arm"][arm]
            assert agg_c["n_episodes"] == 5
            assert agg_c["any_nan"] is False
            assert agg_c["total_teleports"] == 0
            # Strict hard physical bounds (velocity, acceleration, combined tire friction) on EVERY window
            for ep in b["episodes_by_arm"][arm]:
                assert ep["max_v_violation_mps"] <= 1e-5
                assert ep["max_a_violation_mps2"] <= 1e-5
                assert ep["max_friction_violation_mps2"] <= 1e-5
            if arm != "neural_dbn_meu":
                assert agg_c["max_kinematic_violation"] <= 1e-4

        # Signal baselines must preserve 0 collisions across all 5 disjoint municipal windows
        for sig_arm in ("signal_matched_maxpressure", "signal_matched_fixed", "signal_human_realistic"):
            assert b["summary_by_arm"][sig_arm]["total_collision_pairs"] == 0, (
                f"Signal baseline {sig_arm} collided on {bid}!"
            )


# =============================================================================
# 5. V2.1 Suite D Unit Tests & End-to-End V2.1 Benchmark Artifact Verification
# =============================================================================


def test_v21_suite_a_builder_and_suite_d_ped_parity_and_aggregation() -> None:
    scenarios = build_suite_a_scenarios(n_seeds_3x3=10, n_seeds_hd=10, n_seeds_4x4=10, max_time_s=420.0)
    assert scenarios == V21_SUITE_A_SCENARIOS
    assert [len(sc.seeds) for sc in scenarios] == [10, 10, 10]
    assert all(sc.max_time_s == 420.0 for sc in scenarios)
    assert scenarios[0].seeds == tuple(range(5000, 5010))
    assert scenarios[1].seeds == tuple(range(5010, 5020))
    assert scenarios[2].seeds == tuple(range(6000, 6010))
    for sc in scenarios:
        for s in sc.seeds:
            assert validate_zero_shot_test_spec(sc.topology_name, s).split == "zero_shot_test"

    psha_0 = "1" * 64
    psha_1 = "2" * 64
    good_ped = {
        "neural_dbn_meu": [
            {"episode_key": "d:seed=5000", "ped_cohort_sha256": psha_0},
            {"episode_key": "d:seed=5001", "ped_cohort_sha256": psha_1},
        ],
        "signal_matched_fixed_ped": [
            {"episode_key": "d:seed=5000", "ped_cohort_sha256": psha_0},
            {"episode_key": "d:seed=5001", "ped_cohort_sha256": psha_1},
        ],
    }
    pmap = assert_ped_cohort_parity(good_ped, expected_keys=["d:seed=5000", "d:seed=5001"])
    assert pmap == {"d:seed=5000": psha_0, "d:seed=5001": psha_1}

    bad_ped = {
        "neural_dbn_meu": good_ped["neural_dbn_meu"],
        "signal_matched_fixed_ped": [
            {"episode_key": "d:seed=5000", "ped_cohort_sha256": psha_0},
            {"episode_key": "d:seed=5001", "ped_cohort_sha256": "9" * 64},
        ],
    }
    with pytest.raises(ValueError, match="Pedestrian cohort SHA-256 mismatch"):
        assert_ped_cohort_parity(bad_ped, expected_keys=["d:seed=5000", "d:seed=5001"])

    d_eps = [
        {
            "n_total": 52,
            "n_completed": 52,
            "collision_pairs": 0,
            "collision_events": 0,
            "min_obb_clearance_m": 0.72,
            "mean_delay_all_s": 3.5,
            "p95_delay_all_s": 10.0,
            "mean_depart_delay_s": 0.0,
            "completion_rate": 1.0,
            "throughput_veh_per_hr": 1500.0,
            "nonstop_rate": 0.90,
            "mean_upstream_mod_dist_m": 62.0,
            "max_kinematic_violation": 1.8e-12,
            "nan_detected": False,
            "teleport_count": 0,
            "ped_total": 100,
            "ped_completed": 100,
            "ped_completion_rate": 1.0,
            "ped_mean_wait_s": 0.55,
            "ped_p95_wait_s": 1.10,
            "ped_mean_crossing_delay_s": 0.60,
            "ped_collision_pairs": 0,
            "ped_collision_events": 0,
            "min_ped_clearance_m": 0.65,
        },
        {
            "n_total": 58,
            "n_completed": 58,
            "collision_pairs": 1,
            "collision_events": 4,
            "min_obb_clearance_m": -0.35,
            "mean_delay_all_s": 4.5,
            "p95_delay_all_s": 12.0,
            "mean_depart_delay_s": 0.1,
            "completion_rate": 1.0,
            "throughput_veh_per_hr": 1450.0,
            "nonstop_rate": 0.86,
            "mean_upstream_mod_dist_m": 60.0,
            "max_kinematic_violation": 1.8e-12,
            "nan_detected": False,
            "teleport_count": 0,
            "ped_total": 104,
            "ped_completed": 104,
            "ped_completion_rate": 1.0,
            "ped_mean_wait_s": 0.65,
            "ped_p95_wait_s": 1.30,
            "ped_mean_crossing_delay_s": 0.70,
            "ped_collision_pairs": 2,
            "ped_collision_events": 8,
            "min_ped_clearance_m": -0.40,
        },
    ]
    d_agg = aggregate_suite_d_metrics(d_eps)
    assert d_agg["total_pedestrians"] == 204
    assert d_agg["total_ped_collision_pairs"] == 2
    assert d_agg["total_combined_collision_pairs"] == 3
    assert d_agg["zero_ped_collision_episodes"] == 1
    assert d_agg["zero_any_collision_episodes"] == 1
    assert d_agg["min_ped_clearance_m"] == pytest.approx(-0.40)
    assert d_agg["ped_mean_wait_s"] == pytest.approx(0.60)
    assert d_agg["ped_p95_wait_s"] == pytest.approx(1.20)


def _verify_trace_file_sha256(traces_dir: Path, tmeta: dict) -> dict:
    tpath = traces_dir / tmeta["file_name"]
    assert tpath.exists(), f"Missing pre-registered trace file: {tpath}"
    assert file_sha256(tpath) == tmeta["file_sha256"]
    t_obj = json.loads(tpath.read_text(encoding="utf-8"))
    assert t_obj["trace_sha256"] == tmeta["trace_sha256"]
    assert t_obj["frames_sha256"] == tmeta["frames_sha256"]
    frames_bytes = json.dumps(t_obj["frames"], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(frames_bytes).hexdigest() == tmeta["frames_sha256"]
    bundle = {k: v for k, v in t_obj.items() if k not in ("frames_sha256", "trace_sha256")}
    bundle_bytes = json.dumps(bundle, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(bundle_bytes).hexdigest() == tmeta["trace_sha256"]
    return t_obj


def test_v21_benchmark_artifacts_parity_completeness_and_trace_hashes() -> None:
    """Verify full V2.1 `v21_benchmark_results.json`, `V21_RESULTS.md`, Suite D, and all 6 trace SHA-256s."""
    json_p = resolve_artifact_path(V21_RESULTS_REL)
    md_p = resolve_artifact_path(V21_MD_REL)
    assert json_p.exists(), f"Missing V2.1 benchmark JSON: {json_p}"
    assert md_p.exists(), f"Missing V2.1 Markdown report: {md_p}"
    md_text = md_p.read_text(encoding="utf-8")
    assert len(md_text) > 1000
    assert "v2.0 (Stage 3/4) vs v2.1 Side-by-Side Comparison" in md_text

    data = json.loads(json_p.read_text(encoding="utf-8"))
    json.dumps(data, allow_nan=False)

    assert data["benchmark_version"] == "v21_zero_shot_v1"
    assert data["splits_disjoint_verified"] is True
    assert data["execution_config"]["unified_max_time_s"] == pytest.approx(420.0)
    assert data["models"]["dbn_checkpoint_sha256"] == V21_DBN_SHA256
    assert data["models"]["policy_checkpoint_sha256"] == V21_POL_SHA256

    # --- Suite A Verification (Full n=10 on ALL 3 Topologies, max_time_s=420.0) ---
    suite_a = data["suite_a"]
    scenarios = suite_a["scenarios"]
    for sc in V21_SUITE_A_SCENARIOS:
        assert sc.scenario_id in scenarios, f"Missing V2.1 Suite A scenario {sc.scenario_id}"
        sc_data = scenarios[sc.scenario_id]
        assert sc_data["split"] == "zero_shot_test"
        assert sc_data["cohort_parity_verified"] is True
        assert sc_data["seeds"] == list(sc.seeds)
        assert sc_data["arms"] == list(sc.arms)
        assert sc_data["max_time_s"] == pytest.approx(420.0)

        exp_keys = [f"{sc.scenario_id}:seed={s}" for s in sc.seeds]
        assert_arm_cohort_parity(sc_data["episodes_by_arm"], expected_keys=exp_keys)

        for arm in sc.arms:
            agg = sc_data["summary_by_arm"][arm]
            assert agg["n_episodes"] == 10
            assert agg["any_nan"] is False
            assert agg["total_teleports"] == 0
            for ep in sc_data["episodes_by_arm"][arm]:
                assert ep["max_v_violation_mps"] <= 1e-5
                assert ep["max_a_violation_mps2"] <= 1e-5
                assert ep["max_friction_violation_mps2"] <= 1e-5
            if arm != "ablation_shuffled_parents":
                assert agg["max_kinematic_violation"] <= 1e-4

        p_delay = sc_data["paired_stats_vs_neural_dbn_meu"]["mean_delay_all_s"]
        assert set(p_delay.keys()) == {a for a in sc.arms if a != "neural_dbn_meu"}
        for comp in p_delay.values():
            assert 0.0 <= comp["p_value_raw"] <= comp["p_value_holm"] <= 1.0
            assert comp["ci95_mean_delta"][0] <= comp["ci95_mean_delta"][1]

    assert suite_a["pooled_primary_20_all_9_arms"]["n_episodes"] == 20
    assert suite_a["pooled_all_30_main_6_arms"]["n_episodes"] == 30
    assert "0.00e+00" not in md_text, "Exact finite-sample Wilcoxon p-values must never render as 0.00e+00!"
    for comp in suite_a["pooled_all_30_main_6_arms"]["paired_stats_vs_neural_dbn_meu"]["mean_delay_all_s"].values():
        assert comp["p_value_raw"] == pytest.approx(2.0 * (2.0 ** -30), rel=1e-12)
        assert comp["p_value_holm"] == pytest.approx(5.0 * 2.0 * (2.0 ** -30), rel=1e-12)

    # --- Suite B Verification (Zero-Shot DBN Calibration I-D3, incl. On-Policy Time-Bin NLL) ---
    suite_b = data["suite_b"]
    assert suite_b["topology_name"] == SUITE_B_TOPOLOGY
    assert suite_b["seeds"] == list(SUITE_B_SEEDS)
    expected_b_arms = {
        "neural_dbn_full",
        "neural_dbn_empty_edges",
        "neural_dbn_shuffled_parents",
        "unlearned_prior_dbn",
        "neural_dbn_uniform_cpd",
    }
    assert set(suite_b["behavioral_rollout_arms"].keys()) == expected_b_arms
    assert set(suite_b["on_policy_meu_arms"].keys()) == expected_b_arms
    assert all(suite_b["behavioral_id3_gates"].values()), (
        f"V2.1 Suite B behavioral I-D3 gates failed: {suite_b['behavioral_id3_gates']}"
    )
    assert all(suite_b["on_policy_id3_gates"].values()), (
        f"V2.1 Suite B on-policy I-D3 gates failed: {suite_b['on_policy_id3_gates']}"
    )
    assert suite_b["on_policy_id3_gates"]["beats_empty_edges_time_bin_nll"] is True

    # --- Suite C Verification (Real-World Municipal Flows I-R3, 4 Cities x 5 Windows) ---
    suite_c = data["suite_c"]
    bmarks = suite_c["benchmarks"]
    assert set(bmarks.keys()) == set(REALWORLD_BENCHMARK_IDS)
    for bid in REALWORLD_BENCHMARK_IDS:
        b = bmarks[bid]
        assert b["windows_disjoint_verified"] is True
        assert b["cohort_parity_verified"] is True
        assert len(b["windows_metadata"]) == 5
        assert len({w["cohort_sha256"] for w in b["windows_metadata"]}) == 5
        exp_keys_c = [f"{bid}:W{i}" for i in range(5)]
        assert_arm_cohort_parity(b["episodes_by_arm"], expected_keys=exp_keys_c)
        for arm in REALWORLD_4_ARMS:
            agg_c = b["summary_by_arm"][arm]
            assert agg_c["n_episodes"] == 5
            assert agg_c["any_nan"] is False
            assert agg_c["total_teleports"] == 0
            for ep in b["episodes_by_arm"][arm]:
                assert ep["max_v_violation_mps"] <= 1e-5
                assert ep["max_a_violation_mps2"] <= 1e-5
                assert ep["max_friction_violation_mps2"] <= 1e-5
                assert ep["max_time_s"] == pytest.approx(420.0)
            assert agg_c["max_kinematic_violation"] <= 1e-4
        for sig_arm in ("signal_matched_maxpressure", "signal_matched_fixed", "signal_human_realistic"):
            assert b["summary_by_arm"][sig_arm]["total_collision_pairs"] == 0

    # --- Suite D Verification (Phase 2 Zero-Shot Pedestrians, n=10, 6 Arms, max_time_s=420.0) ---
    suite_d = data["suite_d"]
    assert suite_d["topology_name"] == SUITE_D_TOPOLOGY
    assert suite_d["seeds"] == list(SUITE_D_SEEDS)
    assert suite_d["arms"] == list(SUITE_D_6_ARMS)
    assert suite_d["duration_s"] == pytest.approx(75.0)
    assert suite_d["max_time_s"] == pytest.approx(420.0)
    assert suite_d["cohort_parity_verified"] is True
    assert suite_d["ped_cohort_parity_verified"] is True

    exp_keys_d = [f"{suite_d['scenario_id']}:seed={s}" for s in SUITE_D_SEEDS]
    assert_arm_cohort_parity(suite_d["episodes_by_arm"], expected_keys=exp_keys_d)
    assert_ped_cohort_parity(suite_d["episodes_by_arm"], expected_keys=exp_keys_d)

    for arm in SUITE_D_6_ARMS:
        agg_d = suite_d["summary_by_arm"][arm]
        assert agg_d["n_episodes"] == 10
        assert agg_d["any_nan"] is False
        assert agg_d["total_teleports"] == 0
        assert agg_d["max_kinematic_violation"] <= 1e-4

    for sig_ped in ("signal_matched_maxpressure_ped", "signal_matched_fixed_ped", "signal_human_realistic_ped"):
        assert suite_d["summary_by_arm"][sig_ped]["total_collision_pairs"] == 0
        assert suite_d["summary_by_arm"][sig_ped]["total_ped_collision_pairs"] == 0

    for metric_k in ("mean_delay_all_s", "ped_mean_wait_s", "collision_pairs", "ped_collision_pairs"):
        block = suite_d["paired_stats_vs_neural_dbn_meu"][metric_k]
        assert set(block.keys()) == {a for a in SUITE_D_6_ARMS if a != "neural_dbn_meu"}
        for comp in block.values():
            assert 0.0 <= comp["p_value_raw"] <= comp["p_value_holm"] <= 1.0

    # Verify standalone phase2_v21_n10_results.json & fig4_phase2_pedestrian_comparison_v21.png
    arts_d = suite_d["artifacts"]
    p2_json_p = resolve_artifact_path("outputs/nextgen/eval_v21/phase2_v21_n10_results.json")
    fig4_p = resolve_artifact_path("outputs/nextgen/eval_v21/fig4_phase2_pedestrian_comparison_v21.png")
    assert p2_json_p.exists() and file_sha256(p2_json_p) == arts_d["phase2_json_sha256"]
    assert fig4_p.exists() and file_sha256(fig4_p) == arts_d["fig4_sha256"]
    assert fig4_p.stat().st_size > 20_000

    # --- All 6 Pre-Registered Raw Traces Verification (Bit-for-Bit SHA-256 Binding) ---
    traces = data["traces"]
    expected_trace_keys = set(PREREGISTERED_TRACE_ARMS) | {
        "phase2_neural_dbn_meu",
        "realworld_berlin_doerpfeldstr_W0_neural_dbn_meu",
    }
    assert set(traces.keys()) == expected_trace_keys
    traces_dir = resolve_artifact_path("outputs/nextgen/eval_v21/traces")

    p1_cohorts: set[str] = set()
    for arm in PREREGISTERED_TRACE_ARMS:
        tmeta = traces[arm]
        assert tmeta["scenario_id"] == PREREGISTERED_TRACE_SCENARIO
        assert tmeta["seed"] == PREREGISTERED_TRACE_SEED
        t_obj = _verify_trace_file_sha256(traces_dir, tmeta)
        p1_cohorts.add(t_obj["cohort_sha256"])
    assert len(p1_cohorts) == 1, "Pre-registered Phase 1 seed=5000 traces must share identical cohort_sha256!"

    p2_trace_obj = _verify_trace_file_sha256(traces_dir, traces["phase2_neural_dbn_meu"])
    assert p2_trace_obj["seed"] == PREREGISTERED_TRACE_SEED
    assert "ped_cohort_sha256" in p2_trace_obj

    rw_trace_obj = _verify_trace_file_sha256(traces_dir, traces["realworld_berlin_doerpfeldstr_W0_neural_dbn_meu"])
    assert traces["realworld_berlin_doerpfeldstr_W0_neural_dbn_meu"]["benchmark_id"] == "berlin_doerpfeldstr"
    assert traces["realworld_berlin_doerpfeldstr_W0_neural_dbn_meu"]["window_index"] == 0
    assert rw_trace_obj["cohort_sha256"] == bmarks["berlin_doerpfeldstr"]["windows_metadata"][0]["cohort_sha256"]


# =============================================================================
# 6. V2.2 Pure Emergent DBN Unit Tests & End-to-End Artifact Verification
# =============================================================================


def test_v22_suite_specs_controllers_portability_and_zero_fallbacks() -> None:
    """Verify v2.2 specs, pure/meu ablation wiring, path hygiene, fail-loud guards, and zero except blocks."""
    # Zero except blocks in owned eval modules (zero silent fallbacks)
    for fname in ("benchmark.py", "statistics.py"):
        fpath = REPO_ROOT / "nextgen" / "eval" / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        handlers = [n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)]
        assert len(handlers) == 0, f"{fname} contains {len(handlers)} except handler(s); expected 0."

    # V2.2 Suite A & Suite D pre-registered specs
    assert len(V22_SUITE_A_SCENARIOS) == 3
    assert [len(sc.seeds) for sc in V22_SUITE_A_SCENARIOS] == [10, 10, 10]
    assert all(sc.max_time_s == 420.0 for sc in V22_SUITE_A_SCENARIOS)
    assert all(sc.arms == V22_SUITE_A_10_ARMS for sc in V22_SUITE_A_SCENARIOS)
    assert V22_SUITE_A_10_ARMS[0] == "neural_dbn_pure"
    assert "ablation_uniform_cpd_meu" in V22_SUITE_A_10_ARMS
    assert V22_SUITE_D_SPEC.arms == V22_SUITE_D_8_ARMS
    assert len(V22_SUITE_D_SPEC.seeds) == 10
    assert V22_SUITE_D_SPEC.max_time_s == 420.0

    # Pure vs MEU ablation wiring
    dbn_dummy = NeuralDBNUpdater()
    pol_dummy = DBNWeavingPolicy()
    meu_cfg = MEUConfig(lambda_coll=2.0, gamma_dev=0.60)
    for arm, exp_mode, exp_abl in (
        ("neural_dbn_pure", "pure", "none"),
        ("neural_dbn_meu", "meu", "none"),
        ("ablation_empty_edges", "pure", "empty_edges"),
        ("ablation_uniform_cpd", "pure", "uniform_cpd"),
        ("ablation_shuffled_parents", "pure", "shuffled_parents"),
        ("ablation_uniform_cpd_meu", "meu", "uniform_cpd"),
    ):
        sig_m, ctrl = build_arm_controller(arm, dbn_dummy, pol_dummy, meu_cfg, seed=5000, ablation_default_mode="pure")
        assert sig_m == "none"
        assert ctrl.mode == exp_mode
        assert ctrl.ablation == exp_abl

    for arm, exp_mode, exp_abl in (
        ("neural_dbn_pure", "pure", "none"),
        ("neural_dbn_meu", "meu", "none"),
        ("ablation_empty_edges", "pure", "empty_edges"),
        ("ablation_uniform_cpd", "pure", "uniform_cpd"),
        ("ablation_uniform_cpd_meu", "meu", "uniform_cpd"),
    ):
        sig_m, ped_m, ctrl = build_suite_d_controller(
            arm, dbn_dummy, pol_dummy, meu_cfg, seed=5000, ablation_default_mode="pure"
        )
        assert sig_m == "none"
        assert ped_m == "lightless_curb_assertive"
        assert ctrl.mode == exp_mode
        assert ctrl.ablation == exp_abl

    # Curve auto-brake aggregation & fail-loud NaN guards
    agg = aggregate_episode_metrics(
        [
            {"n_total": 10, "n_completed": 10, "collision_pairs": 0, "mean_delay_all_s": 1.0, "curve_auto_brake_steps": 3},
            {"n_total": 10, "n_completed": 10, "collision_pairs": 0, "mean_delay_all_s": 2.0, "curve_auto_brake_steps": 7},
        ]
    )
    assert agg["total_curve_auto_brake_steps"] == 10
    assert agg["mean_curve_auto_brake_steps"] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="non-finite"):
        aggregate_episode_metrics([{"n_total": 10, "mean_delay_all_s": float("nan")}])
    with pytest.raises(RuntimeError, match="NaN detected"):
        _assert_episode_metrics_finite({"nan_detected": True}, "test:ep", "neural_dbn_pure")

    # Portable path hygiene checks
    assert _to_portable_relpath(REPO_ROOT / "outputs" / "nextgen" / "eval_v22" / "v22_benchmark_results.json") == (
        "outputs/nextgen/eval_v22/v22_benchmark_results.json"
    )
    _assert_portable_text('{"path": "outputs/nextgen/eval_v22/v22_benchmark_results.json"}', "ok")
    with pytest.raises(ValueError, match="Path hygiene"):
        _assert_portable_text('{"path": "/Users/alice/repo/outputs/foo.json"}', "bad_user")
    with pytest.raises(ValueError, match="Path hygiene"):
        _assert_portable_text('{"path": "foo/worktrees/bar.json"}', "bad_wt")


def test_v22_benchmark_artifacts_parity_completeness_and_trace_hashes() -> None:
    """Verify full V2.2 `v22_benchmark_results.json`, `V22_RESULTS.md`, Suites A-D, and all 13 traces + 8 snapshots."""
    json_p = resolve_artifact_path(V22_RESULTS_REL)
    md_p = resolve_artifact_path(V22_MD_REL)
    assert json_p.exists(), f"Missing V2.2 benchmark JSON: {json_p}"
    assert md_p.exists(), f"Missing V2.2 Markdown report: {md_p}"

    raw_json = json_p.read_text(encoding="utf-8")
    md_text = md_p.read_text(encoding="utf-8")
    assert len(md_text) > 2000
    assert "v2.1 vs v2.2 Side-by-Side Comparison" in md_text
    assert "0.00e+00" not in md_text, "Exact finite-sample Wilcoxon p-values must never render as 0.00e+00!"
    _assert_portable_text(raw_json, "v22_benchmark_results.json")
    _assert_portable_text(md_text, "V22_RESULTS.md")

    data = json.loads(raw_json)
    json.dumps(data, allow_nan=False)

    assert data["benchmark_version"] == "v22_zero_shot_v1"
    assert data["primary_arm"] == "neural_dbn_pure"
    assert data["secondary_arm"] == "neural_dbn_meu"
    assert data["splits_disjoint_verified"] is True
    assert data["execution_config"]["unified_max_time_s"] == pytest.approx(420.0)
    assert data["execution_config"]["ablation_default_mode"] == "pure"
    assert data["models"]["dbn_checkpoint_sha256"] == V22_DBN_SHA256
    assert data["models"]["policy_checkpoint_sha256"] == V22_POL_SHA256
    assert data["models"]["meu_config"]["lambda_coll"] == pytest.approx(2.0)
    assert data["models"]["meu_config"]["gamma_dev"] == pytest.approx(0.60)

    # --- Suite A Verification (Full n=10 on ALL 3 Topologies, all 10 arms, max_time_s=420.0) ---
    suite_a = data["suite_a"]
    scenarios = suite_a["scenarios"]
    for sc in V22_SUITE_A_SCENARIOS:
        assert sc.scenario_id in scenarios, f"Missing V2.2 Suite A scenario {sc.scenario_id}"
        sc_data = scenarios[sc.scenario_id]
        assert sc_data["split"] == "zero_shot_test"
        assert sc_data["cohort_parity_verified"] is True
        assert sc_data["seeds"] == list(sc.seeds)
        assert sc_data["arms"] == list(V22_SUITE_A_10_ARMS)
        assert sc_data["max_time_s"] == pytest.approx(420.0)
        assert sc_data["arm_modes"]["ablation_empty_edges"]["coordinator_mode"] == "pure"
        assert sc_data["arm_modes"]["ablation_uniform_cpd"]["coordinator_mode"] == "pure"
        assert sc_data["arm_modes"]["ablation_shuffled_parents"]["coordinator_mode"] == "pure"
        assert sc_data["arm_modes"]["ablation_uniform_cpd_meu"]["coordinator_mode"] == "meu"

        exp_keys = [f"{sc.scenario_id}:seed={s}" for s in sc.seeds]
        assert_arm_cohort_parity(sc_data["episodes_by_arm"], expected_keys=exp_keys)

        for arm in V22_SUITE_A_10_ARMS:
            agg = sc_data["summary_by_arm"][arm]
            assert agg["n_episodes"] == 10
            assert agg["any_nan"] is False
            assert agg["total_teleports"] == 0
            assert "total_curve_auto_brake_steps" in agg
            for ep in sc_data["episodes_by_arm"][arm]:
                assert ep["max_v_violation_mps"] <= 1e-5
                assert ep["max_a_violation_mps2"] <= 1e-5
                assert ep["max_friction_violation_mps2"] <= 1e-5

        for ref_arm in ("neural_dbn_pure", "neural_dbn_meu"):
            p_delay = sc_data[f"paired_stats_vs_{ref_arm}"]["mean_delay_all_s"]
            assert set(p_delay.keys()) == {a for a in V22_SUITE_A_10_ARMS if a != ref_arm}
            for comp in p_delay.values():
                assert 0.0 <= comp["p_value_raw"] <= comp["p_value_holm"] <= 1.0
                assert comp["ci95_mean_delta"][0] <= comp["ci95_mean_delta"][1]

    assert suite_a["pooled_primary_20_all_10_arms"]["n_episodes"] == 20
    assert suite_a["pooled_all_30_all_10_arms"]["n_episodes"] == 30
    assert suite_a["pooled_all_30_main_6_arms"]["n_episodes"] == 30

    # --- Suite B Verification (Per-Junction Cache Parity, 3 Regimes incl. Zero-Shot Pedestrians) ---
    suite_b = data["suite_b"]
    assert suite_b["per_junction_cache"] is True
    assert suite_b["on_policy_mode"] == "pure"
    assert suite_b["topology_name"] == SUITE_B_TOPOLOGY
    assert suite_b["seeds"] == list(SUITE_B_SEEDS)
    expected_b_arms = {
        "neural_dbn_full",
        "neural_dbn_empty_edges",
        "neural_dbn_shuffled_parents",
        "unlearned_prior_dbn",
        "neural_dbn_uniform_cpd",
    }
    assert set(suite_b["behavioral_rollout_arms"].keys()) == expected_b_arms
    assert set(suite_b["on_policy_pure_arms"].keys()) == expected_b_arms
    assert set(suite_b["zero_shot_pedestrian_arms"].keys()) == expected_b_arms
    assert all(suite_b["behavioral_id3_gates"].values()), f"Behavioral I-D3 failed: {suite_b['behavioral_id3_gates']}"
    assert all(suite_b["on_policy_id3_gates"].values()), f"On-policy I-D3 failed: {suite_b['on_policy_id3_gates']}"
    assert all(suite_b["zero_shot_pedestrian_id3_gates"].values()), (
        f"Pedestrian I-D3 failed: {suite_b['zero_shot_pedestrian_id3_gates']}"
    )
    assert all(suite_b["zero_shot_pedestrian_root_gates"].values()), (
        f"Pedestrian root gates failed: {suite_b['zero_shot_pedestrian_root_gates']}"
    )
    ped_full = suite_b["zero_shot_pedestrian_arms"]["neural_dbn_full"]
    assert ped_full["n_ped_action_samples"] > 0
    assert ped_full["n_ped_time_samples"] > 0
    assert ped_full["n_ped_edge_samples"] > 0

    # --- Suite C Verification (Real-World Municipal Flows I-R3, 4 Cities x 5 Windows, 5 Arms) ---
    suite_c = data["suite_c"]
    bmarks = suite_c["benchmarks"]
    assert set(bmarks.keys()) == set(REALWORLD_BENCHMARK_IDS)
    for bid in REALWORLD_BENCHMARK_IDS:
        b = bmarks[bid]
        assert b["windows_disjoint_verified"] is True
        assert b["cohort_parity_verified"] is True
        assert b["arms"] == list(V22_REALWORLD_5_ARMS)
        assert len(b["windows_metadata"]) == 5
        assert len({w["cohort_sha256"] for w in b["windows_metadata"]}) == 5
        exp_keys_c = [f"{bid}:W{i}" for i in range(5)]
        assert_arm_cohort_parity(b["episodes_by_arm"], expected_keys=exp_keys_c)
        assert set(b["collision_root_cause_by_arm"].keys()) == set(V22_REALWORLD_5_ARMS)
        for arm in V22_REALWORLD_5_ARMS:
            agg_c = b["summary_by_arm"][arm]
            assert agg_c["n_episodes"] == 5
            assert agg_c["any_nan"] is False
            assert agg_c["total_teleports"] == 0
            assert "total_curve_auto_brake_steps" in agg_c
            for ep in b["episodes_by_arm"][arm]:
                assert ep["max_v_violation_mps"] <= 1e-5
                assert ep["max_a_violation_mps2"] <= 1e-5
                assert ep["max_friction_violation_mps2"] <= 1e-5
                assert ep["max_time_s"] == pytest.approx(420.0)
                assert "collision_diagnostics" in ep
        for sig_arm in ("signal_matched_maxpressure", "signal_matched_fixed", "signal_human_realistic"):
            assert b["summary_by_arm"][sig_arm]["total_collision_pairs"] == 0

    # --- Suite D Verification (Phase 2 Zero-Shot Pedestrians, n=10, 8 Arms, max_time_s=420.0) ---
    suite_d = data["suite_d"]
    assert suite_d["topology_name"] == SUITE_D_TOPOLOGY
    assert suite_d["seeds"] == list(SUITE_D_SEEDS)
    assert suite_d["arms"] == list(V22_SUITE_D_8_ARMS)
    assert suite_d["duration_s"] == pytest.approx(75.0)
    assert suite_d["max_time_s"] == pytest.approx(420.0)
    assert suite_d["cohort_parity_verified"] is True
    assert suite_d["ped_cohort_parity_verified"] is True
    assert suite_d["arm_modes"]["ablation_empty_edges"]["coordinator_mode"] == "pure"
    assert suite_d["arm_modes"]["ablation_uniform_cpd"]["coordinator_mode"] == "pure"
    assert suite_d["arm_modes"]["ablation_uniform_cpd_meu"]["coordinator_mode"] == "meu"

    exp_keys_d = [f"{suite_d['scenario_id']}:seed={s}" for s in SUITE_D_SEEDS]
    assert_arm_cohort_parity(suite_d["episodes_by_arm"], expected_keys=exp_keys_d)
    assert_ped_cohort_parity(suite_d["episodes_by_arm"], expected_keys=exp_keys_d)

    for arm in V22_SUITE_D_8_ARMS:
        agg_d = suite_d["summary_by_arm"][arm]
        assert agg_d["n_episodes"] == 10
        assert agg_d["any_nan"] is False
        assert agg_d["total_teleports"] == 0
        assert "total_curve_auto_brake_steps" in agg_d

    for sig_ped in ("signal_matched_maxpressure_ped", "signal_matched_fixed_ped", "signal_human_realistic_ped"):
        assert suite_d["summary_by_arm"][sig_ped]["total_collision_pairs"] == 0
        assert suite_d["summary_by_arm"][sig_ped]["total_ped_collision_pairs"] == 0

    for ref_arm in ("neural_dbn_pure", "neural_dbn_meu"):
        for metric_k in ("mean_delay_all_s", "ped_mean_wait_s", "collision_pairs", "ped_collision_pairs"):
            block = suite_d[f"paired_stats_vs_{ref_arm}"][metric_k]
            assert set(block.keys()) == {a for a in V22_SUITE_D_8_ARMS if a != ref_arm}
            for comp in block.values():
                assert 0.0 <= comp["p_value_raw"] <= comp["p_value_holm"] <= 1.0

    # Verify standalone phase2_v22_n10_results.json & fig4_phase2_pedestrian_comparison_v22.png
    arts_d = suite_d["artifacts"]
    p2_json_p = json_p.parent / "phase2_v22_n10_results.json"
    fig4_p = json_p.parent / "fig4_phase2_pedestrian_comparison_v22.png"
    assert p2_json_p.exists() and file_sha256(p2_json_p) == arts_d["phase2_json_sha256"]
    _assert_portable_text(p2_json_p.read_text(encoding="utf-8"), "phase2_v22_n10_results.json")
    assert fig4_p.exists() and file_sha256(fig4_p) == arts_d["fig4_sha256"]
    assert fig4_p.stat().st_size > 20_000

    # --- All 13 Pre-Registered Raw Traces + 8 DBN Snapshots Verification ---
    traces = data["traces"]
    expected_v22_keys: set[str] = set()
    for (sc_id, seed_val), t_arms in V22_PREREGISTERED_SUITE_A_TRACES.items():
        for arm in t_arms:
            expected_v22_keys.add(f"{sc_id}_seed{seed_val}_{arm}")
    for arm in V22_PREREGISTERED_SUITE_D_TRACE_ARMS:
        expected_v22_keys.add(f"phase2_unseen_grid3x3_asym_seed5000_{arm}")
    for arm in V22_PREREGISTERED_SUITE_C_TRACE_ARMS:
        expected_v22_keys.add(
            f"{V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK}_W{V22_PREREGISTERED_SUITE_C_TRACE_WINDOW}_{arm}"
        )
    assert len(expected_v22_keys) == 13
    assert set(traces.keys()) == expected_v22_keys

    traces_dir = json_p.parent / "traces"
    snaps_verified = 0
    cohorts_by_group: dict[str, set[str]] = {}
    for tk in sorted(expected_v22_keys):
        tmeta = traces[tk]
        t_obj = _verify_trace_file_sha256(traces_dir, tmeta)
        grp = f"{tmeta['trace_kind']}:{tmeta['scenario_id']}:{tmeta.get('seed', tmeta.get('window_index'))}"
        cohorts_by_group.setdefault(grp, set()).add(t_obj["cohort_sha256"])
        if tmeta["arm"] in V22_DBN_SNAPSHOT_ARMS:
            sname = tmeta["dbn_snapshots_file_name"]
            spath = traces_dir / sname
            assert spath.exists(), f"Missing DBN snapshots file: {spath}"
            assert file_sha256(spath) == tmeta["dbn_snapshots_sha256"]
            assert tmeta["dbn_n_snapshots"] > 0
            snaps_verified += 1
    assert snaps_verified == 8
    for grp, shas in cohorts_by_group.items():
        assert len(shas) == 1, f"Pre-registered traces in {grp} did not share identical cohort_sha256!"
