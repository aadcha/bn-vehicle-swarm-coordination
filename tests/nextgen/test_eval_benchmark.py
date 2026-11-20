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
from nextgen.policy import resolve_artifact_path

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE5_RESULTS_REL = "outputs/nextgen/eval/stage5_benchmark_results.json"
STAGE5_MD_REL = "outputs/nextgen/eval/STAGE5_RESULTS.md"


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
