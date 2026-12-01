"""Unit tests and artifact verification for the `nextgen.eval` benchmark package."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import nextgen.eval as eval_pkg
from nextgen.data.dataset import file_sha256
from nextgen.data.splits import ALL_TOPOLOGIES, TRAIN_TOPOLOGIES, VAL_TOPOLOGIES
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.eval import (
    REALWORLD_BENCHMARK_IDS,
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
    short_block,
    validate_zero_shot_test_spec,
    verify_arm_cohort_parity,
)
from nextgen.eval.benchmark import (
    SUITE_D_SEEDS,
    SUITE_D_TOPOLOGY,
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
    aggregate_collision_root_causes,
    aggregate_suite_d_metrics,
    assert_ped_cohort_parity,
    build_arm_controller,
    build_suite_a_scenarios,
    build_suite_d_controller,
    check_calibration_gates,
    check_pedestrian_root_gates,
    compute_paired_stats_block,
    infer_meta_path,
    load_meu_config_from_meta,
    mean_t_ci95,
    parse_realworld_trace_spec,
    profile_network_geometry,
    render_markdown_report,
)
from nextgen.eval.reporting import _build_phase2_payload
from nextgen.policy import DBNWeavingPolicy, MEUConfig, resolve_artifact_path

REPO_ROOT = Path(__file__).resolve().parents[2]
V22_RESULTS_REL = "outputs/nextgen/eval_v22/v22_benchmark_results.json"
V22_MD_REL = "outputs/nextgen/eval_v22/V22_RESULTS.md"
V22_DBN_SHA256 = "15e85acb0f341badd8b04ab4a15f5fb2121808bb1418b1f0b84132391f275257"
V22_POL_SHA256 = "f420d1329a5a01a4074ab6fd48a3f1128839418982c3f9eec5d044cfe6ad3ceb"


# =============================================================================
# 1. Package Hygiene: Zero Legacy Imports, Zero Silent Fallbacks, Export Parity
# =============================================================================


def test_eval_package_isolation_zero_except_handlers_and_exports() -> None:
    """Every module in `nextgen/eval/` must avoid legacy `swarm` imports and `except` blocks."""
    eval_dir = REPO_ROOT / "nextgen" / "eval"
    py_files = sorted(eval_dir.glob("*.py"))
    assert len(py_files) >= 7

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("swarm"), (
                        f"{py_file.name} imports legacy {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("swarm"), f"{py_file.name} imports from legacy {mod}"
            elif isinstance(node, ast.ExceptHandler):
                pytest.fail(f"{py_file.name} contains an `except` handler (no silent fallbacks).")

    # Every symbol advertised in nextgen.eval.__all__ must resolve cleanly.
    for sym in eval_pkg.__all__:
        assert hasattr(eval_pkg, sym), f"Missing exported symbol {sym!r} on nextgen.eval"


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

    r_const = paired_bootstrap_ci([2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 5.0, 7.0], n_boot=1000, seed=7)
    assert r_const["point"] == pytest.approx(1.0)
    assert r_const["ci_low"] == pytest.approx(1.0)
    assert r_const["ci_high"] == pytest.approx(1.0)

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

    res_zero = paired_wilcoxon([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    assert res_zero["p_value"] == 1.0
    assert res_zero["n_nonzero"] == 0
    assert res_zero["method"] == "all_zero"

    res_ties = paired_wilcoxon([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 4.0, 4.0, 4.0])
    assert 0.0 <= res_ties["p_value"] <= 1.0
    assert res_ties["method"] == "approx"


def test_holm_bonferroni_exact_step_down() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    assert holm_bonferroni(raw) == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)
    assert holm_bonferroni([0.4, 0.6, 0.8]) == pytest.approx([1.0, 1.0, 1.0], abs=1e-12)

    amap = holm_bonferroni_dict({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert amap == {
        "a": pytest.approx(0.03),
        "b": pytest.approx(0.06),
        "c": pytest.approx(0.06),
        "d": pytest.approx(0.02),
    }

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

    comp = paired_comparison(
        [1.0, 2.0, 1.5, 1.8, 1.2, 1.6], [20.0, 25.0, 22.0, 24.0, 19.0, 21.0], n_boot=1000
    )
    assert comp["n_a_better"] == 6
    assert comp["n_b_better"] == 0
    assert comp["cliffs_delta"] == pytest.approx(-1.0)

    arm_series = {
        "neural_dbn_pure": [1.5, 1.7, 1.6, 1.4, 1.8, 1.5, 1.9, 1.6, 1.7, 1.5],
        "baseline_a": [30.0, 32.0, 31.0, 29.0, 34.0, 33.0, 35.0, 31.5, 32.5, 30.5],
        "baseline_b": [1.5, 1.7, 1.6, 1.4, 1.8, 1.5, 1.9, 1.6, 1.7, 1.5],
    }
    family = compare_reference_against_arms("neural_dbn_pure", arm_series, lower_is_better=True, n_boot=1000)
    assert set(family.keys()) == {"baseline_a", "baseline_b"}
    assert family["baseline_a"]["significant_holm_05"] is True
    assert family["baseline_a"]["p_value_holm"] >= family["baseline_a"]["p_value_raw"]
    assert family["baseline_b"]["p_value_raw"] == 1.0
    assert family["baseline_b"]["significant_holm_05"] is False


def test_exact_wilcoxon_preserves_full_precision_without_zero_truncation() -> None:
    """Exact discrete Wilcoxon p-values at n=30 (2*2^-30) must never truncate to 0.0."""
    n30_ref = [float(i) * 0.1 for i in range(1, 31)]
    n30_arms = {
        "neural_dbn_pure": n30_ref,
        **{
            f"comp_{k}": [v + 10.0 + k + 0.07 * idx for idx, v in enumerate(n30_ref)]
            for k in range(5)
        },
    }
    fam30 = compare_reference_against_arms("neural_dbn_pure", n30_arms, lower_is_better=True, n_boot=500)
    expected_raw = 2.0 * (2.0**-30)
    expected_holm = 5.0 * expected_raw
    for comp in fam30.values():
        assert comp["wilcoxon_method"] == "exact"
        assert comp["p_value_raw"] == pytest.approx(expected_raw, rel=1e-12)
        assert comp["p_value_holm"] == pytest.approx(expected_holm, rel=1e-12)

    n10_ref = [float(i) * 0.1 for i in range(1, 11)]
    n10_arms = {
        "neural_dbn_pure": n10_ref,
        **{
            f"comp_{k}": [v + 20.0 + k + 0.13 * idx for idx, v in enumerate(n10_ref)]
            for k in range(8)
        },
    }
    fam10 = compare_reference_against_arms("neural_dbn_pure", n10_arms, lower_is_better=True, n_boot=500)
    for comp in fam10.values():
        assert comp["wilcoxon_method"] == "exact"
        assert comp["p_value_raw"] == pytest.approx(2.0 * (2.0**-10), rel=1e-12)
        assert comp["p_value_holm"] == pytest.approx(8.0 * 2.0 * (2.0**-10), rel=1e-12)


# =============================================================================
# 3. Episode Aggregation, Cohort SHA-256 Parity, & Metrics Helpers
# =============================================================================


def test_aggregate_episode_metrics_and_finiteness_guards() -> None:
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
            "curve_auto_brake_steps": 3,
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
            "curve_auto_brake_steps": 7,
            "max_v_violation_mps": 0.0,
            "max_a_violation_mps2": 2e-15,
            "max_jerk_violation_mps3": 2e-12,
            "max_friction_violation_mps2": 0.0,
            "nan_detected": False,
            "teleport_count": 0,
        },
    ]
    agg = aggregate_episode_metrics(eps)
    assert agg["n_episodes"] == 2
    assert agg["total_vehicles"] == 150
    assert agg["total_collision_pairs"] == 2
    assert agg["zero_collision_episodes"] == 1
    assert agg["min_obb_clearance_m"] == pytest.approx(-0.45)
    assert agg["mean_delay_s"] == pytest.approx(2.5)
    assert agg["median_delay_s"] == pytest.approx(2.5)
    assert agg["p95_delay_s"] == pytest.approx(6.0)
    assert agg["completion_rate"] == pytest.approx(0.975)
    assert agg["throughput_veh_per_hr"] == pytest.approx(1600.0)
    assert agg["nonstop_rate"] == pytest.approx(0.95)
    assert agg["mean_upstream_mod_dist_m"] == pytest.approx(55.0)
    assert agg["total_curve_auto_brake_steps"] == 10
    assert agg["mean_curve_auto_brake_steps"] == pytest.approx(5.0)
    assert agg["max_kinematic_violation"] == pytest.approx(2e-12)

    with pytest.raises(ValueError, match="non-finite"):
        aggregate_episode_metrics([{"n_total": 10, "mean_delay_all_s": float("nan")}])
    with pytest.raises(RuntimeError, match="NaN detected"):
        _assert_episode_metrics_finite({"nan_detected": True}, "test:ep", "neural_dbn_pure")


def test_cohort_sha256_parity_detection_and_missing_seed_guard() -> None:
    sha_0, sha_1, sha_bad = "a" * 64, "b" * 64, "c" * 64
    good_arms = {
        "neural_dbn_pure": [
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

    mismatch_arms = {
        "neural_dbn_pure": good_arms["neural_dbn_pure"],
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

    dropped_arms = {
        "neural_dbn_pure": [good_arms["neural_dbn_pure"][0]],
        "signal_matched_fixed": [good_arms["signal_matched_fixed"][0]],
    }
    with pytest.raises(ValueError, match="missing pre-registered"):
        assert_arm_cohort_parity(dropped_arms, expected_keys=["s:seed=5000", "s:seed=5001"])


def test_ped_parity_suite_d_aggregation_geometry_and_collision_rollup() -> None:
    psha_0, psha_1 = "1" * 64, "2" * 64
    good_ped = {
        "neural_dbn_pure": [
            {"episode_key": "d:seed=5000", "ped_cohort_sha256": psha_0},
            {"episode_key": "d:seed=5001", "ped_cohort_sha256": psha_1},
        ],
        "signal_matched_fixed_ped": [
            {"episode_key": "d:seed=5000", "ped_cohort_sha256": psha_0},
            {"episode_key": "d:seed=5001", "ped_cohort_sha256": psha_1},
        ],
    }
    assert assert_ped_cohort_parity(good_ped, expected_keys=["d:seed=5000", "d:seed=5001"]) == {
        "d:seed=5000": psha_0,
        "d:seed=5001": psha_1,
    }
    bad_ped = {
        "neural_dbn_pure": good_ped["neural_dbn_pure"],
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

    # Geometry profiler on an actual grid network
    net = ALL_TOPOLOGIES["unseen_grid3x3_asym"].build_network()
    geom = profile_network_geometry(net)
    assert geom["n_intersections"] == 9
    assert geom["n_multilane_edges"] == 0
    assert geom["max_lanes_per_edge"] == 1

    # Collision root-cause rollup
    rollup = aggregate_collision_root_causes(
        {
            "arm_a": [
                {
                    "collision_diagnostics": {
                        "in_junction_pairs": 1,
                        "out_of_junction_pairs": 2,
                        "category_counts": {"in_junction_crossing": 1, "midblock_same_lane_follow": 2},
                        "junction_pair_counts": {"J0": 1},
                    }
                },
                {
                    "collision_diagnostics": {
                        "in_junction_pairs": 2,
                        "out_of_junction_pairs": 0,
                        "category_counts": {"in_junction_crossing": 2},
                        "junction_pair_counts": {"J0": 2},
                    }
                },
            ]
        },
        ["arm_a"],
    )
    assert rollup["arm_a"]["total_colliding_pairs"] == 5
    assert rollup["arm_a"]["in_junction_pairs"] == 3
    assert rollup["arm_a"]["out_of_junction_pairs"] == 2
    assert rollup["arm_a"]["category_counts"]["in_junction_crossing"] == 3
    assert rollup["arm_a"]["top_colliding_junctions"]["J0"] == 3

    ci = mean_t_ci95([2.0, 4.0, 6.0])
    assert ci["mean"] == pytest.approx(4.0)
    assert ci["ci95"] > 0.0
    assert mean_t_ci95([])["mean"] == 0.0


# =============================================================================
# 4. Suites, Split Guard, Controller Factories, Runner Helpers, & Calibration Gates
# =============================================================================


def test_zero_shot_split_guard_rejects_train_and_val() -> None:
    assert validate_zero_shot_test_spec("unseen_grid3x3_asym", 5000).split == "zero_shot_test"
    assert validate_zero_shot_test_spec("unseen_grid4x4_city", 6005).split == "zero_shot_test"

    for spec in TRAIN_TOPOLOGIES + VAL_TOPOLOGIES:
        with pytest.raises(ValueError):
            validate_zero_shot_test_spec(spec.name, spec.seed_min)
    with pytest.raises(ValueError):
        validate_zero_shot_test_spec("unseen_grid3x3_asym", 1000)
    with pytest.raises(ValueError):
        validate_zero_shot_test_spec("unseen_grid4x4_city", 5000)


def test_short_block_comparison_replays_control_cohort(monkeypatch: pytest.MonkeyPatch) -> None:
    control = short_block.CONTROL.build_network()
    variant = short_block.SHORT_BLOCK.build_network()
    assert validate_zero_shot_test_spec(variant.name, 5020) is short_block.SHORT_BLOCK
    assert variant.name not in {spec.topology_name for spec in V22_SUITE_A_SCENARIOS}
    assert control.lanes.keys() == variant.lanes.keys()
    shortened_lanes = set()
    for lane_id, lane in control.lanes.items():
        difference = lane.length_m - variant.lanes[lane_id].length_m
        if difference == pytest.approx(70.0):
            shortened_lanes.add(lane_id)
        else:
            assert difference == pytest.approx(0.0)
    assert shortened_lanes == {
        f"J_{row}_{origin}_to_J_{row}_{destination}_0"
        for row in range(3)
        for origin, destination in ((0, 1), (1, 0))
    }

    def capture_cohort(task, *, demand):
        assert task["arrival_rate_veh_per_s"] == demand.arrival_rate_veh_per_s == 1.20
        return demand, None

    monkeypatch.setattr(short_block, "_get_worker_grid_network", {control.name: control}.__getitem__)
    monkeypatch.setattr(short_block, "run_suite_a_task", capture_cohort)
    first, second = short_block._run_paired_seed(
        5020, arrival_rate_veh_per_s=1.20, duration_s=90, max_time_s=420
    )
    assert first.network_name == control.name
    assert second.network_name == variant.name
    assert first.vehicles and first.vehicles == second.vehicles
    assert first.cohort_sha256 == second.cohort_sha256
    for vehicle in second.vehicles:
        variant.build_route_geometry(vehicle.route_lane_ids)


def test_suite_specs_controllers_and_path_portability() -> None:
    scenarios = build_suite_a_scenarios(n_seeds_3x3=10, n_seeds_hd=10, n_seeds_4x4=10, max_time_s=420.0)
    assert scenarios == V22_SUITE_A_SCENARIOS
    assert [len(sc.seeds) for sc in scenarios] == [10, 10, 10]
    assert all(sc.max_time_s == 420.0 for sc in scenarios)
    assert all(sc.arms == V22_SUITE_A_10_ARMS for sc in scenarios)
    assert V22_SUITE_A_10_ARMS[0] == "neural_dbn_pure"
    assert "ablation_uniform_cpd_meu" in V22_SUITE_A_10_ARMS
    for sc in scenarios:
        for s in sc.seeds:
            assert validate_zero_shot_test_spec(sc.topology_name, s).split == "zero_shot_test"

    assert V22_SUITE_D_SPEC.arms == V22_SUITE_D_8_ARMS
    assert len(V22_SUITE_D_SPEC.seeds) == 10
    assert V22_SUITE_D_SPEC.max_time_s == 420.0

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
        ("ablation_empty_edges_meu", "meu", "empty_edges"),
    ):
        sig_m, ctrl = build_arm_controller(
            arm, dbn_dummy, pol_dummy, meu_cfg, seed=5000, ablation_default_mode="pure"
        )
        assert sig_m == "none"
        assert ctrl.mode == exp_mode
        assert ctrl.ablation == exp_abl

    for arm, exp_sig in (
        ("signal_matched_maxpressure", "external"),
        ("signal_matched_fixed", "fixed"),
        ("signal_human_realistic", "fixed"),
        ("unsignalized_yield", "none"),
    ):
        sig_m, _ = build_arm_controller(arm, dbn_dummy, pol_dummy, meu_cfg, seed=5000)
        assert sig_m == exp_sig

    with pytest.raises(ValueError, match="Unknown benchmark arm"):
        build_arm_controller("nonexistent_arm", dbn_dummy, pol_dummy, meu_cfg, seed=5000)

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

    for arm, exp_sig in (
        ("signal_matched_maxpressure_ped", "external"),
        ("signal_matched_fixed_ped", "fixed"),
        ("signal_human_realistic_ped", "fixed"),
    ):
        sig_m, ped_m, _ = build_suite_d_controller(arm, dbn_dummy, pol_dummy, meu_cfg, seed=5000)
        assert sig_m == exp_sig
        assert ped_m == "signalized_walk"

    with pytest.raises(ValueError, match="Unknown Suite D benchmark arm"):
        build_suite_d_controller("nonexistent_d", dbn_dummy, pol_dummy, meu_cfg, seed=5000)

    assert _to_portable_relpath(
        REPO_ROOT / "outputs" / "nextgen" / "eval_v22" / "v22_benchmark_results.json"
    ) == "outputs/nextgen/eval_v22/v22_benchmark_results.json"
    _assert_portable_text('{"path": "outputs/nextgen/eval_v22/v22_benchmark_results.json"}', "ok")
    with pytest.raises(ValueError, match="Path hygiene"):
        _assert_portable_text('{"path": "/Users/alice/repo/outputs/foo.json"}', "bad_user")
    with pytest.raises(ValueError, match="Path hygiene"):
        _assert_portable_text('{"path": "foo/worktrees/bar.json"}', "bad_wt")


def test_runner_config_helpers_and_calibration_gates() -> None:
    cfg = load_meu_config_from_meta({"meu_config": {"lambda_coll": 2.0, "gamma_dev": 0.6}})
    assert cfg.lambda_coll == pytest.approx(2.0)
    assert cfg.gamma_dev == pytest.approx(0.6)
    with pytest.raises(ValueError, match="meu_config"):
        load_meu_config_from_meta({})
    with pytest.raises(ValueError, match="Non-finite"):
        load_meu_config_from_meta({"meu_config": {"lambda_coll": float("nan")}})

    assert infer_meta_path("a/b.pt", "explicit.json", "a/b.pt", "a/default.json") == "explicit.json"
    assert infer_meta_path("a/b.pt", None, "a/b.pt", "a/default.json") == "a/default.json"
    assert infer_meta_path("custom/model.pt", None, "a/b.pt", "a/default.json") == Path(
        "custom/model_meta.json"
    )

    assert parse_realworld_trace_spec("saltlake2_udot:4") == ("saltlake2_udot", 4)
    assert parse_realworld_trace_spec(None) is None
    assert parse_realworld_trace_spec("  ") is None
    with pytest.raises(ValueError, match="Invalid --realworld-trace"):
        parse_realworld_trace_spec("bad_spec")

    good_arms = {
        "neural_dbn_full": {
            "combined_nll": 1.0,
            "time_bin_nll": 0.4,
            "yield_brier": 0.05,
            "n_ped_action_samples": 100,
            "n_ped_time_samples": 100,
            "n_ped_edge_samples": 50,
            "ped_action_nll": 0.2,
            "ped_time_bin_nll": 0.3,
            "ped_edge_bce": 0.2,
            "ped_edge_mean_omega_pos": 0.8,
            "ped_edge_mean_omega_neg": 0.2,
        },
        "neural_dbn_empty_edges": {
            "combined_nll": 1.5,
            "time_bin_nll": 0.7,
            "yield_brier": 0.10,
            "ped_edge_bce": 0.6,
        },
        "neural_dbn_shuffled_parents": {"combined_nll": 1.4, "time_bin_nll": 0.65},
        "unlearned_prior_dbn": {"combined_nll": 2.0, "yield_brier": 0.20},
        "neural_dbn_uniform_cpd": {
            "combined_nll": 3.0,
            "ped_action_nll": 1.38,
            "ped_time_bin_nll": 1.79,
            "ped_edge_bce": 0.69,
        },
    }
    assert all(check_calibration_gates(good_arms).values())
    assert all(check_pedestrian_root_gates(good_arms).values())


def test_render_markdown_report_and_phase2_payload_from_synthetic_results() -> None:
    """Verify report rendering and Phase 2 payload assembly without requiring disk artifacts."""
    arm_eps = {
        "neural_dbn_pure": [
            {
                "episode_key": f"sc:seed={5000 + i}",
                "cohort_sha256": "a" * 64,
                "ped_cohort_sha256": "b" * 64,
                "n_total": 50,
                "n_completed": 50,
                "collision_pairs": 0,
                "collision_events": 0,
                "min_obb_clearance_m": 0.6,
                "mean_delay_all_s": 2.0 + 0.1 * i,
                "p95_delay_all_s": 5.0,
                "mean_depart_delay_s": 0.0,
                "completion_rate": 1.0,
                "throughput_veh_per_hr": 1600.0,
                "nonstop_rate": 0.95,
                "curve_auto_brake_steps": 1,
                "mean_upstream_mod_dist_m": 55.0,
                "max_kinematic_violation": 1e-12,
                "nan_detected": False,
                "teleport_count": 0,
                "ped_total": 40,
                "ped_completed": 40,
                "ped_completion_rate": 1.0,
                "ped_mean_wait_s": 0.5,
                "ped_p95_wait_s": 1.0,
                "ped_mean_crossing_delay_s": 0.6,
                "ped_collision_pairs": 0,
                "ped_collision_events": 0,
                "min_ped_clearance_m": 0.8,
                "total_collision_pairs": 0,
            }
            for i in range(4)
        ],
        "signal_matched_fixed": [
            {
                "episode_key": f"sc:seed={5000 + i}",
                "cohort_sha256": "a" * 64,
                "ped_cohort_sha256": "b" * 64,
                "n_total": 50,
                "n_completed": 50,
                "collision_pairs": 0,
                "collision_events": 0,
                "min_obb_clearance_m": 1.0,
                "mean_delay_all_s": 25.0 + 0.5 * i,
                "p95_delay_all_s": 40.0,
                "mean_depart_delay_s": 0.0,
                "completion_rate": 1.0,
                "throughput_veh_per_hr": 1200.0,
                "nonstop_rate": 0.25,
                "curve_auto_brake_steps": 0,
                "mean_upstream_mod_dist_m": 0.0,
                "max_kinematic_violation": 1e-12,
                "nan_detected": False,
                "teleport_count": 0,
                "ped_total": 40,
                "ped_completed": 40,
                "ped_completion_rate": 1.0,
                "ped_mean_wait_s": 14.0,
                "ped_p95_wait_s": 28.0,
                "ped_mean_crossing_delay_s": 15.0,
                "ped_collision_pairs": 0,
                "ped_collision_events": 0,
                "min_ped_clearance_m": 1.2,
                "total_collision_pairs": 0,
            }
            for i in range(4)
        ],
    }
    paired = compute_paired_stats_block(arm_eps, reference_arm="neural_dbn_pure", n_boot=500, seed=42)
    models = {
        "dbn_checkpoint_path": "outputs/nextgen/models/dbn_updater_v22.pt",
        "dbn_checkpoint_sha256": "0" * 64,
        "dbn_num_parameters": 100000,
        "policy_checkpoint_path": "outputs/nextgen/models/weaving_policy_v22.pt",
        "policy_checkpoint_sha256": "1" * 64,
        "policy_num_parameters": 200000,
        "meu_config": {"lambda_coll": 2.0, "gamma_dev": 0.6, "effort_weight": 0.1, "j_max_mps3": 3.0},
    }
    suite_d_data = {
        "scenario_id": "unseen_grid3x3_asym_pedestrians",
        "topology_name": "unseen_grid3x3_asym",
        "rows": 3,
        "cols": 3,
        "num_junctions": 9,
        "seeds": [5000, 5001, 5002, 5003],
        "duration_s": 75.0,
        "arrival_rate_veh_per_s": 0.75,
        "ped_rate_per_junction_s": 0.15,
        "max_time_s": 420.0,
        "arms": ["neural_dbn_pure", "signal_matched_fixed"],
        "arm_modes": {"neural_dbn_pure": {"coordinator_mode": "pure"}, "signal_matched_fixed": {"coordinator_mode": "baseline"}},
        "cohort_parity_verified": True,
        "ped_cohort_parity_verified": True,
        "wall_time_s": 1.2,
        "summary_by_arm": {a: aggregate_suite_d_metrics(eps) for a, eps in arm_eps.items()},
        "paired_stats_vs_neural_dbn_pure": {
            **paired,
            "ped_mean_wait_s": paired["mean_delay_all_s"],
            "ped_collision_pairs": paired["collision_pairs"],
        },
        "episodes_by_arm": arm_eps,
    }
    p2_payload = _build_phase2_payload(suite_d_data, models, None)
    assert p2_payload["primary_arm"] == "neural_dbn_pure"
    assert "signal_matched_fixed" in p2_payload["paired_vs_neural_dbn_pure"]

    results = {
        "benchmark_version": "v22_zero_shot_v1",
        "primary_arm": "neural_dbn_pure",
        "splits_disjoint_verified": True,
        "models": models,
        "execution_config": {"n_boot": 500, "max_workers": 4, "unified_max_time_s": 420.0},
        "total_wall_time_s": 12.3,
        "suite_a": {
            "scenarios": {
                "unseen_grid3x3_asym": {
                    "description": "Synthetic test scenario",
                    "rows": 3,
                    "cols": 3,
                    "num_junctions": 9,
                    "block_lengths_x": [110, 155],
                    "block_lengths_y": [120, 145],
                    "fringe_length_m": 65.0,
                    "seeds": [5000, 5001, 5002, 5003],
                    "duration_s": 90.0,
                    "max_time_s": 420.0,
                    "arrival_rate_veh_per_s": 0.80,
                    "cohort_parity_verified": True,
                    "arms": ["neural_dbn_pure", "signal_matched_fixed"],
                    "arm_modes": {"neural_dbn_pure": {"coordinator_mode": "pure"}, "signal_matched_fixed": {"coordinator_mode": "baseline"}},
                    "summary_by_arm": {a: aggregate_episode_metrics(eps) for a, eps in arm_eps.items()},
                    "paired_stats_vs_neural_dbn_pure": paired,
                }
            }
        },
        "suite_d": suite_d_data,
        "traces": {
            "trace_demo": {
                "scenario_id": "unseen_grid3x3_asym",
                "seed": 5000,
                "n_frames": 100,
                "collision_pairs": 0,
                "min_obb_clearance_m": 0.65,
                "mean_delay_all_s": 2.0,
                "nonstop_rate": 0.95,
                "curve_auto_brake_steps": 1,
                "trace_sha256": "f" * 64,
                "file_name": "trace_demo.json",
                "rel_path": "outputs/nextgen/eval_v22/traces/trace_demo.json",
            }
        },
    }
    md = render_markdown_report(results, json_sha256="e" * 64)
    _assert_portable_text(md, "synthetic_report.md")
    assert "## Suite A" in md
    assert "## Suite D" in md
    assert "trace_demo" in md
    assert "0.00e+00" not in md


# =============================================================================
# 5. End-to-End V2.2 Benchmark Artifact Verification (Runs When Outputs Present)
# =============================================================================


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


def test_v22_benchmark_artifacts_parity_completeness_and_trace_hashes() -> None:
    """Verify `v22_benchmark_results.json`, `V22_RESULTS.md`, Suites A-D, and all 13 traces + 8 snapshots."""
    json_p = resolve_artifact_path(V22_RESULTS_REL)
    md_p = resolve_artifact_path(V22_MD_REL)
    if not json_p.exists():
        pytest.skip(f"Local benchmark artifacts not present at {json_p}")
    assert md_p.exists(), f"Missing V2.2 Markdown report: {md_p}"

    raw_json = json_p.read_text(encoding="utf-8")
    md_text = md_p.read_text(encoding="utf-8")
    assert len(md_text) > 2000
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

    # Suite A (10 seeds x 10 arms across all 3 unseen grid scenarios)
    suite_a = data["suite_a"]
    scenarios = suite_a["scenarios"]
    for sc in V22_SUITE_A_SCENARIOS:
        assert sc.scenario_id in scenarios, f"Missing Suite A scenario {sc.scenario_id}"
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

    # Suite B (3 regimes, per-junction cache parity)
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
    assert all(suite_b["behavioral_id3_gates"].values())
    assert all(suite_b["on_policy_id3_gates"].values())
    assert all(suite_b["zero_shot_pedestrian_id3_gates"].values())
    assert all(suite_b["zero_shot_pedestrian_root_gates"].values())

    # Suite C (4 municipal cities x 5 disjoint windows x 5 arms)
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

    # Suite D (10 seeds x 8 arms, vehicle + pedestrian cohort parity)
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

    arts_d = suite_d["artifacts"]
    p2_json_p = json_p.parent / "phase2_v22_n10_results.json"
    fig4_p = json_p.parent / "fig4_phase2_pedestrian_comparison_v22.png"
    assert p2_json_p.exists() and file_sha256(p2_json_p) == arts_d["phase2_json_sha256"]
    _assert_portable_text(p2_json_p.read_text(encoding="utf-8"), "phase2_v22_n10_results.json")
    assert fig4_p.exists() and file_sha256(fig4_p) == arts_d["fig4_sha256"]
    assert fig4_p.stat().st_size > 20_000

    # All 13 pre-registered raw traces + 8 DBN snapshot files
    traces = data["traces"]
    expected_keys: set[str] = set()
    for (sc_id, seed_val), t_arms in V22_PREREGISTERED_SUITE_A_TRACES.items():
        for arm in t_arms:
            expected_keys.add(f"{sc_id}_seed{seed_val}_{arm}")
    for arm in V22_PREREGISTERED_SUITE_D_TRACE_ARMS:
        expected_keys.add(f"phase2_unseen_grid3x3_asym_seed5000_{arm}")
    for arm in V22_PREREGISTERED_SUITE_C_TRACE_ARMS:
        expected_keys.add(
            f"{V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK}_W{V22_PREREGISTERED_SUITE_C_TRACE_WINDOW}_{arm}"
        )
    assert len(expected_keys) == 13
    assert set(traces.keys()) == expected_keys

    traces_dir = json_p.parent / "traces"
    snaps_verified = 0
    cohorts_by_group: dict[str, set[str]] = {}
    for tk in sorted(expected_keys):
        tmeta = traces[tk]
        t_obj = _verify_trace_file_sha256(traces_dir, tmeta)
        grp = f"{tmeta['trace_kind']}:{tmeta['scenario_id']}:{tmeta.get('seed', tmeta.get('window_index'))}"
        cohorts_by_group.setdefault(grp, set()).add(t_obj["cohort_sha256"])
        if tmeta["arm"] in V22_DBN_SNAPSHOT_ARMS:
            spath = traces_dir / tmeta["dbn_snapshots_file_name"]
            assert spath.exists(), f"Missing DBN snapshots file: {spath}"
            assert file_sha256(spath) == tmeta["dbn_snapshots_sha256"]
            assert tmeta["dbn_n_snapshots"] > 0
            snaps_verified += 1
    assert snaps_verified == 8
    for grp, shas in cohorts_by_group.items():
        assert len(shas) == 1, f"Pre-registered traces in {grp} did not share identical cohort_sha256!"
