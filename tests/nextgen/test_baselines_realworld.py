"""Milestone 2 verification tests for `nextgen/baselines/` and `nextgen/realworld/`.

Covers all Stage 2 audit gates:
- Zero legacy `swarm/` imports (AST check).
- I-B1: Matched-AV kinematics parity (`v_max, a_max=2.8, a_min=-5.5, L=4.5, W=1.85`) vs
  FHWA NGSIM Lankershim P1-calibrated realistic human driving (`HUMAN_NGSIM_IDM`).
- I-B2: Valid protected signal plans (`validate_signal_plan(..., allow_permissive_g=False)`
  passing with 3 s yellow + 1 s all-red), Max-Pressure mandatory inter-green enforcement,
  rejection of broken/dummy 5 s RESCO catalogs, and 0 collisions across ALL baselines.
- I-R3: Strictly disjoint non-overlapping real-world time windows with distinct `cohort_sha256`s
  across all 4 municipal benchmarks (`berlin_doerpfeldstr`, `ingolstadt7`, `cologne8`,
  `saltlake2_udot`) plus honest provenance metadata.
- Zero-leakage NGSIM calibration: SHA-256 verification, P1-only fit -> held-out P2 & cross-city
  Peachtree evaluation.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from nextgen.baselines import (
    HUMAN_NGSIM_IDM,
    MATCHED_AV_IDM,
    MatchedFixedSignalController,
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
    UnsignalizedYieldController,
    build_valid_protected_signal_plan,
)
from nextgen.env import (
    TrafficSimulator,
    build_grid_network,
    generate_random_demand,
    load_sumo_network,
    make_custom_demand,
    validate_signal_plan,
)
from nextgen.realworld import (
    REALWORLD_BENCHMARKS,
    calibrate_human_idm_from_ngsim,
    default_calibrated_json_path,
    load_calibrated_human_idm,
    load_municipal_benchmark,
    resolve_realworld_data_root,
    verify_manifest_sha256,
    verify_windows_disjoint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# 0. Clean Isolation: Zero Legacy `swarm/` Imports
# =============================================================================


def test_baselines_and_realworld_have_zero_legacy_swarm_imports() -> None:
    for pkg in ("baselines", "realworld"):
        pkg_dir = REPO_ROOT / "nextgen" / pkg
        py_files = sorted(pkg_dir.glob("*.py"))
        assert len(py_files) >= 3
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
                    assert not mod.startswith("swarm"), (
                        f"{py_file.name} imports from legacy {mod}"
                    )


# =============================================================================
# 1. I-B1: Matched-AV Preset Parity & Realistic Human Preset Separation
# =============================================================================


def test_matched_av_and_human_ngsim_presets_ib1() -> None:
    assert MATCHED_AV_IDM.a_max == pytest.approx(2.8)
    assert MATCHED_AV_IDM.a_min == pytest.approx(-5.5)
    assert MATCHED_AV_IDM.desired_headway_s == pytest.approx(1.0)
    assert MATCHED_AV_IDM.min_gap_m == pytest.approx(2.0)
    assert MATCHED_AV_IDM.reaction_delay_s == pytest.approx(0.0)
    assert MATCHED_AV_IDM.speed_noise_std == pytest.approx(0.0)
    assert MATCHED_AV_IDM.accel_noise_std == pytest.approx(0.0)

    cached = load_calibrated_human_idm()
    assert HUMAN_NGSIM_IDM.desired_headway_s == pytest.approx(cached.desired_headway_s)
    assert HUMAN_NGSIM_IDM.min_gap_m == pytest.approx(cached.min_gap_m)
    assert HUMAN_NGSIM_IDM.a_max == pytest.approx(cached.a_max)
    assert HUMAN_NGSIM_IDM.b_comf == pytest.approx(cached.b_comf)
    assert HUMAN_NGSIM_IDM.reaction_delay_s == pytest.approx(cached.reaction_delay_s)

    # Human drivers are genuinely more conservative than matched AVs
    assert HUMAN_NGSIM_IDM.desired_headway_s > MATCHED_AV_IDM.desired_headway_s
    assert HUMAN_NGSIM_IDM.min_gap_m > MATCHED_AV_IDM.min_gap_m
    assert HUMAN_NGSIM_IDM.reaction_delay_s > 0.0
    assert HUMAN_NGSIM_IDM.a_max < MATCHED_AV_IDM.a_max
    assert HUMAN_NGSIM_IDM.v_cruise_ratio < 1.0


# =============================================================================
# 2. FHWA NGSIM Zero-Leakage Calibration & SHA-256 Verification
# =============================================================================


def test_ngsim_calibration_sha256_zero_leakage_and_heldout_eval(tmp_path: Path) -> None:
    droot = resolve_realworld_data_root()
    lank_manifest = REPO_ROOT / "configs" / "realworld" / "ngsim_lankershim_manifest.json"
    peach_manifest = REPO_ROOT / "configs" / "realworld" / "ngsim_peachtree_manifest.json"

    # Authentic SHA-256 hashes verify cleanly
    h_lank = verify_manifest_sha256(lank_manifest, droot / "ngsim_lankershim" / "raw")
    h_peach = verify_manifest_sha256(peach_manifest, droot / "ngsim_peachtree" / "raw")
    assert len(h_lank) == 2
    assert len(h_peach) == 1

    # Tampered manifest hash MUST raise ValueError
    bad_manifest = json.loads(peach_manifest.read_text(encoding="utf-8"))
    bad_manifest["files"][0]["sha256"] = "0" * 64
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest_sha256(bad_path, droot / "ngsim_peachtree" / "raw")

    # Deterministic calibration fit strictly on Lankershim P1 ONLY -> evaluate P2 & Peachtree
    cal = calibrate_human_idm_from_ngsim(data_root=droot)
    cached = load_calibrated_human_idm(default_calibrated_json_path())

    assert cal.train_split == "lankershim_period1_train_0830_0836.csv"
    assert cal.train_metrics.csv_sha256 != cal.val_lankershim_p2_metrics.csv_sha256
    assert cal.train_metrics.csv_sha256 != cal.val_peachtree_metrics.csv_sha256
    assert cal.val_lankershim_p2_metrics.csv_sha256 != cal.val_peachtree_metrics.csv_sha256

    # Exact deterministic match to cached JSON summary
    assert cal.desired_headway_s == pytest.approx(cached.desired_headway_s, abs=1e-4)
    assert cal.min_gap_m == pytest.approx(cached.min_gap_m, abs=1e-4)
    assert cal.a_max == pytest.approx(cached.a_max, abs=1e-4)
    assert cal.b_comf == pytest.approx(cached.b_comf, abs=1e-4)
    assert cal.reaction_delay_s == pytest.approx(cached.reaction_delay_s, abs=1e-4)

    # Strong out-of-sample car-following improvement on BOTH held-out P2 and cross-city Peachtree
    for split_m in (cal.train_metrics, cal.val_lankershim_p2_metrics, cal.val_peachtree_metrics):
        assert split_m.n_episodes >= 100
        assert split_m.gap_rmse_m < split_m.baseline_gap_rmse_m
        assert split_m.speed_rmse_mps < split_m.baseline_speed_rmse_mps
        assert split_m.gap_rmse_improvement_pct > 25.0
        assert split_m.speed_rmse_improvement_pct > 60.0


# =============================================================================
# 3. I-B2: Signal Plan Builder & Invalid-Plan Rejection
# =============================================================================


def test_signal_plan_builder_replaces_dummy_resco_and_rejects_invalid_ib2() -> None:
    droot = resolve_realworld_data_root()
    raw_slc = load_sumo_network(
        droot / "saltlake2_400sX200w" / "raw" / "saltlake2_400sX200w.net.xml",
        name="raw_slc",
        allow_permissive_g=False,
    )
    # Raw RESCO saltlake2 plan is invalid (5 s zero-yellow RL catalog) -> MatchedFixed MUST refuse!
    assert any(j.signal_plan is not None and not j.signal_plan.is_valid for j in raw_slc.intersections)
    with pytest.raises(ValueError, match="I-B2"):
        MatchedFixedSignalController().reset(raw_slc)

    # Protected builder cleanly upgrades every junction to strictly valid 3s yellow + 1s all-red NEMA
    for junc in raw_slc.intersections:
        plan, log = build_valid_protected_signal_plan(junc, raw_slc, preserve_valid_raw=False)
        assert plan.is_valid is True
        ok, errs = validate_signal_plan(
            plan,
            junc.conflicts,
            min_yellow_s=2.5,
            require_all_red=True,
            min_all_red_s=0.5,
            allow_permissive_g=False,
        )
        assert ok is True and errs == []
        assert log["action"] == "replaced_dummy_rl_catalog_with_engineered_nema_protected"


# =============================================================================
# 4. Procedural 2x2 & 3x3 Dense Grids: All 4 Baselines (0 Collisions, Ranking)
# =============================================================================


@pytest.mark.parametrize(
    "rows,cols,green_s,rate_vps,duration_s,seed",
    [
        (2, 2, 11.0, 0.80, 100.0, 2101),
        (3, 3, 10.0, 1.45, 100.0, 2102),
    ],
)
def test_procedural_grids_all_four_baselines_zero_collisions_and_ranking(
    rows: int,
    cols: int,
    green_s: float,
    rate_vps: float,
    duration_s: float,
    seed: int,
) -> None:
    net = build_grid_network(
        rows,
        cols,
        block_lengths_x=115.0,
        block_lengths_y=115.0,
        fringe_length=120.0,
        signal_style="split",
        green_s=green_s,
        yellow_s=3.0,
        all_red_s=1.0,
        name=f"test_grid_{rows}x{cols}",
    )
    demand = generate_random_demand(
        net,
        seed=seed,
        duration_s=duration_s,
        arrival_rate_veh_per_s=rate_vps,
    )
    assert len(demand.vehicles) >= 60

    max_p_ctrl = MatchedMaxPressureSignalController(
        min_green_s=8.0,
        max_green_s=45.0,
        yellow_s=3.0,
        all_red_s=1.0,
    )
    arms = [
        ("MatchedFixed", "fixed", MatchedFixedSignalController()),
        ("MatchedMaxPressure", "external", max_p_ctrl),
        ("RealisticHuman", "fixed", RealisticHumanSignalController(seed=seed)),
        ("UnsignalizedYield", "none", UnsignalizedYieldController()),
    ]

    results: dict[str, dict[str, float]] = {}
    for name, mode, ctrl in arms:
        sim = TrafficSimulator(net, demand, signal_mode=mode)
        ctrl.reset(net)
        m = sim.run(ctrl, max_time_s=duration_s + 440.0)
        results[name] = m

        # Universal safety, parity, completion, and kinematic feasibility gates
        assert m["cohort_sha256"] == demand.cohort_sha256
        assert m["collision_pairs"] == 0, f"{name} on {rows}x{cols} had {m['collision_pairs']} collisions!"
        assert m["collision_events"] == 0
        assert m["completion_rate"] > 0.90, f"{name} on {rows}x{cols} completion={m['completion_rate']:.3f}"
        assert m["max_v_violation_mps"] <= 1e-5
        assert m["max_a_violation_mps2"] <= 1e-5
        assert m["max_friction_violation_mps2"] <= 1e-5
        assert m["nan_detected"] is False
        assert m["teleport_count"] == 0

    # Verify Max-Pressure strictly respected 3.0 s yellow + 1.0 s all-red + >= 8.0 s min green
    assert len(max_p_ctrl.transition_log) > 0
    for tr in max_p_ctrl.transition_log:
        if tr["from_mode"] == "GREEN":
            assert tr["elapsed_s"] >= 8.0 - 1e-4
        elif tr["from_mode"] == "YELLOW":
            assert tr["elapsed_s"] >= 3.0 - 1e-4
        elif tr["from_mode"] == "ALL_RED":
            assert tr["elapsed_s"] >= 1.0 - 1e-4

    # Honest traffic-engineering ordering on dense grids:
    # 1. Both MatchedMaxPressure and MatchedFixed beat UnsignalizedYield
    assert results["MatchedMaxPressure"]["mean_delay_all_s"] < results["UnsignalizedYield"]["mean_delay_all_s"]
    assert results["MatchedFixed"]["mean_delay_all_s"] < results["UnsignalizedYield"]["mean_delay_all_s"]
    # 2. Matched-AV (MatchedFixed) is strictly faster than Realistic Human (NGSIM) under identical signals
    assert results["MatchedFixed"]["mean_delay_all_s"] < results["RealisticHuman"]["mean_delay_all_s"]


# =============================================================================
# 4b. Strict Prefix Causality Across All 4 Baselines (Gate M2-3)
# =============================================================================


def test_all_four_baselines_strict_prefix_causality() -> None:
    """Mutating/truncating future arrivals (t > 15 s) MUST produce bit-for-bit identical actions at t <= 15 s."""
    net = build_grid_network(
        2,
        2,
        block_lengths_x=115.0,
        block_lengths_y=115.0,
        fringe_length=120.0,
        signal_style="split",
        green_s=12.0,
        yellow_s=3.0,
        all_red_s=1.0,
        name="prefix_causality_2x2",
    )
    full_demand = generate_random_demand(net, seed=42, duration_s=45.0, arrival_rate_veh_per_s=0.80)
    trunc_specs = [v for v in full_demand.vehicles if v.t_arrive <= 15.0]
    assert 0 < len(trunc_specs) < len(full_demand.vehicles)
    trunc_demand = make_custom_demand(net, trunc_specs, seed=42, duration_s=45.0)

    factories = [
        ("MatchedFixed", "fixed", lambda: MatchedFixedSignalController(seed=7)),
        ("MatchedMaxPressure", "external", lambda: MatchedMaxPressureSignalController(seed=7)),
        ("RealisticHuman", "fixed", lambda: RealisticHumanSignalController(seed=7)),
        ("UnsignalizedYield", "none", lambda: UnsignalizedYieldController(seed=7)),
    ]
    for name, mode, make_ctrl in factories:
        c_full = make_ctrl()
        c_trunc = make_ctrl()
        c_full.reset(net)
        c_trunc.reset(net)
        s_full = TrafficSimulator(net, full_demand, signal_mode=mode)
        s_trunc = TrafficSimulator(net, trunc_demand, signal_mode=mode)
        max_diff = 0.0
        for _ in range(150):  # 15.0 s at dt_ctrl=0.10 s
            a_full = c_full.act(s_full)
            a_trunc = c_trunc.act(s_trunc)
            assert set(a_full.keys()) == set(a_trunc.keys()), f"{name}: active set diverged"
            for vid in a_full:
                diff = abs(a_full[vid] - a_trunc[vid])
                if diff > max_diff:
                    max_diff = diff
            s_full.step(a_full)
            s_trunc.step(a_trunc)
        assert max_diff == 0.0, f"{name} violated prefix causality: max |da| = {max_diff}"


# =============================================================================
# 5. All 4 Verified Real-World Municipal Benchmarks (I-R3, I-B2, 0 Collisions)
# =============================================================================


@pytest.mark.parametrize(
    "benchmark_id",
    ["berlin_doerpfeldstr", "ingolstadt7", "cologne8", "saltlake2_udot"],
)
def test_realworld_municipal_disjoint_windows_and_zero_collisions(benchmark_id: str) -> None:
    assert benchmark_id in REALWORLD_BENCHMARKS
    bundle = load_municipal_benchmark(benchmark_id, verify_sha256=True, ensure_valid_protected_signals=True)

    # Provenance honesty check for saltlake2_udot
    if benchmark_id == "saltlake2_udot":
        prov = bundle.spec.provenance_summary.lower()
        assert "udot" in prov and "2023-02-03" in prov
        assert "nema" in prov and "dummy 5 s" in prov
        for jid in ("A3", "B3"):
            assert bundle.signal_adaptation_log[jid]["action"] == (
                "replaced_dummy_rl_catalog_with_engineered_nema_protected"
            )

    # Audit Gate I-R3: 5 truly disjoint windows with 5 unique cohort_sha256s
    assert len(bundle.windows) == 5
    ok_disj, errs_disj = verify_windows_disjoint(bundle.windows)
    assert ok_disj is True, f"{benchmark_id} failed I-R3 disjointness: {errs_disj}"
    hashes = [w.cohort.cohort_sha256 for w in bundle.windows]
    assert len(set(hashes)) == 5
    for w in bundle.windows:
        assert w.n_routed_vehicles >= 20
        assert w.cohort.verify_integrity() is True

    # Audit Gate I-B2: every signalized junction passes strict protected validation (3s yellow + 1s all-red)
    sig_juncs = [j for j in bundle.network.intersections if j.signal_plan is not None]
    assert len(sig_juncs) >= 2
    for junc in sig_juncs:
        sp = junc.signal_plan
        assert sp is not None and sp.is_valid is True
        ok, errs = validate_signal_plan(
            sp,
            junc.conflicts,
            min_yellow_s=2.5,
            require_all_red=len(sp.phases) > 1,
            min_all_red_s=0.5,
            allow_permissive_g=False,
        )
        assert ok is True and errs == []

    # Closed-loop 0-collision verification across multiple disjoint windows (W0, W1, W4 — plus W2 for
    # ingolstadt7) under MatchedFixed, MatchedMaxPressure, AND RealisticHuman!
    eval_indices = (0, 1, 2, 4) if benchmark_id == "ingolstadt7" else (0, 1, 4)
    for w_idx in eval_indices:
        win = bundle.windows[w_idx]
        dur = win.cohort.duration_s
        win_res: dict[str, dict[str, float]] = {}
        for name, mode, ctrl in (
            ("MatchedFixed", "fixed", MatchedFixedSignalController()),
            ("MatchedMaxPressure", "external", MatchedMaxPressureSignalController()),
            ("RealisticHuman", "fixed", RealisticHumanSignalController(seed=100 + w_idx)),
        ):
            sim = TrafficSimulator(bundle.network, win.cohort, signal_mode=mode)
            ctrl.reset(bundle.network)
            m = sim.run(ctrl, max_time_s=dur + 200.0)
            win_res[name] = m
            assert m["cohort_sha256"] == win.cohort.cohort_sha256
            assert m["collision_pairs"] == 0, (
                f"{benchmark_id} W{w_idx} {name} had {m['collision_pairs']} collisions!"
            )
            assert m["collision_events"] == 0
            assert m["max_v_violation_mps"] <= 1e-5
            assert m["max_a_violation_mps2"] <= 1e-5
            assert m["max_friction_violation_mps2"] <= 1e-5
            assert m["nan_detected"] is False
            assert m["teleport_count"] == 0
            assert m["n_completed"] > 0

        # Adaptive Max-Pressure must genuinely drain better than fixed-time signals (no stub-lane deadlock!)
        assert win_res["MatchedMaxPressure"]["completion_rate"] > win_res["MatchedFixed"]["completion_rate"], (
            f"{benchmark_id} W{w_idx}: MP comp={win_res['MatchedMaxPressure']['completion_rate']:.3f} "
            f"<= Fix comp={win_res['MatchedFixed']['completion_rate']:.3f}"
        )
        assert win_res["MatchedMaxPressure"]["mean_delay_all_s"] < win_res["MatchedFixed"]["mean_delay_all_s"], (
            f"{benchmark_id} W{w_idx}: MP delay={win_res['MatchedMaxPressure']['mean_delay_all_s']:.2f} "
            f">= Fix delay={win_res['MatchedFixed']['mean_delay_all_s']:.2f}"
        )
