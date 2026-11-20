"""Unit & integration tests for Stage 7 visualization bridge, 2D diagnostics, and Phase 2 yield parity."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch

from nextgen.baselines.signals import (
    MatchedFixedSignalController,
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
)
from nextgen.dbn.neural_updater import UnlearnedPriorDBN
from nextgen.env.demand import generate_random_demand
from nextgen.env.network import build_grid_network
from nextgen.env.pedestrians import generate_pedestrian_demand
from nextgen.env.simulator import TrafficSimulator
from nextgen.policy.coordinator import EmergentDBNCoordinator
from nextgen.policy.meu import MEUConfig
from nextgen.policy.weaving_policy import DBNWeavingPolicy
from nextgen.viz.blender_bridge import (
    NextGenBlenderExportConfig,
    build_blender_city_scene,
    compose_split_screen_image,
    export_nextgen_blender_package,
    load_blender_render_engine,
    select_synchronized_split_window,
    verify_nextgen_package_fidelity,
)
from nextgen.viz.diagnostics_2d import (
    plot_fig1_upstream_weaving_spacetime,
    plot_fig2_dbn_structure_and_posteriors,
    plot_fig3_worst_case_clearance_audit,
    plot_fig4_phase2_pedestrian_comparison,
)
from nextgen.viz.phase2_zeroshot import (
    SignalPedestrianYieldWrapper,
    run_phase2_episode_with_audit,
)
from nextgen.viz.run_stage7_viz import _InspectingDBNCoordinator, _run_phase1_traced_episode


def test_zero_legacy_swarm_control_imports() -> None:
    """Verify `nextgen.viz` and standalone Blender engine loader NEVER import `swarm.control`."""
    bmod = load_blender_render_engine()
    assert hasattr(bmod, "render_blender_scene")
    assert hasattr(bmod, "BlenderRenderConfig")
    assert hasattr(bmod, "encode_png_sequence_to_mp4")
    assert hasattr(bmod, "extract_mp4_sample_frames")

    bad_mods = [m for m in sys.modules if m == "swarm" or m.startswith("swarm.control") or m.startswith("swarm.pipelines")]
    assert not bad_mods, f"Forbidden legacy swarm imports detected: {bad_mods}"


def test_blender_bridge_phase1_and_signalized_exact_knot_fidelity(tmp_path: Path) -> None:
    """Verify exact 0.0 m knot pass-through, exact trace_sha256 binding, DBN arcs, & signal schemas."""
    torch.set_num_threads(2)
    net = build_grid_network(1, 1, fringe_length=95.0, name="test_grid1x1")
    demand = generate_random_demand(net, seed=101, duration_s=24.0, arrival_rate_veh_per_s=0.65)

    # 1. Phase 1 signal-free DBN rollout with snapshots
    dbn_ctrl = EmergentDBNCoordinator(
        UnlearnedPriorDBN(),
        DBNWeavingPolicy(),
        mode="meu",
        meu_config=MEUConfig(gamma_dev=0.0),
        record_snapshots=True,
    )
    tr_dbn, _ = _run_phase1_traced_episode(
        net, demand, policy_name="neural_dbn_meu", controller=dbn_ctrl, signal_mode="none", max_time_s=60.0
    )

    pkg_path = tmp_path / "phase1_pkg.json"
    pkg = export_nextgen_blender_package(
        tr_dbn,
        net,
        dbn_snapshots=dbn_ctrl.snapshots,
        config=NextGenBlenderExportConfig(
            target_fps=24,
            clip_duration_s=10.0,
            include_dbn_arcs=True,
            min_dbn_omega=0.10,
            is_signal_free=True,
            policy_name="neural_dbn_meu",
        ),
        output_json_path=pkg_path,
    )
    assert pkg_path.is_file()
    fid = verify_nextgen_package_fidelity(tr_dbn, pkg)
    assert fid["max_pos_err_m"] == 0.0
    assert fid["max_dim_err_m"] == 0.0
    assert fid["evaluated_vehicle_knots"] > 10

    # Strict audit hash & metric binding (I-V1 / I-V2)
    ab = pkg["audit_binding"]
    assert ab["trace_sha256"] == tr_dbn["trace_sha256"]
    assert ab["cohort_sha256"] == demand.cohort_sha256
    assert ab["seed"] == 101
    assert ab["policy_name"] == "neural_dbn_meu"
    assert ab["collision_pairs"] == tr_dbn["metrics"]["collision_pairs"]

    # Signal-free invariants & live DBN Bezier arcs
    assert pkg["is_signal_free"] is True
    assert pkg["scene"]["signals"] == []
    assert pkg["scene"]["stop_bars"] == []
    assert pkg["tls_by_frame"] == []
    assert len(pkg["scene"]["buildings"]) >= 4
    assert len(pkg["scene"]["crosswalks"]) == 4
    total_arcs = sum(len(fr["arcs"]) for fr in pkg["dbn_arcs_by_frame"])
    assert total_arcs > 0, "Expected live DBN arcs extracted from coordinator snapshots."
    sample_arc = next(arc for fr in pkg["dbn_arcs_by_frame"] for arc in fr["arcs"])
    for k in ("p0", "p1", "p2", "p3", "omega", "p_conflict", "src", "dst"):
        assert k in sample_arc

    # 2. Signalized twin package & synchronized split window
    sig_ctrl = RealisticHumanSignalController(seed=101)
    tr_sig, _ = _run_phase1_traced_episode(
        net, demand, policy_name="signal_human_realistic", controller=sig_ctrl, signal_mode="fixed", max_time_s=90.0
    )
    scene_sig = build_blender_city_scene(net, is_signal_free=False)
    split_win = select_synchronized_split_window(tr_sig, tr_dbn, net, scene_sig, clip_duration_s=8.0)
    pkg_sig = export_nextgen_blender_package(
        tr_sig,
        net,
        config=NextGenBlenderExportConfig(
            target_fps=24,
            clip_duration_s=8.0,
            t_start_s=split_win["recommended_window"]["t_start_s"],
            t_end_s=split_win["recommended_window"]["t_end_s"],
            focus_junction_id=split_win["junction_id"],
            include_dbn_arcs=False,
            is_signal_free=False,
            is_av_fleet=False,
            policy_name="signal_human_realistic",
        ),
        city_scene_override=scene_sig,
    )
    assert pkg_sig["is_signal_free"] is False
    assert len(pkg_sig["scene"]["signals"]) == 4
    assert len(pkg_sig["scene"]["stop_bars"]) == 4
    assert len(pkg_sig["tls_by_frame"]) == pkg_sig["frame_count"]
    assert pkg_sig["fidelity_audit"]["max_pos_err_m"] == 0.0
    assert pkg_sig["audit_binding"]["cohort_sha256"] == pkg["audit_binding"]["cohort_sha256"]


def test_blender_bridge_phase2_pedestrians_and_split_compositor() -> None:
    """Verify Phase 2 pedestrian tracks, exact ped knot pass-through, PEDESTRIAN arcs, and split composite."""
    torch.set_num_threads(2)
    net = build_grid_network(1, 1, fringe_length=95.0, name="test_grid1x1_p2")
    demand = generate_random_demand(net, seed=202, duration_s=22.0, arrival_rate_veh_per_s=0.55)
    peds = generate_pedestrian_demand(net, seed=202, duration_s=22.0, arrival_rate_per_junction_s=0.35)

    ctrl = EmergentDBNCoordinator(
        UnlearnedPriorDBN(),
        DBNWeavingPolicy(),
        mode="meu",
        meu_config=MEUConfig(gamma_dev=0.0),
        record_snapshots=True,
    )
    metrics, tr_p2, _ = run_phase2_episode_with_audit(
        net,
        demand,
        peds,
        policy_name="neural_dbn_meu",
        controller=ctrl,
        signal_mode="none",
        ped_mode="lightless_curb_assertive",
        max_time_s=65.0,
        record_trace=True,
    )
    assert tr_p2 is not None
    assert metrics["ped_collision_pairs"] == 0

    pkg = export_nextgen_blender_package(
        tr_p2,
        net,
        dbn_snapshots=ctrl.snapshots,
        config=NextGenBlenderExportConfig(
            target_fps=24,
            clip_duration_s=12.0,
            include_dbn_arcs=True,
            min_dbn_omega=0.10,
            prefer_pedestrians=True,
            policy_name="neural_dbn_meu_phase2",
        ),
    )
    assert len(pkg["pedestrians"]) > 0
    assert pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
    assert pkg["fidelity_audit"]["max_ped_pos_err_m"] == 0.0
    assert pkg["audit_binding"]["ped_cohort_sha256"] == peds.ped_cohort_sha256
    assert any(
        arc["edge_type"] == "PEDESTRIAN"
        for fr in pkg["dbn_arcs_by_frame"]
        for arc in fr["arcs"]
    ), "Expected live PEDESTRIAN causal DBN arcs in Phase 2 Blender package."

    # Verify split-screen PIL compositor dimensions
    left_im = Image.new("RGB", (640, 720), (40, 60, 80))
    right_im = Image.new("RGB", (640, 720), (80, 120, 90))
    comp = compose_split_screen_image(left_im, right_im, subtitle_left="L", subtitle_right="R")
    assert comp.size == (1280, 720)


def test_signal_pedestrian_yield_wrapper_zero_collisions() -> None:
    """Verify fair MUTCD crosswalk yield wrapper achieves 0 veh-veh & 0 veh-ped collisions on all 3 signals."""
    net = build_grid_network(1, 1, fringe_length=95.0, name="test_grid1x1_sig_ped")
    demand = generate_random_demand(net, seed=303, duration_s=40.0, arrival_rate_veh_per_s=0.55)
    peds = generate_pedestrian_demand(net, seed=303, duration_s=40.0, arrival_rate_per_junction_s=0.25)

    controllers = [
        ("signal_matched_maxpressure_ped", SignalPedestrianYieldWrapper(MatchedMaxPressureSignalController(seed=303)), "external"),
        ("signal_matched_fixed_ped", SignalPedestrianYieldWrapper(MatchedFixedSignalController(seed=303)), "fixed"),
        ("signal_human_realistic_ped", SignalPedestrianYieldWrapper(RealisticHumanSignalController(seed=303)), "fixed"),
    ]
    for pname, ctrl, sig_mode in controllers:
        metrics, _, _ = run_phase2_episode_with_audit(
            net,
            demand,
            peds,
            policy_name=pname,
            controller=ctrl,
            signal_mode=sig_mode,
            ped_mode="signalized_walk",
            max_time_s=180.0,
            record_trace=False,
        )
        assert metrics["cohort_sha256"] == demand.cohort_sha256
        assert metrics["ped_cohort_sha256"] == peds.ped_cohort_sha256
        assert metrics["collision_pairs"] == 0, f"{pname} had veh-veh collisions: {metrics}"
        assert metrics["ped_collision_pairs"] == 0, f"{pname} had veh-ped collisions: {metrics}"
        assert metrics["min_ped_clearance_m"] > 0.0
        assert metrics["ped_completion_rate"] == 1.0


def test_diagnostics_2d_generates_all_four_figures(tmp_path: Path) -> None:
    """Verify all 4 publication-grade 2D figures render cleanly and return valid audit metadata."""
    torch.set_num_threads(2)
    net = build_grid_network(1, 1, fringe_length=95.0, name="test_grid1x1_figs")
    demand = generate_random_demand(net, seed=404, duration_s=28.0, arrival_rate_veh_per_s=0.70)
    peds = generate_pedestrian_demand(net, seed=404, duration_s=28.0, arrival_rate_per_junction_s=0.30)

    dbn_ctrl = _InspectingDBNCoordinator(
        UnlearnedPriorDBN(),
        DBNWeavingPolicy(),
        mode="meu",
        meu_config=MEUConfig(gamma_dev=0.0),
        record_snapshots=True,
    )
    tr_dbn, audit_p1 = _run_phase1_traced_episode(
        net, demand, policy_name="neural_dbn_meu", controller=dbn_ctrl, signal_mode="none", max_time_s=70.0
    )
    tr_mp, _ = _run_phase1_traced_episode(
        net, demand, policy_name="signal_matched_maxpressure", controller=MatchedMaxPressureSignalController(seed=404), signal_mode="external", max_time_s=95.0
    )
    tr_hm, _ = _run_phase1_traced_episode(
        net, demand, policy_name="signal_human_realistic", controller=RealisticHumanSignalController(seed=404), signal_mode="fixed", max_time_s=110.0
    )

    p2_ctrl = EmergentDBNCoordinator(
        UnlearnedPriorDBN(),
        DBNWeavingPolicy(),
        mode="meu",
        meu_config=MEUConfig(gamma_dev=0.0),
    )
    _, tr_p2, audit_p2 = run_phase2_episode_with_audit(
        net,
        demand,
        peds,
        policy_name="neural_dbn_meu",
        controller=p2_ctrl,
        signal_mode="none",
        ped_mode="lightless_curb_assertive",
        max_time_s=75.0,
        record_trace=True,
    )
    assert tr_p2 is not None
    assert dbn_ctrl.best_dbn_moment is not None
    moment = dict(dbn_ctrl.best_dbn_moment)
    moment["trace_sha256"] = tr_dbn["trace_sha256"]

    f1 = tmp_path / "fig1.png"
    f2 = tmp_path / "fig2.png"
    f3 = tmp_path / "fig3.png"
    f4 = tmp_path / "fig4.png"

    m1 = plot_fig1_upstream_weaving_spacetime(net, tr_dbn, tr_mp, tr_hm, f1)
    m2 = plot_fig2_dbn_structure_and_posteriors(net, moment, f2)
    m3 = plot_fig3_worst_case_clearance_audit(net, tr_dbn, audit_p1, tr_p2, audit_p2, f3)

    # Synthetic minimal Phase 2 results payload matching exact schema for Fig 4 unit check
    def _stat(v: float) -> dict[str, float]:
        return {"mean": v, "std": 0.1, "ci95": 0.2, "min": v - 0.1, "max": v + 0.1}

    mock_p2: dict[str, Any] = {
        "topology": "test_grid1x1_figs",
        "seeds": [5000, 5001],
        "veh_rate": 0.75,
        "ped_rate": 0.15,
        "summary_by_policy": {
            "neural_dbn_meu": {
                "mean_delay_all_s": _stat(4.0), "ped_mean_wait_s": _stat(0.55), "ped_p95_wait_s": _stat(0.60),
                "nonstop_rate": _stat(0.85), "total_veh_collision_pairs": 0, "total_ped_collision_pairs": 0,
            },
            "signal_matched_maxpressure_ped": {
                "mean_delay_all_s": _stat(26.0), "ped_mean_wait_s": _stat(6.2), "ped_p95_wait_s": _stat(22.0),
                "nonstop_rate": _stat(0.24), "total_veh_collision_pairs": 0, "total_ped_collision_pairs": 0,
            },
            "signal_matched_fixed_ped": {
                "mean_delay_all_s": _stat(55.0), "ped_mean_wait_s": _stat(13.5), "ped_p95_wait_s": _stat(38.0),
                "nonstop_rate": _stat(0.08), "total_veh_collision_pairs": 0, "total_ped_collision_pairs": 0,
            },
            "signal_human_realistic_ped": {
                "mean_delay_all_s": _stat(70.0), "ped_mean_wait_s": _stat(13.7), "ped_p95_wait_s": _stat(39.0),
                "nonstop_rate": _stat(0.03), "total_veh_collision_pairs": 0, "total_ped_collision_pairs": 0,
            },
            "ablation_empty_edges": {
                "mean_delay_all_s": _stat(0.8), "ped_mean_wait_s": _stat(0.6), "ped_p95_wait_s": _stat(0.7),
                "nonstop_rate": _stat(0.99), "total_veh_collision_pairs": 14, "total_ped_collision_pairs": 9,
            },
        },
        "paired_vs_neural_dbn_meu": {
            "signal_matched_maxpressure_ped": {"veh_delay_reduction_pct": 84.6, "ped_wait_reduction_pct": 91.1},
            "signal_human_realistic_ped": {"veh_delay_reduction_pct": 94.3, "ped_wait_reduction_pct": 96.0},
        },
        "per_seed": {
            str(s): {
                "policies": {
                    k: {"mean_delay_all_s": 5.0, "nonstop_rate": 0.5}
                    for k in (
                        "neural_dbn_meu", "signal_matched_maxpressure_ped",
                        "signal_matched_fixed_ped", "signal_human_realistic_ped", "ablation_empty_edges",
                    )
                }
            }
            for s in (5000, 5001)
        },
    }
    m4 = plot_fig4_phase2_pedestrian_comparison(mock_p2, f4, results_json_sha256="abcdef0123456789")

    for fp in (f1, f2, f3, f4):
        assert fp.is_file() and fp.stat().st_size > 30_000
        with Image.open(fp) as im:
            assert im.width >= 2000 and im.height >= 1200
    assert m1["dbn_trace_sha256"] == tr_dbn["trace_sha256"]
    assert m2["n_nodes"] >= 4
    assert m3["phase1_trace_sha256"] == tr_dbn["trace_sha256"]
    assert m4["results_json_sha256"] == "abcdef0123456789"
