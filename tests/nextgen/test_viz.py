"""Unit & integration tests for Stage 7 visualization bridge, 2D diagnostics, and Phase 2 yield parity."""

from __future__ import annotations

from pathlib import Path
import subprocess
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
    compute_live_trace_hud_timeline,
    export_nextgen_blender_package,
    load_blender_render_engine,
    overlay_single_view_hud_image,
    select_city_corridor_window,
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

    # Verify in a clean isolated Python interpreter so collecting legacy tests in the same pytest run never pollutes sys.modules
    code = (
        "import sys; "
        "import nextgen.viz.blender_bridge as bb; "
        "import nextgen.viz.run_stage7_viz; "
        "bb.load_blender_render_engine(); "
        "bad = [m for m in sys.modules if m == 'swarm' or m.startswith('swarm.control') or m.startswith('swarm.pipelines')]; "
        "assert not bad, f'Forbidden legacy swarm imports detected: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Isolated import firewall failed:\n{proc.stderr}"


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


def test_cinema_camera_presets_corridor_solver_and_24s_defaults(tmp_path: Path) -> None:
    """Verify 24s defaults, new camera presets, multi-junction corridor solver, lane arrows, and 0.0 m fidelity."""
    torch.set_num_threads(2)
    bmod = load_blender_render_engine()
    for preset in ("cinematic_approach_weave", "city_corridor_overview", "split_screen_twin", "intersection_aerial_study"):
        assert preset in bmod.VALID_RENDER_CAMERAS
    assert NextGenBlenderExportConfig().clip_duration_s == 24.0

    # 2x2 multi-intersection grid to exercise multi-intersection corridor overview & approach solvers
    net = build_grid_network(
        2, 2, block_lengths_x=110.0, block_lengths_y=115.0, fringe_length=95.0, name="test_grid2x2_cinema"
    )
    demand = generate_random_demand(net, seed=707, duration_s=34.0, arrival_rate_veh_per_s=0.65)
    dbn_ctrl = EmergentDBNCoordinator(
        UnlearnedPriorDBN(),
        DBNWeavingPolicy(),
        mode="meu",
        meu_config=MEUConfig(gamma_dev=0.0),
        record_snapshots=True,
    )
    tr_dbn, _ = _run_phase1_traced_episode(
        net, demand, policy_name="neural_dbn_meu", controller=dbn_ctrl, signal_mode="none", max_time_s=85.0
    )

    scene_free = build_blender_city_scene(net, is_signal_free=True)
    assert len(scene_free["lane_arrows"]) > 0
    assert len(scene_free["benches"]) > 0
    assert len(scene_free["shrubs"]) > 0

    # 1. Hero approach weave 24s continuous clip (32-38 deg elevation + exact 0.0 m knot fidelity)
    pkg_app = export_nextgen_blender_package(
        tr_dbn,
        net,
        dbn_snapshots=dbn_ctrl.snapshots,
        config=NextGenBlenderExportConfig(
            target_fps=24,
            clip_duration_s=24.0,
            camera_mode="approach",
            include_dbn_arcs=True,
            min_dbn_omega=0.10,
            policy_name="neural_dbn_meu",
        ),
        city_scene_override=scene_free,
    )
    assert pkg_app["frame_count"] == 576
    assert pkg_app["fidelity_audit"]["max_pos_err_m"] == 0.0
    assert pkg_app["fidelity_audit"]["max_dim_err_m"] == 0.0
    elev_app = float(pkg_app["hero_focus"]["approach_elevation_deg"])
    assert 32.0 <= elev_app <= 38.0, f"Approach elevation {elev_app} outside [32, 38] deg!"

    # 2. Multi-intersection city corridor overview spanning >= 2 adjacent intersections
    cor_focus = select_city_corridor_window(tr_dbn, net, scene_free, clip_duration_s=24.0)
    assert len(cor_focus["corridor_junction_ids"]) >= 2
    pkg_cor = export_nextgen_blender_package(
        tr_dbn,
        net,
        dbn_snapshots=dbn_ctrl.snapshots,
        config=NextGenBlenderExportConfig(
            target_fps=24,
            clip_duration_s=24.0,
            camera_mode="corridor",
            include_dbn_arcs=True,
            min_dbn_omega=0.10,
            policy_name="neural_dbn_meu",
        ),
        city_scene_override=scene_free,
    )
    assert pkg_cor["fidelity_audit"]["max_pos_err_m"] == 0.0
    assert len(pkg_cor["hero_focus"]["corridor_junction_ids"]) >= 2

    # 3. Synchronized split-screen solver in [34, 38] deg elevation
    sig_ctrl = RealisticHumanSignalController(seed=707)
    tr_sig, _ = _run_phase1_traced_episode(
        net, demand, policy_name="signal_human_realistic", controller=sig_ctrl, signal_mode="fixed", max_time_s=110.0
    )
    split_f = select_synchronized_split_window(tr_sig, tr_dbn, net, scene_free, clip_duration_s=24.0)
    elev_sp = float(split_f["split_elevation_deg"])
    assert 34.0 <= elev_sp <= 38.0, f"Split elevation {elev_sp} outside [34, 38] deg!"

    # 4. Fast Blender Metal smoke render across ALL 3 new camera presets
    for preset, pkg_src in (
        ("cinematic_approach_weave", pkg_app),
        ("city_corridor_overview", pkg_cor),
        ("split_screen_twin", pkg_app),
    ):
        man = bmod.render_blender_scene(
            pkg_src,
            tmp_path / f"smoke_{preset}",
            config=bmod.BlenderRenderConfig(
                camera_preset=preset,
                resolution_x=320,
                resolution_y=180,
                samples=4,
                still_samples=6,
                render_video=False,
                render_stills=True,
                still_frames=(1,),
                show_dbn_arcs=(preset != "split_screen_twin"),
            ),
        )
        assert len(man["still_paths"]) == 1
        with Image.open(man["still_paths"][0]) as im:
            assert im.size == (320, 180)
            assert float(np.asarray(im, dtype=np.float32).std()) > 5.0


def test_live_hud_trace_grounding_and_dynamic_collision_honesty() -> None:
    """Verify HUD telemetry is 100% trace-grounded (I-V2), bound to trace_sha256, and NEVER hardcodes 0 collisions."""
    frames = []
    for k in range(101):
        t = round(0.1 * k, 4)
        vehs = []
        # veh_0 runs t=0..4.0 (never stops), veh_1 runs t=1.0..8.0 (stops at t=3.0..4.0)
        if t <= 4.0 + 1e-6:
            vehs.append({"id": "veh_0", "x": 10.0 * t, "y": 0.0, "yaw": 0.0, "v": 10.0, "a": 0.0, "L": 4.5, "W": 1.85})
        if 1.0 - 1e-6 <= t <= 8.0 + 1e-6:
            v1 = 0.0 if 3.0 <= t <= 4.0 else 8.0
            vehs.append({"id": "veh_1", "x": 5.0 * t, "y": 4.0, "yaw": 0.0, "v": v1, "a": 0.0, "L": 4.5, "W": 1.85})
        peds = []
        if 2.0 - 1e-6 <= t <= 6.0 + 1e-6:
            st = "waiting_curb" if t < 3.0 - 1e-6 else "crossing"
            peds.append({"id": "ped_0", "x": 20.0, "y": 0.0, "yaw": 0.0, "v": 0.0 if st == "waiting_curb" else 1.2, "state": st})
        frames.append({"t": t, "vehicles": vehs, "pedestrians": peds, "signal_free": True})

    fake_sha = "deadbeef" * 8
    trace_with_col = {
        "network_name": "synthetic_audit",
        "seed": 42,
        "dt_ctrl": 0.1,
        "trace_sha256": fake_sha,
        "frames_sha256": "12345678" * 8,
        "cohort_sha256": "abcdef01" * 8,
        "metrics": {
            "n_total": 2,
            "n_completed": 2,
            "mean_delay_all_s": 3.25,
            "nonstop_rate": 0.5,
            "collision_pairs": 1,
            "ped_total": 1,
            "ped_completed": 1,
            "ped_mean_wait_s": 1.0,
        },
        "collisions": [{"t": 5.0, "veh_i": "veh_0", "veh_j": "veh_1", "signed_dist_m": -0.2}],
        "ped_collisions": [],
        "frames": frames,
    }
    hud = compute_live_trace_hud_timeline(trace_with_col, [0.5, 3.5, 4.5, 5.5, 9.0], policy_name="audit_policy")
    assert hud["trace_sha256"] == fake_sha
    hf = hud["frames"]
    # Before t=4.0: 0 cleared, 0 collisions
    assert hf[0]["cleared_vehicles"] == 0 and hf[0]["live_total_collisions"] == 0 and hf[0]["live_nonstop_rate"] == 1.0
    # At t=3.5: veh_1 has stopped -> nonstop = 1/2 = 0.5, still 0 collisions
    assert hf[1]["live_nonstop_rate"] == 0.5 and hf[1]["live_total_collisions"] == 0
    # At t=4.5: veh_0 retired -> 1 cleared, still 0 collisions (collision occurs at t=5.0)
    assert hf[2]["cleared_vehicles"] == 1 and hf[2]["live_total_collisions"] == 0
    # At t=5.5: collision at t=5.0 MUST be reflected dynamically!
    assert hf[3]["live_total_collisions"] == 1 and hf[3]["live_veh_collisions"] == 1
    # At t=9.0: both vehicles cleared, ped_0 waited 1.0s at curb (10 steps * 0.1s)
    assert hf[4]["cleared_vehicles"] == 2
    assert hf[4]["ped_cleared"] == 1
    assert abs(hf[4]["live_ped_mean_wait_s"] - 1.0) <= 0.11

    # Verify PIL single-view & split-screen dark-glass HUD compositors render cleanly
    base = Image.new("RGB", (1280, 720), (140, 145, 150))
    ov_single = overlay_single_view_hud_image(
        base, hf[3], policy_label="Audit Policy", scenario_label="Synthetic", trace_sha256=fake_sha, show_dbn_legend=True
    )
    assert ov_single.size == (1280, 720)
    # Top HUD bar region must be darkened by frosted dark-glass backing
    assert float(np.asarray(ov_single)[14:52, 20:540].mean()) < 90.0

    half = Image.new("RGB", (640, 720), (140, 145, 150))
    ov_split = compose_split_screen_image(
        half, half, hud_left=hf[1], hud_right=hf[3], left_trace_sha256=fake_sha, right_trace_sha256=fake_sha
    )
    assert ov_split.size == (1280, 720)
    assert float(np.asarray(ov_split)[12:52, 20:540].mean()) < 90.0


def test_reuse_blender_manifest_guard(tmp_path: Path) -> None:
    """Verify --reuse-blender rejects mismatched camera_preset, hud, frame_count, corridor clip, or trace_sha256."""
    from nextgen.viz.run_stage7_viz import _verify_reusable_blender_manifest

    dummy_mp4 = tmp_path / "clip.mp4"
    dummy_mp4.write_bytes(b"fake-mp4")
    tr_p1 = {"trace_sha256": "a" * 64, "frames": [{"t": 0.0}, {"t": 60.0}]}
    tr_hum = {"trace_sha256": "b" * 64, "frames": [{"t": 0.0}, {"t": 60.0}]}
    tr_p2 = {"trace_sha256": "c" * 64, "frames": [{"t": 0.0}, {"t": 60.0}]}

    def _entry(cam: str, sha: str, *, hud: bool = True, frames: int = 576) -> dict:
        return {
            "video_path": str(dummy_mp4),
            "camera_preset": cam,
            "hud_enabled": hud,
            "frame_count": frames,
            "fps": 24,
            "resolution": [1280, 720],
            "audit_binding": {"trace_sha256": sha},
        }

    valid_bv = {
        "phase1_dbn_weave": _entry("cinematic_approach_weave", "a" * 64),
        "phase1_city_corridor_overview": _entry("city_corridor_overview", "a" * 64),
        "phase1_signal_vs_dbn_split": {
            "video_path": str(dummy_mp4),
            "camera_preset": "split_screen_twin",
            "hud_enabled": True,
            "frame_count": 576,
            "fps": 24,
            "resolution": [1280, 720],
            "left_audit_binding": {"trace_sha256": "b" * 64},
            "right_audit_binding": {"trace_sha256": "a" * 64},
        },
        "phase2_pedestrian_weave": _entry("cinematic_approach_weave", "c" * 64),
    }
    kw = dict(
        p1_dbn_trace=tr_p1,
        p1_hum_trace=tr_hum,
        p2_trace=tr_p2,
        camera_preset="cinematic_approach_weave",
        enable_hud=True,
        blender_clip_s=24.0,
        blender_fps=24,
        blender_res_x=1280,
        blender_res_y=720,
        include_corridor_overview=True,
    )
    assert _verify_reusable_blender_manifest(valid_bv, **kw) is True
    # Reject camera_preset mismatch (e.g. old intersection_aerial_study clips)
    assert _verify_reusable_blender_manifest(valid_bv, **{**kw, "camera_preset": "intersection_aerial_study"}) is False
    # Reject HUD toggle mismatch
    assert _verify_reusable_blender_manifest(valid_bv, **{**kw, "enable_hud": False}) is False
    # Reject clip length / frame_count mismatch (e.g. old 10s clips vs 24s request)
    assert _verify_reusable_blender_manifest(valid_bv, **{**kw, "blender_clip_s": 10.0}) is False
    # Reject missing corridor clip when include_corridor_overview=True, allow when False
    no_cor = {k: v for k, v in valid_bv.items() if k != "phase1_city_corridor_overview"}
    assert _verify_reusable_blender_manifest(no_cor, **kw) is False
    assert _verify_reusable_blender_manifest(no_cor, **{**kw, "include_corridor_overview": False}) is True


def test_v21_checkpoint_resolution_and_unified_horizon_defaults() -> None:
    """Verify V2.1 checkpoint/meta resolution and unified 420.0s Phase 1 horizon matching benchmark.py."""
    import inspect
    from nextgen.viz.run_stage7_viz import (
        _resolve_checkpoint_and_meta,
        _run_phase1_traced_episode,
        run_stage7_pipeline,
    )

    sig_ep = inspect.signature(_run_phase1_traced_episode)
    assert float(sig_ep.parameters["max_time_s"].default) == 420.0

    sig_pipe = inspect.signature(run_stage7_pipeline)
    assert float(sig_pipe.parameters["max_time_s"].default) == 420.0
    for param_name in ("dbn_checkpoint", "policy_checkpoint", "skip_phase2_benchmark", "v21_naming"):
        assert param_name in sig_pipe.parameters

    dbn_ckpt, dbn_meta = _resolve_checkpoint_and_meta("outputs/nextgen/models/dbn_updater_v21.pt")
    assert dbn_ckpt.is_file() and dbn_meta is not None and dbn_meta.is_file()
    pol_ckpt, pol_meta = _resolve_checkpoint_and_meta("outputs/nextgen/models/weaving_policy_v21.pt")
    assert pol_ckpt.is_file() and pol_meta is not None and pol_meta.is_file()


def test_multilane_city_scene_and_curb_signals() -> None:
    """Verify multi-lane Blender city scenes build enclosing junction hulls and place signal poles on curb lanes only."""
    net = build_grid_network(1, 1, lanes_per_direction=2, lane_width=3.2, fringe_length=90.0, name="test_ml_1x1")
    scene_sig = build_blender_city_scene(net, is_signal_free=False)
    assert len(scene_sig["junctions"]) == 1
    poly = scene_sig["junctions"][0]["polygon"]
    assert len(poly) >= 4
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    # All incoming lane endpoints must fall within the junction polygon's bounding span
    junc = net.intersections[0]
    for lid in junc.incoming_lane_ids:
        ex, ey = float(net.lanes[lid].path.xy[-1, 0]), float(net.lanes[lid].path.xy[-1, 1])
        assert min(xs) - 1e-3 <= ex <= max(xs) + 1e-3
        assert min(ys) - 1e-3 <= ey <= max(ys) + 1e-3
    # 4 approaches x 2 lanes = 8 stop bars, but only 4 curb-side signal poles (one per outer curb lane!)
    assert len(scene_sig["stop_bars"]) == 8
    assert len(scene_sig["signals"]) == 4



