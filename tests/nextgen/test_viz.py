"""Unit & integration tests for the Blender visualization bridge, 2D diagnostics, and pedestrian suite."""

from __future__ import annotations

import math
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
from nextgen.viz.pipeline import InspectingDBNCoordinator, _run_phase1_traced_episode


def test_zero_legacy_swarm_control_imports() -> None:
    """Verify `nextgen.viz` and the standalone Blender renderer live inside `nextgen.viz` with zero `swarm` imports."""
    bmod = load_blender_render_engine()
    assert bmod.__name__ == "nextgen.viz.blender_render"
    assert hasattr(bmod, "render_blender_scene")
    assert hasattr(bmod, "BlenderRenderConfig")
    assert hasattr(bmod, "encode_png_sequence_to_mp4")
    assert hasattr(bmod, "extract_mp4_sample_frames")

    # Isolated interpreter check so collecting unrelated tests never pollutes sys.modules
    code = (
        "import sys; "
        "import nextgen.viz.blender_bridge as bb; "
        "import nextgen.viz.pipeline; "
        "import nextgen.viz.run_stage7_viz; "
        "bmod = bb.load_blender_render_engine(); "
        "assert bmod.__name__ == 'nextgen.viz.blender_render'; "
        "bad = [m for m in sys.modules if m == 'swarm' or m.startswith('swarm.')]; "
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

    # Exact audit hash & metric binding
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

    dbn_ctrl = InspectingDBNCoordinator(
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
    """Verify HUD telemetry is 100% trace-grounded, bound to trace_sha256, and never hardcodes 0 collisions."""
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


def test_v21_checkpoint_resolution_and_unified_horizon_defaults(tmp_path: Path) -> None:
    """Verify checkpoint/meta sidecar resolution and unified 420.0s Phase 1 horizon matching benchmark.py."""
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

    # Self-contained sidecar resolution check (works on fresh clones without gitignored outputs/)
    fake_dbn = tmp_path / "dbn_updater_v22.pt"
    fake_dbn_meta = tmp_path / "dbn_updater_v22_meta.json"
    fake_dbn.write_bytes(b"weights")
    fake_dbn_meta.write_text('{"schema_version": "v2.2"}', encoding="utf-8")
    dbn_ckpt, dbn_meta = _resolve_checkpoint_and_meta(fake_dbn)
    assert dbn_ckpt == fake_dbn.resolve() and dbn_meta == fake_dbn_meta.resolve()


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


def test_signal_lens_geometry_inside_housing_and_dbn_arc_optics() -> None:
    """Verify fixed 3-aspect traffic signal lenses sit strictly inside ~1.4x housing and DBN arcs disable glossy/transmission."""
    import inspect

    bmod = load_blender_render_engine()
    z0 = float(bmod.SIGNAL_HOUSING_Z0)
    hz = float(bmod.SIGNAL_HOUSING_HZ)
    z1 = z0 + hz
    rad = float(bmod.SIGNAL_LENS_RADIUS)
    z_map = dict(bmod.SIGNAL_ASPECT_Z_LOCAL)

    # Housing & lenses scaled ~1.4x larger than legacy (1.08m housing, 0.115m lens)
    assert hz >= 1.40
    assert rad >= 0.15
    assert z_map["Red"] > z_map["Yellow"] > z_map["Green"]
    # Exact geometric centering of Yellow lens and strict containment of all 3 lenses with margin
    assert abs(z_map["Yellow"] - 0.5 * (z0 + z1)) < 1e-6
    for asp, z_loc in z_map.items():
        assert z_loc - rad > z0 + 0.05, f"{asp} lens pokes below housing bottom ({z_loc - rad} <= {z0})"
        assert z_loc + rad < z1 - 0.05, f"{asp} lens floats above housing top ({z_loc + rad} >= {z1})"

    # Verify DBN arc setup disables glossy & transmission ray visibility to banish cyan asphalt puddles & window glare
    arc_src = inspect.getsource(bmod._setup_animated_dbn_arcs)
    assert "visible_glossy = False" in arc_src
    assert "visible_transmission = False" in arc_src


def test_dbn_arc_3d_camera_ray_occlusion_span_and_multilane_cap() -> None:
    """Verify 3D camera-ray building occlusion drops occluded arcs, caps span <= 25m, and caps multi-lane arcs <= 6."""
    from nextgen.viz.blender_bridge import _ray_3d_clear_of_buildings

    # 1. Direct unit check on exact 3D extruded-prism ray occlusion
    tall_bldg = [
        {
            "id": "fg_block",
            "footprint": [[10.0, -6.0], [22.0, -6.0], [22.0, 6.0], [10.0, 6.0]],
            "height_m": 18.0,
            "parapet_height_m": 0.7,
        }
    ]
    # Ray from cam at (0,0,15) to point at (30,0,2) pierces tall_bldg at z ~ 8..10 <= 18.7 -> occluded!
    assert _ray_3d_clear_of_buildings((0.0, 0.0, 15.0), (30.0, 0.0, 2.0), tall_bldg, clearance_z_m=0.5) is False
    # Ray from high cam at (0,0,40) to point at (30,0,20) passes well above roof -> clear!
    assert _ray_3d_clear_of_buildings((0.0, 0.0, 40.0), (30.0, 0.0, 20.0), tall_bldg, clearance_z_m=0.5) is True

    # 2. End-to-end export_nextgen_blender_package occlusion + span <= 25m + dense multi-lane cap <= 6
    net = build_grid_network(1, 1, lanes_per_direction=2, lane_width=3.2, fringe_length=95.0, name="test_ml_arcs")
    junc = net.intersections[0]
    jx, jy = float(junc.xy[0]), float(junc.xy[1])

    # Place vehicles: v0..v7 near center (clean), v_occ behind foreground building along camera ray, v_far 30m away (>25m span)
    cam_az = -math.pi / 2.0  # camera sits south of junction at (jx, jy - 45, 22)
    fg_bldg = {
        "id": "fg_blocker",
        "footprint": [
            [jx - 26.0, jy - 24.0],
            [jx - 8.0, jy - 24.0],
            [jx - 8.0, jy - 10.0],
            [jx - 26.0, jy - 10.0],
        ],
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "height_m": 24.0,
        "parapet_height_m": 0.8,
        "arch_style": "warm_brick",
    }
    scene_custom = build_blender_city_scene(net, is_signal_free=True)
    scene_custom["buildings"] = [fg_bldg]

    # Build 12 frames at 0.1s dt with 10 vehicles
    veh_positions = {
        "v_occ": (jx - 18.0, jy - 2.0),   # Directly behind fg_blocker from (jx, jy - 45, 22)!
        "v_far": (jx + 28.0, jy + 2.0),   # > 25m from v0
        "v0": (jx - 2.0, jy + 0.0),
        "v1": (jx + 3.0, jy + 2.0),
        "v2": (jx + 6.0, jy - 2.0),
        "v3": (jx + 8.0, jy + 3.0),
        "v4": (jx + 1.0, jy + 6.0),
        "v5": (jx + 5.0, jy + 6.0),
        "v6": (jx + 9.0, jy + 6.0),
        "v7": (jx + 11.0, jy + 1.0),
    }
    frames = []
    snaps = []
    edges = [
        {"src": "v_occ", "dst": "v0", "type": "CONFLICT", "omega": 0.99, "p_overlap": 0.99},
        {"src": "v0", "dst": "v_far", "type": "CONFLICT", "omega": 0.99, "p_overlap": 0.99},
    ] + [
        {"src": "v0", "dst": f"v{k}", "type": "CONFLICT", "omega": 0.90 - 0.02 * k, "p_overlap": 0.8}
        for k in range(1, 8)
    ] + [
        {"src": "v1", "dst": "v2", "type": "FOLLOW", "omega": 0.95, "p_overlap": 0.9},
    ]
    for k in range(12):
        t = round(0.1 * k, 4)
        frames.append(
            {
                "t": t,
                "signal_free": True,
                "vehicles": [
                    {"id": vid, "x": px, "y": py, "yaw": 0.0, "v": 6.0, "a": 0.0, "L": 4.5, "W": 1.85}
                    for vid, (px, py) in veh_positions.items()
                ],
            }
        )
        snaps.append({"t": t, "junctions": {junc.junction_id: {"edges": edges}}})

    trace_fake = {
        "network_name": net.name,
        "seed": 1,
        "dt_ctrl": 0.1,
        "signal_mode": "none",
        "trace_sha256": "1" * 64,
        "frames_sha256": "2" * 64,
        "cohort_sha256": "3" * 64,
        "metrics": {"n_total": len(veh_positions), "collision_pairs": 0, "mean_delay_all_s": 0.5, "nonstop_rate": 1.0},
        "collisions": [],
        "frames": frames,
    }
    hero_ov = {
        "junction_id": junc.junction_id,
        "center_xy": [jx, jy],
        "approach_target_xy": [jx, jy],
        "approach_azimuth_rad": cam_az,
        "approach_standoff_m": 45.0,
        "approach_height_m": 22.0,
        "orbit_sweep_deg": 0.0,
        "recommended_window": {"t_start_s": 0.0, "t_end_s": 1.0, "peak_time_s": 0.5},
    }
    pkg = export_nextgen_blender_package(
        trace_fake,
        net,
        dbn_snapshots=snaps,
        config=NextGenBlenderExportConfig(
            target_fps=10,
            clip_duration_s=1.0,
            camera_mode="approach",
            include_dbn_arcs=True,
            min_dbn_omega=0.25,
            is_signal_free=True,
        ),
        city_scene_override=scene_custom,
        hero_focus_override=hero_ov,
    )
    all_arcs = [arc for fr in pkg["dbn_arcs_by_frame"] for arc in fr["arcs"]]
    assert len(all_arcs) > 0
    # Occluded v_occ arc and >25m v_far arc MUST both be rejected!
    assert all(arc["src"] != "v_occ" and arc["dst"] != "v_occ" for arc in all_arcs)
    assert all(arc["src"] != "v_far" and arc["dst"] != "v_far" for arc in all_arcs)
    # Every emitted arc has span <= 25.0 m, no FOLLOW spam, and dense multi-lane default cap <= 6 per frame
    for fr in pkg["dbn_arcs_by_frame"]:
        assert len(fr["arcs"]) <= 6
        for arc in fr["arcs"]:
            assert arc["edge_type"] != "FOLLOW"
            p0, p3 = arc["p0"], arc["p3"]
            assert math.hypot(p3[0] - p0[0], p3[1] - p0[1]) <= 25.0 + 1e-6


def test_interior_corridor_preference_hud_safe_framing_and_perimeter_infill() -> None:
    """Verify 3x3 corridor picks interior arterial, frames J0 above bottom HUD, and extends infill +120m beyond bounds."""
    from nextgen.data.splits import ALL_TOPOLOGIES

    net = ALL_TOPOLOGIES["unseen_grid3x3_asym"].build_network()
    scene = build_blender_city_scene(net, is_signal_free=True)

    # 1. Extended procedural urban infill reaches well outside network.bounds on all 4 sides (+120m pad)
    min_x, min_y, max_x, max_y = net.bounds
    b_centers = [
        (
            sum(float(p[0]) for p in b["footprint"]) / len(b["footprint"]),
            sum(float(p[1]) for p in b["footprint"]) / len(b["footprint"]),
        )
        for b in scene["buildings"]
    ]
    assert any(cx < min_x - 40.0 for cx, _ in b_centers), "Missing west perimeter urban infill beyond bounds"
    assert any(cx > max_x + 40.0 for cx, _ in b_centers), "Missing east perimeter urban infill beyond bounds"
    assert any(cy < min_y - 40.0 for _, cy in b_centers), "Missing south perimeter urban infill beyond bounds"
    assert any(cy > max_y + 40.0 for _, cy in b_centers), "Missing north perimeter urban infill beyond bounds"

    # 2. Construct a trace where perimeter column (col 2) has slightly MORE cars than interior column (col 1),
    #    and verify select_city_corridor_window STILL selects an INTERIOR arterial!
    frames = []
    j_int = net.junctions["J_1_1"]
    j_per = net.junctions["J_1_2"]
    for k in range(300):
        t = round(0.1 * k, 4)
        vehs = [
            {"id": "v_int_0", "x": float(j_int.xy[0]) - 5.0, "y": float(j_int.xy[1]), "yaw": 0.0, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85},
            {"id": "v_per_0", "x": float(j_per.xy[0]) - 5.0, "y": float(j_per.xy[1]), "yaw": 0.0, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85},
            {"id": "v_per_1", "x": float(j_per.xy[0]) + 5.0, "y": float(j_per.xy[1]), "yaw": 0.0, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85},
            {"id": "v_per_2", "x": float(j_per.xy[0]), "y": float(j_per.xy[1]) + 5.0, "yaw": 0.0, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85},
        ]
        frames.append({"t": t, "signal_free": True, "vehicles": vehs})

    cor = select_city_corridor_window({"frames": frames}, net, scene, clip_duration_s=24.0)
    assert cor["is_interior_arterial"] is True
    cids = set(cor["corridor_junction_ids"])
    assert cids in ({"J_0_1", "J_1_1", "J_2_1"}, {"J_1_0", "J_1_1", "J_1_2"})

    # 3. Verify nearest foreground intersection J0 sits strictly above the bottom HUD bar across the pan!
    j0_xy = net.junctions[cor["corridor_junction_ids"][0]].xy
    pan_end = cor["corridor_pan_end_xy"]
    standoff = float(cor["corridor_standoff_m"])
    height = float(cor["corridor_height_m"])
    az = float(cor["corridor_azimuth_rad"])
    cam_x = float(pan_end[0]) + standoff * math.cos(az)
    cam_y = float(pan_end[1]) + standoff * math.sin(az)
    pitch_center = math.atan2(height - 1.2, standoff)
    dist_j0 = math.hypot(float(j0_xy[0]) - cam_x, float(j0_xy[1]) - cam_y)
    pitch_j0 = math.atan2(height, dist_j0)
    half_vfov = math.atan(10.125 / 24.0)  # 24mm lens on 36x20.25mm 16:9 sensor
    # Fraction from bottom edge (0.0 = bottom edge, 0.5 = center); bottom HUD occupies bottom ~10%
    frac_from_bottom = 0.5 * (1.0 - math.tan(pitch_j0 - pitch_center) / math.tan(half_vfov))
    assert frac_from_bottom >= 0.16, f"Nearest corridor junction J0 clipped near bottom HUD (frac={frac_from_bottom:.3f})"


def test_split_screen_requires_gyr_cycle_and_defaults_to_maxpressure() -> None:
    """Verify select_synchronized_split_window chooses a G->Y->R cycling window (never frozen red) & default is maxpressure."""
    import inspect
    from nextgen.viz.run_stage7_viz import run_stage7_pipeline

    sig = inspect.signature(run_stage7_pipeline)
    assert sig.parameters["split_comparator"].default == "signal_matched_maxpressure"

    net = build_grid_network(1, 1, fringe_length=95.0, name="test_split_gyr")
    junc = net.intersections[0]
    jx, jy = float(junc.xy[0]), float(junc.xy[1])
    scene = build_blender_city_scene(net, is_signal_free=False)
    n_movs = len(junc.signal_plan.movement_ids) if junc.signal_plan is not None else len(junc.movement_ids)

    # Construct 60s trace:
    # t in [0, 30s): all approaches FROZEN RED with huge stopped queue (naive max-stopped heuristic would pick this!)
    # t in [30, 60s): real Green -> Yellow -> Red cycle at t=36..44s with moderate traffic!
    frames_s = []
    frames_d = []
    for k in range(600):
        t = round(0.1 * k, 4)
        if t < 30.0:
            tls_str = "r" * n_movs
            vehs_s = [
                {"id": f"q{m}", "x": jx + 1.75, "y": jy - 12.0 - 6.0 * m, "yaw": math.pi / 2, "v": 0.0, "a": 0.0, "L": 4.5, "W": 1.85}
                for m in range(6)
            ]
        else:
            if t < 38.0:
                tls_str = "G" * n_movs
                spd_s = 8.0
            elif t < 41.0:
                tls_str = "y" * n_movs
                spd_s = 5.0
            else:
                tls_str = "r" * n_movs
                spd_s = 0.0
            vehs_s = [
                {"id": "c0", "x": jx + 1.75, "y": jy - 15.0, "yaw": math.pi / 2, "v": spd_s, "a": 0.0, "L": 4.5, "W": 1.85},
                {"id": "c1", "x": jx + 1.75, "y": jy - 23.0, "yaw": math.pi / 2, "v": spd_s, "a": 0.0, "L": 4.5, "W": 1.85},
            ]
        frames_s.append({"t": t, "signal_free": False, "tls": {junc.junction_id: tls_str}, "vehicles": vehs_s})
        frames_d.append(
            {
                "t": t,
                "signal_free": True,
                "vehicles": [
                    {"id": "d0", "x": jx + 1.75, "y": jy - 8.0, "yaw": math.pi / 2, "v": 11.0, "a": 0.0, "L": 4.5, "W": 1.85}
                ],
            }
        )

    sp = select_synchronized_split_window(
        {"frames": frames_s}, {"frames": frames_d}, net, scene, clip_duration_s=24.0
    )
    assert sp["foreground_approach_has_gyr"] is True
    t0 = float(sp["recommended_window"]["t_start_s"])
    t1 = float(sp["recommended_window"]["t_end_s"])
    # Window MUST cover the G->Y->R transition around t=38..41s (NOT the frozen-red [0, 24s] block!)
    assert t0 <= 37.5 and t1 >= 42.0


def test_corner_building_diversity_multilane_crosswalks_arrows_and_brake_threshold() -> None:
    """Verify corner style/height diversity, synthesized crosswalks, (13, 44) arrows, and -0.85 brake threshold."""
    from nextgen.viz.blender_bridge import resample_vehicle_track_c2

    # 1. Multi-lane junction with NO crosswalks -> synthesize clean zebra crosswalks + (13.0, 44.0) arrow spacing
    net = build_grid_network(1, 1, lanes_per_direction=2, lane_width=3.2, fringe_length=95.0, name="test_ml_no_cw")
    junc = net.intersections[0]
    object.__setattr__(junc, "crosswalks", ())  # Simulate municipal multi-lane junction without prebuilt crosswalks
    scene = build_blender_city_scene(net, is_signal_free=True)

    # Crosswalks synthesized across all 4 multi-lane approach mouths
    assert len(scene["crosswalks"]) == 4
    for cw in scene["crosswalks"]:
        assert cw["id"].startswith("synth_cw_")
        p0, p1 = cw["shape"][0], cw["shape"][1]
        assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 8.0

    # Lane arrows spaced at 13.0 m and 44.0 m back from incoming lane mouth (gap == 31.0 m)
    arrows_by_lane: dict[str, list[tuple[float, float]]] = {}
    for arr in scene["lane_arrows"]:
        arrows_by_lane.setdefault(str(arr["lane_id"]), []).append((float(arr["xy"][0]), float(arr["xy"][1])))
    assert len(arrows_by_lane) > 0
    for lid, pts in arrows_by_lane.items():
        if len(pts) == 2:
            gap = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            assert abs(gap - 31.0) <= 0.2, f"Expected (13.0, 44.0) -> 31.0m arrow spacing, got {gap:.2f}m on {lid}"

    # Corner buildings around hero junction span >= 4 distinct architectural styles and varied heights (2-8 stories across scene)
    jx, jy = float(junc.xy[0]), float(junc.xy[1])
    near_bldgs = [
        b
        for b in scene["buildings"]
        if math.hypot(
            sum(float(p[0]) for p in b["footprint"]) / len(b["footprint"]) - jx,
            sum(float(p[1]) for p in b["footprint"]) / len(b["footprint"]) - jy,
        )
        <= 75.0
    ]
    near_styles = {str(b["arch_style"]) for b in near_bldgs}
    assert len(near_styles) >= 4, f"Expected >= 4 distinct architectural styles near hero junction, got {near_styles}"
    all_heights = [float(b["height_m"]) for b in scene["buildings"]]
    assert min(all_heights) <= 11.5 and max(all_heights) >= 21.5, f"Expected 2-8 story height diversity, got [{min(all_heights)}, {max(all_heights)}]"

    # 2. Brake-light threshold raised from -0.45 to -0.85 m/s^2 (both single-knot and multi-knot tracks)
    spec = {"wheelbase_m": 2.75, "wheel_radius_m": 0.34}
    kf_single_coast = resample_vehicle_track_c2(
        [{"t": 0.0, "x": 0.0, "y": 0.0, "yaw": 0.0, "v": 10.0, "a": -0.60}],
        np.array([0.0]),
        spec,
    )
    assert kf_single_coast[0]["brake_light"] == 0.0
    kf_single_brake = resample_vehicle_track_c2(
        [{"t": 0.0, "x": 0.0, "y": 0.0, "yaw": 0.0, "v": 10.0, "a": -1.10}],
        np.array([0.0]),
        spec,
    )
    assert kf_single_brake[0]["brake_light"] == 1.0

    # Multi-knot gentle coasting at -0.55 m/s^2 -> brake_light stays 0.0; hard braking at -1.5 m/s^2 -> lights up > 0.7
    t_arr = np.arange(0.0, 2.01, 0.1)
    coast_samples = [
        {"t": float(t), "x": float(10.0 * t - 0.5 * 0.55 * t * t), "y": 0.0, "yaw": 0.0, "v": float(10.0 - 0.55 * t), "a": -0.55}
        for t in t_arr
    ]
    kfs_coast = resample_vehicle_track_c2(coast_samples, np.linspace(0.2, 1.8, 20), spec)
    assert max(kf["brake_light"] for kf in kfs_coast) == 0.0

    hard_samples = [
        {"t": float(t), "x": float(12.0 * t - 0.5 * 1.50 * t * t), "y": 0.0, "yaw": 0.0, "v": float(12.0 - 1.50 * t), "a": -1.50}
        for t in t_arr
    ]
    kfs_hard = resample_vehicle_track_c2(hard_samples, np.linspace(0.2, 1.8, 20), spec)
    assert min(kf["brake_light"] for kf in kfs_hard) > 0.7


def test_empty_frame_penalty_hud_labels_manifest_hygiene_and_zero_fallbacks(tmp_path: Path) -> None:
    """Verify empty-frame penalties, explicit HUD scope/demand labels, repo-relative manifests, trace_file_sha256, & zero fallbacks."""
    import inspect
    from nextgen.viz.blender_bridge import select_peak_weaving_window
    from nextgen.viz.render_realworld_cinema import _format_scenario_label, run_realworld_cinema
    from nextgen.viz.run_stage7_viz import _resolve_checkpoint_and_meta, _to_repo_relative_path, run_stage7_pipeline

    # 1. Empty-frame penalty in select_peak_weaving_window
    net = build_grid_network(1, 1, fringe_length=95.0, name="test_sparse_pen")
    junc = net.intersections[0]
    jx, jy = float(junc.xy[0]), float(junc.xy[1])
    scene = build_blender_city_scene(net, is_signal_free=True)
    frames = []
    for k in range(500):
        t = round(0.1 * k, 4)
        # Early burst [5, 7s) has 4 cars, then dead empty [7, 26s)
        # Later steady flow [28, 48s) has 2 moving cars + 1 crossing pedestrian EVERY frame!
        if 5.0 <= t < 7.0:
            vehs = [
                {"id": f"b{m}", "x": jx + (m - 1.5) * 4.0, "y": jy + (m % 2) * 3.0, "yaw": 0.0, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85}
                for m in range(4)
            ]
            peds = []
        elif 26.0 <= t <= 49.0:
            vehs = [
                {"id": "s0", "x": jx - 6.0, "y": jy, "yaw": 0.0, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85},
                {"id": "s1", "x": jx, "y": jy - 6.0, "yaw": math.pi / 2, "v": 8.0, "a": 0.0, "L": 4.5, "W": 1.85},
            ]
            peds = [{"id": "p0", "x": jx + 7.5, "y": jy, "yaw": 0.0, "v": 1.2, "state": "crossing"}]
        else:
            vehs = []
            peds = []
        frames.append({"t": t, "signal_free": True, "vehicles": vehs, "pedestrians": peds})

    hf = select_peak_weaving_window({"frames": frames}, net, scene, clip_duration_s=20.0, prefer_pedestrians=True)
    assert float(hf["recommended_window"]["t_start_s"]) >= 25.0

    # Fail loudly on unknown focus_junction_id (zero silent fallback!)
    with pytest.raises(ValueError, match="Unknown focus_junction_id"):
        select_peak_weaving_window({"frames": frames}, net, scene, focus_junction_id="NONEXISTENT_J")

    # 2. HUD labels explicitly distinguish demand & live vs episode scope
    lbl_slc = _format_scenario_label("saltlake2_udot", 4, 203, 180.0)
    assert "4,060 veh/h demand" in lbl_slc
    hud_src = inspect.getsource(overlay_single_view_hud_image)
    assert '"LIVE NONSTOP"' in hud_src and '"EP DELAY"' in hud_src

    # 3. Manifest path hygiene + trace_file_sha256 key (no collision with audit_binding.trace_sha256)
    f_ok = tmp_path / "blender" / "demo.mp4"
    f_ok.parent.mkdir(parents=True, exist_ok=True)
    f_ok.write_bytes(b"ok")
    rel_p = _to_repo_relative_path(f_ok, output_dir=tmp_path)
    assert rel_p == "blender/demo.mp4"
    assert not rel_p.startswith("/") and ".gemini/antigravity/worktrees" not in rel_p
    with pytest.raises(FileNotFoundError):
        _to_repo_relative_path(tmp_path / "missing.mp4", output_dir=tmp_path)

    rw_src = inspect.getsource(run_realworld_cinema)
    assert '"trace_file_sha256": file_sha256(trace_path)' in rw_src
    assert '"trace_sha256": file_sha256(trace_path)' not in rw_src

    # 4. Zero silent fallbacks: missing meta, missing --reuse-blender manifest, missing --reuse-trace files all fail loudly!
    orphan_ckpt = tmp_path / "orphan_model.pt"
    orphan_ckpt.write_bytes(b"weights")
    with pytest.raises(FileNotFoundError, match="Missing required checkpoint metadata"):
        _resolve_checkpoint_and_meta(orphan_ckpt, require_meta=True)

    fake_dbn = tmp_path / "dbn_fake.pt"
    fake_pol = tmp_path / "pol_fake.pt"
    fake_dbn.write_bytes(b"w")
    (tmp_path / "dbn_fake_meta.json").write_text("{}", encoding="utf-8")
    fake_pol.write_bytes(b"w")
    (tmp_path / "pol_fake_meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="--reuse-trace"):
        run_realworld_cinema(
            benchmark_id="saltlake2_udot",
            window_idx=4,
            dbn_checkpoint=fake_dbn,
            policy_checkpoint=fake_pol,
            output_dir=tmp_path / "rw_empty",
            reuse_trace=True,
            verbose=False,
        )

    with pytest.raises(ValueError, match="outside pre-registered zero-shot range"):
        run_stage7_pipeline(output_dir=tmp_path / "bad_seed", phase1_seed=1001, skip_blender=True, verbose=False)

    # Verify --reuse-blender rejects tampered/mismatched video_sha256 with explicit mismatch reasons
    from nextgen.viz.run_stage7_viz import _check_reusable_blender_manifest

    bad_mp4 = tmp_path / "tampered.mp4"
    bad_mp4.write_bytes(b"actual-bytes")
    tr_a = {"trace_sha256": "a" * 64, "frames": [{"t": 0.0}, {"t": 60.0}]}
    tr_b = {"trace_sha256": "b" * 64, "frames": [{"t": 0.0}, {"t": 60.0}]}
    tr_c = {"trace_sha256": "c" * 64, "frames": [{"t": 0.0}, {"t": 60.0}]}
    bv_tampered = {
        "phase1_dbn_weave": {
            "video_path": "tampered.mp4",
            "video_sha256": "0" * 64,  # Wrong SHA!
            "camera_preset": "cinematic_approach_weave",
            "hud_enabled": True,
            "frame_count": 576,
            "fps": 24,
            "resolution": [1280, 720],
            "audit_binding": {"trace_sha256": "a" * 64},
        },
        "phase1_signal_vs_dbn_split": {
            "video_path": "tampered.mp4",
            "camera_preset": "split_screen_twin",
            "hud_enabled": True,
            "frame_count": 576,
            "fps": 24,
            "resolution": [1280, 720],
            "left_audit_binding": {"trace_sha256": "b" * 64},
            "right_audit_binding": {"trace_sha256": "a" * 64},
        },
        "phase2_pedestrian_weave": {
            "video_path": "tampered.mp4",
            "camera_preset": "cinematic_approach_weave",
            "hud_enabled": True,
            "frame_count": 576,
            "fps": 24,
            "resolution": [1280, 720],
            "audit_binding": {"trace_sha256": "c" * 64},
        },
    }
    reasons = _check_reusable_blender_manifest(
        bv_tampered,
        p1_dbn_trace=tr_a,
        p1_left_trace=tr_b,
        p2_trace=tr_c,
        camera_preset="cinematic_approach_weave",
        enable_hud=True,
        blender_clip_s=24.0,
        blender_fps=24,
        blender_res_x=1280,
        blender_res_y=720,
        include_corridor_overview=False,
        output_dir=tmp_path,
    )
    assert any("video_sha256 mismatch" in r for r in reasons)
    assert "if reuse_blender:\n        if not existing_manifest_path.is_file():" in inspect.getsource(run_stage7_pipeline)


def test_v22_preregistered_snapshot_loader_and_manifest_portability_guard(tmp_path: Path) -> None:
    """Verify dict-wrapped DBN snapshot loading, SHA mismatch rejection, and portable-path manifest guard."""
    import json
    from nextgen.viz.render_realworld_cinema import _load_dbn_snapshots_payload
    from nextgen.viz.run_stage7_viz import (
        _assert_manifest_paths_portable,
        _load_preregistered_trace_and_snapshots,
    )

    tr_p = tmp_path / "trace.json"
    sn_p = tmp_path / "snaps.json"
    bad_sn_p = tmp_path / "bad_snaps.json"

    tr_payload = {"trace_sha256": "f" * 64, "frames": [{"t": 0.0, "vehicles": []}, {"t": 0.1, "vehicles": []}]}
    tr_p.write_text(json.dumps(tr_payload), encoding="utf-8")
    sn_p.write_text(json.dumps({"trace_sha256": "f" * 64, "snapshots": [{"t": 0.1, "junctions": {}}]}), encoding="utf-8")
    bad_sn_p.write_text(json.dumps({"trace_sha256": "0" * 64, "snapshots": [{"t": 0.1, "junctions": {}}]}), encoding="utf-8")

    tr_loaded, sn_loaded = _load_preregistered_trace_and_snapshots(tr_p, sn_p)
    assert tr_loaded["trace_sha256"] == "f" * 64
    assert isinstance(sn_loaded, list) and len(sn_loaded) == 1
    assert len(_load_dbn_snapshots_payload(sn_p, "f" * 64)) == 1

    with pytest.raises(ValueError, match="trace_sha256 mismatch"):
        _load_preregistered_trace_and_snapshots(tr_p, bad_sn_p)
    with pytest.raises(ValueError, match="trace_sha256 mismatch"):
        _load_dbn_snapshots_payload(bad_sn_p, "f" * 64)

    _assert_manifest_paths_portable({"video_path": "outputs/nextgen/viz_v22/blender/clip.mp4", "qa": ["a/b.png"]})
    with pytest.raises(ValueError, match="Non-portable"):
        _assert_manifest_paths_portable({"video_path": "/Users/alice/repo/outputs/clip.mp4"})
    with pytest.raises(ValueError, match="Non-portable"):
        _assert_manifest_paths_portable({"nested": [{"p": ".gemini/antigravity/worktrees/abc/out.mp4"}]})





