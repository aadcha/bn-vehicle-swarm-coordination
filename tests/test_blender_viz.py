"""Tests for 60 fps C^2 Blender trajectory/city exporter and headless Metal Cycles renderer."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import pytest

from swarm.logging_utils import ConfigValidationError
from swarm.viz.blender_export import (
    BlenderExportConfig,
    export_blender_package,
    extract_blender_city_scene,
    resample_vehicle_segment_c2,
    resolve_vehicle_physical_spec,
)
from swarm.viz.blender_render import (
    BlenderRenderConfig,
    compute_ackermann_knuckle_angles,
    render_blender_scene,
    resolve_blender_executable,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID3X3_NET = REPO_ROOT / "configs" / "networks" / "grid3x3.net.xml"
PALO_ALTO_NET = REPO_ROOT / "configs" / "networks" / "palo_alto_clean.net.xml"
PALO_ALTO_POLY = REPO_ROOT / "configs" / "networks" / "palo_alto_buildings.poly.xml"


def _make_curved_trace_dict(*, signal_free: bool = True) -> dict[str, Any]:
    """Construct a physically consistent multi-class trace fixture matching EpisodeTraceRecorder schema."""
    dt = 0.5
    frames: list[dict[str, Any]] = []
    radius = 22.0
    omega = 0.34  # ~7.5 m/s smooth left turn

    for k in range(13):
        t = round(k * dt, 4)
        ang = omega * t
        # Lead AV sedan executing smooth left-curving weave
        x_av = 100.0 + radius * math.sin(ang)
        y_av = 100.0 + radius * (1.0 - math.cos(ang))
        yaw_av = ang
        v_av = radius * omega if k < 9 else max(1.5, radius * omega - 1.8 * (k - 8) * dt)
        is_braking = k >= 9

        # Cross-traffic human SUV pacing smoothly behind
        x_suv = 82.0 + 6.8 * t
        y_suv = 96.5
        # Emergency vehicle cruising along adjacent lane
        x_em = 76.0 + 9.2 * t
        y_em = 103.2

        frames.append(
            {
                "t": t,
                "signal_free": signal_free,
                "grip_mu": 0.58 if signal_free else 0.85,
                "closed_lanes": ["n0_0_to_n1_0_0"] if k >= 2 else [],
                "tls": {} if signal_free else {"n1_1": "GGrrGGrr"},
                "vehicles": [
                    {
                        "id": "veh_av_sedan",
                        "vtype": "av_sedan",
                        "x": round(x_av, 4),
                        "y": round(y_av, 4),
                        "yaw": round(yaw_av, 5),
                        "v": round(v_av, 4),
                        "L": 4.65,
                        "W": 1.85,
                        "brake": is_braking,
                        "turn": 1,
                        "mode": 2,
                        "is_av": True,
                        "is_emerg": False,
                    },
                    {
                        "id": "veh_human_suv",
                        "vtype": "human_aggressive",
                        "x": round(x_suv, 4),
                        "y": round(y_suv, 4),
                        "yaw": 0.0,
                        "v": 6.8,
                        "L": 4.82,
                        "W": 1.92,
                        "brake": False,
                        "turn": 0,
                        "mode": 0,
                        "is_av": False,
                        "is_emerg": False,
                    },
                    {
                        "id": "veh_emerg_1",
                        "vtype": "av_emergency",
                        "x": round(x_em, 4),
                        "y": round(y_em, 4),
                        "yaw": 0.0,
                        "v": 9.2,
                        "L": 5.80,
                        "W": 2.15,
                        "brake": False,
                        "turn": -1,
                        "mode": 0,
                        "is_av": True,
                        "is_emerg": True,
                    },
                ],
                "pedestrians": [
                    {
                        "id": "ped_cross_0",
                        "x": round(106.0, 3),
                        "y": round(92.0 + 1.32 * t, 3),
                        "yaw": round(0.5 * math.pi, 4),
                        "v": 1.32,
                        "jaywalk": False,
                        "in_crosswalk": True,
                    }
                ],
                "dbn_edges": [
                    {
                        "src": "veh_emerg_1",
                        "dst": "veh_av_sedan",
                        "omega": 0.84,
                        "p_conf": 0.72,
                        "rel": 1,
                    }
                ],
            }
        )

    return {
        "scenario_id": "test_weaving_fixture",
        "policy_name": "online_bic_dbn",
        "seed": 3001,
        "frames": frames,
    }


def test_c2_spline_knot_fidelity_and_kinematics() -> None:
    trace = _make_curved_trace_dict()
    raw_sedan = []
    for fr in trace["frames"]:
        v0 = next(v for v in fr["vehicles"] if v["id"] == "veh_av_sedan")
        raw_sedan.append({"t": fr["t"], **v0})

    spec = resolve_vehicle_physical_spec(raw_sedan[0])
    eval_times = np.linspace(0.0, 6.0, 361, dtype=np.float64)  # Exact 60 fps over 6.0s
    kfs = resample_vehicle_segment_c2(raw_sedan, eval_times, spec)
    assert len(kfs) == 361

    # 1. Exact 1:1 pass-through at every 0.5s simulation knot (every 30 frames at 60 fps)
    for k_idx, sample in enumerate(raw_sedan):
        kf_at_knot = kfs[k_idx * 30]
        assert abs(kf_at_knot["t"] - sample["t"]) < 1e-5
        assert abs(kf_at_knot["x"] - sample["x"]) <= 2e-4
        assert abs(kf_at_knot["y"] - sample["y"]) <= 2e-4

    # 2. Verify smooth C^2 trajectory (bounded continuous velocity & acceleration without spikes)
    xs = np.array([kf["x"] for kf in kfs], dtype=np.float64)
    ys = np.array([kf["y"] for kf in kfs], dtype=np.float64)
    dt_60 = 1.0 / 60.0
    vx = np.diff(xs) / dt_60
    vy = np.diff(ys) / dt_60
    ax = np.diff(vx) / dt_60
    ay = np.diff(vy) / dt_60
    jerk_x = np.abs(np.diff(ax))
    jerk_y = np.abs(np.diff(ay))
    assert np.all(np.isfinite(ax)) and np.all(np.isfinite(ay))
    # C^2 spline acceleration changes gradually across 1/60s steps (no discontinuous velocity kinks)
    assert float(np.max(jerk_x)) < 3.5
    assert float(np.max(jerk_y)) < 3.5

    # 3. Monotonic wheel spin, positive left-turn steering, outward left-turn roll, and braking pitch
    spins = np.array([kf["wheel_spin_rad"] for kf in kfs], dtype=np.float64)
    assert np.all(np.diff(spins) >= -1e-6)
    assert float(spins[-1]) > 15.0

    mid_turn_Steer = [kf["steer_angle_rad"] for kf in kfs[30:180]]
    assert min(mid_turn_Steer) > 0.05  # Left turn -> +steer_angle_rad around +Z

    mid_turn_roll = [kf["roll"] for kf in kfs[45:180]]
    assert max(mid_turn_roll) > 0.002  # Left turn -> outward lean roll > 0

    braking_pitch = [kf["pitch"] for kf in kfs[260:350]]
    assert max(braking_pitch) > 0.001  # Deceleration -> nose-dive pitch > 0
    assert max(kf["brake_light"] for kf in kfs[260:350]) > 0.8


def test_multi_class_vehicle_specs_and_ackermann_angles() -> None:
    expected_classes = {
        ("av_compact_ev", 4.15, 1.78): ("compact_ev", True, False),
        ("av_sedan", 4.65, 1.85): ("sedan", True, False),
        ("av_suv", 4.88, 1.94): ("suv", True, False),
        ("av_delivery_van", 6.20, 2.12): ("delivery_van", True, False),
        ("av_transit_bus", 12.10, 2.55): ("transit_bus", True, False),
        ("av_emergency", 5.80, 2.15): ("emergency", True, True),
        ("human_cautious", 4.78, 1.91): ("suv", False, False),
        ("human_nominal", 4.62, 1.84): ("sedan", False, False),
    }
    for (vtype, l_m, w_m), (exp_cls, exp_av, exp_em) in expected_classes.items():
        spec = resolve_vehicle_physical_spec({"id": f"v_{vtype}", "vtype": vtype, "L": l_m, "W": w_m})
        assert spec["vehicle_class"] == exp_cls
        assert spec["is_av"] is exp_av
        assert spec["is_emergency"] is exp_em
        assert math.isclose(spec["length_m"], l_m, abs_tol=1e-4)
        assert math.isclose(spec["width_m"], w_m, abs_tol=1e-4)
        # Wheels must fit strictly inside [-L/2, +L/2] collider length
        assert spec["wheelbase_m"] + 2.0 * spec["wheel_radius_m"] < spec["length_m"]

    # Ackermann steering geometry: inner wheel turns strictly sharper than outer wheel
    ang_l_left, ang_r_left = compute_ackermann_knuckle_angles(0.25, wheelbase_m=2.8, track_width_m=1.55)
    assert ang_l_left > 0.25 > ang_r_left > 0.0

    ang_l_right, ang_r_right = compute_ackermann_knuckle_angles(-0.25, wheelbase_m=2.8, track_width_m=1.55)
    assert ang_r_right < -0.25 < ang_l_right < 0.0


def test_signal_free_unregulated_strips_signals_and_stop_bars() -> None:
    reg_scene = extract_blender_city_scene(
        GRID3X3_NET,
        network_id="grid3x3_reg",
        is_signal_free=False,
    )
    assert reg_scene["is_signal_free"] is False
    assert len(reg_scene["signals"]) > 0
    assert len(reg_scene["stop_bars"]) > 0

    unreg_scene = extract_blender_city_scene(
        PALO_ALTO_NET,
        poly_xml_path=PALO_ALTO_POLY,
        network_id="palo_alto_unreg",
        is_signal_free=True,
    )
    assert unreg_scene["is_signal_free"] is True
    assert unreg_scene["signals"] == []
    assert unreg_scene["stop_bars"] == []
    assert len(unreg_scene["roundabout_junction_ids"]) > 0
    assert len(unreg_scene["buildings"]) > 50
    assert len(unreg_scene["lanes"]) > 40
    assert len(unreg_scene["sidewalks"]) > 0
    assert len(unreg_scene["trees"]) > 0
    assert len(unreg_scene["streetlamps"]) > 0


def test_export_package_validation_and_dbn_pedestrian_tracks(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError):
        export_blender_package({"frames": [{"t": 0.0, "vehicles": []}]}, net_xml_path=GRID3X3_NET)

    trace = _make_curved_trace_dict(signal_free=True)
    out_pkg_path = tmp_path / "pkg.json"
    pkg = export_blender_package(
        trace,
        net_xml_path=GRID3X3_NET,
        config=BlenderExportConfig(target_fps=60, clip_duration_s=2.0, include_dbn_arcs=True),
        output_json_path=out_pkg_path,
    )
    assert out_pkg_path.is_file()
    assert pkg["fps"] == 60
    assert pkg["frame_count"] == 121
    assert pkg["is_signal_free"] is True
    assert pkg["weather_surface"] == "wet"
    assert len(pkg["vehicles"]) == 3
    assert len(pkg["pedestrians"]) == 1
    assert pkg["pedestrians"][0]["frames"][-1]["stride_phase_rad"] > pkg["pedestrians"][0]["frames"][0]["stride_phase_rad"]
    assert any(len(f["arcs"]) == 1 for f in pkg["dbn_arcs_by_frame"])


def test_blender_modules_ast_firewall_compliance() -> None:
    from tests.test_train_eval import _handler_contains_raise

    for rel in (
        "swarm/viz/blender_export.py",
        "swarm/viz/blender_render.py",
        "scripts/render_blender_showcase.py",
    ):
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.Name) and node.id == "nan_to_num"), f"Forbidden nan_to_num in {rel}"
            assert not (isinstance(node, ast.Attribute) and node.attr == "nan_to_num"), f"Forbidden .nan_to_num in {rel}"
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "load":
                    kw_names = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                    if "weights_only" in kw_names:
                        val = kw_names["weights_only"]
                        assert isinstance(val, ast.Constant) and val.value is True, f"weights_only!=True in {rel}"
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {rel}:{node.lineno}"
                assert _handler_contains_raise(node.body), f"Silent except without raise in {rel}:{node.lineno}"


def test_intersection_aerial_study_and_zero_knot_error_audit(tmp_path: Path) -> None:
    from swarm.viz.blender_export import verify_package_fidelity

    trace = _make_curved_trace_dict(signal_free=True)
    pkg = export_blender_package(
        trace,
        net_xml_path=GRID3X3_NET,
        config=BlenderExportConfig(
            target_fps=30,
            t_start_s=0.5,
            t_end_s=2.5,
            clip_duration_s=2.0,
            include_dbn_arcs=False,
        ),
    )
    fid = verify_package_fidelity(trace, pkg)
    assert fid["max_pos_err_m"] == 0.0
    assert fid["max_dim_err_m"] == 0.0
    assert fid["evaluated_knot_samples"] >= 12
    assert "aerial_frustum_clear_fraction" in pkg["hero_focus"]

    manifest = render_blender_scene(
        pkg,
        tmp_path / "aerial_half",
        config=BlenderRenderConfig(
            camera_preset="intersection_aerial_study",
            resolution_x=240,
            resolution_y=270,
            vertical_fov_lock_16_9=True,
            samples=8,
            still_samples=10,
            render_video=False,
            render_stills=True,
            still_frames=(1,),
            show_dbn_arcs=False,
        ),
    )
    assert len(manifest["still_paths"]) == 1
    with Image.open(manifest["still_paths"][0]) as im:
        assert im.size == (240, 270)


def test_split_screen_twin_compositor() -> None:
    from scripts.render_blender_showcase import compose_split_screen_twin_image

    left = Image.new("RGB", (960, 1080), (48, 52, 58))
    right = Image.new("RGB", (960, 1080), (62, 68, 76))
    comp = compose_split_screen_twin_image(
        left,
        right,
        left_label="Signals",
        right_label="Signal-Free DBN Weaving",
    )
    assert comp.size == (1920, 1080)
    arr = np.asarray(comp, dtype=np.float32)
    # Center 2px hairline divider at x=959..960 must be visibly brighter than background
    assert float(arr[540, 959].mean()) > 180.0


def test_headless_metal_blender_render_end_to_end(tmp_path: Path) -> None:
    blender_bin = resolve_blender_executable()
    assert blender_bin.is_file()

    trace = _make_curved_trace_dict(signal_free=True)
    pkg = export_blender_package(
        trace,
        net_xml_path=GRID3X3_NET,
        config=BlenderExportConfig(target_fps=24, t_start_s=1.0, t_end_s=1.5, include_dbn_arcs=True),
    )
    out_dir = tmp_path / "render_out"
    manifest = render_blender_scene(
        pkg,
        out_dir,
        config=BlenderRenderConfig(
            camera_preset="intersection_weave_corner",
            resolution_x=320,
            resolution_y=180,
            samples=8,
            still_samples=12,
            render_video=True,
            render_stills=True,
            still_frames=(1, 7),
            show_dbn_arcs=True,
        ),
    )
    if sys.platform == "darwin":
        assert manifest["gpu_backend"]["backend"] == "METAL"
        assert manifest["gpu_backend"]["metalrt"] == "ON"
    else:
        assert manifest["gpu_backend"]["backend"] in ("METAL", "CPU")
    assert len(manifest["still_paths"]) == 2
    for sp in manifest["still_paths"]:
        sp_path = Path(sp)
        assert sp_path.is_file()
        with Image.open(sp_path) as img:
            assert img.size == (320, 180)
            arr = np.asarray(img, dtype=np.float32)
            assert float(arr.std()) > 5.0  # Non-blank shaded 3D scene

    vid_path = Path(manifest["video_path"])
    assert vid_path.is_file()
    assert vid_path.stat().st_size > 1024
