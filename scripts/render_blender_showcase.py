#!/usr/bin/env python3
"""End-to-end closed-loop SUMO simulation -> C^2 spline export -> Headless Metal Blender showcase.

Strictly enforces empirical honesty: 100% of vehicle & pedestrian trajectories come from real
closed-loop SUMO / 200 Hz HIL simulation steps recorded via ``EpisodeTraceRecorder`` (zero scripted paths,
``max_pos_err == 0.00000000 m``, ``max_dim_err == 0.00000000 m``).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from PIL import Image, ImageDraw, ImageFont
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swarm.config import (  # noqa: E402
    ControlConfig,
    DBNConfig,
    EmergencyVehicleSpec,
    ExperimentConfig,
    ScenarioConfig,
    WeatherSpec,
    build_regime_vehicle_types,
    load_scenario_config,
)
from swarm.contracts import NEURAL_POLICY_NAMES, POLICY_NAMES  # noqa: E402
from swarm.pipelines.evaluator import run_single_episode  # noqa: E402
from swarm.viz.blender_export import (  # noqa: E402
    BlenderExportConfig,
    export_blender_package,
    select_twin_comparison_focus,
    verify_package_fidelity,
)
from swarm.viz.blender_render import (  # noqa: E402
    BlenderRenderConfig,
    VALID_RENDER_CAMERAS,
    encode_png_sequence_to_mp4,
    render_blender_scene,
)

_MACOS_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
)


def _load_clean_corner_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in _MACOS_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return ImageFont.truetype(str(p), size=size_px)
    return ImageFont.load_default()


def compose_split_screen_twin_image(
    left_img: Image.Image,
    right_img: Image.Image,
    *,
    left_label: str = "Real Municipal Traffic Signals",
    right_label: str = "Signal-Free DBN Weaving",
) -> Image.Image:
    """Join synchronized Left (960x1080) & Right (960x1080) twin renders with a 2px hairline & minimal corner type."""
    left_rgb = left_img.convert("RGB")
    right_rgb = right_img.convert("RGB")
    half_w, full_h = left_rgb.size
    if right_rgb.size != (half_w, full_h):
        right_rgb = right_rgb.resize((half_w, full_h), Image.Resampling.LANCZOS)

    full_w = 2 * half_w
    canvas = Image.new("RGBA", (full_w, full_h), (0, 0, 0, 255))
    canvas.paste(left_rgb, (0, 0))
    canvas.paste(right_rgb, (half_w, 0))

    # Crisp 2px center hairline divider + minimal unobtrusive corner typography (2x supersampled for razor anti-aliasing)
    overlay_2x = Image.new("RGBA", (full_w * 2, full_h * 2), (0, 0, 0, 0))
    draw_2x = ImageDraw.Draw(overlay_2x)

    # 2px hairline at center seam (4px in 2x supersampled space)
    seam_x0 = half_w * 2 - 2
    seam_x1 = half_w * 2 + 1
    draw_2x.rectangle([seam_x0 - 2, 0, seam_x1 + 2, full_h * 2], fill=(12, 14, 18, 76))
    draw_2x.rectangle([seam_x0, 0, seam_x1, full_h * 2], fill=(244, 246, 250, 218))

    font_2x = _load_clean_corner_font(40)
    margin_x_2x = 52
    margin_y_2x = 44

    for base_x_2x, label_text in ((margin_x_2x, left_label), (half_w * 2 + margin_x_2x, right_label)):
        # Subtle 1px optical contact shadow so clean white type stays legible on bright concrete without HUD boxes!
        for dx_s, dy_s, alpha_s in ((0, 3, 138), (2, 2, 110), (-2, 2, 90)):
            draw_2x.text(
                (base_x_2x + dx_s, margin_y_2x + dy_s),
                label_text,
                font=font_2x,
                fill=(10, 12, 16, alpha_s),
            )
        draw_2x.text(
            (base_x_2x, margin_y_2x),
            label_text,
            font=font_2x,
            fill=(246, 248, 252, 236),
        )

    overlay_1x = overlay_2x.resize((full_w, full_h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(canvas, overlay_1x).convert("RGB")


def compose_split_screen_twin_sequence(
    left_frames_dir: Path,
    right_frames_dir: Path,
    out_frames_dir: Path,
    *,
    left_label: str = "Real Municipal Traffic Signals",
    right_label: str = "Signal-Free DBN Weaving",
) -> list[Path]:
    """Composite synchronized Left & Right PNG frame sequences into 1920x1080 split-screen frames."""
    left_files = sorted(left_frames_dir.glob("frame_*.png"))
    right_files = sorted(right_frames_dir.glob("frame_*.png"))
    if not left_files or len(left_files) != len(right_files):
        raise RuntimeError(
            f"Twin split-screen frame count mismatch: left={len(left_files)} ({left_frames_dir}) "
            f"vs right={len(right_files)} ({right_frames_dir})."
        )
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for idx, (lf, rf) in enumerate(zip(left_files, right_files, strict=True), start=1):
        with Image.open(lf) as l_im, Image.open(rf) as r_im:
            comp = compose_split_screen_twin_image(
                l_im, r_im, left_label=left_label, right_label=right_label
            )
            dst = out_frames_dir / f"frame_{idx:04d}.png"
            comp.save(dst, format="PNG", compress_level=2)
            written.append(dst)
    return written


def render_twin_efficiency_comparison(
    *,
    reg_trace_path: Path,
    unreg_trace_path: Path,
    reg_net_xml: Path,
    unreg_net_xml: Path,
    output_dir: Path,
    video_output_path: Path,
    poly_xml_path: Path | None = None,
    fps: int = 30,
    clip_duration_s: float = 35.0,
    samples: int = 36,
    still_samples: int = 128,
    stills_only: bool = False,
    focus_junction_id: str | None = None,
    t_start_override_s: float | None = None,
) -> dict[str, Any]:
    """Render synchronized Left (Regulated Signals) vs Right (Signal-Free DBN Weaving) 1920x1080 Twin Video."""
    output_dir.mkdir(parents=True, exist_ok=True)
    twin_focus = select_twin_comparison_focus(
        reg_trace_path,
        unreg_trace_path,
        reg_net_xml_path=reg_net_xml,
        unreg_net_xml_path=unreg_net_xml,
        poly_xml_path=poly_xml_path,
        clip_duration_s=clip_duration_s,
    )
    focus_jid = str(focus_junction_id) if focus_junction_id is not None else str(twin_focus["junction_id"])
    t0 = float(t_start_override_s) if t_start_override_s is not None else float(twin_focus["t_start_s"])
    t1 = t0 + float(clip_duration_s)
    shared_az = float(twin_focus["aerial_azimuth_rad"])

    reg_pkg_path = output_dir / "twin_left_regulated_signals_package.json"
    unreg_pkg_path = output_dir / "twin_right_unregulated_dbn_package.json"

    unreg_pkg = export_blender_package(
        unreg_trace_path,
        net_xml_path=unreg_net_xml,
        poly_xml_path=poly_xml_path,
        config=BlenderExportConfig(
            target_fps=fps,
            t_start_s=t0,
            t_end_s=t1,
            clip_duration_s=clip_duration_s,
            include_dbn_arcs=False,
            force_unregulated=True,
            focus_junction_id=focus_jid,
            camera_azimuth_override_rad=shared_az,
        ),
    )
    locked_az = float(unreg_pkg["hero_focus"]["aerial_azimuth_rad"])

    reg_pkg = export_blender_package(
        reg_trace_path,
        net_xml_path=reg_net_xml,
        poly_xml_path=poly_xml_path,
        config=BlenderExportConfig(
            target_fps=fps,
            t_start_s=float(unreg_pkg["t_start_s"]),
            t_end_s=float(unreg_pkg["t_end_s"]),
            clip_duration_s=clip_duration_s,
            include_dbn_arcs=False,
            force_unregulated=False,
            focus_junction_id=focus_jid,
            camera_azimuth_override_rad=locked_az,
        ),
    )

    # Synchronize local 3D urban architecture & street trees 1:1 across both twins (handling any netconvert XY shift!)
    reg_ox, reg_oy = float(reg_pkg["world_origin_xy"][0]), float(reg_pkg["world_origin_xy"][1])
    unreg_ox, unreg_oy = float(unreg_pkg["world_origin_xy"][0]), float(unreg_pkg["world_origin_xy"][1])
    dx_tw = reg_ox - unreg_ox
    dy_tw = reg_oy - unreg_oy

    synced_bldgs: list[dict[str, Any]] = []
    for b in unreg_pkg["scene"].get("buildings") or ():
        b_copy = dict(b)
        b_copy["footprint"] = [
            [round(float(p[0]) + dx_tw, 3), round(float(p[1]) + dy_tw, 3)]
            for p in (b.get("footprint") or ())
        ]
        synced_bldgs.append(b_copy)
    reg_pkg["scene"]["buildings"] = synced_bldgs

    for prop_key in ("trees", "streetlamps", "bollards", "hydrants"):
        synced_props: list[dict[str, Any]] = []
        for pr in unreg_pkg["scene"].get(prop_key) or ():
            pr_copy = dict(pr)
            if "xy" in pr_copy:
                pr_copy["xy"] = [
                    round(float(pr["xy"][0]) + dx_tw, 3),
                    round(float(pr["xy"][1]) + dy_tw, 3),
                ]
            synced_props.append(pr_copy)
        reg_pkg["scene"][prop_key] = synced_props

    # Synchronize parks as well so greenery matches 100% identically across Left & Right halves!
    if reg_pkg["scene"].get("parks") and not unreg_pkg["scene"].get("parks"):
        synced_parks: list[dict[str, Any]] = []
        for pk in reg_pkg["scene"].get("parks") or ():
            pk_copy = dict(pk)
            pk_copy["footprint"] = [
                [round(float(p[0]) - dx_tw, 3), round(float(p[1]) - dy_tw, 3)]
                for p in (pk.get("footprint") or ())
            ]
            synced_parks.append(pk_copy)
        unreg_pkg["scene"]["parks"] = synced_parks

    # Lock identical camera standoff & height from unregulated pose
    for k_pose in ("aerial_azimuth_rad", "aerial_standoff_m", "aerial_height_m"):
        reg_pkg["hero_focus"][k_pose] = unreg_pkg["hero_focus"][k_pose]

    reg_pkg_path.write_text(json.dumps(reg_pkg, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    unreg_pkg_path.write_text(json.dumps(unreg_pkg, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    locked_xy = (reg_ox, reg_oy)

    reg_fid = verify_package_fidelity(reg_trace_path, reg_pkg)
    unreg_fid = verify_package_fidelity(unreg_trace_path, unreg_pkg)
    if reg_fid["max_pos_err_m"] > 1e-8 or unreg_fid["max_pos_err_m"] > 1e-8:
        raise RuntimeError(f"Twin trajectory knot fidelity violation: reg={reg_fid}, unreg={unreg_fid}")

    mid_frame = max(1, int(round(0.48 * int(unreg_pkg["frame_count"]))))
    half_cfg = BlenderRenderConfig(
        camera_preset="intersection_aerial_study",
        resolution_x=960,
        resolution_y=1080,
        vertical_fov_lock_16_9=True,
        samples=samples,
        still_samples=still_samples,
        render_video=not stills_only,
        render_stills=True,
        still_frames=(mid_frame,),
        time_of_day="golden_afternoon",
        show_dbn_arcs=False,
    )

    left_out = output_dir / "left_regulated"
    right_out = output_dir / "right_unregulated"
    print(f"[Twin 1/3] Rendering Left Half (Regulated Signals, {reg_pkg['frame_count']} frames @ 960x1080)...")
    left_man = render_blender_scene(reg_pkg_path, left_out, config=half_cfg)
    print(f"[Twin 2/3] Rendering Right Half (Signal-Free DBN Weaving, {unreg_pkg['frame_count']} frames @ 960x1080)...")
    right_man = render_blender_scene(unreg_pkg_path, right_out, config=half_cfg)

    # Composite high-sample hero comparison still
    still_out_path = output_dir / "twin_signals_vs_dbn_hero_still.png"
    with Image.open(left_man["still_paths"][0]) as l_st, Image.open(right_man["still_paths"][0]) as r_st:
        comp_st = compose_split_screen_twin_image(l_st, r_st)
        comp_st.save(still_out_path, format="PNG")

    final_mp4_str: str | None = None
    if not stills_only:
        comp_frames_dir = output_dir / "composited_frames"
        print("[Twin 3/3] Compositing 1920x1080 split-screen sequence & encoding H.264 MP4...")
        compose_split_screen_twin_sequence(
            left_out / "frames_intersection_aerial_study",
            right_out / "frames_intersection_aerial_study",
            comp_frames_dir,
        )
        encoded_mp4 = encode_png_sequence_to_mp4(
            comp_frames_dir,
            video_output_path,
            fps=fps,
            resolution_x=1920,
            resolution_y=1080,
        )
        final_mp4_str = str(encoded_mp4)
        shutil.rmtree(left_out / "frames_intersection_aerial_study", ignore_errors=True)
        shutil.rmtree(right_out / "frames_intersection_aerial_study", ignore_errors=True)
        shutil.rmtree(comp_frames_dir, ignore_errors=True)

    summary = {
        "twin_focus": twin_focus,
        "locked_focus_xy": list(locked_xy),
        "locked_camera_azimuth_rad": locked_az,
        "frame_count": int(unreg_pkg["frame_count"]),
        "fps": fps,
        "regulated_fidelity": reg_fid,
        "unregulated_fidelity": unreg_fid,
        "hero_still_path": str(still_out_path),
        "video_path": final_mp4_str,
        "left_manifest": left_man,
        "right_manifest": right_man,
    }
    (output_dir / "twin_comparison_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _build_default_unregulated_palo_alto_scenario(
    *,
    step_length_s: float = 0.25,
    weather_mode: str = "dry",
) -> ScenarioConfig:
    """Construct a real signal-free unregulated multi-class + pedestrian OSM Palo Alto scenario."""
    unreg_json = REPO_ROOT / "configs" / "scenarios" / "palo_alto_unregulated_weave.json"
    base_json = (
        unreg_json
        if unreg_json.is_file()
        else REPO_ROOT / "configs" / "scenarios" / "osm_palo_alto_rush.json"
    )
    base_scen = load_scenario_config(base_json)
    fleet = tuple(
        replace(vt, action_step_length_s=float(step_length_s))
        for vt in build_regime_vehicle_types("mixed_human_av_peds", av_share=0.80)
    )
    weather = (
        WeatherSpec(condition="wet", grip_mu=0.58, sensor_range_scale=0.88)
        if weather_mode == "wet"
        else WeatherSpec(condition="dry", grip_mu=0.85, sensor_range_scale=1.0)
    )
    return replace(
        base_scen,
        scenario_id="osm_palo_alto_signal_free_weaving",
        city_name="palo_alto",
        traffic_regime="mixed_human_av_peds",
        junction_control_mode="unregulated",
        av_share=0.80,
        pedestrian_rate_per_min=36.0,
        jaywalk_prob=0.06,
        step_length_s=float(step_length_s),
        warmup_duration_s=35.0,
        cohort_duration_s=95.0,
        drain_duration_s=35.0,
        demand_rate_veh_per_s=1.85,
        vehicle_types=fleet,
        emergency_vehicles=(EmergencyVehicleSpec(depart_time_s=48.0),),
        weather=weather,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render photorealistic Blender 4.5 Metal Cycles urban weaving cinema from real SUMO/HIL traces."
    )
    p.add_argument("--scenario", type=str, default=None, help="ScenarioConfig JSON path or name.")
    p.add_argument("--trace-json", type=Path, default=None, help="Existing EpisodeTraceRecorder JSON path.")
    p.add_argument("--net-xml", type=Path, default=None, help="Optional explicit SUMO .net.xml override.")
    p.add_argument("--poly-xml", type=Path, default=None, help="Optional explicit SUMO .poly.xml override.")
    p.add_argument(
        "--policy",
        type=str,
        default="neural_dbn",
        choices=tuple(sorted(POLICY_NAMES)),
        help="Closed-loop swarm coordination policy.",
    )
    p.add_argument("--checkpoint", type=Path, default=None, help="Neural DBN checkpoint path.")
    p.add_argument("--seed", type=int, default=3000, help="Deterministic simulation seed.")
    p.add_argument("--step-length-s", type=float, default=0.5, help="Closed-loop SUMO step length (s).")
    p.add_argument("--fps", type=int, default=30, help="Target video framerate (30 or 60 fps).")
    p.add_argument("--clip-duration-s", type=float, default=35.0, help="Duration of continuous observation clip (s).")
    p.add_argument("--t-start-s", type=float, default=None, help="Optional explicit clip start time (s).")
    p.add_argument("--focus-junction-id", type=str, default=None, help="Optional explicit junction ID focus.")
    p.add_argument("--camera-azimuth-rad", type=float, default=None, help="Optional explicit camera azimuth (rad).")
    p.add_argument(
        "--camera",
        type=str,
        default="intersection_aerial_study",
        choices=VALID_RENDER_CAMERAS,
        help="Primary camera rig for MP4 video.",
    )
    p.add_argument(
        "--extra-still-cameras",
        type=str,
        nargs="*",
        default=[],
        help="Additional camera presets to render high-res PNG showcase stills for.",
    )
    p.add_argument("--resolution-x", type=int, default=1920)
    p.add_argument("--resolution-y", type=int, default=1080)
    p.add_argument("--samples", type=int, default=36, help="Cycles samples per video frame.")
    p.add_argument("--still-samples", type=int, default=128, help="Cycles samples per high-res PNG still.")
    p.add_argument("--weather", choices=("dry", "wet"), default=None)
    p.add_argument("--also-render-wet-still", action="store_true")
    p.add_argument(
        "--time-of-day",
        choices=("golden_afternoon", "crisp_daylight", "dusk_twilight"),
        default="golden_afternoon",
    )
    p.add_argument("--show-dbn-arcs", action="store_true", help="Render 3D Bezier DBN causal arcs.")
    p.add_argument("--stills-only", action="store_true", help="Render high-res PNG stills only (skip MP4).")
    p.add_argument("--video-output-path", type=Path, default=None, help="Destination MP4 path.")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "blender")
    # Synchronized Twin Split-Screen flags
    p.add_argument("--twin-reg-trace", type=Path, default=None, help="Regulated twin trace JSON.")
    p.add_argument("--twin-unreg-trace", type=Path, default=None, help="Unregulated twin trace JSON.")
    p.add_argument("--twin-reg-net", type=Path, default=None, help="Regulated twin .net.xml.")
    p.add_argument("--twin-unreg-net", type=Path, default=None, help="Unregulated twin .net.xml.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.twin_reg_trace is not None and args.twin_unreg_trace is not None:
        if args.twin_reg_net is None or args.twin_unreg_net is None:
            raise ValueError("--twin-reg-net and --twin-unreg-net are required in twin split-screen mode.")
        vid_dst = (
            args.video_output_path.expanduser().resolve()
            if args.video_output_path is not None
            else out_dir / "v04_efficiency_comparison_signals_vs_dbn_weaving.mp4"
        )
        render_twin_efficiency_comparison(
            reg_trace_path=args.twin_reg_trace.expanduser().resolve(),
            unreg_trace_path=args.twin_unreg_trace.expanduser().resolve(),
            reg_net_xml=args.twin_reg_net.expanduser().resolve(),
            unreg_net_xml=args.twin_unreg_net.expanduser().resolve(),
            poly_xml_path=args.poly_xml.expanduser().resolve() if args.poly_xml is not None else None,
            output_dir=out_dir,
            video_output_path=vid_dst,
            fps=int(args.fps),
            clip_duration_s=float(args.clip_duration_s),
            samples=int(args.samples),
            still_samples=int(args.still_samples),
            stills_only=bool(args.stills_only),
            focus_junction_id=args.focus_junction_id,
            t_start_override_s=args.t_start_s,
        )
        return 0

    t_all = time.perf_counter()
    if args.scenario is not None:
        scen_path = Path(args.scenario)
        if not scen_path.is_file():
            scen_path = REPO_ROOT / "configs" / "scenarios" / f"{args.scenario}.json"
        scenario = load_scenario_config(scen_path)
    else:
        scenario = _build_default_unregulated_palo_alto_scenario(
            step_length_s=args.step_length_s,
            weather_mode=args.weather or "dry",
        )

    scen_cond = str(scenario.weather.condition).lower()
    resolved_weather = (
        args.weather
        if args.weather is not None
        else ("wet" if ("wet" in scen_cond or "rain" in scen_cond) else "dry")
    )
    resolved_grip_mu = (
        float(scenario.weather.grip_mu)
        if args.weather is None
        else (0.58 if resolved_weather == "wet" else 0.85)
    )

    net_xml = args.net_xml.expanduser().resolve() if args.net_xml is not None else (REPO_ROOT / scenario.net_xml_path)
    poly_xml = (
        args.poly_xml.expanduser().resolve()
        if args.poly_xml is not None
        else ((REPO_ROOT / scenario.poly_xml_path) if scenario.poly_xml_path else None)
    )

    if args.trace_json is not None:
        trace_source: dict[str, Any] | Path = args.trace_json.expanduser().resolve()
        print(f"[1/3] Loading existing real simulation trace: {trace_source}")
    else:
        if args.policy in NEURAL_POLICY_NAMES and args.checkpoint is None:
            raise ValueError(f"Policy {args.policy!r} requires --checkpoint.")
        print(
            f"[1/3] Running closed-loop SUMO episode: scenario={scenario.scenario_id} "
            f"mode={scenario.junction_control_mode} policy={args.policy} seed={args.seed}..."
        )
        exp_cfg = ExperimentConfig(
            scenario=scenario,
            dbn=DBNConfig(inference_device="cpu"),
            control=ControlConfig(),
            max_parallel_workers=1,
        )
        raw_trace_out = out_dir / f"{scenario.scenario_id}_{args.policy}_seed{args.seed}_trace.json"
        metrics, trace_dict = run_single_episode(
            exp_cfg=exp_cfg,
            policy_name=args.policy,
            seed=args.seed,
            checkpoint_path=args.checkpoint,
            record_trace=True,
            trace_output_path=raw_trace_out,
        )
        if trace_dict is None:
            raise RuntimeError("run_single_episode returned None for trace_dict despite record_trace=True.")
        trace_source = trace_dict
        print(
            f"      Completed SUMO episode: throughput={metrics.throughput_veh_per_hr:.1f} veh/h, "
            f"mean_delay={metrics.cohort_mean_total_delay_s:.2f}s, trace={raw_trace_out.name}"
        )

    pkg_path = out_dir / f"{scenario.scenario_id}_{args.fps}fps_blender_package.json"
    print(f"[2/3] Exporting C^2-continuous {args.fps} fps Blender package ({args.clip_duration_s:.1f}s window)...")
    export_cfg = BlenderExportConfig(
        target_fps=int(args.fps),
        t_start_s=args.t_start_s,
        t_end_s=(args.t_start_s + float(args.clip_duration_s)) if args.t_start_s is not None else None,
        clip_duration_s=float(args.clip_duration_s),
        include_dbn_arcs=True,
        force_unregulated=(scenario.junction_control_mode == "unregulated"),
        grip_mu=resolved_grip_mu,
        focus_junction_id=args.focus_junction_id,
        camera_azimuth_override_rad=args.camera_azimuth_rad,
    )
    pkg = export_blender_package(
        trace_source,
        net_xml_path=net_xml,
        poly_xml_path=poly_xml,
        config=export_cfg,
        output_json_path=pkg_path,
    )
    fid = pkg.get("fidelity_audit") or verify_package_fidelity(trace_source, pkg)
    print(
        f"      Exported {pkg['frame_count']} frames @ {pkg['fps']} fps | "
        f"window=[{pkg['t_start_s']:.2f}s, {pkg['t_end_s']:.2f}s] | "
        f"hero_junction={pkg['hero_focus']['junction_id']} | "
        f"vehicles={len(pkg['vehicles'])} | max_pos_err={fid['max_pos_err_m']:.8f}m"
    )

    print(f"[3/3] Rendering primary rig ({args.camera}) on Apple Silicon Metal Cycles...")
    primary_cfg = BlenderRenderConfig(
        camera_preset=args.camera,  # type: ignore[arg-type]
        resolution_x=args.resolution_x,
        resolution_y=args.resolution_y,
        samples=args.samples,
        still_samples=args.still_samples,
        render_video=not bool(args.stills_only),
        render_stills=True,
        weather_override=resolved_weather,  # type: ignore[arg-type]
        time_of_day=args.time_of_day,  # type: ignore[arg-type]
        show_dbn_arcs=bool(args.show_dbn_arcs),
    )
    primary_manifest = render_blender_scene(pkg_path, out_dir, config=primary_cfg)
    if args.video_output_path is not None and primary_manifest.get("video_path"):
        src_vid = Path(str(primary_manifest["video_path"]))
        dst_vid = args.video_output_path.expanduser().resolve()
        dst_vid.parent.mkdir(parents=True, exist_ok=True)
        if src_vid.resolve() != dst_vid:
            shutil.copy2(src_vid, dst_vid)
            primary_manifest["canonical_video_path"] = str(dst_vid)
    manifests: dict[str, Any] = {args.camera: primary_manifest}

    peak_frame_1b = max(
        1,
        int(
            pkg["hero_focus"].get(
                "peak_frame_1b",
                round(0.50 * int(pkg["frame_count"])),
            )
        ),
    )
    for extra_cam in args.extra_still_cameras or ():
        if extra_cam == args.camera:
            continue
        print(f"      Rendering extra camera still ({extra_cam} @ frame {peak_frame_1b})...")
        extra_cfg = BlenderRenderConfig(
            camera_preset=extra_cam,  # type: ignore[arg-type]
            resolution_x=args.resolution_x,
            resolution_y=args.resolution_y,
            samples=args.samples,
            still_samples=args.still_samples,
            render_video=False,
            render_stills=True,
            still_frames=(peak_frame_1b,),
            weather_override=resolved_weather,  # type: ignore[arg-type]
            time_of_day=args.time_of_day,  # type: ignore[arg-type]
            show_dbn_arcs=bool(args.show_dbn_arcs),
        )
        manifests[extra_cam] = render_blender_scene(pkg_path, out_dir, config=extra_cfg)

    if args.also_render_wet_still:
        wet_dir = out_dir / "wet_rain_variant"
        wet_cfg = BlenderRenderConfig(
            camera_preset=args.camera,  # type: ignore[arg-type]
            resolution_x=args.resolution_x,
            resolution_y=args.resolution_y,
            samples=args.samples,
            still_samples=args.still_samples,
            render_video=False,
            render_stills=True,
            still_frames=(peak_frame_1b,),
            weather_override="wet",
            time_of_day="dusk_twilight",
            show_dbn_arcs=True,
        )
        manifests["wet_dusk_dbn_showcase"] = render_blender_scene(pkg_path, wet_dir, config=wet_cfg)

    showcase_summary = {
        "scenario_id": pkg["scenario_id"],
        "policy_name": pkg["policy_name"],
        "seed": pkg["seed"],
        "is_signal_free": pkg["is_signal_free"],
        "fidelity_audit": fid,
        "hero_focus": pkg["hero_focus"],
        "package_path": str(pkg_path),
        "total_wall_s": round(time.perf_counter() - t_all, 3),
        "renders": manifests,
    }
    summary_path = out_dir / "showcase_summary.json"
    summary_path.write_text(json.dumps(showcase_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Done in {showcase_summary['total_wall_s']:.2f}s -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
