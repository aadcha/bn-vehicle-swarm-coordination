#!/usr/bin/env python3
"""End-to-end closed-loop SUMO simulation -> 60 fps C^2 export -> Headless Metal Blender showcase.

Strictly enforces empirical honesty: 100% of vehicle & pedestrian trajectories come from real
closed-loop SUMO simulation steps recorded via ``EpisodeTraceRecorder`` (zero scripted paths).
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
)
from swarm.viz.blender_render import (  # noqa: E402
    BlenderRenderConfig,
    VALID_RENDER_CAMERAS,
    render_blender_scene,
)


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
        description="Render photorealistic 60 fps Blender Metal Cycles urban weaving showcase from real SUMO traces."
    )
    p.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Optional ScenarioConfig JSON path (defaults to signal-free unregulated OSM Palo Alto).",
    )
    p.add_argument(
        "--trace-json",
        type=Path,
        default=None,
        help="Optional existing EpisodeTraceRecorder JSON path (skips re-running SUMO if provided).",
    )
    p.add_argument(
        "--policy",
        type=str,
        default="online_bic_dbn",
        choices=tuple(sorted(POLICY_NAMES)),
        help="Closed-loop swarm coordination policy.",
    )
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional v0.3 Neural DBN checkpoint.")
    p.add_argument("--seed", type=int, default=3002, help="Deterministic simulation seed.")
    p.add_argument(
        "--step-length-s",
        type=float,
        default=0.25,
        help="Closed-loop SUMO simulation step length (s) before 60 fps C^2 spline resampling.",
    )
    p.add_argument("--clip-duration-s", type=float, default=8.0, help="Duration of 60 fps clip to render (s).")
    p.add_argument(
        "--camera",
        type=str,
        default="intersection_weave_corner",
        choices=VALID_RENDER_CAMERAS,
        help="Primary camera rig for 60 fps MP4 video.",
    )
    p.add_argument(
        "--extra-still-cameras",
        type=str,
        nargs="*",
        default=["intersection_overhead_angle", "street_chase_weave", "city_hero_orbit"],
        help="Additional camera presets to render high-res PNG showcase stills for.",
    )
    p.add_argument("--resolution-x", type=int, default=1920)
    p.add_argument("--resolution-y", type=int, default=1080)
    p.add_argument("--samples", type=int, default=40, help="Cycles samples per video frame.")
    p.add_argument("--still-samples", type=int, default=96, help="Cycles samples per high-res PNG still.")
    p.add_argument(
        "--weather",
        choices=("dry", "wet"),
        default=None,
        help="Asphalt surface condition (defaults to scenario weather condition).",
    )
    p.add_argument(
        "--also-render-wet-still",
        action="store_true",
        help="Also render a wet-pavement rain reflection showcase PNG still.",
    )
    p.add_argument(
        "--time-of-day",
        choices=("golden_afternoon", "crisp_daylight", "dusk_twilight"),
        default="golden_afternoon",
    )
    p.add_argument("--show-dbn-arcs", action="store_true", help="Render 3D Bezier DBN causal arcs.")
    p.add_argument("--stills-only", action="store_true", help="Render high-res PNG stills only (skip MP4).")
    p.add_argument(
        "--video-output-path",
        type=Path,
        default=None,
        help="Optional explicit destination path to copy the rendered primary 60 fps MP4 to.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "blender",
        help="Output directory for exported package, PNG stills, MP4 video, and manifest.",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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

    net_xml = REPO_ROOT / scenario.net_xml_path
    poly_xml = (REPO_ROOT / scenario.poly_xml_path) if scenario.poly_xml_path else None

    if args.trace_json is not None:
        trace_source: dict[str, Any] | Path = args.trace_json.expanduser().resolve()
        print(f"[1/3] Loading existing real simulation trace: {trace_source}")
    else:
        if args.policy in NEURAL_POLICY_NAMES and args.checkpoint is None:
            raise ValueError(f"Policy {args.policy!r} requires --checkpoint.")
        print(
            f"[1/3] Running closed-loop SUMO episode: scenario={scenario.scenario_id} "
            f"mode={scenario.junction_control_mode} policy={args.policy} seed={args.seed} dt={scenario.step_length_s}s..."
        )
        exp_cfg = ExperimentConfig(
            scenario=scenario,
            dbn=DBNConfig(),
            control=ControlConfig(),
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

    pkg_path = out_dir / f"{scenario.scenario_id}_60fps_blender_package.json"
    print(f"[2/3] Exporting C^2-continuous 60 fps Blender package ({args.clip_duration_s:.1f}s window)...")
    export_cfg = BlenderExportConfig(
        target_fps=60,
        clip_duration_s=float(args.clip_duration_s),
        include_dbn_arcs=True,
        force_unregulated=(scenario.junction_control_mode == "unregulated"),
        grip_mu=resolved_grip_mu,
    )
    pkg = export_blender_package(
        trace_source,
        net_xml_path=net_xml,
        poly_xml_path=poly_xml,
        config=export_cfg,
        output_json_path=pkg_path,
    )
    if not pkg.get("is_signal_free", True):
        norm_signals: list[dict[str, Any]] = []
        for sig in pkg["scene"].get("signals") or ():
            if "stop_xy" in sig:
                norm_signals.append(dict(sig))
            else:
                tls_id = str(sig.get("tls_id", ""))
                links_by_edge = {
                    str(lk.get("edge_id", "")): int(lk.get("link_index", 0))
                    for lk in (sig.get("links") or ())
                }
                for pole in sig.get("poles") or ():
                    bxy = pole.get("base_xy")
                    if bxy and len(bxy) >= 2 and not str(pole.get("edge_id", "")).startswith(":"):
                        norm_signals.append(
                            {
                                "stop_xy": [float(bxy[0]), float(bxy[1])],
                                "tls_id": tls_id,
                                "link_index": links_by_edge.get(str(pole.get("edge_id", "")), 0),
                            }
                        )
        pkg["scene"]["signals"] = norm_signals
        for sb in pkg["scene"].get("stop_bars") or ():
            if "shape" not in sb and "p0" in sb and "p1" in sb:
                sb["shape"] = [sb["p0"], sb["p1"]]
        pkg_path.write_text(json.dumps(pkg, separators=(",", ":")), encoding="utf-8")
    print(
        f"      Exported {pkg['frame_count']} frames @ {pkg['fps']} fps | "
        f"window=[{pkg['t_start_s']:.2f}s, {pkg['t_end_s']:.2f}s] | "
        f"hero_junction={pkg['hero_focus']['junction_id']} | "
        f"vehicles={len(pkg['vehicles'])} | pedestrians={len(pkg['pedestrians'])} | "
        f"buildings={len(pkg['scene']['buildings'])}"
    )

    # 3a. Primary camera rig (high-res stills + 60 fps MP4 video)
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

    # 3b. Render crisp multi-angle showcase stills from the exact peak multi-vehicle weaving frame!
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
        print(f"      Rendering wet-rain reflection variant still ({args.camera} @ frame {peak_frame_1b})...")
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
