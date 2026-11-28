#!/usr/bin/env python3
"""Render an audited 24-second photorealistic Blender 4.x cinema clip on a heavy real-world municipal flow.

Strictly enforces Auditor Gates `I-V1`, `I-V2`, and `I-R2`:
- Uses frozen zero-shot v2.1 DBN & policy checkpoints verified by SHA-256 sidecar metadata.
- Runs unscripted `TrafficSimulator(dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")` on real-world
  municipal demand cohorts with zero trajectory smoothing or cherry-picking.
- Verifies exact `0.00000000 m` knot pass-through and exact 1:1 collider dimensions before rendering.
- Overlays a 100% trace-grounded live telemetry HUD and writes a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

logger = logging.getLogger(__name__)

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
from PIL import Image
import torch

torch.set_num_threads(4)

from nextgen.data.dataset import file_sha256
from nextgen.env.simulator import TrafficSimulator
from nextgen.policy.coordinator import EmergentDBNCoordinator
from nextgen.policy.meu import MEUConfig
from nextgen.realworld.municipal import load_municipal_benchmark
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy
from nextgen.viz.blender_bridge import (
    NextGenBlenderExportConfig,
    build_blender_city_scene,
    export_nextgen_blender_package,
    load_blender_render_engine,
    overlay_single_view_hud_image,
)
from nextgen.viz.run_stage7_viz import (
    _extract_named_qa_frames,
    _resolve_checkpoint_and_meta,
    _to_repo_relative_path,
    render_single_clip_with_hud,
)


def _format_scenario_label(benchmark_id: str, window_idx: int, n_total: int, dur_s: float) -> str:
    rate_vph = int(round((float(n_total) / max(1.0, float(dur_s))) * 3600.0))
    if benchmark_id == "saltlake2_udot":
        return f"Salt Lake City 400S (Real UDOT Rush W{window_idx})  ·  {rate_vph:,} veh/h demand"
    if benchmark_id == "cologne8":
        return f"Cologne 8-Junction Rush (TAPAS W{window_idx})  ·  {rate_vph:,} veh/h demand"
    if benchmark_id == "berlin_doerpfeldstr":
        return f"Berlin-Adlershof Corridor (DLR W{window_idx})  ·  {rate_vph:,} veh/h demand"
    return f"{benchmark_id} W{window_idx}  ·  {rate_vph:,} veh/h demand"


def _load_dbn_snapshots_payload(snaps_path: Path, expected_trace_sha256: str) -> list[dict[str, Any]]:
    """Load DBN snapshots from either a raw list JSON or a pre-registered `{snapshots, trace_sha256}` bundle."""
    raw = json.loads(snaps_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        snap_sha = str(raw.get("trace_sha256", ""))
        if snap_sha and expected_trace_sha256 and snap_sha != expected_trace_sha256:
            msg = (
                f"Snapshot bundle trace_sha256 mismatch for {snaps_path}: "
                f"bundle={snap_sha} != trace={expected_trace_sha256}"
            )
            logger.error(msg)
            raise ValueError(msg)
        dbn_snaps = raw.get("snapshots")
    else:
        dbn_snaps = raw
    if not isinstance(dbn_snaps, list) or not dbn_snaps:
        msg = f"Cached DBN snapshots file is empty or malformed: {snaps_path}"
        logger.error(msg)
        raise ValueError(msg)
    return dbn_snaps


def run_realworld_cinema(
    *,
    benchmark_id: str = "saltlake2_udot",
    window_idx: int = 4,
    dbn_checkpoint: Path | str = "outputs/nextgen/models/dbn_updater_v21.pt",
    policy_checkpoint: Path | str = "outputs/nextgen/models/weaving_policy_v21.pt",
    output_dir: Path | str = "outputs/nextgen/viz_v21",
    max_time_s: float = 420.0,
    clip_duration_s: float = 24.0,
    fps: int = 24,
    res_x: int = 1280,
    res_y: int = 720,
    samples: int = 24,
    camera_preset: str = "cinematic_approach_weave",
    focus_junction_id: str | None = None,
    enable_hud: bool = True,
    preview_only: bool = False,
    reuse_trace: bool = False,
    trace_path_override: Path | str | None = None,
    snapshots_path_override: Path | str | None = None,
    version_tag: str = "v21",
    min_dbn_omega: float = 0.45,
    max_dbn_arcs_per_frame: int = 6,
    policy_label_override: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    if version_tag not in ("v21", "v22"):
        msg = f"Unsupported version_tag {version_tag!r}; expected 'v21' or 'v22'."
        logger.error(msg)
        raise ValueError(msg)
    out_dir = Path(output_dir).expanduser().resolve()
    rw_dir = out_dir / "realworld"
    blender_dir = out_dir / "blender"
    rw_dir.mkdir(parents=True, exist_ok=True)
    blender_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_municipal_benchmark(benchmark_id)
    network = bundle.network
    win = bundle.windows[int(window_idx)]
    win_dur_s = float(win.source_t_end_s) - float(win.source_t_start_s)

    stem = f"{benchmark_id}_W{window_idx}_neural_dbn_meu"
    trace_path = (
        Path(trace_path_override).expanduser().resolve()
        if trace_path_override is not None
        else (rw_dir / f"{stem}.json")
    )
    snaps_path = (
        Path(snapshots_path_override).expanduser().resolve()
        if snapshots_path_override is not None
        else (rw_dir / f"{stem}_dbn_snapshots.json")
    )

    dbn_ckpt_p, dbn_meta_p = _resolve_checkpoint_and_meta(dbn_checkpoint, require_meta=True)
    pol_ckpt_p, pol_meta_p = _resolve_checkpoint_and_meta(policy_checkpoint, require_meta=True)

    if reuse_trace or trace_path_override is not None:
        if not trace_path.is_file():
            msg = f"Cannot --reuse-trace: cached trace file does not exist: {trace_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        if not snaps_path.is_file():
            msg = f"Cannot --reuse-trace: cached DBN snapshots file does not exist: {snaps_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        if verbose:
            print(f"[RealWorld Cinema] Loading pre-registered trace & DBN snapshots from {trace_path}...", flush=True)
        trace_dict = json.loads(trace_path.read_text(encoding="utf-8"))
        if not isinstance(trace_dict, dict) or not trace_dict.get("frames") or not trace_dict.get("trace_sha256"):
            msg = f"Cached trace file is corrupted or missing required keys (frames/trace_sha256): {trace_path}"
            logger.error(msg)
            raise ValueError(msg)
        dbn_snaps = _load_dbn_snapshots_payload(snaps_path, str(trace_dict["trace_sha256"]))
    else:
        if verbose:
            print(
                f"[RealWorld Cinema] Running unscripted zero-shot rollout on {benchmark_id}:W{window_idx} "
                f"({len(win.cohort.vehicles)} cars in {win_dur_s:.0f}s)...",
                flush=True,
            )
        t_sim = time.perf_counter()
        dbn_model, _ = load_trained_dbn(dbn_ckpt_p, meta_path=dbn_meta_p, verify_sha256=True)
        pol_model, _ = load_trained_policy(pol_ckpt_p, meta_path=pol_meta_p, verify_sha256=True)
        coord = EmergentDBNCoordinator(
            dbn_model,
            pol_model,
            mode="meu",
            ablation="none",
            meu_config=MEUConfig(),
            deterministic=True,
            record_snapshots=True,
            device="cpu",
        )
        sim = TrafficSimulator(
            network,
            win.cohort,
            dt_ctrl=0.10,
            dt_phys=0.02,
            signal_mode="none",
            record_trace=True,
        )
        coord.reset(network)
        while not sim.is_done and sim.t < float(max_time_s) - 1e-9:
            sim.step(coord.act(sim))
        trace_dict = sim.export_trace()
        dbn_snaps = list(coord.snapshots)
        trace_path.write_text(
            json.dumps(trace_dict, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
            encoding="utf-8",
        )
        snaps_path.write_text(
            json.dumps(dbn_snaps, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
            encoding="utf-8",
        )
        m = trace_dict["metrics"]
        if verbose:
            print(
                f"  -> Completed in {time.perf_counter() - t_sim:.1f}s | cars={m['n_total']} "
                f"cols={m['collision_pairs']} min_clr={m['min_obb_clearance_m']:+.3f}m "
                f"delay={m['mean_delay_all_s']:.2f}s nonstop={m['nonstop_rate']:.1%} "
                f"comp={m['completion_rate']:.1%} sha={trace_dict['trace_sha256'][:12]}",
                flush=True,
            )

    # Export Blender package & strictly verify 0.0 m knot fidelity
    city_scene = build_blender_city_scene(network, is_signal_free=True)
    pkg_path = blender_dir / f"{version_tag}_realworld_{benchmark_id}_W{window_idx}_package.json"
    pkg = export_nextgen_blender_package(
        trace_dict,
        network,
        dbn_snapshots=dbn_snaps,
        config=NextGenBlenderExportConfig(
            target_fps=fps,
            clip_duration_s=clip_duration_s,
            focus_junction_id=focus_junction_id,
            camera_mode="approach",
            include_dbn_arcs=True,
            min_dbn_omega=float(min_dbn_omega),
            max_dbn_arcs_per_frame=int(max_dbn_arcs_per_frame),
            dbn_arc_radius_m=32.0,
            is_signal_free=True,
            is_av_fleet=True,
            policy_name="neural_dbn_meu",
        ),
        city_scene_override=city_scene,
        output_json_path=pkg_path,
    )
    fid = pkg["fidelity_audit"]
    assert fid["max_pos_err_m"] == 0.0, f"Knot fidelity failure: {fid}"
    assert fid["max_dim_err_m"] == 0.0, f"Collider dim fidelity failure: {fid}"

    # Summarize real vehicle activity inside the automatically chosen 24s window
    t_lo, t_hi = float(pkg["t_start_s"]), float(pkg["t_end_s"])
    j_focus = network.junctions[pkg["hero_focus"]["junction_id"]]
    jx, jy = float(j_focus.xy[0]), float(j_focus.xy[1])
    win_frames = [fr for fr in trace_dict["frames"] if t_lo - 1e-6 <= float(fr["t"]) <= t_hi + 1e-6]
    near_counts = [
        sum(1 for v in fr["vehicles"] if math.hypot(float(v["x"]) - jx, float(v["y"]) - jy) <= 60.0)
        for fr in win_frames
    ]
    moving_counts = [
        sum(
            1
            for v in fr["vehicles"]
            if math.hypot(float(v["x"]) - jx, float(v["y"]) - jy) <= 60.0 and float(v.get("v", 0.0)) >= 1.5
        )
        for fr in win_frames
    ]
    mean_arcs = float(np.mean([len(fr["arcs"]) for fr in pkg["dbn_arcs_by_frame"]])) if pkg["dbn_arcs_by_frame"] else 0.0
    if verbose:
        hf = pkg["hero_focus"]
        print(
            f"[RealWorld Cinema] Package verified (0.0m err) | junc={hf['junction_id']} "
            f"window=[{t_lo:.1f}s..{t_hi:.1f}s] ({pkg['frame_count']} frames) | "
            f"cam standoff={hf['approach_standoff_m']:.1f}m height={hf['approach_height_m']:.1f}m "
            f"elev={hf['approach_elevation_deg']:.1f}deg occ={hf['approach_occluded_rays']} | "
            f"cars<=60m avg={np.mean(near_counts):.1f} (max {max(near_counts)}), moving avg={np.mean(moving_counts):.1f}, "
            f"avg_dbn_arcs={mean_arcs:.1f}",
            flush=True,
        )

    bmod = load_blender_render_engine()
    m = trace_dict["metrics"]
    ver_disp = "v2.2" if version_tag == "v22" else "v2.1"
    policy_label = policy_label_override or f"Lightless Neural-DBN {ver_disp}  ·  Zero-Shot Real-World"
    scenario_label = _format_scenario_label(benchmark_id, window_idx, int(m["n_total"]), win_dur_s)

    if preview_only:
        prev_dir = rw_dir / f"_preview_{benchmark_id}_W{window_idx}"
        shutil.rmtree(prev_dir, ignore_errors=True)
        prev_dir.mkdir(parents=True, exist_ok=True)
        n_f = int(pkg["frame_count"])
        sample_f = (max(1, int(round(0.10 * n_f))), max(1, int(round(0.50 * n_f))), max(1, int(round(0.90 * n_f))))
        cfg = bmod.BlenderRenderConfig(
            camera_preset=camera_preset,
            resolution_x=res_x,
            resolution_y=res_y,
            samples=samples,
            still_samples=samples,
            render_video=False,
            render_stills=True,
            still_frames=sample_f,
            motion_blur=True,
            use_dof=True,
            fstop=9.0,
            time_of_day="golden_afternoon",
            show_dbn_arcs=True,
            prefer_gpu=True,
        )
        man = bmod.render_blender_scene(pkg_path, prev_dir, config=cfg)
        preview_out: list[str] = []
        hud_frames = pkg["hud_timeline"]["frames"]
        t_sha = str(pkg["audit_binding"]["trace_sha256"])
        for still_p_str, f_1b in zip(sorted(man.get("still_paths") or ()), sample_f):
            src_im = Image.open(still_p_str).convert("RGB")
            if enable_hud:
                f_idx = max(0, min(len(hud_frames) - 1, f_1b - 1))
                src_im = overlay_single_view_hud_image(
                    src_im,
                    hud_frames[f_idx],
                    policy_label=policy_label,
                    scenario_label=scenario_label,
                    trace_sha256=t_sha,
                    show_dbn_legend=True,
                )
            dst_p = rw_dir / f"preview_{benchmark_id}_W{window_idx}_f{f_1b:04d}.png"
            src_im.save(dst_p)
            preview_out.append(str(dst_p))
            if verbose:
                print(f"  Saved preview still: {dst_p}", flush=True)
        return {"preview_stills": preview_out, "hero_focus": pkg["hero_focus"], "fidelity_audit": fid}

    dur_tag = f"{int(round(clip_duration_s))}s"
    short_city = "saltlake_rush" if benchmark_id == "saltlake2_udot" else f"{benchmark_id}_W{window_idx}"
    mp4_path = blender_dir / f"{version_tag}_realworld_{short_city}_{dur_tag}.mp4"
    work_dir = blender_dir / f"_work_realworld_{short_city}"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    man = render_single_clip_with_hud(
        bmod,
        pkg_path,
        pkg,
        mp4_path,
        work_dir,
        camera_preset=camera_preset,
        res_x=res_x,
        res_y=res_y,
        fps=fps,
        samples=samples,
        show_dbn_arcs=True,
        enable_hud=enable_hud,
        policy_label=policy_label,
        scenario_label=scenario_label,
    )
    qa_entries = _extract_named_qa_frames(
        bmod,
        mp4_path,
        blender_dir,
        f"qa_{version_tag}_realworld_{short_city}",
        int(pkg["frame_count"]),
        6,
        manifest_root_dir=out_dir,
    )
    shutil.rmtree(work_dir, ignore_errors=True)

    result = {
        "benchmark_id": benchmark_id,
        "window_index": int(window_idx),
        "version_tag": version_tag,
        "source_window_s": [float(win.source_t_start_s), float(win.source_t_end_s)],
        "dbn_checkpoint_path": _to_repo_relative_path(dbn_ckpt_p, output_dir=out_dir),
        "dbn_checkpoint_sha256": file_sha256(dbn_ckpt_p),
        "policy_checkpoint_path": _to_repo_relative_path(pol_ckpt_p, output_dir=out_dir),
        "policy_checkpoint_sha256": file_sha256(pol_ckpt_p),
        "trace_path": _to_repo_relative_path(trace_path, output_dir=out_dir),
        "trace_file_sha256": file_sha256(trace_path),
        "snapshots_path": _to_repo_relative_path(snaps_path, output_dir=out_dir),
        "snapshots_file_sha256": file_sha256(snaps_path),
        "package_path": _to_repo_relative_path(pkg_path, output_dir=out_dir),
        "package_sha256": file_sha256(pkg_path),
        "video_path": _to_repo_relative_path(mp4_path, output_dir=out_dir),
        "video_sha256": file_sha256(mp4_path),
        "video_size_bytes": int(mp4_path.stat().st_size),
        "camera_preset": camera_preset,
        "hud_enabled": bool(enable_hud),
        "resolution": [int(res_x), int(res_y)],
        "fps": int(fps),
        "frame_count": int(pkg["frame_count"]),
        "window_s": [float(pkg["t_start_s"]), float(pkg["t_end_s"])],
        "hero_junction_id": str(pkg["hero_focus"]["junction_id"]),
        "hero_focus": pkg["hero_focus"],
        "window_traffic_stats": {
            "mean_cars_within_60m": round(float(np.mean(near_counts)), 2),
            "max_cars_within_60m": int(max(near_counts)),
            "mean_moving_cars_within_60m": round(float(np.mean(moving_counts)), 2),
            "mean_dbn_arcs_per_frame": round(mean_arcs, 2),
        },
        "render_wall_s": float(man["video_render_s"]),
        "total_wall_s": round(time.perf_counter() - t0_all, 2),
        "gpu_backend": man["gpu_backend"],
        "fidelity_audit": fid,
        "audit_binding": pkg["audit_binding"],
        "qa_frames": qa_entries,
    }
    manifest_name = "realworld_cinema_manifest_v22.json" if version_tag == "v22" else "realworld_cinema_manifest.json"
    manifest_path = out_dir / manifest_name
    manifest_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if verbose:
        print(
            f"[RealWorld Cinema] DONE: {mp4_path.name} ({mp4_path.stat().st_size / (1024*1024):.2f} MB, "
            f"sha={result['video_sha256'][:12]}, render={man['video_render_s']:.1f}s)",
            flush=True,
        )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 24s cinematic Blender video of heavy real-world traffic.")
    ap.add_argument("--benchmark", default="saltlake2_udot")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--dbn-checkpoint", default="outputs/nextgen/models/dbn_updater_v21.pt")
    ap.add_argument("--policy-checkpoint", default="outputs/nextgen/models/weaving_policy_v21.pt")
    ap.add_argument("--clip-s", type=float, default=24.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--res-x", type=int, default=1280)
    ap.add_argument("--res-y", type=int, default=720)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--camera-preset", default="cinematic_approach_weave")
    ap.add_argument("--focus-junction", default=None)
    ap.add_argument("--output-dir", default="outputs/nextgen/viz_v21")
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--reuse-trace", action="store_true")
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--snapshots-path", default=None)
    ap.add_argument("--version-tag", default="v21", choices=("v21", "v22"))
    ap.add_argument("--min-dbn-omega", type=float, default=0.45)
    ap.add_argument("--max-dbn-arcs", type=int, default=6)
    ap.add_argument("--no-hud", action="store_true")
    args = ap.parse_args()

    run_realworld_cinema(
        benchmark_id=args.benchmark,
        window_idx=args.window,
        dbn_checkpoint=args.dbn_checkpoint,
        policy_checkpoint=args.policy_checkpoint,
        output_dir=args.output_dir,
        clip_duration_s=args.clip_s,
        fps=args.fps,
        res_x=args.res_x,
        res_y=args.res_y,
        samples=args.samples,
        camera_preset=args.camera_preset,
        focus_junction_id=args.focus_junction,
        enable_hud=not args.no_hud,
        preview_only=args.preview_only,
        reuse_trace=args.reuse_trace,
        trace_path_override=args.trace_path,
        snapshots_path_override=args.snapshots_path,
        version_tag=args.version_tag,
        min_dbn_omega=args.min_dbn_omega,
        max_dbn_arcs_per_frame=args.max_dbn_arcs,
    )


if __name__ == "__main__":
    main()
