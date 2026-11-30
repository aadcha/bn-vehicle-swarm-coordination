"""Shared Blender 4.x clip packaging, HUD compositing, split-screen rendering, and QA extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from nextgen.data.dataset import file_sha256
from nextgen.env.network import RoadNetwork
from nextgen.viz.blender_bridge import (
    NextGenBlenderExportConfig,
    build_blender_city_scene,
    compose_split_screen_sequence,
    export_nextgen_blender_package,
    overlay_single_view_hud_sequence,
    select_synchronized_split_window,
)
from nextgen.viz.manifest import _to_repo_relative_path


def _build_shared_scenes(network: RoadNetwork) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build identical buildings/trees/lamps/parks once for both signalized and lightless renders."""
    scene_sig = build_blender_city_scene(network, is_signal_free=False)
    scene_free = dict(scene_sig)
    scene_free["is_signal_free"] = True
    scene_free["signals"] = []
    scene_free["stop_bars"] = []
    return scene_sig, scene_free


def _extract_named_qa_frames(
    blender_mod: Any,
    mp4_path: Path,
    out_dir: Path,
    prefix: str,
    frame_count: int,
    n_samples: int = 6,
    *,
    manifest_root_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract `n_samples` evenly spaced QA PNG frames from `mp4_path` with portable paths & SHAs."""
    if frame_count <= n_samples:
        f_nums = list(range(1, frame_count + 1))
    else:
        lo = max(1, int(round(0.06 * frame_count)))
        hi = max(lo + 1, int(round(0.94 * frame_count)))
        f_nums = sorted({int(round(x)) for x in np.linspace(lo, hi, n_samples)})

    tmp_qa = out_dir / f"_tmp_qa_{prefix}"
    shutil.rmtree(tmp_qa, ignore_errors=True)
    tmp_qa.mkdir(parents=True, exist_ok=True)
    raw_pngs = blender_mod.extract_mp4_sample_frames(mp4_path, tmp_qa, f_nums)

    qa_entries: list[dict[str, Any]] = []
    for src_p in sorted(raw_pngs):
        f_tok = src_p.stem.split("_")[-1]
        dst_p = out_dir / f"{prefix}_f{f_tok}.png"
        shutil.move(str(src_p), str(dst_p))
        qa_entries.append(
            {
                "frame_1based": int(f_tok),
                "path": _to_repo_relative_path(dst_p, output_dir=manifest_root_dir or out_dir),
                "sha256": file_sha256(dst_p),
                "size_bytes": int(dst_p.stat().st_size),
            }
        )
    shutil.rmtree(tmp_qa, ignore_errors=True)
    return qa_entries


def render_single_clip_with_hud(
    bmod: Any,
    pkg_path: Path,
    pkg: Mapping[str, Any],
    out_mp4: Path,
    work_dir: Path,
    *,
    camera_preset: str,
    res_x: int,
    res_y: int,
    fps: int,
    samples: int,
    show_dbn_arcs: bool,
    enable_hud: bool,
    policy_label: str,
    scenario_label: str,
) -> dict[str, Any]:
    """Render one Blender clip and optionally composite the trace-grounded live telemetry HUD."""
    raw_frames_dir = work_dir / "raw_frames"
    hud_frames_dir = work_dir / "hud_frames"
    cfg = bmod.BlenderRenderConfig(
        camera_preset=camera_preset,
        resolution_x=res_x,
        resolution_y=res_y,
        samples=samples,
        still_samples=max(samples, 32),
        render_video=not enable_hud,
        render_stills=False,
        frames_png_dir=str(raw_frames_dir) if enable_hud else None,
        motion_blur=True,
        use_dof=True,
        fstop=9.0,
        time_of_day="golden_afternoon",
        show_dbn_arcs=show_dbn_arcs,
        prefer_gpu=True,
    )
    man = bmod.render_blender_scene(pkg_path, work_dir, config=cfg)
    if enable_hud:
        overlay_single_view_hud_sequence(
            raw_frames_dir,
            hud_frames_dir,
            pkg["hud_timeline"],
            policy_label=policy_label,
            scenario_label=scenario_label,
            show_dbn_legend=show_dbn_arcs,
        )
        bmod.encode_png_sequence_to_mp4(hud_frames_dir, out_mp4, fps=fps, resolution_x=res_x, resolution_y=res_y)
    else:
        shutil.copy2(Path(man["video_path"]), out_mp4)
    return man


def _render_packaged_single_clip(
    bmod: Any,
    *,
    trace_dict: Mapping[str, Any],
    network: RoadNetwork,
    dbn_snapshots: Sequence[Mapping[str, Any]] | None,
    export_cfg: NextGenBlenderExportConfig,
    city_scene: Mapping[str, Any],
    pkg_path: Path,
    mp4_path: Path,
    work_dir: Path,
    qa_dir: Path,
    qa_prefix: str,
    manifest_root_dir: Path,
    camera_preset: str,
    res_x: int,
    res_y: int,
    fps: int,
    samples: int,
    enable_hud: bool,
    policy_label: str,
    scenario_label: str,
    require_interior_arterial: bool = False,
    extra_manifest_fields: Mapping[str, Any] | None = None,
    log_prefix: str = "",
    verbose: bool = True,
) -> dict[str, Any]:
    """Export, fidelity-verify, render, QA-extract, and package one single-camera Blender clip."""
    pkg = export_nextgen_blender_package(
        trace_dict,
        network,
        dbn_snapshots=dbn_snapshots,
        config=export_cfg,
        city_scene_override=city_scene,
        output_json_path=pkg_path,
    )
    fid = pkg["fidelity_audit"]
    assert fid["max_pos_err_m"] == 0.0, f"Vehicle knot fidelity failure: {fid}"
    assert fid["max_dim_err_m"] == 0.0, f"Collider dimension fidelity failure: {fid}"
    if export_cfg.prefer_pedestrians:
        assert fid["max_ped_pos_err_m"] == 0.0, f"Pedestrian knot fidelity failure: {fid}"
    if require_interior_arterial:
        assert bool(pkg["hero_focus"].get("is_interior_arterial")) is True

    shutil.rmtree(work_dir, ignore_errors=True)
    if verbose:
        focus_desc = (
            f"junctions={pkg['hero_focus'].get('corridor_junction_ids')}"
            if export_cfg.camera_mode == "corridor"
            else f"junction={pkg['hero_focus']['junction_id']}"
        )
        ped_note = f", {len(pkg['pedestrians'])} peds" if export_cfg.prefer_pedestrians else ""
        print(
            f"{log_prefix}{mp4_path.name} ({camera_preset}) | {focus_desc} "
            f"window=[{pkg['t_start_s']:.1f}s, {pkg['t_end_s']:.1f}s] ({pkg['frame_count']} frames{ped_note})...",
            flush=True,
        )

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
        show_dbn_arcs=export_cfg.include_dbn_arcs,
        enable_hud=enable_hud,
        policy_label=policy_label,
        scenario_label=scenario_label,
    )
    qa_entries = _extract_named_qa_frames(
        bmod, mp4_path, qa_dir, qa_prefix, int(pkg["frame_count"]), 6, manifest_root_dir=manifest_root_dir
    )
    shutil.rmtree(work_dir, ignore_errors=True)
    if verbose:
        print(
            f"    -> Rendered {mp4_path.name} ({mp4_path.stat().st_size / (1024 * 1024):.2f} MB, "
            f"{man['video_render_s']:.1f}s, backend={man['gpu_backend']})",
            flush=True,
        )

    entry: dict[str, Any] = {
        **(dict(extra_manifest_fields) if extra_manifest_fields else {}),
        "video_path": _to_repo_relative_path(mp4_path, output_dir=manifest_root_dir),
        "video_sha256": file_sha256(mp4_path),
        "video_size_bytes": int(mp4_path.stat().st_size),
        "package_path": _to_repo_relative_path(pkg_path, output_dir=manifest_root_dir),
        "package_sha256": file_sha256(pkg_path),
        "camera_preset": camera_preset,
        "hud_enabled": bool(enable_hud),
        "resolution": [int(res_x), int(res_y)],
        "fps": int(fps),
        "frame_count": int(pkg["frame_count"]),
        "window_s": [pkg["t_start_s"], pkg["t_end_s"]],
        "show_dbn_arcs": bool(export_cfg.include_dbn_arcs),
        "render_wall_s": man["video_render_s"],
        "gpu_backend": man["gpu_backend"],
        "fidelity_audit": fid,
        "audit_binding": pkg["audit_binding"],
        "qa_frames": qa_entries,
    }
    if export_cfg.camera_mode == "corridor":
        entry["corridor_junction_ids"] = pkg["hero_focus"].get("corridor_junction_ids")
        entry["is_interior_arterial"] = bool(pkg["hero_focus"].get("is_interior_arterial", False))
    else:
        entry["hero_junction_id"] = pkg["hero_focus"]["junction_id"]
    if export_cfg.prefer_pedestrians:
        entry["pedestrian_count"] = len(pkg["pedestrians"])
    return entry


def _render_packaged_split_clip(
    bmod: Any,
    *,
    left_trace: Mapping[str, Any],
    right_trace: Mapping[str, Any],
    right_snapshots: Sequence[Mapping[str, Any]],
    network: RoadNetwork,
    scene_sig: Mapping[str, Any],
    scene_free: Mapping[str, Any],
    left_policy_name: str,
    right_policy_name: str,
    left_is_av_fleet: bool,
    left_label: str,
    right_label: str,
    left_pkg_path: Path,
    right_pkg_path: Path,
    mp4_path: Path,
    work_dir: Path,
    qa_dir: Path,
    qa_prefix: str,
    manifest_root_dir: Path,
    clip_s: float,
    res_x: int,
    res_y: int,
    fps: int,
    samples: int,
    enable_hud: bool,
    require_gyr: bool = False,
    extra_manifest_fields: Mapping[str, Any] | None = None,
    log_prefix: str = "",
    verbose: bool = True,
) -> dict[str, Any]:
    """Select synchronized G->Y->R window, render both halves, composite split-screen, and return manifest entry."""
    split_focus = select_synchronized_split_window(
        left_trace,
        right_trace,
        network,
        scene_free,
        clip_duration_s=clip_s,
        aerial_standoff_m=48.0,
        aerial_height_m=35.0,
    )
    if require_gyr:
        assert bool(split_focus.get("foreground_approach_has_gyr")) is True
    split_jid = str(split_focus["junction_id"])
    split_t0 = float(split_focus["recommended_window"]["t_start_s"])
    split_t1 = float(split_focus["recommended_window"]["t_end_s"])

    left_pkg = export_nextgen_blender_package(
        left_trace,
        network,
        dbn_snapshots=None,
        config=NextGenBlenderExportConfig(
            target_fps=fps,
            clip_duration_s=clip_s,
            t_start_s=split_t0,
            t_end_s=split_t1,
            focus_junction_id=split_jid,
            camera_mode="split",
            include_dbn_arcs=False,
            is_signal_free=False,
            is_av_fleet=left_is_av_fleet,
            policy_name=left_policy_name,
        ),
        city_scene_override=scene_sig,
        hero_focus_override=split_focus,
        output_json_path=left_pkg_path,
    )
    right_pkg = export_nextgen_blender_package(
        right_trace,
        network,
        dbn_snapshots=right_snapshots,
        config=NextGenBlenderExportConfig(
            target_fps=fps,
            clip_duration_s=clip_s,
            t_start_s=split_t0,
            t_end_s=split_t1,
            focus_junction_id=split_jid,
            camera_mode="split",
            include_dbn_arcs=True,
            min_dbn_omega=0.35,
            max_dbn_arcs_per_frame=5,
            is_signal_free=True,
            is_av_fleet=True,
            policy_name=right_policy_name,
        ),
        city_scene_override=scene_free,
        hero_focus_override=split_focus,
        output_json_path=right_pkg_path,
    )
    assert left_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
    assert left_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
    assert right_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
    assert right_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
    assert left_pkg["frame_count"] == right_pkg["frame_count"]

    half_w = res_x // 2
    shutil.rmtree(work_dir, ignore_errors=True)
    left_dir, right_dir, comp_dir = work_dir / "left", work_dir / "right", work_dir / "comp_frames"
    half_cfg_base = bmod.BlenderRenderConfig(
        camera_preset="split_screen_twin",
        resolution_x=half_w,
        resolution_y=res_y,
        vertical_fov_lock_16_9=True,
        samples=samples,
        still_samples=max(samples, 32),
        render_video=False,
        render_stills=False,
        frames_png_dir=None,
        motion_blur=True,
        use_dof=True,
        fstop=9.0,
        time_of_day="golden_afternoon",
        show_dbn_arcs=False,
        prefer_gpu=True,
    )
    if verbose:
        print(
            f"{log_prefix}{mp4_path.name} (split_screen_twin, left={left_policy_name}) | "
            f"junction={split_jid} window=[{split_t0:.1f}s, {split_t1:.1f}s] "
            f"gyr={split_focus.get('foreground_approach_has_gyr')} "
            f"({left_pkg['frame_count']} frames @ 2x{half_w}x{res_y})...",
            flush=True,
        )
    l_man = bmod.render_blender_scene(
        left_pkg_path,
        left_dir,
        config=bmod.BlenderRenderConfig(**{**half_cfg_base.__dict__, "frames_png_dir": str(left_dir / "frames"), "show_dbn_arcs": False}),
    )
    r_man = bmod.render_blender_scene(
        right_pkg_path,
        right_dir,
        config=bmod.BlenderRenderConfig(**{**half_cfg_base.__dict__, "frames_png_dir": str(right_dir / "frames"), "show_dbn_arcs": True}),
    )

    m_l, m_r = left_trace["metrics"], right_trace["metrics"]
    l_cols = int(m_l.get("collision_pairs", 0)) + int(m_l.get("ped_collision_pairs", 0))
    r_cols = int(m_r.get("collision_pairs", 0)) + int(m_r.get("ped_collision_pairs", 0))
    compose_split_screen_sequence(
        left_dir / "frames",
        right_dir / "frames",
        comp_dir,
        left_label=left_label,
        right_label=right_label,
        subtitle_left=f"Ep. Delay {m_l['mean_delay_all_s']:.1f}s | Nonstop {100 * m_l['nonstop_rate']:.0f}% | {l_cols} Cols",
        subtitle_right=f"Ep. Delay {m_r['mean_delay_all_s']:.1f}s | Nonstop {100 * m_r['nonstop_rate']:.0f}% | {r_cols} Cols",
        left_hud_timeline=left_pkg["hud_timeline"] if enable_hud else None,
        right_hud_timeline=right_pkg["hud_timeline"] if enable_hud else None,
    )
    bmod.encode_png_sequence_to_mp4(comp_dir, mp4_path, fps=fps, resolution_x=res_x, resolution_y=res_y)
    qa_entries = _extract_named_qa_frames(
        bmod, mp4_path, qa_dir, qa_prefix, int(left_pkg["frame_count"]), 6, manifest_root_dir=manifest_root_dir
    )
    shutil.rmtree(work_dir, ignore_errors=True)
    if verbose:
        print(
            f"    -> Rendered {mp4_path.name} ({mp4_path.stat().st_size / (1024 * 1024):.2f} MB, "
            f"L={l_man['video_render_s']:.1f}s + R={r_man['video_render_s']:.1f}s)",
            flush=True,
        )

    return {
        **(dict(extra_manifest_fields) if extra_manifest_fields else {}),
        "video_path": _to_repo_relative_path(mp4_path, output_dir=manifest_root_dir),
        "video_sha256": file_sha256(mp4_path),
        "video_size_bytes": int(mp4_path.stat().st_size),
        "left_package_path": _to_repo_relative_path(left_pkg_path, output_dir=manifest_root_dir),
        "left_package_sha256": file_sha256(left_pkg_path),
        "right_package_path": _to_repo_relative_path(right_pkg_path, output_dir=manifest_root_dir),
        "right_package_sha256": file_sha256(right_pkg_path),
        "split_comparator": left_policy_name,
        "right_show_dbn_arcs": True,
        "foreground_approach_has_gyr": bool(split_focus.get("foreground_approach_has_gyr", False)),
        "camera_preset": "split_screen_twin",
        "hud_enabled": bool(enable_hud),
        "resolution": [int(res_x), int(res_y)],
        "fps": int(fps),
        "frame_count": int(left_pkg["frame_count"]),
        "window_s": [left_pkg["t_start_s"], left_pkg["t_end_s"]],
        "hero_junction_id": split_jid,
        "cohort_sha256_matched": left_pkg["audit_binding"]["cohort_sha256"] == right_pkg["audit_binding"]["cohort_sha256"],
        "render_wall_s": round(float(l_man["video_render_s"]) + float(r_man["video_render_s"]), 2),
        "gpu_backend": r_man["gpu_backend"],
        "left_fidelity_audit": left_pkg["fidelity_audit"],
        "right_fidelity_audit": right_pkg["fidelity_audit"],
        "left_audit_binding": left_pkg["audit_binding"],
        "right_audit_binding": right_pkg["audit_binding"],
        "audit_binding": right_pkg["audit_binding"],
        "qa_frames": qa_entries,
    }


__all__ = [
    "_build_shared_scenes",
    "_extract_named_qa_frames",
    "_render_packaged_single_clip",
    "_render_packaged_split_clip",
    "render_single_clip_with_hud",
]
