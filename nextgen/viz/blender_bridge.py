"""Bridge from raw `nextgen` simulation traces & DBN snapshots to Blender 4.x Cycles render packages.

Guarantees exact 0.0 m knot pass-through on C^2 spline resampling, 1:1 physical collider dimensions,
and full `trace_sha256` / `cohort_sha256` hash binding in every exported package JSON.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from nextgen.env.network import RoadNetwork
from nextgen.viz import blender_render as _blender_render_mod
from nextgen.viz.camera_solver import (
    _active_camera_xyz_for_frame,
    select_city_corridor_window,
    select_peak_weaving_window,
    select_synchronized_split_window,
)
from nextgen.viz.city_scene import (
    _hash01,
    _ray_3d_clear_of_buildings,
    _sightline_clear_of_buildings,
    build_blender_city_scene,
)
from nextgen.viz.hud_compositor import (
    compose_split_screen_image,
    compose_split_screen_sequence,
    compute_live_trace_hud_timeline,
    overlay_single_view_hud_image,
    overlay_single_view_hud_sequence,
)
from nextgen.viz.track_resample import (
    _resolve_nextgen_vehicle_spec,
    resample_pedestrian_track_c2,
    resample_vehicle_track_c2,
    verify_nextgen_package_fidelity,
)

BLENDER_BRIDGE_SCHEMA_VERSION: int = 1


def load_blender_render_engine() -> Any:
    """Return the standalone headless Blender rendering module (`nextgen.viz.blender_render`)."""
    return _blender_render_mod


@dataclass(frozen=True)
class NextGenBlenderExportConfig:
    """Configuration for converting `nextgen` traces & DBN snapshots into a Blender render package."""

    target_fps: int = 24
    clip_duration_s: float = 24.0
    t_start_s: float | None = None
    t_end_s: float | None = None
    focus_junction_id: str | None = None
    camera_mode: str = "approach"  # "approach" | "corridor" | "split" | "aerial"
    include_dbn_arcs: bool = True
    min_dbn_omega: float = 0.25
    max_dbn_arcs_per_frame: int | None = None
    dbn_arc_radius_m: float | None = None
    is_signal_free: bool | None = None
    is_av_fleet: bool = True
    prefer_pedestrians: bool = False
    aerial_standoff_m: float = 46.0
    aerial_height_m: float = 38.0
    camera_azimuth_override_rad: float | None = None
    policy_name: str = "neural_dbn_meu"


def _split_contiguous_segments(
    samples: Sequence[dict[str, Any]],
    max_gap_s: float,
) -> list[list[dict[str, Any]]]:
    segs: list[list[dict[str, Any]]] = [[samples[0]]]
    for s in samples[1:]:
        if float(s["t"]) - float(segs[-1][-1]["t"]) > max_gap_s:
            segs.append([s])
        else:
            segs[-1].append(s)
    return segs


def _extract_dbn_arcs_by_frame(
    dbn_snapshots: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    node_pose_at_frame: Mapping[tuple[int, str], tuple[float, float, float]],
    hero_focus: Mapping[str, Any],
    network: RoadNetwork,
    city_scene: Mapping[str, Any],
    config: NextGenBlenderExportConfig,
) -> list[dict[str, Any]]:
    """Build 3D-occlusion-filtered Bezier arcs from live DBN coordinator snapshots."""
    cam_mode = str(config.camera_mode).lower()
    fps = int(config.target_fps)
    n_render_frames = int(eval_times.size)

    focus_cx, focus_cy = float(hero_focus["center_xy"][0]), float(hero_focus["center_xy"][1])
    focus_junc_obj = network.junctions.get(str(hero_focus.get("junction_id", "")))
    focus_j_rad = float(focus_junc_obj.radius_m) if focus_junc_obj is not None else 9.0
    focus_edge_lanes: dict[str, int] = {}
    if focus_junc_obj is not None:
        for lid in (*focus_junc_obj.incoming_lane_ids, *focus_junc_obj.outgoing_lane_ids):
            ln_f = network.lanes.get(lid)
            if ln_f is not None:
                focus_edge_lanes[ln_f.edge_id] = focus_edge_lanes.get(ln_f.edge_id, 0) + 1
    is_dense_multilane = (focus_j_rad > 12.0) or (max(focus_edge_lanes.values(), default=1) > 1)
    default_arc_r = 33.0 if not is_dense_multilane else max(33.0, 2.2 * focus_j_rad)

    # Cap arc span at 25 m so multi-lane junctions show crisp core conflicts instead of long spaghetti
    max_arc_span = 25.0
    arc_radius_m = (
        float(config.dbn_arc_radius_m)
        if config.dbn_arc_radius_m is not None
        else (185.0 if cam_mode == "corridor" else default_arc_r)
    )
    if config.max_dbn_arcs_per_frame is not None:
        max_arcs_cap = int(config.max_dbn_arcs_per_frame)
    elif cam_mode == "split":
        max_arcs_cap = 5
    elif cam_mode == "corridor":
        max_arcs_cap = 24
    elif is_dense_multilane:
        max_arcs_cap = 6
    else:
        max_arcs_cap = 12
    max_follow_cap = 0 if (is_dense_multilane or cam_mode == "split") else (6 if cam_mode == "corridor" else 2)

    snap_times = np.array([float(sn["t"]) for sn in dbn_snapshots], dtype=np.float64)
    buildings = list(city_scene.get("buildings") or ())
    type_priority = {"PEDESTRIAN": 3, "CONFLICT": 2, "FOLLOW": 1}

    dbn_arcs_by_frame: list[dict[str, Any]] = []
    for f_idx, t_val in enumerate(eval_times.tolist()):
        s_idx = int(np.argmin(np.abs(snap_times - t_val)))
        if abs(float(snap_times[s_idx]) - t_val) > 0.35:
            dbn_arcs_by_frame.append({"frame_idx": f_idx, "t": round(t_val, 5), "arcs": []})
            continue

        cam_xyz = _active_camera_xyz_for_frame(hero_focus, cam_mode, f_idx, n_render_frames, fps)
        snap = dbn_snapshots[s_idx]
        raw_edges = [
            {"junction_id": jid_s, **dict(e)}
            for jid_s, j_snap in (snap.get("junctions") or {}).items()
            for e in (j_snap.get("edges") or ())
        ]
        raw_edges.sort(
            key=lambda item: (
                type_priority.get(str(item.get("type", "FOLLOW")), 0),
                float(item.get("omega", 0.0)) * (0.25 + float(item.get("p_overlap", 0.0))),
            ),
            reverse=True,
        )

        frame_arcs: list[dict[str, Any]] = []
        follow_count = 0
        for edge in raw_edges:
            omega = float(edge.get("omega", 0.0))
            if omega < config.min_dbn_omega:
                continue
            etype = str(edge.get("type", "CONFLICT")).upper()
            if etype == "FOLLOW" and follow_count >= max_follow_cap:
                continue
            src_id, dst_id = str(edge.get("src", "")), str(edge.get("dst", ""))
            p_src = node_pose_at_frame.get((f_idx, src_id))
            p_dst = node_pose_at_frame.get((f_idx, dst_id))
            if p_src is None or p_dst is None:
                continue
            if (
                math.hypot(p_src[0] - focus_cx, p_src[1] - focus_cy) > arc_radius_m
                or math.hypot(p_dst[0] - focus_cx, p_dst[1] - focus_cy) > arc_radius_m
            ):
                continue
            span = math.hypot(p_dst[0] - p_src[0], p_dst[1] - p_src[1])
            if span > max_arc_span or span < 2.2:
                continue
            if not _sightline_clear_of_buildings((p_src[0], p_src[1]), (p_dst[0], p_dst[1]), buildings):
                continue

            # Low parabolic arch avoids steep vertical spikes when viewed from a ~34 deg oblique drone angle
            apex_z = max(p_src[2], p_dst[2]) + min(2.35, max(0.85, 0.085 * span))
            c1 = [round(p_src[0] + 0.28 * (p_dst[0] - p_src[0]), 3), round(p_src[1] + 0.28 * (p_dst[1] - p_src[1]), 3), round(apex_z, 3)]
            c2 = [round(p_src[0] + 0.72 * (p_dst[0] - p_src[0]), 3), round(p_src[1] + 0.72 * (p_dst[1] - p_src[1]), 3), round(apex_z, 3)]
            p_mid = (
                0.125 * p_src[0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * p_dst[0],
                0.125 * p_src[1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * p_dst[1],
                0.125 * p_src[2] + 0.375 * c1[2] + 0.375 * c2[2] + 0.125 * p_dst[2],
            )
            if not (
                _ray_3d_clear_of_buildings(cam_xyz, p_src, buildings, clearance_z_m=0.5)
                and _ray_3d_clear_of_buildings(cam_xyz, p_mid, buildings, clearance_z_m=0.5)
                and _ray_3d_clear_of_buildings(cam_xyz, p_dst, buildings, clearance_z_m=0.5)
            ):
                continue

            p_ov = float(edge.get("p_overlap", 0.0))
            if etype == "PEDESTRIAN":
                color_heat = max(0.85, min(1.0, 0.70 + 0.30 * p_ov))
            elif etype == "CONFLICT":
                color_heat = max(0.35, min(1.0, 0.30 + 0.70 * p_ov))
            else:
                color_heat = min(0.25, 0.25 * p_ov)
                follow_count += 1

            frame_arcs.append(
                {
                    "src": src_id,
                    "dst": dst_id,
                    "edge_type": etype,
                    "omega": round(omega, 4),
                    "p_conflict": round(color_heat, 4),
                    "p_overlap": round(p_ov, 4),
                    "p0": [round(p_src[0], 3), round(p_src[1], 3), round(p_src[2], 3)],
                    "p1": c1,
                    "p2": c2,
                    "p3": [round(p_dst[0], 3), round(p_dst[1], 3), round(p_dst[2], 3)],
                }
            )
            if len(frame_arcs) >= max_arcs_cap:
                break
        dbn_arcs_by_frame.append({"frame_idx": f_idx, "t": round(t_val, 5), "arcs": frame_arcs})

    return dbn_arcs_by_frame


def export_nextgen_blender_package(
    trace_dict: Mapping[str, Any],
    network: RoadNetwork,
    *,
    dbn_snapshots: Sequence[Mapping[str, Any]] | None = None,
    config: NextGenBlenderExportConfig = NextGenBlenderExportConfig(),
    city_scene_override: Mapping[str, Any] | None = None,
    hero_focus_override: Mapping[str, Any] | None = None,
    output_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Convert raw `nextgen` trace + `RoadNetwork` + DBN snapshots into a verified Blender JSON package."""
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ValueError(f"Expected >= 2 trace frames, got {len(frames)}.")

    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    sim_dt = float(np.median(np.diff(sim_times)))
    is_signal_free = (
        bool(config.is_signal_free)
        if config.is_signal_free is not None
        else (str(trace_dict.get("signal_mode", "none")) == "none")
    )

    if city_scene_override is not None:
        city_scene = dict(city_scene_override)
        city_scene["is_signal_free"] = is_signal_free
        if is_signal_free:
            city_scene["signals"] = []
            city_scene["stop_bars"] = []
    else:
        city_scene = build_blender_city_scene(network, is_signal_free=is_signal_free)

    cam_mode = str(config.camera_mode).lower()
    if hero_focus_override is not None:
        hero_focus = dict(hero_focus_override)
    elif cam_mode == "corridor":
        hero_focus = select_city_corridor_window(trace_dict, network, city_scene, clip_duration_s=config.clip_duration_s)
    else:
        hero_focus = select_peak_weaving_window(
            trace_dict,
            network,
            city_scene,
            clip_duration_s=config.clip_duration_s,
            prefer_pedestrians=config.prefer_pedestrians,
            focus_junction_id=config.focus_junction_id,
            aerial_standoff_m=config.aerial_standoff_m,
            aerial_height_m=config.aerial_height_m,
        )
    if config.camera_azimuth_override_rad is not None:
        az_ov = round(float(config.camera_azimuth_override_rad), 5)
        for key in ("aerial_azimuth_rad", "best_corner_azimuth_rad", "approach_azimuth_rad", "split_azimuth_rad"):
            hero_focus[key] = az_ov

    if config.t_start_s is not None and config.t_end_s is not None:
        t_start = max(float(sim_times[0]), float(config.t_start_s))
        t_end = min(float(sim_times[-1]), float(config.t_end_s))
    elif config.t_start_s is not None:
        t_start = max(float(sim_times[0]), float(config.t_start_s))
        t_end = min(float(sim_times[-1]), t_start + float(config.clip_duration_s))
    else:
        t_start = float(hero_focus["recommended_window"]["t_start_s"])
        t_end = float(hero_focus["recommended_window"]["t_end_s"])
    if t_end <= t_start + 1e-6:
        raise ValueError(f"Empty export window [{t_start}, {t_end}].")

    fps = int(config.target_fps)
    n_render_frames = max(2, int(round((t_end - t_start) * fps)))
    eval_times = np.clip(
        t_start + np.arange(n_render_frames, dtype=np.float64) / float(fps),
        float(sim_times[0]),
        float(sim_times[-1]),
    )

    pad_s = max(2.0, 4.0 * sim_dt)
    padded_frames = [fr for fr in frames if (t_start - pad_s) <= float(fr["t"]) <= (t_end + pad_s)]
    max_gap_s = 2.6 * sim_dt
    node_pose_at_frame: dict[tuple[int, str], tuple[float, float, float]] = {}

    veh_raw: dict[str, list[dict[str, Any]]] = {}
    veh_first: dict[str, Mapping[str, Any]] = {}
    for fr in padded_frames:
        ft = float(fr["t"])
        for v in fr.get("vehicles") or ():
            vid = str(v["id"])
            veh_first.setdefault(vid, v)
            veh_raw.setdefault(vid, []).append({"t": ft, **dict(v)})

    vehicles_out: list[dict[str, Any]] = []
    for vid in sorted(veh_raw.keys()):
        spec = _resolve_nextgen_vehicle_spec(veh_first[vid], is_av=config.is_av_fleet)
        kfs: list[dict[str, Any]] = []
        for seg in _split_contiguous_segments(veh_raw[vid], max_gap_s):
            kfs.extend(resample_vehicle_track_c2(seg, eval_times, spec))
        if not kfs:
            continue
        roof_z = float(spec["height_m"]) + 0.18
        for kf in kfs:
            node_pose_at_frame[(int(kf["frame_idx"]), vid)] = (float(kf["x"]), float(kf["y"]), float(kf["z"]) + roof_z)
        vehicles_out.append({**spec, "frames": kfs})

    ped_raw: dict[str, list[dict[str, Any]]] = {}
    ped_first: dict[str, Mapping[str, Any]] = {}
    for fr in padded_frames:
        ft = float(fr["t"])
        for p in fr.get("pedestrians") or ():
            pid = str(p["id"])
            ped_first.setdefault(pid, p)
            ped_raw.setdefault(pid, []).append({"t": ft, **dict(p)})

    pedestrians_out: list[dict[str, Any]] = []
    for pid in sorted(ped_raw.keys()):
        p_meta = ped_first[pid]
        p_kfs: list[dict[str, Any]] = []
        for seg in _split_contiguous_segments(ped_raw[pid], max_gap_s):
            p_kfs.extend(resample_pedestrian_track_c2(seg, eval_times, pid))
        if not p_kfs:
            continue
        h_ped = round(1.68 + 0.14 * _hash01(f"ped_h:{pid}"), 3)
        for kf in p_kfs:
            node_pose_at_frame[(int(kf["frame_idx"]), pid)] = (float(kf["x"]), float(kf["y"]), float(kf["z"]) + h_ped + 0.18)
        pedestrians_out.append(
            {
                "id": pid,
                "length_m": round(float(p_meta.get("L", 0.70)), 3),
                "width_m": round(float(p_meta.get("W", 0.70)), 3),
                "height_m": h_ped,
                "is_jaywalking": bool(p_meta.get("is_jaywalking", False)),
                "outfit_seed": round(_hash01(f"ped_outfit:{pid}"), 5),
                "frames": p_kfs,
            }
        )

    dbn_arcs_by_frame = (
        _extract_dbn_arcs_by_frame(dbn_snapshots, eval_times, node_pose_at_frame, hero_focus, network, city_scene, config)
        if (config.include_dbn_arcs and dbn_snapshots)
        else []
    )

    tls_timeline: list[dict[str, str]] = []
    if not is_signal_free:
        for t_val in eval_times.tolist():
            idx_near = int(np.clip(np.searchsorted(sim_times, t_val, side="right") - 1, 0, len(frames) - 1))
            tls_timeline.append({str(k): str(v) for k, v in (frames[idx_near].get("tls") or {}).items()})

    hud_timeline = compute_live_trace_hud_timeline(trace_dict, eval_times, policy_name=config.policy_name)

    rec_peak_t = float(hero_focus["recommended_window"]["peak_time_s"])
    hero_focus_out = dict(hero_focus)
    hero_focus_out["peak_frame_1b"] = max(1, min(n_render_frames, int(np.argmin(np.abs(eval_times - rec_peak_t))) + 1))

    metrics = dict(trace_dict.get("metrics") or {})
    audit_binding = {
        "trace_sha256": str(trace_dict.get("trace_sha256", "")),
        "frames_sha256": str(trace_dict.get("frames_sha256", "")),
        "cohort_sha256": str(trace_dict.get("cohort_sha256", metrics.get("cohort_sha256", ""))),
        "ped_cohort_sha256": trace_dict.get("ped_cohort_sha256", metrics.get("ped_cohort_sha256")),
        "network_name": str(trace_dict.get("network_name", network.name)),
        "seed": int(trace_dict.get("seed", metrics.get("seed", 0))),
        "policy_name": str(config.policy_name),
        "signal_mode": str(trace_dict.get("signal_mode", "none")),
        "collision_pairs": int(metrics.get("collision_pairs", 0)),
        "ped_collision_pairs": int(metrics.get("ped_collision_pairs", 0)),
        "min_obb_clearance_m": (
            round(float(metrics["min_obb_clearance_m"]), 6)
            if metrics.get("min_obb_clearance_m") is not None and math.isfinite(float(metrics["min_obb_clearance_m"]))
            else None
        ),
        "min_ped_clearance_m": (
            round(float(metrics["min_ped_clearance_m"]), 6)
            if metrics.get("min_ped_clearance_m") is not None and math.isfinite(float(metrics["min_ped_clearance_m"]))
            else None
        ),
        "mean_delay_s": round(float(metrics.get("mean_delay_all_s", 0.0)), 6),
        "nonstop_rate": round(float(metrics.get("nonstop_rate", 0.0)), 6),
    }

    payload: dict[str, Any] = {
        "schema_version": BLENDER_BRIDGE_SCHEMA_VERSION,
        "scenario_id": f"{network.name}_{config.policy_name}_s{audit_binding['seed']}",
        "policy_name": str(config.policy_name),
        "seed": audit_binding["seed"],
        "source_sim_dt_s": round(sim_dt, 5),
        "fps": fps,
        "frame_count": int(n_render_frames),
        "t_start_s": round(float(eval_times[0]), 6),
        "t_end_s": round(float(eval_times[-1]), 6),
        "is_signal_free": is_signal_free,
        "grip_mu": 0.85,
        "weather_surface": "dry",
        "closed_lanes": [],
        "world_origin_xy": [
            round(float(hero_focus_out["center_xy"][0]), 3),
            round(float(hero_focus_out["center_xy"][1]), 3),
        ],
        "hero_focus": hero_focus_out,
        "audit_binding": audit_binding,
        "export_config": asdict(config),
        "scene": city_scene,
        "vehicles": vehicles_out,
        "pedestrians": pedestrians_out,
        "dbn_arcs_by_frame": dbn_arcs_by_frame,
        "tls_by_frame": tls_timeline,
        "hud_timeline": hud_timeline,
        "summary_metrics": metrics,
    }
    payload["fidelity_audit"] = verify_nextgen_package_fidelity(trace_dict, payload)

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.parent / f".{out_p.name}.pid{os.getpid()}.tmp"
        tmp_p.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)

    return payload


__all__ = [
    "BLENDER_BRIDGE_SCHEMA_VERSION",
    "NextGenBlenderExportConfig",
    "_ray_3d_clear_of_buildings",
    "build_blender_city_scene",
    "compose_split_screen_image",
    "compose_split_screen_sequence",
    "compute_live_trace_hud_timeline",
    "export_nextgen_blender_package",
    "load_blender_render_engine",
    "overlay_single_view_hud_image",
    "overlay_single_view_hud_sequence",
    "resample_pedestrian_track_c2",
    "resample_vehicle_track_c2",
    "select_city_corridor_window",
    "select_peak_weaving_window",
    "select_synchronized_split_window",
    "verify_nextgen_package_fidelity",
]
