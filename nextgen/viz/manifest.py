"""Portable manifest path guards, SHA-256 checkpoint/snapshot loaders, and clip reuse verification."""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import math
from pathlib import Path
from typing import Any

from nextgen.data.dataset import file_sha256
from nextgen.policy.coordinator import resolve_artifact_path

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKTREE_MARKER = ".gemini/antigravity/worktrees"


def _to_repo_relative_path(
    path: Path | str,
    *,
    repo_root: Path | None = None,
    output_dir: Path | None = None,
) -> str:
    """Verify `path` exists on disk and serialize as a portable repo-relative POSIX path."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        msg = f"Cannot serialize missing artifact path into manifest: {p}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    root = (repo_root or _REPO_ROOT).resolve()
    candidates: list[Path] = [root]
    if output_dir is not None:
        candidates.append(Path(output_dir).expanduser().resolve())
    for parent in p.parents:
        if (parent / ".git").exists():
            candidates.append(parent)
            break

    for base in candidates:
        try:
            rel = p.relative_to(base).as_posix()
            if _WORKTREE_MARKER not in rel and not rel.startswith("/"):
                return rel
        except ValueError:
            continue

    msg = f"Refusing to write non-relative / worktree-absolute path into manifest: {p}"
    logger.error(msg)
    raise ValueError(msg)


def _resolve_manifest_artifact_path(
    raw_path: str,
    *,
    repo_root: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Resolve a repo-relative, output_dir-relative, or explicit path stored in a manifest."""
    if not raw_path:
        return Path("")
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if output_dir is not None:
        cand_out = Path(output_dir).expanduser().resolve() / p
        if cand_out.is_file():
            return cand_out
    root = (repo_root or _REPO_ROOT).resolve()
    return root / p


def _resolve_checkpoint_and_meta(
    ckpt_path: Path | str,
    *,
    require_meta: bool = True,
) -> tuple[Path, Path]:
    """Resolve a `.pt` checkpoint and its mandatory `*_meta.json` sidecar."""
    ckpt = resolve_artifact_path(ckpt_path)
    candidate_meta = ckpt.with_name(f"{ckpt.stem}_meta.json")
    if candidate_meta.is_file():
        return ckpt, candidate_meta

    raw_meta = Path(ckpt_path).with_name(f"{Path(ckpt_path).stem}_meta.json")
    try:
        resolved_meta = resolve_artifact_path(raw_meta)
    except FileNotFoundError as exc:
        if require_meta:
            msg = f"Missing required checkpoint metadata sidecar for {ckpt}: expected {candidate_meta}"
            logger.error(msg)
            raise FileNotFoundError(msg) from exc
        raise
    if not resolved_meta.is_file():
        msg = f"Missing required checkpoint metadata sidecar for {ckpt}: {resolved_meta}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    return ckpt, resolved_meta


def _load_dbn_snapshots_payload(snaps_path: Path, expected_trace_sha256: str = "") -> list[dict[str, Any]]:
    """Load DBN snapshots from either a raw list JSON or a `{snapshots, trace_sha256}` bundle."""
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


def _load_preregistered_trace_and_snapshots(
    trace_path: Path | str,
    snapshots_path: Path | str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Load a pre-registered trace JSON and optional SHA-verified DBN snapshots bundle."""
    tp = Path(trace_path).expanduser().resolve()
    if not tp.is_file():
        msg = f"Missing required pre-registered trace file: {tp}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    trace_dict = json.loads(tp.read_text(encoding="utf-8"))
    if not isinstance(trace_dict, dict) or not trace_dict.get("frames") or not trace_dict.get("trace_sha256"):
        msg = f"Pre-registered trace is missing required keys (frames/trace_sha256): {tp}"
        logger.error(msg)
        raise ValueError(msg)

    if snapshots_path is None:
        return trace_dict, None

    sp = Path(snapshots_path).expanduser().resolve()
    if not sp.is_file():
        msg = f"Missing required pre-registered DBN snapshots file: {sp}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    return trace_dict, _load_dbn_snapshots_payload(sp, str(trace_dict["trace_sha256"]))


def _assert_manifest_paths_portable(payload: Any, *, label: str = "manifest") -> None:
    """Recursively fail if any manifest string leaks a host-absolute or worktree path."""
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            _assert_manifest_paths_portable(v, label=f"{label}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            _assert_manifest_paths_portable(item, label=f"{label}[{idx}]")
    elif isinstance(payload, str):
        if "/Users/" in payload or "/home/" in payload or _WORKTREE_MARKER in payload:
            msg = f"Non-portable absolute/worktree path leaked into {label}: {payload!r}"
            logger.error(msg)
            raise ValueError(msg)


def _trace_binding_summary(trace_dict: Mapping[str, Any], policy_name: str) -> dict[str, Any]:
    m = trace_dict.get("metrics") or {}
    return {
        "trace_sha256": str(trace_dict.get("trace_sha256", "")),
        "frames_sha256": str(trace_dict.get("frames_sha256", "")),
        "cohort_sha256": str(trace_dict.get("cohort_sha256", m.get("cohort_sha256", ""))),
        "ped_cohort_sha256": trace_dict.get("ped_cohort_sha256", m.get("ped_cohort_sha256")),
        "network_name": str(trace_dict.get("network_name", m.get("network_name", ""))),
        "seed": int(trace_dict.get("seed", m.get("seed", 0))),
        "policy_name": policy_name,
        "collision_pairs": int(m.get("collision_pairs", 0)),
        "ped_collision_pairs": int(m.get("ped_collision_pairs", 0)),
        "min_obb_clearance_m": (
            round(float(m["min_obb_clearance_m"]), 6)
            if m.get("min_obb_clearance_m") is not None and math.isfinite(float(m["min_obb_clearance_m"]))
            else None
        ),
        "min_ped_clearance_m": (
            round(float(m["min_ped_clearance_m"]), 6)
            if m.get("min_ped_clearance_m") is not None and math.isfinite(float(m["min_ped_clearance_m"]))
            else None
        ),
        "mean_delay_s": round(float(m.get("mean_delay_all_s", 0.0)), 4),
        "nonstop_rate": round(float(m.get("nonstop_rate", 0.0)), 5),
        "ped_mean_wait_s": round(float(m["ped_mean_wait_s"]), 4) if "ped_mean_wait_s" in m else None,
    }


def _check_reusable_blender_manifest(
    prev_bv: Mapping[str, Any],
    *,
    p1_dbn_trace: Mapping[str, Any],
    p1_left_trace: Mapping[str, Any],
    p2_trace: Mapping[str, Any],
    camera_preset: str,
    enable_hud: bool,
    blender_clip_s: float,
    blender_fps: int,
    blender_res_x: int,
    blender_res_y: int,
    include_corridor_overview: bool,
    split_comparator: str | None = None,
    output_dir: Path | None = None,
) -> list[str]:
    """Return explicit mismatch reasons blocking reuse of cached Blender clips (empty == verified)."""
    reasons: list[str] = []
    p1_sha = str(p1_dbn_trace["trace_sha256"])
    p1_left_sha = str(p1_left_trace["trace_sha256"])
    p2_sha = str(p2_trace["trace_sha256"])
    expected_res = [int(blender_res_x), int(blender_res_y)]

    def _trace_span_s(tr: Mapping[str, Any]) -> float:
        frs = tr.get("frames") or ()
        if len(frs) < 2:
            return float(blender_clip_s)
        return max(0.0, float(frs[-1]["t"]) - float(frs[0]["t"]))

    def _expected_frames(max_span_s: float) -> int:
        return max(2, int(round(min(float(blender_clip_s), float(max_span_s)) * int(blender_fps))))

    p1_span = _trace_span_s(p1_dbn_trace)
    p1_left_span = _trace_span_s(p1_left_trace)
    p2_span = _trace_span_s(p2_trace)

    def _check_entry(key: str, exp_cam: str, exp_frames: int) -> None:
        entry = prev_bv.get(key)
        if not isinstance(entry, Mapping):
            reasons.append(f"missing clip entry {key!r}")
            return
        if entry.get("camera_preset") != exp_cam:
            reasons.append(f"{key}: camera_preset={entry.get('camera_preset')!r} != {exp_cam!r}")
        if bool(entry.get("hud_enabled", False)) != bool(enable_hud):
            reasons.append(f"{key}: hud_enabled={entry.get('hud_enabled')!r} != {enable_hud!r}")
        if int(entry.get("frame_count", -1)) != exp_frames:
            reasons.append(f"{key}: frame_count={entry.get('frame_count')!r} != {exp_frames}")
        if int(entry.get("fps", -1)) != int(blender_fps):
            reasons.append(f"{key}: fps={entry.get('fps')!r} != {blender_fps}")
        if list(entry.get("resolution") or []) != expected_res:
            reasons.append(f"{key}: resolution={entry.get('resolution')!r} != {expected_res}")
        vid_raw = str(entry.get("video_path", ""))
        vid_p = _resolve_manifest_artifact_path(vid_raw, output_dir=output_dir)
        if not vid_p.is_file():
            reasons.append(f"{key}: video_path missing on disk ({vid_raw!r})")
        elif entry.get("video_sha256") and file_sha256(vid_p) != str(entry["video_sha256"]):
            reasons.append(f"{key}: video_sha256 mismatch on disk for {vid_p}")

    _check_entry("phase1_dbn_weave", camera_preset, _expected_frames(p1_span))
    _check_entry("phase1_signal_vs_dbn_split", "split_screen_twin", _expected_frames(min(p1_span, p1_left_span)))
    _check_entry("phase2_pedestrian_weave", camera_preset, _expected_frames(p2_span))
    if include_corridor_overview:
        _check_entry("phase1_city_corridor_overview", "city_corridor_overview", _expected_frames(p1_span))

    sha_checks = [("phase1_dbn_weave", p1_sha), ("phase2_pedestrian_weave", p2_sha)]
    if include_corridor_overview:
        sha_checks.append(("phase1_city_corridor_overview", p1_sha))
    for key, expected_sha in sha_checks:
        if key in prev_bv:
            got = (prev_bv[key].get("audit_binding") or {}).get("trace_sha256")
            if got != expected_sha:
                reasons.append(f"{key}: trace_sha256 {got!r} != {expected_sha!r}")

    if "phase1_signal_vs_dbn_split" in prev_bv:
        sp = prev_bv["phase1_signal_vs_dbn_split"]
        got_l = (sp.get("left_audit_binding") or {}).get("trace_sha256")
        got_r = (sp.get("right_audit_binding") or {}).get("trace_sha256")
        if got_l != p1_left_sha:
            reasons.append(f"phase1_signal_vs_dbn_split: left trace_sha256 {got_l!r} != {p1_left_sha!r}")
        if got_r != p1_sha:
            reasons.append(f"phase1_signal_vs_dbn_split: right trace_sha256 {got_r!r} != {p1_sha!r}")
        if split_comparator is not None and sp.get("split_comparator") not in (None, split_comparator):
            reasons.append(
                f"phase1_signal_vs_dbn_split: split_comparator {sp.get('split_comparator')!r} != {split_comparator!r}"
            )
    return reasons


def _verify_reusable_blender_manifest(
    prev_bv: Mapping[str, Any],
    *,
    p1_dbn_trace: Mapping[str, Any],
    p1_hum_trace: Mapping[str, Any] | None = None,
    p1_left_trace: Mapping[str, Any] | None = None,
    p2_trace: Mapping[str, Any],
    camera_preset: str,
    enable_hud: bool,
    blender_clip_s: float,
    blender_fps: int,
    blender_res_x: int,
    blender_res_y: int,
    include_corridor_overview: bool,
    split_comparator: str | None = None,
    output_dir: Path | None = None,
) -> bool:
    """Return True iff cached Blender clips match current traces, render geometry, and SHA-256 hashes."""
    left_tr = p1_left_trace if p1_left_trace is not None else p1_hum_trace
    if left_tr is None:
        raise ValueError("Must supply either p1_left_trace or p1_hum_trace to verify reusable Blender manifest.")
    return (
        len(
            _check_reusable_blender_manifest(
                prev_bv,
                p1_dbn_trace=p1_dbn_trace,
                p1_left_trace=left_tr,
                p2_trace=p2_trace,
                camera_preset=camera_preset,
                enable_hud=enable_hud,
                blender_clip_s=blender_clip_s,
                blender_fps=blender_fps,
                blender_res_x=blender_res_x,
                blender_res_y=blender_res_y,
                include_corridor_overview=include_corridor_overview,
                split_comparator=split_comparator,
                output_dir=output_dir,
            )
        )
        == 0
    )


__all__ = [
    "_assert_manifest_paths_portable",
    "_check_reusable_blender_manifest",
    "_load_dbn_snapshots_payload",
    "_load_preregistered_trace_and_snapshots",
    "_resolve_checkpoint_and_meta",
    "_resolve_manifest_artifact_path",
    "_to_repo_relative_path",
    "_trace_binding_summary",
    "_verify_reusable_blender_manifest",
]
