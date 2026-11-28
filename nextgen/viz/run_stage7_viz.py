#!/usr/bin/env python3
"""End-to-end Stage 7 Runner: Unscripted Visual Verification + Phase 2 Zero-Shot Pedestrian Suite.

Executes and cryptographically binds (Auditor Gates `I-V1`, `I-V2`, `I-D2`, `I-R1`):
1. Phase 1 unscripted rollouts on strictly unseen `unseen_grid3x3_asym` (`seed=5000`, `duration=90s`,
   `rate=0.80 veh/s`) for `neural_dbn_meu`, `signal_matched_maxpressure`, and `signal_human_realistic`
   on the EXACT SAME `cohort_sha256`.
2. Phase 2 Zero-Shot 5-Seed Pedestrian Benchmark on `unseen_grid3x3_asym` (`seeds=5000..5004`,
   `duration=75s`, `veh_rate=0.75 veh/s`, `ped_rate=0.15 ped/j/s`) + unscripted `seed=5000` trace.
3. All 4 publication-grade 2D diagnostic & honesty-audit figures (`fig1..fig4`).
4. 3 Photorealistic Blender 4.x Apple Metal Cycles 3D videos (`1280x720`, `24 fps`, `samples=24`,
   denoised, `12.0 s` continuous windows) + 6 extracted QA PNG frames per video:
   - `phase1_dbn_weave.mp4` (aerial study + live DBN arcs)
   - `phase1_signal_vs_dbn_split.mp4` (synchronized side-by-side Signals vs Lightless DBN)
   - `phase2_pedestrian_weave.mp4` (aerial study of Phase 2 cars + crosswalk pedestrians + DBN arcs)
5. Complete `outputs/nextgen/viz/viz_manifest.json` binding every video, QA frame, and figure to
   exact `trace_sha256`, `cohort_sha256`, `seed`, `policy`, collisions, clearances, and delays.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKTREE_MARKER = ".gemini/antigravity/worktrees"

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

torch.set_num_threads(4)

from nextgen.baselines.signals import (
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
)
from nextgen.data.dataset import file_sha256
from nextgen.data.splits import ALL_TOPOLOGIES
from nextgen.dbn.graph import EDGE_TYPE_CONFLICT
from nextgen.env.demand import DemandCohort, generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import generate_pedestrian_demand
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState
from nextgen.policy.coordinator import EmergentDBNCoordinator, StepInferenceBundle, resolve_artifact_path
from nextgen.policy.meu import MEUConfig
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy
from nextgen.viz.blender_bridge import (
    NextGenBlenderExportConfig,
    build_blender_city_scene,
    compose_split_screen_sequence,
    export_nextgen_blender_package,
    load_blender_render_engine,
    overlay_single_view_hud_sequence,
    select_city_corridor_window,
    select_synchronized_split_window,
)
from nextgen.viz.diagnostics_2d import (
    plot_fig1_upstream_weaving_spacetime,
    plot_fig2_dbn_structure_and_posteriors,
    plot_fig3_worst_case_clearance_audit,
    plot_fig4_phase2_pedestrian_comparison,
)
from nextgen.viz.phase2_zeroshot import (
    Phase2ZeroShotConfig,
    run_phase2_episode_with_audit,
    run_phase2_zeroshot_benchmark,
)


# =============================================================================
# Read-Only Observer Subclass for Live DBN Structure Capture (Bit-Identical Control)
# =============================================================================


class _InspectingDBNCoordinator(EmergentDBNCoordinator):
    """Zero-interference observer capturing the richest unscripted DBN crossing moment for Fig 2."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.best_dbn_moment: dict[str, Any] | None = None
        self._best_moment_score: float = -1.0

    def reset(self, network: RoadNetwork | None = None) -> None:
        super().reset(network)
        self.best_dbn_moment = None
        self._best_moment_score = -1.0

    @torch.no_grad()
    def infer_contexts(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        timestamp: float,
        *,
        pedestrians_by_junction: Mapping[str, Any] | None = None,
        pedestrian_v2x_states: Mapping[str, Any] | None = None,
    ) -> StepInferenceBundle:
        bundle = super().infer_contexts(
            network,
            v2v_states,
            timestamp,
            pedestrians_by_junction=pedestrians_by_junction,
            pedestrian_v2x_states=pedestrian_v2x_states,
        )
        # Pure read-only scoring to find the clearest multi-vehicle crossing DAG snapshot
        if float(timestamp) >= 8.0:
            for jid, (st_j, po_j) in bundle.junction_results.items():
                g = st_j.graph
                if g.num_nodes < 4 or g.num_edges < 2:
                    continue
                conf_mask = g.edge_types == EDGE_TYPE_CONFLICT
                n_conf = int(np.count_nonzero(conf_mask))
                if n_conf < 2:
                    continue
                omega_np = po_j.edge_probs_used.detach().cpu().numpy()
                pov_np = po_j.p_overlap.detach().cpu().numpy()
                py_np = po_j.p_yield.detach().cpu().numpy()
                active_conf = float(np.sum(omega_np[conf_mask] * (0.25 + pov_np[conf_mask])))
                spread_py = float(np.max(py_np) - np.min(py_np))
                # Favor compact in-intersection multi-vehicle crossings (4-7 vehicles all within <=48m of junc)
                jxy = network.junctions[jid].xy
                dists = [
                    math.hypot(float(v2v_states[nid].x) - jxy[0], float(v2v_states[nid].y) - jxy[1])
                    for nid in g.node_ids
                    if nid in v2v_states
                ]
                max_d = max(dists) if dists else 90.0
                compact_bonus = 4.0 if max_d <= 44.0 else (2.0 if max_d <= 56.0 else -1.5)
                node_bonus = 1.5 if 4 <= g.num_nodes <= 7 else 0.4
                score = compact_bonus + node_bonus + 2.5 * active_conf + 2.0 * spread_py + 0.4 * n_conf
                if score > self._best_moment_score:
                    self._best_moment_score = score
                    v2v_snap = {
                        nid: {
                            "x": round(float(v2v_states[nid].x), 5),
                            "y": round(float(v2v_states[nid].y), 5),
                            "yaw": round(float(v2v_states[nid].yaw), 5),
                            "v": round(float(v2v_states[nid].v), 4),
                            "L": round(float(v2v_states[nid].L), 4),
                            "W": round(float(v2v_states[nid].W), 4),
                            "turn_intent": str(v2v_states[nid].turn_intent),
                            "dist_to_junction": (
                                round(float(v2v_states[nid].dist_to_junction), 3)
                                if math.isfinite(float(v2v_states[nid].dist_to_junction))
                                else None
                            ),
                        }
                        for nid in g.node_ids
                        if nid in v2v_states
                    }
                    self.best_dbn_moment = {
                        "t": round(float(timestamp), 4),
                        "junction_id": jid,
                        "score": round(score, 4),
                        "state": st_j.to_inspectable_dict(),
                        "posteriors": po_j.to_inspectable_dict(),
                        "v2v_states": v2v_snap,
                    }
        return bundle


def _to_repo_relative_path(
    path: Path | str,
    *,
    repo_root: Path | None = None,
    output_dir: Path | None = None,
) -> str:
    """Verify `path` exists on disk and serialize as a portable repo-relative (never worktree-absolute) POSIX path."""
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
    cand_repo = root / p
    if cand_repo.is_file():
        return cand_repo
    return cand_repo


def _resolve_checkpoint_and_meta(
    ckpt_path: Path | str,
    *,
    require_meta: bool = True,
) -> tuple[Path, Path]:
    """Resolve a checkpoint `.pt` path and its mandatory companion `*_meta.json` (zero silent fallbacks)."""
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


def _run_phase1_traced_episode(
    network: RoadNetwork,
    demand: DemandCohort,
    *,
    policy_name: str,
    controller: Any,
    signal_mode: str,
    max_time_s: float = 420.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one Phase 1 episode recording full trace + 50 Hz clearance audit timeline."""
    _ = policy_name  # Preserved in caller manifest; raw trace matches sim.export_trace() bit-for-bit.
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=0.10,
        dt_phys=0.02,
        signal_mode=signal_mode,  # type: ignore[arg-type]
        record_trace=True,
    )
    if hasattr(controller, "reset"):
        controller.reset(network)

    timeline_t: list[float] = []
    timeline_veh_clr: list[float | None] = []
    worst_veh_moment: dict[str, Any] | None = None
    best_clr = float("inf")

    while not sim.is_done and sim.t < float(max_time_s) - 1e-9:
        cmds = controller.act(sim)
        step_res = sim.step(cmds)
        sc = float(step_res.step_min_clearance_m)
        timeline_t.append(round(float(sim.t), 3))
        timeline_veh_clr.append(round(sc, 5) if math.isfinite(sc) else None)
        if sc < best_clr:
            best_clr = sc
            worst_veh_moment = {
                "t": round(float(sim.t), 4),
                "min_obb_clearance_m": round(sc, 6),
                "vehicles": list(sim._trace_frames[-1]["vehicles"]) if sim._trace_frames else [],
            }

    trace_dict = sim.export_trace()
    audit = {
        "timeline_t": timeline_t,
        "timeline_veh_clr": timeline_veh_clr,
        "worst_veh_moment": worst_veh_moment,
    }
    return trace_dict, audit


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
    """Return explicit mismatch reasons preventing reuse of cached Blender clips (empty list == verified)."""
    reasons: list[str] = []
    p1_sha_now = str(p1_dbn_trace["trace_sha256"])
    p1_left_sha_now = str(p1_left_trace["trace_sha256"])
    p2_sha_now = str(p2_trace["trace_sha256"])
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
    split_span = min(p1_span, p1_left_span)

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
    _check_entry("phase1_signal_vs_dbn_split", "split_screen_twin", _expected_frames(split_span))
    _check_entry("phase2_pedestrian_weave", camera_preset, _expected_frames(p2_span))
    if include_corridor_overview:
        _check_entry("phase1_city_corridor_overview", "city_corridor_overview", _expected_frames(p1_span))

    if "phase1_dbn_weave" in prev_bv:
        got = (prev_bv["phase1_dbn_weave"].get("audit_binding") or {}).get("trace_sha256")
        if got != p1_sha_now:
            reasons.append(f"phase1_dbn_weave: trace_sha256 {got!r} != {p1_sha_now!r}")
    if "phase1_signal_vs_dbn_split" in prev_bv:
        sp = prev_bv["phase1_signal_vs_dbn_split"]
        got_l = (sp.get("left_audit_binding") or {}).get("trace_sha256")
        got_r = (sp.get("right_audit_binding") or {}).get("trace_sha256")
        if got_l != p1_left_sha_now:
            reasons.append(f"phase1_signal_vs_dbn_split: left trace_sha256 {got_l!r} != {p1_left_sha_now!r}")
        if got_r != p1_sha_now:
            reasons.append(f"phase1_signal_vs_dbn_split: right trace_sha256 {got_r!r} != {p1_sha_now!r}")
        if split_comparator is not None and sp.get("split_comparator") not in (None, split_comparator):
            reasons.append(f"phase1_signal_vs_dbn_split: split_comparator {sp.get('split_comparator')!r} != {split_comparator!r}")
    if "phase2_pedestrian_weave" in prev_bv:
        got = (prev_bv["phase2_pedestrian_weave"].get("audit_binding") or {}).get("trace_sha256")
        if got != p2_sha_now:
            reasons.append(f"phase2_pedestrian_weave: trace_sha256 {got!r} != {p2_sha_now!r}")
    if include_corridor_overview and "phase1_city_corridor_overview" in prev_bv:
        got = (prev_bv["phase1_city_corridor_overview"].get("audit_binding") or {}).get("trace_sha256")
        if got != p1_sha_now:
            reasons.append(f"phase1_city_corridor_overview: trace_sha256 {got!r} != {p1_sha_now!r}")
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
    """Cryptographically & structurally verify cached Blender clips match current traces and render config."""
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
    """Extract `n_samples` evenly spaced QA PNG frames from final H.264 MP4 and return portable path+SHA manifest."""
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
        # src_p is qa_frame_0015.png -> rename cleanly to <prefix>_f0015.png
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
    """Render one Blender clip and optionally composite the 100% trace-grounded live telemetry HUD."""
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
        bmod.encode_png_sequence_to_mp4(
            hud_frames_dir,
            out_mp4,
            fps=fps,
            resolution_x=res_x,
            resolution_y=res_y,
        )
    else:
        shutil.copy2(Path(man["video_path"]), out_mp4)
    return man


def run_stage7_pipeline(
    *,
    output_dir: Path | str = "outputs/nextgen/viz",
    dbn_checkpoint: Path | str = "outputs/nextgen/models/dbn_updater_stage3.pt",
    policy_checkpoint: Path | str = "outputs/nextgen/models/weaving_policy_stage4.pt",
    phase1_topology: str = "unseen_grid3x3_asym",
    phase1_seed: int = 5000,
    phase1_duration_s: float = 90.0,
    phase1_rate: float | None = None,
    max_time_s: float = 420.0,
    phase2_seeds: tuple[int, ...] = (5000, 5001, 5002, 5003, 5004),
    phase2_duration_s: float = 75.0,
    phase2_veh_rate: float = 0.75,
    phase2_ped_rate: float = 0.15,
    split_comparator: str = "signal_matched_maxpressure",
    blender_fps: int = 24,
    blender_clip_s: float = 24.0,
    blender_res_x: int = 1280,
    blender_res_y: int = 720,
    blender_samples: int = 24,
    camera_preset: str = "cinematic_approach_weave",
    include_corridor_overview: bool = True,
    enable_hud: bool = True,
    skip_phase2_benchmark: bool = False,
    v21_naming: bool = False,
    skip_blender: bool = False,
    reuse_blender: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute complete visual verification, diagnostic figures, & Blender 4.x cinema pipeline."""
    t_all = time.perf_counter()
    if split_comparator not in ("signal_matched_maxpressure", "signal_human_realistic"):
        msg = (
            f"Unsupported split_comparator {split_comparator!r}; "
            "must be 'signal_matched_maxpressure' or 'signal_human_realistic'."
        )
        logger.error(msg)
        raise ValueError(msg)

    if phase1_topology == "unseen_grid3x3_asym_high_density":
        topo_name = "unseen_grid3x3_asym"
        eff_phase1_rate = 1.20 if phase1_rate is None else float(phase1_rate)
    else:
        topo_name = str(phase1_topology)
        eff_phase1_rate = 0.80 if phase1_rate is None else float(phase1_rate)

    if topo_name not in ALL_TOPOLOGIES:
        msg = f"Unknown phase1_topology {phase1_topology!r}; registered: {sorted(ALL_TOPOLOGIES)}"
        logger.error(msg)
        raise ValueError(msg)
    topo_spec = ALL_TOPOLOGIES[topo_name]
    if topo_spec.split != "zero_shot_test":
        msg = f"Stage 7 visual verification requires a zero_shot_test topology, got {topo_name!r} ({topo_spec.split!r})."
        logger.error(msg)
        raise ValueError(msg)
    if not (topo_spec.seed_min <= int(phase1_seed) <= topo_spec.seed_max):
        msg = (
            f"phase1_seed={phase1_seed} outside pre-registered zero-shot range "
            f"[{topo_spec.seed_min}, {topo_spec.seed_max}] for {topo_name!r}."
        )
        logger.error(msg)
        raise ValueError(msg)
    for s_p2 in phase2_seeds:
        if not (topo_spec.seed_min <= int(s_p2) <= topo_spec.seed_max):
            msg = (
                f"phase2_seed={s_p2} outside pre-registered zero-shot range "
                f"[{topo_spec.seed_min}, {topo_spec.seed_max}] for {topo_name!r}."
            )
            logger.error(msg)
            raise ValueError(msg)

    out_dir = Path(output_dir).expanduser().resolve()
    traces_dir = out_dir / "traces"
    figs_dir = out_dir / "figures"
    blender_dir = out_dir / "blender"
    for d in (out_dir, traces_dir, figs_dir, blender_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load SHA-256-verified DBN + Weaving Policy checkpoints (fail loudly if checkpoint or sidecar meta missing!)
    dbn_ckpt, dbn_meta = _resolve_checkpoint_and_meta(dbn_checkpoint, require_meta=True)
    pol_ckpt, pol_meta = _resolve_checkpoint_and_meta(policy_checkpoint, require_meta=True)

    dbn_model, _ = load_trained_dbn(dbn_ckpt, dbn_meta, verify_sha256=True, device="cpu")
    policy_model, _ = load_trained_policy(pol_ckpt, pol_meta, verify_sha256=True, device="cpu")

    network = topo_spec.build_network()

    # =========================================================================
    # 1. Phase 1 Unscripted Traces on `unseen_grid3x3_asym` `seed=5000`
    # =========================================================================
    if verbose:
        print(
            f"\n[Stage 7 | 1/4] Running unscripted Phase 1 traces on {topo_name} seed={phase1_seed} "
            f"(rate={eff_phase1_rate:.2f} veh/s, max_time_s={max_time_s:.1f}s, dbn={dbn_ckpt.name}, pol={pol_ckpt.name})...",
            flush=True,
        )
    p1_demand = generate_random_demand(
        network,
        seed=phase1_seed,
        duration_s=phase1_duration_s,
        arrival_rate_veh_per_s=eff_phase1_rate,
    )

    dbn_ctrl = _InspectingDBNCoordinator(
        dbn_model,
        policy_model,
        mode="meu",
        ablation="none",
        meu_config=MEUConfig(),
        deterministic=True,
        record_snapshots=True,
        device="cpu",
    )
    t0 = time.perf_counter()
    p1_dbn_trace, p1_dbn_audit = _run_phase1_traced_episode(
        network,
        p1_demand,
        policy_name="neural_dbn_meu",
        controller=dbn_ctrl,
        signal_mode="none",
        max_time_s=max_time_s,
    )
    p1_dbn_snaps = list(dbn_ctrl.snapshots)
    p1_dbn_moment = dict(dbn_ctrl.best_dbn_moment or {})
    p1_dbn_moment["trace_sha256"] = str(p1_dbn_trace["trace_sha256"])
    if verbose:
        m = p1_dbn_trace["metrics"]
        print(
            f"  neural_dbn_meu             | cols={m['collision_pairs']} clr={m['min_obb_clearance_m']:.3f}m "
            f"delay={m['mean_delay_all_s']:.2f}s nonstop={m['nonstop_rate']:.3f} comp={m['completion_rate']:.3f} "
            f"sha={p1_dbn_trace['trace_sha256'][:12]} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    t0 = time.perf_counter()
    maxp_ctrl = MatchedMaxPressureSignalController(
        min_green_s=8.0,
        max_green_s=45.0,
        yellow_s=3.0,
        all_red_s=1.0,
        seed=phase1_seed,
    )
    p1_maxp_trace, _ = _run_phase1_traced_episode(
        network,
        p1_demand,
        policy_name="signal_matched_maxpressure",
        controller=maxp_ctrl,
        signal_mode="external",
        max_time_s=max_time_s,
    )
    if verbose:
        m = p1_maxp_trace["metrics"]
        print(
            f"  signal_matched_maxpressure | cols={m['collision_pairs']} clr={m['min_obb_clearance_m']:.3f}m "
            f"delay={m['mean_delay_all_s']:.2f}s nonstop={m['nonstop_rate']:.3f} comp={m['completion_rate']:.3f} "
            f"sha={p1_maxp_trace['trace_sha256'][:12]} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    t0 = time.perf_counter()
    hum_ctrl = RealisticHumanSignalController(seed=phase1_seed)
    p1_hum_trace, _ = _run_phase1_traced_episode(
        network,
        p1_demand,
        policy_name="signal_human_realistic",
        controller=hum_ctrl,
        signal_mode="fixed",
        max_time_s=max_time_s,
    )
    if verbose:
        m = p1_hum_trace["metrics"]
        print(
            f"  signal_human_realistic     | cols={m['collision_pairs']} clr={m['min_obb_clearance_m']:.3f}m "
            f"delay={m['mean_delay_all_s']:.2f}s nonstop={m['nonstop_rate']:.3f} comp={m['completion_rate']:.3f} "
            f"sha={p1_hum_trace['trace_sha256'][:12]} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    assert p1_dbn_trace["cohort_sha256"] == p1_maxp_trace["cohort_sha256"] == p1_hum_trace["cohort_sha256"]

    # Persist all Phase 1 raw traces (strict RFC 8259 JSON matching benchmark.py)
    p1_trace_paths: dict[str, Path] = {}
    for pname, tr in (
        ("neural_dbn_meu", p1_dbn_trace),
        ("signal_matched_maxpressure", p1_maxp_trace),
        ("signal_human_realistic", p1_hum_trace),
    ):
        tp = traces_dir / f"phase1_{topo_name}_seed{phase1_seed}_{pname}.json"
        tp.write_text(
            json.dumps(tr, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
            encoding="utf-8",
        )
        p1_trace_paths[pname] = tp

    # =========================================================================
    # 2. Phase 2 Zero-Shot Pedestrian Trace (and optional 5-Seed Benchmark)
    # =========================================================================
    p2_results: dict[str, Any] | None = None
    p2_results_path: Path | None = None
    p2_results_sha: str | None = None
    if skip_phase2_benchmark:
        if verbose:
            print(
                f"\n[Stage 7 | 2/4] Running unscripted Phase 2 pedestrian trace on {topo_name} "
                f"seed={phase1_seed} (max_time_s={max_time_s:.1f}s)...",
                flush=True,
            )
        t0 = time.perf_counter()
        p2_demand = generate_random_demand(
            network,
            seed=phase1_seed,
            duration_s=phase2_duration_s,
            arrival_rate_veh_per_s=phase2_veh_rate,
        )
        p2_peds = generate_pedestrian_demand(
            network,
            seed=phase1_seed,
            duration_s=phase2_duration_s,
            arrival_rate_per_junction_s=phase2_ped_rate,
        )
        p2_ctrl = EmergentDBNCoordinator(
            dbn_model,
            policy_model,
            mode="meu",
            ablation="none",
            meu_config=MEUConfig(),
            deterministic=True,
            record_snapshots=True,
            device="cpu",
        )
        _, p2_trace_opt, p2_audit = run_phase2_episode_with_audit(
            network,
            p2_demand,
            p2_peds,
            policy_name="neural_dbn_meu",
            controller=p2_ctrl,
            signal_mode="none",
            ped_mode="lightless_curb_assertive",
            max_time_s=max_time_s,
            record_trace=True,
        )
        assert p2_trace_opt is not None
        p2_trace = p2_trace_opt
        p2_snaps = list(p2_ctrl.snapshots)
        p2_trace_path = traces_dir / f"phase2_{topo_name}_seed{phase1_seed}_dbn_ped.json"
        p2_trace_path.write_text(
            json.dumps(p2_trace, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
            encoding="utf-8",
        )
        if verbose:
            m = p2_trace["metrics"]
            print(
                f"  phase2 neural_dbn_meu      | veh_cols={m['collision_pairs']} ped_cols={m['ped_collision_pairs']} "
                f"veh_clr={m['min_obb_clearance_m']:.3f}m ped_clr={m['min_ped_clearance_m']:.3f}m "
                f"delay={m['mean_delay_all_s']:.2f}s ped_wait={m['ped_mean_wait_s']:.2f}s "
                f"nonstop={m['nonstop_rate']:.3f} sha={p2_trace['trace_sha256'][:12]} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    else:
        if verbose:
            print(f"\n[Stage 7 | 2/4] Running 5-seed Phase 2 Zero-Shot Pedestrian Benchmark on {topo_name}...", flush=True)
        p2_out = run_phase2_zeroshot_benchmark(
            config=Phase2ZeroShotConfig(
                topology_name=topo_name,
                seeds=phase2_seeds,
                duration_s=phase2_duration_s,
                veh_rate=phase2_veh_rate,
                ped_rate=phase2_ped_rate,
                max_time_s=max_time_s,
                trace_seed=phase1_seed,
            ),
            dbn_model=dbn_model,
            policy_model=policy_model,
            output_dir=out_dir,
            verbose=verbose,
        )
        p2_results = p2_out["results"]
        p2_results_path = Path(p2_out["results_path"])
        p2_results_sha = file_sha256(p2_results_path)
        p2_trace = p2_out["seed5000_trace"]
        p2_snaps = p2_out["seed5000_snapshots"]
        p2_audit = p2_out["seed5000_audit"]
        p2_trace_path = Path(p2_out["seed5000_trace_path"])

    # =========================================================================
    # 3. Generate Publication-Grade 300-DPI 2D Diagnostic Figures
    # =========================================================================
    n_figs = 3 if skip_phase2_benchmark else 4
    if verbose:
        print(f"\n[Stage 7 | 3/4] Generating {n_figs} publication-grade 2D diagnostic & audit figures...", flush=True)

    fig1_path = figs_dir / "fig1_upstream_weaving_spacetime.png"
    fig1_meta = plot_fig1_upstream_weaving_spacetime(network, p1_dbn_trace, p1_maxp_trace, p1_hum_trace, fig1_path)

    fig2_path = figs_dir / "fig2_dbn_structure_and_posteriors.png"
    fig2_meta = plot_fig2_dbn_structure_and_posteriors(network, p1_dbn_moment, fig2_path)

    fig3_path = figs_dir / "fig3_worst_case_clearance_audit.png"
    fig3_meta = plot_fig3_worst_case_clearance_audit(
        network, p1_dbn_trace, p1_dbn_audit, p2_trace, p2_audit, fig3_path
    )

    fig4_path: Path | None = None
    fig4_meta: dict[str, Any] | None = None
    if not skip_phase2_benchmark and p2_results is not None:
        fig4_path = figs_dir / "fig4_phase2_pedestrian_comparison.png"
        fig4_meta = plot_fig4_phase2_pedestrian_comparison(
            p2_results, fig4_path, results_json_sha256=p2_results_sha
        )
    if verbose:
        gen_figs = [fig1_path, fig2_path, fig3_path] + ([fig4_path] if fig4_path is not None else [])
        for fp in gen_figs:
            print(f"  Saved {fp.name} ({fp.stat().st_size / 1024:.1f} KB, sha={file_sha256(fp)[:12]})", flush=True)

    # =========================================================================
    # 4. Photorealistic Blender 4.x Apple Metal Cycles 3D Renders
    # =========================================================================
    p1_split_left_trace = p1_maxp_trace if split_comparator == "signal_matched_maxpressure" else p1_hum_trace
    blender_manifest_entries: dict[str, Any] = {}
    manifest_filename = "viz_v21_manifest.json" if v21_naming else "viz_manifest.json"
    existing_manifest_path = out_dir / manifest_filename
    if reuse_blender:
        if not existing_manifest_path.is_file():
            msg = f"Cannot --reuse-blender: manifest does not exist at {existing_manifest_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        prev_man = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        prev_bv = dict(prev_man.get("blender_videos") or {})
        mismatches = _check_reusable_blender_manifest(
            prev_bv,
            p1_dbn_trace=p1_dbn_trace,
            p1_left_trace=p1_split_left_trace,
            p2_trace=p2_trace,
            camera_preset=camera_preset,
            enable_hud=enable_hud,
            blender_clip_s=blender_clip_s,
            blender_fps=blender_fps,
            blender_res_x=blender_res_x,
            blender_res_y=blender_res_y,
            include_corridor_overview=include_corridor_overview,
            split_comparator=split_comparator,
            output_dir=out_dir,
        )
        if mismatches:
            msg = "Cannot --reuse-blender due to mismatch(es): " + "; ".join(mismatches)
            logger.error(msg)
            raise RuntimeError(msg)
        blender_manifest_entries = prev_bv
        if verbose:
            print("\n[Stage 7 | 4/4] Reusing SHA-256-verified Blender MP4s & QA frames (bit-identical traces).", flush=True)
    elif not skip_blender:
        n_vids = 4 if include_corridor_overview else 3
        if verbose:
            print(
                f"\n[Stage 7 | 4/4] Rendering {n_vids} photorealistic Blender 4.x Metal Cycles videos "
                f"({blender_res_x}x{blender_res_y} @ {blender_fps} fps, samples={blender_samples}, "
                f"{blender_clip_s:.1f}s, camera={camera_preset}, split={split_comparator}, hud={enable_hud})...",
                flush=True,
            )
        bmod = load_blender_render_engine()

        # Build shared city geometry once (identical buildings, trees, lamps, parks across twins!)
        shared_scene_sig = build_blender_city_scene(network, is_signal_free=False)
        shared_scene_free = dict(shared_scene_sig)
        shared_scene_free["is_signal_free"] = True
        shared_scene_free["signals"] = []
        shared_scene_free["stop_bars"] = []

        topo_label = "Unseen 3x3 Asymmetric" if topo_name == "unseen_grid3x3_asym" else topo_name
        rate_vph_p1 = int(round(eff_phase1_rate * 3600.0))
        scen_lbl = f"{topo_label}  ·  seed {phase1_seed}  ·  {rate_vph_p1:,} veh/h demand"
        dur_tag = f"{int(round(blender_clip_s))}s"
        v1_mp4_name = f"v21_phase1_approach_weave_{dur_tag}.mp4" if v21_naming else "phase1_dbn_weave.mp4"
        vc_mp4_name = f"v21_phase1_city_corridor_{dur_tag}.mp4" if v21_naming else "phase1_city_corridor_overview.mp4"
        v2_mp4_name = f"v21_phase1_signal_vs_dbn_split_{dur_tag}.mp4" if v21_naming else "phase1_signal_vs_dbn_split.mp4"
        v3_mp4_name = f"v21_phase2_pedestrians_{dur_tag}.mp4" if v21_naming else "phase2_pedestrian_weave.mp4"
        qa_p1_pfx = "qa_v21_phase1_approach" if v21_naming else "qa_phase1_dbn"
        qa_cor_pfx = "qa_v21_phase1_corridor" if v21_naming else "qa_corridor"
        qa_sp_pfx = "qa_v21_phase1_split" if v21_naming else "qa_split"
        qa_p2_pfx = "qa_v21_phase2_pedestrians" if v21_naming else "qa_phase2_ped"
        lbl_p1 = "Lightless Neural-DBN v2.1 Weaving" if v21_naming else "Lightless Neural-DBN Weaving"
        lbl_cor = "Multi-Intersection Neural-DBN v2.1 Corridor" if v21_naming else "Multi-Intersection Emergent DBN Corridor"
        lbl_sp_r = "Lightless Neural-DBN v2.1 Weaving" if v21_naming else "Lightless Neural-DBN Weaving"
        lbl_p2 = "Lightless Neural-DBN v2.1 + Pedestrians" if v21_naming else "Lightless Neural-DBN + Zero-Shot Pedestrians"

        # --- Video 1: Phase 1 Hero Approach Weaving with Sleek Live DBN Arcs ---
        p1_pkg_path = blender_dir / "phase1_dbn_weave_package.json"
        p1_pkg = export_nextgen_blender_package(
            p1_dbn_trace,
            network,
            dbn_snapshots=p1_dbn_snaps,
            config=NextGenBlenderExportConfig(
                target_fps=blender_fps,
                clip_duration_s=blender_clip_s,
                camera_mode="approach",
                include_dbn_arcs=True,
                min_dbn_omega=0.25,
                max_dbn_arcs_per_frame=10,
                is_signal_free=True,
                is_av_fleet=True,
                policy_name="neural_dbn_meu",
            ),
            city_scene_override=shared_scene_free,
            output_json_path=p1_pkg_path,
        )
        assert p1_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
        assert p1_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0

        v1_work = blender_dir / "_work_phase1_dbn"
        v1_mp4 = blender_dir / v1_mp4_name
        if verbose:
            print(
                f"  [Video 1/{n_vids}] {v1_mp4_name} ({camera_preset}) | junction={p1_pkg['hero_focus']['junction_id']} "
                f"window=[{p1_pkg['t_start_s']:.1f}s, {p1_pkg['t_end_s']:.1f}s] ({p1_pkg['frame_count']} frames)...",
                flush=True,
            )
        v1_man = render_single_clip_with_hud(
            bmod,
            p1_pkg_path,
            p1_pkg,
            v1_mp4,
            v1_work,
            camera_preset=camera_preset,
            res_x=blender_res_x,
            res_y=blender_res_y,
            fps=blender_fps,
            samples=blender_samples,
            show_dbn_arcs=True,
            enable_hud=enable_hud,
            policy_label=lbl_p1,
            scenario_label=scen_lbl,
        )
        v1_qa = _extract_named_qa_frames(
            bmod, v1_mp4, blender_dir, qa_p1_pfx, int(p1_pkg["frame_count"]), 6, manifest_root_dir=out_dir
        )
        shutil.rmtree(v1_work, ignore_errors=True)
        if verbose:
            print(
                f"    -> Rendered {v1_mp4.name} ({v1_mp4.stat().st_size / (1024*1024):.2f} MB, "
                f"{v1_man['video_render_s']:.1f}s, backend={v1_man['gpu_backend']})",
                flush=True,
            )
        blender_manifest_entries["phase1_dbn_weave"] = {
            "video_path": _to_repo_relative_path(v1_mp4, output_dir=out_dir),
            "video_sha256": file_sha256(v1_mp4),
            "package_path": _to_repo_relative_path(p1_pkg_path, output_dir=out_dir),
            "package_sha256": file_sha256(p1_pkg_path),
            "camera_preset": camera_preset,
            "hud_enabled": bool(enable_hud),
            "resolution": [blender_res_x, blender_res_y],
            "fps": blender_fps,
            "frame_count": int(p1_pkg["frame_count"]),
            "window_s": [p1_pkg["t_start_s"], p1_pkg["t_end_s"]],
            "hero_junction_id": p1_pkg["hero_focus"]["junction_id"],
            "show_dbn_arcs": True,
            "render_wall_s": v1_man["video_render_s"],
            "gpu_backend": v1_man["gpu_backend"],
            "fidelity_audit": p1_pkg["fidelity_audit"],
            "audit_binding": p1_pkg["audit_binding"],
            "qa_frames": v1_qa,
        }

        # --- Video 2 (Optional Multi-Intersection Showcase): City Corridor Overview ---
        vid_idx = 2
        if include_corridor_overview:
            cor_pkg_path = blender_dir / "phase1_city_corridor_overview_package.json"
            cor_pkg = export_nextgen_blender_package(
                p1_dbn_trace,
                network,
                dbn_snapshots=p1_dbn_snaps,
                config=NextGenBlenderExportConfig(
                    target_fps=blender_fps,
                    clip_duration_s=blender_clip_s,
                    camera_mode="corridor",
                    include_dbn_arcs=True,
                    min_dbn_omega=0.25,
                    max_dbn_arcs_per_frame=24,
                    dbn_arc_radius_m=165.0,
                    is_signal_free=True,
                    is_av_fleet=True,
                    policy_name="neural_dbn_meu",
                ),
                city_scene_override=shared_scene_free,
                output_json_path=cor_pkg_path,
            )
            assert cor_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
            assert cor_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0

            vc_work = blender_dir / "_work_corridor"
            vc_mp4 = blender_dir / vc_mp4_name
            if verbose:
                print(
                    f"  [Video {vid_idx}/{n_vids}] {vc_mp4_name} (city_corridor_overview) | "
                    f"junctions={cor_pkg['hero_focus'].get('corridor_junction_ids')} "
                    f"window=[{cor_pkg['t_start_s']:.1f}s, {cor_pkg['t_end_s']:.1f}s] ({cor_pkg['frame_count']} frames)...",
                    flush=True,
                )
            vc_man = render_single_clip_with_hud(
                bmod,
                cor_pkg_path,
                cor_pkg,
                vc_mp4,
                vc_work,
                camera_preset="city_corridor_overview",
                res_x=blender_res_x,
                res_y=blender_res_y,
                fps=blender_fps,
                samples=blender_samples,
                show_dbn_arcs=True,
                enable_hud=enable_hud,
                policy_label=lbl_cor,
                scenario_label=scen_lbl,
            )
            vc_qa = _extract_named_qa_frames(
                bmod, vc_mp4, blender_dir, qa_cor_pfx, int(cor_pkg["frame_count"]), 6, manifest_root_dir=out_dir
            )
            shutil.rmtree(vc_work, ignore_errors=True)
            if verbose:
                print(
                    f"    -> Rendered {vc_mp4.name} ({vc_mp4.stat().st_size / (1024*1024):.2f} MB, "
                    f"{vc_man['video_render_s']:.1f}s, backend={vc_man['gpu_backend']})",
                    flush=True,
                )
            blender_manifest_entries["phase1_city_corridor_overview"] = {
                "video_path": _to_repo_relative_path(vc_mp4, output_dir=out_dir),
                "video_sha256": file_sha256(vc_mp4),
                "package_path": _to_repo_relative_path(cor_pkg_path, output_dir=out_dir),
                "package_sha256": file_sha256(cor_pkg_path),
                "camera_preset": "city_corridor_overview",
                "hud_enabled": bool(enable_hud),
                "resolution": [blender_res_x, blender_res_y],
                "fps": blender_fps,
                "frame_count": int(cor_pkg["frame_count"]),
                "window_s": [cor_pkg["t_start_s"], cor_pkg["t_end_s"]],
                "corridor_junction_ids": cor_pkg["hero_focus"].get("corridor_junction_ids"),
                "show_dbn_arcs": True,
                "render_wall_s": vc_man["video_render_s"],
                "gpu_backend": vc_man["gpu_backend"],
                "fidelity_audit": cor_pkg["fidelity_audit"],
                "audit_binding": cor_pkg["audit_binding"],
                "qa_frames": vc_qa,
            }
            vid_idx += 1

        # --- Video 3: Synchronized Split-Screen (Adaptive Max-Pressure default + real G->Y->R cycle + subtle DBN arcs) ---
        split_focus = select_synchronized_split_window(
            p1_split_left_trace,
            p1_dbn_trace,
            network,
            shared_scene_free,
            clip_duration_s=blender_clip_s,
            aerial_standoff_m=48.0,
            aerial_height_m=35.0,
        )
        split_jid = str(split_focus["junction_id"])
        split_t0 = float(split_focus["recommended_window"]["t_start_s"])
        split_t1 = float(split_focus["recommended_window"]["t_end_s"])

        left_slug = "maxpressure" if split_comparator == "signal_matched_maxpressure" else "human"
        left_pkg_path = blender_dir / f"split_left_signals_{left_slug}_package.json"
        right_pkg_path = blender_dir / "split_right_lightless_dbn_package.json"

        left_pkg = export_nextgen_blender_package(
            p1_split_left_trace,
            network,
            dbn_snapshots=None,
            config=NextGenBlenderExportConfig(
                target_fps=blender_fps,
                clip_duration_s=blender_clip_s,
                t_start_s=split_t0,
                t_end_s=split_t1,
                focus_junction_id=split_jid,
                camera_mode="split",
                include_dbn_arcs=False,
                is_signal_free=False,
                is_av_fleet=(split_comparator == "signal_matched_maxpressure"),
                policy_name=split_comparator,
            ),
            city_scene_override=shared_scene_sig,
            hero_focus_override=split_focus,
            output_json_path=left_pkg_path,
        )
        right_pkg = export_nextgen_blender_package(
            p1_dbn_trace,
            network,
            dbn_snapshots=p1_dbn_snaps,
            config=NextGenBlenderExportConfig(
                target_fps=blender_fps,
                clip_duration_s=blender_clip_s,
                t_start_s=split_t0,
                t_end_s=split_t1,
                focus_junction_id=split_jid,
                camera_mode="split",
                include_dbn_arcs=True,
                min_dbn_omega=0.35,
                max_dbn_arcs_per_frame=5,
                is_signal_free=True,
                is_av_fleet=True,
                policy_name="neural_dbn_meu",
            ),
            city_scene_override=shared_scene_free,
            hero_focus_override=split_focus,
            output_json_path=right_pkg_path,
        )
        assert left_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
        assert right_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
        assert left_pkg["frame_count"] == right_pkg["frame_count"]

        half_w = blender_res_x // 2
        v2_work = blender_dir / "_work_split"
        v2_left_dir = v2_work / "left"
        v2_right_dir = v2_work / "right"
        v2_comp_dir = v2_work / "comp_frames"
        split_cam_preset = "split_screen_twin"
        half_cfg = bmod.BlenderRenderConfig(
            camera_preset=split_cam_preset,
            resolution_x=half_w,
            resolution_y=blender_res_y,
            vertical_fov_lock_16_9=True,
            samples=blender_samples,
            still_samples=max(blender_samples, 32),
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
                f"  [Video {vid_idx}/{n_vids}] {v2_mp4_name} ({split_cam_preset}, left={split_comparator}) | "
                f"junction={split_jid} window=[{split_t0:.1f}s, {split_t1:.1f}s] "
                f"gyr={split_focus.get('foreground_approach_has_gyr')} "
                f"({left_pkg['frame_count']} frames @ 2x{half_w}x{blender_res_y})...",
                flush=True,
            )
        left_frames_dir = v2_left_dir / "frames"
        right_frames_dir = v2_right_dir / "frames"
        v2_l_man = bmod.render_blender_scene(
            left_pkg_path,
            v2_left_dir,
            config=bmod.BlenderRenderConfig(
                **{**half_cfg.__dict__, "frames_png_dir": str(left_frames_dir), "show_dbn_arcs": False}
            ),
        )
        v2_r_man = bmod.render_blender_scene(
            right_pkg_path,
            v2_right_dir,
            config=bmod.BlenderRenderConfig(
                **{**half_cfg.__dict__, "frames_png_dir": str(right_frames_dir), "show_dbn_arcs": True}
            ),
        )
        m_left = p1_split_left_trace["metrics"]
        m_dbn = p1_dbn_trace["metrics"]
        left_cols = int(m_left.get("collision_pairs", 0)) + int(m_left.get("ped_collision_pairs", 0))
        dbn_cols = int(m_dbn.get("collision_pairs", 0)) + int(m_dbn.get("ped_collision_pairs", 0))
        left_title = (
            "Adaptive Max-Pressure Signals"
            if split_comparator == "signal_matched_maxpressure"
            else "Municipal Signals + Human Flow"
        )
        compose_split_screen_sequence(
            left_frames_dir,
            right_frames_dir,
            v2_comp_dir,
            left_label=left_title,
            right_label=lbl_sp_r,
            subtitle_left=f"Ep. Delay {m_left['mean_delay_all_s']:.1f}s | Nonstop {100*m_left['nonstop_rate']:.0f}% | {left_cols} Cols",
            subtitle_right=f"Ep. Delay {m_dbn['mean_delay_all_s']:.1f}s | Nonstop {100*m_dbn['nonstop_rate']:.0f}% | {dbn_cols} Cols",
            left_hud_timeline=left_pkg["hud_timeline"] if enable_hud else None,
            right_hud_timeline=right_pkg["hud_timeline"] if enable_hud else None,
        )
        v2_mp4 = blender_dir / v2_mp4_name
        bmod.encode_png_sequence_to_mp4(
            v2_comp_dir,
            v2_mp4,
            fps=blender_fps,
            resolution_x=blender_res_x,
            resolution_y=blender_res_y,
        )
        v2_qa = _extract_named_qa_frames(
            bmod, v2_mp4, blender_dir, qa_sp_pfx, int(left_pkg["frame_count"]), 6, manifest_root_dir=out_dir
        )
        shutil.rmtree(v2_work, ignore_errors=True)
        if verbose:
            print(
                f"    -> Rendered {v2_mp4.name} ({v2_mp4.stat().st_size / (1024*1024):.2f} MB, "
                f"L={v2_l_man['video_render_s']:.1f}s + R={v2_r_man['video_render_s']:.1f}s)",
                flush=True,
            )
        blender_manifest_entries["phase1_signal_vs_dbn_split"] = {
            "video_path": _to_repo_relative_path(v2_mp4, output_dir=out_dir),
            "video_sha256": file_sha256(v2_mp4),
            "left_package_path": _to_repo_relative_path(left_pkg_path, output_dir=out_dir),
            "left_package_sha256": file_sha256(left_pkg_path),
            "right_package_path": _to_repo_relative_path(right_pkg_path, output_dir=out_dir),
            "right_package_sha256": file_sha256(right_pkg_path),
            "split_comparator": split_comparator,
            "right_show_dbn_arcs": True,
            "foreground_approach_has_gyr": bool(split_focus.get("foreground_approach_has_gyr", False)),
            "camera_preset": split_cam_preset,
            "hud_enabled": bool(enable_hud),
            "resolution": [blender_res_x, blender_res_y],
            "fps": blender_fps,
            "frame_count": int(left_pkg["frame_count"]),
            "window_s": [left_pkg["t_start_s"], left_pkg["t_end_s"]],
            "hero_junction_id": split_jid,
            "cohort_sha256_matched": left_pkg["audit_binding"]["cohort_sha256"] == right_pkg["audit_binding"]["cohort_sha256"],
            "render_wall_s": round(float(v2_l_man["video_render_s"]) + float(v2_r_man["video_render_s"]), 2),
            "left_fidelity_audit": left_pkg["fidelity_audit"],
            "right_fidelity_audit": right_pkg["fidelity_audit"],
            "left_audit_binding": left_pkg["audit_binding"],
            "right_audit_binding": right_pkg["audit_binding"],
            "qa_frames": v2_qa,
        }
        vid_idx += 1

        # --- Video 4: Phase 2 Lightless Car + Crosswalk Pedestrian Weaving with Coral & Cyan DBN Arcs ---
        p2_pkg_path = blender_dir / "phase2_pedestrian_weave_package.json"
        p2_pkg = export_nextgen_blender_package(
            p2_trace,
            network,
            dbn_snapshots=p2_snaps,
            config=NextGenBlenderExportConfig(
                target_fps=blender_fps,
                clip_duration_s=blender_clip_s,
                camera_mode="approach",
                include_dbn_arcs=True,
                min_dbn_omega=0.25,
                max_dbn_arcs_per_frame=10,
                is_signal_free=True,
                is_av_fleet=True,
                prefer_pedestrians=True,
                aerial_standoff_m=40.0,
                aerial_height_m=34.0,
                policy_name="neural_dbn_meu_phase2_ped",
            ),
            city_scene_override=shared_scene_free,
            output_json_path=p2_pkg_path,
        )
        assert p2_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
        assert p2_pkg["fidelity_audit"]["max_ped_pos_err_m"] == 0.0
        assert p2_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0

        v3_work = blender_dir / "_work_phase2_ped"
        v3_mp4 = blender_dir / v3_mp4_name
        if verbose:
            print(
                f"  [Video {vid_idx}/{n_vids}] {v3_mp4_name} ({camera_preset}) | "
                f"junction={p2_pkg['hero_focus']['junction_id']} "
                f"window=[{p2_pkg['t_start_s']:.1f}s, {p2_pkg['t_end_s']:.1f}s] "
                f"({p2_pkg['frame_count']} frames, {len(p2_pkg['pedestrians'])} peds)...",
                flush=True,
            )
        v3_man = render_single_clip_with_hud(
            bmod,
            p2_pkg_path,
            p2_pkg,
            v3_mp4,
            v3_work,
            camera_preset=camera_preset,
            res_x=blender_res_x,
            res_y=blender_res_y,
            fps=blender_fps,
            samples=blender_samples,
            show_dbn_arcs=True,
            enable_hud=enable_hud,
            policy_label=lbl_p2,
            scenario_label=scen_lbl,
        )
        v3_qa = _extract_named_qa_frames(
            bmod, v3_mp4, blender_dir, qa_p2_pfx, int(p2_pkg["frame_count"]), 6, manifest_root_dir=out_dir
        )
        shutil.rmtree(v3_work, ignore_errors=True)
        if verbose:
            print(
                f"    -> Rendered {v3_mp4.name} ({v3_mp4.stat().st_size / (1024*1024):.2f} MB, "
                f"{v3_man['video_render_s']:.1f}s, backend={v3_man['gpu_backend']})",
                flush=True,
            )
        blender_manifest_entries["phase2_pedestrian_weave"] = {
            "video_path": _to_repo_relative_path(v3_mp4, output_dir=out_dir),
            "video_sha256": file_sha256(v3_mp4),
            "package_path": _to_repo_relative_path(p2_pkg_path, output_dir=out_dir),
            "package_sha256": file_sha256(p2_pkg_path),
            "camera_preset": camera_preset,
            "hud_enabled": bool(enable_hud),
            "resolution": [blender_res_x, blender_res_y],
            "fps": blender_fps,
            "frame_count": int(p2_pkg["frame_count"]),
            "window_s": [p2_pkg["t_start_s"], p2_pkg["t_end_s"]],
            "hero_junction_id": p2_pkg["hero_focus"]["junction_id"],
            "show_dbn_arcs": True,
            "pedestrian_count": len(p2_pkg["pedestrians"]),
            "render_wall_s": v3_man["video_render_s"],
            "gpu_backend": v3_man["gpu_backend"],
            "fidelity_audit": p2_pkg["fidelity_audit"],
            "audit_binding": p2_pkg["audit_binding"],
            "qa_frames": v3_qa,
        }

    # =========================================================================
    # 5. Write Cryptographically Bound Manifest JSON (RFC 8259, Repo-Relative Paths)
    # =========================================================================
    def _clean_fig_meta(meta: Mapping[str, Any], fig_p: Path) -> dict[str, Any]:
        out_m = dict(meta)
        out_m["figure_path"] = _to_repo_relative_path(fig_p, output_dir=out_dir)
        return out_m

    figures_manifest: dict[str, Any] = {
        "fig1_upstream_weaving_spacetime": {
            **_clean_fig_meta(fig1_meta, fig1_path),
            "file_sha256": file_sha256(fig1_path),
            "bound_metrics": _trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
        },
        "fig2_dbn_structure_and_posteriors": {
            **_clean_fig_meta(fig2_meta, fig2_path),
            "file_sha256": file_sha256(fig2_path),
            "bound_metrics": _trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
        },
        "fig3_worst_case_clearance_audit": {
            **_clean_fig_meta(fig3_meta, fig3_path),
            "file_sha256": file_sha256(fig3_path),
            "phase1_bound_metrics": _trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
            "phase2_bound_metrics": _trace_binding_summary(p2_trace, "neural_dbn_meu_phase2_ped"),
        },
    }
    if fig4_path is not None and fig4_meta is not None:
        figures_manifest["fig4_phase2_pedestrian_comparison"] = {
            **_clean_fig_meta(fig4_meta, fig4_path),
            "file_sha256": file_sha256(fig4_path),
        }

    manifest: dict[str, Any] = {
        "stage": "v21_cinema_renders_and_diagnostics" if v21_naming else "stage7_visual_verification_and_phase2_zeroshot",
        "topology": topo_name,
        "phase1_rate_veh_per_s": float(eff_phase1_rate),
        "split_comparator": split_comparator,
        "max_time_s": float(max_time_s),
        "checkpoints": {
            "dbn_path": _to_repo_relative_path(dbn_ckpt, output_dir=out_dir),
            "dbn_sha256": file_sha256(dbn_ckpt),
            "policy_path": _to_repo_relative_path(pol_ckpt, output_dir=out_dir),
            "policy_sha256": file_sha256(pol_ckpt),
        },
        "traces": {
            "phase1_neural_dbn_meu": {
                "path": _to_repo_relative_path(p1_trace_paths["neural_dbn_meu"], output_dir=out_dir),
                "file_sha256": file_sha256(p1_trace_paths["neural_dbn_meu"]),
                **_trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
            },
            "phase1_signal_matched_maxpressure": {
                "path": _to_repo_relative_path(p1_trace_paths["signal_matched_maxpressure"], output_dir=out_dir),
                "file_sha256": file_sha256(p1_trace_paths["signal_matched_maxpressure"]),
                **_trace_binding_summary(p1_maxp_trace, "signal_matched_maxpressure"),
            },
            "phase1_signal_human_realistic": {
                "path": _to_repo_relative_path(p1_trace_paths["signal_human_realistic"], output_dir=out_dir),
                "file_sha256": file_sha256(p1_trace_paths["signal_human_realistic"]),
                **_trace_binding_summary(p1_hum_trace, "signal_human_realistic"),
            },
            "phase2_neural_dbn_meu_ped": {
                "path": _to_repo_relative_path(p2_trace_path, output_dir=out_dir),
                "file_sha256": file_sha256(p2_trace_path),
                **_trace_binding_summary(p2_trace, "neural_dbn_meu_phase2_ped"),
            },
        },
        "phase2_zeroshot_benchmark": (
            {
                "results_path": _to_repo_relative_path(p2_results_path, output_dir=out_dir),
                "results_sha256": p2_results_sha,
                "summary_by_policy": p2_results["summary_by_policy"],
                "paired_vs_neural_dbn_meu": p2_results["paired_vs_neural_dbn_meu"],
            }
            if (p2_results is not None and p2_results_path is not None)
            else None
        ),
        "figures": figures_manifest,
        "blender_videos": blender_manifest_entries,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }

    manifest_path = out_dir / manifest_filename
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(
            f"\n[Stage 7 DONE] Manifest written to {manifest_path} "
            f"(sha={file_sha256(manifest_path)[:12]}, total={manifest['total_wall_s']:.1f}s)",
            flush=True,
        )
    return manifest


def _load_preregistered_trace_and_snapshots(
    trace_path: Path | str,
    snapshots_path: Path | str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Load a pre-registered trace JSON and optional `{snapshots, trace_sha256}` DBN snapshot bundle."""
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
    raw_sn = json.loads(sp.read_text(encoding="utf-8"))
    if isinstance(raw_sn, dict):
        sn_sha = str(raw_sn.get("trace_sha256", ""))
        if sn_sha and sn_sha != str(trace_dict["trace_sha256"]):
            msg = (
                f"Pre-registered DBN snapshots trace_sha256 mismatch for {sp}: "
                f"snapshots={sn_sha} != trace={trace_dict['trace_sha256']}"
            )
            logger.error(msg)
            raise ValueError(msg)
        snaps = raw_sn.get("snapshots")
    else:
        snaps = raw_sn
    if not isinstance(snaps, list) or not snaps:
        msg = f"Pre-registered DBN snapshots file is empty or malformed: {sp}"
        logger.error(msg)
        raise ValueError(msg)
    return trace_dict, snaps


def _assert_manifest_paths_portable(payload: Any, *, label: str = "manifest") -> None:
    """Recursively verify that no serialized string contains host-absolute or worktree paths."""
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            _assert_manifest_paths_portable(v, label=f"{label}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            _assert_manifest_paths_portable(item, label=f"{label}[{idx}]")
    elif isinstance(payload, str):
        if "/Users/" in payload or _WORKTREE_MARKER in payload:
            msg = f"Non-portable absolute/worktree path leaked into {label}: {payload!r}"
            logger.error(msg)
            raise ValueError(msg)


def run_v22_preregistered_pipeline(
    *,
    eval_dir: Path | str = "outputs/nextgen/eval_v22",
    output_dir: Path | str = "outputs/nextgen/viz_v22",
    dbn_checkpoint: Path | str = "outputs/nextgen/models/dbn_updater_v22.pt",
    policy_checkpoint: Path | str = "outputs/nextgen/models/weaving_policy_v22.pt",
    blender_fps: int = 24,
    blender_clip_s: float = 24.0,
    blender_res_x: int = 1280,
    blender_res_y: int = 720,
    blender_samples: int = 24,
    enable_hud: bool = True,
    skip_figures: bool = False,
    skip_blender: bool = False,
    only_videos: Sequence[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate V2.2 300-DPI diagnostic figures & 5 24s Blender 4.5 Cinema MP4s from pre-registered eval_v22 traces."""
    from nextgen.viz.render_realworld_cinema import run_realworld_cinema

    t_all = time.perf_counter()
    eval_root = Path(eval_dir).expanduser().resolve()
    traces_root = eval_root / "traces"
    out_dir = Path(output_dir).expanduser().resolve()
    figs_dir = out_dir / "figures"
    blender_dir = out_dir / "blender"
    for d in (out_dir, figs_dir, blender_dir):
        d.mkdir(parents=True, exist_ok=True)

    dbn_ckpt, dbn_meta = _resolve_checkpoint_and_meta(dbn_checkpoint, require_meta=True)
    pol_ckpt, pol_meta = _resolve_checkpoint_and_meta(policy_checkpoint, require_meta=True)

    topo_spec = ALL_TOPOLOGIES["unseen_grid3x3_asym"]
    network = topo_spec.build_network()

    # Exact pre-registered raw trace & DBN snapshot paths (ZERO re-rolling cherry-picks!)
    p_hd_pure = traces_root / "unseen_grid3x3_asym_high_density_seed5010_neural_dbn_pure.json"
    p_hd_pure_sn = traces_root / "unseen_grid3x3_asym_high_density_seed5010_neural_dbn_pure_dbn_snapshots.json"
    p_hd_maxp = traces_root / "unseen_grid3x3_asym_high_density_seed5010_signal_matched_maxpressure.json"
    p_p2_meu = traces_root / "phase2_unseen_grid3x3_asym_seed5000_neural_dbn_meu.json"
    p_p2_meu_sn = traces_root / "phase2_unseen_grid3x3_asym_seed5000_neural_dbn_meu_dbn_snapshots.json"
    p_sl_meu = traces_root / "saltlake2_udot_W4_neural_dbn_meu.json"
    p_sl_meu_sn = traces_root / "saltlake2_udot_W4_neural_dbn_meu_dbn_snapshots.json"
    p_s5000_pure = traces_root / "unseen_grid3x3_asym_seed5000_neural_dbn_pure.json"
    p_s5000_maxp = traces_root / "unseen_grid3x3_asym_seed5000_signal_matched_maxpressure.json"
    p_s5000_hum = traces_root / "unseen_grid3x3_asym_seed5000_signal_human_realistic.json"
    p_fig4_src = eval_root / "fig4_phase2_pedestrian_comparison_v22.png"
    p_p2_n10_json = eval_root / "phase2_v22_n10_results.json"

    tr_hd_pure, sn_hd_pure = _load_preregistered_trace_and_snapshots(p_hd_pure, p_hd_pure_sn)
    tr_hd_maxp, _ = _load_preregistered_trace_and_snapshots(p_hd_maxp)
    tr_p2_meu, sn_p2_meu = _load_preregistered_trace_and_snapshots(p_p2_meu, p_p2_meu_sn)
    tr_sl_meu, _ = _load_preregistered_trace_and_snapshots(p_sl_meu, p_sl_meu_sn)
    tr_s5000_pure, _ = _load_preregistered_trace_and_snapshots(p_s5000_pure)
    tr_s5000_maxp, _ = _load_preregistered_trace_and_snapshots(p_s5000_maxp)
    tr_s5000_hum, _ = _load_preregistered_trace_and_snapshots(p_s5000_hum)

    assert tr_hd_pure["cohort_sha256"] == tr_hd_maxp["cohort_sha256"], "High-density seed 5010 cohort mismatch!"
    assert tr_s5000_pure["cohort_sha256"] == tr_s5000_maxp["cohort_sha256"] == tr_s5000_hum["cohort_sha256"]

    manifest_path = out_dir / "viz_v22_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    figures_manifest: dict[str, Any] = dict(existing_manifest.get("figures") or {})
    if not skip_figures:
        if verbose:
            print("\n[V2.2 Viz | Figures] Generating 4 publication-grade 300-DPI diagnostic figures...", flush=True)
        dbn_model, _ = load_trained_dbn(dbn_ckpt, dbn_meta, verify_sha256=True, device="cpu")
        pol_model, _ = load_trained_policy(pol_ckpt, pol_meta, verify_sha256=True, device="cpu")

        # Exact deterministic replay for Fig 2 live DBN snapshot + Fig 3 Phase 1 50 Hz clearance audit
        p1_dem = generate_random_demand(network, seed=5000, duration_s=90.0, arrival_rate_veh_per_s=0.80)
        assert p1_dem.cohort_sha256 == tr_s5000_pure["cohort_sha256"]
        p1_obs = _InspectingDBNCoordinator(
            dbn_model,
            pol_model,
            mode="pure",
            ablation="none",
            meu_config=MEUConfig(),
            deterministic=True,
            record_snapshots=False,
            device="cpu",
        )
        tr_p1_rep, aud_p1 = _run_phase1_traced_episode(
            network,
            p1_dem,
            policy_name="neural_dbn_pure",
            controller=p1_obs,
            signal_mode="none",
            max_time_s=420.0,
        )
        if tr_p1_rep["trace_sha256"] != tr_s5000_pure["trace_sha256"]:
            raise RuntimeError(
                f"Phase 1 seed5000 pure replay sha mismatch: {tr_p1_rep['trace_sha256']} != {tr_s5000_pure['trace_sha256']}"
            )
        p1_dbn_moment = dict(p1_obs.best_dbn_moment or {})
        p1_dbn_moment["trace_sha256"] = str(tr_s5000_pure["trace_sha256"])

        # Exact deterministic replay for Fig 3 Phase 2 50 Hz veh-ped clearance audit
        p2_dem = generate_random_demand(network, seed=5000, duration_s=75.0, arrival_rate_veh_per_s=0.75)
        p2_peds = generate_pedestrian_demand(network, seed=5000, duration_s=75.0, arrival_rate_per_junction_s=0.15)
        assert p2_dem.cohort_sha256 == tr_p2_meu["cohort_sha256"]
        assert p2_peds.ped_cohort_sha256 == tr_p2_meu["ped_cohort_sha256"]
        p2_ctrl = EmergentDBNCoordinator(
            dbn_model,
            pol_model,
            mode="meu",
            ablation="none",
            meu_config=MEUConfig(),
            deterministic=True,
            record_snapshots=False,
            device="cpu",
        )
        _, tr_p2_rep, aud_p2 = run_phase2_episode_with_audit(
            network,
            p2_dem,
            p2_peds,
            policy_name="neural_dbn_meu",
            controller=p2_ctrl,
            signal_mode="none",
            ped_mode="lightless_curb_assertive",
            max_time_s=420.0,
            record_trace=True,
        )
        assert tr_p2_rep is not None
        if tr_p2_rep["trace_sha256"] != tr_p2_meu["trace_sha256"]:
            raise RuntimeError(
                f"Phase 2 seed5000 meu replay sha mismatch: {tr_p2_rep['trace_sha256']} != {tr_p2_meu['trace_sha256']}"
            )

        fig1_path = figs_dir / "fig1_upstream_weaving_spacetime_v22.png"
        fig1_meta = plot_fig1_upstream_weaving_spacetime(
            network,
            tr_s5000_pure,
            tr_s5000_maxp,
            tr_s5000_hum,
            fig1_path,
            dbn_label="Lightless Neural-DBN v2.2 (Pure)",
        )
        fig2_path = figs_dir / "fig2_dbn_structure_and_posteriors_v22.png"
        fig2_meta = plot_fig2_dbn_structure_and_posteriors(
            network,
            p1_dbn_moment,
            fig2_path,
            title_suffix="V2.2 Pure Policy",
        )
        fig3_path = figs_dir / "fig3_worst_case_clearance_audit_v22.png"
        fig3_meta = plot_fig3_worst_case_clearance_audit(
            network,
            tr_s5000_pure,
            aud_p1,
            tr_p2_meu,
            aud_p2,
            fig3_path,
            phase1_label="Phase 1 (V2.2 Pure)",
            phase2_label="Phase 2 (V2.2 Learned Peds)",
        )
        if not p_fig4_src.is_file():
            raise FileNotFoundError(f"Missing pre-generated Fig 4 at {p_fig4_src}")
        fig4_path = figs_dir / "fig4_phase2_pedestrian_comparison_v22.png"
        shutil.copy2(p_fig4_src, fig4_path)
        assert file_sha256(fig4_path) == file_sha256(p_fig4_src)

        def _clean_fig_meta_v22(meta: Mapping[str, Any], fp: Path) -> dict[str, Any]:
            out_m = dict(meta)
            out_m["figure_path"] = _to_repo_relative_path(fp, output_dir=out_dir)
            return out_m

        figures_manifest = {
            "fig1_upstream_weaving_spacetime_v22": {
                **_clean_fig_meta_v22(fig1_meta, fig1_path),
                "file_sha256": file_sha256(fig1_path),
                "size_bytes": int(fig1_path.stat().st_size),
                "bound_metrics": _trace_binding_summary(tr_s5000_pure, "neural_dbn_pure"),
            },
            "fig2_dbn_structure_and_posteriors_v22": {
                **_clean_fig_meta_v22(fig2_meta, fig2_path),
                "file_sha256": file_sha256(fig2_path),
                "size_bytes": int(fig2_path.stat().st_size),
                "bound_metrics": _trace_binding_summary(tr_s5000_pure, "neural_dbn_pure"),
            },
            "fig3_worst_case_clearance_audit_v22": {
                **_clean_fig_meta_v22(fig3_meta, fig3_path),
                "file_sha256": file_sha256(fig3_path),
                "size_bytes": int(fig3_path.stat().st_size),
                "phase1_bound_metrics": _trace_binding_summary(tr_s5000_pure, "neural_dbn_pure"),
                "phase2_bound_metrics": _trace_binding_summary(tr_p2_meu, "neural_dbn_meu_phase2_ped"),
            },
            "fig4_phase2_pedestrian_comparison_v22": {
                "figure_path": _to_repo_relative_path(fig4_path, output_dir=out_dir),
                "source_figure_path": _to_repo_relative_path(p_fig4_src, output_dir=out_dir),
                "results_json_path": _to_repo_relative_path(p_p2_n10_json, output_dir=out_dir),
                "results_json_sha256": file_sha256(p_p2_n10_json),
                "file_sha256": file_sha256(fig4_path),
                "size_bytes": int(fig4_path.stat().st_size),
            },
        }
        if verbose:
            for fp in (fig1_path, fig2_path, fig3_path, fig4_path):
                print(f"  Saved {fp.name} ({fp.stat().st_size / 1024:.1f} KB, sha={file_sha256(fp)[:12]})", flush=True)

    blender_manifest_entries: dict[str, Any] = dict(existing_manifest.get("blender_videos") or {})
    selected_vids = set(only_videos) if only_videos else {
        "phase1_pure_approach",
        "phase1_pure_corridor",
        "phase1_maxpressure_vs_pure_split",
        "phase2_pedestrians",
        "realworld_saltlake_rush",
    }

    if not skip_blender:
        bmod = load_blender_render_engine()
        shared_scene_sig = build_blender_city_scene(network, is_signal_free=False)
        shared_scene_free = dict(shared_scene_sig)
        shared_scene_free["is_signal_free"] = True
        shared_scene_free["signals"] = []
        shared_scene_free["stop_bars"] = []

        # --- Video 1: Phase 1 High-Density Pure Policy Approach Weaving ---
        if "phase1_pure_approach" in selected_vids:
            v1_pkg_path = blender_dir / "v22_phase1_pure_approach_package.json"
            v1_pkg = export_nextgen_blender_package(
                tr_hd_pure,
                network,
                dbn_snapshots=sn_hd_pure,
                config=NextGenBlenderExportConfig(
                    target_fps=blender_fps,
                    clip_duration_s=blender_clip_s,
                    camera_mode="approach",
                    include_dbn_arcs=True,
                    min_dbn_omega=0.35,
                    max_dbn_arcs_per_frame=6,
                    is_signal_free=True,
                    is_av_fleet=True,
                    policy_name="neural_dbn_pure",
                ),
                city_scene_override=shared_scene_free,
                output_json_path=v1_pkg_path,
            )
            assert v1_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
            assert v1_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
            v1_work = blender_dir / "_work_v22_v1_approach"
            shutil.rmtree(v1_work, ignore_errors=True)
            v1_mp4 = blender_dir / "v22_phase1_pure_approach_24s.mp4"
            if verbose:
                print(
                    f"\n[V2.2 Video 1/5] {v1_mp4.name} | junc={v1_pkg['hero_focus']['junction_id']} "
                    f"win=[{v1_pkg['t_start_s']:.1f}s..{v1_pkg['t_end_s']:.1f}s] ({v1_pkg['frame_count']} frames)...",
                    flush=True,
                )
            v1_man = render_single_clip_with_hud(
                bmod,
                v1_pkg_path,
                v1_pkg,
                v1_mp4,
                v1_work,
                camera_preset="cinematic_approach_weave",
                res_x=blender_res_x,
                res_y=blender_res_y,
                fps=blender_fps,
                samples=blender_samples,
                show_dbn_arcs=True,
                enable_hud=enable_hud,
                policy_label="Lightless Neural-DBN v2.2 (Pure Policy)",
                scenario_label="Unseen 3x3 High-Density (1.20/s) · seed 5010 · 4,320 veh/h demand",
            )
            v1_qa = _extract_named_qa_frames(
                bmod, v1_mp4, blender_dir, "qa_v22_phase1_pure_approach", int(v1_pkg["frame_count"]), 6, manifest_root_dir=out_dir
            )
            shutil.rmtree(v1_work, ignore_errors=True)
            blender_manifest_entries["phase1_pure_approach"] = {
                "trace_path": _to_repo_relative_path(p_hd_pure, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_hd_pure),
                "snapshots_path": _to_repo_relative_path(p_hd_pure_sn, output_dir=out_dir),
                "snapshots_file_sha256": file_sha256(p_hd_pure_sn),
                "video_path": _to_repo_relative_path(v1_mp4, output_dir=out_dir),
                "video_sha256": file_sha256(v1_mp4),
                "video_size_bytes": int(v1_mp4.stat().st_size),
                "package_path": _to_repo_relative_path(v1_pkg_path, output_dir=out_dir),
                "package_sha256": file_sha256(v1_pkg_path),
                "camera_preset": "cinematic_approach_weave",
                "hud_enabled": bool(enable_hud),
                "resolution": [blender_res_x, blender_res_y],
                "fps": blender_fps,
                "frame_count": int(v1_pkg["frame_count"]),
                "window_s": [v1_pkg["t_start_s"], v1_pkg["t_end_s"]],
                "hero_junction_id": v1_pkg["hero_focus"]["junction_id"],
                "show_dbn_arcs": True,
                "render_wall_s": v1_man["video_render_s"],
                "gpu_backend": v1_man["gpu_backend"],
                "fidelity_audit": v1_pkg["fidelity_audit"],
                "audit_binding": v1_pkg["audit_binding"],
                "qa_frames": v1_qa,
            }

        # --- Video 2: Phase 1 High-Density Pure Policy Interior Corridor Overview ---
        if "phase1_pure_corridor" in selected_vids:
            v2_pkg_path = blender_dir / "v22_phase1_pure_corridor_package.json"
            v2_pkg = export_nextgen_blender_package(
                tr_hd_pure,
                network,
                dbn_snapshots=sn_hd_pure,
                config=NextGenBlenderExportConfig(
                    target_fps=blender_fps,
                    clip_duration_s=blender_clip_s,
                    camera_mode="corridor",
                    include_dbn_arcs=True,
                    min_dbn_omega=0.35,
                    max_dbn_arcs_per_frame=18,
                    dbn_arc_radius_m=165.0,
                    is_signal_free=True,
                    is_av_fleet=True,
                    policy_name="neural_dbn_pure",
                ),
                city_scene_override=shared_scene_free,
                output_json_path=v2_pkg_path,
            )
            assert v2_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
            assert v2_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
            assert bool(v2_pkg["hero_focus"].get("is_interior_arterial")) is True
            v2_work = blender_dir / "_work_v22_v2_corridor"
            shutil.rmtree(v2_work, ignore_errors=True)
            v2_mp4 = blender_dir / "v22_phase1_pure_corridor_24s.mp4"
            if verbose:
                print(
                    f"\n[V2.2 Video 2/5] {v2_mp4.name} | juncs={v2_pkg['hero_focus'].get('corridor_junction_ids')} "
                    f"win=[{v2_pkg['t_start_s']:.1f}s..{v2_pkg['t_end_s']:.1f}s] ({v2_pkg['frame_count']} frames)...",
                    flush=True,
                )
            v2_man = render_single_clip_with_hud(
                bmod,
                v2_pkg_path,
                v2_pkg,
                v2_mp4,
                v2_work,
                camera_preset="city_corridor_overview",
                res_x=blender_res_x,
                res_y=blender_res_y,
                fps=blender_fps,
                samples=blender_samples,
                show_dbn_arcs=True,
                enable_hud=enable_hud,
                policy_label="Multi-Intersection Neural-DBN v2.2 (Pure)",
                scenario_label="Unseen 3x3 High-Density (1.20/s) · seed 5010",
            )
            v2_qa = _extract_named_qa_frames(
                bmod, v2_mp4, blender_dir, "qa_v22_phase1_pure_corridor", int(v2_pkg["frame_count"]), 6, manifest_root_dir=out_dir
            )
            shutil.rmtree(v2_work, ignore_errors=True)
            blender_manifest_entries["phase1_pure_corridor"] = {
                "trace_path": _to_repo_relative_path(p_hd_pure, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_hd_pure),
                "snapshots_path": _to_repo_relative_path(p_hd_pure_sn, output_dir=out_dir),
                "snapshots_file_sha256": file_sha256(p_hd_pure_sn),
                "video_path": _to_repo_relative_path(v2_mp4, output_dir=out_dir),
                "video_sha256": file_sha256(v2_mp4),
                "video_size_bytes": int(v2_mp4.stat().st_size),
                "package_path": _to_repo_relative_path(v2_pkg_path, output_dir=out_dir),
                "package_sha256": file_sha256(v2_pkg_path),
                "camera_preset": "city_corridor_overview",
                "hud_enabled": bool(enable_hud),
                "resolution": [blender_res_x, blender_res_y],
                "fps": blender_fps,
                "frame_count": int(v2_pkg["frame_count"]),
                "window_s": [v2_pkg["t_start_s"], v2_pkg["t_end_s"]],
                "corridor_junction_ids": v2_pkg["hero_focus"].get("corridor_junction_ids"),
                "is_interior_arterial": bool(v2_pkg["hero_focus"].get("is_interior_arterial", False)),
                "show_dbn_arcs": True,
                "render_wall_s": v2_man["video_render_s"],
                "gpu_backend": v2_man["gpu_backend"],
                "fidelity_audit": v2_pkg["fidelity_audit"],
                "audit_binding": v2_pkg["audit_binding"],
                "qa_frames": v2_qa,
            }

        # --- Video 3: Synchronized Split-Screen (Adaptive Max-Pressure vs Pure Policy) ---
        if "phase1_maxpressure_vs_pure_split" in selected_vids:
            sp_focus = select_synchronized_split_window(
                tr_hd_maxp,
                tr_hd_pure,
                network,
                shared_scene_free,
                clip_duration_s=blender_clip_s,
                aerial_standoff_m=48.0,
                aerial_height_m=35.0,
            )
            assert bool(sp_focus.get("foreground_approach_has_gyr")) is True
            sp_jid = str(sp_focus["junction_id"])
            sp_t0 = float(sp_focus["recommended_window"]["t_start_s"])
            sp_t1 = float(sp_focus["recommended_window"]["t_end_s"])

            l_pkg_path = blender_dir / "v22_split_left_maxpressure_package.json"
            r_pkg_path = blender_dir / "v22_split_right_pure_package.json"
            l_pkg = export_nextgen_blender_package(
                tr_hd_maxp,
                network,
                dbn_snapshots=None,
                config=NextGenBlenderExportConfig(
                    target_fps=blender_fps,
                    clip_duration_s=blender_clip_s,
                    t_start_s=sp_t0,
                    t_end_s=sp_t1,
                    focus_junction_id=sp_jid,
                    camera_mode="split",
                    include_dbn_arcs=False,
                    is_signal_free=False,
                    is_av_fleet=True,
                    policy_name="signal_matched_maxpressure",
                ),
                city_scene_override=shared_scene_sig,
                hero_focus_override=sp_focus,
                output_json_path=l_pkg_path,
            )
            r_pkg = export_nextgen_blender_package(
                tr_hd_pure,
                network,
                dbn_snapshots=sn_hd_pure,
                config=NextGenBlenderExportConfig(
                    target_fps=blender_fps,
                    clip_duration_s=blender_clip_s,
                    t_start_s=sp_t0,
                    t_end_s=sp_t1,
                    focus_junction_id=sp_jid,
                    camera_mode="split",
                    include_dbn_arcs=True,
                    min_dbn_omega=0.35,
                    max_dbn_arcs_per_frame=5,
                    is_signal_free=True,
                    is_av_fleet=True,
                    policy_name="neural_dbn_pure",
                ),
                city_scene_override=shared_scene_free,
                hero_focus_override=sp_focus,
                output_json_path=r_pkg_path,
            )
            assert l_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
            assert l_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
            assert r_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
            assert r_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
            assert l_pkg["frame_count"] == r_pkg["frame_count"]
            assert l_pkg["audit_binding"]["cohort_sha256"] == r_pkg["audit_binding"]["cohort_sha256"]

            half_w = blender_res_x // 2
            v3_work = blender_dir / "_work_v22_v3_split"
            shutil.rmtree(v3_work, ignore_errors=True)
            v3_l_dir = v3_work / "left"
            v3_r_dir = v3_work / "right"
            v3_c_dir = v3_work / "comp_frames"
            v3_mp4 = blender_dir / "v22_phase1_maxpressure_vs_pure_split_24s.mp4"
            half_cfg = bmod.BlenderRenderConfig(
                camera_preset="split_screen_twin",
                resolution_x=half_w,
                resolution_y=blender_res_y,
                vertical_fov_lock_16_9=True,
                samples=blender_samples,
                still_samples=max(blender_samples, 32),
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
                    f"\n[V2.2 Video 3/5] {v3_mp4.name} | junc={sp_jid} win=[{sp_t0:.1f}s..{sp_t1:.1f}s] "
                    f"gyr={sp_focus['foreground_approach_has_gyr']} ({l_pkg['frame_count']} frames @ 2x{half_w}x{blender_res_y})...",
                    flush=True,
                )
            v3_l_man = bmod.render_blender_scene(
                l_pkg_path,
                v3_l_dir,
                config=bmod.BlenderRenderConfig(
                    **{**half_cfg.__dict__, "frames_png_dir": str(v3_l_dir / "frames"), "show_dbn_arcs": False}
                ),
            )
            v3_r_man = bmod.render_blender_scene(
                r_pkg_path,
                v3_r_dir,
                config=bmod.BlenderRenderConfig(
                    **{**half_cfg.__dict__, "frames_png_dir": str(v3_r_dir / "frames"), "show_dbn_arcs": True}
                ),
            )
            m_l = tr_hd_maxp["metrics"]
            m_r = tr_hd_pure["metrics"]
            l_cols = int(m_l.get("collision_pairs", 0)) + int(m_l.get("ped_collision_pairs", 0))
            r_cols = int(m_r.get("collision_pairs", 0)) + int(m_r.get("ped_collision_pairs", 0))
            compose_split_screen_sequence(
                v3_l_dir / "frames",
                v3_r_dir / "frames",
                v3_c_dir,
                left_label="Adaptive Max-Pressure Signals",
                right_label="Lightless Neural-DBN v2.2 (Pure)",
                subtitle_left=f"Ep. Delay {m_l['mean_delay_all_s']:.1f}s | Nonstop {100*m_l['nonstop_rate']:.0f}% | {l_cols} Cols",
                subtitle_right=f"Ep. Delay {m_r['mean_delay_all_s']:.1f}s | Nonstop {100*m_r['nonstop_rate']:.0f}% | {r_cols} Cols",
                left_hud_timeline=l_pkg["hud_timeline"] if enable_hud else None,
                right_hud_timeline=r_pkg["hud_timeline"] if enable_hud else None,
            )
            bmod.encode_png_sequence_to_mp4(
                v3_c_dir, v3_mp4, fps=blender_fps, resolution_x=blender_res_x, resolution_y=blender_res_y
            )
            v3_qa = _extract_named_qa_frames(
                bmod, v3_mp4, blender_dir, "qa_v22_phase1_split", int(l_pkg["frame_count"]), 6, manifest_root_dir=out_dir
            )
            shutil.rmtree(v3_work, ignore_errors=True)
            blender_manifest_entries["phase1_maxpressure_vs_pure_split"] = {
                "left_trace_path": _to_repo_relative_path(p_hd_maxp, output_dir=out_dir),
                "left_trace_file_sha256": file_sha256(p_hd_maxp),
                "right_trace_path": _to_repo_relative_path(p_hd_pure, output_dir=out_dir),
                "right_trace_file_sha256": file_sha256(p_hd_pure),
                "trace_file_sha256": file_sha256(p_hd_pure),
                "right_snapshots_path": _to_repo_relative_path(p_hd_pure_sn, output_dir=out_dir),
                "right_snapshots_file_sha256": file_sha256(p_hd_pure_sn),
                "video_path": _to_repo_relative_path(v3_mp4, output_dir=out_dir),
                "video_sha256": file_sha256(v3_mp4),
                "video_size_bytes": int(v3_mp4.stat().st_size),
                "left_package_path": _to_repo_relative_path(l_pkg_path, output_dir=out_dir),
                "left_package_sha256": file_sha256(l_pkg_path),
                "right_package_path": _to_repo_relative_path(r_pkg_path, output_dir=out_dir),
                "right_package_sha256": file_sha256(r_pkg_path),
                "split_comparator": "signal_matched_maxpressure",
                "right_show_dbn_arcs": True,
                "foreground_approach_has_gyr": True,
                "camera_preset": "split_screen_twin",
                "hud_enabled": bool(enable_hud),
                "resolution": [blender_res_x, blender_res_y],
                "fps": blender_fps,
                "frame_count": int(l_pkg["frame_count"]),
                "window_s": [l_pkg["t_start_s"], l_pkg["t_end_s"]],
                "hero_junction_id": sp_jid,
                "cohort_sha256_matched": True,
                "render_wall_s": round(float(v3_l_man["video_render_s"]) + float(v3_r_man["video_render_s"]), 2),
                "gpu_backend": v3_r_man["gpu_backend"],
                "left_fidelity_audit": l_pkg["fidelity_audit"],
                "right_fidelity_audit": r_pkg["fidelity_audit"],
                "left_audit_binding": l_pkg["audit_binding"],
                "right_audit_binding": r_pkg["audit_binding"],
                "audit_binding": r_pkg["audit_binding"],
                "qa_frames": v3_qa,
            }

        # --- Video 4: Phase 2 Learned Pedestrians ---
        if "phase2_pedestrians" in selected_vids:
            v4_pkg_path = blender_dir / "v22_phase2_pedestrians_package.json"
            v4_pkg = export_nextgen_blender_package(
                tr_p2_meu,
                network,
                dbn_snapshots=sn_p2_meu,
                config=NextGenBlenderExportConfig(
                    target_fps=blender_fps,
                    clip_duration_s=blender_clip_s,
                    camera_mode="approach",
                    include_dbn_arcs=True,
                    min_dbn_omega=0.25,
                    max_dbn_arcs_per_frame=8,
                    is_signal_free=True,
                    is_av_fleet=True,
                    prefer_pedestrians=True,
                    aerial_standoff_m=40.0,
                    aerial_height_m=34.0,
                    policy_name="neural_dbn_meu_phase2_ped",
                ),
                city_scene_override=shared_scene_free,
                output_json_path=v4_pkg_path,
            )
            assert v4_pkg["fidelity_audit"]["max_pos_err_m"] == 0.0
            assert v4_pkg["fidelity_audit"]["max_ped_pos_err_m"] == 0.0
            assert v4_pkg["fidelity_audit"]["max_dim_err_m"] == 0.0
            v4_work = blender_dir / "_work_v22_v4_peds"
            shutil.rmtree(v4_work, ignore_errors=True)
            v4_mp4 = blender_dir / "v22_phase2_pedestrians_24s.mp4"
            if verbose:
                print(
                    f"\n[V2.2 Video 4/5] {v4_mp4.name} | junc={v4_pkg['hero_focus']['junction_id']} "
                    f"win=[{v4_pkg['t_start_s']:.1f}s..{v4_pkg['t_end_s']:.1f}s] "
                    f"({v4_pkg['frame_count']} frames, {len(v4_pkg['pedestrians'])} peds)...",
                    flush=True,
                )
            v4_man = render_single_clip_with_hud(
                bmod,
                v4_pkg_path,
                v4_pkg,
                v4_mp4,
                v4_work,
                camera_preset="cinematic_approach_weave",
                res_x=blender_res_x,
                res_y=blender_res_y,
                fps=blender_fps,
                samples=blender_samples,
                show_dbn_arcs=True,
                enable_hud=enable_hud,
                policy_label="Lightless Neural-DBN v2.2 + Learned Pedestrians",
                scenario_label="Unseen 3x3 Pedestrians · seed 5000",
            )
            v4_qa = _extract_named_qa_frames(
                bmod, v4_mp4, blender_dir, "qa_v22_phase2_pedestrians", int(v4_pkg["frame_count"]), 6, manifest_root_dir=out_dir
            )
            shutil.rmtree(v4_work, ignore_errors=True)
            blender_manifest_entries["phase2_pedestrians"] = {
                "trace_path": _to_repo_relative_path(p_p2_meu, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_p2_meu),
                "snapshots_path": _to_repo_relative_path(p_p2_meu_sn, output_dir=out_dir),
                "snapshots_file_sha256": file_sha256(p_p2_meu_sn),
                "video_path": _to_repo_relative_path(v4_mp4, output_dir=out_dir),
                "video_sha256": file_sha256(v4_mp4),
                "video_size_bytes": int(v4_mp4.stat().st_size),
                "package_path": _to_repo_relative_path(v4_pkg_path, output_dir=out_dir),
                "package_sha256": file_sha256(v4_pkg_path),
                "camera_preset": "cinematic_approach_weave",
                "hud_enabled": bool(enable_hud),
                "resolution": [blender_res_x, blender_res_y],
                "fps": blender_fps,
                "frame_count": int(v4_pkg["frame_count"]),
                "window_s": [v4_pkg["t_start_s"], v4_pkg["t_end_s"]],
                "hero_junction_id": v4_pkg["hero_focus"]["junction_id"],
                "show_dbn_arcs": True,
                "pedestrian_count": len(v4_pkg["pedestrians"]),
                "render_wall_s": v4_man["video_render_s"],
                "gpu_backend": v4_man["gpu_backend"],
                "fidelity_audit": v4_pkg["fidelity_audit"],
                "audit_binding": v4_pkg["audit_binding"],
                "qa_frames": v4_qa,
            }

        # --- Video 5: Real-World Salt Lake City 400S UDOT W4 ---
        if "realworld_saltlake_rush" in selected_vids:
            if verbose:
                print("\n[V2.2 Video 5/5] v22_realworld_saltlake_rush_24s.mp4 (Salt Lake 400S UDOT W4)...", flush=True)
            v5_res = run_realworld_cinema(
                benchmark_id="saltlake2_udot",
                window_idx=4,
                dbn_checkpoint=dbn_ckpt,
                policy_checkpoint=pol_ckpt,
                output_dir=out_dir,
                clip_duration_s=blender_clip_s,
                fps=blender_fps,
                res_x=blender_res_x,
                res_y=blender_res_y,
                samples=blender_samples,
                camera_preset="cinematic_approach_weave",
                enable_hud=enable_hud,
                reuse_trace=True,
                trace_path_override=p_sl_meu,
                snapshots_path_override=p_sl_meu_sn,
                version_tag="v22",
                min_dbn_omega=0.45,
                max_dbn_arcs_per_frame=6,
                verbose=verbose,
            )
            _assert_manifest_paths_portable(v5_res, label="realworld_cinema_manifest_v22")
            blender_manifest_entries["realworld_saltlake_rush"] = v5_res

    manifest: dict[str, Any] = {
        "stage": "v22_cinema_renders_and_diagnostics",
        "version_tag": "v22",
        "preregistered_eval_dir": _to_repo_relative_path(eval_root / "v22_benchmark_results.json", output_dir=out_dir).rsplit("/", 1)[0],
        "checkpoints": {
            "dbn_path": _to_repo_relative_path(dbn_ckpt, output_dir=out_dir),
            "dbn_sha256": file_sha256(dbn_ckpt),
            "policy_path": _to_repo_relative_path(pol_ckpt, output_dir=out_dir),
            "policy_sha256": file_sha256(pol_ckpt),
        },
        "traces": {
            "unseen_grid3x3_asym_high_density_seed5010_neural_dbn_pure": {
                "path": _to_repo_relative_path(p_hd_pure, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_hd_pure),
                **_trace_binding_summary(tr_hd_pure, "neural_dbn_pure"),
            },
            "unseen_grid3x3_asym_high_density_seed5010_signal_matched_maxpressure": {
                "path": _to_repo_relative_path(p_hd_maxp, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_hd_maxp),
                **_trace_binding_summary(tr_hd_maxp, "signal_matched_maxpressure"),
            },
            "phase2_unseen_grid3x3_asym_seed5000_neural_dbn_meu": {
                "path": _to_repo_relative_path(p_p2_meu, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_p2_meu),
                **_trace_binding_summary(tr_p2_meu, "neural_dbn_meu_phase2_ped"),
            },
            "saltlake2_udot_W4_neural_dbn_meu": {
                "path": _to_repo_relative_path(p_sl_meu, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_sl_meu),
                **_trace_binding_summary(tr_sl_meu, "neural_dbn_meu"),
            },
            "unseen_grid3x3_asym_seed5000_neural_dbn_pure": {
                "path": _to_repo_relative_path(p_s5000_pure, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_s5000_pure),
                **_trace_binding_summary(tr_s5000_pure, "neural_dbn_pure"),
            },
            "unseen_grid3x3_asym_seed5000_signal_matched_maxpressure": {
                "path": _to_repo_relative_path(p_s5000_maxp, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_s5000_maxp),
                **_trace_binding_summary(tr_s5000_maxp, "signal_matched_maxpressure"),
            },
            "unseen_grid3x3_asym_seed5000_signal_human_realistic": {
                "path": _to_repo_relative_path(p_s5000_hum, output_dir=out_dir),
                "trace_file_sha256": file_sha256(p_s5000_hum),
                **_trace_binding_summary(tr_s5000_hum, "signal_human_realistic"),
            },
        },
        "figures": figures_manifest,
        "blender_videos": blender_manifest_entries,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    _assert_manifest_paths_portable(manifest, label="viz_v22_manifest")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(
            f"\n[V2.2 Viz DONE] Manifest written to {manifest_path} "
            f"(sha={file_sha256(manifest_path)[:12]}, total={manifest['total_wall_s']:.1f}s)",
            flush=True,
        )
    return manifest


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Stage 7 / V2.1 unscripted visual verification & Blender cinema suite.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/nextgen/viz"))
    p.add_argument("--dbn-checkpoint", type=Path, default=Path("outputs/nextgen/models/dbn_updater_stage3.pt"))
    p.add_argument("--policy-checkpoint", type=Path, default=Path("outputs/nextgen/models/weaving_policy_stage4.pt"))
    p.add_argument(
        "--phase1-topology",
        type=str,
        default="unseen_grid3x3_asym",
        choices=("unseen_grid3x3_asym", "unseen_grid3x3_asym_high_density", "unseen_grid4x4_city"),
        help="Zero-shot topology preset ('unseen_grid3x3_asym_high_density' uses 1.20 veh/s on unseen_grid3x3_asym).",
    )
    p.add_argument("--phase1-seed", type=int, default=5000, help="Pre-registered zero-shot seed for Phase 1 & Phase 2 trace.")
    p.add_argument("--phase1-rate", type=float, default=None, help="Override Phase 1 arrival rate (veh/s).")
    p.add_argument("--phase2-veh-rate", type=float, default=0.75, help="Phase 2 vehicle arrival rate (veh/s).")
    p.add_argument("--phase2-ped-rate", type=float, default=0.15, help="Phase 2 pedestrian arrival rate (ped/j/s).")
    p.add_argument(
        "--split-comparator",
        type=str,
        default="signal_matched_maxpressure",
        choices=("signal_matched_maxpressure", "signal_human_realistic"),
        help="Left-pane signal baseline for synchronized split-screen (default: signal_matched_maxpressure).",
    )
    p.add_argument("--max-time-s", type=float, default=420.0)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--clip-duration-s", type=float, default=24.0)
    p.add_argument(
        "--camera-preset",
        type=str,
        default="cinematic_approach_weave",
        choices=(
            "cinematic_approach_weave",
            "city_corridor_overview",
            "intersection_aerial_study",
            "intersection_overhead_angle",
            "city_hero_orbit",
            "intersection_weave_corner",
        ),
    )
    p.add_argument("--no-corridor-overview", action="store_true", help="Skip the multi-intersection corridor overview clip.")
    p.add_argument("--no-hud", action="store_true", help="Disable live trace-grounded telemetry HUD overlay.")
    p.add_argument("--skip-phase2-benchmark", action="store_true", help="Generate seed=5000 Phase 2 trace & fig1..fig3 only.")
    p.add_argument("--v21-naming", action="store_true", help="Use v21_* MP4 names and viz_v21_manifest.json.")
    p.add_argument(
        "--v22-preregistered",
        action="store_true",
        help="Run V2.2 pre-registered pipeline from outputs/nextgen/eval_v22/ traces into outputs/nextgen/viz_v22/.",
    )
    p.add_argument("--eval-dir", type=Path, default=Path("outputs/nextgen/eval_v22"))
    p.add_argument("--skip-figures", action="store_true", help="Skip figure generation in --v22-preregistered mode.")
    p.add_argument(
        "--only-videos",
        nargs="+",
        default=None,
        choices=(
            "phase1_pure_approach",
            "phase1_pure_corridor",
            "phase1_maxpressure_vs_pure_split",
            "phase2_pedestrians",
            "realworld_saltlake_rush",
        ),
        help="Optional subset of V2.2 videos to render in --v22-preregistered mode.",
    )
    p.add_argument("--res-x", type=int, default=1280)
    p.add_argument("--res-y", type=int, default=720)
    p.add_argument("--skip-blender", action="store_true")
    p.add_argument("--reuse-blender", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.v22_preregistered:
        run_v22_preregistered_pipeline(
            eval_dir=args.eval_dir,
            output_dir=args.output_dir if str(args.output_dir) != "outputs/nextgen/viz" else Path("outputs/nextgen/viz_v22"),
            dbn_checkpoint=(
                args.dbn_checkpoint
                if str(args.dbn_checkpoint) != "outputs/nextgen/models/dbn_updater_stage3.pt"
                else Path("outputs/nextgen/models/dbn_updater_v22.pt")
            ),
            policy_checkpoint=(
                args.policy_checkpoint
                if str(args.policy_checkpoint) != "outputs/nextgen/models/weaving_policy_stage4.pt"
                else Path("outputs/nextgen/models/weaving_policy_v22.pt")
            ),
            blender_fps=int(args.fps),
            blender_clip_s=float(args.clip_duration_s),
            blender_res_x=int(args.res_x),
            blender_res_y=int(args.res_y),
            blender_samples=int(args.samples),
            enable_hud=not bool(args.no_hud),
            skip_figures=bool(args.skip_figures),
            skip_blender=bool(args.skip_blender),
            only_videos=args.only_videos,
            verbose=True,
        )
        return 0
    run_stage7_pipeline(
        output_dir=args.output_dir,
        dbn_checkpoint=args.dbn_checkpoint,
        policy_checkpoint=args.policy_checkpoint,
        phase1_topology=str(args.phase1_topology),
        phase1_seed=int(args.phase1_seed),
        phase1_rate=args.phase1_rate,
        phase2_veh_rate=float(args.phase2_veh_rate),
        phase2_ped_rate=float(args.phase2_ped_rate),
        split_comparator=str(args.split_comparator),
        max_time_s=float(args.max_time_s),
        blender_fps=int(args.fps),
        blender_clip_s=float(args.clip_duration_s),
        blender_res_x=int(args.res_x),
        blender_res_y=int(args.res_y),
        blender_samples=int(args.samples),
        camera_preset=str(args.camera_preset),
        include_corridor_overview=not bool(args.no_corridor_overview),
        enable_hud=not bool(args.no_hud),
        skip_phase2_benchmark=bool(args.skip_phase2_benchmark),
        v21_naming=bool(args.v21_naming),
        skip_blender=bool(args.skip_blender),
        reuse_blender=bool(args.reuse_blender),
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
