#!/usr/bin/env python3
"""End-to-end visualization pipeline: 300-DPI diagnostic figures & Blender 4.x cinema renders.

Supports both:
- Fresh zero-shot rollouts + figures + 3D clips (`run_viz_pipeline` / `run_stage7_pipeline`)
- Pre-registered benchmark traces -> 300-DPI figures + 5x24s cinema clips (`run_preregistered_viz_pipeline`)

Every figure, QA frame, and MP4 clip is cryptographically bound to its source `trace_sha256`
and `cohort_sha256` in a portable repo-relative manifest.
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
from nextgen.policy.coordinator import EmergentDBNCoordinator, StepInferenceBundle
from nextgen.policy.meu import MEUConfig
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy
from nextgen.viz.blender_bridge import (
    NextGenBlenderExportConfig,
    load_blender_render_engine,
)
from nextgen.viz.clip_renderer import (
    _build_shared_scenes,
    _render_packaged_single_clip,
    _render_packaged_split_clip,
)
from nextgen.viz.diagnostics_2d import (
    plot_fig1_upstream_weaving_spacetime,
    plot_fig2_dbn_structure_and_posteriors,
    plot_fig3_worst_case_clearance_audit,
    plot_fig4_phase2_pedestrian_comparison,
)
from nextgen.viz.manifest import (
    _assert_manifest_paths_portable,
    _check_reusable_blender_manifest,
    _load_preregistered_trace_and_snapshots,
    _resolve_checkpoint_and_meta,
    _to_repo_relative_path,
    _trace_binding_summary,
)
from nextgen.viz.phase2_zeroshot import (
    Phase2ZeroShotConfig,
    run_phase2_episode_with_audit,
    run_phase2_zeroshot_benchmark,
)
from nextgen.viz.render_realworld_cinema import run_realworld_cinema


# =============================================================================
# Read-Only Observer & Traced Rollout Helpers
# =============================================================================


class InspectingDBNCoordinator(EmergentDBNCoordinator):
    """Read-only observer capturing the richest multi-vehicle DBN crossing snapshot for Fig 2."""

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


_InspectingDBNCoordinator = InspectingDBNCoordinator


def _run_phase1_traced_episode(
    network: RoadNetwork,
    demand: DemandCohort,
    *,
    policy_name: str,
    controller: Any,
    signal_mode: str,
    max_time_s: float = 420.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one vehicle-only episode recording full trace + 50 Hz clearance audit timeline."""
    _ = policy_name  # Stored in manifest by caller; raw trace matches sim.export_trace() bit-for-bit.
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
        step_res = sim.step(controller.act(sim))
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

    return sim.export_trace(), {
        "timeline_t": timeline_t,
        "timeline_veh_clr": timeline_veh_clr,
        "worst_veh_moment": worst_veh_moment,
    }


def _clean_fig_meta(meta: Mapping[str, Any], fig_p: Path, output_dir: Path) -> dict[str, Any]:
    out_m = dict(meta)
    out_m["figure_path"] = _to_repo_relative_path(fig_p, output_dir=output_dir)
    return out_m


# =============================================================================
# Pipeline 1: Fresh Zero-Shot Rollouts -> Figures & Blender Cinema Clips
# =============================================================================


def run_stage7_pipeline(
    *,
    output_dir: Path | str = "outputs/nextgen/viz",
    dbn_checkpoint: Path | str = "outputs/nextgen/models/dbn_updater_v22.pt",
    policy_checkpoint: Path | str = "outputs/nextgen/models/weaving_policy_v22.pt",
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
    """Run unscripted zero-shot rollouts, 300-DPI diagnostic figures, and Blender cinema renders."""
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
        msg = f"Visual verification requires a zero_shot_test topology, got {topo_name!r} ({topo_spec.split!r})."
        logger.error(msg)
        raise ValueError(msg)
    for label, seed_val in [("phase1_seed", phase1_seed), *(("phase2_seed", s) for s in phase2_seeds)]:
        if not (topo_spec.seed_min <= int(seed_val) <= topo_spec.seed_max):
            msg = (
                f"{label}={seed_val} outside pre-registered zero-shot range "
                f"[{topo_spec.seed_min}, {topo_spec.seed_max}] for {topo_name!r}."
            )
            logger.error(msg)
            raise ValueError(msg)

    out_dir = Path(output_dir).expanduser().resolve()
    traces_dir, figs_dir, blender_dir = out_dir / "traces", out_dir / "figures", out_dir / "blender"
    for d in (out_dir, traces_dir, figs_dir, blender_dir):
        d.mkdir(parents=True, exist_ok=True)

    dbn_ckpt, dbn_meta = _resolve_checkpoint_and_meta(dbn_checkpoint, require_meta=True)
    pol_ckpt, pol_meta = _resolve_checkpoint_and_meta(policy_checkpoint, require_meta=True)
    dbn_model, _ = load_trained_dbn(dbn_ckpt, dbn_meta, verify_sha256=True, device="cpu")
    policy_model, _ = load_trained_policy(pol_ckpt, pol_meta, verify_sha256=True, device="cpu")
    network = topo_spec.build_network()

    # 1. Phase 1 unscripted traces on exact shared cohort_sha256
    if verbose:
        print(
            f"\n[Viz | 1/4] Running unscripted Phase 1 traces on {topo_name} seed={phase1_seed} "
            f"(rate={eff_phase1_rate:.2f} veh/s, max_time_s={max_time_s:.1f}s, dbn={dbn_ckpt.name}, pol={pol_ckpt.name})...",
            flush=True,
        )
    p1_demand = generate_random_demand(network, seed=phase1_seed, duration_s=phase1_duration_s, arrival_rate_veh_per_s=eff_phase1_rate)
    dbn_ctrl = InspectingDBNCoordinator(
        dbn_model, policy_model, mode="meu", ablation="none", meu_config=MEUConfig(),
        deterministic=True, record_snapshots=True, device="cpu",
    )

    p1_runs = (
        ("neural_dbn_meu", dbn_ctrl, "none"),
        ("signal_matched_maxpressure", MatchedMaxPressureSignalController(min_green_s=8.0, max_green_s=45.0, yellow_s=3.0, all_red_s=1.0, seed=phase1_seed), "external"),
        ("signal_human_realistic", RealisticHumanSignalController(seed=phase1_seed), "fixed"),
    )
    p1_traces: dict[str, dict[str, Any]] = {}
    p1_trace_paths: dict[str, Path] = {}
    p1_dbn_audit: dict[str, Any] = {}
    for pname, ctrl, sig_mode in p1_runs:
        t0 = time.perf_counter()
        tr, aud = _run_phase1_traced_episode(network, p1_demand, policy_name=pname, controller=ctrl, signal_mode=sig_mode, max_time_s=max_time_s)
        p1_traces[pname] = tr
        if pname == "neural_dbn_meu":
            p1_dbn_audit = aud
        tp = traces_dir / f"phase1_{topo_name}_seed{phase1_seed}_{pname}.json"
        tp.write_text(json.dumps(tr, separators=(",", ":"), ensure_ascii=True, allow_nan=False), encoding="utf-8")
        p1_trace_paths[pname] = tp
        if verbose:
            m = tr["metrics"]
            print(
                f"  {pname:26s} | cols={m['collision_pairs']} clr={m['min_obb_clearance_m']:.3f}m "
                f"delay={m['mean_delay_all_s']:.2f}s nonstop={m['nonstop_rate']:.3f} comp={m['completion_rate']:.3f} "
                f"sha={tr['trace_sha256'][:12]} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    p1_dbn_trace = p1_traces["neural_dbn_meu"]
    p1_maxp_trace = p1_traces["signal_matched_maxpressure"]
    p1_hum_trace = p1_traces["signal_human_realistic"]
    assert p1_dbn_trace["cohort_sha256"] == p1_maxp_trace["cohort_sha256"] == p1_hum_trace["cohort_sha256"]

    p1_dbn_snaps = list(dbn_ctrl.snapshots)
    p1_dbn_moment = dict(dbn_ctrl.best_dbn_moment or {})
    p1_dbn_moment["trace_sha256"] = str(p1_dbn_trace["trace_sha256"])

    # 2. Phase 2 pedestrian trace (and optional 5-seed benchmark)
    p2_results: dict[str, Any] | None = None
    p2_results_path: Path | None = None
    p2_results_sha: str | None = None
    if skip_phase2_benchmark:
        if verbose:
            print(f"\n[Viz | 2/4] Running unscripted Phase 2 pedestrian trace on {topo_name} seed={phase1_seed}...", flush=True)
        t0 = time.perf_counter()
        p2_demand = generate_random_demand(network, seed=phase1_seed, duration_s=phase2_duration_s, arrival_rate_veh_per_s=phase2_veh_rate)
        p2_peds = generate_pedestrian_demand(network, seed=phase1_seed, duration_s=phase2_duration_s, arrival_rate_per_junction_s=phase2_ped_rate)
        p2_ctrl = EmergentDBNCoordinator(
            dbn_model, policy_model, mode="meu", ablation="none", meu_config=MEUConfig(),
            deterministic=True, record_snapshots=True, device="cpu",
        )
        _, p2_trace_opt, p2_audit = run_phase2_episode_with_audit(
            network, p2_demand, p2_peds, policy_name="neural_dbn_meu", controller=p2_ctrl,
            signal_mode="none", ped_mode="lightless_curb_assertive", max_time_s=max_time_s, record_trace=True,
        )
        assert p2_trace_opt is not None
        p2_trace, p2_snaps = p2_trace_opt, list(p2_ctrl.snapshots)
        p2_trace_path = traces_dir / f"phase2_{topo_name}_seed{phase1_seed}_dbn_ped.json"
        p2_trace_path.write_text(json.dumps(p2_trace, separators=(",", ":"), ensure_ascii=True, allow_nan=False), encoding="utf-8")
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
            print(f"\n[Viz | 2/4] Running 5-seed Phase 2 zero-shot pedestrian benchmark on {topo_name}...", flush=True)
        p2_out = run_phase2_zeroshot_benchmark(
            config=Phase2ZeroShotConfig(
                topology_name=topo_name, seeds=phase2_seeds, duration_s=phase2_duration_s,
                veh_rate=phase2_veh_rate, ped_rate=phase2_ped_rate, max_time_s=max_time_s, trace_seed=phase1_seed,
            ),
            dbn_model=dbn_model, policy_model=policy_model, output_dir=out_dir, verbose=verbose,
        )
        p2_results = p2_out["results"]
        p2_results_path = Path(p2_out["results_path"])
        p2_results_sha = file_sha256(p2_results_path)
        p2_trace, p2_snaps, p2_audit = p2_out["seed5000_trace"], p2_out["seed5000_snapshots"], p2_out["seed5000_audit"]
        p2_trace_path = Path(p2_out["seed5000_trace_path"])

    # 3. 300-DPI 2D diagnostic figures
    n_figs = 3 if skip_phase2_benchmark else 4
    if verbose:
        print(f"\n[Viz | 3/4] Generating {n_figs} publication-grade 300-DPI figures...", flush=True)
    fig1_path = figs_dir / "fig1_upstream_weaving_spacetime.png"
    fig1_meta = plot_fig1_upstream_weaving_spacetime(network, p1_dbn_trace, p1_maxp_trace, p1_hum_trace, fig1_path)
    fig2_path = figs_dir / "fig2_dbn_structure_and_posteriors.png"
    fig2_meta = plot_fig2_dbn_structure_and_posteriors(network, p1_dbn_moment, fig2_path)
    fig3_path = figs_dir / "fig3_worst_case_clearance_audit.png"
    fig3_meta = plot_fig3_worst_case_clearance_audit(network, p1_dbn_trace, p1_dbn_audit, p2_trace, p2_audit, fig3_path)

    fig4_path: Path | None = None
    fig4_meta: dict[str, Any] | None = None
    if not skip_phase2_benchmark and p2_results is not None:
        fig4_path = figs_dir / "fig4_phase2_pedestrian_comparison.png"
        fig4_meta = plot_fig4_phase2_pedestrian_comparison(p2_results, fig4_path, results_json_sha256=p2_results_sha or "")

    # 4. Blender 4.x cinema renders
    p1_split_left_trace = p1_maxp_trace if split_comparator == "signal_matched_maxpressure" else p1_hum_trace
    blender_manifest_entries: dict[str, Any] = {}
    manifest_filename = "viz_v21_manifest.json" if v21_naming else "viz_manifest.json"
    existing_manifest_path = out_dir / manifest_filename
    if reuse_blender:
        if not existing_manifest_path.is_file():
            msg = f"Cannot --reuse-blender: manifest does not exist at {existing_manifest_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        prev_bv = dict((json.loads(existing_manifest_path.read_text(encoding="utf-8")).get("blender_videos") or {}))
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
    elif not skip_blender:
        n_vids = 4 if include_corridor_overview else 3
        if verbose:
            print(
                f"\n[Viz | 4/4] Rendering {n_vids} Blender 4.x Cycles videos "
                f"({blender_res_x}x{blender_res_y} @ {blender_fps} fps, samples={blender_samples}, {blender_clip_s:.1f}s)...",
                flush=True,
            )
        bmod = load_blender_render_engine()
        shared_scene_sig, shared_scene_free = _build_shared_scenes(network)
        topo_label = "Unseen 3x3 Asymmetric" if topo_name == "unseen_grid3x3_asym" else topo_name
        scen_lbl = f"{topo_label}  ·  seed {phase1_seed}  ·  {int(round(eff_phase1_rate * 3600.0)):,} veh/h demand"
        dur_tag = f"{int(round(blender_clip_s))}s"
        left_slug = "maxpressure" if split_comparator == "signal_matched_maxpressure" else "human"
        left_title = "Adaptive Max-Pressure Signals" if split_comparator == "signal_matched_maxpressure" else "Municipal Signals + Human Flow"

        blender_manifest_entries["phase1_dbn_weave"] = _render_packaged_single_clip(
            bmod,
            trace_dict=p1_dbn_trace,
            network=network,
            dbn_snapshots=p1_dbn_snaps,
            export_cfg=NextGenBlenderExportConfig(
                target_fps=blender_fps, clip_duration_s=blender_clip_s, camera_mode="approach",
                include_dbn_arcs=True, min_dbn_omega=0.25, max_dbn_arcs_per_frame=10,
                is_signal_free=True, is_av_fleet=True, policy_name="neural_dbn_meu",
            ),
            city_scene=shared_scene_free,
            pkg_path=blender_dir / "phase1_dbn_weave_package.json",
            mp4_path=blender_dir / (f"v21_phase1_approach_weave_{dur_tag}.mp4" if v21_naming else "phase1_dbn_weave.mp4"),
            work_dir=blender_dir / "_work_phase1_dbn",
            qa_dir=blender_dir,
            qa_prefix="qa_v21_phase1_approach" if v21_naming else "qa_phase1_dbn",
            manifest_root_dir=out_dir,
            camera_preset=camera_preset,
            res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
            enable_hud=enable_hud,
            policy_label="Lightless Neural-DBN v2.1 Weaving" if v21_naming else "Lightless Neural-DBN Weaving",
            scenario_label=scen_lbl,
            log_prefix=f"  [Video 1/{n_vids}] ",
            verbose=verbose,
        )

        vid_idx = 2
        if include_corridor_overview:
            blender_manifest_entries["phase1_city_corridor_overview"] = _render_packaged_single_clip(
                bmod,
                trace_dict=p1_dbn_trace,
                network=network,
                dbn_snapshots=p1_dbn_snaps,
                export_cfg=NextGenBlenderExportConfig(
                    target_fps=blender_fps, clip_duration_s=blender_clip_s, camera_mode="corridor",
                    include_dbn_arcs=True, min_dbn_omega=0.25, max_dbn_arcs_per_frame=24, dbn_arc_radius_m=165.0,
                    is_signal_free=True, is_av_fleet=True, policy_name="neural_dbn_meu",
                ),
                city_scene=shared_scene_free,
                pkg_path=blender_dir / "phase1_city_corridor_overview_package.json",
                mp4_path=blender_dir / (f"v21_phase1_city_corridor_{dur_tag}.mp4" if v21_naming else "phase1_city_corridor_overview.mp4"),
                work_dir=blender_dir / "_work_corridor",
                qa_dir=blender_dir,
                qa_prefix="qa_v21_phase1_corridor" if v21_naming else "qa_corridor",
                manifest_root_dir=out_dir,
                camera_preset="city_corridor_overview",
                res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
                enable_hud=enable_hud,
                policy_label="Multi-Intersection Neural-DBN v2.1 Corridor" if v21_naming else "Multi-Intersection Emergent DBN Corridor",
                scenario_label=scen_lbl,
                log_prefix=f"  [Video {vid_idx}/{n_vids}] ",
                verbose=verbose,
            )
            vid_idx += 1

        blender_manifest_entries["phase1_signal_vs_dbn_split"] = _render_packaged_split_clip(
            bmod,
            left_trace=p1_split_left_trace,
            right_trace=p1_dbn_trace,
            right_snapshots=p1_dbn_snaps,
            network=network,
            scene_sig=shared_scene_sig,
            scene_free=shared_scene_free,
            left_policy_name=split_comparator,
            right_policy_name="neural_dbn_meu",
            left_is_av_fleet=(split_comparator == "signal_matched_maxpressure"),
            left_label=left_title,
            right_label="Lightless Neural-DBN v2.1 Weaving" if v21_naming else "Lightless Neural-DBN Weaving",
            left_pkg_path=blender_dir / f"split_left_signals_{left_slug}_package.json",
            right_pkg_path=blender_dir / "split_right_lightless_dbn_package.json",
            mp4_path=blender_dir / (f"v21_phase1_signal_vs_dbn_split_{dur_tag}.mp4" if v21_naming else "phase1_signal_vs_dbn_split.mp4"),
            work_dir=blender_dir / "_work_split",
            qa_dir=blender_dir,
            qa_prefix="qa_v21_phase1_split" if v21_naming else "qa_split",
            manifest_root_dir=out_dir,
            clip_s=blender_clip_s, res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
            enable_hud=enable_hud,
            log_prefix=f"  [Video {vid_idx}/{n_vids}] ",
            verbose=verbose,
        )
        vid_idx += 1

        blender_manifest_entries["phase2_pedestrian_weave"] = _render_packaged_single_clip(
            bmod,
            trace_dict=p2_trace,
            network=network,
            dbn_snapshots=p2_snaps,
            export_cfg=NextGenBlenderExportConfig(
                target_fps=blender_fps, clip_duration_s=blender_clip_s, camera_mode="approach",
                include_dbn_arcs=True, min_dbn_omega=0.25, max_dbn_arcs_per_frame=10,
                is_signal_free=True, is_av_fleet=True, prefer_pedestrians=True,
                aerial_standoff_m=40.0, aerial_height_m=34.0, policy_name="neural_dbn_meu_phase2_ped",
            ),
            city_scene=shared_scene_free,
            pkg_path=blender_dir / "phase2_pedestrian_weave_package.json",
            mp4_path=blender_dir / (f"v21_phase2_pedestrians_{dur_tag}.mp4" if v21_naming else "phase2_pedestrian_weave.mp4"),
            work_dir=blender_dir / "_work_phase2_ped",
            qa_dir=blender_dir,
            qa_prefix="qa_v21_phase2_pedestrians" if v21_naming else "qa_phase2_ped",
            manifest_root_dir=out_dir,
            camera_preset=camera_preset,
            res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
            enable_hud=enable_hud,
            policy_label="Lightless Neural-DBN v2.1 + Pedestrians" if v21_naming else "Lightless Neural-DBN + Zero-Shot Pedestrians",
            scenario_label=scen_lbl,
            log_prefix=f"  [Video {vid_idx}/{n_vids}] ",
            verbose=verbose,
        )

    figures_manifest: dict[str, Any] = {
        "fig1_upstream_weaving_spacetime": {
            **_clean_fig_meta(fig1_meta, fig1_path, out_dir),
            "file_sha256": file_sha256(fig1_path),
            "bound_metrics": _trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
        },
        "fig2_dbn_structure_and_posteriors": {
            **_clean_fig_meta(fig2_meta, fig2_path, out_dir),
            "file_sha256": file_sha256(fig2_path),
            "bound_metrics": _trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
        },
        "fig3_worst_case_clearance_audit": {
            **_clean_fig_meta(fig3_meta, fig3_path, out_dir),
            "file_sha256": file_sha256(fig3_path),
            "phase1_bound_metrics": _trace_binding_summary(p1_dbn_trace, "neural_dbn_meu"),
            "phase2_bound_metrics": _trace_binding_summary(p2_trace, "neural_dbn_meu_phase2_ped"),
        },
    }
    if fig4_path is not None and fig4_meta is not None:
        figures_manifest["fig4_phase2_pedestrian_comparison"] = {
            **_clean_fig_meta(fig4_meta, fig4_path, out_dir),
            "file_sha256": file_sha256(fig4_path),
        }

    manifest: dict[str, Any] = {
        "stage": "v21_cinema_renders_and_diagnostics" if v21_naming else "visual_verification_and_phase2_zeroshot",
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
            **{
                f"phase1_{pname}": {
                    "path": _to_repo_relative_path(p1_trace_paths[pname], output_dir=out_dir),
                    "file_sha256": file_sha256(p1_trace_paths[pname]),
                    **_trace_binding_summary(p1_traces[pname], pname),
                }
                for pname in ("neural_dbn_meu", "signal_matched_maxpressure", "signal_human_realistic")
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
    _assert_manifest_paths_portable(manifest, label=manifest_filename)
    manifest_path = out_dir / manifest_filename
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    if verbose:
        print(f"\n[Viz DONE] Manifest written to {manifest_path} (sha={file_sha256(manifest_path)[:12]}, total={manifest['total_wall_s']:.1f}s)", flush=True)
    return manifest


run_viz_pipeline = run_stage7_pipeline


# =============================================================================
# Pipeline 2: Pre-Registered Benchmark Traces -> 300-DPI Figures & 5x24s Cinema
# =============================================================================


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
    """Generate 300-DPI figures & 5x24s Blender Cinema MP4s directly from pre-registered eval_v22 traces."""
    t_all = time.perf_counter()
    eval_root = Path(eval_dir).expanduser().resolve()
    traces_root = eval_root / "traces"
    out_dir = Path(output_dir).expanduser().resolve()
    figs_dir, blender_dir = out_dir / "figures", out_dir / "blender"
    for d in (out_dir, figs_dir, blender_dir):
        d.mkdir(parents=True, exist_ok=True)

    dbn_ckpt, dbn_meta = _resolve_checkpoint_and_meta(dbn_checkpoint, require_meta=True)
    pol_ckpt, pol_meta = _resolve_checkpoint_and_meta(policy_checkpoint, require_meta=True)
    network = ALL_TOPOLOGIES["unseen_grid3x3_asym"].build_network()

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

    assert tr_hd_pure["cohort_sha256"] == tr_hd_maxp["cohort_sha256"]
    assert tr_s5000_pure["cohort_sha256"] == tr_s5000_maxp["cohort_sha256"] == tr_s5000_hum["cohort_sha256"]

    manifest_path = out_dir / "viz_v22_manifest.json"
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    figures_manifest: dict[str, Any] = dict(existing_manifest.get("figures") or {})

    if not skip_figures:
        if verbose:
            print("\n[Viz | Figures] Generating 4 publication-grade 300-DPI diagnostic figures...", flush=True)
        dbn_model, _ = load_trained_dbn(dbn_ckpt, dbn_meta, verify_sha256=True, device="cpu")
        pol_model, _ = load_trained_policy(pol_ckpt, pol_meta, verify_sha256=True, device="cpu")

        # Deterministic replay to capture Fig 2 live DBN posteriors + Fig 3 50 Hz clearance timelines
        p1_dem = generate_random_demand(network, seed=5000, duration_s=90.0, arrival_rate_veh_per_s=0.80)
        assert p1_dem.cohort_sha256 == tr_s5000_pure["cohort_sha256"]
        p1_obs = InspectingDBNCoordinator(
            dbn_model, pol_model, mode="pure", ablation="none", meu_config=MEUConfig(),
            deterministic=True, record_snapshots=False, device="cpu",
        )
        tr_p1_rep, aud_p1 = _run_phase1_traced_episode(
            network, p1_dem, policy_name="neural_dbn_pure", controller=p1_obs, signal_mode="none", max_time_s=420.0
        )
        if tr_p1_rep["trace_sha256"] != tr_s5000_pure["trace_sha256"]:
            raise RuntimeError(f"Phase 1 seed5000 pure replay sha mismatch: {tr_p1_rep['trace_sha256']} != {tr_s5000_pure['trace_sha256']}")
        p1_dbn_moment = dict(p1_obs.best_dbn_moment or {})
        p1_dbn_moment["trace_sha256"] = str(tr_s5000_pure["trace_sha256"])

        p2_dem = generate_random_demand(network, seed=5000, duration_s=75.0, arrival_rate_veh_per_s=0.75)
        p2_peds = generate_pedestrian_demand(network, seed=5000, duration_s=75.0, arrival_rate_per_junction_s=0.15)
        assert p2_dem.cohort_sha256 == tr_p2_meu["cohort_sha256"]
        assert p2_peds.ped_cohort_sha256 == tr_p2_meu["ped_cohort_sha256"]
        p2_ctrl = EmergentDBNCoordinator(
            dbn_model, pol_model, mode="meu", ablation="none", meu_config=MEUConfig(),
            deterministic=True, record_snapshots=False, device="cpu",
        )
        _, tr_p2_rep, aud_p2 = run_phase2_episode_with_audit(
            network, p2_dem, p2_peds, policy_name="neural_dbn_meu", controller=p2_ctrl,
            signal_mode="none", ped_mode="lightless_curb_assertive", max_time_s=420.0, record_trace=True,
        )
        assert tr_p2_rep is not None
        if tr_p2_rep["trace_sha256"] != tr_p2_meu["trace_sha256"]:
            raise RuntimeError(f"Phase 2 seed5000 meu replay sha mismatch: {tr_p2_rep['trace_sha256']} != {tr_p2_meu['trace_sha256']}")

        fig1_path = figs_dir / "fig1_upstream_weaving_spacetime_v22.png"
        fig1_meta = plot_fig1_upstream_weaving_spacetime(
            network, tr_s5000_pure, tr_s5000_maxp, tr_s5000_hum, fig1_path, dbn_label="Lightless Neural-DBN v2.2 (Pure)"
        )
        fig2_path = figs_dir / "fig2_dbn_structure_and_posteriors_v22.png"
        fig2_meta = plot_fig2_dbn_structure_and_posteriors(network, p1_dbn_moment, fig2_path, title_suffix="V2.2 Pure Policy")
        fig3_path = figs_dir / "fig3_worst_case_clearance_audit_v22.png"
        fig3_meta = plot_fig3_worst_case_clearance_audit(
            network, tr_s5000_pure, aud_p1, tr_p2_meu, aud_p2, fig3_path,
            phase1_label="Phase 1 (V2.2 Pure)", phase2_label="Phase 2 (V2.2 Learned Peds)",
        )
        if not p_fig4_src.is_file():
            raise FileNotFoundError(f"Missing pre-generated Fig 4 at {p_fig4_src}")
        fig4_path = figs_dir / "fig4_phase2_pedestrian_comparison_v22.png"
        shutil.copy2(p_fig4_src, fig4_path)
        assert file_sha256(fig4_path) == file_sha256(p_fig4_src)

        figures_manifest = {
            "fig1_upstream_weaving_spacetime_v22": {
                **_clean_fig_meta(fig1_meta, fig1_path, out_dir),
                "file_sha256": file_sha256(fig1_path),
                "size_bytes": int(fig1_path.stat().st_size),
                "bound_metrics": _trace_binding_summary(tr_s5000_pure, "neural_dbn_pure"),
            },
            "fig2_dbn_structure_and_posteriors_v22": {
                **_clean_fig_meta(fig2_meta, fig2_path, out_dir),
                "file_sha256": file_sha256(fig2_path),
                "size_bytes": int(fig2_path.stat().st_size),
                "bound_metrics": _trace_binding_summary(tr_s5000_pure, "neural_dbn_pure"),
            },
            "fig3_worst_case_clearance_audit_v22": {
                **_clean_fig_meta(fig3_meta, fig3_path, out_dir),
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
        shared_scene_sig, shared_scene_free = _build_shared_scenes(network)
        hd_trace_meta = {
            "trace_path": _to_repo_relative_path(p_hd_pure, output_dir=out_dir),
            "trace_file_sha256": file_sha256(p_hd_pure),
            "snapshots_path": _to_repo_relative_path(p_hd_pure_sn, output_dir=out_dir),
            "snapshots_file_sha256": file_sha256(p_hd_pure_sn),
        }

        if "phase1_pure_approach" in selected_vids:
            blender_manifest_entries["phase1_pure_approach"] = _render_packaged_single_clip(
                bmod,
                trace_dict=tr_hd_pure, network=network, dbn_snapshots=sn_hd_pure,
                export_cfg=NextGenBlenderExportConfig(
                    target_fps=blender_fps, clip_duration_s=blender_clip_s, camera_mode="approach",
                    include_dbn_arcs=True, min_dbn_omega=0.35, max_dbn_arcs_per_frame=6,
                    is_signal_free=True, is_av_fleet=True, policy_name="neural_dbn_pure",
                ),
                city_scene=shared_scene_free,
                pkg_path=blender_dir / "v22_phase1_pure_approach_package.json",
                mp4_path=blender_dir / "v22_phase1_pure_approach_24s.mp4",
                work_dir=blender_dir / "_work_v22_v1_approach",
                qa_dir=blender_dir, qa_prefix="qa_v22_phase1_pure_approach", manifest_root_dir=out_dir,
                camera_preset="cinematic_approach_weave",
                res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
                enable_hud=enable_hud,
                policy_label="Lightless Neural-DBN v2.2 (Pure Policy)",
                scenario_label="Unseen 3x3 High-Density (1.20/s) · seed 5010 · 4,320 veh/h demand",
                extra_manifest_fields=hd_trace_meta,
                log_prefix="\n[Video 1/5] ", verbose=verbose,
            )

        if "phase1_pure_corridor" in selected_vids:
            blender_manifest_entries["phase1_pure_corridor"] = _render_packaged_single_clip(
                bmod,
                trace_dict=tr_hd_pure, network=network, dbn_snapshots=sn_hd_pure,
                export_cfg=NextGenBlenderExportConfig(
                    target_fps=blender_fps, clip_duration_s=blender_clip_s, camera_mode="corridor",
                    include_dbn_arcs=True, min_dbn_omega=0.35, max_dbn_arcs_per_frame=18, dbn_arc_radius_m=165.0,
                    is_signal_free=True, is_av_fleet=True, policy_name="neural_dbn_pure",
                ),
                city_scene=shared_scene_free,
                pkg_path=blender_dir / "v22_phase1_pure_corridor_package.json",
                mp4_path=blender_dir / "v22_phase1_pure_corridor_24s.mp4",
                work_dir=blender_dir / "_work_v22_v2_corridor",
                qa_dir=blender_dir, qa_prefix="qa_v22_phase1_pure_corridor", manifest_root_dir=out_dir,
                camera_preset="city_corridor_overview",
                res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
                enable_hud=enable_hud,
                policy_label="Multi-Intersection Neural-DBN v2.2 (Pure)",
                scenario_label="Unseen 3x3 High-Density (1.20/s) · seed 5010",
                require_interior_arterial=True,
                extra_manifest_fields=hd_trace_meta,
                log_prefix="\n[Video 2/5] ", verbose=verbose,
            )

        if "phase1_maxpressure_vs_pure_split" in selected_vids:
            assert sn_hd_pure is not None
            blender_manifest_entries["phase1_maxpressure_vs_pure_split"] = _render_packaged_split_clip(
                bmod,
                left_trace=tr_hd_maxp, right_trace=tr_hd_pure, right_snapshots=sn_hd_pure,
                network=network, scene_sig=shared_scene_sig, scene_free=shared_scene_free,
                left_policy_name="signal_matched_maxpressure", right_policy_name="neural_dbn_pure",
                left_is_av_fleet=True,
                left_label="Adaptive Max-Pressure Signals",
                right_label="Lightless Neural-DBN v2.2 (Pure)",
                left_pkg_path=blender_dir / "v22_split_left_maxpressure_package.json",
                right_pkg_path=blender_dir / "v22_split_right_pure_package.json",
                mp4_path=blender_dir / "v22_phase1_maxpressure_vs_pure_split_24s.mp4",
                work_dir=blender_dir / "_work_v22_v3_split",
                qa_dir=blender_dir, qa_prefix="qa_v22_phase1_split", manifest_root_dir=out_dir,
                clip_s=blender_clip_s, res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
                enable_hud=enable_hud, require_gyr=True,
                extra_manifest_fields={
                    "left_trace_path": _to_repo_relative_path(p_hd_maxp, output_dir=out_dir),
                    "left_trace_file_sha256": file_sha256(p_hd_maxp),
                    "right_trace_path": _to_repo_relative_path(p_hd_pure, output_dir=out_dir),
                    "right_trace_file_sha256": file_sha256(p_hd_pure),
                    "trace_file_sha256": file_sha256(p_hd_pure),
                    "right_snapshots_path": _to_repo_relative_path(p_hd_pure_sn, output_dir=out_dir),
                    "right_snapshots_file_sha256": file_sha256(p_hd_pure_sn),
                },
                log_prefix="\n[Video 3/5] ", verbose=verbose,
            )

        if "phase2_pedestrians" in selected_vids:
            blender_manifest_entries["phase2_pedestrians"] = _render_packaged_single_clip(
                bmod,
                trace_dict=tr_p2_meu, network=network, dbn_snapshots=sn_p2_meu,
                export_cfg=NextGenBlenderExportConfig(
                    target_fps=blender_fps, clip_duration_s=blender_clip_s, camera_mode="approach",
                    include_dbn_arcs=True, min_dbn_omega=0.25, max_dbn_arcs_per_frame=8,
                    is_signal_free=True, is_av_fleet=True, prefer_pedestrians=True,
                    aerial_standoff_m=40.0, aerial_height_m=34.0, policy_name="neural_dbn_meu_phase2_ped",
                ),
                city_scene=shared_scene_free,
                pkg_path=blender_dir / "v22_phase2_pedestrians_package.json",
                mp4_path=blender_dir / "v22_phase2_pedestrians_24s.mp4",
                work_dir=blender_dir / "_work_v22_v4_peds",
                qa_dir=blender_dir, qa_prefix="qa_v22_phase2_pedestrians", manifest_root_dir=out_dir,
                camera_preset="cinematic_approach_weave",
                res_x=blender_res_x, res_y=blender_res_y, fps=blender_fps, samples=blender_samples,
                enable_hud=enable_hud,
                policy_label="Lightless Neural-DBN v2.2 + Learned Pedestrians",
                scenario_label="Unseen 3x3 Pedestrians · seed 5000",
                extra_manifest_fields={
                    "trace_path": _to_repo_relative_path(p_p2_meu, output_dir=out_dir),
                    "trace_file_sha256": file_sha256(p_p2_meu),
                    "snapshots_path": _to_repo_relative_path(p_p2_meu_sn, output_dir=out_dir),
                    "snapshots_file_sha256": file_sha256(p_p2_meu_sn),
                },
                log_prefix="\n[Video 4/5] ", verbose=verbose,
            )

        if "realworld_saltlake_rush" in selected_vids:
            if verbose:
                print("\n[Video 5/5] v22_realworld_saltlake_rush_24s.mp4 (Salt Lake 400S UDOT W4)...", flush=True)
            v5_res = run_realworld_cinema(
                benchmark_id="saltlake2_udot", window_idx=4,
                dbn_checkpoint=dbn_ckpt, policy_checkpoint=pol_ckpt, output_dir=out_dir,
                clip_duration_s=blender_clip_s, fps=blender_fps, res_x=blender_res_x, res_y=blender_res_y,
                samples=blender_samples, camera_preset="cinematic_approach_weave", enable_hud=enable_hud,
                reuse_trace=True, trace_path_override=p_sl_meu, snapshots_path_override=p_sl_meu_sn,
                version_tag="v22", min_dbn_omega=0.45, max_dbn_arcs_per_frame=6, verbose=verbose,
            )
            _assert_manifest_paths_portable(v5_res, label="realworld_cinema_manifest_v22")
            blender_manifest_entries["realworld_saltlake_rush"] = v5_res

    trace_registry = (
        ("unseen_grid3x3_asym_high_density_seed5010_neural_dbn_pure", p_hd_pure, tr_hd_pure, "neural_dbn_pure"),
        ("unseen_grid3x3_asym_high_density_seed5010_signal_matched_maxpressure", p_hd_maxp, tr_hd_maxp, "signal_matched_maxpressure"),
        ("phase2_unseen_grid3x3_asym_seed5000_neural_dbn_meu", p_p2_meu, tr_p2_meu, "neural_dbn_meu_phase2_ped"),
        ("saltlake2_udot_W4_neural_dbn_meu", p_sl_meu, tr_sl_meu, "neural_dbn_meu"),
        ("unseen_grid3x3_asym_seed5000_neural_dbn_pure", p_s5000_pure, tr_s5000_pure, "neural_dbn_pure"),
        ("unseen_grid3x3_asym_seed5000_signal_matched_maxpressure", p_s5000_maxp, tr_s5000_maxp, "signal_matched_maxpressure"),
        ("unseen_grid3x3_asym_seed5000_signal_human_realistic", p_s5000_hum, tr_s5000_hum, "signal_human_realistic"),
    )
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
            key: {
                "path": _to_repo_relative_path(tp, output_dir=out_dir),
                "trace_file_sha256": file_sha256(tp),
                **_trace_binding_summary(tr, pname),
            }
            for key, tp, tr, pname in trace_registry
        },
        "figures": figures_manifest,
        "blender_videos": blender_manifest_entries,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    _assert_manifest_paths_portable(manifest, label="viz_v22_manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    if verbose:
        print(f"\n[Viz DONE] Manifest written to {manifest_path} (sha={file_sha256(manifest_path)[:12]}, total={manifest['total_wall_s']:.1f}s)", flush=True)
    return manifest


run_preregistered_viz_pipeline = run_v22_preregistered_pipeline


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run unscripted diagnostic figures & Blender cinema pipeline.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/nextgen/viz"))
    p.add_argument("--dbn-checkpoint", type=Path, default=Path("outputs/nextgen/models/dbn_updater_v22.pt"))
    p.add_argument("--policy-checkpoint", type=Path, default=Path("outputs/nextgen/models/weaving_policy_v22.pt"))
    p.add_argument(
        "--phase1-topology",
        type=str,
        default="unseen_grid3x3_asym",
        choices=("unseen_grid3x3_asym", "unseen_grid3x3_asym_high_density", "unseen_grid4x4_city"),
    )
    p.add_argument("--phase1-seed", type=int, default=5000)
    p.add_argument("--phase1-rate", type=float, default=None)
    p.add_argument("--phase2-veh-rate", type=float, default=0.75)
    p.add_argument("--phase2-ped-rate", type=float, default=0.15)
    p.add_argument(
        "--split-comparator",
        type=str,
        default="signal_matched_maxpressure",
        choices=("signal_matched_maxpressure", "signal_human_realistic"),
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
    p.add_argument("--no-corridor-overview", action="store_true")
    p.add_argument("--no-hud", action="store_true")
    p.add_argument("--skip-phase2-benchmark", action="store_true")
    p.add_argument("--v21-naming", action="store_true")
    p.add_argument("--v22-preregistered", action="store_true")
    p.add_argument("--eval-dir", type=Path, default=Path("outputs/nextgen/eval_v22"))
    p.add_argument("--skip-figures", action="store_true")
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
            dbn_checkpoint=args.dbn_checkpoint,
            policy_checkpoint=args.policy_checkpoint,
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
