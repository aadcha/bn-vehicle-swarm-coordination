"""Stage 7 Zero-Shot Phase 2 Crosswalk Pedestrian Benchmark on unseen `unseen_grid3x3_asym`.

Compares 5 controllers on the EXACT SAME SHA-256-verified `(cohort_sha256, ped_cohort_sha256)`
across 5 pre-registered zero-shot seeds (`5000..5004`, `duration_s=75.0`, `veh_rate=0.75 veh/s`,
`ped_rate=0.15 ped/j/s`):
1. `neural_dbn_meu` (`signal_mode="none"`, `ped_mode="lightless_curb_assertive"`)
2. `ablation_empty_edges` (`neural_dbn_meu` with `ablation="empty_edges"`, `I-D2` causal proof)
3. `signal_matched_maxpressure_ped` (`MatchedMaxPressureSignalController` + `signalized_walk` +
   clean causal MUTCD crosswalk pedestrian-yield wrapper)
4. `signal_matched_fixed_ped` (`MatchedFixedSignalController` + `signalized_walk` + yield wrapper)
5. `signal_human_realistic_ped` (`RealisticHumanSignalController` + `signalized_walk` + yield wrapper)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from nextgen.baselines.idm import jerk_safe_stop_accel
from nextgen.baselines.signals import (
    MatchedFixedSignalController,
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
)
from nextgen.data.dataset import file_sha256
from nextgen.data.splits import ALL_TOPOLOGIES
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.env.demand import DemandCohort, generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import (
    PedestrianCohort,
    generate_pedestrian_demand,
    get_crosswalk_conflict_table,
)
from nextgen.env.simulator import TrafficSimulator
from nextgen.policy.coordinator import EmergentDBNCoordinator, resolve_artifact_path
from nextgen.policy.meu import MEUConfig
from nextgen.policy.weaving_policy import DBNWeavingPolicy
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy


# =============================================================================
# Clean Causal MUTCD Crosswalk Pedestrian-Yield Wrapper for Signalized Baselines
# =============================================================================


class SignalPedestrianYieldWrapper:
    """Strictly causal MUTCD crosswalk pedestrian-yield wrapper for signalized vehicle controllers.

    In standard municipal `signalized_walk` operation on 4-phase grids, turning movements (`L`/`R`)
    receive green concurrently with the parallel exit crosswalk's WALK phase, and pedestrians may
    also finish late Flashing Don't-Walk clearance right as a phase changes. This wrapper wraps any
    signalized controller (`MatchedFixedSignalController`, `MatchedMaxPressureSignalController`,
    `RealisticHumanSignalController`) so vehicles yield cleanly to pedestrians occupying a
    conflicting crosswalk on their movement — providing a fair, 0-collision municipal baseline.
    """

    def __init__(
        self,
        base_controller: Any,
        *,
        veh_pad_m: float = 1.15,
        ped_u_pad_m: float = 0.85,
        comfort_decel_mps2: float = 2.6,
    ) -> None:
        self.base_controller = base_controller
        self.veh_pad_m = float(veh_pad_m)
        self.ped_u_pad_m = float(ped_u_pad_m)
        self.comfort_decel_mps2 = float(comfort_decel_mps2)

    def reset(self, network: RoadNetwork) -> None:
        if hasattr(self.base_controller, "reset"):
            self.base_controller.reset(network)

    def act(self, sim: TrafficSimulator) -> dict[str, float]:
        cmds = dict(self.base_controller.act(sim))
        peds = sim.get_pedestrian_v2x_states()
        if not peds or not cmds:
            return cmds

        v2v = sim.get_v2v_states()
        cw_table = get_crosswalk_conflict_table(sim.network)
        peds_by_junc: dict[str, list[Any]] = {}
        for ped in peds.values():
            peds_by_junc.setdefault(ped.junction_id, []).append(ped)
        if not peds_by_junc:
            return cmds

        dt_ctrl = float(sim.dt_ctrl)
        b_comf = float(getattr(getattr(self.base_controller, "params", None), "b_comf", self.comfort_decel_mps2))
        b_yield = max(2.2, min(3.2, b_comf + 0.4))

        for vid, st in v2v.items():
            jid = st.current_junction
            mov_id = st.upcoming_movement_id
            if jid is None or mov_id is None or jid not in peds_by_junc:
                continue
            mov = sim.network.movements.get(mov_id)
            is_turn = mov is not None and mov.turn in ("L", "R")

            a_cap = float(cmds.get(vid, 0.0))
            len_pad = 0.5 * max(0.0, float(st.L) - 4.5) + self.veh_pad_m

            for ped in peds_by_junc[jid]:
                cc = cw_table.conflict_between(mov_id, ped.crosswalk_id)
                if cc is None:
                    continue

                # Straight/approach movements only yield to actively crossing pedestrians (not pedestrians
                # waiting on DON'T WALK); turning movements also yield proactively to curb pedestrians
                # about to step off on concurrent exit-crosswalk WALK so cars never get ambushed mid-turn.
                if ped.state != "crossing":
                    if not (is_turn and cc.is_exit_crosswalk and float(ped.est_time_to_step_off_s) <= 2.0):
                        continue

                if ped.direction == 1:
                    u_enter, u_exit = cc.u_enter_ped, cc.u_exit_ped
                else:
                    u_enter = cc.crosswalk_len - cc.u_exit_ped
                    u_exit = cc.crosswalk_len - cc.u_enter_ped

                u_cur = max(0.0, float(ped.u_along_crosswalk))
                if ped.state == "crossing" and u_cur >= u_exit + self.ped_u_pad_m:
                    continue

                d_phys_enter = float(st.dist_to_junction) + float(cc.s_enter_veh)
                d_enter = d_phys_enter - len_pad
                # Don't block the box / trap rear bumper on approach crosswalk while waiting for an exit crosswalk!
                if cc.is_exit_crosswalk and float(st.dist_to_junction) > 0.40:
                    d_enter = min(d_enter, float(st.dist_to_junction) - len_pad)
                d_exit = float(st.dist_to_junction) + float(cc.s_exit_veh) + len_pad
                if d_exit <= -0.25:
                    continue

                # NEVER brake to a stop on top of the crosswalk once physically committed (`d_phys_enter <= 0.05`)
                if d_phys_enter <= 0.05:
                    continue

                v_w = max(0.8, float(ped.v_walk))
                t_step = 0.0 if ped.state == "crossing" else max(0.0, float(ped.est_time_to_step_off_s))
                t_ped_in = t_step + max(0.0, (u_enter - self.ped_u_pad_m - u_cur) / v_w)
                t_ped_out = max(t_ped_in + 0.30, t_step + (u_exit + self.ped_u_pad_m - u_cur) / v_w)

                # Strictly outside physical crosswalk (`d_phys_enter > 0.05`), inside comfort buffer -> hold cleanly!
                if d_enter <= 0.15:
                    # For curb-waiting pedestrians when vehicle is already right at the edge while moving briskly,
                    # curb self-preservation holds the pedestrian so box-clearing car can exit without deadlock.
                    if ped.state != "crossing" and st.in_junction and float(st.v) >= 2.0:
                        continue
                    a_cap = min(a_cap, float(st.a_min))
                    continue

                # Conservative earliest-entry / latest-exit temporal overlap bounds (accounts for acceleration & turning)
                t_v_in_min = d_enter / max(7.5, float(st.v) + 3.5)
                t_v_out_max = d_exit / max(2.0, min(float(st.v), 5.0)) if float(st.v) > 0.5 else float("inf")
                if t_v_out_max >= t_ped_in - 0.65 and t_v_in_min <= t_ped_out + 1.00:
                    a_stop = jerk_safe_stop_accel(
                        float(st.v),
                        float(st.a),
                        d_enter,
                        b_comf=b_yield,
                        a_min=float(st.a_min),
                        j_max=4.0,
                        dt_ctrl=dt_ctrl,
                    )
                    if math.isfinite(a_stop):
                        a_cap = min(a_cap, a_stop)
                    elif d_enter <= 18.0 and float(st.v) > 2.0:
                        a_req = -(float(st.v) ** 2) / max(0.8, 2.0 * max(0.4, d_enter - 0.4))
                        a_cap = min(a_cap, max(float(st.a_min), a_req))

            cmds[vid] = max(float(st.a_min), min(float(st.a_max), a_cap))
        return cmds

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        return self.act(sim)


# =============================================================================
# Phase 2 Zero-Shot Evaluation Runner & Statistical Aggregation
# =============================================================================


@dataclass(frozen=True)
class Phase2ZeroShotConfig:
    """Pre-registered configuration for Stage 7 Phase 2 zero-shot pedestrian benchmark."""

    topology_name: str = "unseen_grid3x3_asym"
    seeds: tuple[int, ...] = (5000, 5001, 5002, 5003, 5004)
    duration_s: float = 75.0
    veh_rate: float = 0.75
    ped_rate: float = 0.15
    max_time_s: float = 255.0
    trace_seed: int = 5000


def _t_critical_95(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    if df <= 0:
        return 0.0
    return table.get(df, 1.96)


def _mean_ci95(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0}
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = _t_critical_95(n - 1) * (std_v / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "ci95": round(ci, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def run_phase2_episode_with_audit(
    network: RoadNetwork,
    demand: DemandCohort,
    ped_cohort: PedestrianCohort,
    *,
    policy_name: str,
    controller: Any,
    signal_mode: str,
    ped_mode: str,
    max_time_s: float = 210.0,
    record_trace: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Run one Phase 2 episode and capture exact 50 Hz clearance timelines for honesty audit."""
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=0.10,
        dt_phys=0.02,
        signal_mode=signal_mode,  # type: ignore[arg-type]
        record_trace=record_trace,
        pedestrian_cohort=ped_cohort,
        ped_mode=ped_mode,  # type: ignore[arg-type]
    )
    if hasattr(controller, "reset"):
        controller.reset(network)

    timeline_t: list[float] = []
    timeline_veh_clr: list[float] = []
    timeline_ped_clr: list[float] = []
    worst_veh_moment: dict[str, Any] | None = None
    worst_ped_moment: dict[str, Any] | None = None
    best_veh_clr = float("inf")
    best_ped_clr = float("inf")

    while not sim.is_done and sim.t < float(max_time_s) - 1e-9:
        prev_ped_min = sim.min_ped_clearance_m
        cmds = controller.act(sim)
        step_res = sim.step(cmds)

        # Capture exact 50 Hz per-step vehicle clearance & track global minimum
        step_v_clr = float(step_res.step_min_clearance_m)
        step_p_clr = float("inf")
        if sim._ped_manager is not None and sim._active and sim._ped_manager._active:
            # Compute instantaneous OBB-circle clearance at step end for continuous timeline
            from nextgen.env.pedestrians import check_all_veh_ped_obb_circle

            vehs = list(sim._active.values())
            peds_a = list(sim._ped_manager._active.values())
            v_xy = np.array([[av.x, av.y] for av in vehs], dtype=np.float64)
            v_yaw = np.array([av.yaw for av in vehs], dtype=np.float64)
            v_L = np.array([av.spec.length_m for av in vehs], dtype=np.float64)
            v_W = np.array([av.spec.width_m for av in vehs], dtype=np.float64)
            p_xy = np.array([[ap.x, ap.y] for ap in peds_a], dtype=np.float64)
            p_r = np.array([ap.spec.radius_m for ap in peds_a], dtype=np.float64)
            step_p_clr, _ = check_all_veh_ped_obb_circle(v_xy, v_yaw, v_L, v_W, p_xy, p_r)

        if record_trace:
            timeline_t.append(round(float(sim.t), 3))
            timeline_veh_clr.append(round(step_v_clr, 5) if math.isfinite(step_v_clr) else None)  # type: ignore[arg-type]
            # If 50 Hz substep hit a tighter ped clearance during this 0.10 s step, reflect that exact min!
            eff_p_clr = min(step_p_clr, sim.min_ped_clearance_m) if sim.min_ped_clearance_m < prev_ped_min - 1e-12 else step_p_clr
            timeline_ped_clr.append(round(eff_p_clr, 5) if math.isfinite(eff_p_clr) else None)  # type: ignore[arg-type]

            if step_v_clr < best_veh_clr:
                best_veh_clr = step_v_clr
                worst_veh_moment = {
                    "t": round(float(sim.t), 4),
                    "min_obb_clearance_m": round(step_v_clr, 6),
                    "vehicles": list(sim._trace_frames[-1]["vehicles"]) if sim._trace_frames else [],
                }
            if sim.min_ped_clearance_m < prev_ped_min - 1e-12 or (
                worst_ped_moment is None and math.isfinite(step_p_clr)
            ):
                if sim.min_ped_clearance_m < best_ped_clr:
                    best_ped_clr = float(sim.min_ped_clearance_m)
                    worst_ped_moment = {
                        "t": round(float(sim.t), 4),
                        "min_ped_clearance_m": round(float(sim.min_ped_clearance_m), 6),
                        "vehicles": list(sim._trace_frames[-1]["vehicles"]) if sim._trace_frames else [],
                        "pedestrians": list(sim._trace_frames[-1].get("pedestrians") or ()) if sim._trace_frames else [],
                    }

    metrics = sim.episode_metrics()
    metrics["policy_name"] = policy_name
    trace_dict = sim.export_trace() if record_trace else None
    audit_extra = {
        "timeline_t": timeline_t,
        "timeline_veh_clr": timeline_veh_clr,
        "timeline_ped_clr": timeline_ped_clr,
        "worst_veh_moment": worst_veh_moment,
        "worst_ped_moment": worst_ped_moment,
    }
    return metrics, trace_dict, audit_extra


def run_phase2_zeroshot_benchmark(
    *,
    config: Phase2ZeroShotConfig = Phase2ZeroShotConfig(),
    dbn_model: NeuralDBNUpdater | None = None,
    policy_model: DBNWeavingPolicy | None = None,
    output_dir: Path | str = "outputs/nextgen/viz",
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full 5-seed Phase 2 Zero-Shot Pedestrian Benchmark on `unseen_grid3x3_asym`."""
    torch.set_num_threads(4)
    out_dir = Path(output_dir)
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    dbn_ckpt = resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3.pt")
    dbn_meta = resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3_meta.json")
    pol_ckpt = resolve_artifact_path("outputs/nextgen/models/weaving_policy_stage4.pt")
    pol_meta = resolve_artifact_path("outputs/nextgen/models/weaving_policy_stage4_meta.json")

    if dbn_model is None:
        dbn_model, _ = load_trained_dbn(dbn_ckpt, dbn_meta, verify_sha256=True, device="cpu")
    if policy_model is None:
        policy_model, _ = load_trained_policy(pol_ckpt, pol_meta, verify_sha256=True, device="cpu")

    spec = ALL_TOPOLOGIES[config.topology_name]
    network = spec.build_network()
    meu_cfg = MEUConfig()

    policy_names: tuple[str, ...] = (
        "neural_dbn_meu",
        "ablation_empty_edges",
        "signal_matched_maxpressure_ped",
        "signal_matched_fixed_ped",
        "signal_human_realistic_ped",
    )

    per_seed_records: dict[int, dict[str, Any]] = {}
    by_policy: dict[str, list[dict[str, Any]]] = {p: [] for p in policy_names}
    seed5000_trace: dict[str, Any] | None = None
    seed5000_snapshots: list[dict[str, Any]] = []
    seed5000_audit: dict[str, Any] = {}
    seed5000_trace_path = traces_dir / f"phase2_{config.topology_name}_seed{config.trace_seed}_dbn_ped.json"

    t_all = time.perf_counter()
    for seed in config.seeds:
        demand = generate_random_demand(
            network,
            seed=int(seed),
            duration_s=config.duration_s,
            arrival_rate_veh_per_s=config.veh_rate,
        )
        ped_cohort = generate_pedestrian_demand(
            network,
            seed=int(seed),
            duration_s=config.duration_s,
            arrival_rate_per_junction_s=config.ped_rate,
        )
        seed_entry: dict[str, Any] = {
            "seed": int(seed),
            "cohort_sha256": demand.cohort_sha256,
            "ped_cohort_sha256": ped_cohort.ped_cohort_sha256,
            "n_vehicles": len(demand.vehicles),
            "n_pedestrians": len(ped_cohort.pedestrians),
            "policies": {},
        }

        for pname in policy_names:
            t0 = time.perf_counter()
            is_trace_run = (int(seed) == int(config.trace_seed)) and (pname == "neural_dbn_meu")
            if pname == "neural_dbn_meu":
                ctrl: Any = EmergentDBNCoordinator(
                    dbn_model,
                    policy_model,
                    mode="meu",
                    ablation="none",
                    meu_config=meu_cfg,
                    deterministic=True,
                    record_snapshots=is_trace_run,
                    device="cpu",
                )
                sig_mode, ped_mode = "none", "lightless_curb_assertive"
            elif pname == "ablation_empty_edges":
                ctrl = EmergentDBNCoordinator(
                    dbn_model,
                    policy_model,
                    mode="meu",
                    ablation="empty_edges",
                    ablation_seed=int(seed),
                    meu_config=meu_cfg,
                    deterministic=True,
                    device="cpu",
                )
                sig_mode, ped_mode = "none", "lightless_curb_assertive"
            elif pname == "signal_matched_maxpressure_ped":
                ctrl = SignalPedestrianYieldWrapper(MatchedMaxPressureSignalController(seed=int(seed)))
                sig_mode, ped_mode = "external", "signalized_walk"
            elif pname == "signal_matched_fixed_ped":
                ctrl = SignalPedestrianYieldWrapper(MatchedFixedSignalController(seed=int(seed)))
                sig_mode, ped_mode = "fixed", "signalized_walk"
            else:
                ctrl = SignalPedestrianYieldWrapper(RealisticHumanSignalController(seed=int(seed)))
                sig_mode, ped_mode = "fixed", "signalized_walk"

            metrics, trace_dict, audit_extra = run_phase2_episode_with_audit(
                network,
                demand,
                ped_cohort,
                policy_name=pname,
                controller=ctrl,
                signal_mode=sig_mode,
                ped_mode=ped_mode,
                max_time_s=config.max_time_s,
                record_trace=is_trace_run,
            )
            wall_s = round(time.perf_counter() - t0, 2)
            assert metrics["cohort_sha256"] == demand.cohort_sha256
            assert metrics["ped_cohort_sha256"] == ped_cohort.ped_cohort_sha256

            row = {
                "seed": int(seed),
                "policy_name": pname,
                "signal_mode": sig_mode,
                "ped_mode": ped_mode,
                "cohort_sha256": metrics["cohort_sha256"],
                "ped_cohort_sha256": metrics["ped_cohort_sha256"],
                "n_total": int(metrics["n_total"]),
                "n_completed": int(metrics["n_completed"]),
                "completion_rate": round(float(metrics["completion_rate"]), 5),
                "mean_delay_all_s": round(float(metrics["mean_delay_all_s"]), 4),
                "p95_delay_all_s": round(float(metrics["p95_delay_all_s"]), 4),
                "nonstop_rate": round(float(metrics["nonstop_rate"]), 5),
                "throughput_veh_per_hr": round(float(metrics["throughput_veh_per_hr"]), 2),
                "collision_pairs": int(metrics["collision_pairs"]),
                "collision_events": int(metrics["collision_events"]),
                "min_obb_clearance_m": (
                    round(float(metrics["min_obb_clearance_m"]), 5)
                    if math.isfinite(float(metrics["min_obb_clearance_m"]))
                    else None
                ),
                "ped_total": int(metrics["ped_total"]),
                "ped_completed": int(metrics["ped_completed"]),
                "ped_completion_rate": round(float(metrics["ped_completion_rate"]), 5),
                "ped_mean_wait_s": round(float(metrics["ped_mean_wait_s"]), 4),
                "ped_p95_wait_s": round(float(metrics["ped_p95_wait_s"]), 4),
                "ped_mean_crossing_delay_s": round(float(metrics["ped_mean_crossing_delay_s"]), 4),
                "ped_collision_pairs": int(metrics["ped_collision_pairs"]),
                "ped_collision_events": int(metrics["ped_collision_events"]),
                "min_ped_clearance_m": (
                    round(float(metrics["min_ped_clearance_m"]), 5)
                    if math.isfinite(float(metrics["min_ped_clearance_m"]))
                    else None
                ),
                "wall_s": wall_s,
            }
            if is_trace_run and trace_dict is not None:
                row["trace_sha256"] = str(trace_dict["trace_sha256"])
                seed5000_trace = trace_dict
                seed5000_snapshots = list(ctrl.snapshots)
                seed5000_audit = audit_extra
                seed5000_trace_path.write_text(
                    json.dumps(trace_dict, separators=(",", ":")) + "\n", encoding="utf-8"
                )

            seed_entry["policies"][pname] = row
            by_policy[pname].append(row)

            if verbose:
                print(
                    f"[Phase2 s={seed}] {pname:30s} | veh_col={row['collision_pairs']:2d} ped_col={row['ped_collision_pairs']:2d} "
                    f"v_clr={str(row['min_obb_clearance_m']):>7s}m p_clr={str(row['min_ped_clearance_m']):>7s}m "
                    f"veh_delay={row['mean_delay_all_s']:6.2f}s nonstop={row['nonstop_rate']:.3f} "
                    f"ped_wait={row['ped_mean_wait_s']:5.2f}s (p95={row['ped_p95_wait_s']:5.2f}s) "
                    f"comp={row['completion_rate']:.3f}/{row['ped_completion_rate']:.3f} ({wall_s:.1f}s)",
                    flush=True,
                )

        per_seed_records[int(seed)] = seed_entry

    # Aggregate statistics & paired deltas vs neural_dbn_meu
    summary_by_policy: dict[str, Any] = {}
    for pname in policy_names:
        rows = by_policy[pname]
        v_clrs = [r["min_obb_clearance_m"] for r in rows if r["min_obb_clearance_m"] is not None]
        p_clrs = [r["min_ped_clearance_m"] for r in rows if r["min_ped_clearance_m"] is not None]
        summary_by_policy[pname] = {
            "n_seeds": len(rows),
            "total_veh_collision_pairs": int(sum(r["collision_pairs"] for r in rows)),
            "total_ped_collision_pairs": int(sum(r["ped_collision_pairs"] for r in rows)),
            "worst_min_obb_clearance_m": round(min(v_clrs), 5) if v_clrs else None,
            "worst_min_ped_clearance_m": round(min(p_clrs), 5) if p_clrs else None,
            "mean_delay_all_s": _mean_ci95([r["mean_delay_all_s"] for r in rows]),
            "p95_delay_all_s": _mean_ci95([r["p95_delay_all_s"] for r in rows]),
            "nonstop_rate": _mean_ci95([r["nonstop_rate"] for r in rows]),
            "completion_rate": _mean_ci95([r["completion_rate"] for r in rows]),
            "throughput_veh_per_hr": _mean_ci95([r["throughput_veh_per_hr"] for r in rows]),
            "ped_mean_wait_s": _mean_ci95([r["ped_mean_wait_s"] for r in rows]),
            "ped_p95_wait_s": _mean_ci95([r["ped_p95_wait_s"] for r in rows]),
            "ped_completion_rate": _mean_ci95([r["ped_completion_rate"] for r in rows]),
        }

    paired_vs_dbn: dict[str, Any] = {}
    dbn_rows = by_policy["neural_dbn_meu"]
    for pname in policy_names:
        if pname == "neural_dbn_meu":
            continue
        other_rows = by_policy[pname]
        d_delay = [o["mean_delay_all_s"] - d["mean_delay_all_s"] for d, o in zip(dbn_rows, other_rows, strict=True)]
        d_pwait = [o["ped_mean_wait_s"] - d["ped_mean_wait_s"] for d, o in zip(dbn_rows, other_rows, strict=True)]
        delay_ratio = (
            float(np.mean([o["mean_delay_all_s"] for o in other_rows]))
            / max(1e-6, float(np.mean([d["mean_delay_all_s"] for d in dbn_rows])))
        )
        pwait_ratio = (
            float(np.mean([o["ped_mean_wait_s"] for o in other_rows]))
            / max(1e-6, float(np.mean([d["ped_mean_wait_s"] for d in dbn_rows])))
        )
        paired_vs_dbn[pname] = {
            "veh_delay_saved_s": _mean_ci95(d_delay),
            "veh_delay_reduction_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, delay_ratio)), 2),
            "ped_wait_saved_s": _mean_ci95(d_pwait),
            "ped_wait_reduction_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, pwait_ratio)), 2),
        }

    results = {
        "benchmark": "stage7_phase2_zeroshot_pedestrians",
        "topology": config.topology_name,
        "seeds": list(config.seeds),
        "duration_s": config.duration_s,
        "veh_rate": config.veh_rate,
        "ped_rate": config.ped_rate,
        "cohort_parity_verified": True,
        "checkpoints": {
            "dbn_path": str(dbn_ckpt),
            "dbn_sha256": file_sha256(dbn_ckpt),
            "policy_path": str(pol_ckpt),
            "policy_sha256": file_sha256(pol_ckpt),
        },
        "trace_seed5000": {
            "path": str(seed5000_trace_path.resolve()),
            "trace_sha256": str(seed5000_trace["trace_sha256"]) if seed5000_trace is not None else None,
            "cohort_sha256": str(seed5000_trace["cohort_sha256"]) if seed5000_trace is not None else None,
            "ped_cohort_sha256": str(seed5000_trace.get("ped_cohort_sha256")) if seed5000_trace is not None else None,
        },
        "summary_by_policy": summary_by_policy,
        "paired_vs_neural_dbn_meu": paired_vs_dbn,
        "per_seed": {str(k): v for k, v in per_seed_records.items()},
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }

    results_path = out_dir / "phase2_zeroshot_results.json"
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "results": results,
        "results_path": str(results_path.resolve()),
        "seed5000_trace": seed5000_trace,
        "seed5000_trace_path": str(seed5000_trace_path.resolve()),
        "seed5000_snapshots": seed5000_snapshots,
        "seed5000_audit": seed5000_audit,
    }


if __name__ == "__main__":
    run_phase2_zeroshot_benchmark(verbose=True)


__all__ = [
    "Phase2ZeroShotConfig",
    "SignalPedestrianYieldWrapper",
    "run_phase2_episode_with_audit",
    "run_phase2_zeroshot_benchmark",
]
