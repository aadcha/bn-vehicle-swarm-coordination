"""Suite B: zero-shot DBN probabilistic calibration transfer evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any, Literal

import numpy as np

from nextgen.data.dataset import (
    BehaviorPolicyName,
    EpisodeRecord,
    JunctionStepSample,
    _CausalRolloutPolicy,
    _interpolate_crossing_time,
    summarize_episodes,
)
from nextgen.data.splits import ALL_TOPOLOGIES
from nextgen.dbn.cpd import ACTION_ACCEL, ACTION_BRAKE, ACTION_CRUISE, ACTION_YIELD, DBNBeliefCache
from nextgen.dbn.graph import (
    CandidateGraph,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_EDGES_S,
    compute_movement_free_eta_to_s,
    extract_candidate_graph,
    get_extended_conflict_table,
    movement_conflict_ref_s,
    project_vehicle_to_junction,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env import RoadNetwork, TrafficSimulator, VehicleV2VState, generate_random_demand
from nextgen.env.pedestrians import (
    PedMode,
    PedestrianV2XState,
    generate_pedestrian_demand,
    get_crosswalk_conflict_table,
)
from nextgen.eval.metrics import assert_episode_metrics_finite
from nextgen.eval.suites import SUITE_B_SEEDS, SUITE_B_TOPOLOGY, validate_zero_shot_test_spec
from nextgen.policy import DBNWeavingPolicy, EmergentDBNCoordinator, MEUConfig
from nextgen.train.train_dbn import evaluate_dbn_model

VehTrajRow = tuple[
    int, float, float, float, float, float, str | None, str | None, float, VehicleV2VState
]
PedTrajRow = tuple[int, float, str, float, float, float, float]


@dataclass
class _RolloutTrace:
    """Raw causal rollout buffers handed from Pass 1 to Pass 2 retrospective labeling."""

    raw_steps: list[tuple[int, float, dict[str, CandidateGraph], dict[str, dict[str, VehicleV2VState]]]]
    veh_traj: dict[str, list[VehTrajRow]]
    mov_prog: dict[tuple[str, str], list[tuple[int, float, float]]]
    ped_cw_id: dict[str, str]
    ped_dir: dict[str, int]
    ped_cw_len: dict[str, float]
    ped_traj: dict[str, list[PedTrajRow]]
    ped_cross_prog: dict[str, list[tuple[int, float, float]]]
    ped_first_cross_t: dict[str, float]
    ped_trip_step_off: dict[str, float]
    ped_trip_finish: dict[str, float]
    sim_metrics: dict[str, Any]
    cohort_sha256: str
    ped_cohort_sha256: str


def _collect_causal_rollout(
    *,
    network: RoadNetwork,
    topology_name: str,
    seed: int,
    arrival_rate_veh_per_s: float,
    duration_s: float,
    max_time_s: float,
    controller: Callable[[TrafficSimulator], Mapping[str, float]],
    policy_label: str,
    dt_ctrl: float,
    r_comm_m: float,
    ped_rate_per_junction_s: float,
    ped_mode: PedMode,
) -> _RolloutTrace:
    """Pass 1: simulate a causal rollout and record raw graphs and kinematics."""
    demand = generate_random_demand(
        network,
        seed=int(seed),
        duration_s=float(duration_s),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
    )
    ped_rate = max(0.0, float(ped_rate_per_junction_s))
    ped_cohort = (
        generate_pedestrian_demand(
            network,
            seed=int(seed),
            duration_s=float(duration_s),
            arrival_rate_per_junction_s=ped_rate,
        )
        if ped_rate > 0.0
        else None
    )
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=float(dt_ctrl),
        dt_phys=0.02,
        signal_mode="none",
        r_comm_m=float(r_comm_m),
        pedestrian_cohort=ped_cohort,
        ped_mode=ped_mode,
    )
    if hasattr(controller, "reset"):
        controller.reset(network)  # type: ignore[attr-defined]

    wait_cache = DBNBeliefCache()
    raw_steps: list[
        tuple[int, float, dict[str, CandidateGraph], dict[str, dict[str, VehicleV2VState]]]
    ] = []
    veh_traj: dict[str, list[VehTrajRow]] = {}
    mov_prog: dict[tuple[str, str], list[tuple[int, float, float]]] = {}

    ped_cw_id: dict[str, str] = {}
    ped_dir: dict[str, int] = {}
    ped_cw_len: dict[str, float] = {}
    ped_traj: dict[str, list[PedTrajRow]] = {}
    ped_cross_prog: dict[str, list[tuple[int, float, float]]] = {}
    ped_first_cross_t: dict[str, float] = {}

    step_idx = 0
    while not sim.is_done and sim.t < max_time_s - 1e-9:
        t_cur = float(sim.t)
        v2v = sim.get_v2v_states()
        ped_v2x = sim.get_pedestrian_v2x_states() if ped_cohort is not None else {}

        for pid, ped in ped_v2x.items():
            ped_cw_id[pid] = ped.crosswalk_id
            ped_dir[pid] = int(ped.direction)
            ped_cw_len[pid] = float(ped.crosswalk_len)
            ped_traj.setdefault(pid, []).append(
                (
                    step_idx,
                    t_cur,
                    str(ped.state),
                    float(ped.u_along_crosswalk),
                    float(ped.crosswalk_len),
                    float(ped.v_walk),
                    float(ped.est_time_to_step_off_s),
                )
            )
            if ped.state == "crossing":
                ped_first_cross_t.setdefault(pid, t_cur)
                ped_cross_prog.setdefault(pid, []).append(
                    (step_idx, t_cur, float(ped.u_along_crosswalk))
                )

        if v2v:
            wait_ages = wait_cache.update_waiting_ages(v2v, t_cur)
            hoods = sim.get_intersection_neighborhoods(
                r_comm_m=r_comm_m, include_exiting=False, v2v_states=v2v
            )
            ped_by_junc: dict[str, list[PedestrianV2XState]] = {}
            for ped in ped_v2x.values():
                jid_p = ped.junction_id
                if jid_p in hoods:
                    jxy = network.junctions[jid_p].xy
                    if math.hypot(float(ped.x) - jxy[0], float(ped.y) - jxy[1]) <= r_comm_m + 1e-9:
                        ped_by_junc.setdefault(jid_p, []).append(ped)

            step_cands: dict[str, CandidateGraph] = {}
            step_vmap: dict[str, dict[str, VehicleV2VState]] = {}
            for jid in sorted(hoods.keys()):
                vehs = hoods[jid]
                if not vehs:
                    continue
                step_cands[jid] = extract_candidate_graph(
                    jid,
                    vehs,
                    network,
                    pedestrians=ped_by_junc.get(jid, ()),
                    r_comm_m=r_comm_m,
                    waiting_age_by_vid=wait_ages,
                )
                vmap_j: dict[str, VehicleV2VState] = {}
                for st in vehs:
                    proj = project_vehicle_to_junction(st, jid)
                    if proj is None:
                        raise RuntimeError(
                            f"Vehicle {st.id!r} in neighborhood of {jid!r} failed projection."
                        )
                    vmap_j[st.id] = proj
                step_vmap[jid] = vmap_j
            if step_cands:
                raw_steps.append((step_idx, t_cur, step_cands, step_vmap))

            for vid, st in v2v.items():
                av = sim._active[vid]
                v_free_cap = min(float(av.eval_v_cap(av.s)), float(st.v_max), float(st.speed_limit))
                v_cap_ahead = min(
                    v_free_cap,
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 10.0))),
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 20.0))),
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 28.0))),
                )
                veh_traj.setdefault(vid, []).append(
                    (
                        step_idx,
                        t_cur,
                        float(st.v),
                        float(st.a),
                        v_free_cap,
                        v_cap_ahead,
                        st.current_junction,
                        st.upcoming_movement_id,
                        float(st.dist_to_junction),
                        st,
                    )
                )
                seen_movs: set[str] = set()
                if st.upcoming_movement_id is not None and math.isfinite(st.dist_to_junction):
                    seen_movs.add(st.upcoming_movement_id)
                    mov_prog.setdefault((vid, st.upcoming_movement_id), []).append(
                        (step_idx, t_cur, -float(st.dist_to_junction))
                    )
                for ref in st.upcoming_junctions:
                    if ref.movement_id not in seen_movs and math.isfinite(ref.dist_to_junction):
                        seen_movs.add(ref.movement_id)
                        mov_prog.setdefault((vid, ref.movement_id), []).append(
                            (step_idx, t_cur, -float(ref.dist_to_junction))
                        )
            wait_cache.prune(set(v2v.keys()))

        sim.step(controller(sim))
        step_idx += 1

    sim_metrics = sim.episode_metrics()
    assert_episode_metrics_finite(sim_metrics, f"suite_b:{topology_name}:seed={seed}", policy_label)

    ped_trip_step_off: dict[str, float] = {}
    ped_trip_finish: dict[str, float] = {}
    if sim._ped_manager is not None:
        for rec in sim._ped_manager._completed:
            ped_trip_step_off[rec.ped_id] = float(rec.t_step_off)
            ped_trip_finish[rec.ped_id] = float(rec.t_finish)

    return _RolloutTrace(
        raw_steps=raw_steps,
        veh_traj=veh_traj,
        mov_prog=mov_prog,
        ped_cw_id=ped_cw_id,
        ped_dir=ped_dir,
        ped_cw_len=ped_cw_len,
        ped_traj=ped_traj,
        ped_cross_prog=ped_cross_prog,
        ped_first_cross_t=ped_first_cross_t,
        ped_trip_step_off=ped_trip_step_off,
        ped_trip_finish=ped_trip_finish,
        sim_metrics=sim_metrics,
        cohort_sha256=demand.cohort_sha256,
        ped_cohort_sha256=ped_cohort.ped_cohort_sha256 if ped_cohort is not None else "",
    )


def _label_pedestrian_node(
    nid: str,
    s_idx: int,
    t_cur: float,
    trace: _RolloutTrace,
    ped_step_pos: Mapping[tuple[str, int], int],
    ped_mid_time: Mapping[str, float | None],
) -> tuple[int, bool, int, bool]:
    """Compute retrospective `(y_action, action_mask, y_time_bin, time_mask)` for a pedestrian."""
    ptraj = trace.ped_traj.get(nid)
    ppos = ped_step_pos.get((nid, s_idx))
    if ptraj is None or ppos is None:
        raise RuntimeError(f"Pedestrian {nid!r} at step {s_idx} missing from ped_traj.")

    _, _, p_state, u_along, cw_len, v_w, est_step_off = ptraj[ppos]
    y_act = ACTION_CRUISE if p_state == "crossing" else ACTION_YIELD

    u_mid = 0.5 * cw_len
    u_cur = max(0.0, u_along)
    v_walk_safe = max(0.5, v_w)
    t_mid = ped_mid_time.get(nid)
    y_tbin = 2
    t_mask = False

    if t_mid is not None and u_cur < u_mid and t_mid >= t_cur - 0.05:
        eta_nom = est_step_off + (u_mid - u_cur) / v_walk_safe
        delta_t_ped = (t_mid - t_cur) - eta_nom
        bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t_ped))
        y_tbin = max(0, min(N_TIME_BINS - 1, bin_idx))
        t_mask = True
    elif p_state == "crossing":
        t_fin = trace.ped_trip_finish.get(nid)
        if t_fin is not None and t_fin >= t_cur - 0.05:
            eta_nom_fin = max(0.0, cw_len - u_cur) / v_walk_safe
            delta_t_ped = (t_fin - t_cur) - eta_nom_fin
            bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t_ped))
            y_tbin = max(0, min(N_TIME_BINS - 1, bin_idx))
            t_mask = True

    return y_act, True, y_tbin, t_mask


def _label_vehicle_node(
    *,
    nid: str,
    node_idx: int,
    jid: str,
    s_idx: int,
    t_cur: float,
    cand: CandidateGraph,
    vmap: Mapping[str, VehicleV2VState],
    network: RoadNetwork,
    trace: _RolloutTrace,
    veh_step_pos: Mapping[tuple[str, int], int],
    get_ref_s: Callable[[str], float],
    get_cross_time: Callable[[str, str, float], float | None],
    action_horizon_steps: int,
    min_action_steps: int,
) -> tuple[int, bool, int, bool, float, bool]:
    """Compute retrospective action, arrival time-bin, and yield labels for one vehicle node."""
    traj = trace.veh_traj.get(nid)
    pos = veh_step_pos.get((nid, s_idx))
    st = vmap.get(nid)
    if traj is None or pos is None or st is None:
        raise RuntimeError(f"Vehicle {nid!r} at step {s_idx} missing from veh_traj/vmap.")

    y_act = ACTION_CRUISE
    act_mask = False
    end_pos = min(len(traj) - 1, pos + action_horizon_steps)
    if end_pos - pos >= min_action_steps:
        dt_win = traj[end_pos][1] - traj[pos][1]
        if dt_win > 0.15:
            dv_dt = (traj[end_pos][2] - traj[pos][2]) / dt_win
            a_min_win = min(traj[k][3] for k in range(pos, end_pos + 1))
            v_ratio_min = min(traj[k][2] / max(traj[k][4], 1.0) for k in range(pos, end_pos + 1))
            if dv_dt <= -1.4 or a_min_win <= -2.4:
                y_act = ACTION_BRAKE
            elif dv_dt <= -0.30 or (v_ratio_min < 0.85 and dv_dt < 0.25):
                y_act = ACTION_YIELD
            elif dv_dt >= 0.35:
                y_act = ACTION_ACCEL
            else:
                y_act = ACTION_CRUISE
            act_mask = True

    y_tbin = 2
    time_mask = False
    y_yield = 0.0
    yield_mask = False

    mov_id = st.upcoming_movement_id
    if mov_id is not None and math.isfinite(st.dist_to_junction):
        s_ref = get_ref_s(mov_id)
        if -float(st.dist_to_junction) < s_ref - 0.1:
            t_real = get_cross_time(nid, mov_id, s_ref)
            if t_real is not None and t_real >= t_cur - 0.05:
                # If the vehicle hasn't made jid its primary junction yet, measure delay
                # from the step it enters jid's primary approach so upstream junctions
                # don't contaminate jid's delay target.
                if traj[pos][6] == jid:
                    pos_start = pos
                    t_start_j = t_cur
                    eta_free_j = float(cand.free_conflict_eta[node_idx])
                else:
                    pos_start = -1
                    for k_arr in range(pos + 1, len(traj)):
                        if traj[k_arr][6] == jid:
                            pos_start = k_arr
                            break
                    if pos_start < 0:
                        return y_act, act_mask, y_tbin, time_mask, y_yield, yield_mask
                    t_start_j = float(traj[pos_start][1])
                    if t_real < t_start_j - 0.05:
                        return y_act, act_mask, y_tbin, time_mask, y_yield, yield_mask
                    eta_free_j = compute_movement_free_eta_to_s(
                        traj[pos_start][9], network.movements[mov_id], s_ref
                    )

                delta_t = (t_real - t_start_j) - eta_free_j
                bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t))
                y_tbin = max(0, min(N_TIME_BINS - 1, bin_idx))
                time_mask = True

                t_end_y = min(t_real, t_start_j + 8.0)
                yielded = delta_t > 0.50
                if not yielded:
                    for k in range(pos_start, len(traj)):
                        _, tk, vk, ak, vf_k, v_ahead_k, pj_k, _, dj_k, _ = traj[k]
                        if tk > t_end_y + 1e-6:
                            break
                        if pj_k != jid:
                            continue
                        if dj_k <= 0.5:
                            if vk < 0.65 * max(vf_k, 1.0) and ak < 0.3:
                                yielded = True
                                break
                            continue
                        low_speed_yield = (vk < 0.85 * max(vf_k, 1.0)) and (ak < 0.45)
                        non_curve_brake = (ak < -1.0) and (vk <= v_ahead_k + 0.35)
                        if low_speed_yield or non_curve_brake:
                            yielded = True
                            break
                y_yield = 1.0 if yielded else 0.0
                yield_mask = True

    return y_act, act_mask, y_tbin, time_mask, y_yield, yield_mask


def _label_candidate_edges(
    *,
    cand: CandidateGraph,
    vmap: Mapping[str, VehicleV2VState],
    s_idx: int,
    t_cur: float,
    network: RoadNetwork,
    cw_table: Any,
    ext_conflicts: Mapping[tuple[str, str], Any],
    trace: _RolloutTrace,
    ped_step_pos: Mapping[tuple[str, int], int],
    get_cross_time: Callable[[str, str, float], float | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute retrospective precedence and interaction labels for candidate edges."""
    p = cand.num_pairs
    y_prec = np.zeros((p,), dtype=np.float32)
    y_prec_mask = np.zeros((p,), dtype=bool)
    y_inter = np.zeros((p,), dtype=np.float32)
    y_inter_mask = np.zeros((p,), dtype=bool)

    for e in range(p):
        u = int(cand.pair_u[e])
        v = int(cand.pair_v[e])
        etype = int(cand.pair_edge_type[e])
        uid = cand.node_ids[u]
        vid_v = cand.node_ids[v]
        stu = vmap.get(uid)
        stv = vmap.get(vid_v)

        if etype == EDGE_TYPE_PEDESTRIAN:
            if stv is None or cw_table is None:
                continue
            mv = stv.upcoming_movement_id
            cw_id = trace.ped_cw_id.get(uid)
            if mv is None or cw_id is None:
                continue
            cc = cw_table.conflict_between(mv, cw_id)
            if cc is None:
                continue
            tv = get_cross_time(vid_v, mv, float(cc.s_enter_veh))
            p_prog = trace.ped_cross_prog.get(uid)
            if tv is None or not p_prog:
                continue
            if trace.ped_dir[uid] == 1:
                u_lo, u_hi = cc.u_enter_ped, cc.u_exit_ped
            else:
                u_lo = cc.crosswalk_len - cc.u_exit_ped
                u_hi = cc.crosswalk_len - cc.u_enter_ped
            t_p_in = _interpolate_crossing_time(p_prog, u_lo)
            t_p_out = _interpolate_crossing_time(p_prog, u_hi)
            if t_p_in is None:
                t_p_in = p_prog[0][1]
            if t_p_out is None:
                t_p_out = trace.ped_trip_finish.get(uid, p_prog[-1][1])
            if max(tv, t_p_out) >= t_cur - 0.1:
                ppos_e = ped_step_pos.get((uid, s_idx))
                ped_state_now = (
                    trace.ped_traj[uid][ppos_e][2]
                    if (uid in trace.ped_traj and ppos_e is not None)
                    else "crossing"
                )
                t_step_off_p = trace.ped_trip_step_off.get(
                    uid, trace.ped_first_cross_t.get(uid, t_p_in)
                )
                if ped_state_now != "crossing" and tv < t_step_off_p - 0.25:
                    y_inter[e] = 0.0
                else:
                    gap_s = max(0.0, t_p_in - tv, tv - t_p_out)
                    y_inter[e] = 1.0 if gap_s <= 3.5 else 0.0
                y_inter_mask[e] = True
            continue

        if stu is None or stv is None:
            continue
        if etype == EDGE_TYPE_CONFLICT:
            mu = stu.upcoming_movement_id
            mv = stv.upcoming_movement_id
            if mu is None or mv is None:
                continue
            cz = ext_conflicts.get((mu, mv)) or network.conflict_between(mu, mv)
            if cz is None:
                continue
            tu = get_cross_time(uid, mu, cz.s_enter_a)
            tv = get_cross_time(vid_v, mv, cz.s_enter_b)
            if tu is not None and tv is not None and max(tu, tv) >= t_cur - 0.1:
                y_prec[e] = 1.0 if tu < tv else 0.0
                y_prec_mask[e] = True
                y_inter[e] = 1.0 if abs(tu - tv) <= 3.5 else 0.0
                y_inter_mask[e] = True
        elif etype == EDGE_TYPE_FOLLOW:
            gap_t = float(cand.tau_in_v[e] - cand.tau_out_u[e])
            y_inter[e] = 1.0 if gap_t <= 2.5 else 0.0
            y_inter_mask[e] = True
        else:
            raise ValueError(f"Unknown candidate edge type {etype!r} in Suite B extraction.")

    return y_prec, y_prec_mask, y_inter, y_inter_mask


def _extract_retrospective_samples(
    network: RoadNetwork,
    trace: _RolloutTrace,
    *,
    dt_ctrl: float,
    has_pedestrians: bool,
) -> tuple[tuple[JunctionStepSample, ...], ...]:
    """Pass 2: extract offline retrospective DBN supervision targets matching `dataset.py`."""
    cw_table = get_crosswalk_conflict_table(network) if has_pedestrians else None
    ext_conflicts = get_extended_conflict_table(network)

    veh_step_pos: dict[tuple[str, int], int] = {
        (vid, row[0]): pos_i
        for vid, traj in trace.veh_traj.items()
        for pos_i, row in enumerate(traj)
    }
    ped_step_pos: dict[tuple[str, int], int] = {
        (pid, prow[0]): pos_i
        for pid, ptraj in trace.ped_traj.items()
        for pos_i, prow in enumerate(ptraj)
    }

    ped_mid_time: dict[str, float | None] = {}
    for pid, cw_len in trace.ped_cw_len.items():
        if pid in trace.ped_trip_step_off and pid in trace.ped_trip_finish:
            ped_mid_time[pid] = 0.5 * (trace.ped_trip_step_off[pid] + trace.ped_trip_finish[pid])
        else:
            prog = trace.ped_cross_prog.get(pid)
            ped_mid_time[pid] = _interpolate_crossing_time(prog, 0.5 * cw_len) if prog else None

    ref_s_cache: dict[str, float] = {}
    cross_time_cache: dict[tuple[str, str, float], float | None] = {}

    def _get_ref_s(mov_id: str) -> float:
        val = ref_s_cache.get(mov_id)
        if val is None:
            val = movement_conflict_ref_s(network, mov_id)
            ref_s_cache[mov_id] = val
        return val

    def _get_cross_time(vid: str, mov_id: str, s_target: float) -> float | None:
        key = (vid, mov_id, round(float(s_target), 3))
        if key in cross_time_cache:
            return cross_time_cache[key]
        recs = trace.mov_prog.get((vid, mov_id))
        t_c = _interpolate_crossing_time(recs, float(s_target)) if recs else None
        cross_time_cache[key] = t_c
        return t_c

    action_horizon_steps = max(1, int(round(1.0 / dt_ctrl)))
    min_action_steps = max(1, int(round(0.3 / dt_ctrl)))
    episode_timesteps: list[tuple[JunctionStepSample, ...]] = []

    for s_idx, t_cur, step_cands, step_vmap in trace.raw_steps:
        j_samples: list[JunctionStepSample] = []
        for jid in sorted(step_cands.keys()):
            cand = step_cands[jid]
            vmap = step_vmap[jid]
            n = cand.num_nodes

            y_action = np.full((n,), ACTION_CRUISE, dtype=np.int64)
            y_action_mask = np.zeros((n,), dtype=bool)
            y_time_bin = np.full((n,), 2, dtype=np.int64)
            y_time_mask = np.zeros((n,), dtype=bool)
            y_yield = np.zeros((n,), dtype=np.float32)
            y_yield_mask = np.zeros((n,), dtype=bool)

            for i, nid in enumerate(cand.node_ids):
                ntype = int(cand.node_types[i])
                if ntype == NODE_TYPE_PEDESTRIAN:
                    y_action[i], y_action_mask[i], y_time_bin[i], y_time_mask[i] = (
                        _label_pedestrian_node(nid, s_idx, t_cur, trace, ped_step_pos, ped_mid_time)
                    )
                elif ntype == NODE_TYPE_VEHICLE:
                    (
                        y_action[i],
                        y_action_mask[i],
                        y_time_bin[i],
                        y_time_mask[i],
                        y_yield[i],
                        y_yield_mask[i],
                    ) = _label_vehicle_node(
                        nid=nid,
                        node_idx=i,
                        jid=jid,
                        s_idx=s_idx,
                        t_cur=t_cur,
                        cand=cand,
                        vmap=vmap,
                        network=network,
                        trace=trace,
                        veh_step_pos=veh_step_pos,
                        get_ref_s=_get_ref_s,
                        get_cross_time=_get_cross_time,
                        action_horizon_steps=action_horizon_steps,
                        min_action_steps=min_action_steps,
                    )
                else:
                    raise ValueError(f"Unknown node_type={ntype!r} for node {nid!r}.")

            y_prec, y_prec_mask, y_inter, y_inter_mask = _label_candidate_edges(
                cand=cand,
                vmap=vmap,
                s_idx=s_idx,
                t_cur=t_cur,
                network=network,
                cw_table=cw_table,
                ext_conflicts=ext_conflicts,
                trace=trace,
                ped_step_pos=ped_step_pos,
                get_cross_time=_get_cross_time,
            )

            j_samples.append(
                JunctionStepSample(
                    step_idx=s_idx,
                    timestamp=t_cur,
                    cand=cand,
                    y_action=y_action,
                    y_action_mask=y_action_mask,
                    y_time_bin=y_time_bin,
                    y_time_mask=y_time_mask,
                    y_yield=y_yield,
                    y_yield_mask=y_yield_mask,
                    y_prec_u_before_v=y_prec,
                    y_prec_mask=y_prec_mask,
                    y_edge_interact=y_inter,
                    y_edge_interact_mask=y_inter_mask,
                )
            )
        if j_samples:
            episode_timesteps.append(tuple(j_samples))

    return tuple(episode_timesteps)


def record_zero_shot_dbn_episode(
    *,
    network: RoadNetwork,
    topology_name: str,
    seed: int,
    arrival_rate_veh_per_s: float,
    duration_s: float,
    max_time_s: float,
    controller: Callable[[TrafficSimulator], Mapping[str, float]],
    policy_label: str,
    dt_ctrl: float = 0.10,
    r_comm_m: float = R_COMM_DEFAULT_M,
    ped_rate_per_junction_s: float = 0.0,
    ped_mode: PedMode = "lightless_curb_assertive",
) -> EpisodeRecord:
    """Mirror `nextgen/data/dataset.py:generate_episode` Pass 1 + Pass 2 on `ZERO_SHOT_TEST`."""
    validate_zero_shot_test_spec(topology_name, seed)
    ped_rate = max(0.0, float(ped_rate_per_junction_s))
    trace = _collect_causal_rollout(
        network=network,
        topology_name=topology_name,
        seed=seed,
        arrival_rate_veh_per_s=arrival_rate_veh_per_s,
        duration_s=duration_s,
        max_time_s=max_time_s,
        controller=controller,
        policy_label=policy_label,
        dt_ctrl=dt_ctrl,
        r_comm_m=r_comm_m,
        ped_rate_per_junction_s=ped_rate,
        ped_mode=ped_mode,
    )
    timesteps = _extract_retrospective_samples(
        network,
        trace,
        dt_ctrl=dt_ctrl,
        has_pedestrians=ped_rate > 0.0,
    )
    return EpisodeRecord(
        split="zero_shot_test",  # type: ignore[arg-type]
        topology_name=topology_name,
        seed=int(seed),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
        policy_name=policy_label,  # type: ignore[arg-type]
        cohort_sha256=trace.cohort_sha256,
        dt_ctrl=float(dt_ctrl),
        sim_metrics=trace.sim_metrics,
        timesteps=timesteps,
        ped_rate_per_junction_s=ped_rate,
        ped_cohort_sha256=trace.ped_cohort_sha256,
    )


def check_calibration_gates(arms_dict: Mapping[str, Mapping[str, float]]) -> dict[str, bool]:
    """Verify the full learned DBN beats every structural/CPD ablation on NLL and Brier."""
    full = arms_dict["neural_dbn_full"]
    return {
        "beats_empty_edges_comb_nll": (
            full["combined_nll"] < arms_dict["neural_dbn_empty_edges"]["combined_nll"]
        ),
        "beats_empty_edges_time_bin_nll": (
            full["time_bin_nll"] < arms_dict["neural_dbn_empty_edges"]["time_bin_nll"]
        ),
        "beats_shuffled_parents_comb_nll": (
            full["combined_nll"] < arms_dict["neural_dbn_shuffled_parents"]["combined_nll"]
        ),
        "beats_shuffled_parents_time_bin_nll": (
            full["time_bin_nll"] < arms_dict["neural_dbn_shuffled_parents"]["time_bin_nll"]
        ),
        "beats_unlearned_prior_comb_nll": (
            full["combined_nll"] < arms_dict["unlearned_prior_dbn"]["combined_nll"]
        ),
        "beats_uniform_cpd_comb_nll": (
            full["combined_nll"] < arms_dict["neural_dbn_uniform_cpd"]["combined_nll"]
        ),
        "beats_unlearned_prior_yield_brier": (
            full["yield_brier"] < arms_dict["unlearned_prior_dbn"]["yield_brier"]
        ),
        "beats_empty_edges_yield_brier": (
            full["yield_brier"] < arms_dict["neural_dbn_empty_edges"]["yield_brier"]
        ),
    }


def check_pedestrian_root_gates(arms_dict: Mapping[str, Mapping[str, float]]) -> dict[str, bool]:
    """Verify learned pedestrian root CPDs and edge weights beat uniform/empty ablations."""
    full = arms_dict["neural_dbn_full"]
    empty = arms_dict["neural_dbn_empty_edges"]
    unif = arms_dict["neural_dbn_uniform_cpd"]
    return {
        "ped_samples_present": bool(
            full["n_ped_action_samples"] > 0
            and full["n_ped_time_samples"] > 0
            and full["n_ped_edge_samples"] > 0
        ),
        "ped_action_nll_below_uniform": full["ped_action_nll"] < unif["ped_action_nll"],
        "ped_time_bin_nll_below_uniform": full["ped_time_bin_nll"] < unif["ped_time_bin_nll"],
        "ped_edge_bce_beats_empty_edges": full["ped_edge_bce"] < empty["ped_edge_bce"],
        "ped_edge_bce_beats_uniform_cpd": full["ped_edge_bce"] < unif["ped_edge_bce"],
        "ped_omega_positive_separation": (
            full["ped_edge_mean_omega_pos"] > full["ped_edge_mean_omega_neg"] + 0.10
        ),
    }


def run_suite_b_zero_shot_calibration(
    dbn: NeuralDBNUpdater,
    pol: DBNWeavingPolicy,
    meu_cfg: MEUConfig,
    *,
    seeds: Sequence[int] = SUITE_B_SEEDS,
    duration_s: float = 45.0,
    arrival_rate_veh_per_s: float = 0.80,
    max_time_s: float = 70.0,
    on_policy_mode: Literal["pure", "meu"] = "pure",
    include_pedestrians: bool = True,
    ped_arrival_rate_veh_per_s: float = 0.75,
    ped_rate_per_junction_s: float = 0.15,
    ped_max_time_s: float = 75.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Suite B zero-shot DBN calibration with per-junction belief cache parity.

    Evaluates three rollout regimes on `unseen_grid3x3_asym`:
      (a) Behavioral rollouts (cars-only),
      (b) On-policy rollouts (`neural_dbn_pure` or `neural_dbn_meu`),
      (c) Zero-shot crosswalk pedestrian rollouts verifying learned pedestrian root CPDs.
    """
    t0 = time.perf_counter()
    network = ALL_TOPOLOGIES[SUITE_B_TOPOLOGY].build_network()
    unlearned = UnlearnedPriorDBN()
    behav_policies: tuple[BehaviorPolicyName, ...] = ("gap_weave", "cautious_yield", "noisy_modulate")
    onpol_label = "neural_dbn_pure" if on_policy_mode == "pure" else "neural_dbn_meu"

    behav_episodes: list[EpisodeRecord] = []
    onpol_episodes: list[EpisodeRecord] = []
    ped_episodes: list[EpisodeRecord] = []

    for idx, seed in enumerate(seeds):
        validate_zero_shot_test_spec(SUITE_B_TOPOLOGY, int(seed))
        pol_name = behav_policies[idx % len(behav_policies)]
        behav_episodes.append(
            record_zero_shot_dbn_episode(
                network=network,
                topology_name=SUITE_B_TOPOLOGY,
                seed=int(seed),
                arrival_rate_veh_per_s=arrival_rate_veh_per_s,
                duration_s=duration_s,
                max_time_s=max_time_s,
                controller=_CausalRolloutPolicy(network, pol_name, seed=int(seed)),
                policy_label=pol_name,
            )
        )
        onpol_episodes.append(
            record_zero_shot_dbn_episode(
                network=network,
                topology_name=SUITE_B_TOPOLOGY,
                seed=int(seed),
                arrival_rate_veh_per_s=arrival_rate_veh_per_s,
                duration_s=duration_s,
                max_time_s=max_time_s,
                controller=EmergentDBNCoordinator(
                    dbn, pol, mode=on_policy_mode, ablation="none", meu_config=meu_cfg, deterministic=True
                ),
                policy_label=onpol_label,
            )
        )
        if include_pedestrians:
            ped_episodes.append(
                record_zero_shot_dbn_episode(
                    network=network,
                    topology_name=SUITE_B_TOPOLOGY,
                    seed=int(seed),
                    arrival_rate_veh_per_s=ped_arrival_rate_veh_per_s,
                    duration_s=duration_s,
                    max_time_s=ped_max_time_s,
                    controller=EmergentDBNCoordinator(
                        dbn,
                        pol,
                        mode=on_policy_mode,
                        ablation="none",
                        meu_config=meu_cfg,
                        deterministic=True,
                    ),
                    policy_label=onpol_label,
                    ped_rate_per_junction_s=ped_rate_per_junction_s,
                    ped_mode="lightless_curb_assertive",
                )
            )

    def _eval_five_arms(eps: Sequence[EpisodeRecord]) -> dict[str, dict[str, float]]:
        return {
            "neural_dbn_full": evaluate_dbn_model(dbn, eps, ablation="none", verify_dag=True),
            "neural_dbn_empty_edges": evaluate_dbn_model(dbn, eps, ablation="empty_edges"),
            "neural_dbn_shuffled_parents": evaluate_dbn_model(
                dbn, eps, ablation="shuffled_parents", ablation_seed=42
            ),
            "unlearned_prior_dbn": evaluate_dbn_model(unlearned, eps, ablation="none"),
            "neural_dbn_uniform_cpd": evaluate_dbn_model(dbn, eps, ablation="uniform_cpd"),
        }

    behav_arms = _eval_five_arms(behav_episodes)
    onpol_arms = _eval_five_arms(onpol_episodes)
    ped_arms = _eval_five_arms(ped_episodes) if include_pedestrians else {}

    wall_s = time.perf_counter() - t0
    onpol_summary = summarize_episodes(onpol_episodes)
    out: dict[str, Any] = {
        "topology_name": SUITE_B_TOPOLOGY,
        "seeds": [int(s) for s in seeds],
        "duration_s": float(duration_s),
        "arrival_rate_veh_per_s": float(arrival_rate_veh_per_s),
        "max_time_s": float(max_time_s),
        "per_junction_cache": True,
        "on_policy_mode": on_policy_mode,
        "on_policy_controller": onpol_label,
        "wall_time_s": round(wall_s, 2),
        "cohort_sha256_by_seed": {str(ep.seed): ep.cohort_sha256 for ep in behav_episodes},
        "behavioral_rollout_summary": summarize_episodes(behav_episodes),
        "behavioral_rollout_arms": behav_arms,
        "behavioral_id3_gates": check_calibration_gates(behav_arms),
        "on_policy_id3_gates": check_calibration_gates(onpol_arms),
    }
    if on_policy_mode == "pure":
        out["on_policy_pure_summary"] = onpol_summary
        out["on_policy_pure_arms"] = onpol_arms
    else:
        out["on_policy_meu_summary"] = onpol_summary
        out["on_policy_meu_arms"] = onpol_arms

    if include_pedestrians:
        out["pedestrian_scenario_id"] = "unseen_grid3x3_asym_pedestrians"
        out["ped_arrival_rate_veh_per_s"] = float(ped_arrival_rate_veh_per_s)
        out["ped_rate_per_junction_s"] = float(ped_rate_per_junction_s)
        out["ped_cohort_sha256_by_seed"] = {str(ep.seed): ep.ped_cohort_sha256 for ep in ped_episodes}
        out["zero_shot_pedestrian_summary"] = summarize_episodes(ped_episodes)
        out["zero_shot_pedestrian_arms"] = ped_arms
        out["zero_shot_pedestrian_id3_gates"] = check_calibration_gates(ped_arms)
        out["zero_shot_pedestrian_root_gates"] = check_pedestrian_root_gates(ped_arms)

    if verbose:
        print(
            f"\n=== Suite B: Zero-Shot DBN Calibration ({SUITE_B_TOPOLOGY}, "
            f"per_junction_cache=True, seeds={list(seeds)}, {wall_s:.1f}s) ===",
            flush=True,
        )
        regimes: list[tuple[str, Mapping[str, Mapping[str, float]]]] = [
            ("Behavioral (Cars-Only)", behav_arms),
            (f"On-Policy ({onpol_label})", onpol_arms),
        ]
        if include_pedestrians:
            regimes.append((f"Zero-Shot Pedestrians ({onpol_label})", ped_arms))
        for label, d in regimes:
            print(f"  [{label}]", flush=True)
            for arm_name, m in d.items():
                ped_s = (
                    f" | ped(A={m['ped_action_nll']:.3f}, T={m['ped_time_bin_nll']:.3f}, "
                    f"eBCE={m['ped_edge_bce']:.3f}, "
                    f"w+={m['ped_edge_mean_omega_pos']:.2f}/w-={m['ped_edge_mean_omega_neg']:.2f})"
                    if m.get("n_ped_edge_samples", 0) > 0
                    else ""
                )
                print(
                    f"    {arm_name:28s} | comb_NLL={m['combined_nll']:.4f} "
                    f"(A={m['action_nll']:.4f}, T={m['time_bin_nll']:.4f}, Y={m['yield_nll']:.4f}) | "
                    f"Brier={m['yield_brier']:.4f} ECE={m['yield_ece']:.4f} "
                    f"Prec={m['precedence_acc']:.4f}{ped_s}",
                    flush=True,
                )
    return out


__all__ = [
    "check_calibration_gates",
    "check_pedestrian_root_gates",
    "record_zero_shot_dbn_episode",
    "run_suite_b_zero_shot_calibration",
]
