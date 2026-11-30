"""Emergent per-vehicle rewards, DAG-causal collision credit, and return scaling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from nextgen.env.geometry import obb_signed_distance
from nextgen.env.pedestrians import PedestrianV2XState
from nextgen.env.simulator import VehicleV2VState
from nextgen.policy.weaving_policy import VehicleDBNContext


@dataclass(frozen=True)
class RewardConfig:
    veh_collision_penalty: float = 140.0
    ped_collision_penalty: float = 160.0
    clearance_threshold_m: float = 0.80
    clearance_weight: float = 1.20
    ped_clearance_threshold_m: float = 1.00
    ped_clearance_weight: float = 1.50
    delay_weight: float = 0.65
    effort_weight: float = 0.002
    jerk_weight: float = 0.005
    curve_overspeed_weight: float = 0.14
    j_max_mps3: float = 4.0


class _RunningMeanStd:
    """Welford online running mean/std tracker for MAPPO return scaling."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = float(eps)

    @property
    def std(self) -> float:
        return max(1.0, math.sqrt(max(self.var, 1e-6)))

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return
        b_mean, b_var, b_cnt = float(arr.mean()), float(arr.var()), float(arr.size)
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean += delta * (b_cnt / tot)
        self.var = (
            self.var * self.count
            + b_var * b_cnt
            + (delta * delta) * self.count * b_cnt / tot
        ) / tot
        self.count = tot


def _point_to_obb_signed_distance(
    px: float,
    py: float,
    radius: float,
    cx: float,
    cy: float,
    yaw: float,
    length: float,
    width: float,
) -> float:
    dx, dy = px - cx, py - cy
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    qx, qy = max(0.0, abs(lx) - 0.5 * length), max(0.0, abs(ly) - 0.5 * width)
    outside = math.hypot(qx, qy)
    dist = outside if (qx > 0.0 or qy > 0.0) else max(abs(lx) - 0.5 * length, abs(ly) - 0.5 * width)
    return dist - radius


def _resolve_dag_causal_culprits(
    vi: str,
    vj: str,
    cur_parents_of: Mapping[str, set[str]],
    recent_parents: Mapping[tuple[str, str], float],
    t_now: float,
    lookback_s: float = 1.5,
) -> tuple[str, ...]:
    """Assign collision/scrape blame to the yielding child `i` for directed edge `j -> i`.

    Because the DAG omits child->parent edges, a priority parent `j` cannot observe its
    yielding child `i` in `ctx.parents`; blaming `j` just injects noise into the actor.
    """
    ji = vj in cur_parents_of.get(vi, ())
    ij = vi in cur_parents_of.get(vj, ())
    if ji != ij:
        return (vi,) if ji else (vj,)
    tj_i = recent_parents.get((vj, vi), -1e9)
    ti_j = recent_parents.get((vi, vj), -1e9)
    rec_ji = (t_now - tj_i) <= lookback_s
    rec_ij = (t_now - ti_j) <= lookback_s
    if rec_ji != rec_ij:
        return (vi,) if rec_ji else (vj,)
    if rec_ji and rec_ij:
        return (vi,) if tj_i > ti_j else (vj,)
    return (vi, vj)


def _extract_new_collisions(
    step_collisions: Sequence[Any],
    ped_events_slice: Sequence[Any],
    penalized_veh: set[tuple[str, str]],
    penalized_ped: set[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Return only the first substep each unique veh-veh or veh-ped pair enters collision."""
    new_v: list[tuple[str, str]] = []
    for ev in step_collisions:
        pair = (ev.veh_i, ev.veh_j) if ev.veh_i < ev.veh_j else (ev.veh_j, ev.veh_i)
        if pair not in penalized_veh:
            penalized_veh.add(pair)
            new_v.append(pair)
    new_p: list[str] = []
    for pe in ped_events_slice:
        pkey = (pe.veh_id, pe.ped_id)
        if pkey not in penalized_ped:
            penalized_ped.add(pkey)
            new_p.append(pe.veh_id)
    return new_v, new_p


def compute_step_emergent_rewards(
    prev_states: Mapping[str, VehicleV2VState],
    next_states: Mapping[str, VehicleV2VState],
    contexts: Mapping[str, VehicleDBNContext],
    cmds: Mapping[str, float],
    new_veh_coll_pairs: Sequence[tuple[str, str]],
    new_ped_coll_vids: Sequence[str],
    cur_parents_of: Mapping[str, set[str]],
    recent_parents: Mapping[tuple[str, str], float],
    t_now: float,
    dt_ctrl: float,
    *,
    next_ped_states: Mapping[str, PedestrianV2XState] | None = None,
    cfg: RewardConfig = RewardConfig(),
) -> dict[str, float]:
    """Compute per-vehicle rewards with once-per-pair DAG-causal collision credit."""
    coll_pen: dict[str, float] = {}
    for vi, vj in new_veh_coll_pairs:
        culprits = _resolve_dag_causal_culprits(vi, vj, cur_parents_of, recent_parents, t_now)
        share = (
            float(cfg.veh_collision_penalty)
            if len(culprits) == 1
            else 0.65 * float(cfg.veh_collision_penalty)
        )
        for c_vid in culprits:
            coll_pen[c_vid] = coll_pen.get(c_vid, 0.0) + share
    for vid_p in new_ped_coll_vids:
        coll_pen[vid_p] = coll_pen.get(vid_p, 0.0) + float(cfg.ped_collision_penalty)

    clear_pen: dict[str, float] = {}
    if cfg.clearance_weight > 0.0 and len(next_states) >= 2:
        nxt_list = list(next_states.values())
        thr = float(cfg.clearance_threshold_m)
        for i in range(len(nxt_list) - 1):
            a = nxt_list[i]
            for j in range(i + 1, len(nxt_list)):
                b = nxt_list[j]
                if abs(a.x - b.x) > 8.0 or abs(a.y - b.y) > 8.0:
                    continue
                bound = 0.5 * (math.hypot(a.L, a.W) + math.hypot(b.L, b.W)) + thr
                if math.hypot(a.x - b.x, a.y - b.y) > bound:
                    continue
                _, sd = obb_signed_distance(
                    (a.x, a.y), a.yaw, a.L, a.W, (b.x, b.y), b.yaw, b.L, b.W
                )
                if sd < thr:
                    pen = float(cfg.clearance_weight) * (
                        ((thr - max(0.0, sd)) / max(thr, 1e-3)) ** 2
                    )
                    for c_vid in _resolve_dag_causal_culprits(
                        a.id, b.id, cur_parents_of, recent_parents, t_now
                    ):
                        clear_pen[c_vid] = max(clear_pen.get(c_vid, 0.0), pen)

    if cfg.ped_clearance_weight > 0.0 and next_ped_states:
        p_thr = float(cfg.ped_clearance_threshold_m)
        for vid, st in next_states.items():
            for ped in next_ped_states.values():
                if ped.state != "crossing" or abs(st.x - ped.x) > 6.5 or abs(st.y - ped.y) > 6.5:
                    continue
                sd_p = _point_to_obb_signed_distance(
                    ped.x, ped.y, ped.radius_m, st.x, st.y, st.yaw, st.L, st.W
                )
                if sd_p < p_thr:
                    pen = float(cfg.ped_clearance_weight) * (
                        ((p_thr - max(0.0, sd_p)) / max(p_thr, 1e-3)) ** 2
                    )
                    clear_pen[vid] = max(clear_pen.get(vid, 0.0), pen)

    rewards: dict[str, float] = {}
    max_da = max(1e-3, float(cfg.j_max_mps3) * float(dt_ctrl))
    for vid, st_prev in prev_states.items():
        st_next = next_states.get(vid)
        v_cur = float(st_next.v) if st_next is not None else float(st_prev.v)
        v_max = max(1.0, float(st_prev.v_max))
        a_scale = max(1.0, float(st_prev.a_max), abs(float(st_prev.a_min)))
        a_cmd = float(cmds.get(vid, 0.0))

        delay_p = float(cfg.delay_weight) * float(dt_ctrl) * max(
            0.0, 1.0 - min(v_cur, v_max) / v_max
        )
        eff_p = float(cfg.effort_weight) * ((a_cmd / a_scale) ** 2)
        jerk_p = float(cfg.jerk_weight) * min(4.0, (abs(a_cmd - float(st_prev.a)) / max_da) ** 2)
        curve_p = 0.0
        ctx = contexts.get(vid)
        if ctx is not None and cfg.curve_overspeed_weight > 0.0:
            v_cap_now = float(ctx.ego_feat[22]) * 15.0
            v_cap_ahead = float(ctx.ego_feat[23]) * 15.0
            dist_sharp = float(ctx.ego_feat[24]) * 45.0
            v_lim_now = min(v_max, float(st_prev.speed_limit))
            if v_cap_ahead < v_lim_now - 0.15:
                d_entry = dist_sharp
                if (
                    st_prev.turn_intent in ("L", "R")
                    and math.isfinite(st_prev.dist_to_junction)
                    and st_prev.dist_to_junction >= 0.0
                ):
                    d_entry = min(d_entry, float(st_prev.dist_to_junction))
                a_env = min(0.42 * abs(float(st_prev.a_min)), 2.25)
                d_avail = max(0.2, d_entry - max(0.0, float(st_prev.v) * 0.45) - 1.2)
                v_smooth = min(
                    v_cap_now, math.sqrt(v_cap_ahead * v_cap_ahead + 2.0 * a_env * d_avail)
                )
                over = max(
                    0.0,
                    (float(st_prev.v) + max(0.0, a_cmd) * 0.25) - (v_smooth - 0.15),
                    v_cur - v_smooth,
                )
                if over > 0.0:
                    curve_p = float(cfg.curve_overspeed_weight) * (over * over)
        rewards[vid] = -(
            delay_p + coll_pen.get(vid, 0.0) + clear_pen.get(vid, 0.0) + eff_p + jerk_p + curve_p
        )
    return rewards


__all__ = [
    "RewardConfig",
    "_RunningMeanStd",
    "_extract_new_collisions",
    "_resolve_dag_causal_culprits",
    "compute_step_emergent_rewards",
]
