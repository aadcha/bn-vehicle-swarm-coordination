"""Training-time DBN-grounded teacher for closed-loop DAgger supervision.

Strictly training-time only — never imported or deployed at evaluation/runtime.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_DIVERGING,
    CONFLICT_SUBTYPE_MERGING,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    compute_route_curve_lookahead,
)
from nextgen.env.geometry import jerk_stopping_distance
from nextgen.env.network import RoadNetwork
from nextgen.env.simulator import VehicleV2VState
from nextgen.policy.meu import (
    MEUConfig,
    _BIN_HI,
    _BIN_LO,
    _BIN_WIDTH,
    _IDX_FOLLOW_CHK,
    _IDX_FOLLOW_END,
    _IDX_PROGRESS_1P5S,
    _ROLLOUT_DT,
    _ROLLOUT_T,
    _crossing_time_and_speed,
    _rollout_ego_candidates,
)
from nextgen.policy.weaving_policy import VehicleDBNContext


def _compute_curve_accel_cap(
    st: VehicleV2VState, network: RoadNetwork, cfg: MEUConfig
) -> float:
    a_min, a_max = float(st.a_min), float(st.a_max)
    v0, a0, v_max = max(0.0, float(st.v)), float(st.a), max(0.5, float(st.v_max))
    v_lim = max(0.5, min(v_max, float(st.speed_limit)))

    v_cap_now, v_cap_ahead, dist_sharp = compute_route_curve_lookahead(st, network, horizon_m=45.0)
    a_comf = min(0.40 * abs(a_min), 2.15)
    a_ego_cap = min(a_max, (v_lim - v0) / 0.45)

    if v_cap_ahead < v_lim - 0.15 and dist_sharp < 44.5:
        d_entry = dist_sharp
        if (
            st.turn_intent in ("L", "R")
            and math.isfinite(st.dist_to_junction)
            and st.dist_to_junction >= 0.0
        ):
            d_entry = min(d_entry, float(st.dist_to_junction))
        t_ramp = max(0.0, (a0 + a_comf) / float(cfg.j_max_mps3))
        d_ramp = max(0.0, v0 * t_ramp + 0.5 * max(0.0, a0) * t_ramp * t_ramp) * 0.85 + 1.8
        d_avail = max(0.3, d_entry - d_ramp)
        v_tgt_curve = min(
            v_lim,
            max(0.5, v_cap_now - 0.35),
            math.sqrt(v_cap_ahead * v_cap_ahead + 2.0 * a_comf * d_avail),
        )
        if v0 > v_tgt_curve + 0.05:
            a_kin = (v_cap_ahead * v_cap_ahead - v0 * v0) / (2.0 * max(0.4, d_avail))
            a_ego_cap = min(
                a_ego_cap, max(a_min, min((v_tgt_curve - v0) / 0.35, max(-1.35 * a_comf, a_kin)))
            )
        else:
            a_ego_cap = min(a_ego_cap, (v_tgt_curve - v0) / 0.45)

    return max(a_min, min(a_max, a_ego_cap, (max(0.5, v_cap_now - 0.30) - v0) / 0.35))


def _interval_overlap_prob(
    tau_in: np.ndarray,
    tau_out: np.ndarray,
    dt_margin: np.ndarray | float,
    pad_t: float,
    parent_tau_in: float,
    parent_tau_out: float,
    b_t_j: np.ndarray,
) -> np.ndarray:
    """Integrate ego/parent conflict-window overlap probability against parent's `b_T_j` bins."""
    fin = np.isfinite(tau_in)
    lower = (tau_in - dt_margin - pad_t)[:, None] - parent_tau_out
    if parent_tau_in <= 0.0:
        upper = np.where(
            tau_out[:, None] > 0.0,
            float("inf"),
            (tau_out + pad_t)[:, None] - parent_tau_in,
        )
    else:
        upper = (tau_out + pad_t)[:, None] - parent_tau_in
    inter = np.maximum(
        0.0, np.minimum(_BIN_HI[None, :], upper) - np.maximum(_BIN_LO[None, :], lower)
    )
    return np.where(fin[:, None], np.clip(inter / _BIN_WIDTH[None, :], 0.0, 1.0), 0.0) @ b_t_j


def _follow_edge_collision_prob(
    parent: Any,
    omega: float,
    s_grid: np.ndarray,
    v_grid: np.ndarray,
    a_grid: np.ndarray,
    a_min: float,
    cfg: MEUConfig,
) -> np.ndarray:
    jm = float(cfg.j_max_mps3)
    gap0 = float(parent.follow_gap_m)
    v_j0 = max(0.0, float(parent.follow_v_j))
    a_j0 = float(parent.follow_a_j)
    a_min_j = min(-0.5, float(parent.follow_a_min_j))
    v_max_j = max(1.0, float(parent.follow_v_max_j))
    mode_a = np.array(
        [
            min(2.8, cfg.follow_mode_accels[0]),
            cfg.follow_mode_accels[1],
            max(a_min_j, cfg.follow_mode_accels[2]),
            max(a_min_j, cfg.follow_mode_accels[3]),
        ]
    )

    s_j = np.zeros((_IDX_FOLLOW_END + 1, 4))
    v_j = np.full((_IDX_FOLLOW_END + 1, 4), v_j0)
    a_j = np.full((_IDX_FOLLOW_END + 1, 4), a_j0)
    sc, vc, ac = np.zeros(4), np.full(4, v_j0), np.full(4, a_j0)
    for si in range(_IDX_FOLLOW_END):
        h = float(_ROLLOUT_DT[si])
        a_nxt = np.clip(ac + np.clip(mode_a - ac, -jm * h, jm * h), a_min_j, 2.8)
        v_nxt = np.clip(vc + a_nxt * h, 0.0, v_max_j)
        a_eff = (v_nxt - vc) / h
        sc = sc + 0.5 * (vc + v_nxt) * h
        vc = v_nxt
        ac = np.where((v_nxt <= 1e-9) & (a_eff <= 0.0), 0.0, a_eff)
        s_j[si + 1], v_j[si + 1], a_j[si + 1] = sc, vc, ac

    min_gap = np.min(gap0 + s_j[:, None, :] - s_grid[: _IDX_FOLLOW_END + 1, :, None], axis=0)
    idx = _IDX_FOLLOW_CHK
    des_buf = 1.60 + 0.28 * v_grid[idx][:, None]
    m_stop = (
        (gap0 + s_j[idx][None, :] - s_grid[idx][:, None])
        + jerk_stopping_distance(v_j[idx], a_j[idx], a_min_j, jm)[None, :]
        - jerk_stopping_distance(v_grid[idx], a_grid[idx], a_min, jm)[:, None]
    )
    p_mode = np.maximum(
        np.clip((1.65 - min_gap) / 1.65, 0.0, 1.0),
        np.clip((des_buf - m_stop) / np.maximum(1.5, des_buf), 0.0, 1.0),
    )
    return np.clip(omega * (p_mode @ np.asarray(parent.b_A_j, dtype=np.float64)), 0.0, 1.0)


def compute_dbn_teacher_action(
    ctx: VehicleDBNContext, network: RoadNetwork, *, meu_cfg: MEUConfig | None = None
) -> float:
    """Compute a DBN-grounded teacher acceleration strictly from `(ctx, network)` for DAgger."""
    cfg = meu_cfg if meu_cfg is not None else MEUConfig()
    st = ctx.state
    a_min, a_max = float(st.a_min), float(st.a_max)
    v0, a0, v_max = max(0.0, float(st.v)), float(st.a), max(0.5, float(st.v_max))
    a_scale = max(1.0, a_max, abs(a_min))

    a_ego_cap = _compute_curve_accel_cap(st, network, cfg)
    active_parents = [p for p in ctx.parents if p.omega > 0.03]
    if not active_parents or a_ego_cap <= a_min + 1e-4:
        return float(a_ego_cap if active_parents or a_ego_cap > a_min else a_min)

    a_cands = np.unique(
        np.clip(
            np.concatenate(
                [
                    np.linspace(a_min, a_ego_cap, 19),
                    np.array([a0, 0.0, a_ego_cap, 0.5 * a_min, 0.25 * a_min, 0.10 * a_min]),
                ]
            ),
            a_min,
            a_ego_cap,
        )
    )
    s_grid, v_grid, a_grid = _rollout_ego_candidates(ctx, network, a_cands, cfg)
    k_cnt = int(a_cands.shape[0])
    jm = float(cfg.j_max_mps3)
    log_surv = np.zeros(k_cnt, dtype=np.float64)
    severity_pen = np.zeros(k_cnt, dtype=np.float64)
    v_imp = v_grid[min(5, int(v_grid.shape[0]) - 1)]

    for parent in active_parents:
        omega = float(max(0.0, min(1.0, parent.omega)))
        if parent.edge_type in (EDGE_TYPE_CONFLICT, EDGE_TYPE_PEDESTRIAN):
            is_ped = parent.edge_type == EDGE_TYPE_PEDESTRIAN
            pad_m, pad_t = (1.60, 0.48) if is_ped else (1.20, 0.32)
            phys_m = 0.35 if is_ped else 0.30
            d_ex_raw = float(parent.d_exit_i)
            d_ex = d_ex_raw + pad_m
            if d_ex <= 0.0:
                continue

            # Keep hard overlap anchored to physical entry (not d_ent_raw - pad_m) so max braking
            # stays feasible right up to the conflict boundary.
            d_ent_raw = float(parent.d_enter_i)
            d_ent = max(0.05, d_ent_raw - phys_m) if d_ent_raw > 0.05 else d_ent_raw
            tau_in_i, _ = _crossing_time_and_speed(s_grid, v_grid, d_ent, v0)
            tau_out_i, v_exit_i = _crossing_time_and_speed(s_grid, v_grid, d_ex, v0)
            fin = np.isfinite(tau_in_i)
            tau_out_i = np.where(fin, np.maximum(tau_out_i, tau_in_i + 0.20), float("inf"))

            if (
                parent.edge_type == EDGE_TYPE_CONFLICT
                and parent.conflict_subtype in (CONFLICT_SUBTYPE_MERGING, CONFLICT_SUBTYPE_DIVERGING)
                and parent.v_j_exit > 0.1
            ):
                dv = np.maximum(0.0, v_exit_i - float(parent.v_j_exit))
                dt_m = (dv * dv) / (2.0 * max(1.0, abs(a_min)) * max(2.0, float(parent.v_j_exit)))
            else:
                dt_m = np.zeros(k_cnt, dtype=np.float64)

            p_ti, p_to = float(parent.tau_in_j), float(parent.tau_out_j)
            b_t_j = np.asarray(parent.b_T_j, dtype=np.float64)
            p_ov = _interval_overlap_prob(tau_in_i, tau_out_i, dt_m, pad_t, p_ti, p_to, b_t_j)

            # Soft comfort buffer only when the car still has room to stop before it
            if d_ent_raw > pad_m + 0.25:
                tau_in_b, _ = _crossing_time_and_speed(s_grid, v_grid, d_ent_raw - pad_m, v0)
                tau_out_b = np.where(
                    np.isfinite(tau_in_b), np.maximum(tau_out_i, tau_in_b + 0.20), float("inf")
                )
                p_ov_b = _interval_overlap_prob(
                    tau_in_b, tau_out_b, dt_m, pad_t, p_ti, p_to, b_t_j
                )
                p_ov = np.maximum(p_ov, 0.55 * p_ov_b)

            # Discourage creeping past the stop line into the box while an imminent conflict crosses
            if (
                (not is_ped)
                and omega > 0.20
                and 0.05 < d_ent_raw < 14.0
                and p_to > 0.15
                and math.isfinite(st.dist_to_junction)
                and 0.20 < float(st.dist_to_junction) < d_ent_raw
            ):
                d_box = max(0.15, float(st.dist_to_junction) - 0.55)
                tau_in_x, _ = _crossing_time_and_speed(s_grid, v_grid, d_box, v0)
                tau_out_x = np.where(
                    np.isfinite(tau_in_x), np.maximum(tau_out_i, tau_in_x + 0.20), float("inf")
                )
                p_ov_x = _interval_overlap_prob(tau_in_x, tau_out_x, 0.0, pad_t, p_ti, p_to, b_t_j)
                p_ov = np.maximum(p_ov, 0.70 * p_ov_x)

            if d_ent_raw > -1.5 and float(p_ov.max()) > 0.05:
                idx = _IDX_FOLLOW_CHK
                d_rem = max(0.0, d_ent_raw - phys_m) - s_grid[idx]
                stop_short = np.clip(
                    (jerk_stopping_distance(v_grid[idx], a_grid[idx], a_min, jm) - d_rem) / 2.2,
                    0.0,
                    1.0,
                )
                p_ov = np.maximum(
                    p_ov, np.where(p_ov > 0.03, stop_short * np.minimum(1.0, p_ov * 3.0), 0.0)
                )
                # Kinetic severity tie-breaker so braking strictly beats ramming on unavoidable risk
                severity_pen += omega * p_ov * (
                    0.65 * (v_imp / max(2.5, v_max)) ** 2
                    + 0.35 * (v_imp / max(2.5, v_max))
                    + 0.18 * np.maximum(0.0, a_cands) / a_scale
                )
            p_edge = np.clip(omega * p_ov, 0.0, 1.0)
        elif parent.edge_type == EDGE_TYPE_FOLLOW:
            if not math.isfinite(parent.follow_gap_m) or parent.follow_gap_m > 95.0:
                continue
            p_edge = _follow_edge_collision_prob(parent, omega, s_grid, v_grid, a_grid, a_min, cfg)
            if float(p_edge.max()) > 0.10:
                severity_pen += p_edge * (0.25 * (v_imp / max(3.0, v_max)) ** 2)
        else:
            raise ValueError(f"Unknown DBN parent edge_type={parent.edge_type!r}.")
        log_surv += np.log(np.clip(1.0 - p_edge, 1e-9, 1.0))

    p_coll = np.clip(1.0 - np.exp(log_surv), 0.0, 1.0)
    progress_u = s_grid[_IDX_PROGRESS_1P5S] / (float(_ROLLOUT_T[_IDX_PROGRESS_1P5S]) * v_max)
    utility = (
        progress_u
        - 45.0 * p_coll
        - 18.0 * severity_pen
        - 0.025 * (((a_cands - a0) / a_scale) ** 2)
        - 0.004 * ((a_cands / a_scale) ** 2)
    )
    return float(a_cands[int(np.argmax(utility))])


__all__ = ["compute_dbn_teacher_action"]
