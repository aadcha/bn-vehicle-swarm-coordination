"""Pure Maximum Expected Utility (MEU) decision layer strictly over DBN posteriors.

Evaluates a compact grid of candidate accelerations `a in [a_min, a_max]` via exact
1D curvilinear kinematics, computes probabilistic collision risk `P_DBN(coll_i | a)`
strictly from DBN posteriors `(b(T_j), b(A_j), omega_{j->i})` under Noisy-OR
independence, and picks:

    argmax_a  progress_u(a) - lambda_coll * P_DBN(coll_i | a)
              - gamma_dev * ((a - mu_theta) / a_scale)^2 - effort_u(a)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_MERGING,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    TIME_BIN_EDGES_S,
)
from nextgen.env.geometry import (
    GRAVITY_MPS2,
    compute_polyline_vcap_profile,
    jerk_stopping_distance,
)
from nextgen.env.network import Movement, RoadNetwork
from nextgen.policy.weaving_policy import ParentBeliefMessage, VehicleDBNContext

_BIN_LO: np.ndarray = np.array([-1.55, *TIME_BIN_EDGES_S], dtype=np.float64)
_BIN_HI: np.ndarray = np.array([*TIME_BIN_EDGES_S, 5.45], dtype=np.float64)
_BIN_WIDTH: np.ndarray = _BIN_HI - _BIN_LO

# Fine 0.10 s steps over 0..3.0 s for near-term braking/following, coarser 0.20 s out to 8.0 s.
_ROLLOUT_DT: np.ndarray = np.concatenate([np.full(30, 0.10), np.full(25, 0.20)])
_ROLLOUT_T: np.ndarray = np.concatenate([[0.0], np.cumsum(_ROLLOUT_DT)])
_IDX_PROGRESS_1P5S, _IDX_FOLLOW_CHK, _IDX_FOLLOW_END = 15, 2, 15


@dataclass(frozen=True)
class MEUConfig:
    """Weights and kinematic parameters for DBN-posterior MEU action selection."""

    lambda_coll: float = 2.0
    gamma_dev: float = 0.60
    effort_weight: float = 0.002
    j_max_mps3: float = 4.0
    mu_lat: float = 0.65
    follow_mode_accels: tuple[float, float, float, float] = (1.0, 0.0, -2.2, -5.5)


@dataclass(frozen=True)
class MEUResult:
    """Inspectable result of MEU action refinement for one vehicle."""

    a_star: float
    p_coll_star: float
    p_coll_mu: float
    progress_star: float
    utility_star: float


def _movement_static_vcap_profile(
    mov: Movement,
    v_max: float,
    a_curve_brk: float,
    mu_lat: float,
    *,
    lat_mu_fraction: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Static curve-limited speed envelope along `mov.path`."""
    v_lim = max(0.5, min(float(v_max), float(mov.speed_limit_mps)))
    v_cap = compute_polyline_vcap_profile(
        mov.path,
        v_lim,
        max(0.5, float(a_curve_brk)),
        mu_lat=mu_lat,
        lat_mu_fraction=lat_mu_fraction,
    )
    return mov.path.s, v_cap


def build_candidate_accelerations(
    mu_theta: float, a_cur: float, a_min: float, a_max: float
) -> np.ndarray:
    """Construct compact candidate acceleration grid in `[a_min, a_max]` anchored at `mu_theta`."""
    a_lo, a_hi = float(a_min), float(a_max)
    mu_c = max(a_lo, min(a_hi, float(mu_theta)))
    ac_c = max(a_lo, min(a_hi, float(a_cur)))
    base = np.array(
        [
            a_lo,
            0.80 * a_lo,
            0.60 * a_lo,
            0.42 * a_lo,
            0.25 * a_lo,
            0.12 * a_lo,
            0.04 * a_lo,
            0.0,
            0.10 * a_hi,
            0.25 * a_hi,
            0.50 * a_hi,
            0.75 * a_hi,
            a_hi,
            mu_c,
            max(a_lo, min(a_hi, mu_c - 0.4)),
            max(a_lo, min(a_hi, mu_c + 0.4)),
            ac_c,
        ],
        dtype=np.float64,
    )
    return np.unique(np.clip(base, a_lo, a_hi))


def _rollout_ego_candidates(
    ctx: VehicleDBNContext, network: RoadNetwork, a_cands: np.ndarray, cfg: MEUConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out 1D curvilinear ego kinematics over `_ROLLOUT_T` respecting `a_min`, `a_max`, `j_max`."""
    st, mov = ctx.state, ctx.upcoming_movement
    k_cnt, m_steps = int(a_cands.shape[0]), int(_ROLLOUT_DT.shape[0])
    v_max = max(0.5, float(st.v_max))
    v_approach = max(0.5, min(v_max, float(st.speed_limit)))
    if mov is not None:
        if mov.to_lane_id not in network.lanes:
            raise ValueError(
                f"Movement {mov.movement_id!r} references missing to_lane_id {mov.to_lane_id!r}."
            )
        v_exit_lane = max(0.5, min(v_max, float(network.lanes[mov.to_lane_id].speed_limit_mps)))
    else:
        v_exit_lane = v_approach

    a_min, a_max, jm = float(st.a_min), float(st.a_max), float(cfg.j_max_mps3)
    a_curve_brk = max(0.5, min(0.55 * abs(a_min), 0.55 * float(cfg.mu_lat) * GRAVITY_MPS2))
    d_stop = float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else float("inf")
    mov_len = float(mov.length_m) if mov is not None else 0.0

    mov_s = mov_v_cap = None
    v_mov_entry, has_curve_cap = v_approach, False
    if mov is not None and math.isfinite(d_stop):
        mov_s, mov_v_cap = _movement_static_vcap_profile(mov, v_max, a_curve_brk, cfg.mu_lat)
        v_mov_entry = float(mov_v_cap[0])
        has_curve_cap = float(mov_v_cap.min()) < v_approach - 1e-3

    s_grid = np.empty((m_steps + 1, k_cnt), dtype=np.float64)
    v_grid = np.empty((m_steps + 1, k_cnt), dtype=np.float64)
    a_grid = np.empty((m_steps + 1, k_cnt), dtype=np.float64)
    s = np.zeros(k_cnt)
    v = np.full(k_cnt, max(0.0, float(st.v)))
    a = np.full(k_cnt, float(st.a))
    s_grid[0], v_grid[0], a_grid[0] = s, v, a

    for step_i in range(m_steps):
        h = float(_ROLLOUT_DT[step_i])
        a_next = np.clip(a + np.clip(a_cands - a, -jm * h, jm * h), a_min, a_max)
        v_raw = np.maximum(0.0, v + a_next * h)
        if has_curve_cap and mov_s is not None and mov_v_cap is not None:
            d_rem, s_in = d_stop - s, s - d_stop
            v_env = np.minimum(
                v_approach,
                np.sqrt(v_mov_entry * v_mov_entry + 2.0 * a_curve_brk * np.maximum(0.0, d_rem)),
            )
            v_mov_loc = np.interp(np.clip(s_in, 0.0, mov_len), mov_s, mov_v_cap)
            v_cap = np.where(
                (d_rem <= 0.0) & (s_in <= mov_len),
                v_mov_loc,
                np.where(s_in > mov_len, v_exit_lane, v_env),
            )
        elif mov is not None and math.isfinite(d_stop):
            v_cap = np.where((s - d_stop) > mov_len, v_exit_lane, v_approach)
        else:
            v_cap = v_approach
        # Never decelerate faster than physical jerk + a_min limits even when capped by a curve.
        v_phys_lo = np.maximum(0.0, v + np.maximum(a_min, a - jm * h) * h)
        v_next = np.maximum(v_phys_lo, np.minimum(v_raw, v_cap))
        a_eff = (v_next - v) / h
        s = s + 0.5 * (v + v_next) * h
        v = v_next
        a = np.where((v_next <= 1e-9) & (a_eff <= 0.0), 0.0, a_eff)
        s_grid[step_i + 1], v_grid[step_i + 1], a_grid[step_i + 1] = s, v, a
    return s_grid, v_grid, a_grid


def _crossing_time_and_speed(
    s_grid: np.ndarray, v_grid: np.ndarray, d_target: float, v0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate crossing time `tau [K]` and speed `v_cross [K]` at longitudinal distance `d_target`."""
    k_cnt = int(s_grid.shape[1])
    if d_target <= 0.0:
        tau_past = max(-6.0, float(d_target) / max(float(v0), 1.5))
        return np.full(k_cnt, tau_past), np.full(k_cnt, max(0.0, float(v0)))

    reached = s_grid >= d_target
    any_r, first_i = np.any(reached, axis=0), np.argmax(reached, axis=0)
    taus = np.empty(k_cnt)
    vs = np.empty(k_cnt)
    t_end = float(_ROLLOUT_T[-1])

    for k in range(k_cnt):
        if any_r[k]:
            idx = int(first_i[k])
            if idx == 0:
                taus[k], vs[k] = 0.0, float(v_grid[0, k])
            else:
                s0, s1 = float(s_grid[idx - 1, k]), float(s_grid[idx, k])
                frac = (
                    max(0.0, min(1.0, (d_target - s0) / (s1 - s0))) if (s1 - s0) > 1e-9 else 1.0
                )
                taus[k] = float(_ROLLOUT_T[idx - 1]) + frac * float(
                    _ROLLOUT_T[idx] - _ROLLOUT_T[idx - 1]
                )
                vs[k] = float(v_grid[idx - 1, k]) + frac * float(
                    v_grid[idx, k] - v_grid[idx - 1, k]
                )
        else:
            v_end = float(v_grid[-1, k])
            if v_end <= 0.05:
                taus[k], vs[k] = float("inf"), 0.0
            else:
                taus[k] = t_end + (d_target - float(s_grid[-1, k])) / max(0.5, v_end)
                vs[k] = v_end
    return taus, vs


def _conflict_parent_risk(
    parent: ParentBeliefMessage,
    s_grid: np.ndarray,
    v_grid: np.ndarray,
    v0: float,
    a_min_i: float,
) -> np.ndarray:
    """Expected conflict overlap probability `omega * E_{b(T_j)}[I(overlap)]` (`[K]`)."""
    k_cnt = int(s_grid.shape[1])
    omega = float(max(0.0, min(1.0, parent.omega)))
    if omega <= 1e-9 or parent.d_exit_i <= 0.0:
        return np.zeros(k_cnt, dtype=np.float64)

    tau_in_i, _ = _crossing_time_and_speed(s_grid, v_grid, parent.d_enter_i, v0)
    tau_out_i, v_exit_i = _crossing_time_and_speed(s_grid, v_grid, parent.d_exit_i, v0)
    finite_in = np.isfinite(tau_in_i)
    tau_out_i = np.where(finite_in, np.maximum(tau_out_i, tau_in_i + 0.15), float("inf"))

    # Merging into a slower parent's lane needs extra headway to shed the speed mismatch.
    if (
        parent.edge_type == EDGE_TYPE_CONFLICT
        and parent.conflict_subtype == CONFLICT_SUBTYPE_MERGING
        and parent.v_j_exit > 0.1
    ):
        dv = np.maximum(0.0, v_exit_i - float(parent.v_j_exit))
        dt_merge = (dv * dv) / (
            2.0 * max(1.0, abs(float(a_min_i))) * max(2.0, float(parent.v_j_exit))
        )
    else:
        dt_merge = np.zeros(k_cnt, dtype=np.float64)

    lower = (tau_in_i - dt_merge)[:, None] - float(parent.tau_out_j)
    # If parent is already inside the conflict zone (tau_in_j <= 0), any positive ego exit overlaps
    # arbitrarily late parent exits.
    if float(parent.tau_in_j) <= 0.0:
        upper = np.where(
            tau_out_i[:, None] > 0.0,
            float("inf"),
            tau_out_i[:, None] - float(parent.tau_in_j),
        )
    else:
        upper = tau_out_i[:, None] - float(parent.tau_in_j)

    inter = np.maximum(0.0, np.minimum(_BIN_HI[None, :], upper) - np.maximum(_BIN_LO[None, :], lower))
    p_bin = np.where(finite_in[:, None], np.clip(inter / _BIN_WIDTH[None, :], 0.0, 1.0), 0.0)
    return np.clip(omega * (p_bin @ np.asarray(parent.b_T_j, dtype=np.float64)), 0.0, 1.0)


def _follow_parent_risk(
    parent: ParentBeliefMessage,
    s_grid: np.ndarray,
    v_grid: np.ndarray,
    a_grid: np.ndarray,
    a_min_i: float,
    cfg: MEUConfig,
) -> np.ndarray:
    """Expected rear-end collision probability `omega * E_{b(A_j)}[I(coll)]` (`[K]`)."""
    k_cnt = int(s_grid.shape[1])
    omega = float(max(0.0, min(1.0, parent.omega)))
    if omega <= 1e-9 or not math.isfinite(parent.follow_gap_m) or parent.follow_gap_m > 95.0:
        return np.zeros(k_cnt, dtype=np.float64)

    gap0 = float(parent.follow_gap_m)
    v_j0 = max(0.0, float(parent.follow_v_j))
    a_j0 = float(parent.follow_a_j)
    a_min_j = min(-0.5, float(parent.follow_a_min_j))
    v_max_j = max(1.0, float(parent.follow_v_max_j))
    jm = float(cfg.j_max_mps3)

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

    for step_i in range(_IDX_FOLLOW_END):
        h = float(_ROLLOUT_DT[step_i])
        a_nxt = np.clip(ac + np.clip(mode_a - ac, -jm * h, jm * h), a_min_j, 2.8)
        v_nxt = np.clip(vc + a_nxt * h, 0.0, v_max_j)
        a_eff = (v_nxt - vc) / h
        sc = sc + 0.5 * (vc + v_nxt) * h
        vc = v_nxt
        ac = np.where((v_nxt <= 1e-9) & (a_eff <= 0.0), 0.0, a_eff)
        s_j[step_i + 1], v_j[step_i + 1], a_j[step_i + 1] = sc, vc, ac

    min_gap = np.min(gap0 + s_j[:, None, :] - s_grid[: _IDX_FOLLOW_END + 1, :, None], axis=0)
    # Also check jerk-limited stopping-distance margin at t=0.2 s so fast closers brake in time.
    idx = _IDX_FOLLOW_CHK
    m_stop = (
        (gap0 + s_j[idx][None, :] - s_grid[idx][:, None])
        + jerk_stopping_distance(v_j[idx], a_j[idx], a_min_j, jm)[None, :]
        - jerk_stopping_distance(v_grid[idx], a_grid[idx], a_min_i, jm)[:, None]
    )
    p_mode = ((min_gap <= 0.0) | (m_stop <= 0.0)).astype(np.float64)
    return np.clip(omega * (p_mode @ np.asarray(parent.b_A_j, dtype=np.float64)), 0.0, 1.0)


def select_meu_action(
    ctx: VehicleDBNContext,
    network: RoadNetwork,
    mu_theta: float,
    *,
    config: MEUConfig | None = None,
) -> MEUResult:
    """Maximize expected utility strictly over DBN posteriors `(b(T_j), b(A_j), omega)`."""
    cfg = config if config is not None else MEUConfig()
    st = ctx.state
    a_min, a_max, v_max = float(st.a_min), float(st.a_max), max(0.5, float(st.v_max))
    a_scale = max(1.0, a_max, abs(a_min))
    mu_c = max(a_min, min(a_max, float(mu_theta)))
    a_cands = build_candidate_accelerations(mu_c, st.a, a_min, a_max)
    s_grid, v_grid, a_grid = _rollout_ego_candidates(ctx, network, a_cands, cfg)

    log_surv = np.zeros(int(a_cands.shape[0]), dtype=np.float64)
    for parent in ctx.parents:
        if parent.omega <= 1e-9:
            continue
        if parent.edge_type in (EDGE_TYPE_CONFLICT, EDGE_TYPE_PEDESTRIAN):
            p_edge = _conflict_parent_risk(parent, s_grid, v_grid, st.v, a_min)
        elif parent.edge_type == EDGE_TYPE_FOLLOW:
            p_edge = _follow_parent_risk(parent, s_grid, v_grid, a_grid, a_min, cfg)
        else:
            raise ValueError(
                f"Unknown DBN parent edge_type={parent.edge_type!r} for {parent.parent_id!r}."
            )
        log_surv += np.log(np.clip(1.0 - p_edge, 1e-9, 1.0))

    p_coll = np.clip(1.0 - np.exp(log_surv), 0.0, 1.0)
    progress_u = s_grid[_IDX_PROGRESS_1P5S] / (float(_ROLLOUT_T[_IDX_PROGRESS_1P5S]) * v_max)
    effort_u = float(cfg.effort_weight) * ((a_cands / a_scale) ** 2)
    utility = (
        progress_u
        - float(cfg.lambda_coll) * p_coll
        - float(cfg.gamma_dev) * (((a_cands - mu_c) / a_scale) ** 2)
        - effort_u
    )
    best_idx = int(np.argmax(utility))
    mu_idx = int(np.argmin(np.abs(a_cands - mu_c)))
    return MEUResult(
        a_star=float(a_cands[best_idx]),
        p_coll_star=float(p_coll[best_idx]),
        p_coll_mu=float(p_coll[mu_idx]),
        progress_star=float(progress_u[best_idx] - effort_u[best_idx]),
        utility_star=float(utility[best_idx]),
    )


__all__ = [
    "MEUConfig",
    "MEUResult",
    "build_candidate_accelerations",
    "select_meu_action",
]
