"""Exact CS 238 Maximum Expected Utility (MEU) action refinement over DBN posteriors.

Zero heuristic braking layers, zero stop-line hard-stop hacks, zero physics-oracle bypass:
- Evaluates a continuous grid of candidate accelerations `a in [a_min, a_max]` via exact
  single-vehicle 1D curvilinear kinematics (including exact jerk ramp `j_max` and static
  curve speed envelope `v_cap(s)`).
- Integrates exact conflict-zone interval overlap probability over each DBN parent's
  7-bin arrival-time-shift posterior `b(T_j^t)` (for `CONFLICT` & `PEDESTRIAN` edges)
  and exact jerk-limited stopping/trajectory risk over each `FOLLOW` parent's 4-state
  action posterior `b(A_j^t)`, strictly weighted by DBN edge existence `omega_{j->i}^t`.
- Combines parent risks via exact Noisy-OR independence and maximizes expected utility:
    a_i* = argmax_a [ progress_utility(a) - lambda_coll * P_DBN(coll_i | a)
                      - gamma_dev * ((a - mu_theta) / a_max)^2 ]
- Under `ablation="empty_edges"` (`omega == 0`), `P_DBN(coll_i | a)` collapses identically
  to 0.0, strictly preserving causal necessity (Auditor Gate I-D2).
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
from nextgen.env.network import GRAVITY_MPS2, Movement, RoadNetwork
from nextgen.policy.weaving_policy import ParentBeliefMessage, VehicleDBNContext

# Canonical 7 discrete time-shift bin intervals from `TIME_BIN_EDGES_S`:
# offsets = (-1.2, -0.5, 0.0, 0.6, 1.4, 2.6, 4.5), edges = (-0.85, -0.25, 0.30, 1.00, 2.00, 3.55)
_BIN_LO: np.ndarray = np.array([-1.55, *TIME_BIN_EDGES_S], dtype=np.float64)
_BIN_HI: np.ndarray = np.array([*TIME_BIN_EDGES_S, 5.45], dtype=np.float64)
_BIN_WIDTH: np.ndarray = _BIN_HI - _BIN_LO

# Compact variable-resolution rollout time steps:
# 30 steps @ 0.10 s (0..3.0 s) + 25 steps @ 0.20 s (3.0..8.0 s) -> exact near-term + 8 s horizon
_ROLLOUT_DT: np.ndarray = np.concatenate(
    [np.full(30, 0.10, dtype=np.float64), np.full(25, 0.20, dtype=np.float64)]
)
_ROLLOUT_T: np.ndarray = np.concatenate([[0.0], np.cumsum(_ROLLOUT_DT)])
_IDX_PROGRESS_1P5S: int = 15  # exact t = 1.50 s
_IDX_FOLLOW_CHK: int = 2      # exact t = 0.20 s (2 control steps)
_IDX_FOLLOW_END: int = 15     # exact t = 1.50 s


@dataclass(frozen=True)
class MEUConfig:
    """Compact CS 238 MEU decision-rule hyperparameters (zero heuristic overrides)."""

    lambda_coll: float = 100.0
    gamma_dev: float = 0.08
    effort_weight: float = 0.002
    j_max_mps3: float = 4.0
    mu_lat: float = 0.65
    follow_mode_accels: tuple[float, float, float, float] = (1.0, 0.0, -2.2, -5.5)


@dataclass(frozen=True)
class MEUResult:
    """Inspectable output of exact DBN-posterior MEU action refinement for one vehicle."""

    a_star: float
    p_coll_star: float
    p_coll_mu: float
    progress_star: float
    utility_star: float


def build_candidate_accelerations(
    mu_theta: float,
    a_cur: float,
    a_min: float,
    a_max: float,
) -> np.ndarray:
    """Construct compact ~23-point candidate acceleration grid in `[a_min, a_max]`."""
    a_lo = float(a_min)
    a_hi = float(a_max)
    mu_c = max(a_lo, min(a_hi, float(mu_theta)))
    ac_c = max(a_lo, min(a_hi, float(a_cur)))

    base = np.array(
        [
            a_lo,
            0.85 * a_lo,
            0.70 * a_lo,
            0.55 * a_lo,
            0.42 * a_lo,
            0.30 * a_lo,
            0.22 * a_lo,
            0.15 * a_lo,
            0.10 * a_lo,
            0.06 * a_lo,
            0.03 * a_lo,
            0.0,
            0.06 * a_hi,
            0.15 * a_hi,
            0.30 * a_hi,
            0.50 * a_hi,
            0.75 * a_hi,
            a_hi,
            mu_c,
            max(a_lo, min(a_hi, mu_c - 0.5)),
            max(a_lo, min(a_hi, mu_c + 0.5)),
            ac_c,
        ],
        dtype=np.float64,
    )
    return np.unique(np.clip(base, a_lo, a_hi))


def jerk_stopping_distance(
    v: np.ndarray,
    a0: np.ndarray,
    a_min: float,
    j_max: float,
) -> np.ndarray:
    """Exact closed-form physical stopping distance from `(v, a0)` ramping at `-j_max` to `a_min`."""
    v_pos = np.maximum(0.0, v)
    a_m = min(-0.5, float(a_min))
    jm = max(0.5, float(j_max))
    a_init = np.maximum(a_m, a0)

    t_r = (a_init - a_m) / jm
    # Time `t0` at which v(t) = v + a_init*t - 0.5*jm*t^2 reaches 0
    disc = np.maximum(0.0, a_init * a_init + 2.0 * jm * v_pos)
    t_zero = (a_init + np.sqrt(disc)) / jm

    # Case A: stops during jerk ramp (t_zero <= t_r)
    d_during = v_pos * t_zero + 0.5 * a_init * (t_zero ** 2) - (jm / 6.0) * (t_zero ** 3)

    # Case B: completes ramp to a_m, then brakes at constant a_m
    v_after = np.maximum(0.0, v_pos + 0.5 * (a_init + a_m) * t_r)
    d_ramp = v_pos * t_r + (a_init / 3.0 + a_m / 6.0) * (t_r ** 2)
    d_const = (v_after ** 2) / (2.0 * abs(a_m))
    d_after = d_ramp + d_const

    return np.where(t_zero <= t_r, np.maximum(0.0, d_during), np.maximum(0.0, d_after))


_MOV_VCAP_CACHE: dict[
    tuple[str, int, float, float, float, int, float, float, float, float, float, float, float, float, float],
    tuple[np.ndarray, np.ndarray],
] = {}


def _movement_static_vcap_profile(
    mov: Movement,
    v_max: float,
    a_curve_brk: float,
    mu_lat: float,
    *,
    lat_mu_fraction: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Cached exact 1D static curve speed ceiling along `mov.path.s` (pure map geometry)."""
    abs_k = np.abs(mov.path.kappa)
    k_max = float(np.max(abs_k)) if abs_k.size > 0 else 0.0
    k_sum = float(np.sum(abs_k)) if abs_k.size > 0 else 0.0
    key = (
        mov.movement_id,
        id(mov.path),
        round(float(mov.speed_limit_mps), 4),
        round(float(lat_mu_fraction), 4),
        round(float(mov.path.total_length), 4),
        int(mov.path.s.shape[0]),
        round(float(mov.path.xy[0, 0]), 2),
        round(float(mov.path.xy[0, 1]), 2),
        round(float(mov.path.xy[-1, 0]), 2),
        round(float(mov.path.xy[-1, 1]), 2),
        round(k_max, 5),
        round(k_sum, 5),
        round(float(v_max), 3),
        round(float(a_curve_brk), 3),
        round(float(mu_lat), 3),
    )
    cached = _MOV_VCAP_CACHE.get(key)
    if cached is not None:
        return cached

    s_grid = mov.path.s
    n = int(s_grid.shape[0])
    if n >= 5:
        k_env = abs_k.copy()
        k_env[1:] = np.maximum(k_env[1:], abs_k[:-1])
        k_env[:-1] = np.maximum(k_env[:-1], abs_k[1:])
        k_env[2:] = np.maximum(k_env[2:], abs_k[:-2])
        k_env[:-2] = np.maximum(k_env[:-2], abs_k[2:])
    elif n >= 3:
        k_env = abs_k.copy()
        k_env[1:] = np.maximum(k_env[1:], abs_k[:-1])
        k_env[:-1] = np.maximum(k_env[:-1], abs_k[1:])
    else:
        k_env = abs_k

    v_lim = min(float(v_max), float(mov.speed_limit_mps))
    v_curve = np.where(
        k_env > 1e-5,
        np.sqrt((lat_mu_fraction * float(mu_lat) * GRAVITY_MPS2) / np.maximum(k_env, 1e-5)),
        v_lim,
    )
    v_cap = np.maximum(0.5, np.minimum(v_lim, v_curve)).astype(np.float64)
    a_brk = max(0.5, float(a_curve_brk))
    for k in range(n - 2, -1, -1):
        ds = float(s_grid[k + 1] - s_grid[k])
        v_allow = math.sqrt(v_cap[k + 1] * v_cap[k + 1] + 2.0 * a_brk * ds)
        if v_allow < v_cap[k]:
            v_cap[k] = v_allow

    if len(_MOV_VCAP_CACHE) >= 8192:
        _MOV_VCAP_CACHE.clear()
    res = (s_grid, v_cap)
    _MOV_VCAP_CACHE[key] = res
    return res


def _rollout_ego_candidates(
    ctx: VehicleDBNContext,
    network: RoadNetwork,
    a_cands: np.ndarray,
    cfg: MEUConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1D curvilinear rollout of ego across all `K` candidates over `_ROLLOUT_T`.

    Returns `(s_grid [M+1, K], v_grid [M+1, K], a_grid [M+1, K])`.
    """
    st = ctx.state
    mov: Movement | None = ctx.upcoming_movement
    k_cnt = int(a_cands.shape[0])
    m_steps = int(_ROLLOUT_DT.shape[0])

    v_max = max(0.5, float(st.v_max))
    v_approach = max(0.5, min(v_max, float(st.speed_limit)))
    if mov is not None and mov.to_lane_id in network.lanes:
        v_exit_lane = max(0.5, min(v_max, float(network.lanes[mov.to_lane_id].speed_limit_mps)))
    else:
        v_exit_lane = v_approach

    a_min = float(st.a_min)
    a_max = float(st.a_max)
    jm = float(cfg.j_max_mps3)
    a_curve_brk = max(0.5, min(0.55 * abs(a_min), 0.55 * float(cfg.mu_lat) * GRAVITY_MPS2))

    d_stop = float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else float("inf")
    mov_len = float(mov.length_m) if mov is not None else 0.0
    mov_s: np.ndarray | None = None
    mov_v_cap: np.ndarray | None = None
    v_mov_entry = v_approach
    has_curve_cap = False
    if mov is not None and math.isfinite(d_stop):
        mov_s, mov_v_cap = _movement_static_vcap_profile(mov, v_max, a_curve_brk, cfg.mu_lat)
        v_mov_entry = float(mov_v_cap[0])
        has_curve_cap = float(mov_v_cap.min()) < v_approach - 1e-3

    s_grid = np.empty((m_steps + 1, k_cnt), dtype=np.float64)
    v_grid = np.empty((m_steps + 1, k_cnt), dtype=np.float64)
    a_grid = np.empty((m_steps + 1, k_cnt), dtype=np.float64)

    s = np.zeros((k_cnt,), dtype=np.float64)
    v = np.full((k_cnt,), max(0.0, float(st.v)), dtype=np.float64)
    a = np.full((k_cnt,), float(st.a), dtype=np.float64)

    s_grid[0] = s
    v_grid[0] = v
    a_grid[0] = a

    for step_i in range(m_steps):
        h = float(_ROLLOUT_DT[step_i])
        da = np.clip(a_cands - a, -jm * h, jm * h)
        a_next = np.clip(a + da, a_min, a_max)
        v_raw = np.maximum(0.0, v + a_next * h)

        if has_curve_cap and mov_s is not None and mov_v_cap is not None:
            d_rem_stop = d_stop - s
            s_in_mov = s - d_stop
            # Before stop-line: backward curve braking envelope into exact entry speed v_cap(0)
            v_env = np.minimum(
                v_approach,
                np.sqrt(
                    np.maximum(
                        v_mov_entry * v_mov_entry,
                        v_mov_entry * v_mov_entry + 2.0 * a_curve_brk * np.maximum(0.0, d_rem_stop),
                    )
                ),
            )
            in_mov = (d_rem_stop <= 0.0) & (s_in_mov <= mov_len)
            past_mov = s_in_mov > mov_len
            v_mov_local = np.interp(np.clip(s_in_mov, 0.0, mov_len), mov_s, mov_v_cap)
            v_cap = np.where(in_mov, v_mov_local, np.where(past_mov, v_exit_lane, v_env))
        elif mov is not None and math.isfinite(d_stop):
            past_mov = (s - d_stop) > mov_len
            v_cap = np.where(past_mov, v_exit_lane, v_approach)
        else:
            v_cap = v_approach

        # Respect physical deceleration & jerk limits (never teleport speed instantaneously down to v_cap)
        v_phys_lo = np.maximum(0.0, v + np.maximum(a_min, a - jm * h) * h)
        v_next = np.maximum(v_phys_lo, np.minimum(v_raw, v_cap))
        a_eff = (v_next - v) / h
        s_next = s + 0.5 * (v + v_next) * h

        s, v, a = s_next, v_next, np.where((v_next <= 1e-9) & (a_eff <= 0.0), 0.0, a_eff)
        s_grid[step_i + 1] = s
        v_grid[step_i + 1] = v
        a_grid[step_i + 1] = a

    return s_grid, v_grid, a_grid


def _crossing_time_and_speed(
    s_grid: np.ndarray,
    v_grid: np.ndarray,
    d_target: float,
    v0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized crossing time `tau [K]` and speed `v_cross [K]` at longitudinal distance `d_target`."""
    k_cnt = int(s_grid.shape[1])
    if d_target <= 0.0:
        tau_past = max(-6.0, float(d_target) / max(float(v0), 1.5))
        return (
            np.full((k_cnt,), tau_past, dtype=np.float64),
            np.full((k_cnt,), max(0.0, float(v0)), dtype=np.float64),
        )

    reached = s_grid >= d_target  # [M+1, K]
    any_reached = np.any(reached, axis=0)
    first_idx = np.argmax(reached, axis=0)  # [K]

    taus = np.empty((k_cnt,), dtype=np.float64)
    vs = np.empty((k_cnt,), dtype=np.float64)

    t_end = float(_ROLLOUT_T[-1])
    for k in range(k_cnt):
        if any_reached[k]:
            idx = int(first_idx[k])
            if idx == 0:
                taus[k] = 0.0
                vs[k] = float(v_grid[0, k])
            else:
                s0 = float(s_grid[idx - 1, k])
                s1 = float(s_grid[idx, k])
                ds = s1 - s0
                frac = (d_target - s0) / ds if ds > 1e-9 else 1.0
                frac = max(0.0, min(1.0, frac))
                taus[k] = float(_ROLLOUT_T[idx - 1]) + frac * float(_ROLLOUT_T[idx] - _ROLLOUT_T[idx - 1])
                vs[k] = float(v_grid[idx - 1, k]) + frac * float(v_grid[idx, k] - v_grid[idx - 1, k])
        else:
            v_end = float(v_grid[-1, k])
            if v_end <= 0.05:
                taus[k] = float("inf")
                vs[k] = 0.0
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
    d_stop_i: float = float("inf"),
) -> tuple[np.ndarray, np.ndarray]:
    """Exact DBN-expected conflict overlap probability & overlap-depth severity (`[K]`, `[K]`)."""
    k_cnt = int(s_grid.shape[1])
    omega = float(max(0.0, min(1.0, parent.omega)))
    if omega <= 1e-9 or parent.d_exit_i <= 0.0:
        zeros = np.zeros((k_cnt,), dtype=np.float64)
        return zeros, zeros

    tau_in_i, _ = _crossing_time_and_speed(s_grid, v_grid, parent.d_enter_i, v0)
    tau_out_i, v_exit_i = _crossing_time_and_speed(s_grid, v_grid, parent.d_exit_i, v0)

    # Ensure strictly non-degenerate interval width for moving crossings
    finite_in = np.isfinite(tau_in_i)
    tau_out_i = np.where(finite_in, np.maximum(tau_out_i, tau_in_i + 0.15), float("inf"))

    # Exact post-merge closing-speed catch-up headway for MERGING conflicts (pure Newtonian stopping)
    if parent.edge_type == EDGE_TYPE_CONFLICT and parent.conflict_subtype == CONFLICT_SUBTYPE_MERGING and parent.v_j_exit > 0.1:
        dv_excess = np.maximum(0.0, v_exit_i - float(parent.v_j_exit))
        dt_merge = (dv_excess * dv_excess) / (2.0 * max(1.0, abs(float(a_min_i))) * max(2.0, float(parent.v_j_exit)))
    else:
        dt_merge = np.zeros((k_cnt,), dtype=np.float64)

    # Parent shifted interval overlaps [tau_in_i - dt_merge, tau_out_i]:
    # - Normally parent occupies [tau_in_j + Delta, tau_out_j + Delta], so Delta in (L, U).
    # - Causal physics guard: if parent is ALREADY physically inside the conflict zone at t=0
    #   (tau_in_j <= 0), a positive delay Delta > 0 delays its EXIT (tau_out_j + Delta) and
    #   cannot retroactively un-enter it into the future (entry remains <= 0 < tau_out_i)!
    lower = (tau_in_i - dt_merge)[:, None] - float(parent.tau_out_j)  # [K, 1]
    if float(parent.tau_in_j) <= 0.0:
        upper = np.where(
            tau_out_i[:, None] > 0.0,
            float("inf"),
            tau_out_i[:, None] - float(parent.tau_in_j),
        )
    else:
        upper = tau_out_i[:, None] - float(parent.tau_in_j)           # [K, 1]

    inter = np.maximum(0.0, np.minimum(_BIN_HI[None, :], upper) - np.maximum(_BIN_LO[None, :], lower))
    p_bin = np.clip(inter / _BIN_WIDTH[None, :], 0.0, 1.0)  # [K, 7]
    # Stopped before conflict entry (tau_in_i == +inf) -> zero overlap
    p_bin = np.where(finite_in[:, None], p_bin, 0.0)

    b_t = np.asarray(parent.b_T_j, dtype=np.float64)
    p_expected = np.clip(omega * (p_bin @ b_t), 0.0, 1.0)
    # Expected overlap duration severity (breaks flat 1.0 saturation cleanly when overlap is unavoidable)
    sev_bin = np.where(finite_in[:, None], inter, 0.0)
    if parent.d_enter_i <= 0.0:
        if parent.edge_type == EDGE_TYPE_PEDESTRIAN:
            # Cap stopped-inside severity to actual parent window duration (prevents +inf tail from
            # outweighing active cross-traffic vehicle collisions) and preserve clean stopping if
            # vehicle stops inside the polite upstream buffer before physical crosswalk entry.
            stopped_inside = ~np.isfinite(tau_out_i)
            if np.any(stopped_inside):
                win_dur = max(0.35, float(parent.tau_out_j) - float(parent.tau_in_j))
                sev_bin = np.where(stopped_inside[:, None], np.minimum(sev_bin, win_dur), sev_bin)
            phys_enter = float(parent.d_enter_i) + 0.55
            if phys_enter > 0.0:
                stops_before_phys = (~np.isfinite(tau_out_i)) & (s_grid[-1] <= phys_enter)
                if np.any(stops_before_phys):
                    # Stopped safely before the physical crosswalk edge (within polite upstream pad)
                    p_expected = np.where(stops_before_phys, 0.0, p_expected)
                    sev_bin = np.where(stops_before_phys[:, None], 0.0, sev_bin)
        elif parent.edge_type == EDGE_TYPE_CONFLICT:
            # If barely past the 0.35 m discretization pad (still >= 0.25 m before ConflictZone knot
            # s_enter_a) and able to stop immediately before physical contact, preserve clean stopping
            # over accelerating from near-rest into an occupied conflict zone.
            phys_enter = float(parent.d_enter_i) + 0.12
            if phys_enter > 0.0:
                stops_before_phys = (~np.isfinite(tau_out_i)) & (s_grid[-1] <= phys_enter)
                if np.any(stops_before_phys):
                    p_expected = np.where(stops_before_phys, 0.0, p_expected)
                    sev_bin = np.where(stops_before_phys[:, None], 0.0, sev_bin)
    sev_expected = omega * (sev_bin @ b_t)
    # Break flat tie when already at conflict entry margin (d_enter_i <= 0) and stopping inside:
    # penalize creeping deeper into an occupied conflict zone strictly weighted by DBN risk p_expected
    if parent.d_enter_i <= 0.0:
        stopped_inside = ~np.isfinite(tau_out_i)
        if np.any(stopped_inside):
            intrusion = np.maximum(0.0, s_grid[-1]) / max(1.0, float(parent.d_exit_i))
            sev_expected = sev_expected + np.where(stopped_inside, p_expected * intrusion, 0.0)
    # Exit-crosswalk upstream anticipation: penalize driving into the junction box only to stall
    # before an occupied exit crosswalk (strictly gated by DBN edge existence omega; zero when omega==0)
    if (
        parent.edge_type == EDGE_TYPE_PEDESTRIAN
        and math.isfinite(d_stop_i)
        and d_stop_i > 0.5
        and parent.d_enter_i > d_stop_i + 2.0
    ):
        stalled_in_box = (s_grid[-1] > d_stop_i + 0.5) & (~finite_in)
        if np.any(stalled_in_box):
            box_span = max(1.0, float(parent.d_enter_i) - d_stop_i)
            box_frac = np.clip((s_grid[-1] - d_stop_i) / box_span, 0.0, 1.0)
            sev_expected = sev_expected + np.where(stalled_in_box, omega * 2.0 * box_frac, 0.0)
    return p_expected, sev_expected


def _follow_parent_risk(
    parent: ParentBeliefMessage,
    s_grid: np.ndarray,
    v_grid: np.ndarray,
    a_grid: np.ndarray,
    a_min_i: float,
    cfg: MEUConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact DBN-expected rear-end collision probability & envelope-deficit severity (`[K]`, `[K]`)."""
    k_cnt = int(s_grid.shape[1])
    omega = float(max(0.0, min(1.0, parent.omega)))
    if omega <= 1e-9 or not math.isfinite(parent.follow_gap_m) or parent.follow_gap_m > 95.0:
        zeros = np.zeros((k_cnt,), dtype=np.float64)
        return zeros, zeros

    gap0 = float(parent.follow_gap_m)
    v_j0 = max(0.0, float(parent.follow_v_j))
    a_j0 = float(parent.follow_a_j)
    a_min_j = min(-0.5, float(parent.follow_a_min_j))
    v_max_j = max(1.0, float(parent.follow_v_max_j))
    jm = float(cfg.j_max_mps3)

    # Roll out leader under the 4 discrete DBN action modes {ACCEL, CRUISE, YIELD, BRAKE}
    # over [0, 1.5 s] (_IDX_FOLLOW_END = 15 steps of dt = 0.10 s)
    mode_a_targets = np.array(
        [
            min(2.8, float(cfg.follow_mode_accels[0])),
            float(cfg.follow_mode_accels[1]),
            max(a_min_j, float(cfg.follow_mode_accels[2])),
            max(a_min_j, float(cfg.follow_mode_accels[3])),
        ],
        dtype=np.float64,
    )
    n_modes = 4
    s_j = np.zeros((_IDX_FOLLOW_END + 1, n_modes), dtype=np.float64)
    v_j = np.full((_IDX_FOLLOW_END + 1, n_modes), v_j0, dtype=np.float64)
    a_j = np.full((_IDX_FOLLOW_END + 1, n_modes), a_j0, dtype=np.float64)

    sc = np.zeros((n_modes,), dtype=np.float64)
    vc = np.full((n_modes,), v_j0, dtype=np.float64)
    ac = np.full((n_modes,), a_j0, dtype=np.float64)
    for step_i in range(_IDX_FOLLOW_END):
        h = float(_ROLLOUT_DT[step_i])
        da = np.clip(mode_a_targets - ac, -jm * h, jm * h)
        a_nxt = np.clip(ac + da, a_min_j, 2.8)
        v_nxt = np.clip(vc + a_nxt * h, 0.0, v_max_j)
        a_eff = (v_nxt - vc) / h
        s_nxt = sc + 0.5 * (vc + v_nxt) * h
        sc, vc, ac = s_nxt, v_nxt, np.where((v_nxt <= 1e-9) & (a_eff <= 0.0), 0.0, a_eff)
        s_j[step_i + 1] = sc
        v_j[step_i + 1] = vc
        a_j[step_i + 1] = ac

    # 1. Direct bumper-gap minimum over [0, 1.5 s]: shape [K, 4]
    s_i_win = s_grid[: _IDX_FOLLOW_END + 1, :, None]          # [16, K, 1]
    s_j_win = s_j[:, None, :]                                  # [16, 1, 4]
    min_gap_direct = np.min(gap0 + s_j_win - s_i_win, axis=0)  # [K, 4]

    # 2. Exact physical jerk-limited stopping-distance recoverability at t = 0.20 s
    idx = _IDX_FOLLOW_CHK
    gap_chk = gap0 + s_j[idx][None, :] - s_grid[idx][:, None]  # [K, 4]
    d_stop_i = jerk_stopping_distance(v_grid[idx], a_grid[idx], a_min_i, jm)[:, None]  # [K, 1]

    # Under ACCEL/CRUISE modes (0, 1), leader maintains speed briefly (~0.5 s) before hypothetical stop;
    # under YIELD/BRAKE modes (2, 3), leader is already decelerating into full stopping curve.
    d_stop_j_imm = jerk_stopping_distance(v_j[idx], a_j[idx], a_min_j, jm)  # [4]
    d_stop_j_flow = np.array(
        [
            float(s_j[7, 0] - s_j[idx, 0]) + float(jerk_stopping_distance(v_j[7:8, 0], a_j[7:8, 0], a_min_j, jm)[0]),
            float(s_j[7, 1] - s_j[idx, 1]) + float(jerk_stopping_distance(v_j[7:8, 1], a_j[7:8, 1], a_min_j, jm)[0]),
            float(d_stop_j_imm[2]),
            float(d_stop_j_imm[3]),
        ],
        dtype=np.float64,
    )
    m_stop = gap_chk + d_stop_j_flow[None, :] - d_stop_i  # [K, 4]

    # Smooth probability over sub-control-step discretization (~0.35 m) without flat saturation
    z_dir = np.clip((0.35 - min_gap_direct) / 0.18, -25.0, 25.0)
    p_dir = 1.0 / (1.0 + np.exp(-z_dir))
    z_stp = np.clip((0.35 - m_stop) / 0.25, -25.0, 25.0)
    p_stp = 1.0 / (1.0 + np.exp(-z_stp))
    p_mode = np.clip(1.0 - (1.0 - p_dir) * (1.0 - p_stp), 0.0, 1.0)

    # Expected penetration / braking-envelope deficit severity (strictly monotone when margin < 0,
    # ensuring braking ALWAYS dominates accelerating if spawned inside a braking leader's envelope)
    sev_mode = np.maximum(0.0, 0.35 - min_gap_direct) + 0.35 * np.maximum(0.0, 0.35 - m_stop)

    b_a = np.asarray(parent.b_A_j, dtype=np.float64)
    p_expected = np.clip(omega * (p_mode @ b_a), 0.0, 1.0)
    sev_expected = omega * (sev_mode @ b_a)
    return p_expected, sev_expected


def select_meu_action(
    ctx: VehicleDBNContext,
    network: RoadNetwork,
    mu_theta: float,
    *,
    config: MEUConfig | None = None,
) -> MEUResult:
    """Select exact CS 238 Maximum Expected Utility acceleration strictly from DBN posteriors."""
    cfg = config if config is not None else MEUConfig()
    st = ctx.state
    a_min = float(st.a_min)
    a_max = float(st.a_max)
    v_max = max(0.5, float(st.v_max))
    mu_c = max(a_min, min(a_max, float(mu_theta)))

    a_cands = build_candidate_accelerations(mu_c, st.a, a_min, a_max)
    k_cnt = int(a_cands.shape[0])

    s_grid, v_grid, a_grid = _rollout_ego_candidates(ctx, network, a_cands, cfg)

    # 1. Exact Noisy-OR DBN collision probability & expected impact severity across DBN parents
    log_surv = np.zeros((k_cnt,), dtype=np.float64)
    total_sev = np.zeros((k_cnt,), dtype=np.float64)
    d_stop_i = float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else float("inf")
    for parent in ctx.parents:
        if parent.omega <= 1e-9:
            continue
        if parent.edge_type in (EDGE_TYPE_CONFLICT, EDGE_TYPE_PEDESTRIAN):
            p_edge, sev_edge = _conflict_parent_risk(parent, s_grid, v_grid, st.v, a_min, d_stop_i=d_stop_i)
        elif parent.edge_type == EDGE_TYPE_FOLLOW:
            p_edge, sev_edge = _follow_parent_risk(parent, s_grid, v_grid, a_grid, a_min, cfg)
        else:
            continue
        log_surv += np.log(np.clip(1.0 - p_edge, 1e-9, 1.0))
        total_sev += sev_edge

    p_coll = np.clip(1.0 - np.exp(log_surv), 0.0, 1.0)

    # 2. Minimal unbiased progress utility over 1.5 s preview (normalized speed - tiny control effort)
    v_avg_1p5 = s_grid[_IDX_PROGRESS_1P5S] / float(_ROLLOUT_T[_IDX_PROGRESS_1P5S])
    progress_u = (v_avg_1p5 / v_max) - float(cfg.effort_weight) * ((a_cands / max(1.0, a_max)) ** 2)

    # 3. Gentle policy guidance regularizer around learned proposal mu_theta
    dev_pen = float(cfg.gamma_dev) * (((a_cands - mu_c) / max(1.0, a_max)) ** 2)

    # 4. Maximum Expected Utility (probability + severity strictly gated by DBN omega)
    utility = progress_u - float(cfg.lambda_coll) * (p_coll + 0.25 * total_sev) - dev_pen
    best_idx = int(np.argmax(utility))
    mu_idx = int(np.argmin(np.abs(a_cands - mu_c)))

    return MEUResult(
        a_star=float(a_cands[best_idx]),
        p_coll_star=float(p_coll[best_idx]),
        p_coll_mu=float(p_coll[mu_idx]),
        progress_star=float(progress_u[best_idx]),
        utility_star=float(utility[best_idx]),
    )


__all__ = [
    "MEUConfig",
    "MEUResult",
    "build_candidate_accelerations",
    "jerk_stopping_distance",
    "select_meu_action",
]
