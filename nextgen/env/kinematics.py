"""Single-vehicle 2D curvilinear-bicycle kinematics, jerk-envelope checks, and active state."""

from __future__ import annotations

import math

import numpy as np

from nextgen.env.demand import VehicleSpec
from nextgen.env.geometry import GRAVITY_MPS2
from nextgen.env.network import RouteGeometry


def _eval_grid_scalar(
    s_grid: np.ndarray,
    values: np.ndarray,
    total_len: float,
    ds_u: float,
    sq: float,
) -> float:
    if sq <= 0.0:
        return float(values[0])
    if sq >= total_len:
        return float(values[-1])
    if ds_u > 0.0:
        f = sq / ds_u
        i0 = int(f)
        if i0 >= int(values.shape[0]) - 1:
            return float(values[-1])
        alpha = f - i0
        return float(values[i0]) + alpha * (float(values[i0 + 1]) - float(values[i0]))
    return float(np.interp(sq, s_grid, values))


def _grid_horizon_bounds(
    s_grid: np.ndarray, ds_u: float, s_lo: float, s_hi: float
) -> tuple[int, int]:
    n_grid = int(s_grid.shape[0])
    if ds_u > 0.0:
        i_lo = max(0, min(n_grid - 1, int(s_lo / ds_u)))
        i_hi = max(i_lo, min(n_grid - 1, int(math.ceil(s_hi / ds_u))))
        return i_lo, i_hi
    i_lo = max(0, int(np.searchsorted(s_grid, s_lo, side="left")) - 1)
    i_hi = min(n_grid - 1, int(np.searchsorted(s_grid, s_hi, side="right")))
    return i_lo, i_hi


def _grid_interior_knots(
    s_grid: np.ndarray, ds_u: float, s_lo: float, s_hi: float
) -> tuple[int, int]:
    n_grid = int(s_grid.shape[0])
    if ds_u > 0.0:
        return max(0, int(math.ceil(s_lo / ds_u))), min(n_grid - 1, int(s_hi / ds_u))
    k0 = int(np.searchsorted(s_grid, s_lo, side="left"))
    k1 = int(np.searchsorted(s_grid, s_hi, side="right")) - 1
    return k0, k1


class _ActiveVehicle:
    """Mutable internal physics state for an active vehicle on the road network."""

    __slots__ = (
        "spec",
        "route",
        "v_cap_grid",
        "rem_ff_grid",
        "free_flow_time_s",
        "t_spawn",
        "s",
        "x",
        "y",
        "yaw",
        "kappa",
        "v",
        "a",
        "steer_rad",
        "was_stopped",
        "prev_x",
        "prev_y",
        "prev_yaw",
        "prev_t",
        "prev_active",
    )

    def __init__(
        self,
        spec: VehicleSpec,
        route: RouteGeometry,
        v_cap_grid: np.ndarray,
        rem_ff_grid: np.ndarray,
        free_flow_time_s: float,
        t_spawn: float,
        v_init: float,
    ) -> None:
        self.spec = spec
        self.route = route
        self.v_cap_grid = v_cap_grid
        self.rem_ff_grid = rem_ff_grid
        self.free_flow_time_s = free_flow_time_s
        self.t_spawn = t_spawn
        self.s = 0.0
        x0, y0, yaw0, kappa0 = route.path.eval_scalar(0.0)
        self.x = x0
        self.y = y0
        self.yaw = yaw0
        self.kappa = kappa0
        self.v = float(v_init)
        self.a = 0.0
        self.steer_rad = math.atan(spec.wheelbase_m * kappa0)
        self.was_stopped = v_init < 0.5
        self.prev_x = x0
        self.prev_y = y0
        self.prev_yaw = yaw0
        self.prev_t = float(t_spawn)
        self.prev_active = False

    def eval_v_cap(self, s_query: float) -> float:
        path = self.route.path
        return _eval_grid_scalar(path.s, self.v_cap_grid, path.total_length, path._uniform_ds, s_query)

    def eval_rem_free_flow(self, s_query: float) -> float:
        path = self.route.path
        s_c = 0.0 if s_query <= 0.0 else (path.total_length if s_query >= path.total_length else s_query)
        return float(np.interp(s_c, path.s, self.rem_ff_grid))


def jerk_ramp_check(
    spec: VehicleSpec,
    geom: RouteGeometry,
    v_cap_grid: np.ndarray,
    s0: float,
    v0: float,
    a0: float,
    dt_step: float,
    dt_phys: float,
) -> tuple[bool, bool]:
    """Check whether ramping at `-j_max` to `-a_brake_env` stays <= `v_cap` across every knot.

    Dense knot-by-knot rollout prevents overshooting narrow curvature dips on sharp OSM vertices.
    Returns `(is_feasible, hit_curve_cap)`.
    """
    s_grid = geom.path.s
    ds_u = geom.path._uniform_ds
    total_len = geom.total_length
    v_max = spec.v_max_mps
    j_max = spec.j_max_mps3
    a_brake_env = max(0.5, min(0.55 * abs(spec.a_min_mps2), 0.55 * spec.mu_lat * GRAVITY_MPS2))

    vc0 = min(v_max, _eval_grid_scalar(s_grid, v_cap_grid, total_len, ds_u, s0))
    if v0 > vc0 + 1e-9:
        return False, vc0 < v_max - 1e-6

    if a0 > 1e-9:
        t_z = a0 / j_max
        if v0 + 0.5 * a0 * t_z > v_max + 1e-9:
            return False, False

    if a0 <= -a_brake_env + 1e-9:
        return True, False

    # Fast path: if no speed-cap dip exists anywhere in the braking-ramp horizon, we're safe
    t_r = (a0 + a_brake_env) / j_max
    s_hi = min(total_len, s0 + v0 * t_r + 0.5 * max(0.0, a0) * t_r * t_r + 1.0)
    i_lo, i_hi = _grid_horizon_bounds(s_grid, ds_u, s0, s_hi)
    if float(v_cap_grid[i_lo : i_hi + 1].min()) >= v_max - 1e-6:
        return True, False

    su, vu, au = s0, v0, a0
    dt_p = max(0.005, min(dt_phys, dt_step))
    while au > -a_brake_env + 1e-9 and vu > 1e-9 and su < total_len:
        a_nxt = max(-a_brake_env, au - j_max * dt_p)
        v_nxt = max(0.0, vu + a_nxt * dt_p)
        s_nxt = min(total_len, su + 0.5 * (vu + v_nxt) * dt_p)
        k0, k1 = _grid_interior_knots(s_grid, ds_u, su, s_nxt)
        ds_seg = s_nxt - su
        for k in range(k0, k1 + 1):
            frac = (float(s_grid[k]) - su) / ds_seg if ds_seg > 1e-12 else 1.0
            v_at_k = vu + frac * (v_nxt - vu)
            vck = min(v_max, float(v_cap_grid[k]))
            if v_at_k > vck + 1e-9:
                return False, vck < v_max - 1e-6
        vc_end = min(v_max, _eval_grid_scalar(s_grid, v_cap_grid, total_len, ds_u, s_nxt))
        if v_nxt > vc_end + 1e-9:
            return False, vc_end < v_max - 1e-6
        su, vu, au = s_nxt, v_nxt, a_nxt
    return True, False


def friction_jerk_release_check(
    spec: VehicleSpec,
    geom: RouteGeometry,
    s0: float,
    v0: float,
    a0: float,
    dt_step: float,
    dt_phys: float,
) -> bool:
    """Verify hard braking `a0 < 0` can release at `+j_max` inside the combined friction circle."""
    mu_g = spec.mu_lat * GRAVITY_MPS2
    a_safe_floor = -0.55 * mu_g
    if a0 >= a_safe_floor - 1e-9 or v0 <= 1e-6:
        return True

    s_grid = geom.path.s
    kappa_grid = geom.path.kappa
    ds_u = geom.path._uniform_ds
    total_len = geom.total_length
    j_max = spec.j_max_mps3

    _, _, _, k0_val = geom.path.eval_scalar(s0)
    if math.hypot(a0, v0 * v0 * abs(k0_val)) > mu_g - 1e-5:
        return False

    t_rel = max(0.0, (a_safe_floor - a0) / j_max) + dt_step
    s_hi = min(total_len, s0 + v0 * t_rel + 0.5)
    i_lo, i_hi = _grid_horizon_bounds(s_grid, ds_u, s0, s_hi)
    k_peak = float(np.max(np.abs(kappa_grid[i_lo : i_hi + 1])))
    if math.hypot(a0, v0 * v0 * k_peak) <= mu_g - 1e-4:
        return True

    su, vu, au = s0, v0, a0
    dt_p = max(0.005, min(dt_phys, dt_step))
    while au < a_safe_floor - 1e-9 and vu > 1e-6 and su < total_len:
        a_nxt = min(0.0, au + j_max * dt_p)
        v_nxt = max(0.0, vu + a_nxt * dt_p)
        s_nxt = min(total_len, su + 0.5 * (vu + v_nxt) * dt_p)
        k0, k1 = _grid_interior_knots(s_grid, ds_u, su, s_nxt)
        ds_seg = s_nxt - su
        for k in range(k0, k1 + 1):
            frac = (float(s_grid[k]) - su) / ds_seg if ds_seg > 1e-12 else 1.0
            v_at_k = vu + frac * (v_nxt - vu)
            if math.hypot(a_nxt, v_at_k * v_at_k * abs(float(kappa_grid[k]))) > mu_g - 1e-5:
                return False
        _, _, _, k_end = geom.path.eval_scalar(s_nxt)
        if math.hypot(a_nxt, v_nxt * v_nxt * abs(k_end)) > mu_g - 1e-5:
            return False
        su, vu, au = s_nxt, v_nxt, a_nxt
    return True


def jerk_feasible_spawn_speed(
    spec: VehicleSpec,
    geom: RouteGeometry,
    v_cap_grid: np.ndarray,
    v_cand: float,
    dt_phys: float,
) -> float:
    """Ensure initial spawn speed (with `a0 = 0`) is jerk-recoverable on curved entries."""
    ok, _ = jerk_ramp_check(spec, geom, v_cap_grid, 0.0, v_cand, 0.0, dt_phys, dt_phys)
    if ok:
        return v_cand
    lo, hi = 0.0, v_cand
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        ok_m, _ = jerk_ramp_check(spec, geom, v_cap_grid, 0.0, mid, 0.0, dt_phys, dt_phys)
        if ok_m:
            lo = mid
        else:
            hi = mid
    return lo


def integrate_vehicle(
    av: _ActiveVehicle,
    a_cmd: float,
    dt_step: float,
    *,
    dt_phys: float,
    enforce_jerk: bool,
) -> tuple[float, float, float, float, bool]:
    """Pure single-vehicle 2D curvilinear-bicycle physics update over `dt_step`.

    No interactions with other vehicles or signals. Enforces only single-vehicle physical
    bounds (`[a_min, a_max]`, jerk, `[0, v_max]`, road curve speed cap, and combined tire
    friction circle). Returns `(v_viol, a_viol, jerk_viol, fric_viol, hit_curve_cap)`.
    """
    if dt_step <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, False
    if not math.isfinite(a_cmd):
        raise ValueError(f"Non-finite acceleration command {a_cmd} for vehicle {av.spec.veh_id}.")

    spec = av.spec
    v_prev = av.v
    a_prev = av.a
    a_target = max(spec.a_min_mps2, min(spec.a_max_mps2, float(a_cmd)))
    hit_curve_cap = False

    if enforce_jerk:
        max_da = spec.j_max_mps3 * dt_step
        a_jerk_lo = max(spec.a_min_mps2, a_prev - max_da)
        a_jerk_hi = min(spec.a_max_mps2, a_prev + max_da)
        a_cmd_eff = max(a_jerk_lo, min(a_jerk_hi, a_target))
    else:
        a_jerk_lo = spec.a_min_mps2
        a_jerk_hi = spec.a_max_mps2
        a_cmd_eff = a_target

    s_est_hi = min(
        av.route.total_length,
        av.s + max(0.0, v_prev) * dt_step + 0.5 * max(0.0, a_cmd_eff) * dt_step * dt_step,
    )
    _, _, _, kappa_ahead = av.route.path.eval_scalar(s_est_hi)
    kappa_eff = max(abs(av.kappa), abs(kappa_ahead))

    mu_g = spec.mu_lat * GRAVITY_MPS2
    a_lat_now = v_prev * v_prev * kappa_eff
    a_fric_budget = math.sqrt(max(0.0, mu_g * mu_g - min(a_lat_now, mu_g) ** 2))
    a_lo = max(spec.a_min_mps2, -a_fric_budget)
    a_hi = min(spec.a_max_mps2, a_fric_budget)
    a = max(a_lo, min(a_hi, a_cmd_eff))

    if enforce_jerk:
        def _is_jerk_recoverable(a_try: float) -> tuple[bool, bool]:
            v1 = max(0.0, v_prev + a_try * dt_step)
            s1 = av.s + 0.5 * (v_prev + v1) * dt_step
            return jerk_ramp_check(spec, av.route, av.v_cap_grid, s1, v1, a_try, dt_step, dt_phys)

        ok_now, hit_curve = _is_jerk_recoverable(a)
        if not ok_now:
            hit_curve_cap = hit_curve
            a_search_lo = max(a_lo, a_jerk_lo)
            ok_lo, _ = _is_jerk_recoverable(a_search_lo)
            if not ok_lo:
                a = a_search_lo
            else:
                lo_b, hi_b = a_search_lo, a
                for _ in range(12):
                    mid_b = 0.5 * (lo_b + hi_b)
                    ok_m, _ = _is_jerk_recoverable(mid_b)
                    if ok_m:
                        lo_b = mid_b
                    else:
                        hi_b = mid_b
                a = lo_b

        if a < -0.55 * mu_g and v_prev > 1e-6:
            def _is_fric_release_ok(a_try: float) -> bool:
                v1 = max(0.0, v_prev + a_try * dt_step)
                s1 = av.s + 0.5 * (v_prev + v1) * dt_step
                return friction_jerk_release_check(spec, av.route, s1, v1, a_try, dt_step, dt_phys)

            if not _is_fric_release_ok(a):
                a_rel_hi = min(a_hi, a_jerk_hi, -0.55 * mu_g)
                if a_rel_hi > a + 1e-9:
                    if not _is_fric_release_ok(a_rel_hi):
                        a = a_rel_hi
                    else:
                        lo_f, hi_f = a, a_rel_hi
                        for _ in range(10):
                            mid_f = 0.5 * (lo_f + hi_f)
                            if _is_fric_release_ok(mid_f):
                                hi_f = mid_f
                            else:
                                lo_f = mid_f
                        a = hi_f
    else:
        v_cand = max(0.0, v_prev + a * dt_step)
        s_cand = av.s + 0.5 * (v_prev + v_cand) * dt_step
        v_cap_next = min(spec.v_max_mps, av.eval_v_cap(av.s), av.eval_v_cap(s_cand))
        if v_cand > v_cap_next + 1e-12:
            if v_cap_next < spec.v_max_mps - 1e-6:
                hit_curve_cap = True
            a = max(a_lo, min(a_hi, (v_cap_next - v_prev) / dt_step))
            v_chk = max(0.0, min(spec.v_max_mps, v_prev + a * dt_step))
            s_chk = av.s + 0.5 * (v_prev + v_chk) * dt_step
            v_cap_chk = min(spec.v_max_mps, av.eval_v_cap(av.s), av.eval_v_cap(s_chk))
            if v_chk > v_cap_chk + 1e-12:
                a = max(a_lo, min(a_hi, (v_cap_chk - v_prev) / dt_step))

    v_next = max(0.0, min(spec.v_max_mps, v_prev + a * dt_step))
    a_real = (v_next - v_prev) / dt_step
    s_next = av.s + 0.5 * (v_prev + v_next) * dt_step
    x_next, y_next, yaw_next, kappa_next = av.route.path.eval_scalar(s_next)

    # Post-step combined friction circle guard
    a_lat_next = v_next * v_next * abs(kappa_next)
    if math.hypot(a_real, a_lat_next) > mu_g:
        a_fric_tight = math.sqrt(max(0.0, mu_g * mu_g - min(a_lat_next, mu_g) ** 2))
        a_clamped = max(spec.a_min_mps2, -a_fric_tight, min(spec.a_max_mps2, a_fric_tight, a_real))
        v_next = max(0.0, min(spec.v_max_mps, v_prev + a_clamped * dt_step))
        a_real = (v_next - v_prev) / dt_step
        s_next = av.s + 0.5 * (v_prev + v_next) * dt_step
        x_next, y_next, yaw_next, kappa_next = av.route.path.eval_scalar(s_next)
        a_lat_next = v_next * v_next * abs(kappa_next)

    if not (
        math.isfinite(x_next)
        and math.isfinite(y_next)
        and math.isfinite(yaw_next)
        and math.isfinite(v_next)
        and math.isfinite(a_real)
    ):
        raise RuntimeError(f"NaN/Inf detected in physics integration for {spec.veh_id}.")

    v_viol = max(0.0, v_next - spec.v_max_mps, -v_next)
    a_viol = max(0.0, a_real - spec.a_max_mps2, spec.a_min_mps2 - a_real)
    jerk_viol = 0.0
    if enforce_jerk and v_prev > 1e-6 and v_next > 1e-6:
        jerk_viol = max(0.0, abs(a_real - a_prev) / dt_step - spec.j_max_mps3)
    fric_viol = max(0.0, math.hypot(a_real, a_lat_next) - mu_g)

    av.s = s_next
    av.x = x_next
    av.y = y_next
    av.yaw = yaw_next
    av.kappa = kappa_next
    av.v = v_next
    av.a = 0.0 if v_next <= 1e-9 and a_real <= 0.0 else a_real
    av.steer_rad = math.atan(spec.wheelbase_m * kappa_next)
    if v_next < 0.5:
        av.was_stopped = True

    return v_viol, a_viol, jerk_viol, fric_viol, hit_curve_cap


__all__ = [
    "_ActiveVehicle",
    "friction_jerk_release_check",
    "integrate_vehicle",
    "jerk_feasible_spawn_speed",
    "jerk_ramp_check",
]
