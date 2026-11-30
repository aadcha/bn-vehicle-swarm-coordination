"""2D geometry primitives: kinematics helpers, arc-length polylines, and OBB re-exports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
from typing import overload

import numpy as np

logger = logging.getLogger(__name__)

GRAVITY_MPS2: float = 9.81


@overload
def jerk_stopping_distance(
    v: float,
    a0: float,
    a_min: float,
    j_max: float = 4.0,
    *,
    dt_ctrl: float = 0.0,
) -> float: ...


@overload
def jerk_stopping_distance(
    v: np.ndarray,
    a0: np.ndarray,
    a_min: float,
    j_max: float = 4.0,
    *,
    dt_ctrl: float = 0.0,
) -> np.ndarray: ...


def jerk_stopping_distance(
    v: float | np.ndarray,
    a0: float | np.ndarray,
    a_min: float,
    j_max: float = 4.0,
    *,
    dt_ctrl: float = 0.0,
) -> float | np.ndarray:
    """Closed-form stopping distance from `(v, a0)` ramping at `-j_max` down to `a_min`.

    Supports both scalar (`float`) and vectorized (`np.ndarray`) inputs. Optional
    `dt_ctrl > 0` adds one control-step latency cushion `v * dt_ctrl`.
    """
    a_m = float(a_min)
    jm = float(j_max)
    dt_c = float(dt_ctrl)
    if not (math.isfinite(a_m) and a_m < 0.0):
        logger.error("Invalid a_min=%r for jerk_stopping_distance (must be finite and < 0).", a_min)
        raise ValueError(f"a_min must be finite and strictly negative, got {a_min!r}.")
    if not (math.isfinite(jm) and jm > 0.0):
        logger.error("Invalid j_max=%r for jerk_stopping_distance (must be finite and > 0).", j_max)
        raise ValueError(f"j_max must be finite and strictly positive, got {j_max!r}.")
    if not (math.isfinite(dt_c) and dt_c >= 0.0):
        logger.error(
            "Invalid dt_ctrl=%r for jerk_stopping_distance (must be finite and >= 0).", dt_ctrl
        )
        raise ValueError(f"dt_ctrl must be finite and >= 0, got {dt_ctrl!r}.")

    is_scalar = np.ndim(v) == 0 and np.ndim(a0) == 0
    if is_scalar:
        vf = float(v)
        af = float(a0)
        if not (math.isfinite(vf) and math.isfinite(af)):
            raise ValueError(f"Non-finite (v={v!r}, a0={a0!r}) in jerk_stopping_distance.")
        if vf < -1e-6:
            logger.error("Invalid negative speed v=%r in jerk_stopping_distance.", v)
            raise ValueError(f"v must be >= 0, got {v!r}.")
        v_pos = max(0.0, vf)
        if v_pos <= 1e-9:
            return 0.0
        a_init = max(a_m, af)
        t_r = (a_init - a_m) / jm
        disc = max(0.0, a_init * a_init + 2.0 * jm * v_pos)
        t_zero = (a_init + math.sqrt(disc)) / jm
        if t_zero <= t_r:
            d_brk = max(
                0.0,
                v_pos * t_zero + 0.5 * a_init * (t_zero * t_zero) - (jm / 6.0) * (t_zero**3),
            )
        else:
            v_after = max(0.0, v_pos + 0.5 * (a_init + a_m) * t_r)
            d_ramp = v_pos * t_r + (a_init / 3.0 + a_m / 6.0) * (t_r * t_r)
            d_brk = max(0.0, d_ramp + (v_after * v_after) / (2.0 * abs(a_m)))
        return float(d_brk + v_pos * dt_c)

    v_arr = np.asarray(v, dtype=np.float64)
    a_arr = np.asarray(a0, dtype=np.float64)
    if not (np.all(np.isfinite(v_arr)) and np.all(np.isfinite(a_arr))):
        raise ValueError("Non-finite v or a0 array passed to jerk_stopping_distance.")
    if bool(np.any(v_arr < -1e-6)):
        logger.error(
            "Invalid negative speed array entry (min=%r) in jerk_stopping_distance.",
            float(v_arr.min()),
        )
        raise ValueError(f"v must be >= 0, got min={float(v_arr.min())!r}.")
    v_pos = np.maximum(0.0, v_arr)
    a_init = np.maximum(a_m, a_arr)

    t_r = (a_init - a_m) / jm
    disc = np.maximum(0.0, a_init * a_init + 2.0 * jm * v_pos)
    t_zero = (a_init + np.sqrt(disc)) / jm

    d_during = v_pos * t_zero + 0.5 * a_init * (t_zero**2) - (jm / 6.0) * (t_zero**3)
    v_after = np.maximum(0.0, v_pos + 0.5 * (a_init + a_m) * t_r)
    d_ramp = v_pos * t_r + (a_init / 3.0 + a_m / 6.0) * (t_r**2)
    d_after = d_ramp + (v_after**2) / (2.0 * abs(a_m))

    d_brk = np.where(t_zero <= t_r, np.maximum(0.0, d_during), np.maximum(0.0, d_after))
    d_brk = np.where(v_pos <= 1e-9, 0.0, d_brk)
    return d_brk + v_pos * dt_c


def curvature_envelope(abs_kappa: np.ndarray) -> np.ndarray:
    """5-point (+/-2 knot) max curvature envelope so sharp OSM vertices never cause overshoot."""
    n = int(abs_kappa.shape[0])
    if n >= 5:
        k_env = abs_kappa.copy()
        k_env[1:] = np.maximum(k_env[1:], abs_kappa[:-1])
        k_env[:-1] = np.maximum(k_env[:-1], abs_kappa[1:])
        k_env[2:] = np.maximum(k_env[2:], abs_kappa[:-2])
        k_env[:-2] = np.maximum(k_env[:-2], abs_kappa[2:])
        return k_env
    if n >= 3:
        k_env = abs_kappa.copy()
        k_env[1:] = np.maximum(k_env[1:], abs_kappa[:-1])
        k_env[:-1] = np.maximum(k_env[:-1], abs_kappa[1:])
        return k_env
    return abs_kappa


def backward_brake_pass(s_grid: np.ndarray, v_cap: np.ndarray, a_brake: float) -> np.ndarray:
    """Enforce `v_cap[k] <= sqrt(v_cap[k+1]^2 + 2 * a_brake * ds)` in place along `s_grid`."""
    n = int(s_grid.shape[0])
    for k in range(n - 2, -1, -1):
        ds = float(s_grid[k + 1] - s_grid[k])
        v_allow = math.sqrt(v_cap[k + 1] * v_cap[k + 1] + 2.0 * a_brake * ds)
        if v_allow < v_cap[k]:
            v_cap[k] = v_allow
    return v_cap


_POLYLINE_VCAP_CACHE: dict[
    tuple[int, float, int, float, float, float, float, float, float, float, float, float, float],
    np.ndarray,
] = {}


def compute_polyline_vcap_profile(
    path: PolylinePath,
    v_limit_mps: float,
    a_curve_brk_mps2: float,
    mu_lat: float = 0.65,
    *,
    lat_mu_fraction: float = 0.80,
) -> np.ndarray:
    """Cached 1D lateral-friction + backward-braking speed ceiling along `path.s`."""
    v_lim = float(v_limit_mps)
    a_brk = float(a_curve_brk_mps2)
    mu = float(mu_lat)
    lat_f = float(lat_mu_fraction)
    if not (math.isfinite(v_lim) and v_lim > 0.0):
        raise ValueError(f"v_limit_mps must be finite and > 0, got {v_limit_mps!r}.")
    if not (math.isfinite(a_brk) and a_brk > 0.0):
        raise ValueError(f"a_curve_brk_mps2 must be finite and > 0, got {a_curve_brk_mps2!r}.")
    if not (math.isfinite(mu) and mu > 0.0 and math.isfinite(lat_f) and lat_f > 0.0):
        raise ValueError(
            f"mu_lat ({mu_lat!r}) and lat_mu_fraction ({lat_mu_fraction!r}) must be finite and > 0."
        )

    abs_k = np.abs(path.kappa)
    k_max = float(np.max(abs_k)) if abs_k.size > 0 else 0.0
    k_sum = float(np.sum(abs_k)) if abs_k.size > 0 else 0.0
    key = (
        id(path),
        round(float(path.total_length), 4),
        int(path.s.shape[0]),
        round(float(path.xy[0, 0]), 2),
        round(float(path.xy[0, 1]), 2),
        round(float(path.xy[-1, 0]), 2),
        round(float(path.xy[-1, 1]), 2),
        round(k_max, 5),
        round(k_sum, 5),
        round(v_lim, 4),
        round(a_brk, 4),
        round(mu, 4),
        round(lat_f, 4),
    )
    cached = _POLYLINE_VCAP_CACHE.get(key)
    if cached is not None:
        return cached

    k_env = curvature_envelope(abs_k)
    v_curve = np.where(
        k_env > 1e-5,
        np.sqrt((lat_f * mu * GRAVITY_MPS2) / np.maximum(k_env, 1e-5)),
        v_lim,
    )
    v_cap = np.maximum(0.5, np.minimum(v_lim, v_curve)).astype(np.float64)
    backward_brake_pass(path.s, v_cap, a_brk)

    if len(_POLYLINE_VCAP_CACHE) >= 16384:
        _POLYLINE_VCAP_CACHE.clear()
    _POLYLINE_VCAP_CACHE[key] = v_cap
    return v_cap


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to `(-pi, +pi]`."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if isinstance(wrapped, np.ndarray):
        return np.where(wrapped <= -math.pi, wrapped + 2.0 * math.pi, wrapped)
    return float(wrapped + 2.0 * math.pi if wrapped <= -math.pi else wrapped)


def cubic_bezier_polyline(
    p0: tuple[float, float],
    t0: tuple[float, float],
    p1: tuple[float, float],
    t1: tuple[float, float],
    n_samples: int = 33,
) -> np.ndarray:
    """Generate a smooth G^1 cubic Bezier polyline between `(p0, t0)` and `(p1, t1)`.

    Uses the circular-arc handle factor `4/3 * (sqrt(2) - 1)` when approach and exit rays
    intersect forward, giving near-constant turn curvature and exact lines when collinear.
    """
    p0_arr = np.asarray(p0, dtype=np.float64)
    p1_arr = np.asarray(p1, dtype=np.float64)
    t0_arr = np.asarray(t0, dtype=np.float64)
    t1_arr = np.asarray(t1, dtype=np.float64)

    n0 = float(np.hypot(t0_arr[0], t0_arr[1]))
    n1 = float(np.hypot(t1_arr[0], t1_arr[1]))
    if n0 < 1e-12 or n1 < 1e-12:
        raise ValueError("Tangent vectors for cubic_bezier_polyline must be non-zero.")
    t0_arr = t0_arr / n0
    t1_arr = t1_arr / n1

    chord = p1_arr - p0_arr
    dist = float(np.hypot(chord[0], chord[1]))
    if dist < 1e-9:
        return np.repeat(p0_arr[None, :], max(2, n_samples), axis=0)

    n_pts = max(2, int(n_samples))
    u_grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[:, None]

    dot_t = float(t0_arr[0] * t1_arr[0] + t0_arr[1] * t1_arr[1])
    chord_u = chord / dist
    if (
        dot_t > 0.999
        and float(t0_arr[0] * chord_u[0] + t0_arr[1] * chord_u[1]) > 0.999
        and abs(float(t0_arr[0] * chord_u[1] - t0_arr[1] * chord_u[0])) < 1e-3
    ):
        return (1.0 - u_grid) * p0_arr[None, :] + u_grid * p1_arr[None, :]

    # Ray intersection: p0 + alpha_ray * t0 = p1 - beta_ray * t1
    det = float(t0_arr[0] * t1_arr[1] - t0_arr[1] * t1_arr[0])
    kappa_circle = 0.552284749831
    if abs(det) > 1e-4:
        alpha_ray = float((chord[0] * t1_arr[1] - chord[1] * t1_arr[0]) / det)
        beta_ray = float((t0_arr[0] * chord[1] - t0_arr[1] * chord[0]) / det)
        if 1e-3 < alpha_ray < 3.0 * dist and 1e-3 < beta_ray < 3.0 * dist:
            alpha = max(0.15 * dist, min(0.85 * alpha_ray, kappa_circle * alpha_ray))
            beta = max(0.15 * dist, min(0.85 * beta_ray, kappa_circle * beta_ray))
        else:
            alpha = beta = 0.35 * dist
    else:
        alpha = beta = 0.35 * dist

    c1 = p0_arr + alpha * t0_arr
    c2 = p1_arr - beta * t1_arr
    om = 1.0 - u_grid
    return (
        (om**3) * p0_arr[None, :]
        + 3.0 * (om**2) * u_grid * c1[None, :]
        + 3.0 * om * (u_grid**2) * c2[None, :]
        + (u_grid**3) * p1_arr[None, :]
    )


@dataclass(frozen=True)
class PolylinePath:
    """Arc-length parameterized 2D polyline with O(1) pose, heading, and curvature lookup."""

    s: np.ndarray           # float64 [K], strictly increasing, s[0] == 0.0
    xy: np.ndarray          # float64 [K, 2]
    yaw_unwrap: np.ndarray  # float64 [K], continuous unwrapped heading [rad]
    yaw: np.ndarray         # float64 [K], wrapped heading in (-pi, pi]
    kappa: np.ndarray       # float64 [K], signed curvature d(yaw)/ds [1/m]
    total_length: float
    _uniform_ds: float      # > 0 if s is uniformly spaced, else 0.0

    @classmethod
    def from_points(
        cls,
        points: Sequence[tuple[float, float]] | np.ndarray,
        *,
        resample_ds: float = 0.25,
        smooth: bool = False,
    ) -> PolylinePath:
        """Build an arc-length parameterized `PolylinePath` from raw 2D points."""
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
            raise ValueError("PolylinePath requires at least 2 points of shape [N, 2].")

        dedup = [arr[0]]
        for pt in arr[1:]:
            if math.hypot(float(pt[0] - dedup[-1][0]), float(pt[1] - dedup[-1][1])) > 1e-6:
                dedup.append(pt)
        if len(dedup) < 2:
            raise ValueError("PolylinePath requires at least 2 distinct points.")
        xy_raw = np.asarray(dedup, dtype=np.float64)

        diffs = np.diff(xy_raw, axis=0)
        s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        total_len = float(s_raw[-1])
        if total_len <= 1e-9:
            raise ValueError("PolylinePath total length must be positive.")

        ds_target = max(0.02, float(resample_ds))
        n_samples = max(4, int(math.ceil(total_len / ds_target)) + 1)
        s_grid = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
        x_grid = np.interp(s_grid, s_raw, xy_raw[:, 0])
        y_grid = np.interp(s_grid, s_raw, xy_raw[:, 1])

        if smooth and n_samples > 6:
            kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
            x_sm = np.convolve(np.pad(x_grid, (2, 2), mode="edge"), kernel, mode="valid")
            y_sm = np.convolve(np.pad(y_grid, (2, 2), mode="edge"), kernel, mode="valid")
            x_sm[0], y_sm[0] = x_grid[0], y_grid[0]
            x_sm[-1], y_sm[-1] = x_grid[-1], y_grid[-1]
            xy_sm = np.stack([x_sm, y_sm], axis=-1)
            d_sm = np.diff(xy_sm, axis=0)
            s_sm = np.concatenate([[0.0], np.cumsum(np.hypot(d_sm[:, 0], d_sm[:, 1]))])
            total_len = float(s_sm[-1])
            s_grid = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
            x_grid = np.interp(s_grid, s_sm, x_sm)
            y_grid = np.interp(s_grid, s_sm, y_sm)

        xy = np.stack([x_grid, y_grid], axis=-1)
        dx = np.gradient(x_grid, s_grid)
        dy = np.gradient(y_grid, s_grid)
        yaw_unwrap = np.unwrap(np.arctan2(dy, dx))
        kappa = np.gradient(yaw_unwrap, s_grid)
        kappa = np.where(np.abs(kappa) < 1e-6, 0.0, kappa)
        yaw_wrapped = np.asarray(wrap_angle(yaw_unwrap), dtype=np.float64)
        uniform_ds = float(s_grid[1] - s_grid[0]) if n_samples >= 2 else 0.0

        return cls(
            s=s_grid,
            xy=xy,
            yaw_unwrap=yaw_unwrap,
            yaw=yaw_wrapped,
            kappa=kappa,
            total_length=total_len,
            _uniform_ds=uniform_ds,
        )

    @classmethod
    def concat(
        cls,
        paths: Sequence[PolylinePath],
        *,
        resample_ds: float = 0.25,
    ) -> tuple[PolylinePath, list[tuple[float, float]]]:
        """Concatenate consecutive segments into one polyline plus `(s_start, s_end)` intervals."""
        if not paths:
            raise ValueError("PolylinePath.concat requires at least one path.")

        seg_intervals: list[tuple[float, float]] = []
        raw_s_parts: list[np.ndarray] = []
        raw_xy_parts: list[np.ndarray] = []
        raw_yaw_parts: list[np.ndarray] = []
        raw_kappa_parts: list[np.ndarray] = []

        s_offset = 0.0
        prev_yaw_end: float | None = None
        for idx, p in enumerate(paths):
            s_start = s_offset
            s_end = s_offset + p.total_length
            seg_intervals.append((s_start, s_end))

            yaw_u = p.yaw_unwrap.copy()
            if prev_yaw_end is not None:
                shift = float(wrap_angle(yaw_u[0] - prev_yaw_end)) - (yaw_u[0] - prev_yaw_end)
                yaw_u = yaw_u + shift
            prev_yaw_end = float(yaw_u[-1])

            sl = slice(0, None) if idx == 0 else slice(1, None)
            raw_s_parts.append(p.s[sl] + s_offset)
            raw_xy_parts.append(p.xy[sl])
            raw_yaw_parts.append(yaw_u[sl])
            raw_kappa_parts.append(p.kappa[sl])
            s_offset = s_end

        s_cat = np.concatenate(raw_s_parts)
        xy_cat = np.concatenate(raw_xy_parts, axis=0)
        yaw_cat = np.concatenate(raw_yaw_parts)
        kappa_cat = np.concatenate(raw_kappa_parts)
        total_len = float(s_cat[-1])

        ds_target = max(0.05, float(resample_ds))
        n_samples = max(4, int(math.ceil(total_len / ds_target)) + 1)
        s_grid = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
        x_grid = np.interp(s_grid, s_cat, xy_cat[:, 0])
        y_grid = np.interp(s_grid, s_cat, xy_cat[:, 1])
        yaw_unwrap = np.interp(s_grid, s_cat, yaw_cat)
        kappa_grid = np.interp(s_grid, s_cat, kappa_cat)
        kappa_grid = np.where(np.abs(kappa_grid) < 1e-6, 0.0, kappa_grid)
        yaw_wrapped = np.asarray(wrap_angle(yaw_unwrap), dtype=np.float64)
        uniform_ds = float(s_grid[1] - s_grid[0])

        combined = cls(
            s=s_grid,
            xy=np.stack([x_grid, y_grid], axis=-1),
            yaw_unwrap=yaw_unwrap,
            yaw=yaw_wrapped,
            kappa=kappa_grid,
            total_length=total_len,
            _uniform_ds=uniform_ds,
        )
        return combined, seg_intervals

    def eval_scalar(self, s_query: float) -> tuple[float, float, float, float]:
        """O(1) scalar pose lookup `(x, y, yaw, kappa)` at arc-length `s_query`."""
        s_c = (
            0.0
            if s_query <= 0.0
            else (self.total_length if s_query >= self.total_length else s_query)
        )
        n = int(self.s.shape[0])
        if self._uniform_ds > 0.0:
            fidx = s_c / self._uniform_ds
            i0 = int(fidx)
            if i0 >= n - 1:
                return (
                    float(self.xy[-1, 0]),
                    float(self.xy[-1, 1]),
                    float(self.yaw[-1]),
                    float(self.kappa[-1]),
                )
            alpha = fidx - i0
        else:
            i0 = max(0, min(n - 2, int(np.searchsorted(self.s, s_c, side="right")) - 1))
            denom = float(self.s[i0 + 1] - self.s[i0])
            alpha = (s_c - float(self.s[i0])) / denom if denom > 1e-12 else 0.0

        i1 = i0 + 1
        x = float(self.xy[i0, 0]) + alpha * (float(self.xy[i1, 0]) - float(self.xy[i0, 0]))
        y = float(self.xy[i0, 1]) + alpha * (float(self.xy[i1, 1]) - float(self.xy[i0, 1]))
        yaw_u = float(self.yaw_unwrap[i0]) + alpha * (
            float(self.yaw_unwrap[i1]) - float(self.yaw_unwrap[i0])
        )
        kappa = float(self.kappa[i0]) + alpha * (float(self.kappa[i1]) - float(self.kappa[i0]))
        return x, y, float(wrap_angle(yaw_u)), kappa

    def eval(
        self, s_query: float | np.ndarray
    ) -> tuple[float, float, float, float] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate `(x, y, yaw, kappa)` at scalar or array arc-length(s)."""
        if np.ndim(s_query) == 0:
            return self.eval_scalar(float(s_query))

        s_arr = np.clip(np.asarray(s_query, dtype=np.float64), 0.0, self.total_length)
        n = int(self.s.shape[0])
        if self._uniform_ds > 0.0:
            fidx = s_arr / self._uniform_ds
            i0 = np.clip(np.floor(fidx).astype(np.int64), 0, n - 2)
            alpha = np.clip(fidx - i0, 0.0, 1.0)
        else:
            i0 = np.clip(np.searchsorted(self.s, s_arr, side="right") - 1, 0, n - 2)
            denom = np.maximum(self.s[i0 + 1] - self.s[i0], 1e-12)
            alpha = np.clip((s_arr - self.s[i0]) / denom, 0.0, 1.0)

        i1 = i0 + 1
        x = self.xy[i0, 0] + alpha * (self.xy[i1, 0] - self.xy[i0, 0])
        y = self.xy[i0, 1] + alpha * (self.xy[i1, 1] - self.xy[i0, 1])
        yaw_u = self.yaw_unwrap[i0] + alpha * (self.yaw_unwrap[i1] - self.yaw_unwrap[i0])
        kappa = self.kappa[i0] + alpha * (self.kappa[i1] - self.kappa[i0])
        yaw = np.asarray(wrap_angle(yaw_u), dtype=np.float64)
        return x, y, yaw, kappa

    def project(
        self,
        x: float,
        y: float,
        *,
        s_hint: float | None = None,
        window_m: float = 15.0,
    ) -> tuple[float, float, float, float]:
        """Project `(x, y)` onto the polyline, returning `(s_proj, lat_err_left, yaw, kappa)`."""
        n = int(self.s.shape[0])
        if s_hint is None or self._uniform_ds <= 0.0:
            i0, i1 = 0, n - 1
        else:
            i_center = int(round(max(0.0, min(self.total_length, s_hint)) / self._uniform_ds))
            half_w = max(4, int(math.ceil(window_m / self._uniform_ds)))
            i0 = max(0, i_center - half_w)
            i1 = min(n - 1, i_center + half_w)

        a = self.xy[i0:i1]
        b = self.xy[i0 + 1 : i1 + 1]
        ab = b - a
        ab_sq = ab[:, 0] ** 2 + ab[:, 1] ** 2
        ap_x = x - a[:, 0]
        ap_y = y - a[:, 1]
        t = np.where(
            ab_sq > 1e-15, (ap_x * ab[:, 0] + ap_y * ab[:, 1]) / np.maximum(ab_sq, 1e-15), 0.0
        )
        t = np.clip(t, 0.0, 1.0)
        qx = a[:, 0] + t * ab[:, 0]
        qy = a[:, 1] + t * ab[:, 1]
        best = int(np.argmin((x - qx) ** 2 + (y - qy) ** 2))

        seg_idx = i0 + best
        s_proj = float(self.s[seg_idx]) + float(t[best]) * (
            float(self.s[seg_idx + 1]) - float(self.s[seg_idx])
        )
        px, py, p_yaw, p_kappa = self.eval_scalar(s_proj)
        lat_left = (x - px) * (-math.sin(p_yaw)) + (y - py) * math.cos(p_yaw)
        return s_proj, lat_left, p_yaw, p_kappa


def sample_path_with_extensions(
    path: PolylinePath,
    *,
    from_path: PolylinePath | None,
    to_path: PolylinePath | None,
    pre_ext_m: float,
    post_ext_m: float,
    sample_ds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(s_rel, x, y, yaw)` along `[pre_ext, path, post_ext]` relative to `path` start."""
    ds = max(0.05, float(sample_ds))
    s_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    yaw_parts: list[np.ndarray] = []

    if pre_ext_m > 1e-6:
        if from_path is not None and from_path.total_length > 1e-3:
            pre_len = min(pre_ext_m, from_path.total_length)
            n_pre = max(2, int(math.ceil(pre_len / ds)))
            s_l = np.linspace(
                from_path.total_length - pre_len, from_path.total_length, n_pre + 1
            )[:-1]
            xl, yl, yawl, _ = from_path.eval(s_l)
            assert (
                isinstance(xl, np.ndarray)
                and isinstance(yl, np.ndarray)
                and isinstance(yawl, np.ndarray)
            )
            s_parts.append(s_l - from_path.total_length)
            x_parts.append(xl)
            y_parts.append(yl)
            yaw_parts.append(yawl)
        else:
            n_pre = max(2, int(math.ceil(pre_ext_m / ds)))
            s_pre = np.linspace(-pre_ext_m, 0.0, n_pre + 1)[:-1]
            x0, y0, yaw0, _ = path.eval_scalar(0.0)
            s_parts.append(s_pre)
            x_parts.append(x0 + s_pre * math.cos(yaw0))
            y_parts.append(y0 + s_pre * math.sin(yaw0))
            yaw_parts.append(np.full_like(s_pre, yaw0))

    n_mid = max(4, int(math.ceil(path.total_length / ds)) + 1)
    s_mid = np.linspace(0.0, path.total_length, n_mid, dtype=np.float64)
    xm, ym, yawm, _ = path.eval(s_mid)
    assert isinstance(xm, np.ndarray) and isinstance(ym, np.ndarray) and isinstance(yawm, np.ndarray)
    s_parts.append(s_mid)
    x_parts.append(xm)
    y_parts.append(ym)
    yaw_parts.append(yawm)

    if post_ext_m > 1e-6:
        if to_path is not None and to_path.total_length > 1e-3:
            post_len = min(post_ext_m, to_path.total_length)
            n_post = max(2, int(math.ceil(post_len / ds)))
            s_l = np.linspace(0.0, post_len, n_post + 1)[1:]
            xl, yl, yawl, _ = to_path.eval(s_l)
            assert (
                isinstance(xl, np.ndarray)
                and isinstance(yl, np.ndarray)
                and isinstance(yawl, np.ndarray)
            )
            s_parts.append(path.total_length + s_l)
            x_parts.append(xl)
            y_parts.append(yl)
            yaw_parts.append(yawl)
        else:
            n_post = max(2, int(math.ceil(post_ext_m / ds)))
            s_post = np.linspace(0.0, post_ext_m, n_post + 1)[1:]
            x1, y1, yaw1, _ = path.eval_scalar(path.total_length)
            s_parts.append(path.total_length + s_post)
            x_parts.append(x1 + s_post * math.cos(yaw1))
            y_parts.append(y1 + s_post * math.sin(yaw1))
            yaw_parts.append(np.full_like(s_post, yaw1))

    return (
        np.concatenate(s_parts),
        np.concatenate(x_parts),
        np.concatenate(y_parts),
        np.concatenate(yaw_parts),
    )


# Re-export OBB and conflict-zone APIs from `obb.py` for full backward compatibility.
from nextgen.env.obb import (  # noqa: E402
    ConflictType,
    ConflictZone,
    check_all_pairs_obb,
    compute_movement_conflict_zone,
    continuous_substep_obb_min_distance,
    obb_corners,
    obb_signed_distance,
    refine_substep_min,
)

__all__ = [
    "ConflictType",
    "ConflictZone",
    "GRAVITY_MPS2",
    "PolylinePath",
    "backward_brake_pass",
    "check_all_pairs_obb",
    "compute_movement_conflict_zone",
    "compute_polyline_vcap_profile",
    "continuous_substep_obb_min_distance",
    "cubic_bezier_polyline",
    "curvature_envelope",
    "jerk_stopping_distance",
    "obb_corners",
    "obb_signed_distance",
    "refine_substep_min",
    "sample_path_with_extensions",
    "wrap_angle",
]
