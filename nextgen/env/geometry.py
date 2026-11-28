"""2D geometry primitives: smooth arc-length polylines, exact zero-shrinkage SAT OBB,
and swept-OBB intersection conflict zone computation.

Pure NumPy + Python stdlib; zero legacy swarm imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
from typing import Literal, overload

import numpy as np

logger = logging.getLogger(__name__)

GRAVITY_MPS2: float = 9.81


# =============================================================================
# Canonical Physical Kinematics & Static Curve Speed Envelope Helpers
# =============================================================================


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
    """Exact closed-form physical stopping distance from `(v, a0)` ramping at `-j_max` to `a_min`.

    Canonical shared implementation for both scalar (`float`) and vectorized (`np.ndarray`) inputs.
    Optional `dt_ctrl > 0` adds one control-step latency cushion `v * dt_ctrl`.
    Fails loudly on invalid physical bounds (`a_min >= 0`, `j_max <= 0`, `dt_ctrl < 0`, non-finite).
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
        logger.error("Invalid dt_ctrl=%r for jerk_stopping_distance (must be finite and >= 0).", dt_ctrl)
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
                v_pos * t_zero + 0.5 * a_init * (t_zero * t_zero) - (jm / 6.0) * (t_zero ** 3),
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
        logger.error("Invalid negative speed array entry (min=%r) in jerk_stopping_distance.", float(v_arr.min()))
        raise ValueError(f"v must be >= 0, got min={float(v_arr.min())!r}.")
    v_pos = np.maximum(0.0, v_arr)
    a_init = np.maximum(a_m, a_arr)

    t_r = (a_init - a_m) / jm
    disc = np.maximum(0.0, a_init * a_init + 2.0 * jm * v_pos)
    t_zero = (a_init + np.sqrt(disc)) / jm

    d_during = v_pos * t_zero + 0.5 * a_init * (t_zero ** 2) - (jm / 6.0) * (t_zero ** 3)
    v_after = np.maximum(0.0, v_pos + 0.5 * (a_init + a_m) * t_r)
    d_ramp = v_pos * t_r + (a_init / 3.0 + a_m / 6.0) * (t_r ** 2)
    d_after = d_ramp + (v_after ** 2) / (2.0 * abs(a_m))

    d_brk = np.where(t_zero <= t_r, np.maximum(0.0, d_during), np.maximum(0.0, d_after))
    d_brk = np.where(v_pos <= 1e-9, 0.0, d_brk)
    return d_brk + v_pos * dt_c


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
    """Canonical cached 1D static lateral-friction + backward-braking speed ceiling along `path.s`.

    Uses a 5-point (+/-2 knot) curvature envelope so sharp OSM vertices never cause speed
    overshoot, followed by an exact backward braking pass at `a_curve_brk_mps2`.
    """
    v_lim = float(v_limit_mps)
    a_brk = float(a_curve_brk_mps2)
    mu = float(mu_lat)
    lat_f = float(lat_mu_fraction)
    if not (math.isfinite(v_lim) and v_lim > 0.0):
        raise ValueError(f"v_limit_mps must be finite and > 0, got {v_limit_mps!r}.")
    if not (math.isfinite(a_brk) and a_brk > 0.0):
        raise ValueError(f"a_curve_brk_mps2 must be finite and > 0, got {a_curve_brk_mps2!r}.")
    if not (math.isfinite(mu) and mu > 0.0 and math.isfinite(lat_f) and lat_f > 0.0):
        raise ValueError(f"mu_lat ({mu_lat!r}) and lat_mu_fraction ({lat_mu_fraction!r}) must be finite and > 0.")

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

    s_grid = path.s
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

    v_curve = np.where(
        k_env > 1e-5,
        np.sqrt((lat_f * mu * GRAVITY_MPS2) / np.maximum(k_env, 1e-5)),
        v_lim,
    )
    v_cap = np.maximum(0.5, np.minimum(v_lim, v_curve)).astype(np.float64)
    for k in range(n - 2, -1, -1):
        ds = float(s_grid[k + 1] - s_grid[k])
        v_allow = math.sqrt(v_cap[k + 1] * v_cap[k + 1] + 2.0 * a_brk * ds)
        if v_allow < v_cap[k]:
            v_cap[k] = v_allow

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

    Uses the exact circular-arc Bezier handle factor (`0.55228475`) when the approach
    and exit rays intersect forward, yielding near-constant curvature through turns
    and exact straight lines for collinear approaches.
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

    # Check if straight / collinear
    dot_t = float(t0_arr[0] * t1_arr[0] + t0_arr[1] * t1_arr[1])
    chord_u = chord / dist
    if (
        dot_t > 0.999
        and float(t0_arr[0] * chord_u[0] + t0_arr[1] * chord_u[1]) > 0.999
        and abs(float(t0_arr[0] * chord_u[1] - t0_arr[1] * chord_u[0])) < 1e-3
    ):
        return (1.0 - u_grid) * p0_arr[None, :] + u_grid * p1_arr[None, :]

    # Solve ray intersection p0 + alpha_ray * t0 = p1 - beta_ray * t1
    # => [t0, t1] @ [alpha_ray, beta_ray]^T = p1 - p0
    det = float(t0_arr[0] * t1_arr[1] - t0_arr[1] * t1_arr[0])
    kappa_circle = 0.552284749831  # 4/3 * (sqrt(2) - 1)
    if abs(det) > 1e-4:
        alpha_ray = float((chord[0] * t1_arr[1] - chord[1] * t1_arr[0]) / det)
        beta_ray = float((t0_arr[0] * chord[1] - t0_arr[1] * chord[0]) / det)
        if alpha_ray > 1e-3 and beta_ray > 1e-3 and alpha_ray < 3.0 * dist and beta_ray < 3.0 * dist:
            alpha = max(0.15 * dist, min(0.85 * alpha_ray, kappa_circle * alpha_ray))
            beta = max(0.15 * dist, min(0.85 * beta_ray, kappa_circle * beta_ray))
        else:
            alpha = beta = 0.35 * dist
    else:
        alpha = beta = 0.35 * dist

    c1 = p0_arr + alpha * t0_arr
    c2 = p1_arr - beta * t1_arr

    om = 1.0 - u_grid
    pts = (
        (om**3) * p0_arr[None, :]
        + 3.0 * (om**2) * u_grid * c1[None, :]
        + 3.0 * om * (u_grid**2) * c2[None, :]
        + (u_grid**3) * p1_arr[None, :]
    )
    return pts


@dataclass(frozen=True)
class PolylinePath:
    """Arc-length parameterized 2D polyline with exact pose, heading, and curvature lookup."""

    s: np.ndarray          # float64 [K], strictly increasing, s[0] == 0.0
    xy: np.ndarray         # float64 [K, 2]
    yaw_unwrap: np.ndarray # float64 [K], continuous unwrapped heading [rad]
    yaw: np.ndarray        # float64 [K], wrapped heading in (-pi, pi]
    kappa: np.ndarray      # float64 [K], signed curvature d(yaw)/ds [1/m]
    total_length: float
    _uniform_ds: float     # > 0 if s is uniformly spaced, else 0.0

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

        # Deduplicate consecutive coincident points
        dedup = [arr[0]]
        for pt in arr[1:]:
            if math.hypot(float(pt[0] - dedup[-1][0]), float(pt[1] - dedup[-1][1])) > 1e-6:
                dedup.append(pt)
        if len(dedup) < 2:
            raise ValueError("PolylinePath requires at least 2 distinct points.")
        xy_raw = np.asarray(dedup, dtype=np.float64)

        diffs = np.diff(xy_raw, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        s_raw = np.concatenate([[0.0], np.cumsum(seg_lens)])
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
            # Keep exact endpoints unchanged
            x_sm[0], y_sm[0] = x_grid[0], y_grid[0]
            x_sm[-1], y_sm[-1] = x_grid[-1], y_grid[-1]
            # Re-parameterize uniformly by arc-length after smoothing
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
        yaw_raw = np.arctan2(dy, dx)
        yaw_unwrap = np.unwrap(yaw_raw)
        kappa = np.gradient(yaw_unwrap, s_grid)
        # Zero out tiny numerical noise on straight segments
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
        """Concatenate consecutive `PolylinePath` segments into a single route polyline.

        Returns `(combined_path, segment_s_intervals)` where each entry `(s_start, s_end)`
        gives the exact arc-length interval of the corresponding input segment.
        """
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
        """Fast O(1) scalar pose lookup `(x, y, yaw, kappa)` at arc-length `s_query`."""
        s_c = 0.0 if s_query <= 0.0 else (self.total_length if s_query >= self.total_length else s_query)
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
            i0 = int(np.searchsorted(self.s, s_c, side="right")) - 1
            i0 = max(0, min(n - 2, i0))
            denom = float(self.s[i0 + 1] - self.s[i0])
            alpha = (s_c - float(self.s[i0])) / denom if denom > 1e-12 else 0.0

        i1 = i0 + 1
        x = float(self.xy[i0, 0]) + alpha * (float(self.xy[i1, 0]) - float(self.xy[i0, 0]))
        y = float(self.xy[i0, 1]) + alpha * (float(self.xy[i1, 1]) - float(self.xy[i0, 1]))
        yaw_u = float(self.yaw_unwrap[i0]) + alpha * (float(self.yaw_unwrap[i1]) - float(self.yaw_unwrap[i0]))
        kappa = float(self.kappa[i0]) + alpha * (float(self.kappa[i1]) - float(self.kappa[i0]))
        yaw = float(wrap_angle(yaw_u))
        return x, y, yaw, kappa

    def eval(
        self, s_query: float | np.ndarray
    ) -> tuple[float, float, float, float] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate `(x, y, yaw, kappa)` at scalar or vectorized array arc-length(s)."""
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
        """Project `(x, y)` onto the exact piecewise-linear polyline.

        Returns `(s_proj, signed_lat_err_left, path_yaw, kappa)` where `signed_lat_err_left > 0`
        means `(x, y)` lies to the left of the path direction.
        """
        n = int(self.s.shape[0])
        if s_hint is None or self._uniform_ds <= 0.0:
            i0, i1 = 0, n - 1
        else:
            i_center = int(round(max(0.0, min(self.total_length, s_hint)) / self._uniform_ds))
            half_w = max(4, int(math.ceil(window_m / self._uniform_ds)))
            i0 = max(0, i_center - half_w)
            i1 = min(n - 1, i_center + half_w)

        a = self.xy[i0:i1]          # [M, 2]
        b = self.xy[i0 + 1 : i1 + 1]  # [M, 2]
        ab = b - a
        ab_sq = ab[:, 0] ** 2 + ab[:, 1] ** 2
        ap_x = x - a[:, 0]
        ap_y = y - a[:, 1]
        t = np.where(ab_sq > 1e-15, (ap_x * ab[:, 0] + ap_y * ab[:, 1]) / np.maximum(ab_sq, 1e-15), 0.0)
        t = np.clip(t, 0.0, 1.0)
        qx = a[:, 0] + t * ab[:, 0]
        qy = a[:, 1] + t * ab[:, 1]
        d2 = (x - qx) ** 2 + (y - qy) ** 2
        best = int(np.argmin(d2))

        seg_idx = i0 + best
        t_best = float(t[best])
        s_proj = float(self.s[seg_idx]) + t_best * (float(self.s[seg_idx + 1]) - float(self.s[seg_idx]))
        px, py, p_yaw, p_kappa = self.eval_scalar(s_proj)
        nx_left = -math.sin(p_yaw)
        ny_left = math.cos(p_yaw)
        lat_left = (x - px) * nx_left + (y - py) * ny_left
        return s_proj, lat_left, p_yaw, p_kappa


# =============================================================================
# Exact Zero-Shrinkage 2D Oriented Bounding Box (OBB) SAT & Euclidean Clearance
# =============================================================================

_OBB_SIGNS_L = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
_OBB_SIGNS_W = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)


def obb_corners(
    centers_xy: np.ndarray,
    yaws: np.ndarray,
    lengths: np.ndarray,
    widths: np.ndarray,
) -> np.ndarray:
    """Compute exact unshrunk (`shrink = 0.0 m`) CCW 2D OBB corners `[N, 4, 2]`."""
    c_xy = np.asarray(centers_xy, dtype=np.float64)
    single = c_xy.ndim == 1
    if single:
        c_xy = c_xy[None, :]
    yaw_arr = np.atleast_1d(np.asarray(yaws, dtype=np.float64))
    hl = 0.5 * np.atleast_1d(np.asarray(lengths, dtype=np.float64))
    hw = 0.5 * np.atleast_1d(np.asarray(widths, dtype=np.float64))

    cos_y = np.cos(yaw_arr)
    sin_y = np.sin(yaw_arr)
    ux, uy = cos_y, sin_y
    vx, vy = -sin_y, cos_y

    cx = c_xy[:, 0:1] + (hl * ux)[:, None] * _OBB_SIGNS_L[None, :] + (hw * vx)[:, None] * _OBB_SIGNS_W[None, :]
    cy = c_xy[:, 1:2] + (hl * uy)[:, None] * _OBB_SIGNS_L[None, :] + (hw * vy)[:, None] * _OBB_SIGNS_W[None, :]
    out = np.stack([cx, cy], axis=-1)
    return out[0] if single else out


def _point_to_segment_dist_sq(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-15:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = px - (ax + t * abx)
    dy = py - (ay + t * aby)
    return dx * dx + dy * dy


def _obb_corners_scalar(
    cx: float, cy: float, yaw: float, length: float, width: float
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    hl = 0.5 * length
    hw = 0.5 * width
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx, ly = hl * c, hl * s
    wx, wy = -hw * s, hw * c
    return (
        (cx + lx + wx, cy + ly + wy),
        (cx - lx + wx, cy - ly + wy),
        (cx - lx - wx, cy - ly - wy),
        (cx + lx - wx, cy + ly - wy),
    )


def obb_signed_distance(
    center_a: tuple[float, float],
    yaw_a: float,
    len_a: float,
    wid_a: float,
    center_b: tuple[float, float],
    yaw_b: float,
    len_b: float,
    wid_b: float,
) -> tuple[bool, float]:
    """Exact zero-shrinkage 2D SAT collision & exact Euclidean bumper-to-bumper signed distance.

    Returns `(is_colliding, signed_distance_m)`:
    - Touching or overlapping (`gap <= 0` on all 4 axes): `(True, -penetration_depth_m <= 0.0)`
    - Strictly separated: `(False, exact_euclidean_distance_m > 0.0)`
    """
    ca = _obb_corners_scalar(center_a[0], center_a[1], yaw_a, len_a, wid_a)
    cb = _obb_corners_scalar(center_b[0], center_b[1], yaw_b, len_b, wid_b)

    cos_a, sin_a = math.cos(yaw_a), math.sin(yaw_a)
    cos_b, sin_b = math.cos(yaw_b), math.sin(yaw_b)
    axes = (
        (cos_a, sin_a),
        (-sin_a, cos_a),
        (cos_b, sin_b),
        (-sin_b, cos_b),
    )

    min_overlap = float("inf")
    for ax, ay in axes:
        pa0 = ca[0][0] * ax + ca[0][1] * ay
        pa1 = ca[1][0] * ax + ca[1][1] * ay
        pa2 = ca[2][0] * ax + ca[2][1] * ay
        pa3 = ca[3][0] * ax + ca[3][1] * ay
        min_a = min(pa0, pa1, pa2, pa3)
        max_a = max(pa0, pa1, pa2, pa3)

        pb0 = cb[0][0] * ax + cb[0][1] * ay
        pb1 = cb[1][0] * ax + cb[1][1] * ay
        pb2 = cb[2][0] * ax + cb[2][1] * ay
        pb3 = cb[3][0] * ax + cb[3][1] * ay
        min_b = min(pb0, pb1, pb2, pb3)
        max_b = max(pb0, pb1, pb2, pb3)

        gap = max(min_a - max_b, min_b - max_a)
        if gap > 0.0:
            # Separated: compute exact 2D Euclidean polygon-to-polygon distance
            best_d2 = float("inf")
            for i in range(4):
                pax, pay = ca[i]
                pbx, pby = cb[i]
                for j in range(4):
                    j2 = (j + 1) & 3
                    d2_ab = _point_to_segment_dist_sq(pax, pay, cb[j][0], cb[j][1], cb[j2][0], cb[j2][1])
                    if d2_ab < best_d2:
                        best_d2 = d2_ab
                    d2_ba = _point_to_segment_dist_sq(pbx, pby, ca[j][0], ca[j][1], ca[j2][0], ca[j2][1])
                    if d2_ba < best_d2:
                        best_d2 = d2_ba
            return False, math.sqrt(max(0.0, best_d2))

        overlap = min(max_a, max_b) - max(min_a, min_b)
        if overlap < min_overlap:
            min_overlap = overlap

    return True, -max(0.0, min_overlap)


def _batch_obb_sat_and_distance(
    corners_a: np.ndarray,
    yaws_a: np.ndarray,
    corners_b: np.ndarray,
    yaws_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact SAT & Euclidean distance for `[M]` candidate OBB pairs.

    Returns `(is_colliding [M] bool, signed_distance [M] float64)`.
    """
    m = corners_a.shape[0]
    if m == 0:
        return np.zeros((0,), dtype=bool), np.zeros((0,), dtype=np.float64)

    ca, sa = np.cos(yaws_a), np.sin(yaws_a)
    cb, sb = np.cos(yaws_b), np.sin(yaws_b)
    # axes: [M, 4, 2]
    axes = np.stack(
        [
            np.stack([ca, sa], axis=-1),
            np.stack([-sa, ca], axis=-1),
            np.stack([cb, sb], axis=-1),
            np.stack([-sb, cb], axis=-1),
        ],
        axis=1,
    )
    # Projections: [M, 4 axes, 4 corners]
    proj_a = np.einsum("mak,mck->mac", axes, corners_a)
    proj_b = np.einsum("mak,mck->mac", axes, corners_b)

    min_a = proj_a.min(axis=2)
    max_a = proj_a.max(axis=2)
    min_b = proj_b.min(axis=2)
    max_b = proj_b.max(axis=2)

    gap = np.maximum(min_a - max_b, min_b - max_a)  # [M, 4]
    is_coll = np.all(gap <= 0.0, axis=1)

    signed_dist = np.empty((m,), dtype=np.float64)
    if np.any(is_coll):
        overlap = np.minimum(max_a[is_coll], max_b[is_coll]) - np.maximum(min_a[is_coll], min_b[is_coll])
        signed_dist[is_coll] = -np.maximum(0.0, overlap.min(axis=1))

    sep = ~is_coll
    if np.any(sep):
        # Exact Euclidean distance for all separated pairs vectorized over 4 vertices x 4 edges x 2 directions
        ca_s = corners_a[sep]  # [S, 4, 2]
        cb_s = corners_b[sep]  # [S, 4, 2]
        d2_ab = _batch_verts_to_poly_edges_d2(ca_s, cb_s)
        d2_ba = _batch_verts_to_poly_edges_d2(cb_s, ca_s)
        signed_dist[sep] = np.sqrt(np.maximum(0.0, np.minimum(d2_ab, d2_ba)))

    return is_coll, signed_dist


def _batch_verts_to_poly_edges_d2(verts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Minimum squared distance from each vertex of `verts [S, 4, 2]` to edges of `poly [S, 4, 2]`."""
    a = poly[:, :, :]                         # [S, 4, 2]
    b = np.roll(poly, -1, axis=1)             # [S, 4, 2]
    ab = b - a                                # [S, 4, 2]
    ab_sq = ab[:, :, 0] ** 2 + ab[:, :, 1] ** 2  # [S, 4]

    # Broadcast: verts [S, 4_v, 1_e, 2], a [S, 1_v, 4_e, 2]
    ap = verts[:, :, None, :] - a[:, None, :, :]
    dot = ap[:, :, :, 0] * ab[:, None, :, 0] + ap[:, :, :, 1] * ab[:, None, :, 1]
    t = np.where(ab_sq[:, None, :] > 1e-15, dot / np.maximum(ab_sq[:, None, :], 1e-15), 0.0)
    t = np.clip(t, 0.0, 1.0)
    qx = a[:, None, :, 0] + t * ab[:, None, :, 0]
    qy = a[:, None, :, 1] + t * ab[:, None, :, 1]
    dx = verts[:, :, None, 0] - qx
    dy = verts[:, :, None, 1] - qy
    d2 = dx * dx + dy * dy  # [S, 4, 4]
    return d2.min(axis=(1, 2))


def check_all_pairs_obb(
    centers_xy: np.ndarray,
    yaws: np.ndarray,
    lengths: np.ndarray,
    widths: np.ndarray,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Vectorized exact zero-shrinkage SAT OBB audit across ALL active pairs on the network.

    Never skips any pair that could collide OR reduce global `min_obb_clearance_m`.

    Returns `(min_obb_clearance_m, collisions)` where `collisions` is a list of
    `(i, j, signed_dist_m)` tuples with `i < j` and `signed_dist_m <= 0.0`.
    """
    n = int(centers_xy.shape[0])
    if n < 2:
        return float("inf"), []

    # Pairwise center-to-center distance upper triangle
    ii, jj = np.triu_indices(n, k=1)
    dx = centers_xy[jj, 0] - centers_xy[ii, 0]
    dy = centers_xy[jj, 1] - centers_xy[ii, 1]
    center_dist = np.hypot(dx, dy)

    half_diag = 0.5 * np.hypot(lengths, widths)
    sum_r = half_diag[ii] + half_diag[jj]
    lb_clear = center_dist - sum_r

    # Tight upper bound on global min clearance from the closest center-to-center pair
    closest_k = int(np.argmin(lb_clear))
    ub_min_clear = float(center_dist[closest_k])

    # Every pair that could collide (lb <= 0) OR beat ub_min_clear must be checked exactly
    cand_mask = (lb_clear <= 0.0) | (lb_clear <= ub_min_clear + 1e-9)
    cand_idx = np.nonzero(cand_mask)[0]
    ci = ii[cand_idx]
    cj = jj[cand_idx]

    all_corners = obb_corners(centers_xy, yaws, lengths, widths)
    is_coll, signed_dist = _batch_obb_sat_and_distance(
        all_corners[ci], yaws[ci], all_corners[cj], yaws[cj]
    )

    min_clearance = float(np.min(signed_dist)) if signed_dist.size > 0 else float("inf")
    collisions: list[tuple[int, int, float]] = []
    if np.any(is_coll):
        for k in np.nonzero(is_coll)[0]:
            collisions.append((int(ci[k]), int(cj[k]), float(signed_dist[k])))
    return min_clearance, collisions


def continuous_substep_obb_min_distance(
    c0_a: tuple[float, float],
    yaw0_a: float,
    c1_a: tuple[float, float],
    yaw1_a: float,
    len_a: float,
    wid_a: float,
    c0_b: tuple[float, float],
    yaw0_b: float,
    c1_b: tuple[float, float],
    yaw1_b: float,
    len_b: float,
    wid_b: float,
) -> tuple[bool, float, float]:
    """Find continuous minimum exact OBB signed distance over `tau in [0, 1]` within one substep.

    Probes interior points and runs golden-section refinement to ~0.5 ms temporal precision
    so even 1 cm grazing T-bone collisions cannot tunnel between physics substeps.

    Returns `(is_colliding, min_signed_dist_m, tau_at_min)`.
    """
    dyaw_a = float(wrap_angle(yaw1_a - yaw0_a))
    dyaw_b = float(wrap_angle(yaw1_b - yaw0_b))

    def eval_tau(tau: float) -> tuple[bool, float]:
        ax = c0_a[0] + tau * (c1_a[0] - c0_a[0])
        ay = c0_a[1] + tau * (c1_a[1] - c0_a[1])
        bx = c0_b[0] + tau * (c1_b[0] - c0_b[0])
        by = c0_b[1] + tau * (c1_b[1] - c0_b[1])
        return obb_signed_distance(
            (ax, ay), yaw0_a + tau * dyaw_a, len_a, wid_a,
            (bx, by), yaw0_b + tau * dyaw_b, len_b, wid_b,
        )

    # Coarse 5-point probe across [0, 1]
    taus = (0.0, 0.25, 0.5, 0.75, 1.0)
    vals = [eval_tau(t) for t in taus]
    best_idx = min(range(5), key=lambda k: vals[k][1])
    best_coll, best_d = vals[best_idx]
    best_tau = taus[best_idx]

    # Golden-section refinement on the bracketing interval around best_idx
    lo = taus[max(0, best_idx - 1)]
    hi = taus[min(4, best_idx + 1)]
    gr = (math.sqrt(5.0) - 1.0) * 0.5  # 0.6180339...
    x1 = hi - gr * (hi - lo)
    x2 = lo + gr * (hi - lo)
    c1_flag, f1 = eval_tau(x1)
    c2_flag, f2 = eval_tau(x2)
    for _ in range(7):
        if f1 < best_d:
            best_d, best_coll, best_tau = f1, c1_flag, x1
        if f2 < best_d:
            best_d, best_coll, best_tau = f2, c2_flag, x2
        if f1 < f2:
            hi = x2
            x2, f2, c2_flag = x1, f1, c1_flag
            x1 = hi - gr * (hi - lo)
            c1_flag, f1 = eval_tau(x1)
        else:
            lo = x1
            x1, f1, c1_flag = x2, f2, c2_flag
            x2 = lo + gr * (hi - lo)
            c2_flag, f2 = eval_tau(x2)

    if f1 < best_d:
        best_d, best_coll, best_tau = f1, c1_flag, x1
    if f2 < best_d:
        best_d, best_coll, best_tau = f2, c2_flag, x2
    return best_coll or (best_d <= 0.0), best_d, best_tau


# =============================================================================
# Exact 2D Swept-OBB Movement Conflict Zone Precomputation
# =============================================================================

ConflictType = Literal["crossing", "merging", "diverging"]


@dataclass(frozen=True)
class ConflictZone:
    """Exact 2D swept-OBB geometric conflict zone between two junction movements."""

    movement_a: str
    movement_b: str
    conflict_type: ConflictType
    s_enter_a: float
    s_exit_a: float
    s_enter_b: float
    s_exit_b: float
    conflict_xy: tuple[float, float]


def _sample_path_with_optional_extensions(
    path: PolylinePath,
    *,
    from_path: PolylinePath | None,
    to_path: PolylinePath | None,
    pre_ext_m: float,
    post_ext_m: float,
    sample_ds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(s_rel, x, y, yaw)` along `[pre_ext, path, post_ext]` relative to `path` start `s=0`."""
    ds = max(0.05, float(sample_ds))
    s_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    yaw_parts: list[np.ndarray] = []

    if pre_ext_m > 1e-6:
        if from_path is not None and from_path.total_length > 1e-3:
            pre_len = min(pre_ext_m, from_path.total_length)
            n_pre = max(2, int(math.ceil(pre_len / ds)))
            s_l = np.linspace(from_path.total_length - pre_len, from_path.total_length, n_pre + 1)[:-1]
            xl, yl, yawl, _ = from_path.eval(s_l)
            assert isinstance(xl, np.ndarray) and isinstance(yl, np.ndarray) and isinstance(yawl, np.ndarray)
            s_parts.append(s_l - from_path.total_length)
            x_parts.append(xl)
            y_parts.append(yl)
            yaw_parts.append(yawl)
        else:
            n_pre = max(2, int(math.ceil(pre_ext_m / ds)))
            s_pre = np.linspace(-pre_ext_m, 0.0, n_pre + 1)[:-1]
            x0, y0, yaw0, _ = path.eval_scalar(0.0)
            c0, s0 = math.cos(yaw0), math.sin(yaw0)
            s_parts.append(s_pre)
            x_parts.append(x0 + s_pre * c0)
            y_parts.append(y0 + s_pre * s0)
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
            assert isinstance(xl, np.ndarray) and isinstance(yl, np.ndarray) and isinstance(yawl, np.ndarray)
            s_parts.append(path.total_length + s_l)
            x_parts.append(xl)
            y_parts.append(yl)
            yaw_parts.append(yawl)
        else:
            n_post = max(2, int(math.ceil(post_ext_m / ds)))
            s_post = np.linspace(0.0, post_ext_m, n_post + 1)[1:]
            x1, y1, yaw1, _ = path.eval_scalar(path.total_length)
            c1, s1 = math.cos(yaw1), math.sin(yaw1)
            s_parts.append(path.total_length + s_post)
            x_parts.append(x1 + s_post * c1)
            y_parts.append(y1 + s_post * s1)
            yaw_parts.append(np.full_like(s_post, yaw1))

    return (
        np.concatenate(s_parts),
        np.concatenate(x_parts),
        np.concatenate(y_parts),
        np.concatenate(yaw_parts),
    )


def _swept_obb_hit_bounds(
    sa: np.ndarray,
    xa: np.ndarray,
    ya: np.ndarray,
    yawa: np.ndarray,
    sb: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    yawb: np.ndarray,
    length_m: float,
    width_m: float,
) -> tuple[float, float, float, float, float, float] | None:
    """Exact vectorized zero-shrinkage SAT swept-OBB overlap test returning bounds + midpoint."""
    diag = math.hypot(length_m, width_m)
    dist2 = (xa[:, None] - xb[None, :]) ** 2 + (ya[:, None] - yb[None, :]) ** 2
    ia, ib = np.nonzero(dist2 <= (diag + 1e-6) ** 2)
    if ia.size == 0:
        return None

    ca = obb_corners(
        np.stack([xa[ia], ya[ia]], axis=-1),
        yawa[ia],
        np.full(ia.shape, length_m, dtype=np.float64),
        np.full(ia.shape, width_m, dtype=np.float64),
    )
    cb = obb_corners(
        np.stack([xb[ib], yb[ib]], axis=-1),
        yawb[ib],
        np.full(ib.shape, length_m, dtype=np.float64),
        np.full(ib.shape, width_m, dtype=np.float64),
    )

    cos_a, sin_a = np.cos(yawa[ia]), np.sin(yawa[ia])
    cos_b, sin_b = np.cos(yawb[ib]), np.sin(yawb[ib])
    axes = np.stack(
        [
            np.stack([cos_a, sin_a], axis=-1),
            np.stack([-sin_a, cos_a], axis=-1),
            np.stack([cos_b, sin_b], axis=-1),
            np.stack([-sin_b, cos_b], axis=-1),
        ],
        axis=1,
    )
    proj_a = np.einsum("mak,mck->mac", axes, ca)
    proj_b = np.einsum("mak,mck->mac", axes, cb)
    gap = np.maximum(proj_a.min(axis=2) - proj_b.max(axis=2), proj_b.min(axis=2) - proj_a.max(axis=2))
    hit = np.all(gap <= 0.0, axis=1)
    if not np.any(hit):
        return None

    hit_a = ia[hit]
    hit_b = ib[hit]
    return (
        float(sa[int(hit_a.min())]),
        float(sa[int(hit_a.max())]),
        float(sb[int(hit_b.min())]),
        float(sb[int(hit_b.max())]),
        0.5 * (float(np.mean(xa[hit_a])) + float(np.mean(xb[hit_b]))),
        0.5 * (float(np.mean(ya[hit_a])) + float(np.mean(yb[hit_b]))),
    )


def compute_movement_conflict_zone(
    movement_a_id: str,
    path_a: PolylinePath,
    movement_b_id: str,
    path_b: PolylinePath,
    *,
    conflict_type: ConflictType = "crossing",
    length_m: float = 4.5,
    width_m: float = 1.85,
    sample_ds: float = 0.25,
    from_path_a: PolylinePath | None = None,
    to_path_a: PolylinePath | None = None,
    from_path_b: PolylinePath | None = None,
    to_path_b: PolylinePath | None = None,
    extension_m: float | None = None,
) -> ConflictZone | None:
    """Precompute exact zero-shrinkage swept-OBB overlap intervals `[s_enter, s_exit]`.

    Evaluates unshrunk physical vehicle OBBs `(length_m, width_m)` densely along both
    movement polylines and extends by `±L/2` (`extension_m`) onto adjacent `from_path`/`to_path`
    geometry (or along endpoint tangents on short stubs / boundary-touching overlaps) so
    short OSM connector stubs (e.g. `0.2 m` stubs) and merge/diverge tails capture real
    physical front/rear bumper overlaps without creating spurious parallel-lane hits.
    """
    ext = 0.5 * float(length_m) if extension_m is None else max(0.0, float(extension_m))
    has_adjacent_geom = (
        from_path_a is not None
        or to_path_a is not None
        or from_path_b is not None
        or to_path_b is not None
    )

    if has_adjacent_geom:
        # Exact adjacent lane geometry available: sample full [-ext, total_length + ext] directly
        sa, xa, ya, yawa = _sample_path_with_optional_extensions(
            path_a, from_path=from_path_a, to_path=to_path_a, pre_ext_m=ext, post_ext_m=ext, sample_ds=sample_ds
        )
        sb, xb, yb, yawb = _sample_path_with_optional_extensions(
            path_b, from_path=from_path_b, to_path=to_path_b, pre_ext_m=ext, post_ext_m=ext, sample_ds=sample_ds
        )
        res = _swept_obb_hit_bounds(sa, xa, ya, yawa, sb, xb, yb, yawb, length_m, width_m)
    else:
        # When adjacent lanes are not passed, extend short connector stubs (< 2.0 m) directly,
        # and extend normal movements onto endpoint tangents ONLY at boundaries where a real
        # overlap already touches s=0 (diverging) or s=total_length (merging), avoiding
        # spurious tangent-extrapolation overlaps between curved parallel lanes.
        short_a = path_a.total_length < 2.0
        short_b = path_b.total_length < 2.0
        sa, xa, ya, yawa = _sample_path_with_optional_extensions(
            path_a,
            from_path=None,
            to_path=None,
            pre_ext_m=ext if short_a else 0.0,
            post_ext_m=ext if short_a else 0.0,
            sample_ds=sample_ds,
        )
        sb, xb, yb, yawb = _sample_path_with_optional_extensions(
            path_b,
            from_path=None,
            to_path=None,
            pre_ext_m=ext if short_b else 0.0,
            post_ext_m=ext if short_b else 0.0,
            sample_ds=sample_ds,
        )
        res = _swept_obb_hit_bounds(sa, xa, ya, yawa, sb, xb, yb, yawb, length_m, width_m)
        if res is not None and ext > 1e-6:
            s_en_a, s_ex_a, s_en_b, s_ex_b, _, _ = res
            pre_a = ext if (short_a or s_en_a <= sample_ds + 1e-6) else 0.0
            post_a = ext if (short_a or s_ex_a >= path_a.total_length - sample_ds - 1e-6) else 0.0
            pre_b = ext if (short_b or s_en_b <= sample_ds + 1e-6) else 0.0
            post_b = ext if (short_b or s_ex_b >= path_b.total_length - sample_ds - 1e-6) else 0.0
            if (pre_a > 0.0 and not short_a) or (post_a > 0.0 and not short_a) or (pre_b > 0.0 and not short_b) or (post_b > 0.0 and not short_b):
                sa, xa, ya, yawa = _sample_path_with_optional_extensions(
                    path_a, from_path=None, to_path=None, pre_ext_m=pre_a, post_ext_m=post_a, sample_ds=sample_ds
                )
                sb, xb, yb, yawb = _sample_path_with_optional_extensions(
                    path_b, from_path=None, to_path=None, pre_ext_m=pre_b, post_ext_m=post_b, sample_ds=sample_ds
                )
                res = _swept_obb_hit_bounds(sa, xa, ya, yawa, sb, xb, yb, yawb, length_m, width_m)

    if res is None:
        return None
    s_enter_a, s_exit_a, s_enter_b, s_exit_b, mid_x, mid_y = res
    return ConflictZone(
        movement_a=movement_a_id,
        movement_b=movement_b_id,
        conflict_type=conflict_type,
        s_enter_a=s_enter_a,
        s_exit_a=s_exit_a,
        s_enter_b=s_enter_b,
        s_exit_b=s_exit_b,
        conflict_xy=(mid_x, mid_y),
    )


__all__ = [
    "ConflictType",
    "ConflictZone",
    "GRAVITY_MPS2",
    "PolylinePath",
    "check_all_pairs_obb",
    "compute_movement_conflict_zone",
    "compute_polyline_vcap_profile",
    "continuous_substep_obb_min_distance",
    "cubic_bezier_polyline",
    "jerk_stopping_distance",
    "obb_corners",
    "obb_signed_distance",
    "wrap_angle",
]
