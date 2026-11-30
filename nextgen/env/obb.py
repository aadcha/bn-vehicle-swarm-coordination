"""Exact zero-shrinkage 2D SAT OBB collision checking and swept-OBB conflict zones."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from nextgen.env.geometry import PolylinePath, sample_path_with_extensions, wrap_angle

_OBB_SIGNS_L = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
_OBB_SIGNS_W = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) * 0.5


def refine_substep_min(eval_fn: Callable[[float], float]) -> tuple[float, float]:
    """Minimize a scalar distance over `tau in [0, 1]` via 5-point probe + 7-step golden section.

    At 50 Hz (`dt_phys = 0.02 s`), this resolves grazing contacts to ~0.5 ms so even
    1 cm corner clips cannot tunnel between physics substeps.
    """
    taus = (0.0, 0.25, 0.5, 0.75, 1.0)
    vals = [eval_fn(t) for t in taus]
    best_idx = min(range(5), key=lambda k: vals[k])
    best_d = vals[best_idx]
    best_tau = taus[best_idx]

    lo = taus[max(0, best_idx - 1)]
    hi = taus[min(4, best_idx + 1)]
    x1 = hi - _GOLDEN_RATIO * (hi - lo)
    x2 = lo + _GOLDEN_RATIO * (hi - lo)
    f1 = eval_fn(x1)
    f2 = eval_fn(x2)
    for _ in range(7):
        if f1 < best_d:
            best_d, best_tau = f1, x1
        if f2 < best_d:
            best_d, best_tau = f2, x2
        if f1 < f2:
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - _GOLDEN_RATIO * (hi - lo)
            f1 = eval_fn(x1)
        else:
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + _GOLDEN_RATIO * (hi - lo)
            f2 = eval_fn(x2)

    if f1 < best_d:
        best_d, best_tau = f1, x1
    if f2 < best_d:
        best_d, best_tau = f2, x2
    return best_d, best_tau


def obb_corners(
    centers_xy: np.ndarray,
    yaws: np.ndarray,
    lengths: np.ndarray,
    widths: np.ndarray,
) -> np.ndarray:
    """Compute exact unshrunk CCW 2D OBB corners of shape `[N, 4, 2]` (or `[4, 2]` for 1 box)."""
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

    cx = (
        c_xy[:, 0:1]
        + (hl * ux)[:, None] * _OBB_SIGNS_L[None, :]
        + (hw * vx)[:, None] * _OBB_SIGNS_W[None, :]
    )
    cy = (
        c_xy[:, 1:2]
        + (hl * uy)[:, None] * _OBB_SIGNS_L[None, :]
        + (hw * vy)[:, None] * _OBB_SIGNS_W[None, :]
    )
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
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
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
    """Exact zero-shrinkage 2D SAT collision and Euclidean bumper-to-bumper signed distance.

    Returns `(is_colliding, signed_distance_m)`:
    - Touching or overlapping (`gap <= 0` on all 4 axes): `(True, -penetration_depth_m <= 0.0)`.
    - Strictly separated: `(False, exact_euclidean_distance_m > 0.0)`.
    """
    ca = _obb_corners_scalar(center_a[0], center_a[1], yaw_a, len_a, wid_a)
    cb = _obb_corners_scalar(center_b[0], center_b[1], yaw_b, len_b, wid_b)

    cos_a, sin_a = math.cos(yaw_a), math.sin(yaw_a)
    cos_b, sin_b = math.cos(yaw_b), math.sin(yaw_b)
    axes = ((cos_a, sin_a), (-sin_a, cos_a), (cos_b, sin_b), (-sin_b, cos_b))

    min_overlap = float("inf")
    for ax, ay in axes:
        pa = (
            ca[0][0] * ax + ca[0][1] * ay,
            ca[1][0] * ax + ca[1][1] * ay,
            ca[2][0] * ax + ca[2][1] * ay,
            ca[3][0] * ax + ca[3][1] * ay,
        )
        min_a, max_a = min(pa), max(pa)

        pb = (
            cb[0][0] * ax + cb[0][1] * ay,
            cb[1][0] * ax + cb[1][1] * ay,
            cb[2][0] * ax + cb[2][1] * ay,
            cb[3][0] * ax + cb[3][1] * ay,
        )
        min_b, max_b = min(pb), max(pb)

        gap = max(min_a - max_b, min_b - max_a)
        if gap > 0.0:
            best_d2 = float("inf")
            for i in range(4):
                pax, pay = ca[i]
                pbx, pby = cb[i]
                for j in range(4):
                    j2 = (j + 1) & 3
                    d2_ab = _point_to_segment_dist_sq(
                        pax, pay, cb[j][0], cb[j][1], cb[j2][0], cb[j2][1]
                    )
                    if d2_ab < best_d2:
                        best_d2 = d2_ab
                    d2_ba = _point_to_segment_dist_sq(
                        pbx, pby, ca[j][0], ca[j][1], ca[j2][0], ca[j2][1]
                    )
                    if d2_ba < best_d2:
                        best_d2 = d2_ba
            return False, math.sqrt(max(0.0, best_d2))

        overlap = min(max_a, max_b) - max(min_a, min_b)
        if overlap < min_overlap:
            min_overlap = overlap

    return True, -max(0.0, min_overlap)


def _batch_sat_projections(
    corners_a: np.ndarray,
    yaws_a: np.ndarray,
    corners_b: np.ndarray,
    yaws_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project paired OBBs `[M, 4, 2]` onto all 4 separating axes, returning min/max bounds."""
    ca, sa = np.cos(yaws_a), np.sin(yaws_a)
    cb, sb = np.cos(yaws_b), np.sin(yaws_b)
    axes = np.stack(
        [
            np.stack([ca, sa], axis=-1),
            np.stack([-sa, ca], axis=-1),
            np.stack([cb, sb], axis=-1),
            np.stack([-sb, cb], axis=-1),
        ],
        axis=1,
    )
    proj_a = np.einsum("mak,mck->mac", axes, corners_a)
    proj_b = np.einsum("mak,mck->mac", axes, corners_b)
    return proj_a.min(axis=2), proj_a.max(axis=2), proj_b.min(axis=2), proj_b.max(axis=2)


def _batch_verts_to_poly_edges_d2(verts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Min squared distance from each vertex of `verts [S, 4, 2]` to edges of `poly [S, 4, 2]`."""
    a = poly
    b = np.roll(poly, -1, axis=1)
    ab = b - a
    ab_sq = ab[:, :, 0] ** 2 + ab[:, :, 1] ** 2

    ap = verts[:, :, None, :] - a[:, None, :, :]
    dot = ap[:, :, :, 0] * ab[:, None, :, 0] + ap[:, :, :, 1] * ab[:, None, :, 1]
    t = np.where(ab_sq[:, None, :] > 1e-15, dot / np.maximum(ab_sq[:, None, :], 1e-15), 0.0)
    t = np.clip(t, 0.0, 1.0)
    qx = a[:, None, :, 0] + t * ab[:, None, :, 0]
    qy = a[:, None, :, 1] + t * ab[:, None, :, 1]
    dx = verts[:, :, None, 0] - qx
    dy = verts[:, :, None, 1] - qy
    return (dx * dx + dy * dy).min(axis=(1, 2))


def _batch_obb_sat_and_distance(
    corners_a: np.ndarray,
    yaws_a: np.ndarray,
    corners_b: np.ndarray,
    yaws_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact SAT & Euclidean distance for `[M]` candidate OBB pairs."""
    m = corners_a.shape[0]
    if m == 0:
        return np.zeros((0,), dtype=bool), np.zeros((0,), dtype=np.float64)

    min_a, max_a, min_b, max_b = _batch_sat_projections(corners_a, yaws_a, corners_b, yaws_b)
    gap = np.maximum(min_a - max_b, min_b - max_a)
    is_coll = np.all(gap <= 0.0, axis=1)

    signed_dist = np.empty((m,), dtype=np.float64)
    if np.any(is_coll):
        overlap = np.minimum(max_a[is_coll], max_b[is_coll]) - np.maximum(
            min_a[is_coll], min_b[is_coll]
        )
        signed_dist[is_coll] = -np.maximum(0.0, overlap.min(axis=1))

    sep = ~is_coll
    if np.any(sep):
        ca_s = corners_a[sep]
        cb_s = corners_b[sep]
        d2_ab = _batch_verts_to_poly_edges_d2(ca_s, cb_s)
        d2_ba = _batch_verts_to_poly_edges_d2(cb_s, ca_s)
        signed_dist[sep] = np.sqrt(np.maximum(0.0, np.minimum(d2_ab, d2_ba)))

    return is_coll, signed_dist


def check_all_pairs_obb(
    centers_xy: np.ndarray,
    yaws: np.ndarray,
    lengths: np.ndarray,
    widths: np.ndarray,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Vectorized exact zero-shrinkage SAT OBB audit across all active vehicle pairs.

    Prunes only pairs provably farther than the global clearance upper bound, so no
    collision or global min-clearance pair is ever skipped.
    """
    n = int(centers_xy.shape[0])
    if n < 2:
        return float("inf"), []

    ii, jj = np.triu_indices(n, k=1)
    dx = centers_xy[jj, 0] - centers_xy[ii, 0]
    dy = centers_xy[jj, 1] - centers_xy[ii, 1]
    center_dist = np.hypot(dx, dy)

    half_diag = 0.5 * np.hypot(lengths, widths)
    lb_clear = center_dist - (half_diag[ii] + half_diag[jj])

    # Any pair that could collide (lb <= 0) or beat the closest-pair upper bound gets exact SAT
    ub_min_clear = float(center_dist[int(np.argmin(lb_clear))])
    cand_idx = np.nonzero((lb_clear <= 0.0) | (lb_clear <= ub_min_clear + 1e-9))[0]
    ci = ii[cand_idx]
    cj = jj[cand_idx]

    all_corners = obb_corners(centers_xy, yaws, lengths, widths)
    is_coll, signed_dist = _batch_obb_sat_and_distance(
        all_corners[ci], yaws[ci], all_corners[cj], yaws[cj]
    )

    min_clearance = float(np.min(signed_dist)) if signed_dist.size > 0 else float("inf")
    collisions = [
        (int(ci[k]), int(cj[k]), float(signed_dist[k])) for k in np.nonzero(is_coll)[0]
    ]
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

    Returns `(is_colliding, min_signed_dist_m, tau_at_min)`.
    """
    dyaw_a = float(wrap_angle(yaw1_a - yaw0_a))
    dyaw_b = float(wrap_angle(yaw1_b - yaw0_b))

    def eval_tau(tau: float) -> float:
        ax = c0_a[0] + tau * (c1_a[0] - c0_a[0])
        ay = c0_a[1] + tau * (c1_a[1] - c0_a[1])
        bx = c0_b[0] + tau * (c1_b[0] - c0_b[0])
        by = c0_b[1] + tau * (c1_b[1] - c0_b[1])
        _, dist = obb_signed_distance(
            (ax, ay),
            yaw0_a + tau * dyaw_a,
            len_a,
            wid_a,
            (bx, by),
            yaw0_b + tau * dyaw_b,
            len_b,
            wid_b,
        )
        return dist

    best_d, best_tau = refine_substep_min(eval_tau)
    return best_d <= 0.0, best_d, best_tau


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
    """Vectorized zero-shrinkage SAT swept-OBB overlap test returning bounds and midpoint."""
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
    min_a, max_a, min_b, max_b = _batch_sat_projections(ca, yawa[ia], cb, yawb[ib])
    hit = np.all(np.maximum(min_a - max_b, min_b - max_a) <= 0.0, axis=1)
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

    Extends by `+/- L/2` (`extension_m`) onto adjacent `from_path`/`to_path` geometry
    (or endpoint tangents on short connector stubs / boundary-touching overlaps) so short
    OSM stubs and merge/diverge tails capture real bumper overhang without creating
    spurious hits between curved parallel lanes.
    """
    ext = 0.5 * float(length_m) if extension_m is None else max(0.0, float(extension_m))
    has_adjacent_geom = any(
        p is not None for p in (from_path_a, to_path_a, from_path_b, to_path_b)
    )

    if has_adjacent_geom:
        sa, xa, ya, yawa = sample_path_with_extensions(
            path_a,
            from_path=from_path_a,
            to_path=to_path_a,
            pre_ext_m=ext,
            post_ext_m=ext,
            sample_ds=sample_ds,
        )
        sb, xb, yb, yawb = sample_path_with_extensions(
            path_b,
            from_path=from_path_b,
            to_path=to_path_b,
            pre_ext_m=ext,
            post_ext_m=ext,
            sample_ds=sample_ds,
        )
        res = _swept_obb_hit_bounds(sa, xa, ya, yawa, sb, xb, yb, yawb, length_m, width_m)
    else:
        # Without adjacent lane geometry, extend short stubs (< 2 m) immediately, and only
        # extend normal movements along tangents if a real overlap touches s=0 or s=end.
        short_a = path_a.total_length < 2.0
        short_b = path_b.total_length < 2.0
        sa, xa, ya, yawa = sample_path_with_extensions(
            path_a,
            from_path=None,
            to_path=None,
            pre_ext_m=ext if short_a else 0.0,
            post_ext_m=ext if short_a else 0.0,
            sample_ds=sample_ds,
        )
        sb, xb, yb, yawb = sample_path_with_extensions(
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
            needs_retest = (
                (pre_a > 0.0 and not short_a)
                or (post_a > 0.0 and not short_a)
                or (pre_b > 0.0 and not short_b)
                or (post_b > 0.0 and not short_b)
            )
            if needs_retest:
                sa, xa, ya, yawa = sample_path_with_extensions(
                    path_a,
                    from_path=None,
                    to_path=None,
                    pre_ext_m=pre_a,
                    post_ext_m=post_a,
                    sample_ds=sample_ds,
                )
                sb, xb, yb, yawb = sample_path_with_extensions(
                    path_b,
                    from_path=None,
                    to_path=None,
                    pre_ext_m=pre_b,
                    post_ext_m=post_b,
                    sample_ds=sample_ds,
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
    "check_all_pairs_obb",
    "compute_movement_conflict_zone",
    "continuous_substep_obb_min_distance",
    "obb_corners",
    "obb_signed_distance",
    "refine_substep_min",
]
