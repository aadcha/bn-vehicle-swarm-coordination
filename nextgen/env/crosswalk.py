"""Exact zero-shrinkage OBB-circle collision primitives and crosswalk-movement conflict tables."""

from __future__ import annotations

from dataclasses import dataclass
import math
import weakref

import numpy as np

from nextgen.env.geometry import sample_path_with_extensions, wrap_angle
from nextgen.env.network import Crosswalk, Movement, RoadNetwork
from nextgen.env.obb import refine_substep_min

DEFAULT_PED_RADIUS_M: float = 0.35
DEFAULT_CROSSWALK_LAT_BAND_M: float = 0.45


def obb_circle_signed_distance(
    veh_x: float,
    veh_y: float,
    veh_yaw: float,
    L: float,
    W: float,
    ped_x: float,
    ped_y: float,
    ped_radius: float = DEFAULT_PED_RADIUS_M,
) -> float:
    """Exact zero-shrinkage 2D OBB-to-circle signed distance in meters.

    Returns `<= 0.0` on contact/overlap (`-penetration_depth_m`) and `> 0.0` for
    strict Euclidean clearance between the vehicle body and pedestrian circle.
    """
    dx = float(ped_x) - float(veh_x)
    dy = float(ped_y) - float(veh_y)
    c = math.cos(float(veh_yaw))
    s = math.sin(float(veh_yaw))
    lx = dx * c + dy * s
    ly = -dx * s + dy * c

    qx = abs(lx) - 0.5 * float(L)
    qy = abs(ly) - 0.5 * float(W)

    out_x = qx if qx > 0.0 else 0.0
    out_y = qy if qy > 0.0 else 0.0
    outside_d = math.hypot(out_x, out_y)
    max_q = qx if qx >= qy else qy
    inside_d = max_q if max_q < 0.0 else 0.0
    return (outside_d + inside_d) - float(ped_radius)


def check_all_veh_ped_obb_circle(
    veh_xy: np.ndarray,
    veh_yaws: np.ndarray,
    veh_lengths: np.ndarray,
    veh_widths: np.ndarray,
    ped_xy: np.ndarray,
    ped_radii: np.ndarray,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Vectorized zero-shrinkage OBB-to-circle audit across all active `(veh, ped)` pairs."""
    n_v = int(veh_xy.shape[0])
    n_p = int(ped_xy.shape[0])
    if n_v == 0 or n_p == 0:
        return float("inf"), []

    dx = ped_xy[None, :, 0] - veh_xy[:, None, 0]
    dy = ped_xy[None, :, 1] - veh_xy[:, None, 1]
    c = np.cos(veh_yaws)[:, None]
    s = np.sin(veh_yaws)[:, None]

    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    qx = np.abs(lx) - 0.5 * veh_lengths[:, None]
    qy = np.abs(ly) - 0.5 * veh_widths[:, None]

    outside_d = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside_d = np.minimum(np.maximum(qx, qy), 0.0)
    sd = (outside_d + inside_d) - ped_radii[None, :]

    min_clear = float(np.min(sd))
    vi_arr, pi_arr = np.nonzero(sd <= 0.0)
    collisions = [
        (int(vi_arr[k]), int(pi_arr[k]), float(sd[int(vi_arr[k]), int(pi_arr[k])]))
        for k in range(int(vi_arr.shape[0]))
    ]
    return min_clear, collisions


def continuous_substep_obb_circle_min_distance(
    v0_xy: tuple[float, float],
    v0_yaw: float,
    v1_xy: tuple[float, float],
    v1_yaw: float,
    L: float,
    W: float,
    p0_xy: tuple[float, float],
    p1_xy: tuple[float, float],
    ped_radius: float = DEFAULT_PED_RADIUS_M,
) -> tuple[bool, float, float]:
    """Find continuous minimum exact OBB-circle signed distance over `tau in [0, 1]`.

    Returns `(is_colliding, min_signed_dist_m, tau_at_min)`.
    """
    dyaw = float(wrap_angle(v1_yaw - v0_yaw))

    def eval_tau(tau: float) -> float:
        vx = v0_xy[0] + tau * (v1_xy[0] - v0_xy[0])
        vy = v0_xy[1] + tau * (v1_xy[1] - v0_xy[1])
        px = p0_xy[0] + tau * (p1_xy[0] - p0_xy[0])
        py = p0_xy[1] + tau * (p1_xy[1] - p0_xy[1])
        return obb_circle_signed_distance(vx, vy, v0_yaw + tau * dyaw, L, W, px, py, ped_radius)

    best_d, best_tau = refine_substep_min(eval_tau)
    return best_d <= 0.0, best_d, best_tau


@dataclass(frozen=True)
class CrosswalkConflict:
    """Exact 2D swept-OBB vs crosswalk-capsule conflict interval for one `(movement, crosswalk)`.

    `s_enter_veh` / `s_exit_veh` are signed arc-lengths relative to `movement.path` start `s = 0`:
    negative `s_enter_veh` captures front-bumper overhang onto an approach crosswalk, and
    `s_exit_veh > movement.length_m` captures rear-bumper clearance across an exit crosswalk.
    """

    movement_id: str
    junction_id: str
    crosswalk_id: str
    s_enter_veh: float
    s_exit_veh: float
    u_enter_ped: float
    u_exit_ped: float
    crosswalk_len: float
    is_exit_crosswalk: bool
    conflict_xy: tuple[float, float]


def crosswalk_geometry(cw: Crosswalk) -> tuple[float, float, float, float, float, float, float]:
    """Return `(x0, y0, tx, ty, nx, ny, length_m)` for a `Crosswalk`."""
    x0, y0 = float(cw.start_xy[0]), float(cw.start_xy[1])
    x1, y1 = float(cw.end_xy[0]), float(cw.end_xy[1])
    dx = x1 - x0
    dy = y1 - y0
    cw_len = math.hypot(dx, dy)
    if cw_len <= 1e-6:
        return x0, y0, 1.0, 0.0, 0.0, 1.0, 0.0
    tx, ty = dx / cw_len, dy / cw_len
    return x0, y0, tx, ty, -ty, tx, cw_len


def _sample_extended_movement_poses(
    network: RoadNetwork,
    mov: Movement,
    *,
    ext_m: float = 8.0,
    sample_ds: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(s_rel, x, y, yaw)` along `[tail of from_lane, mov.path, head of to_lane]`."""
    from_lane = network.lanes.get(mov.from_lane_id)
    to_lane = network.lanes.get(mov.to_lane_id)
    has_from = from_lane is not None and from_lane.length_m > 1e-3
    has_to = to_lane is not None and to_lane.length_m > 1e-3
    return sample_path_with_extensions(
        mov.path,
        from_path=from_lane.path if has_from else None,
        to_path=to_lane.path if has_to else None,
        pre_ext_m=float(ext_m) if has_from else 0.0,
        post_ext_m=float(ext_m) if has_to else 0.0,
        sample_ds=sample_ds,
    )


def compute_crosswalk_movement_conflict(
    network: RoadNetwork,
    mov: Movement,
    cw: Crosswalk,
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    ped_radius_m: float = DEFAULT_PED_RADIUS_M,
    lat_band_half_m: float = DEFAULT_CROSSWALK_LAT_BAND_M,
    sample_ds: float = 0.20,
    sample_du: float = 0.15,
    _cached_mov_samples: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> CrosswalkConflict | None:
    """Precompute exact swept-OBB vs crosswalk-capsule conflict intervals (or `None` if disjoint)."""
    x0, y0, tx, ty, nx, ny, cw_len = crosswalk_geometry(cw)
    if cw_len <= 1e-3:
        return None

    if _cached_mov_samples is not None:
        s_veh, vx, vy, vyaw = _cached_mov_samples
    else:
        s_veh, vx, vy, vyaw = _sample_extended_movement_poses(network, mov, sample_ds=sample_ds)

    lat_eff = min(max(0.0, float(lat_band_half_m)), 0.28 * max(0.0, float(cw.width_m)))
    half_diag = 0.5 * math.hypot(vehicle_length_m, vehicle_width_m)

    mx = x0 + 0.5 * cw_len * tx
    my = y0 + 0.5 * cw_len * ty
    broad_r = 0.5 * cw_len + half_diag + float(ped_radius_m) + lat_eff + 0.5
    keep_v = np.nonzero((vx - mx) ** 2 + (vy - my) ** 2 <= broad_r * broad_r)[0]
    if keep_v.size == 0:
        return None

    sv_sub = s_veh[keep_v]
    vx_sub = vx[keep_v]
    vy_sub = vy[keep_v]
    vyaw_sub = vyaw[keep_v]

    n_u = max(4, int(math.ceil(cw_len / max(0.05, float(sample_du)))) + 1)
    u_grid = np.linspace(0.0, cw_len, n_u, dtype=np.float64)
    lat_offsets = (0.0,) if lat_eff <= 1e-6 else (-lat_eff, 0.0, lat_eff)

    c_v = np.cos(vyaw_sub)[:, None]
    s_v = np.sin(vyaw_sub)[:, None]
    hl = 0.5 * float(vehicle_length_m)
    hw = 0.5 * float(vehicle_width_m)
    r_p = float(ped_radius_m)

    hit_v_mask = np.zeros((sv_sub.shape[0],), dtype=bool)
    hit_u_mask = np.zeros((u_grid.shape[0],), dtype=bool)
    cx_acc = 0.0
    cy_acc = 0.0
    hit_count = 0

    for lat in lat_offsets:
        px = x0 + u_grid * tx + lat * nx
        py = y0 + u_grid * ty + lat * ny

        dx = px[None, :] - vx_sub[:, None]
        dy = py[None, :] - vy_sub[:, None]
        lx = dx * c_v + dy * s_v
        ly = -dx * s_v + dy * c_v
        qx = np.abs(lx) - hl
        qy = np.abs(ly) - hw
        sd = (
            np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
            + np.minimum(np.maximum(qx, qy), 0.0)
            - r_p
        )
        hit = sd <= 0.0
        if np.any(hit):
            hit_v_mask |= np.any(hit, axis=1)
            hit_u_mask |= np.any(hit, axis=0)
            _, hi_u = np.nonzero(hit)
            cx_acc += float(np.sum(px[hi_u]))
            cy_acc += float(np.sum(py[hi_u]))
            hit_count += int(hi_u.shape[0])

    if hit_count == 0:
        return None

    v_hits = np.nonzero(hit_v_mask)[0]
    u_hits = np.nonzero(hit_u_mask)[0]
    s_enter = float(sv_sub[int(v_hits.min())])
    s_exit = float(sv_sub[int(v_hits.max())])
    u_enter = float(u_grid[int(u_hits.min())])
    u_exit = float(u_grid[int(u_hits.max())])
    is_exit = 0.5 * (s_enter + s_exit) > 0.5 * float(mov.length_m)

    return CrosswalkConflict(
        movement_id=mov.movement_id,
        junction_id=mov.junction_id,
        crosswalk_id=cw.crosswalk_id,
        s_enter_veh=s_enter,
        s_exit_veh=s_exit,
        u_enter_ped=u_enter,
        u_exit_ped=u_exit,
        crosswalk_len=cw_len,
        is_exit_crosswalk=is_exit,
        conflict_xy=(cx_acc / hit_count, cy_acc / hit_count),
    )


@dataclass(frozen=True)
class CrosswalkConflictTable:
    """Precomputed exact geometric crosswalk-movement conflict lookup tables for a `RoadNetwork`."""

    crosswalks: dict[str, Crosswalk]
    by_movement: dict[str, tuple[CrosswalkConflict, ...]]
    by_crosswalk: dict[str, tuple[CrosswalkConflict, ...]]
    by_pair: dict[tuple[str, str], CrosswalkConflict]
    by_junction_crosswalks: dict[str, tuple[Crosswalk, ...]]

    def conflict_between(self, movement_id: str, crosswalk_id: str) -> CrosswalkConflict | None:
        return self.by_pair.get((movement_id, crosswalk_id))

    def conflicts_for_movement(self, movement_id: str) -> tuple[CrosswalkConflict, ...]:
        return self.by_movement.get(movement_id, ())

    def conflicts_for_crosswalk(self, crosswalk_id: str) -> tuple[CrosswalkConflict, ...]:
        return self.by_crosswalk.get(crosswalk_id, ())


_CONFLICT_TABLE_CACHE: weakref.WeakKeyDictionary[RoadNetwork, CrosswalkConflictTable] = (
    weakref.WeakKeyDictionary()
)


def build_crosswalk_conflict_table(
    network: RoadNetwork,
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    ped_radius_m: float = DEFAULT_PED_RADIUS_M,
    lat_band_half_m: float = DEFAULT_CROSSWALK_LAT_BAND_M,
    sample_ds: float = 0.20,
    sample_du: float = 0.15,
) -> CrosswalkConflictTable:
    """Precompute exact 2D swept-OBB crosswalk-movement conflicts for every junction in `network`."""
    crosswalks: dict[str, Crosswalk] = {}
    by_mov_list: dict[str, list[CrosswalkConflict]] = {}
    by_cw_list: dict[str, list[CrosswalkConflict]] = {}
    by_pair: dict[tuple[str, str], CrosswalkConflict] = {}
    by_junc_cws: dict[str, tuple[Crosswalk, ...]] = {}

    for jid, junc in network.junctions.items():
        by_junc_cws[jid] = tuple(junc.crosswalks)
        if not junc.crosswalks:
            continue
        for cw in junc.crosswalks:
            crosswalks[cw.crosswalk_id] = cw
            by_cw_list.setdefault(cw.crosswalk_id, [])

        for mid in junc.movement_ids:
            mov = network.movements.get(mid)
            if mov is None:
                continue
            mov_samples = _sample_extended_movement_poses(network, mov, sample_ds=sample_ds)
            for cw in junc.crosswalks:
                cc = compute_crosswalk_movement_conflict(
                    network,
                    mov,
                    cw,
                    vehicle_length_m=vehicle_length_m,
                    vehicle_width_m=vehicle_width_m,
                    ped_radius_m=ped_radius_m,
                    lat_band_half_m=lat_band_half_m,
                    sample_ds=sample_ds,
                    sample_du=sample_du,
                    _cached_mov_samples=mov_samples,
                )
                if cc is not None:
                    by_mov_list.setdefault(mid, []).append(cc)
                    by_cw_list.setdefault(cw.crosswalk_id, []).append(cc)
                    by_pair[(mid, cw.crosswalk_id)] = cc

    return CrosswalkConflictTable(
        crosswalks=crosswalks,
        by_movement={k: tuple(v) for k, v in by_mov_list.items()},
        by_crosswalk={k: tuple(v) for k, v in by_cw_list.items()},
        by_pair=by_pair,
        by_junction_crosswalks=by_junc_cws,
    )


def get_crosswalk_conflict_table(network: RoadNetwork) -> CrosswalkConflictTable:
    """Return cached default `CrosswalkConflictTable` for `network`."""
    cached = _CONFLICT_TABLE_CACHE.get(network)
    if cached is None:
        cached = build_crosswalk_conflict_table(network)
        _CONFLICT_TABLE_CACHE[network] = cached
    return cached


__all__ = [
    "CrosswalkConflict",
    "CrosswalkConflictTable",
    "DEFAULT_CROSSWALK_LAT_BAND_M",
    "DEFAULT_PED_RADIUS_M",
    "build_crosswalk_conflict_table",
    "check_all_veh_ped_obb_circle",
    "compute_crosswalk_movement_conflict",
    "continuous_substep_obb_circle_min_distance",
    "crosswalk_geometry",
    "get_crosswalk_conflict_table",
    "obb_circle_signed_distance",
]
