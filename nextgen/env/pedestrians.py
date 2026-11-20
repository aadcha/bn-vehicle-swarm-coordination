"""Realistic crosswalk pedestrian demand, 50 Hz kinematics, exact OBB-circle collision auditing,
and swept-OBB crosswalk-movement geometric conflict precomputation (Stage 6 / Phase 2).

Pure NumPy + Python stdlib; zero legacy swarm imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal
import weakref

import numpy as np

from nextgen.env.geometry import wrap_angle
from nextgen.env.network import Crosswalk, Junction, Movement, RoadNetwork, SignalPlan

# =============================================================================
# Constants & Types
# =============================================================================

DEFAULT_PED_RADIUS_M: float = 0.35
DEFAULT_PED_CURB_APPROACH_S: float = 1.5
DEFAULT_PED_CURB_WAIT_S: float = 0.5
DEFAULT_PED_SPEED_MIN_MPS: float = 1.2
DEFAULT_PED_SPEED_MAX_MPS: float = 1.6
DEFAULT_PED_SPEED_MEAN_MPS: float = 1.4
DEFAULT_PED_SPEED_STD_MPS: float = 0.12
DEFAULT_PED_FDW_SPEED_MPS: float = 1.2
DEFAULT_CROSSWALK_LAT_BAND_M: float = 0.45

PedMode = Literal["lightless_curb_assertive", "signalized_walk"]
VALID_PED_MODES: tuple[str, ...] = ("lightless_curb_assertive", "signalized_walk")
PedStateName = Literal["approaching_curb", "waiting_curb", "crossing"]


# =============================================================================
# Exact Zero-Shrinkage 2D OBB-to-Circle Signed Distance & Continuous Substep Audit (I-P1)
# =============================================================================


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

    Transforms pedestrian center `(ped_x, ped_y)` into vehicle local frame
    `(veh_x, veh_y, veh_yaw)` and computes the exact signed Euclidean distance
    from the circle of radius `ped_radius` (zero shrinkage) to the unshrunk
    rectangle `[-L/2, +L/2] x [-W/2, +W/2]`.

    Returns:
      - `<= 0.0`: touching (`0.0`) or overlapping (`-penetration_depth_m < 0.0`) -> COLLISION.
      - `> 0.0`: exact Euclidean clearance in meters between vehicle body and pedestrian body.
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
    """Vectorized exact zero-shrinkage OBB-to-circle audit across ALL active `(veh, ped)` pairs.

    Returns `(min_ped_clearance_m, collisions)` where each collision entry is
    `(veh_idx, ped_idx, signed_dist_m)` with `signed_dist_m <= 0.0`.
    """
    n_v = int(veh_xy.shape[0])
    n_p = int(ped_xy.shape[0])
    if n_v == 0 or n_p == 0:
        return float("inf"), []

    # [N_v, N_p] displacements in world frame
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
    collisions: list[tuple[int, int, float]] = []
    vi_arr, pi_arr = np.nonzero(sd <= 0.0)
    for k in range(int(vi_arr.shape[0])):
        vi = int(vi_arr[k])
        pi = int(pi_arr[k])
        collisions.append((vi, pi, float(sd[vi, pi])))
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

    Probes 5 points across `[0, 1]` and runs 7-step golden-section refinement (~0.5 ms
    temporal resolution at 50 Hz) so 1 cm vehicle-pedestrian grazes cannot tunnel
    between physics substeps (I-P1).

    Returns `(is_colliding, min_signed_dist_m, tau_at_min)`.
    """
    dyaw = float(wrap_angle(v1_yaw - v0_yaw))

    def eval_tau(tau: float) -> float:
        vx = v0_xy[0] + tau * (v1_xy[0] - v0_xy[0])
        vy = v0_xy[1] + tau * (v1_xy[1] - v0_xy[1])
        vyaw = v0_yaw + tau * dyaw
        px = p0_xy[0] + tau * (p1_xy[0] - p0_xy[0])
        py = p0_xy[1] + tau * (p1_xy[1] - p0_xy[1])
        return obb_circle_signed_distance(vx, vy, vyaw, L, W, px, py, ped_radius)

    taus = (0.0, 0.25, 0.5, 0.75, 1.0)
    vals = [eval_tau(t) for t in taus]
    best_idx = min(range(5), key=lambda k: vals[k])
    best_d = vals[best_idx]
    best_tau = taus[best_idx]

    lo = taus[max(0, best_idx - 1)]
    hi = taus[min(4, best_idx + 1)]
    gr = (math.sqrt(5.0) - 1.0) * 0.5
    x1 = hi - gr * (hi - lo)
    x2 = lo + gr * (hi - lo)
    f1 = eval_tau(x1)
    f2 = eval_tau(x2)
    for _ in range(7):
        if f1 < best_d:
            best_d, best_tau = f1, x1
        if f2 < best_d:
            best_d, best_tau = f2, x2
        if f1 < f2:
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = eval_tau(x1)
        else:
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = eval_tau(x2)

    if f1 < best_d:
        best_d, best_tau = f1, x1
    if f2 < best_d:
        best_d, best_tau = f2, x2
    return best_d <= 0.0, best_d, best_tau


# =============================================================================
# Exact Crosswalk-Movement Geometric Conflict Precomputation
# =============================================================================


@dataclass(frozen=True)
class CrosswalkConflict:
    """Exact 2D swept-OBB vs crosswalk-capsule conflict interval for one `(movement, crosswalk)` pair.

    - `s_enter_veh`, `s_exit_veh`: signed arc-length bounds relative to `movement.path` start `s = 0.0`
      (the approach stop-line). Negative `s_enter_veh` captures vehicle front-bumper overhang onto an
      approach crosswalk prior to reaching `s = 0.0`; `s_exit_veh > movement.length_m` captures
      rear-bumper clearance across an exit crosswalk onto the outgoing lane.
    - `u_enter_ped`, `u_exit_ped`: exact canonical arc-length bounds along `crosswalk.start_xy -> end_xy`
      in `[0.0, crosswalk_len]` where a pedestrian circle overlaps the vehicle's swept OBB.
    - `is_exit_crosswalk`: True if the conflict lies on the downstream/exit half of the movement
      (critical for upstream anticipation so turning vehicles do not stall mid-intersection).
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


def _crosswalk_geometry(cw: Crosswalk) -> tuple[float, float, float, float, float, float, float]:
    """Return `(x0, y0, tx, ty, nx, ny, length_m)` for a `Crosswalk`."""
    x0, y0 = float(cw.start_xy[0]), float(cw.start_xy[1])
    x1, y1 = float(cw.end_xy[0]), float(cw.end_xy[1])
    dx = x1 - x0
    dy = y1 - y0
    cw_len = math.hypot(dx, dy)
    if cw_len <= 1e-6:
        return x0, y0, 1.0, 0.0, 0.0, 1.0, 0.0
    tx, ty = dx / cw_len, dy / cw_len
    nx, ny = -ty, tx
    return x0, y0, tx, ty, nx, ny, cw_len


def _sample_extended_movement_poses(
    network: RoadNetwork,
    mov: Movement,
    *,
    ext_m: float = 8.0,
    sample_ds: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(s_rel, x, y, yaw)` along `[tail of from_lane, mov.path, head of to_lane]`."""
    ds = max(0.05, float(sample_ds))
    s_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    yaw_parts: list[np.ndarray] = []

    from_lane = network.lanes.get(mov.from_lane_id)
    if from_lane is not None and from_lane.length_m > 1e-3:
        pre_len = min(float(ext_m), from_lane.length_m)
        n_pre = max(2, int(math.ceil(pre_len / ds)))
        s_lane = np.linspace(from_lane.length_m - pre_len, from_lane.length_m, n_pre + 1)[:-1]
        x_l, y_l, yaw_l, _ = from_lane.path.eval(s_lane)
        assert isinstance(x_l, np.ndarray) and isinstance(y_l, np.ndarray) and isinstance(yaw_l, np.ndarray)
        s_parts.append(s_lane - from_lane.length_m)  # negative s_rel
        x_parts.append(x_l)
        y_parts.append(y_l)
        yaw_parts.append(yaw_l)

    n_mov = max(4, int(math.ceil(mov.length_m / ds)) + 1)
    s_m = np.linspace(0.0, mov.length_m, n_mov, dtype=np.float64)
    x_m, y_m, yaw_m, _ = mov.path.eval(s_m)
    assert isinstance(x_m, np.ndarray) and isinstance(y_m, np.ndarray) and isinstance(yaw_m, np.ndarray)
    s_parts.append(s_m)
    x_parts.append(x_m)
    y_parts.append(y_m)
    yaw_parts.append(yaw_m)

    to_lane = network.lanes.get(mov.to_lane_id)
    if to_lane is not None and to_lane.length_m > 1e-3:
        post_len = min(float(ext_m), to_lane.length_m)
        n_post = max(2, int(math.ceil(post_len / ds)))
        s_lane = np.linspace(0.0, post_len, n_post + 1)[1:]
        x_l, y_l, yaw_l, _ = to_lane.path.eval(s_lane)
        assert isinstance(x_l, np.ndarray) and isinstance(y_l, np.ndarray) and isinstance(yaw_l, np.ndarray)
        s_parts.append(mov.length_m + s_lane)
        x_parts.append(x_l)
        y_parts.append(y_l)
        yaw_parts.append(yaw_l)

    return (
        np.concatenate(s_parts),
        np.concatenate(x_parts),
        np.concatenate(y_parts),
        np.concatenate(yaw_parts),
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
    """Precompute exact 2D swept-OBB vs crosswalk-capsule conflict intervals.

    Evaluates unshrunk vehicle OBBs `(vehicle_length_m, vehicle_width_m)` along the extended
    movement trajectory against pedestrian circles (`ped_radius_m`) across the crosswalk span
    `u in [0, cw_len]` and perpendicular platoon lateral band `[-lat_eff, +lat_eff]`.
    Returns `None` if geometrically disjoint.
    """
    x0, y0, tx, ty, nx, ny, cw_len = _crosswalk_geometry(cw)
    if cw_len <= 1e-3:
        return None

    if _cached_mov_samples is not None:
        s_veh, vx, vy, vyaw = _cached_mov_samples
    else:
        s_veh, vx, vy, vyaw = _sample_extended_movement_poses(network, mov, sample_ds=sample_ds)

    lat_eff = min(max(0.0, float(lat_band_half_m)), 0.28 * max(0.0, float(cw.width_m)))
    half_diag = 0.5 * math.hypot(vehicle_length_m, vehicle_width_m)

    # Broad-phase bounding check against crosswalk midpoint
    mx = x0 + 0.5 * cw_len * tx
    my = y0 + 0.5 * cw_len * ty
    broad_r = 0.5 * cw_len + half_diag + float(ped_radius_m) + lat_eff + 0.5
    dist2_mid = (vx - mx) ** 2 + (vy - my) ** 2
    keep_v = np.nonzero(dist2_mid <= broad_r * broad_r)[0]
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
        sd = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_p
        hit = sd <= 0.0
        if np.any(hit):
            hv = np.any(hit, axis=1)
            hu = np.any(hit, axis=0)
            hit_v_mask |= hv
            hit_u_mask |= hu
            hi_v, hi_u = np.nonzero(hit)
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
    mid_s = 0.5 * (s_enter + s_exit)
    is_exit = mid_s > 0.5 * float(mov.length_m)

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


_CONFLICT_TABLE_CACHE: weakref.WeakKeyDictionary[RoadNetwork, CrosswalkConflictTable] = weakref.WeakKeyDictionary()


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

        # Sample each movement at this junction once and check against all crosswalks at this junction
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


# =============================================================================
# Exogenous SHA-256-Verified Pedestrian Demand Generator & Cohort
# =============================================================================


@dataclass(frozen=True)
class PedestrianSpec:
    """Immutable exogenous specification for one crosswalk pedestrian arrival."""

    ped_id: str
    t_arrive: float
    junction_id: str
    crosswalk_id: str
    direction: Literal[1, -1]
    v_walk_mps: float = DEFAULT_PED_SPEED_MEAN_MPS
    radius_m: float = DEFAULT_PED_RADIUS_M
    curb_approach_s: float = DEFAULT_PED_CURB_APPROACH_S
    curb_wait_s: float = DEFAULT_PED_CURB_WAIT_S
    lat_offset_m: float = 0.0
    platoon_id: int = 0

    def __post_init__(self) -> None:
        if self.t_arrive < 0.0:
            raise ValueError(f"Pedestrian {self.ped_id}: t_arrive must be >= 0, got {self.t_arrive}.")
        if self.direction not in (1, -1):
            raise ValueError(f"Pedestrian {self.ped_id}: direction must be +1 or -1, got {self.direction}.")
        if self.v_walk_mps <= 0.0:
            raise ValueError(f"Pedestrian {self.ped_id}: v_walk_mps must be > 0, got {self.v_walk_mps}.")
        if self.radius_m <= 0.0:
            raise ValueError(f"Pedestrian {self.ped_id}: radius_m must be > 0, got {self.radius_m}.")
        if self.curb_approach_s < 0.0 or self.curb_wait_s < 0.0:
            raise ValueError(f"Pedestrian {self.ped_id}: curb_approach_s and curb_wait_s must be >= 0.")


def compute_ped_cohort_sha256(pedestrians: Sequence[PedestrianSpec]) -> str:
    """Compute canonical deterministic SHA-256 hash over all exogenous pedestrian specs."""
    canonical = [
        [
            p.ped_id,
            round(float(p.t_arrive), 6),
            str(p.junction_id),
            str(p.crosswalk_id),
            int(p.direction),
            round(float(p.v_walk_mps), 4),
            round(float(p.radius_m), 4),
            round(float(p.curb_approach_s), 4),
            round(float(p.curb_wait_s), 4),
            round(float(p.lat_offset_m), 4),
            int(p.platoon_id),
        ]
        for p in pedestrians
    ]
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class PedestrianCohort:
    """Pre-determined, SHA-256-verified exogenous pedestrian arrival stream."""

    network_name: str
    seed: int
    duration_s: float
    arrival_rate_per_junction_s: float
    pedestrians: tuple[PedestrianSpec, ...]
    ped_cohort_sha256: str

    def verify_integrity(self) -> bool:
        return compute_ped_cohort_sha256(self.pedestrians) == self.ped_cohort_sha256


def verify_ped_cohort_parity(cohort_a: PedestrianCohort, cohort_b: PedestrianCohort) -> bool:
    """Return True iff both pedestrian cohorts are intact and have identical SHA-256 hashes."""
    return (
        cohort_a.verify_integrity()
        and cohort_b.verify_integrity()
        and cohort_a.ped_cohort_sha256 == cohort_b.ped_cohort_sha256
    )


def _sample_truncated_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    lo: float,
    hi: float,
) -> float:
    for _ in range(16):
        val = float(rng.normal(mean, std))
        if lo <= val <= hi:
            return val
    return float(max(lo, min(hi, rng.uniform(lo, hi))))


def make_custom_pedestrian_demand(
    network: RoadNetwork,
    pedestrians: Sequence[PedestrianSpec],
    *,
    seed: int = 0,
    duration_s: float | None = None,
) -> PedestrianCohort:
    """Build a verified `PedestrianCohort` from explicit `PedestrianSpec` entries."""
    cw_by_id: dict[str, Crosswalk] = {
        cw.crosswalk_id: cw
        for j in network.junctions.values()
        for cw in j.crosswalks
    }
    ordered = tuple(sorted(pedestrians, key=lambda p: (p.t_arrive, p.ped_id)))
    for p in ordered:
        if p.junction_id not in network.junctions:
            raise ValueError(f"Pedestrian {p.ped_id}: unknown junction {p.junction_id!r}.")
        cw = cw_by_id.get(p.crosswalk_id)
        if cw is None:
            raise ValueError(f"Pedestrian {p.ped_id}: unknown crosswalk {p.crosswalk_id!r}.")
        if cw.junction_id != p.junction_id:
            raise ValueError(
                f"Pedestrian {p.ped_id}: crosswalk {p.crosswalk_id!r} belongs to {cw.junction_id!r}, "
                f"not {p.junction_id!r}."
            )
    dur = (
        float(duration_s)
        if duration_s is not None
        else max((p.t_arrive for p in ordered), default=0.0) + 1.0
    )
    n_junc = max(1, sum(1 for j in network.junctions.values() if j.crosswalks))
    rate = len(ordered) / max(dur * n_junc, 1e-6)
    return PedestrianCohort(
        network_name=network.name,
        seed=int(seed),
        duration_s=dur,
        arrival_rate_per_junction_s=rate,
        pedestrians=ordered,
        ped_cohort_sha256=compute_ped_cohort_sha256(ordered),
    )


def generate_pedestrian_demand(
    network: RoadNetwork,
    seed: int,
    duration_s: float,
    arrival_rate_per_junction_s: float = 0.12,
    *,
    ped_radius_m: float = DEFAULT_PED_RADIUS_M,
    v_walk_mean_mps: float = DEFAULT_PED_SPEED_MEAN_MPS,
    v_walk_std_mps: float = DEFAULT_PED_SPEED_STD_MPS,
    v_walk_min_mps: float = DEFAULT_PED_SPEED_MIN_MPS,
    v_walk_max_mps: float = DEFAULT_PED_SPEED_MAX_MPS,
    curb_approach_s: float = DEFAULT_PED_CURB_APPROACH_S,
    curb_wait_s: float = DEFAULT_PED_CURB_WAIT_S,
    platoon_probs: tuple[float, float, float] = (0.65, 0.25, 0.10),
    intersections_only: bool = True,
    min_crosswalk_len_m: float = 0.5,
) -> PedestrianCohort:
    """Generate deterministic SHA-256-verified individual & small-platoon (1-3) crosswalk arrivals.

    Works seamlessly across procedural urban grids (`grid1x1`, `grid2x2`, `grid2x3`, `grid3x3`)
    AND real imported SUMO crosswalk geometries (e.g. `berlin_doerpfeldstr`).
    """
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}.")
    if arrival_rate_per_junction_s < 0.0:
        raise ValueError(f"arrival_rate_per_junction_s must be >= 0, got {arrival_rate_per_junction_s}.")

    # Collect junctions with valid crosswalks
    def _valid_cws(junc: Junction) -> list[Crosswalk]:
        out: list[Crosswalk] = []
        for cw in junc.crosswalks:
            _, _, _, _, _, _, cw_len = _crosswalk_geometry(cw)
            if cw_len >= min_crosswalk_len_m:
                out.append(cw)
        return sorted(out, key=lambda c: c.crosswalk_id)

    junc_cws: list[tuple[str, list[Crosswalk]]] = []
    cand_juncs = network.intersections if intersections_only else list(network.junctions.values())
    for j in sorted(cand_juncs, key=lambda x: x.junction_id):
        cws = _valid_cws(j)
        if cws:
            junc_cws.append((j.junction_id, cws))
    if not junc_cws and intersections_only:
        for j in sorted(network.junctions.values(), key=lambda x: x.junction_id):
            cws = _valid_cws(j)
            if cws:
                junc_cws.append((j.junction_id, cws))

    if not junc_cws or arrival_rate_per_junction_s == 0.0:
        return PedestrianCohort(
            network_name=network.name,
            seed=int(seed),
            duration_s=float(duration_s),
            arrival_rate_per_junction_s=float(arrival_rate_per_junction_s),
            pedestrians=(),
            ped_cohort_sha256=compute_ped_cohort_sha256(()),
        )

    p_arr = np.asarray(platoon_probs, dtype=np.float64)
    p_arr = p_arr / max(1e-12, float(p_arr.sum()))
    sizes = np.arange(1, len(p_arr) + 1, dtype=np.int64)
    expected_platoon_size = float(np.dot(sizes, p_arr))
    platoon_rate_per_junc = float(arrival_rate_per_junction_s) / max(1e-6, expected_platoon_size)

    # Decorrelate RNG cleanly from vehicle demand RNG when callers pass the same episode seed
    rng = np.random.default_rng(int(seed) + 791_937)

    raw_specs: list[PedestrianSpec] = []
    platoon_counter = 0

    for jid, cws in junc_cws:
        t_cur = float(rng.exponential(1.0 / platoon_rate_per_junc))
        while t_cur < duration_s:
            cw = cws[int(rng.integers(0, len(cws)))]
            direction: Literal[1, -1] = 1 if int(rng.integers(0, 2)) == 0 else -1
            k_sz = int(rng.choice(sizes, p=p_arr))
            base_v = _sample_truncated_normal(rng, v_walk_mean_mps, v_walk_std_mps, v_walk_min_mps, v_walk_max_mps)
            max_lat = min(DEFAULT_CROSSWALK_LAT_BAND_M, 0.25 * max(0.0, float(cw.width_m)))

            if k_sz == 1:
                lat_vals = [float(rng.uniform(-0.5 * max_lat, 0.5 * max_lat))]
            else:
                lat_vals = np.linspace(-max_lat, max_lat, k_sz).tolist()

            for m_idx in range(k_sz):
                t_m = round(min(duration_s - 1e-4, t_cur + (0.0 if m_idx == 0 else float(rng.uniform(0.0, 0.20)))), 6)
                v_m = float(max(v_walk_min_mps, min(v_walk_max_mps, base_v + float(rng.normal(0.0, 0.04)))))
                raw_specs.append(
                    PedestrianSpec(
                        ped_id="",  # assigned canonically after global timestamp sort
                        t_arrive=t_m,
                        junction_id=jid,
                        crosswalk_id=cw.crosswalk_id,
                        direction=direction,
                        v_walk_mps=round(v_m, 4),
                        radius_m=float(ped_radius_m),
                        curb_approach_s=float(curb_approach_s),
                        curb_wait_s=float(curb_wait_s),
                        lat_offset_m=round(float(lat_vals[m_idx]), 4),
                        platoon_id=platoon_counter,
                    )
                )
            platoon_counter += 1
            t_cur += float(rng.exponential(1.0 / platoon_rate_per_junc))

    # Deterministic global ordering & canonical ID assignment
    raw_specs.sort(key=lambda p: (p.t_arrive, p.junction_id, p.crosswalk_id, p.platoon_id, p.lat_offset_m))
    ordered = tuple(
        PedestrianSpec(
            ped_id=f"ped_{idx:05d}",
            t_arrive=p.t_arrive,
            junction_id=p.junction_id,
            crosswalk_id=p.crosswalk_id,
            direction=p.direction,
            v_walk_mps=p.v_walk_mps,
            radius_m=p.radius_m,
            curb_approach_s=p.curb_approach_s,
            curb_wait_s=p.curb_wait_s,
            lat_offset_m=p.lat_offset_m,
            platoon_id=p.platoon_id,
        )
        for idx, p in enumerate(raw_specs)
    )
    return PedestrianCohort(
        network_name=network.name,
        seed=int(seed),
        duration_s=float(duration_s),
        arrival_rate_per_junction_s=float(arrival_rate_per_junction_s),
        pedestrians=ordered,
        ped_cohort_sha256=compute_ped_cohort_sha256(ordered),
    )


# =============================================================================
# Causal V2X Pedestrian State, Collision Event & Trip Record
# =============================================================================


@dataclass(frozen=True)
class PedestrianV2XState:
    """Strictly causal V2I/V2X crosswalk pedestrian observation at current simulation time `t`."""

    id: str
    x: float
    y: float
    yaw: float
    v: float
    v_walk: float
    crosswalk_id: str
    junction_id: str
    state: PedStateName
    direction: Literal[1, -1]
    u_along_crosswalk: float
    crosswalk_len: float
    radius_m: float
    lat_offset_m: float
    est_time_to_step_off_s: float
    wait_elapsed_s: float


@dataclass(frozen=True)
class PedestrianCollisionEvent:
    """Exact 50 Hz (with continuous substep refinement) unshrunk vehicle-pedestrian collision record."""

    t: float
    veh_id: str
    ped_id: str
    signed_dist_m: float
    x: float
    y: float
    crosswalk_id: str
    junction_id: str
    ped_state: str


@dataclass(frozen=True)
class PedestrianTripRecord:
    """Exact per-pedestrian wait, crossing time, and delay accounting."""

    ped_id: str
    junction_id: str
    crosswalk_id: str
    t_arrive: float
    t_curb_ready: float
    t_step_off: float
    t_finish: float
    wait_s: float
    crossing_time_s: float
    free_crossing_time_s: float
    crossing_delay_s: float


# =============================================================================
# Internal Active Pedestrian Physics & Signalized/Lightless Curb Manager
# =============================================================================


def _jerk_stopping_distance_scalar(v: float, a0: float, a_min: float, j_max: float) -> float:
    """Exact closed-form physical stopping distance under jerk limit `j_max` and braking `a_min`."""
    v_pos = max(0.0, float(v))
    if v_pos <= 1e-9:
        return 0.0
    a_m = min(-0.5, float(a_min))
    jm = max(0.5, float(j_max))
    a_init = max(a_m, float(a0))

    t_r = (a_init - a_m) / jm
    disc = max(0.0, a_init * a_init + 2.0 * jm * v_pos)
    t_zero = (a_init + math.sqrt(disc)) / jm
    if t_zero <= t_r:
        return max(0.0, v_pos * t_zero + 0.5 * a_init * t_zero * t_zero - (jm / 6.0) * (t_zero ** 3))
    v_after = max(0.0, v_pos + 0.5 * (a_init + a_m) * t_r)
    d_ramp = v_pos * t_r + (a_init / 3.0 + a_m / 6.0) * t_r * t_r
    d_const = (v_after * v_after) / (2.0 * abs(a_m))
    return max(0.0, d_ramp + d_const)


class _ActivePedestrian:
    """Mutable internal 50 Hz state for one active crosswalk pedestrian."""

    __slots__ = (
        "spec",
        "sx",
        "sy",
        "ux",
        "uy",
        "yaw",
        "cw_len",
        "approach_dist_m",
        "t_curb_ready",
        "t_earliest_step_off",
        "t_step_off",
        "state",
        "u",
        "x",
        "y",
        "v",
        "prev_x",
        "prev_y",
        "prev_t",
        "prev_active",
    )

    def __init__(
        self,
        spec: PedestrianSpec,
        sx: float,
        sy: float,
        ux: float,
        uy: float,
        cw_len: float,
        approach_dist_m: float,
        t_spawn: float,
    ) -> None:
        self.spec = spec
        self.sx = sx
        self.sy = sy
        self.ux = ux
        self.uy = uy
        self.yaw = math.atan2(uy, ux)
        self.cw_len = cw_len
        self.approach_dist_m = approach_dist_m
        self.t_curb_ready = spec.t_arrive + spec.curb_approach_s
        self.t_earliest_step_off = self.t_curb_ready + spec.curb_wait_s
        self.t_step_off: float = float("nan")

        if spec.curb_approach_s > 1e-9:
            self.state: PedStateName = "approaching_curb"
            self.u = -approach_dist_m
            self.v = approach_dist_m / spec.curb_approach_s
        else:
            self.state = "waiting_curb"
            self.u = 0.0
            self.v = 0.0

        self.x = sx + self.u * ux
        self.y = sy + self.u * uy
        self.prev_x = self.x
        self.prev_y = self.y
        self.prev_t = float(t_spawn)
        self.prev_active = False


class PedestrianManager:
    """50 Hz crosswalk pedestrian physics, curb behavior, and exact OBB-circle collision auditor."""

    def __init__(
        self,
        network: RoadNetwork,
        cohort: PedestrianCohort,
        *,
        ped_mode: PedMode = "lightless_curb_assertive",
        signal_mode: str = "none",
        dt_phys: float = 0.02,
        continuous_refinement: bool = True,
    ) -> None:
        if ped_mode not in VALID_PED_MODES:
            raise ValueError(f"Invalid ped_mode {ped_mode!r}; expected one of {VALID_PED_MODES}.")
        if not cohort.verify_integrity():
            raise ValueError("PedestrianCohort SHA-256 integrity verification failed!")

        self.network = network
        self.cohort = cohort
        self.ped_mode: PedMode = ped_mode
        self.signal_mode = str(signal_mode)
        self.dt_phys = float(dt_phys)
        self.continuous_refinement = bool(continuous_refinement)

        self.conflict_table: CrosswalkConflictTable = get_crosswalk_conflict_table(network)
        # Precompute safe sidewalk approach setback per `(crosswalk_id, direction)`
        self._safe_approach_dist: dict[tuple[str, int], float] = {}
        self._precompute_safe_curb_approaches()

        # Precompute signalized WALK schedules for `ped_mode == "signalized_walk"`
        self._signal_walk_mask: dict[str, tuple[bool, ...]] = {}
        if self.ped_mode == "signalized_walk":
            self._precompute_signal_walk_masks()

        self._pending_idx: int = 0
        self._active: dict[str, _ActivePedestrian] = {}
        self._completed: list[PedestrianTripRecord] = []
        self.collision_events: list[PedestrianCollisionEvent] = []
        self.colliding_pairs: set[tuple[str, str]] = set()
        self.min_ped_clearance_m: float = float("inf")

    def _precompute_safe_curb_approaches(self) -> None:
        """Compute static sidewalk setback distance `<= 1.5 m` that never intrudes onto any lane."""
        for junc in self.network.junctions.values():
            movs = [self.network.movements[mid] for mid in junc.movement_ids if mid in self.network.movements]
            for cw in junc.crosswalks:
                x0, y0, tx, ty, _, _, cw_len = _crosswalk_geometry(cw)
                for direction in (1, -1):
                    if direction == 1:
                        cx, cy, ux, uy = x0, y0, tx, ty
                    else:
                        cx, cy, ux, uy = x0 + cw_len * tx, y0 + cw_len * ty, -tx, -ty

                    # Test candidate setback 1.5 m backward along sidewalk; ensure it does not move closer to any movement
                    cand_d = 1.5
                    bx, by = cx - cand_d * ux, cy - cand_d * uy
                    safe = True
                    for mov in movs:
                        pts = mov.path.xy
                        d_curb_sq = float(np.min((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2))
                        d_back_sq = float(np.min((pts[:, 0] - bx) ** 2 + (pts[:, 1] - by) ** 2))
                        if d_back_sq < min(d_curb_sq, 2.25 ** 2):
                            safe = False
                            break
                    self._safe_approach_dist[(cw.crosswalk_id, direction)] = cand_d if safe else 0.0

    def _precompute_signal_walk_masks(self) -> None:
        """Identify non-conflicting WALK phases per crosswalk for `signalized_walk` mode.

        Prefers phases where ALL movements geometrically intersecting `cw` are red (`r/R/s`).
        On vehicle-only fixed plans (e.g. NEMA / split phasing without an all-red scramble phase),
        falls back to phases where all conflicting approach & straight movements on `cw` are red
        (standard concurrent municipal WALK phase with Flashing Don't-Walk clearance).
        """
        def _is_red(ch: str) -> bool:
            return ch in ("r", "R", "s")

        for junc in self.network.junctions.values():
            plan = junc.signal_plan
            if plan is None or not plan.phases:
                continue
            mov_to_idx = {mid: i for i, mid in enumerate(plan.movement_ids)}
            for cw in junc.crosswalks:
                _, _, _, _, _, _, cw_len = _crosswalk_geometry(cw)
                fdw_s = cw_len / DEFAULT_PED_FDW_SPEED_MPS
                confs = self.conflict_table.conflicts_for_crosswalk(cw.crosswalk_id)
                all_m_idxs = [mov_to_idx[c.movement_id] for c in confs if c.movement_id in mov_to_idx]
                strict_mask = tuple(
                    all(_is_red(state[idx]) for idx in all_m_idxs)
                    for _, state in plan.phases
                )
                if self._max_contiguous_window_s(plan, strict_mask) >= fdw_s + 1.0:
                    self._signal_walk_mask[cw.crosswalk_id] = strict_mask
                    continue

                # Standard concurrent WALK: all conflicting approach & straight movements are RED
                primary_idxs: list[int] = []
                for c in confs:
                    idx = mov_to_idx.get(c.movement_id)
                    if idx is None:
                        continue
                    mov = self.network.movements.get(c.movement_id)
                    if (not c.is_exit_crosswalk) or (mov is not None and mov.turn == "S"):
                        primary_idxs.append(idx)
                conc_mask = tuple(
                    all(_is_red(state[idx]) for idx in primary_idxs)
                    for _, state in plan.phases
                )
                if self._max_contiguous_window_s(plan, conc_mask) >= fdw_s + 0.5:
                    self._signal_walk_mask[cw.crosswalk_id] = conc_mask
                else:
                    # Fallback: require approach conflicts red
                    app_idxs = [
                        mov_to_idx[c.movement_id]
                        for c in confs
                        if (not c.is_exit_crosswalk) and c.movement_id in mov_to_idx
                    ]
                    self._signal_walk_mask[cw.crosswalk_id] = tuple(
                        all(_is_red(state[idx]) for idx in app_idxs)
                        for _, state in plan.phases
                    )

    @staticmethod
    def _max_contiguous_window_s(plan: SignalPlan, mask: tuple[bool, ...]) -> float:
        n = len(mask)
        if n == 0 or not any(mask):
            return 0.0
        if all(mask):
            return plan.cycle_length_s
        best = 0.0
        for start in range(n):
            if not mask[start]:
                continue
            acc = 0.0
            for k in range(n):
                idx = (start + k) % n
                if not mask[idx]:
                    break
                acc += float(plan.phases[idx][0])
            if acc > best:
                best = acc
        return best

    def _is_signalized_walk_allowed(
        self,
        ap: _ActivePedestrian,
        t: float,
        external_signals: Mapping[str, Mapping[str, str]] | None,
    ) -> bool:
        """Check whether protected WALK is active with >= `cw_len / 1.2 s` FDW clearance remaining."""
        cw_id = ap.spec.crosswalk_id
        fdw_s = ap.cw_len / DEFAULT_PED_FDW_SPEED_MPS
        junc = self.network.junctions.get(ap.spec.junction_id)

        if self.signal_mode == "external" and external_signals is not None:
            j_sig = external_signals.get(ap.spec.junction_id)
            if j_sig is not None:
                confs = self.conflict_table.conflicts_for_crosswalk(cw_id)
                for c in confs:
                    mov = self.network.movements.get(c.movement_id)
                    is_primary = (not c.is_exit_crosswalk) or (mov is not None and mov.turn == "S")
                    if is_primary and j_sig.get(c.movement_id, "G") not in ("r", "R", "s"):
                        return False
                return True

        if junc is not None and junc.signal_plan is not None and cw_id in self._signal_walk_mask:
            plan = junc.signal_plan
            mask = self._signal_walk_mask[cw_id]
            p_idx, _, rem_cur = plan.phase_at(t)
            if not mask[p_idx]:
                return False
            # Accumulate contiguous WALK/non-conflicting time remaining across wrapped phases
            rem_total = float(rem_cur)
            n_ph = len(plan.phases)
            if all(mask):
                return True
            q = (p_idx + 1) % n_ph
            steps = 0
            while steps < n_ph and mask[q]:
                rem_total += float(plan.phases[q][0])
                q = (q + 1) % n_ph
                steps += 1
            return rem_total >= fdw_s - 1e-6

        # Default municipal 60 s Walk/FDW/Don't-Walk cycle if signal_mode == "none"
        cycle_s = 60.0
        walk_window_s = max(18.0, fdw_s + 10.0)
        is_ew = abs(ap.ux) >= abs(ap.uy)
        phase_off = 0.0 if is_ew else 0.5 * cycle_s
        t_mod = (float(t) + phase_off) % cycle_s
        return (walk_window_s - t_mod) >= fdw_s

    def _is_curb_step_off_physically_safe(
        self,
        ap: _ActivePedestrian,
        active_vehicles: Mapping[str, Any],
    ) -> bool:
        """Realistic human self-preservation check against physically unstoppable approaching cars.

        Pedestrian waits at the curb ONLY if an active vehicle is:
        1. Currently physically occupying the crosswalk conflict band in front of the pedestrian, OR
        2. Already inside its exact jerk-limited emergency stopping envelope (`d_in <= d_stop_emerg`)
           AND on an unavoidable collision course with the pedestrian's crossing window `[t_ped_in, t_ped_out]`.

        Vehicles outside their emergency stopping envelope (able to yield smoothly!) do NOT hold
        the pedestrian back — preserving realistic assertive crossing and causal DBN testing (`I-D2`).
        """
        confs = self.conflict_table.conflicts_for_crosswalk(ap.spec.crosswalk_id)
        if not confs or not active_vehicles:
            return True

        conf_by_mov = {c.movement_id: c for c in confs}
        exit_lane_confs: dict[str, list[CrosswalkConflict]] = {}
        for c in confs:
            if c.is_exit_crosswalk:
                mov = self.network.movements.get(c.movement_id)
                if mov is not None:
                    exit_lane_confs.setdefault(mov.to_lane_id, []).append(c)

        v_walk = max(0.5, float(ap.spec.v_walk_mps))
        cw_len = ap.cw_len

        for av in active_vehicles.values():
            seg = av.route.segment_at(av.s)
            matched_cc: CrosswalkConflict | None = None
            d_in = float("inf")
            d_out = float("-inf")

            # Case 1: Vehicle approaching or traversing a conflicting movement at this junction
            next_mov = av.route.next_movement_segment(av.s)
            if next_mov is not None and next_mov.seg_id in conf_by_mov:
                cc = conf_by_mov[next_mov.seg_id]
                dist_to_junc = float(next_mov.s_start - av.s)
                d_in = dist_to_junc + cc.s_enter_veh
                d_out = dist_to_junc + cc.s_exit_veh
                matched_cc = cc
            elif seg.kind == "lane" and seg.seg_id in exit_lane_confs:
                # Case 2: Vehicle just exited a movement onto to_lane and rear bumper is clearing exit crosswalk
                s_local = float(av.s - seg.s_start)
                if s_local <= 6.0:
                    for cc in exit_lane_confs[seg.seg_id]:
                        mov = self.network.movements[cc.movement_id]
                        overhang_out = cc.s_exit_veh - mov.length_m
                        if s_local < overhang_out + 0.5:
                            matched_cc = cc
                            d_in = (cc.s_enter_veh - mov.length_m) - s_local
                            d_out = overhang_out - s_local
                            break

            if matched_cc is None or d_out <= -0.1:
                continue

            # Pedestrian's own time window across this vehicle's lane if stepping off now
            if ap.spec.direction == 1:
                u_lo = matched_cc.u_enter_ped
                u_hi = matched_cc.u_exit_ped
            else:
                u_lo = cw_len - matched_cc.u_exit_ped
                u_hi = cw_len - matched_cc.u_enter_ped
            t_ped_in = max(0.0, (u_lo - 0.35) / v_walk)
            t_ped_out = max(t_ped_in + 0.15, (u_hi + 0.35) / v_walk)

            v_veh = max(0.0, float(av.v))
            if d_in <= 0.2:
                # Vehicle is ALREADY physically inside the crosswalk zone!
                t_clear = d_out / max(0.3, v_veh) if v_veh > 0.3 else float("inf")
                if t_clear > t_ped_in - 0.35:
                    return False
                continue

            # Vehicle is strictly outside the crosswalk (d_in > 0.2):
            # A stationary / yielding vehicle parked outside the crosswalk is NOT an unstoppable
            # oncoming hazard — never invent phantom speed or lock curb pedestrians against it!
            a_veh = float(av.a)
            if v_veh <= 0.30 and a_veh <= 0.25:
                continue

            # Check exact jerk-limited emergency stopping distance, OR an actively moving/accelerating
            # vehicle inside the junction box clearing its exit crosswalk (V_in_box > P_curb)
            d_emerg = _jerk_stopping_distance_scalar(
                v_veh, a_veh, float(av.spec.a_min_mps2), float(av.spec.j_max_mps3)
            )
            speed_pad = min(0.6, 0.25 * v_veh)
            clearing_box_exit = (
                (seg.kind == "movement")
                and matched_cc.is_exit_crosswalk
                and (v_veh > 0.30 or a_veh > 0.25)
            )
            if d_in <= d_emerg + speed_pad or clearing_box_exit:
                # Vehicle cannot physically stop before crosswalk or is actively clearing the box;
                # wait at the curb if its pass overlaps our lane crossing window.
                v_eff = max(0.30, v_veh + 0.5 * max(0.0, a_veh))
                t_v_in = d_in / v_eff
                t_v_out = d_out / v_eff
                if t_v_out >= t_ped_in - 0.35 and (t_v_in <= t_ped_out + 0.35 or clearing_box_exit):
                    return False
        return True

    def reset(self) -> None:
        self._pending_idx = 0
        self._active = {}
        self._completed = []
        self.collision_events = []
        self.colliding_pairs = set()
        self.min_ped_clearance_m = float("inf")
        self._spawn_arrivals_up_to(0.0, 0.0)

    @property
    def is_done(self) -> bool:
        return self._pending_idx >= len(self.cohort.pedestrians) and len(self._active) == 0

    @property
    def active_count(self) -> int:
        return len(self._active)

    def _spawn_arrivals_up_to(self, t_start: float, t_end: float) -> dict[str, float]:
        spawned: dict[str, float] = {}
        peds = self.cohort.pedestrians
        n = len(peds)
        while self._pending_idx < n and peds[self._pending_idx].t_arrive <= t_end + 1e-12:
            spec = peds[self._pending_idx]
            self._pending_idx += 1
            cw = self.conflict_table.crosswalks[spec.crosswalk_id]
            x0, y0, tx, ty, nx, ny, cw_len = _crosswalk_geometry(cw)
            lat = float(spec.lat_offset_m)
            if spec.direction == 1:
                sx, sy = x0 + lat * nx, y0 + lat * ny
                ux, uy = tx, ty
            else:
                sx, sy = x0 + cw_len * tx + lat * nx, y0 + cw_len * ty + lat * ny
                ux, uy = -tx, -ty

            max_safe_d = self._safe_approach_dist.get((spec.crosswalk_id, spec.direction), 0.0)
            app_dist = min(max_safe_d, spec.curb_approach_s * spec.v_walk_mps) if spec.curb_approach_s > 1e-9 else 0.0
            t_sp = max(t_start, min(t_end, spec.t_arrive)) if spec.t_arrive > t_start else t_start
            self._active[spec.ped_id] = _ActivePedestrian(
                spec=spec,
                sx=sx,
                sy=sy,
                ux=ux,
                uy=uy,
                cw_len=cw_len,
                approach_dist_m=app_dist,
                t_spawn=t_sp,
            )
            spawned[spec.ped_id] = t_sp
        return spawned

    def step_substep(
        self,
        t_start: float,
        t_end: float,
        active_vehicles: Mapping[str, Any],
        external_signals: Mapping[str, Mapping[str, str]] | None = None,
    ) -> list[tuple[str, float]]:
        """Advance all pedestrians across `[t_start, t_end]` (returns list of `(ped_id, t_finish)` to retire)."""
        for ap in self._active.values():
            ap.prev_x = ap.x
            ap.prev_y = ap.y
            ap.prev_t = t_start
            ap.prev_active = True

        newly_spawned = self._spawn_arrivals_up_to(t_start, t_end)
        finished: list[tuple[str, float]] = []

        for pid, ap in self._active.items():
            if pid in newly_spawned:
                t_sp = newly_spawned[pid]
                dt_rem = max(0.0, t_end - t_sp)
                ap.prev_x = ap.x
                ap.prev_y = ap.y
                ap.prev_t = t_sp
                ap.prev_active = dt_rem > 1e-9
            else:
                dt_rem = max(0.0, t_end - t_start)

            if dt_rem <= 1e-12:
                continue

            spec = ap.spec
            t_cur = t_end - dt_rem

            # State 1: approaching_curb -> waiting_curb
            if ap.state == "approaching_curb":
                if t_end < ap.t_curb_ready - 1e-12:
                    frac = max(0.0, min(1.0, (t_end - spec.t_arrive) / max(1e-9, spec.curb_approach_s)))
                    ap.u = -ap.approach_dist_m * (1.0 - frac)
                    ap.v = ap.approach_dist_m / max(1e-9, spec.curb_approach_s)
                    ap.x = ap.sx + ap.u * ap.ux
                    ap.y = ap.sy + ap.u * ap.uy
                    continue
                # Reached curb during this substep
                ap.state = "waiting_curb"
                ap.u = 0.0
                ap.v = 0.0
                ap.x = ap.sx
                ap.y = ap.sy
                t_cur = max(t_cur, ap.t_curb_ready)
                dt_rem = max(0.0, t_end - t_cur)

            # State 2: waiting_curb -> crossing
            if ap.state == "waiting_curb":
                if t_end >= ap.t_earliest_step_off - 1e-12:
                    can_step = True
                    if self.ped_mode == "signalized_walk":
                        can_step = self._is_signalized_walk_allowed(ap, t_end, external_signals)
                    if can_step:
                        can_step = self._is_curb_step_off_physically_safe(ap, active_vehicles)
                    if can_step:
                        t_step = max(t_cur, ap.t_earliest_step_off)
                        ap.state = "crossing"
                        ap.t_step_off = t_step
                        dt_rem = max(0.0, t_end - t_step)
                    else:
                        ap.v = 0.0
                        ap.x = ap.sx
                        ap.y = ap.sy
                        continue
                else:
                    ap.v = 0.0
                    ap.x = ap.sx
                    ap.y = ap.sy
                    continue

            # State 3: crossing -> completed
            if ap.state == "crossing":
                u_before = ap.u
                v_w = float(spec.v_walk_mps)
                u_next = u_before + v_w * dt_rem
                if u_next >= ap.cw_len - 1e-9:
                    du_rem = max(0.0, ap.cw_len - u_before)
                    dt_used = min(dt_rem, du_rem / max(0.1, v_w))
                    t_fin = (t_end - dt_rem) + dt_used
                    ap.u = ap.cw_len
                    ap.v = v_w
                    ap.x = ap.sx + ap.cw_len * ap.ux
                    ap.y = ap.sy + ap.cw_len * ap.uy
                    finished.append((pid, t_fin))
                else:
                    ap.u = u_next
                    ap.v = v_w
                    ap.x = ap.sx + u_next * ap.ux
                    ap.y = ap.sy + u_next * ap.uy

        return finished

    def audit_substep_collisions(
        self,
        t_sub_end: float,
        active_vehicles: Mapping[str, Any],
    ) -> tuple[float, list[PedestrianCollisionEvent]]:
        """Run exact 50 Hz unshrunk OBB-circle audit + continuous substep refinement across ALL pairs."""
        if not active_vehicles or not self._active:
            return float("inf"), []

        vehs = list(active_vehicles.values())
        peds = list(self._active.values())
        n_v = len(vehs)
        n_p = len(peds)

        veh_xy = np.empty((n_v, 2), dtype=np.float64)
        veh_yaws = np.empty((n_v,), dtype=np.float64)
        veh_L = np.empty((n_v,), dtype=np.float64)
        veh_W = np.empty((n_v,), dtype=np.float64)
        veh_v = np.empty((n_v,), dtype=np.float64)
        veh_a_bound = np.empty((n_v,), dtype=np.float64)
        for i, av in enumerate(vehs):
            veh_xy[i, 0] = av.x
            veh_xy[i, 1] = av.y
            veh_yaws[i] = av.yaw
            veh_L[i] = av.spec.length_m
            veh_W[i] = av.spec.width_m
            veh_v[i] = av.v
            veh_a_bound[i] = max(abs(av.spec.a_max_mps2), abs(av.spec.a_min_mps2))

        ped_xy = np.empty((n_p, 2), dtype=np.float64)
        ped_r = np.empty((n_p,), dtype=np.float64)
        ped_v = np.empty((n_p,), dtype=np.float64)
        for j, ap in enumerate(peds):
            ped_xy[j, 0] = ap.x
            ped_xy[j, 1] = ap.y
            ped_r[j] = ap.spec.radius_m
            ped_v[j] = ap.v

        min_clear, raw_cols = check_all_veh_ped_obb_circle(veh_xy, veh_yaws, veh_L, veh_W, ped_xy, ped_r)
        events: list[PedestrianCollisionEvent] = []
        collided_pairs_idx: set[tuple[int, int]] = set()

        def _record(vi: int, pi: int, sd: float, t_evt: float, cx: float, cy: float) -> None:
            av = vehs[vi]
            ap = peds[pi]
            evt = PedestrianCollisionEvent(
                t=t_evt,
                veh_id=av.spec.veh_id,
                ped_id=ap.spec.ped_id,
                signed_dist_m=sd,
                x=cx,
                y=cy,
                crosswalk_id=ap.spec.crosswalk_id,
                junction_id=ap.spec.junction_id,
                ped_state=ap.state,
            )
            events.append(evt)
            self.collision_events.append(evt)
            self.colliding_pairs.add((av.spec.veh_id, ap.spec.ped_id))

        for vi, pi, sd in raw_cols:
            collided_pairs_idx.add((vi, pi))
            _record(vi, pi, sd, t_sub_end, float(ped_xy[pi, 0]), float(ped_xy[pi, 1]))

        if self.continuous_refinement:
            half_diag = 0.5 * np.hypot(veh_L, veh_W)
            dist = np.hypot(
                ped_xy[None, :, 0] - veh_xy[:, None, 0],
                ped_xy[None, :, 1] - veh_xy[:, None, 1],
            )
            lb = dist - (half_diag[:, None] + ped_r[None, :])
            sweep_margin = (
                1.05 * (veh_v[:, None] + ped_v[None, :]) * self.dt_phys
                + 0.5 * veh_a_bound[:, None] * (self.dt_phys * self.dt_phys)
                + 0.50
            )
            near_v, near_p = np.nonzero(lb < sweep_margin)
            for k in range(int(near_v.shape[0])):
                vi, pi = int(near_v[k]), int(near_p[k])
                if (vi, pi) in collided_pairs_idx:
                    continue
                av = vehs[vi]
                ap = peds[pi]
                if not (av.prev_active and ap.prev_active):
                    continue
                t_lo = max(av.prev_t, ap.prev_t)
                dt_ov = t_sub_end - t_lo
                if dt_ov <= 1e-12:
                    continue

                dt_v = t_sub_end - av.prev_t
                uv = (t_lo - av.prev_t) / dt_v if dt_v > 1e-12 else 0.0
                vx0 = av.prev_x + uv * (av.x - av.prev_x)
                vy0 = av.prev_y + uv * (av.y - av.prev_y)
                vyaw0 = av.prev_yaw + uv * float(wrap_angle(av.yaw - av.prev_yaw))

                dt_p = t_sub_end - ap.prev_t
                up = (t_lo - ap.prev_t) / dt_p if dt_p > 1e-12 else 0.0
                px0 = ap.prev_x + up * (ap.x - ap.prev_x)
                py0 = ap.prev_y + up * (ap.y - ap.prev_y)

                is_c, min_d, tau = continuous_substep_obb_circle_min_distance(
                    (vx0, vy0),
                    vyaw0,
                    (av.x, av.y),
                    av.yaw,
                    av.spec.length_m,
                    av.spec.width_m,
                    (px0, py0),
                    (ap.x, ap.y),
                    ap.spec.radius_m,
                )
                if min_d < min_clear:
                    min_clear = min_d
                if is_c:
                    t_evt = t_lo + tau * dt_ov
                    px_e = px0 + tau * (ap.x - px0)
                    py_e = py0 + tau * (ap.y - py0)
                    _record(vi, pi, min_d, t_evt, px_e, py_e)

        if min_clear < self.min_ped_clearance_m:
            self.min_ped_clearance_m = min_clear
        return min_clear, events

    def retire_finished(self, finished: Sequence[tuple[str, float]]) -> None:
        for pid, t_fin in finished:
            ap = self._active.pop(pid, None)
            if ap is None:
                continue
            t_step = ap.t_step_off if math.isfinite(ap.t_step_off) else ap.t_curb_ready
            wait_s = max(0.0, t_step - ap.t_curb_ready)
            free_cross_s = ap.cw_len / max(0.1, float(ap.spec.v_walk_mps))
            cross_s = max(0.0, t_fin - t_step)
            delay_s = max(0.0, (t_fin - ap.t_curb_ready) - free_cross_s)
            self._completed.append(
                PedestrianTripRecord(
                    ped_id=pid,
                    junction_id=ap.spec.junction_id,
                    crosswalk_id=ap.spec.crosswalk_id,
                    t_arrive=ap.spec.t_arrive,
                    t_curb_ready=ap.t_curb_ready,
                    t_step_off=t_step,
                    t_finish=t_fin,
                    wait_s=wait_s,
                    crossing_time_s=cross_s,
                    free_crossing_time_s=free_cross_s,
                    crossing_delay_s=delay_s,
                )
            )

    def get_v2x_states(self, t_now: float) -> dict[str, PedestrianV2XState]:
        """Extract strictly causal V2I/V2X states for all currently active pedestrians."""
        out: dict[str, PedestrianV2XState] = {}
        for pid in sorted(self._active.keys()):
            ap = self._active[pid]
            if ap.state == "crossing":
                est_step_off = 0.0
                wait_el = max(0.0, (ap.t_step_off - ap.t_curb_ready) if math.isfinite(ap.t_step_off) else 0.0)
            else:
                est_step_off = max(0.0, ap.t_earliest_step_off - float(t_now))
                wait_el = max(0.0, float(t_now) - ap.t_curb_ready)

            out[pid] = PedestrianV2XState(
                id=pid,
                x=ap.x,
                y=ap.y,
                yaw=ap.yaw,
                v=ap.v,
                v_walk=float(ap.spec.v_walk_mps),
                crosswalk_id=ap.spec.crosswalk_id,
                junction_id=ap.spec.junction_id,
                state=ap.state,
                direction=ap.spec.direction,
                u_along_crosswalk=ap.u,
                crosswalk_len=ap.cw_len,
                radius_m=float(ap.spec.radius_m),
                lat_offset_m=float(ap.spec.lat_offset_m),
                est_time_to_step_off_s=est_step_off,
                wait_elapsed_s=wait_el,
            )
        return out

    def trace_frame_rows(self) -> list[dict[str, Any]]:
        """Serialize active pedestrians for one trace frame (compatible with `blender_export.py`)."""
        rows: list[dict[str, Any]] = []
        for pid in sorted(self._active.keys()):
            ap = self._active[pid]
            diam = round(2.0 * float(ap.spec.radius_m), 4)
            rows.append(
                {
                    "id": pid,
                    "x": round(ap.x, 6),
                    "y": round(ap.y, 6),
                    "yaw": round(ap.yaw, 6),
                    "v": round(ap.v, 6),
                    "L": diam,
                    "W": diam,
                    "radius_m": round(float(ap.spec.radius_m), 4),
                    "state": ap.state,
                    "crosswalk_id": ap.spec.crosswalk_id,
                    "junction_id": ap.spec.junction_id,
                    "u_along_crosswalk": round(ap.u, 4),
                    "is_jaywalking": False,
                }
            )
        return rows

    def metrics(self, t_now: float) -> dict[str, Any]:
        """Compute complete, un-gamed pedestrian wait, delay, completion, and safety metrics."""
        n_total = len(self.cohort.pedestrians)
        n_completed = len(self._completed)
        n_active = len(self._active)
        n_pending = n_total - self._pending_idx
        assert n_completed + n_active + n_pending == n_total, "Pedestrian conservation violated!"

        waits: list[float] = [r.wait_s for r in self._completed]
        delays: list[float] = [r.crossing_delay_s for r in self._completed]
        for ap in self._active.values():
            if ap.state == "crossing":
                w = max(0.0, (ap.t_step_off - ap.t_curb_ready) if math.isfinite(ap.t_step_off) else 0.0)
            else:
                w = max(0.0, float(t_now) - ap.t_curb_ready)
            waits.append(w)
            delays.append(w)

        return {
            "ped_cohort_sha256": self.cohort.ped_cohort_sha256,
            "ped_mode": self.ped_mode,
            "ped_total": n_total,
            "ped_completed": n_completed,
            "ped_active_end": n_active,
            "ped_pending_end": n_pending,
            "ped_completion_rate": n_completed / max(1, n_total),
            "ped_collision_events": len(self.collision_events),
            "ped_collision_pairs": len(self.colliding_pairs),
            "min_ped_clearance_m": self.min_ped_clearance_m,
            "ped_mean_wait_s": float(np.mean(waits)) if waits else 0.0,
            "ped_p95_wait_s": float(np.percentile(waits, 95)) if waits else 0.0,
            "ped_mean_crossing_delay_s": float(np.mean(delays)) if delays else 0.0,
        }


__all__ = [
    "CrosswalkConflict",
    "CrosswalkConflictTable",
    "DEFAULT_CROSSWALK_LAT_BAND_M",
    "DEFAULT_PED_CURB_APPROACH_S",
    "DEFAULT_PED_CURB_WAIT_S",
    "DEFAULT_PED_FDW_SPEED_MPS",
    "DEFAULT_PED_RADIUS_M",
    "DEFAULT_PED_SPEED_MAX_MPS",
    "DEFAULT_PED_SPEED_MEAN_MPS",
    "DEFAULT_PED_SPEED_MIN_MPS",
    "DEFAULT_PED_SPEED_STD_MPS",
    "PedMode",
    "PedStateName",
    "PedestrianCohort",
    "PedestrianCollisionEvent",
    "PedestrianManager",
    "PedestrianSpec",
    "PedestrianTripRecord",
    "PedestrianV2XState",
    "VALID_PED_MODES",
    "build_crosswalk_conflict_table",
    "check_all_veh_ped_obb_circle",
    "compute_crosswalk_movement_conflict",
    "compute_ped_cohort_sha256",
    "continuous_substep_obb_circle_min_distance",
    "generate_pedestrian_demand",
    "get_crosswalk_conflict_table",
    "make_custom_pedestrian_demand",
    "obb_circle_signed_distance",
    "verify_ped_cohort_parity",
]
