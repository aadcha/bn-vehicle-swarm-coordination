"""50 Hz crosswalk pedestrian physics, curb behavior, and vehicle-pedestrian collision auditing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

from nextgen.env.crosswalk import (
    DEFAULT_CROSSWALK_LAT_BAND_M,
    DEFAULT_PED_RADIUS_M,
    CrosswalkConflict,
    CrosswalkConflictTable,
    build_crosswalk_conflict_table,
    check_all_veh_ped_obb_circle,
    compute_crosswalk_movement_conflict,
    continuous_substep_obb_circle_min_distance,
    crosswalk_geometry,
    get_crosswalk_conflict_table,
    obb_circle_signed_distance,
)
from nextgen.env.geometry import jerk_stopping_distance, wrap_angle
from nextgen.env.network import RoadNetwork, SignalPlan
from nextgen.env.ped_demand import (
    DEFAULT_PED_CURB_APPROACH_S,
    DEFAULT_PED_CURB_WAIT_S,
    DEFAULT_PED_FDW_SPEED_MPS,
    DEFAULT_PED_SPEED_MAX_MPS,
    DEFAULT_PED_SPEED_MEAN_MPS,
    DEFAULT_PED_SPEED_MIN_MPS,
    DEFAULT_PED_SPEED_STD_MPS,
    PedestrianCohort,
    PedestrianSpec,
    compute_ped_cohort_sha256,
    generate_pedestrian_demand,
    make_custom_pedestrian_demand,
    verify_ped_cohort_parity,
)

PedMode = Literal["lightless_curb_assertive", "signalized_walk"]
VALID_PED_MODES: tuple[str, ...] = ("lightless_curb_assertive", "signalized_walk")
PedStateName = Literal["approaching_curb", "waiting_curb", "crossing"]


@dataclass(frozen=True)
class PedestrianV2XState:
    """Causal V2I/V2X crosswalk pedestrian observation at current simulation time `t`."""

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
    """Exact 50 Hz unshrunk vehicle-pedestrian collision record."""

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
    """Per-pedestrian wait, crossing time, and delay accounting."""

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
    """50 Hz crosswalk pedestrian physics, curb logic, and OBB-circle collision auditor."""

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
        self._safe_approach_dist: dict[tuple[str, int], float] = {}
        self._precompute_safe_curb_approaches()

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
        """Pick a <= 1.5 m sidewalk approach setback that never steps closer to any lane."""
        for junc in self.network.junctions.values():
            movs = [
                self.network.movements[mid]
                for mid in junc.movement_ids
                if mid in self.network.movements
            ]
            for cw in junc.crosswalks:
                x0, y0, tx, ty, _, _, cw_len = crosswalk_geometry(cw)
                for direction in (1, -1):
                    if direction == 1:
                        cx, cy, ux, uy = x0, y0, tx, ty
                    else:
                        cx, cy, ux, uy = x0 + cw_len * tx, y0 + cw_len * ty, -tx, -ty

                    cand_d = 1.5
                    bx, by = cx - cand_d * ux, cy - cand_d * uy
                    safe = True
                    for mov in movs:
                        pts = mov.path.xy
                        d_curb_sq = float(np.min((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2))
                        d_back_sq = float(np.min((pts[:, 0] - bx) ** 2 + (pts[:, 1] - by) ** 2))
                        if d_back_sq < min(d_curb_sq, 2.25**2):
                            safe = False
                            break
                    self._safe_approach_dist[(cw.crosswalk_id, direction)] = cand_d if safe else 0.0

    def _precompute_signal_walk_masks(self) -> None:
        """Identify non-conflicting WALK phases per crosswalk for `signalized_walk` mode.

        Prefers exclusive scramble phases where every intersecting movement is red; on
        vehicle-only fixed plans, falls back to standard concurrent WALK (all conflicting
        approach and straight-through movements red).
        """
        def _is_red(ch: str) -> bool:
            return ch in ("r", "R", "s")

        for junc in self.network.junctions.values():
            plan = junc.signal_plan
            if plan is None or not plan.phases:
                continue
            mov_to_idx = {mid: i for i, mid in enumerate(plan.movement_ids)}
            for cw in junc.crosswalks:
                cw_len = crosswalk_geometry(cw)[6]
                fdw_s = cw_len / DEFAULT_PED_FDW_SPEED_MPS
                confs = self.conflict_table.conflicts_for_crosswalk(cw.crosswalk_id)
                all_m_idxs = [
                    mov_to_idx[c.movement_id] for c in confs if c.movement_id in mov_to_idx
                ]
                strict_mask = tuple(
                    all(_is_red(state[idx]) for idx in all_m_idxs) for _, state in plan.phases
                )
                if self._max_contiguous_window_s(plan, strict_mask) >= fdw_s + 1.0:
                    self._signal_walk_mask[cw.crosswalk_id] = strict_mask
                    continue

                primary_idxs: list[int] = []
                for c in confs:
                    idx = mov_to_idx.get(c.movement_id)
                    if idx is None:
                        continue
                    mov = self.network.movements.get(c.movement_id)
                    if (not c.is_exit_crosswalk) or (mov is not None and mov.turn == "S"):
                        primary_idxs.append(idx)
                conc_mask = tuple(
                    all(_is_red(state[idx]) for idx in primary_idxs) for _, state in plan.phases
                )
                if self._max_contiguous_window_s(plan, conc_mask) >= fdw_s + 0.5:
                    self._signal_walk_mask[cw.crosswalk_id] = conc_mask
                else:
                    app_idxs = [
                        mov_to_idx[c.movement_id]
                        for c in confs
                        if (not c.is_exit_crosswalk) and c.movement_id in mov_to_idx
                    ]
                    self._signal_walk_mask[cw.crosswalk_id] = tuple(
                        all(_is_red(state[idx]) for idx in app_idxs) for _, state in plan.phases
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
        """Check whether protected WALK has >= `cw_len / 1.2 s` clearance remaining."""
        cw_id = ap.spec.crosswalk_id
        fdw_s = ap.cw_len / DEFAULT_PED_FDW_SPEED_MPS
        junc = self.network.junctions.get(ap.spec.junction_id)

        if self.signal_mode == "external" and external_signals is not None:
            j_sig = external_signals.get(ap.spec.junction_id)
            if j_sig is not None:
                for c in self.conflict_table.conflicts_for_crosswalk(cw_id):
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
            if all(mask):
                return True
            rem_total = float(rem_cur)
            n_ph = len(plan.phases)
            q = (p_idx + 1) % n_ph
            steps = 0
            while steps < n_ph and mask[q]:
                rem_total += float(plan.phases[q][0])
                q = (q + 1) % n_ph
                steps += 1
            return rem_total >= fdw_s - 1e-6

        # Default municipal 60 s WALK/FDW cycle when running signalized_walk without a plan
        cycle_s = 60.0
        walk_window_s = max(18.0, fdw_s + 10.0)
        phase_off = 0.0 if abs(ap.ux) >= abs(ap.uy) else 0.5 * cycle_s
        t_mod = (float(t) + phase_off) % cycle_s
        return (walk_window_s - t_mod) >= fdw_s

    def _is_curb_step_off_physically_safe(
        self,
        ap: _ActivePedestrian,
        active_vehicles: Mapping[str, Any],
    ) -> bool:
        """Self-preservation check against physically unstoppable approaching vehicles.

        Holds a curb pedestrian only if a vehicle is already occupying the crosswalk band,
        actively clearing its exit crosswalk out of the junction box, or already inside its
        jerk-limited emergency stopping envelope on a collision course. Vehicles able to
        yield smoothly do not hold the pedestrian back.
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

            next_mov = av.route.next_movement_segment(av.s)
            if next_mov is not None and next_mov.seg_id in conf_by_mov:
                cc = conf_by_mov[next_mov.seg_id]
                dist_to_junc = float(next_mov.s_start - av.s)
                d_in = dist_to_junc + cc.s_enter_veh
                d_out = dist_to_junc + cc.s_exit_veh
                matched_cc = cc
            elif seg.kind == "lane" and seg.seg_id in exit_lane_confs:
                # Vehicle just exited a movement onto to_lane and rear bumper is clearing exit cw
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

            if ap.spec.direction == 1:
                u_lo, u_hi = matched_cc.u_enter_ped, matched_cc.u_exit_ped
            else:
                u_lo, u_hi = cw_len - matched_cc.u_exit_ped, cw_len - matched_cc.u_enter_ped
            t_ped_in = max(0.0, (u_lo - 0.35) / v_walk)
            t_ped_out = max(t_ped_in + 0.15, (u_hi + 0.35) / v_walk)

            v_veh = max(0.0, float(av.v))
            if d_in <= 0.2:
                t_clear = d_out / max(0.3, v_veh) if v_veh > 0.3 else float("inf")
                if t_clear > t_ped_in - 0.35:
                    return False
                continue

            # A car stopped politely outside the crosswalk is yielding, not an oncoming hazard
            a_veh = float(av.a)
            if v_veh <= 0.30 and a_veh <= 0.25:
                continue

            d_emerg = jerk_stopping_distance(
                v_veh, a_veh, float(av.spec.a_min_mps2), float(av.spec.j_max_mps3)
            )
            speed_pad = min(0.6, 0.25 * v_veh)
            clearing_box_exit = (
                (seg.kind == "movement")
                and matched_cc.is_exit_crosswalk
                and (v_veh > 0.30 or a_veh > 0.25)
            )
            if d_in <= d_emerg + speed_pad or clearing_box_exit:
                v_eff = max(0.30, v_veh + 0.5 * max(0.0, a_veh))
                t_v_in = d_in / v_eff
                t_v_out = d_out / v_eff
                if t_v_out >= t_ped_in - 0.35 and (
                    t_v_in <= t_ped_out + 0.35 or clearing_box_exit
                ):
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
            x0, y0, tx, ty, nx, ny, cw_len = crosswalk_geometry(cw)
            lat = float(spec.lat_offset_m)
            if spec.direction == 1:
                sx, sy = x0 + lat * nx, y0 + lat * ny
                ux, uy = tx, ty
            else:
                sx, sy = x0 + cw_len * tx + lat * nx, y0 + cw_len * ty + lat * ny
                ux, uy = -tx, -ty

            max_safe_d = self._safe_approach_dist.get((spec.crosswalk_id, spec.direction), 0.0)
            app_dist = (
                min(max_safe_d, spec.curb_approach_s * spec.v_walk_mps)
                if spec.curb_approach_s > 1e-9
                else 0.0
            )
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
        """Advance all pedestrians across `[t_start, t_end]`, returning `(ped_id, t_finish)` list."""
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

            if ap.state == "approaching_curb":
                if t_end < ap.t_curb_ready - 1e-12:
                    frac = max(
                        0.0, min(1.0, (t_end - spec.t_arrive) / max(1e-9, spec.curb_approach_s))
                    )
                    ap.u = -ap.approach_dist_m * (1.0 - frac)
                    ap.v = ap.approach_dist_m / max(1e-9, spec.curb_approach_s)
                    ap.x = ap.sx + ap.u * ap.ux
                    ap.y = ap.sy + ap.u * ap.uy
                    continue
                ap.state = "waiting_curb"
                ap.u = 0.0
                ap.v = 0.0
                ap.x = ap.sx
                ap.y = ap.sy
                t_cur = max(t_cur, ap.t_curb_ready)
                dt_rem = max(0.0, t_end - t_cur)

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
        """Run exact 50 Hz unshrunk OBB-circle audit + continuous substep refinement."""
        if not active_vehicles or not self._active:
            return float("inf"), []

        vehs = list(active_vehicles.values())
        peds = list(self._active.values())
        n_v, n_p = len(vehs), len(peds)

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

        min_clear, raw_cols = check_all_veh_ped_obb_circle(
            veh_xy, veh_yaws, veh_L, veh_W, ped_xy, ped_r
        )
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
                av, ap = vehs[vi], peds[pi]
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
                    _record(
                        vi,
                        pi,
                        min_d,
                        t_evt,
                        px0 + tau * (ap.x - px0),
                        py0 + tau * (ap.y - py0),
                    )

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
        """Extract causal V2I/V2X states for all currently active pedestrians."""
        out: dict[str, PedestrianV2XState] = {}
        for pid in sorted(self._active.keys()):
            ap = self._active[pid]
            if ap.state == "crossing":
                est_step_off = 0.0
                wait_el = max(
                    0.0, (ap.t_step_off - ap.t_curb_ready) if math.isfinite(ap.t_step_off) else 0.0
                )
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
        """Serialize active pedestrians for one trace frame."""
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
        """Compute pedestrian wait, delay, completion, and safety metrics."""
        n_total = len(self.cohort.pedestrians)
        n_completed = len(self._completed)
        n_active = len(self._active)
        n_pending = n_total - self._pending_idx
        assert n_completed + n_active + n_pending == n_total, "Pedestrian conservation violated!"

        waits: list[float] = [r.wait_s for r in self._completed]
        delays: list[float] = [r.crossing_delay_s for r in self._completed]
        for ap in self._active.values():
            if ap.state == "crossing":
                w = max(
                    0.0, (ap.t_step_off - ap.t_curb_ready) if math.isfinite(ap.t_step_off) else 0.0
                )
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
