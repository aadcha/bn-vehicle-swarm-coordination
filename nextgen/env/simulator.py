"""Continuous 50 Hz 2D traffic physics simulator with exact SAT OBB auditing and causal V2V state."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Literal

import numpy as np

from nextgen.env.demand import DemandCohort, VehicleSpec
from nextgen.env.geometry import (
    check_all_pairs_obb,
    continuous_substep_obb_min_distance,
    wrap_angle,
)
from nextgen.env.kinematics import _ActiveVehicle, integrate_vehicle, jerk_feasible_spawn_speed
from nextgen.env.network import RoadNetwork, RouteGeometry, TurnClass
from nextgen.env.pedestrians import (
    PedMode,
    PedestrianCohort,
    PedestrianCollisionEvent,
    PedestrianManager,
    PedestrianV2XState,
)

SignalMode = Literal["none", "fixed", "external"]


@dataclass(frozen=True)
class CollisionEvent:
    """Exact 50 Hz (with continuous substep refinement) unshrunk OBB collision record."""

    t: float
    veh_i: str
    veh_j: str
    signed_dist_m: float
    x: float
    y: float
    in_junction: bool
    junction_id: str | None


@dataclass(frozen=True)
class UpcomingJunctionRef:
    """Causal V2V reference to one upcoming conflict junction along a vehicle's route."""

    junction_id: str
    movement_id: str
    dist_to_junction: float
    in_junction: bool
    free_eta: float
    turn_intent: TurnClass | Literal["NONE"] = "NONE"


@dataclass(frozen=True)
class VehicleV2VState:
    """Causal V2V broadcast snapshot of one active vehicle at current simulation time `t`."""

    id: str
    x: float
    y: float
    yaw: float
    v: float
    a: float
    s_route: float
    route_length: float
    route_remaining: float
    current_lane_id: str | None
    current_movement_id: str | None
    in_junction: bool
    current_junction: str | None
    upcoming_movement_id: str | None
    dist_to_junction: float
    turn_intent: TurnClass | Literal["NONE"]
    free_eta: float
    L: float
    W: float
    v_max: float
    a_max: float
    a_min: float
    speed_limit: float
    signal_state: str
    leader_id: str | None
    leader_gap_m: float
    leader_v: float
    upcoming_junctions: tuple[UpcomingJunctionRef, ...] = ()


@dataclass(frozen=True)
class StepResult:
    """Summary returned by each `dt_ctrl` control step."""

    t: float
    active_count: int
    completed_count: int
    queued_count: int
    step_collisions: tuple[CollisionEvent, ...]
    step_min_clearance_m: float
    done: bool


@dataclass(frozen=True)
class VehicleTripRecord:
    """Per-vehicle completion and delay record, including FIFO entry depart delay."""

    veh_id: str
    t_arrive: float
    t_spawn: float
    t_finish: float
    depart_delay_s: float
    free_flow_time_s: float
    total_delay_s: float
    was_stopped: bool


def _interp_vehicle_pose(av: _ActiveVehicle, t_lo: float, t_end: float) -> tuple[float, float, float]:
    """Interpolate vehicle pose `(x, y, yaw)` at synchronized overlap start `t_lo`."""
    dt = t_end - av.prev_t
    u = (t_lo - av.prev_t) / dt if dt > 1e-12 else 0.0
    x0 = av.prev_x + u * (av.x - av.prev_x)
    y0 = av.prev_y + u * (av.y - av.prev_y)
    yaw0 = av.prev_yaw + u * float(wrap_angle(av.yaw - av.prev_yaw))
    return x0, y0, yaw0


def _causal_free_eta(dist_m: float, v_now: float, v_lim: float, a_max: float) -> float:
    """Minimum travel time over `dist_m` accelerating at `a_max` up to `v_lim`."""
    if dist_m <= 0.0:
        return 0.0
    v0 = min(v_now, v_lim)
    d_acc = max(0.0, (v_lim * v_lim - v0 * v0) / (2.0 * a_max))
    if dist_m <= d_acc:
        v_end = math.sqrt(v0 * v0 + 2.0 * a_max * dist_m)
        return (v_end - v0) / a_max
    return (v_lim - v0) / a_max + (dist_m - d_acc) / max(0.5, v_lim)


class TrafficSimulator:
    """Continuous 50 Hz 2D physics traffic simulator with zero hidden overrides.

    Motion obeys commanded `a_cmd` subject only to single-vehicle physical bounds
    (`[a_min, a_max]`, jerk, `[0, v_max]`, curve friction cap, combined tire friction circle).
    Every 50 Hz substep audits unshrunk SAT OBB clearances across all active vehicle pairs
    (and vehicle-pedestrian OBB-circle pairs when a `PedestrianCohort` is supplied) with
    continuous golden-section substep refinement to eliminate tunneling.
    """

    def __init__(
        self,
        network: RoadNetwork,
        demand: DemandCohort,
        *,
        dt_ctrl: float = 0.10,
        dt_phys: float = 0.02,
        signal_mode: SignalMode = "none",
        record_trace: bool = False,
        r_comm_m: float = 90.0,
        enforce_jerk: bool = True,
        spawn_clear_gap_m: float = 2.0,
        continuous_obb_refinement: bool = True,
        pedestrian_cohort: PedestrianCohort | None = None,
        ped_mode: PedMode = "lightless_curb_assertive",
    ) -> None:
        if dt_phys <= 0.0 or dt_phys > 0.05 + 1e-12:
            raise ValueError(f"dt_phys must be in (0, 0.05], got {dt_phys}.")
        if dt_ctrl < dt_phys - 1e-12:
            raise ValueError(f"dt_ctrl ({dt_ctrl}) must be >= dt_phys ({dt_phys}).")
        n_sub = int(round(dt_ctrl / dt_phys))
        if abs(n_sub * dt_phys - dt_ctrl) > 1e-7:
            raise ValueError(
                f"dt_ctrl ({dt_ctrl}) must be an integer multiple of dt_phys ({dt_phys})."
            )
        if signal_mode not in ("none", "fixed", "external"):
            raise ValueError(f"Invalid signal_mode: {signal_mode!r}")
        if not demand.verify_integrity():
            raise ValueError("DemandCohort SHA-256 integrity verification failed!")

        if signal_mode == "fixed":
            for junc in network.intersections:
                if junc.signal_plan is not None and not junc.signal_plan.is_valid:
                    raise ValueError(
                        f"Refusing to run signal_mode='fixed' with invalid SignalPlan at "
                        f"{junc.junction_id!r}: {junc.signal_plan.validation_errors[:3]}"
                    )

        self.network = network
        self.demand = demand
        self.dt_ctrl = float(dt_ctrl)
        self.dt_phys = float(dt_phys)
        self.n_substeps = n_sub
        self.signal_mode: SignalMode = signal_mode
        self.record_trace = bool(record_trace)
        self.r_comm_m = float(r_comm_m)
        self.enforce_jerk = bool(enforce_jerk)
        self.spawn_clear_gap_m = float(spawn_clear_gap_m)
        self.continuous_obb_refinement = bool(continuous_obb_refinement)
        self.pedestrian_cohort: PedestrianCohort | None = pedestrian_cohort
        self.ped_mode: PedMode = ped_mode
        self._ped_manager: PedestrianManager | None = (
            PedestrianManager(
                network,
                pedestrian_cohort,
                ped_mode=ped_mode,
                signal_mode=signal_mode,
                dt_phys=self.dt_phys,
                continuous_refinement=self.continuous_obb_refinement,
            )
            if pedestrian_cohort is not None
            else None
        )

        self._precomputed: dict[str, tuple[RouteGeometry, np.ndarray, np.ndarray, float]] = {}
        for spec in self.demand.vehicles:
            geom = self.network.build_route_geometry(spec.route_lane_ids)
            v_cap, rem_ff, t_ff = geom.compute_free_flow_times(
                spec.v_max_mps, spec.a_max_mps2, spec.a_min_mps2, spec.mu_lat
            )
            self._precomputed[spec.veh_id] = (geom, v_cap, rem_ff, t_ff)

        self.t: float = 0.0
        self.step_count: int = 0
        self.substep_count: int = 0
        self.teleport_count: int = 0
        self._pending_idx: int = 0
        self._entry_queues: dict[str, deque[VehicleSpec]] = {}
        self._active: dict[str, _ActiveVehicle] = {}
        self._completed: list[VehicleTripRecord] = []
        self._external_signals: dict[str, dict[str, str]] = {}
        self.collision_events: list[CollisionEvent] = []
        self.colliding_pairs: set[tuple[str, str]] = set()
        self.min_obb_clearance_m: float = float("inf")
        self.ped_collision_events: list[PedestrianCollisionEvent] = []
        self.ped_colliding_pairs: set[tuple[str, str]] = set()
        self.min_ped_clearance_m: float = float("inf")
        self._trace_frames: list[dict[str, Any]] = []

        self.max_v_violation_mps: float = 0.0
        self.max_a_violation_mps2: float = 0.0
        self.max_jerk_violation_mps3: float = 0.0
        self.max_friction_violation_mps2: float = 0.0
        self.curve_auto_brake_steps: int = 0
        self.nan_detected: bool = False

        self.reset()

    def reset(self) -> None:
        """Reset simulator state cleanly to `t = 0.0`."""
        self.t = 0.0
        self.step_count = 0
        self.substep_count = 0
        self.teleport_count = 0
        self._pending_idx = 0
        self._entry_queues = {lid: deque() for lid in self.network.lanes}
        self._active = {}
        self._completed = []
        self._external_signals = {}
        self.collision_events = []
        self.colliding_pairs = set()
        self.min_obb_clearance_m = float("inf")
        self.ped_collision_events = []
        self.ped_colliding_pairs = set()
        self.min_ped_clearance_m = float("inf")
        self._trace_frames = []
        self.max_v_violation_mps = 0.0
        self.max_a_violation_mps2 = 0.0
        self.max_jerk_violation_mps3 = 0.0
        self.max_friction_violation_mps2 = 0.0
        self.curve_auto_brake_steps = 0
        self.nan_detected = False

        # Spawn t == 0.0 arrivals immediately so initial V2V/V2X state at t=0 is populated
        self._enqueue_arrivals_up_to(0.0)
        self._try_spawn_from_queues(0.0, 0.0)
        if self._ped_manager is not None:
            self._ped_manager.reset()
        if self.record_trace:
            self._append_trace_frame()

    @property
    def active_vehicle_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._active.keys()))

    @property
    def n_total_vehicles(self) -> int:
        return len(self.demand.vehicles)

    @property
    def n_queued(self) -> int:
        pending_future = len(self.demand.vehicles) - self._pending_idx
        in_fifo = sum(len(q) for q in self._entry_queues.values())
        return pending_future + in_fifo

    @property
    def is_done(self) -> bool:
        vehs_done = (
            self._pending_idx >= len(self.demand.vehicles)
            and len(self._active) == 0
            and all(len(q) == 0 for q in self._entry_queues.values())
        )
        if self._ped_manager is not None:
            return vehs_done and self._ped_manager.is_done
        return vehs_done

    def _enqueue_arrivals_up_to(self, t_cutoff: float) -> None:
        vehs = self.demand.vehicles
        n = len(vehs)
        while self._pending_idx < n and vehs[self._pending_idx].t_arrive <= t_cutoff + 1e-12:
            spec = vehs[self._pending_idx]
            self._entry_queues[spec.origin_lane_id].append(spec)
            self._pending_idx += 1

    def _entry_lane_trailing_vehicle(self, origin_lane_id: str) -> _ActiveVehicle | None:
        """Find the active vehicle with smallest `s` currently occupying `origin_lane_id`."""
        trailing: _ActiveVehicle | None = None
        best_s = float("inf")
        for av in self._active.values():
            if av.route.lane_ids[0] == origin_lane_id:
                first_end = av.route.segments[0].s_end
                if av.s <= first_end + 10.0 and av.s < best_s:
                    best_s = av.s
                    trailing = av
            else:
                seg = av.route.segment_at(av.s)
                if seg.kind == "lane" and seg.seg_id == origin_lane_id:
                    s_local = av.s - seg.s_start
                    if s_local < best_s:
                        best_s = s_local
                        trailing = av
        return trailing

    def _try_spawn_from_queues(self, t_start: float, t_end: float) -> list[tuple[str, float]]:
        """Attempt FIFO spawns on all entry lanes for substep `[t_start, t_end]`."""
        spawned: list[tuple[str, float]] = []
        for origin_lane_id, q in self._entry_queues.items():
            if not q:
                continue
            spec = q[0]
            trailing = self._entry_lane_trailing_vehicle(origin_lane_id)
            geom, v_cap, rem_ff, t_ff = self._precomputed[spec.veh_id]
            v_cap_0 = float(v_cap[0])

            if trailing is not None:
                if trailing.route.lane_ids[0] == origin_lane_id:
                    s_lead = trailing.s
                else:
                    seg = trailing.route.segment_at(trailing.s)
                    s_lead = trailing.s - seg.s_start
                min_cc = 0.5 * (spec.length_m + trailing.spec.length_m) + self.spawn_clear_gap_m
                if s_lead < min_cc - 1e-9:
                    continue
                d_gap = s_lead - 0.5 * (spec.length_m + trailing.spec.length_m)
                v_safe = math.sqrt(
                    max(
                        0.0,
                        trailing.v * trailing.v
                        + 2.0 * 2.5 * max(0.0, d_gap - self.spawn_clear_gap_m),
                    )
                )
                v_init = min(v_cap_0, v_safe)
            else:
                v_init = v_cap_0

            if self.enforce_jerk and v_init > 0.0:
                v_init = min(
                    v_init, jerk_feasible_spawn_speed(spec, geom, v_cap, v_init, self.dt_phys)
                )

            t_spawn = max(t_start, min(t_end, spec.t_arrive)) if spec.t_arrive > t_start else t_start

            q.popleft()
            self._active[spec.veh_id] = _ActiveVehicle(
                spec=spec,
                route=geom,
                v_cap_grid=v_cap,
                rem_ff_grid=rem_ff,
                free_flow_time_s=t_ff,
                t_spawn=t_spawn,
                v_init=v_init,
            )
            spawned.append((spec.veh_id, t_spawn))
        return spawned

    def _signal_state_for(self, junction_id: str | None, movement_id: str | None, t: float) -> str:
        if self.signal_mode == "none" or junction_id is None or movement_id is None:
            return "NONE"
        if self.signal_mode == "fixed":
            junc = self.network.junctions.get(junction_id)
            if junc is None or junc.signal_plan is None:
                return "G"
            return junc.signal_plan.movement_state(movement_id, t)
        j_map = self._external_signals.get(junction_id)
        return "G" if j_map is None else j_map.get(movement_id, "G")

    def _integrate_vehicle(self, av: _ActiveVehicle, a_cmd: float, dt_step: float) -> None:
        try:
            v_viol, a_viol, jerk_viol, fric_viol, hit_curve = integrate_vehicle(
                av,
                a_cmd,
                dt_step,
                dt_phys=self.dt_phys,
                enforce_jerk=self.enforce_jerk,
            )
        except (ValueError, RuntimeError):
            self.nan_detected = True
            raise
        if hit_curve:
            self.curve_auto_brake_steps += 1
        self.max_v_violation_mps = max(self.max_v_violation_mps, v_viol)
        self.max_a_violation_mps2 = max(self.max_a_violation_mps2, a_viol)
        self.max_jerk_violation_mps3 = max(self.max_jerk_violation_mps3, jerk_viol)
        self.max_friction_violation_mps2 = max(self.max_friction_violation_mps2, fric_viol)

    def _locate_collision_junction(
        self, avi: _ActiveVehicle, avj: _ActiveVehicle, cx: float, cy: float
    ) -> tuple[bool, str | None]:
        seg_i = avi.route.segment_at(avi.s)
        seg_j = avj.route.segment_at(avj.s)
        if seg_i.kind == "movement":
            return True, seg_i.junction_id
        if seg_j.kind == "movement":
            return True, seg_j.junction_id
        for junc in self.network.intersections:
            if math.hypot(cx - junc.xy[0], cy - junc.xy[1]) <= junc.radius_m + 1.0:
                return True, junc.junction_id
        return False, None

    def _audit_substep_collisions(self, t_sub_end: float) -> tuple[float, list[CollisionEvent]]:
        """Run exact unshrunk 2D SAT OBB check across all active vehicles + continuous refinement."""
        vehs = list(self._active.values())
        n = len(vehs)
        if n < 2:
            return float("inf"), []

        centers = np.empty((n, 2), dtype=np.float64)
        yaws = np.empty((n,), dtype=np.float64)
        lengths = np.empty((n,), dtype=np.float64)
        widths = np.empty((n,), dtype=np.float64)
        speeds = np.empty((n,), dtype=np.float64)
        for idx, av in enumerate(vehs):
            centers[idx, 0] = av.x
            centers[idx, 1] = av.y
            yaws[idx] = av.yaw
            lengths[idx] = av.spec.length_m
            widths[idx] = av.spec.width_m
            speeds[idx] = av.v

        min_clear, raw_cols = check_all_pairs_obb(centers, yaws, lengths, widths)
        events: list[CollisionEvent] = []
        collided_indices: set[tuple[int, int]] = set()

        def _record_collision(
            i: int, j: int, signed_d: float, t_evt: float, cx: float, cy: float
        ) -> None:
            avi, avj = vehs[i], vehs[j]
            vi, vj = (
                (avi.spec.veh_id, avj.spec.veh_id)
                if avi.spec.veh_id < avj.spec.veh_id
                else (avj.spec.veh_id, avi.spec.veh_id)
            )
            in_junc, junc_id = self._locate_collision_junction(avi, avj, cx, cy)
            evt = CollisionEvent(
                t=t_evt,
                veh_i=vi,
                veh_j=vj,
                signed_dist_m=signed_d,
                x=cx,
                y=cy,
                in_junction=in_junc,
                junction_id=junc_id,
            )
            events.append(evt)
            self.collision_events.append(evt)
            self.colliding_pairs.add((vi, vj))

        for i, j, sd in raw_cols:
            collided_indices.add((i, j))
            cx = 0.5 * (float(centers[i, 0]) + float(centers[j, 0]))
            cy = 0.5 * (float(centers[i, 1]) + float(centers[j, 1]))
            _record_collision(i, j, sd, t_sub_end, cx, cy)

        if self.continuous_obb_refinement:
            a_bounds = np.array(
                [max(abs(av.spec.a_max_mps2), abs(av.spec.a_min_mps2)) for av in vehs],
                dtype=np.float64,
            )
            half_diag = 0.5 * np.hypot(lengths, widths)
            ii, jj = np.triu_indices(n, k=1)
            dist = np.hypot(centers[jj, 0] - centers[ii, 0], centers[jj, 1] - centers[ii, 1])
            lb = dist - (half_diag[ii] + half_diag[jj])
            sweep_margin = (
                1.05 * (speeds[ii] + speeds[jj]) * self.dt_phys
                + 0.5 * (a_bounds[ii] + a_bounds[jj]) * (self.dt_phys * self.dt_phys)
                + 0.50
            )
            for k in np.nonzero(lb < sweep_margin)[0]:
                i, j = int(ii[k]), int(jj[k])
                if (i, j) in collided_indices:
                    continue
                avi, avj = vehs[i], vehs[j]
                if not (avi.prev_active and avj.prev_active):
                    continue
                t_lo = max(avi.prev_t, avj.prev_t)
                dt_ov = t_sub_end - t_lo
                if dt_ov <= 1e-12:
                    continue

                x0_i, y0_i, yaw0_i = _interp_vehicle_pose(avi, t_lo, t_sub_end)
                x0_j, y0_j, yaw0_j = _interp_vehicle_pose(avj, t_lo, t_sub_end)
                is_c, min_d, tau = continuous_substep_obb_min_distance(
                    (x0_i, y0_i),
                    yaw0_i,
                    (avi.x, avi.y),
                    avi.yaw,
                    avi.spec.length_m,
                    avi.spec.width_m,
                    (x0_j, y0_j),
                    yaw0_j,
                    (avj.x, avj.y),
                    avj.yaw,
                    avj.spec.length_m,
                    avj.spec.width_m,
                )
                if min_d < min_clear:
                    min_clear = min_d
                if is_c:
                    t_evt = t_lo + tau * dt_ov
                    ax = x0_i + tau * (avi.x - x0_i)
                    ay = y0_i + tau * (avi.y - y0_i)
                    bx = x0_j + tau * (avj.x - x0_j)
                    by = y0_j + tau * (avj.y - y0_j)
                    _record_collision(i, j, min_d, t_evt, 0.5 * (ax + bx), 0.5 * (ay + by))

        if min_clear < self.min_obb_clearance_m:
            self.min_obb_clearance_m = min_clear
        return min_clear, events

    def _step_physics_substep(
        self, accel_cmds: Mapping[str, float]
    ) -> tuple[float, list[CollisionEvent]]:
        t_start = self.t
        t_end = round(self.t + self.dt_phys, 10)

        for av in self._active.values():
            av.prev_x = av.x
            av.prev_y = av.y
            av.prev_yaw = av.yaw
            av.prev_t = t_start
            av.prev_active = True

        self._enqueue_arrivals_up_to(t_end)
        newly_spawned = dict(self._try_spawn_from_queues(t_start, t_end))

        finished_ids: list[tuple[str, float]] = []
        for vid, av in self._active.items():
            a_cmd = float(accel_cmds.get(vid, 0.0))
            s_before = av.s
            v_before = av.v
            if vid in newly_spawned:
                t_sp = newly_spawned[vid]
                dt_rem = max(0.0, t_end - t_sp)
                av.prev_x = av.x
                av.prev_y = av.y
                av.prev_yaw = av.yaw
                av.prev_t = t_sp
                av.prev_active = dt_rem > 1e-9
                self._integrate_vehicle(av, a_cmd, dt_rem)
            else:
                self._integrate_vehicle(av, a_cmd, self.dt_phys)

            if av.s >= av.route.total_length - 1e-9:
                ds_rem = max(0.0, av.route.total_length - s_before)
                v_avg = max(0.1, 0.5 * (v_before + av.v))
                dt_used = min(self.dt_phys, ds_rem / v_avg)
                t_fin = (
                    t_start + dt_used
                    if vid not in newly_spawned
                    else min(t_end, newly_spawned[vid] + dt_used)
                )
                finished_ids.append((vid, t_fin))

        finished_peds: list[tuple[str, float]] = []
        if self._ped_manager is not None:
            finished_peds = self._ped_manager.step_substep(
                t_start,
                t_end,
                self._active,
                external_signals=self._external_signals if self.signal_mode == "external" else None,
            )

        # Audit collisions before retiring vehicles/pedestrians that finished during this substep
        sub_clear, sub_cols = self._audit_substep_collisions(t_end)

        if self._ped_manager is not None:
            ped_clear, ped_evts = self._ped_manager.audit_substep_collisions(t_end, self._active)
            if ped_clear < self.min_ped_clearance_m:
                self.min_ped_clearance_m = ped_clear
            if ped_evts:
                self.ped_collision_events.extend(ped_evts)
                for pe in ped_evts:
                    self.ped_colliding_pairs.add((pe.veh_id, pe.ped_id))
            if finished_peds:
                self._ped_manager.retire_finished(finished_peds)

        for vid, t_fin in finished_ids:
            av = self._active.pop(vid)
            depart_delay = max(0.0, av.t_spawn - av.spec.t_arrive)
            total_delay = max(0.0, (t_fin - av.spec.t_arrive) - av.free_flow_time_s)
            self._completed.append(
                VehicleTripRecord(
                    veh_id=vid,
                    t_arrive=av.spec.t_arrive,
                    t_spawn=av.t_spawn,
                    t_finish=t_fin,
                    depart_delay_s=depart_delay,
                    free_flow_time_s=av.free_flow_time_s,
                    total_delay_s=total_delay,
                    was_stopped=av.was_stopped,
                )
            )

        self.t = t_end
        self.substep_count += 1
        return sub_clear, sub_cols

    def step(
        self,
        accel_cmds: Mapping[str, float] | None = None,
        *,
        external_signals: Mapping[str, Mapping[str, str]] | None = None,
    ) -> StepResult:
        """Advance simulator by one control interval `dt_ctrl` (`n_substeps` physics substeps)."""
        cmds = accel_cmds if accel_cmds is not None else {}
        if external_signals is not None:
            self._external_signals = {jid: dict(m) for jid, m in external_signals.items()}

        step_cols: list[CollisionEvent] = []
        step_min_clear = float("inf")
        for _ in range(self.n_substeps):
            sub_c, sub_evts = self._step_physics_substep(cmds)
            if sub_c < step_min_clear:
                step_min_clear = sub_c
            if sub_evts:
                step_cols.extend(sub_evts)

        self.step_count += 1
        if self.record_trace:
            self._append_trace_frame()

        return StepResult(
            t=self.t,
            active_count=len(self._active),
            completed_count=len(self._completed),
            queued_count=self.n_queued,
            step_collisions=tuple(step_cols),
            step_min_clearance_m=step_min_clear,
            done=self.is_done,
        )

    def run(
        self,
        controller_fn: Callable[
            [TrafficSimulator],
            Mapping[str, float]
            | tuple[Mapping[str, float], Mapping[str, Mapping[str, str]] | None],
        ],
        *,
        max_time_s: float | None = None,
    ) -> dict[str, Any]:
        """Run closed-loop simulation until all demand completes or `t >= max_time_s`."""
        base_dur = (
            max(self.demand.duration_s, self.pedestrian_cohort.duration_s)
            if self.pedestrian_cohort is not None
            else self.demand.duration_s
        )
        horizon = float(max_time_s) if max_time_s is not None else (base_dur + 180.0)
        while not self.is_done and self.t < horizon - 1e-9:
            out = controller_fn(self)
            if isinstance(out, tuple) and len(out) == 2:
                cmds, ext_sig = out
                self.step(cmds, external_signals=ext_sig)
            else:
                self.step(out)  # type: ignore[arg-type]
        return self.episode_metrics()

    def _compute_same_lane_leaders(self) -> dict[str, tuple[str | None, float, float]]:
        """Compute physical same-path / cross-stub leader `(id, gap_m, v)` causally up to `r_comm_m`."""
        on_lane: dict[str, list[tuple[float, _ActiveVehicle]]] = {}
        on_mov: dict[str, list[tuple[float, _ActiveVehicle]]] = {}
        movs_from_lane: dict[str, list[tuple[float, str, _ActiveVehicle]]] = {}

        for av in self._active.values():
            seg = av.route.segment_at(av.s)
            s_local = av.s - seg.s_start
            if seg.kind == "lane":
                on_lane.setdefault(seg.seg_id, []).append((s_local, av))
            else:
                on_mov.setdefault(seg.seg_id, []).append((s_local, av))
                mov = self.network.movements.get(seg.seg_id)
                if mov is not None:
                    movs_from_lane.setdefault(mov.from_lane_id, []).append((s_local, seg.seg_id, av))

        for lst in on_lane.values():
            lst.sort(key=lambda pair: pair[0])
        for lst in on_mov.values():
            lst.sort(key=lambda pair: pair[0])
        for lst in movs_from_lane.values():
            lst.sort(key=lambda triple: triple[0])

        leaders: dict[str, tuple[str | None, float, float]] = {}
        r_scan = self.r_comm_m
        for vid, av in self._active.items():
            segs = av.route.segments
            k0 = av.route.segment_index_at(av.s)
            seg0 = segs[k0]
            s_local = av.s - seg0.s_start
            best_id: str | None = None
            best_gap = float("inf")
            best_v = float("inf")

            cur_list = (
                on_lane.get(seg0.seg_id, ()) if seg0.kind == "lane" else on_mov.get(seg0.seg_id, ())
            )
            for s_other, other in cur_list:
                if other.spec.veh_id == vid or s_other <= s_local + 1e-9:
                    continue
                gap = (s_other - s_local) - 0.5 * (av.spec.length_m + other.spec.length_m)
                if gap < best_gap:
                    best_gap, best_id, best_v = gap, other.spec.veh_id, other.v
                break

            if best_id is None:
                for k in range(k0 + 1, len(segs)):
                    seg_k = segs[k]
                    dist_to_seg = float(seg_k.s_start - av.s)
                    is_beyond_immediate = k > k0 + 1
                    if is_beyond_immediate and dist_to_seg > r_scan + 5.0:
                        break
                    if best_id is not None and (
                        dist_to_seg - 0.5 * (av.spec.length_m + 10.0)
                    ) >= best_gap:
                        break

                    seg_occ = (
                        on_lane.get(seg_k.seg_id, ())
                        if seg_k.kind == "lane"
                        else on_mov.get(seg_k.seg_id, ())
                    )
                    for s_other, other in seg_occ:
                        if other.spec.veh_id == vid:
                            continue
                        gap = (dist_to_seg + s_other) - 0.5 * (
                            av.spec.length_m + other.spec.length_m
                        )
                        if is_beyond_immediate and gap > r_scan:
                            break
                        if gap < best_gap:
                            best_gap, best_id, best_v = gap, other.spec.veh_id, other.v
                        break

                    # Also catch diverging turns launched from the preceding lane while their
                    # rear still overlaps our launch zone
                    if seg_k.kind == "movement" and segs[k - 1].kind == "lane":
                        prev_seg = segs[k - 1]
                        for s_other, other_mov_id, other in movs_from_lane.get(
                            prev_seg.seg_id, ()
                        ):
                            if other.spec.veh_id == vid or other_mov_id == seg_k.seg_id:
                                continue
                            cz_div = self.network.conflict_between(seg_k.seg_id, other_mov_id)
                            still_blocking = (
                                (cz_div is not None and s_other <= cz_div.s_exit_b + 0.5)
                                or s_other <= other.spec.length_m + 1.0
                            )
                            if not still_blocking:
                                continue
                            gap = (dist_to_seg + s_other) - 0.5 * (
                                av.spec.length_m + other.spec.length_m
                            )
                            if is_beyond_immediate and gap > r_scan:
                                continue
                            if gap < best_gap:
                                best_gap, best_id, best_v = gap, other.spec.veh_id, other.v
                            break

                    if best_id is not None:
                        break

            leaders[vid] = (best_id, best_gap, best_v if best_id is not None else float("inf"))
        return leaders

    def get_v2v_states(self) -> dict[str, VehicleV2VState]:
        """Extract causal V2V broadcast states for all currently active vehicles."""
        leaders = self._compute_same_lane_leaders()
        conflict_jids = self.network.conflict_junction_ids
        r_comm = self.r_comm_m
        out: dict[str, VehicleV2VState] = {}

        for vid in sorted(self._active.keys()):
            av = self._active[vid]
            spec = av.spec
            segs = av.route.segments
            seg_idx = av.route.segment_index_at(av.s)
            seg = segs[seg_idx]
            next_mov = av.route.next_movement_segment(av.s)
            in_junc = seg.kind == "movement"
            cur_lane_id = seg.seg_id if seg.kind == "lane" else None
            cur_mov_id = seg.seg_id if seg.kind == "movement" else None
            v_lim = min(spec.v_max_mps, seg.speed_limit_mps)

            if next_mov is not None:
                cur_junc = next_mov.junction_id
                up_mov_id = next_mov.seg_id
                turn_intent: TurnClass | Literal["NONE"] = next_mov.turn
                dist_to_junc = float(next_mov.s_start - av.s)
                free_eta = _causal_free_eta(dist_to_junc, av.v, v_lim, spec.a_max_mps2)
                sig_state = self._signal_state_for(cur_junc, up_mov_id, self.t)
            else:
                cur_junc = None
                up_mov_id = None
                turn_intent = "NONE"
                dist_to_junc = float("inf")
                free_eta = float("inf")
                sig_state = "NONE"

            upcoming_refs: list[UpcomingJunctionRef] = []
            seen_jids: set[str] = set()
            for k in range(seg_idx, len(segs)):
                sk = segs[k]
                if sk.kind != "movement" or sk.junction_id is None:
                    continue
                d_k = float(sk.s_start - av.s)
                if d_k > r_comm + 1e-9:
                    break
                jid_k = sk.junction_id
                if jid_k not in conflict_jids or jid_k in seen_jids:
                    continue
                junc_k = self.network.junctions[jid_k]
                if math.hypot(av.x - junc_k.xy[0], av.y - junc_k.xy[1]) <= r_comm + 1e-9:
                    seen_jids.add(jid_k)
                    eta_k = (
                        free_eta
                        if (next_mov is not None and sk is next_mov)
                        else _causal_free_eta(d_k, av.v, v_lim, spec.a_max_mps2)
                    )
                    upcoming_refs.append(
                        UpcomingJunctionRef(
                            junction_id=jid_k,
                            movement_id=sk.seg_id,
                            dist_to_junction=d_k,
                            in_junction=(k == seg_idx),
                            free_eta=eta_k,
                            turn_intent=sk.turn,
                        )
                    )

            lead_id, lead_gap, lead_v = leaders[vid]
            out[vid] = VehicleV2VState(
                id=vid,
                x=av.x,
                y=av.y,
                yaw=av.yaw,
                v=av.v,
                a=av.a,
                s_route=av.s,
                route_length=av.route.total_length,
                route_remaining=max(0.0, av.route.total_length - av.s),
                current_lane_id=cur_lane_id,
                current_movement_id=cur_mov_id,
                in_junction=in_junc,
                current_junction=cur_junc,
                upcoming_movement_id=up_mov_id,
                dist_to_junction=dist_to_junc,
                turn_intent=turn_intent,
                free_eta=free_eta,
                L=spec.length_m,
                W=spec.width_m,
                v_max=spec.v_max_mps,
                a_max=spec.a_max_mps2,
                a_min=spec.a_min_mps2,
                speed_limit=seg.speed_limit_mps,
                signal_state=sig_state,
                leader_id=lead_id,
                leader_gap_m=lead_gap,
                leader_v=lead_v,
                upcoming_junctions=tuple(upcoming_refs),
            )
        return out

    def get_intersection_neighborhoods(
        self,
        *,
        r_comm_m: float | None = None,
        include_exiting: bool = False,
        v2v_states: Mapping[str, VehicleV2VState] | None = None,
    ) -> dict[str, list[VehicleV2VState]]:
        """Group active vehicles within `r_comm_m` of each conflict junction for local inference."""
        radius = self.r_comm_m if r_comm_m is None else float(r_comm_m)
        states = v2v_states if v2v_states is not None else self.get_v2v_states()
        conflict_juncs = self.network.conflict_junctions
        hoods: dict[str, list[VehicleV2VState]] = {j.junction_id: [] for j in conflict_juncs}

        for st in states.values():
            if include_exiting:
                for junc in conflict_juncs:
                    if math.hypot(st.x - junc.xy[0], st.y - junc.xy[1]) <= radius + 1e-9:
                        hoods[junc.junction_id].append(st)
            elif st.upcoming_junctions:
                seen_j: set[str] = set()
                for ref in st.upcoming_junctions:
                    jid = ref.junction_id
                    if jid in hoods and jid not in seen_j:
                        junc = self.network.junctions[jid]
                        if math.hypot(st.x - junc.xy[0], st.y - junc.xy[1]) <= radius + 1e-9:
                            hoods[jid].append(st)
                            seen_j.add(jid)
            else:
                jid = st.current_junction
                if jid is not None and jid in hoods:
                    junc = self.network.junctions[jid]
                    if math.hypot(st.x - junc.xy[0], st.y - junc.xy[1]) <= radius + 1e-9:
                        hoods[jid].append(st)

        for lst in hoods.values():
            lst.sort(key=lambda s: s.id)
        return hoods

    def get_pedestrian_v2x_states(self) -> dict[str, PedestrianV2XState]:
        """Extract causal V2I/V2X crosswalk states for all currently active pedestrians."""
        if self._ped_manager is None:
            return {}
        return self._ped_manager.get_v2x_states(self.t)

    def episode_metrics(self) -> dict[str, Any]:
        """Compute cohort metrics including FIFO depart delay and lower-bound unfinished delay."""
        n_total = len(self.demand.vehicles)
        n_completed = len(self._completed)
        n_active = len(self._active)
        n_queued = self.n_queued
        assert n_completed + n_active + n_queued == n_total, "Vehicle conservation violated!"

        completed_delays = [r.total_delay_s for r in self._completed]
        completed_depart_delays = [r.depart_delay_s for r in self._completed]

        # Lower-bound delay for active and queued vehicles prevents stalling from gaming delay
        all_delays: list[float] = list(completed_delays)
        all_depart_delays: list[float] = list(completed_depart_delays)
        for av in self._active.values():
            rem_ff = av.eval_rem_free_flow(av.s)
            all_delays.append(max(0.0, (self.t - av.spec.t_arrive) + rem_ff - av.free_flow_time_s))
            all_depart_delays.append(max(0.0, av.t_spawn - av.spec.t_arrive))

        for q in self._entry_queues.values():
            for spec in q:
                wait_so_far = max(0.0, self.t - spec.t_arrive)
                all_delays.append(wait_so_far)
                all_depart_delays.append(wait_so_far)

        for idx in range(self._pending_idx, n_total):
            wait_so_far = max(0.0, self.t - self.demand.vehicles[idx].t_arrive)
            all_delays.append(wait_so_far)
            all_depart_delays.append(wait_so_far)

        nonstop_count = sum(1 for r in self._completed if not r.was_stopped)
        throughput_vph = (n_completed / max(self.t, 1e-6)) * 3600.0 if self.t > 0.0 else 0.0

        out: dict[str, Any] = {
            "network_name": self.network.name,
            "cohort_sha256": self.demand.cohort_sha256,
            "seed": self.demand.seed,
            "signal_mode": self.signal_mode,
            "sim_time_s": round(self.t, 4),
            "n_total": n_total,
            "n_completed": n_completed,
            "n_active_end": n_active,
            "n_queued_end": n_queued,
            "completion_rate": n_completed / max(1, n_total),
            "throughput_veh_per_hr": throughput_vph,
            "mean_delay_completed_s": float(np.mean(completed_delays)) if completed_delays else 0.0,
            "p95_delay_completed_s": (
                float(np.percentile(completed_delays, 95)) if completed_delays else 0.0
            ),
            "mean_delay_all_s": float(np.mean(all_delays)) if all_delays else 0.0,
            "p95_delay_all_s": float(np.percentile(all_delays, 95)) if all_delays else 0.0,
            "mean_depart_delay_s": float(np.mean(all_depart_delays)) if all_depart_delays else 0.0,
            "max_depart_delay_s": float(np.max(all_depart_delays)) if all_depart_delays else 0.0,
            "nonstop_rate": nonstop_count / max(1, n_total),
            "nonstop_rate_completed": nonstop_count / max(1, n_completed),
            "collision_pairs": len(self.colliding_pairs),
            "collision_events": len(self.collision_events),
            "min_obb_clearance_m": self.min_obb_clearance_m,
            "teleport_count": self.teleport_count,
            "max_v_violation_mps": self.max_v_violation_mps,
            "max_a_violation_mps2": self.max_a_violation_mps2,
            "max_jerk_violation_mps3": self.max_jerk_violation_mps3,
            "max_friction_violation_mps2": self.max_friction_violation_mps2,
            "curve_auto_brake_steps": self.curve_auto_brake_steps,
            "nan_detected": self.nan_detected,
        }
        if self._ped_manager is not None:
            ped_m = self._ped_manager.metrics(self.t)
            ped_m["ped_collision_events"] = len(self.ped_collision_events)
            ped_m["ped_collision_pairs"] = len(self.ped_colliding_pairs)
            ped_m["min_ped_clearance_m"] = self.min_ped_clearance_m
            out.update(ped_m)
        return out

    def _append_trace_frame(self) -> None:
        v_rows: list[dict[str, Any]] = []
        for vid in sorted(self._active.keys()):
            av = self._active[vid]
            next_mov = av.route.next_movement_segment(av.s)
            v_rows.append(
                {
                    "id": vid,
                    "x": round(av.x, 6),
                    "y": round(av.y, 6),
                    "yaw": round(av.yaw, 6),
                    "v": round(av.v, 6),
                    "a": round(av.a, 6),
                    "L": round(av.spec.length_m, 4),
                    "W": round(av.spec.width_m, 4),
                    "turn": next_mov.turn if next_mov is not None else "NONE",
                    "junction_id": next_mov.junction_id if next_mov is not None else None,
                    "vtype": av.spec.vtype,
                }
            )
        frame: dict[str, Any] = {
            "t": round(self.t, 4),
            "vehicles": v_rows,
            "signal_free": self.signal_mode == "none",
        }
        if self._ped_manager is not None:
            frame["pedestrians"] = self._ped_manager.trace_frame_rows()
        if self.signal_mode == "fixed":
            tls_map: dict[str, str] = {}
            for junc in self.network.intersections:
                if junc.signal_plan is not None:
                    _, state_str, _ = junc.signal_plan.phase_at(self.t)
                    tls_map[junc.junction_id] = state_str
            frame["tls"] = tls_map
        elif self.signal_mode == "external" and self._external_signals:
            frame["tls"] = {
                jid: "".join(m.values()) for jid, m in sorted(self._external_signals.items())
            }
        self._trace_frames.append(frame)

    def export_trace(self) -> dict[str, Any]:
        """Export lossless recorded trace with full-bundle SHA-256 commitment."""
        metrics = self.episode_metrics()
        collisions = [asdict(e) for e in self.collision_events]
        frames = list(self._trace_frames)

        frames_bytes = json.dumps(frames, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        frames_sha256 = hashlib.sha256(frames_bytes).hexdigest()

        bundle: dict[str, Any] = {
            "network_name": self.network.name,
            "seed": self.demand.seed,
            "cohort_sha256": self.demand.cohort_sha256,
            "signal_mode": self.signal_mode,
            "dt_ctrl": self.dt_ctrl,
            "dt_phys": self.dt_phys,
            "metrics": metrics,
            "collisions": collisions,
            "frames": frames,
        }
        if self._ped_manager is not None:
            bundle["ped_cohort_sha256"] = self._ped_manager.cohort.ped_cohort_sha256
            bundle["ped_collisions"] = [asdict(e) for e in self.ped_collision_events]
        bundle_bytes = json.dumps(
            bundle, separators=(",", ":"), sort_keys=True, ensure_ascii=True
        ).encode("utf-8")
        trace_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
        return {
            **bundle,
            "frames_sha256": frames_sha256,
            "trace_sha256": trace_sha256,
        }


__all__ = [
    "CollisionEvent",
    "SignalMode",
    "StepResult",
    "TrafficSimulator",
    "UpcomingJunctionRef",
    "VehicleTripRecord",
    "VehicleV2VState",
]
