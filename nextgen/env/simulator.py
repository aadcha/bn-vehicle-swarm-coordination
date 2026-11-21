"""Continuous 50 Hz 2D traffic physics simulator with zero hidden overrides,
exact unshrunk SAT OBB collision auditing, FIFO entry queue with depart-delay accounting,
causal V2V state extraction, and lossless SHA-256 trace recording.

Pure NumPy + Python stdlib; zero legacy swarm imports.
"""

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
from nextgen.env.network import (
    GRAVITY_MPS2,
    RoadNetwork,
    RouteGeometry,
    TurnClass,
)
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
    """Strictly causal V2V reference to one upcoming conflict junction along a vehicle's route."""

    junction_id: str
    movement_id: str
    dist_to_junction: float
    in_junction: bool
    free_eta: float
    turn_intent: TurnClass | Literal["NONE"] = "NONE"


@dataclass(frozen=True)
class VehicleV2VState:
    """Strictly causal V2V broadcast snapshot of one active vehicle at current time `t`."""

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
    """Exact per-vehicle completion & delay record (including FIFO depart delay)."""

    veh_id: str
    t_arrive: float
    t_spawn: float
    t_finish: float
    depart_delay_s: float
    free_flow_time_s: float
    total_delay_s: float
    was_stopped: bool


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
        s_c = 0.0 if s_query <= 0.0 else (path.total_length if s_query >= path.total_length else s_query)
        n = int(self.v_cap_grid.shape[0])
        if path._uniform_ds > 0.0:
            fidx = s_c / path._uniform_ds
            i0 = int(fidx)
            if i0 >= n - 1:
                return float(self.v_cap_grid[-1])
            alpha = fidx - i0
            return float(self.v_cap_grid[i0]) + alpha * (
                float(self.v_cap_grid[i0 + 1]) - float(self.v_cap_grid[i0])
            )
        return float(np.interp(s_c, path.s, self.v_cap_grid))

    def eval_rem_free_flow(self, s_query: float) -> float:
        path = self.route.path
        s_c = 0.0 if s_query <= 0.0 else (path.total_length if s_query >= path.total_length else s_query)
        return float(np.interp(s_c, path.s, self.rem_ff_grid))


class TrafficSimulator:
    """Clean continuous 50 Hz 2D physics traffic simulator with zero hidden overrides.

    Key guarantees:
    - I-P1: Unshrunk (`shrink = 0.0 m`) SAT OBB collision audit at every 50 Hz substep
      across ALL active vehicle pairs everywhere on the network, with continuous substep
      golden-section refinement for close-call pairs (0% tunneling).
    - I-P2: Zero hidden ROW braking, zero hidden IDM clamping, zero teleports. In
      `signal_mode="none"`, vehicle motion obeys commanded `a_cmd` subject ONLY to hard
      single-vehicle physical bounds `[a_min, a_max]`, jerk, `[0, v_max]`, and tire friction.
    - I-P3: Hard kinematic feasibility enforced at every substep (`0 <= v <= v_max`,
      `a_min <= dv/dt <= a_max`, combined friction circle `sqrt(a_lon^2 + a_lat^2) <= mu_lat * g`).
    - I-R1: Exact SHA-256 demand cohort verification, FIFO spawn queues with strict
      `depart_delay` accounting, and zero silent vehicle drops.
    - I-B2: Refuses to run `signal_mode="fixed"` if any junction has an invalid `SignalPlan`.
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
            raise ValueError(f"dt_ctrl ({dt_ctrl}) must be an integer multiple of dt_phys ({dt_phys}).")
        if signal_mode not in ("none", "fixed", "external"):
            raise ValueError(f"Invalid signal_mode: {signal_mode!r}")
        if not demand.verify_integrity():
            raise ValueError("DemandCohort SHA-256 integrity verification failed!")

        if signal_mode == "fixed":
            for junc in network.intersections:
                if junc.signal_plan is not None and not junc.signal_plan.is_valid:
                    raise ValueError(
                        f"Refusing to run signal_mode='fixed' with invalid SignalPlan at "
                        f"{junc.junction_id!r} (I-B2): {junc.signal_plan.validation_errors[:3]}"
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

        # Pre-build route geometries & kinematic speed profiles for all vehicles in demand
        self._precomputed: dict[str, tuple[RouteGeometry, np.ndarray, np.ndarray, float]] = {}
        for spec in self.demand.vehicles:
            geom = self.network.build_route_geometry(spec.route_lane_ids)
            v_cap, rem_ff, t_ff = geom.compute_free_flow_times(
                spec.v_max_mps, spec.a_max_mps2, spec.a_min_mps2, spec.mu_lat
            )
            self._precomputed[spec.veh_id] = (geom, v_cap, rem_ff, t_ff)

        # Mutable episode state initialized by reset()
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

        # Kinematic feasibility audit telemetry (I-P3)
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

        # Process any t == 0.0 arrivals immediately so initial state at t=0 is populated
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
        """Attempt FIFO spawns on all entry lanes for substep `[t_start, t_end]`.

        Returns list of `(veh_id, t_spawn)` for newly spawned vehicles.
        """
        spawned: list[tuple[str, float]] = []
        for origin_lane_id, q in self._entry_queues.items():
            if not q:
                continue
            spec = q[0]
            trailing = self._entry_lane_trailing_vehicle(origin_lane_id)
            geom, v_cap, rem_ff, t_ff = self._precomputed[spec.veh_id]
            v_cap_0 = float(v_cap[0])

            if trailing is not None:
                # Compute exact bumper-to-bumper clearance from entry point s=0
                if trailing.route.lane_ids[0] == origin_lane_id:
                    s_lead = trailing.s
                else:
                    seg = trailing.route.segment_at(trailing.s)
                    s_lead = trailing.s - seg.s_start
                min_cc = 0.5 * (spec.length_m + trailing.spec.length_m) + self.spawn_clear_gap_m
                if s_lead < min_cc - 1e-9:
                    continue
                d_gap = s_lead - 0.5 * (spec.length_m + trailing.spec.length_m)
                # Physically safe entry speed matching leader queue (policy-agnostic!)
                v_safe = math.sqrt(
                    max(0.0, trailing.v * trailing.v + 2.0 * 2.5 * max(0.0, d_gap - self.spawn_clear_gap_m))
                )
                v_init = min(v_cap_0, v_safe)
            else:
                v_init = v_cap_0

            if self.enforce_jerk and v_init > 0.0:
                v_init = min(v_init, self._jerk_feasible_spawn_speed(spec, geom, v_cap, v_init))

            # Exact continuous spawn timestamp within [t_start, t_end]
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
        # signal_mode == "external"
        j_map = self._external_signals.get(junction_id)
        if j_map is None:
            return "G"
        return j_map.get(movement_id, "G")

    def _jerk_ramp_check(
        self,
        spec: VehicleSpec,
        geom: RouteGeometry,
        v_cap_grid: np.ndarray,
        s0: float,
        v0: float,
        a0: float,
        dt_step: float,
    ) -> tuple[bool, bool]:
        """Exact dense `dt_step`-synchronized rollout checking every `v_cap_grid` knot.

        Verifies that starting from `(s0, v0, a0)` and ramping acceleration at `-j_max`
        down to `-a_brake_env` keeps speed strictly `<= v_cap(s)` across EVERY polyline
        knot along the ramp (preventing overshooting narrow sharp SUMO curvature dips).
        """
        s_grid = geom.path.s
        n_grid = int(s_grid.shape[0])
        ds_u = geom.path._uniform_ds
        total_len = geom.total_length
        v_max = spec.v_max_mps
        j_max = spec.j_max_mps3
        a_brake_env = max(0.5, min(0.55 * abs(spec.a_min_mps2), 0.55 * spec.mu_lat * GRAVITY_MPS2))

        # Immediate v_cap check at s0
        def _eval_cap(sq: float) -> float:
            if sq <= 0.0:
                return float(v_cap_grid[0])
            if sq >= total_len:
                return float(v_cap_grid[-1])
            if ds_u > 0.0:
                f = sq / ds_u
                i0 = int(f)
                if i0 >= n_grid - 1:
                    return float(v_cap_grid[-1])
                al = f - i0
                return float(v_cap_grid[i0]) + al * (float(v_cap_grid[i0 + 1]) - float(v_cap_grid[i0]))
            return float(np.interp(sq, s_grid, v_cap_grid))

        vc0 = min(v_max, _eval_cap(s0))
        if v0 > vc0 + 1e-9:
            return False, vc0 < v_max - 1e-6

        # Smooth ramp into v_max ceiling when accelerating
        if a0 > 1e-9:
            t_z = a0 / j_max
            if v0 + 0.5 * a0 * t_z > v_max + 1e-9:
                return False, False

        if a0 <= -a_brake_env + 1e-9:
            return True, False

        # O(1) fast path: if no curve/speed-limit drop anywhere in ramp horizon, unconditionally safe!
        t_r = (a0 + a_brake_env) / j_max
        d_ub = v0 * t_r + 0.5 * max(0.0, a0) * t_r * t_r + 1.0
        s_hi = min(total_len, s0 + d_ub)
        if ds_u > 0.0:
            i_lo = max(0, min(n_grid - 1, int(s0 / ds_u)))
            i_hi = max(i_lo, min(n_grid - 1, int(math.ceil(s_hi / ds_u))))
        else:
            i_lo = max(0, int(np.searchsorted(s_grid, s0, side="left")) - 1)
            i_hi = min(n_grid - 1, int(np.searchsorted(s_grid, s_hi, side="right")))
        if float(v_cap_grid[i_lo : i_hi + 1].min()) >= v_max - 1e-6:
            return True, False

        # Dense synchronized rollout checking EVERY grid knot swept in each dt_step
        su = s0
        vu = v0
        au = a0
        dt_p = max(0.005, min(self.dt_phys, dt_step))
        while au > -a_brake_env + 1e-9 and vu > 1e-9 and su < total_len:
            a_nxt = max(-a_brake_env, au - j_max * dt_p)
            v_nxt = max(0.0, vu + a_nxt * dt_p)
            s_nxt = min(total_len, su + 0.5 * (vu + v_nxt) * dt_p)
            # Check all grid knots strictly inside [su, s_nxt]
            if ds_u > 0.0:
                k0 = max(0, int(math.ceil(su / ds_u)))
                k1 = min(n_grid - 1, int(s_nxt / ds_u))
            else:
                k0 = int(np.searchsorted(s_grid, su, side="left"))
                k1 = int(np.searchsorted(s_grid, s_nxt, side="right")) - 1
            ds_seg = s_nxt - su
            for k in range(k0, k1 + 1):
                sk = float(s_grid[k])
                frac = (sk - su) / ds_seg if ds_seg > 1e-12 else 1.0
                v_at_k = vu + frac * (v_nxt - vu)
                vck = min(v_max, float(v_cap_grid[k]))
                if v_at_k > vck + 1e-9:
                    return False, vck < v_max - 1e-6
            vc_end = min(v_max, _eval_cap(s_nxt))
            if v_nxt > vc_end + 1e-9:
                return False, vc_end < v_max - 1e-6
            su, vu, au = s_nxt, v_nxt, a_nxt
        return True, False

    def _friction_jerk_release_check(
        self,
        spec: VehicleSpec,
        geom: RouteGeometry,
        s0: float,
        v0: float,
        a0: float,
        dt_step: float,
    ) -> bool:
        """Verify hard braking `a0 < 0` can release at `+j_max` inside combined tire friction circle.

        Single-vehicle kinematic check (symmetric twin of `_jerk_ramp_check`): guarantees that a
        vehicle braking hard while entering a sharp OSM curve vertex smoothly releases longitudinal
        deceleration into `sqrt(a_lon^2 + a_lat^2) <= mu_lat * g` without exceeding `j_max`.
        """
        mu_g = spec.mu_lat * GRAVITY_MPS2
        a_safe_floor = -0.55 * mu_g
        if a0 >= a_safe_floor - 1e-9 or v0 <= 1e-6:
            return True

        s_grid = geom.path.s
        kappa_grid = geom.path.kappa
        n_grid = int(s_grid.shape[0])
        ds_u = geom.path._uniform_ds
        total_len = geom.total_length
        j_max = spec.j_max_mps3

        # Immediate combined friction check at s0
        _, _, _, k0_val = geom.path.eval_scalar(s0)
        if math.hypot(a0, v0 * v0 * abs(k0_val)) > mu_g - 1e-5:
            return False

        # O(1) fast path: if peak curvature in the jerk-release horizon fits inside friction circle
        t_rel = max(0.0, (a_safe_floor - a0) / j_max) + dt_step
        s_hi = min(total_len, s0 + v0 * t_rel + 0.5)
        if ds_u > 0.0:
            i_lo = max(0, min(n_grid - 1, int(s0 / ds_u)))
            i_hi = max(i_lo, min(n_grid - 1, int(math.ceil(s_hi / ds_u))))
        else:
            i_lo = max(0, int(np.searchsorted(s_grid, s0, side="left")) - 1)
            i_hi = min(n_grid - 1, int(np.searchsorted(s_grid, s_hi, side="right")))
        k_peak = float(np.max(np.abs(kappa_grid[i_lo : i_hi + 1])))
        if math.hypot(a0, v0 * v0 * k_peak) <= mu_g - 1e-4:
            return True

        # Dense dt_phys rollout ramping braking upward at +j_max toward 0.0
        su = s0
        vu = v0
        au = a0
        dt_p = max(0.005, min(self.dt_phys, dt_step))
        while au < a_safe_floor - 1e-9 and vu > 1e-6 and su < total_len:
            a_nxt = min(0.0, au + j_max * dt_p)
            v_nxt = max(0.0, vu + a_nxt * dt_p)
            s_nxt = min(total_len, su + 0.5 * (vu + v_nxt) * dt_p)
            if ds_u > 0.0:
                k0 = max(0, int(math.ceil(su / ds_u)))
                k1 = min(n_grid - 1, int(s_nxt / ds_u))
            else:
                k0 = int(np.searchsorted(s_grid, su, side="left"))
                k1 = int(np.searchsorted(s_grid, s_nxt, side="right")) - 1
            ds_seg = s_nxt - su
            for k in range(k0, k1 + 1):
                sk = float(s_grid[k])
                frac = (sk - su) / ds_seg if ds_seg > 1e-12 else 1.0
                v_at_k = vu + frac * (v_nxt - vu)
                if math.hypot(a_nxt, v_at_k * v_at_k * abs(float(kappa_grid[k]))) > mu_g - 1e-5:
                    return False
            _, _, _, k_end = geom.path.eval_scalar(s_nxt)
            if math.hypot(a_nxt, v_nxt * v_nxt * abs(k_end)) > mu_g - 1e-5:
                return False
            su, vu, au = s_nxt, v_nxt, a_nxt
        return True

    def _jerk_feasible_spawn_speed(
        self,
        spec: VehicleSpec,
        geom: RouteGeometry,
        v_cap_grid: np.ndarray,
        v_cand: float,
    ) -> float:
        """Ensure initial spawn speed with `a_0 = 0` is strictly jerk-recoverable on curved entries."""
        ok, _ = self._jerk_ramp_check(spec, geom, v_cap_grid, 0.0, v_cand, 0.0, self.dt_phys)
        if ok:
            return v_cand
        lo, hi = 0.0, v_cand
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            ok_m, _ = self._jerk_ramp_check(spec, geom, v_cap_grid, 0.0, mid, 0.0, self.dt_phys)
            if ok_m:
                lo = mid
            else:
                hi = mid
        return lo

    def _integrate_vehicle(self, av: _ActiveVehicle, a_cmd: float, dt_step: float) -> None:
        """Pure single-vehicle 2D curvilinear-bicycle physics update over `dt_step`.

        ZERO interactions with other vehicles or signals. Clamps ONLY to hard physical
        limits `[a_min, a_max]`, jerk (`j_max`), `[0, v_max]`, road speed/curvature
        friction envelope, and combined tire friction circle `sqrt(a_lon^2 + a_lat^2) <= mu_lat * g`.
        """
        if dt_step <= 1e-12:
            return
        if not math.isfinite(a_cmd):
            self.nan_detected = True
            raise ValueError(f"Non-finite acceleration command {a_cmd} for vehicle {av.spec.veh_id}.")

        spec = av.spec
        v_prev = av.v
        a_prev = av.a
        a_target = max(spec.a_min_mps2, min(spec.a_max_mps2, float(a_cmd)))

        # Apply optional jerk limit to controller command
        if self.enforce_jerk:
            max_da = spec.j_max_mps3 * dt_step
            a_jerk_lo = max(spec.a_min_mps2, a_prev - max_da)
            a_jerk_hi = min(spec.a_max_mps2, a_prev + max_da)
            a_cmd_eff = max(a_jerk_lo, min(a_jerk_hi, a_target))
        else:
            a_jerk_lo = spec.a_min_mps2
            a_jerk_hi = spec.a_max_mps2
            a_cmd_eff = a_target

        # Evaluate local + lookahead curvature for strict combined friction circle bound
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

        # Check single-vehicle physical speed & curve-friction ceiling v_cap(s)
        if self.enforce_jerk:
            def _is_jerk_recoverable(a_try: float) -> tuple[bool, bool]:
                v1 = max(0.0, v_prev + a_try * dt_step)
                s1 = av.s + 0.5 * (v_prev + v1) * dt_step
                return self._jerk_ramp_check(spec, av.route, av.v_cap_grid, s1, v1, a_try, dt_step)

            ok_now, hit_curve = _is_jerk_recoverable(a)
            if not ok_now:
                if hit_curve:
                    self.curve_auto_brake_steps += 1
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

            # Symmetric single-vehicle friction-circle jerk-release check when braking hard into sharp curves
            if a < -0.55 * mu_g and v_prev > 1e-6:
                def _is_fric_release_ok(a_try: float) -> bool:
                    v1 = max(0.0, v_prev + a_try * dt_step)
                    s1 = av.s + 0.5 * (v_prev + v1) * dt_step
                    return self._friction_jerk_release_check(spec, av.route, s1, v1, a_try, dt_step)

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
                    self.curve_auto_brake_steps += 1
                a_req = (v_cap_next - v_prev) / dt_step
                a = max(a_lo, min(a_hi, a_req))
                v_chk = max(0.0, min(spec.v_max_mps, v_prev + a * dt_step))
                s_chk = av.s + 0.5 * (v_prev + v_chk) * dt_step
                v_cap_chk = min(spec.v_max_mps, av.eval_v_cap(av.s), av.eval_v_cap(s_chk))
                if v_chk > v_cap_chk + 1e-12:
                    a = max(a_lo, min(a_hi, (v_cap_chk - v_prev) / dt_step))

        v_next = max(0.0, min(spec.v_max_mps, v_prev + a * dt_step))
        a_real = (v_next - v_prev) / dt_step
        s_next = av.s + 0.5 * (v_prev + v_next) * dt_step
        x_next, y_next, yaw_next, kappa_next = av.route.path.eval_scalar(s_next)

        # Post-step combined friction circle verification (guarantees hypot(a_lon, a_lat) <= mu * g)
        a_lat_next = v_next * v_next * abs(kappa_next)
        if math.hypot(a_real, a_lat_next) > mu_g:
            a_fric_tight = math.sqrt(max(0.0, mu_g * mu_g - min(a_lat_next, mu_g) ** 2))
            a_clamped = max(spec.a_min_mps2, -a_fric_tight, min(spec.a_max_mps2, a_fric_tight, a_real))
            v_next = max(0.0, min(spec.v_max_mps, v_prev + a_clamped * dt_step))
            a_real = (v_next - v_prev) / dt_step
            s_next = av.s + 0.5 * (v_prev + v_next) * dt_step
            x_next, y_next, yaw_next, kappa_next = av.route.path.eval_scalar(s_next)
            a_lat_next = v_next * v_next * abs(kappa_next)

        # Kinematic feasibility telemetry (I-P3)
        if not (
            math.isfinite(x_next)
            and math.isfinite(y_next)
            and math.isfinite(yaw_next)
            and math.isfinite(v_next)
            and math.isfinite(a_real)
        ):
            self.nan_detected = True
            raise RuntimeError(f"NaN/Inf detected in physics integration for {spec.veh_id}.")

        self.max_v_violation_mps = max(self.max_v_violation_mps, v_next - spec.v_max_mps, -v_next)
        self.max_a_violation_mps2 = max(
            self.max_a_violation_mps2, a_real - spec.a_max_mps2, spec.a_min_mps2 - a_real
        )
        if self.enforce_jerk and v_prev > 1e-6 and v_next > 1e-6:
            jerk_abs = abs(a_real - a_prev) / dt_step
            self.max_jerk_violation_mps3 = max(self.max_jerk_violation_mps3, jerk_abs - spec.j_max_mps3)
        self.max_friction_violation_mps2 = max(
            self.max_friction_violation_mps2, math.hypot(a_real, a_lat_next) - mu_g
        )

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

    def _audit_substep_collisions(self, t_sub_start: float, t_sub_end: float) -> tuple[float, list[CollisionEvent]]:
        """Run exact unshrunk 2D SAT OBB check across ALL active vehicles + continuous refinement."""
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

        def _record_collision(i: int, j: int, signed_d: float, t_evt: float, cx: float, cy: float) -> None:
            avi, avj = vehs[i], vehs[j]
            vi, vj = (avi.spec.veh_id, avj.spec.veh_id) if avi.spec.veh_id < avj.spec.veh_id else (avj.spec.veh_id, avi.spec.veh_id)
            seg_i = avi.route.segment_at(avi.s)
            seg_j = avj.route.segment_at(avj.s)
            in_junc = (seg_i.kind == "movement") or (seg_j.kind == "movement")
            junc_id: str | None = None
            if seg_i.kind == "movement":
                junc_id = seg_i.junction_id
            elif seg_j.kind == "movement":
                junc_id = seg_j.junction_id
            else:
                # Check proximity to any real intersection box
                for junc in self.network.intersections:
                    if math.hypot(cx - junc.xy[0], cy - junc.xy[1]) <= junc.radius_m + 1.0:
                        in_junc = True
                        junc_id = junc.junction_id
                        break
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

        # Continuous substep refinement for any near-miss pair that could have grazed in [t_lo, t_end]
        if self.continuous_obb_refinement:
            a_bounds = np.array(
                [max(abs(av.spec.a_max_mps2), abs(av.spec.a_min_mps2)) for av in vehs], dtype=np.float64
            )
            half_diag = 0.5 * np.hypot(lengths, widths)
            ii, jj = np.triu_indices(n, k=1)
            dist = np.hypot(centers[jj, 0] - centers[ii, 0], centers[jj, 1] - centers[ii, 1])
            lb = dist - (half_diag[ii] + half_diag[jj])
            # Conservative worst-case opposing/oblique separation bound over dt_phys
            sweep_margin = (
                1.05 * (speeds[ii] + speeds[jj]) * self.dt_phys
                + 0.5 * (a_bounds[ii] + a_bounds[jj]) * (self.dt_phys * self.dt_phys)
                + 0.50
            )
            near_mask = lb < sweep_margin
            if np.any(near_mask):
                for k in np.nonzero(near_mask)[0]:
                    i, j = int(ii[k]), int(jj[k])
                    if (i, j) in collided_indices:
                        continue
                    avi, avj = vehs[i], vehs[j]
                    if not (avi.prev_active and avj.prev_active):
                        continue
                    # Synchronize time window to overlap [max(prev_t_i, prev_t_j), t_sub_end]
                    t_lo = max(avi.prev_t, avj.prev_t)
                    dt_ov = t_sub_end - t_lo
                    if dt_ov <= 1e-12:
                        continue

                    dt_i = t_sub_end - avi.prev_t
                    u_i = (t_lo - avi.prev_t) / dt_i if dt_i > 1e-12 else 0.0
                    x0_i = avi.prev_x + u_i * (avi.x - avi.prev_x)
                    y0_i = avi.prev_y + u_i * (avi.y - avi.prev_y)
                    yaw0_i = avi.prev_yaw + u_i * float(wrap_angle(avi.yaw - avi.prev_yaw))

                    dt_j = t_sub_end - avj.prev_t
                    u_j = (t_lo - avj.prev_t) / dt_j if dt_j > 1e-12 else 0.0
                    x0_j = avj.prev_x + u_j * (avj.x - avj.prev_x)
                    y0_j = avj.prev_y + u_j * (avj.y - avj.prev_y)
                    yaw0_j = avj.prev_yaw + u_j * float(wrap_angle(avj.yaw - avj.prev_yaw))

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

        # Snapshot pre-step poses & timestamps for synchronized continuous substep collision refinement
        for av in self._active.values():
            av.prev_x = av.x
            av.prev_y = av.y
            av.prev_yaw = av.yaw
            av.prev_t = t_start
            av.prev_active = True

        # Enqueue arrivals up to t_end and attempt FIFO spawns
        self._enqueue_arrivals_up_to(t_end)
        newly_spawned = dict(self._try_spawn_from_queues(t_start, t_end))

        # Integrate every active vehicle cleanly with zero simulator overrides
        finished_ids: list[tuple[str, float]] = []
        for vid, av in self._active.items():
            a_cmd = float(accel_cmds.get(vid, 0.0))
            if vid in newly_spawned:
                t_sp = newly_spawned[vid]
                dt_rem = max(0.0, t_end - t_sp)
                av.prev_x = av.x
                av.prev_y = av.y
                av.prev_yaw = av.yaw
                av.prev_t = t_sp
                av.prev_active = dt_rem > 1e-9
                s_before = av.s
                v_before = av.v
                self._integrate_vehicle(av, a_cmd, dt_rem)
            else:
                s_before = av.s
                v_before = av.v
                self._integrate_vehicle(av, a_cmd, self.dt_phys)

            if av.s >= av.route.total_length - 1e-9:
                ds_rem = max(0.0, av.route.total_length - s_before)
                v_avg = max(0.1, 0.5 * (v_before + av.v))
                dt_used = min(self.dt_phys, ds_rem / v_avg)
                t_fin = t_start + dt_used if vid not in newly_spawned else min(t_end, newly_spawned[vid] + dt_used)
                finished_ids.append((vid, t_fin))

        # Update crosswalk pedestrians at 50 Hz (zero-overhead when pedestrian_cohort is None)
        finished_peds: list[tuple[str, float]] = []
        if self._ped_manager is not None:
            finished_peds = self._ped_manager.step_substep(
                t_start,
                t_end,
                self._active,
                external_signals=self._external_signals if self.signal_mode == "external" else None,
            )

        # Strict 50 Hz unshrunk OBB collision audit across ALL active vehicles before retiring finished ones
        sub_clear, sub_cols = self._audit_substep_collisions(t_start, t_end)

        # Strict 50 Hz unshrunk OBB-circle collision audit across ALL active (vehicle, pedestrian) pairs (I-P1)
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

        # Retire completed vehicles with exact depart-delay & total-delay accounting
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
        controller_fn: Callable[[TrafficSimulator], Mapping[str, float] | tuple[Mapping[str, float], Mapping[str, Mapping[str, str]] | None]],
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

    # =========================================================================
    # Causal V2V Broadcast State & Intersection Neighborhood Extraction
    # =========================================================================

    def _compute_same_lane_leaders(self) -> dict[str, tuple[str | None, float, float]]:
        """Compute physical same-path / cross-stub leader `(id, gap_m, v)` causally up to `r_comm_m`."""
        # Group active vehicles by current lane or movement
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

            # 1. Vehicles ahead on the exact same current segment (lane or movement)
            cur_list = on_lane.get(seg0.seg_id, ()) if seg0.kind == "lane" else on_mov.get(seg0.seg_id, ())
            for s_other, other in cur_list:
                if other.spec.veh_id == vid or s_other <= s_local + 1e-9:
                    continue
                gap = (s_other - s_local) - 0.5 * (av.spec.length_m + other.spec.length_m)
                if gap < best_gap:
                    best_gap = gap
                    best_id = other.spec.veh_id
                    best_v = other.v
                break

            # 2. Scan forward along ego's route across lane -> movement -> short stub -> next movement up to R_comm
            if best_id is None:
                n_segs = len(segs)
                for k in range(k0 + 1, n_segs):
                    seg_k = segs[k]
                    dist_to_seg = float(seg_k.s_start - av.s)
                    is_beyond_immediate = k > k0 + 1
                    if is_beyond_immediate and dist_to_seg > r_scan + 5.0:
                        break
                    if best_id is not None and (dist_to_seg - 0.5 * (av.spec.length_m + 10.0)) >= best_gap:
                        break

                    if seg_k.kind == "lane":
                        for s_other, other in on_lane.get(seg_k.seg_id, ()):
                            if other.spec.veh_id == vid:
                                continue
                            gap = (dist_to_seg + s_other) - 0.5 * (av.spec.length_m + other.spec.length_m)
                            if is_beyond_immediate and gap > r_scan:
                                break
                            if gap < best_gap:
                                best_gap = gap
                                best_id = other.spec.veh_id
                                best_v = other.v
                            break
                    else:
                        # Movement segment: check exact same movement first
                        for s_other, other in on_mov.get(seg_k.seg_id, ()):
                            if other.spec.veh_id == vid:
                                continue
                            gap = (dist_to_seg + s_other) - 0.5 * (av.spec.length_m + other.spec.length_m)
                            if is_beyond_immediate and gap > r_scan:
                                break
                            if gap < best_gap:
                                best_gap = gap
                                best_id = other.spec.veh_id
                                best_v = other.v
                            break

                        # Also check diverging movements launching from the preceding approach lane
                        # while those vehicles still overlap our launch/diverging zone
                        prev_seg = segs[k - 1]
                        if prev_seg.kind == "lane":
                            for s_other, other_mov_id, other in movs_from_lane.get(prev_seg.seg_id, ()):
                                if other.spec.veh_id == vid or other_mov_id == seg_k.seg_id:
                                    continue
                                cz_div = self.network.conflict_between(seg_k.seg_id, other_mov_id)
                                still_blocking = (
                                    (cz_div is not None and s_other <= cz_div.s_exit_b + 0.5)
                                    or s_other <= other.spec.length_m + 1.0
                                )
                                if not still_blocking:
                                    continue
                                gap = (dist_to_seg + s_other) - 0.5 * (av.spec.length_m + other.spec.length_m)
                                if is_beyond_immediate and gap > r_scan:
                                    continue
                                if gap < best_gap:
                                    best_gap = gap
                                    best_id = other.spec.veh_id
                                    best_v = other.v
                                break

                    if best_id is not None:
                        break

            leaders[vid] = (best_id, best_gap, best_v if best_id is not None else float("inf"))
        return leaders

    def get_v2v_states(self) -> dict[str, VehicleV2VState]:
        """Extract strictly causal V2V broadcast states for all currently active vehicles."""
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

            def _causal_eta(dist_m: float) -> float:
                if dist_m <= 0.0:
                    return 0.0
                v_lim = min(spec.v_max_mps, seg.speed_limit_mps)
                v0 = min(av.v, v_lim)
                d_acc = max(0.0, (v_lim * v_lim - v0 * v0) / (2.0 * spec.a_max_mps2))
                if dist_m <= d_acc:
                    v_end = math.sqrt(v0 * v0 + 2.0 * spec.a_max_mps2 * dist_m)
                    return (v_end - v0) / spec.a_max_mps2
                return (v_lim - v0) / spec.a_max_mps2 + (dist_m - d_acc) / max(0.5, v_lim)

            if next_mov is not None:
                cur_junc = next_mov.junction_id
                up_mov_id = next_mov.seg_id
                turn_intent: TurnClass | Literal["NONE"] = next_mov.turn
                dist_to_junc = float(next_mov.s_start - av.s)
                free_eta = _causal_eta(dist_to_junc)
                sig_state = self._signal_state_for(cur_junc, up_mov_id, self.t)
            else:
                cur_junc = None
                up_mov_id = None
                turn_intent = "NONE"
                dist_to_junc = float("inf")
                free_eta = float("inf")
                sig_state = "NONE"

            # Causal list of all upcoming conflict junctions along ego's known route within R_comm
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
                    is_cur_mov = (k == seg_idx)
                    eta_k = free_eta if (next_mov is not None and sk is next_mov) else _causal_eta(d_k)
                    upcoming_refs.append(
                        UpcomingJunctionRef(
                            junction_id=jid_k,
                            movement_id=sk.seg_id,
                            dist_to_junction=d_k,
                            in_junction=is_cur_mov,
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
        """Group active vehicles within `r_comm_m` of every conflict junction for local DBN inference."""
        radius = self.r_comm_m if r_comm_m is None else float(r_comm_m)
        states = v2v_states if v2v_states is not None else self.get_v2v_states()
        conflict_juncs = self.network.conflict_junctions
        hoods: dict[str, list[VehicleV2VState]] = {
            j.junction_id: [] for j in conflict_juncs
        }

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
        """Extract strictly causal V2I/V2X crosswalk states for all currently active pedestrians."""
        if self._ped_manager is None:
            return {}
        return self._ped_manager.get_v2x_states(self.t)

    # =========================================================================
    # Episode Metrics & Lossless SHA-256 Trace Export
    # =========================================================================

    def episode_metrics(self) -> dict[str, Any]:
        """Compute complete, un-gamed cohort metrics (including depart delay & unfinished cars)."""
        n_total = len(self.demand.vehicles)
        n_completed = len(self._completed)
        n_active = len(self._active)
        n_queued = self.n_queued
        assert n_completed + n_active + n_queued == n_total, "Vehicle conservation violated!"

        completed_delays = [r.total_delay_s for r in self._completed]
        completed_depart_delays = [r.depart_delay_s for r in self._completed]

        # Lower-bound delay for every vehicle (completed + active + queued) so stalling never games delay
        all_delays: list[float] = list(completed_delays)
        all_depart_delays: list[float] = list(completed_depart_delays)
        for av in self._active.values():
            rem_ff = av.eval_rem_free_flow(av.s)
            lb_delay = max(0.0, (self.t - av.spec.t_arrive) + rem_ff - av.free_flow_time_s)
            all_delays.append(lb_delay)
            all_depart_delays.append(max(0.0, av.t_spawn - av.spec.t_arrive))

        for q in self._entry_queues.values():
            for spec in q:
                wait_so_far = max(0.0, self.t - spec.t_arrive)
                all_delays.append(wait_so_far)
                all_depart_delays.append(wait_so_far)

        for idx in range(self._pending_idx, n_total):
            spec = self.demand.vehicles[idx]
            wait_so_far = max(0.0, self.t - spec.t_arrive)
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
            "p95_delay_completed_s": float(np.percentile(completed_delays, 95)) if completed_delays else 0.0,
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
        """Export lossless recorded trace with full-bundle SHA-256 commitment (I-V1, I-V2)."""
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
        bundle_bytes = json.dumps(bundle, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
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
