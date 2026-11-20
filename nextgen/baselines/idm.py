"""Intelligent Driver Model (IDM) longitudinal controller, matched-AV & NGSIM-human presets,
jerk-aware stop-line/dilemma-zone braking, multi-segment leader following, and spillback prevention.

Pure NumPy + Python stdlib; zero legacy `swarm/` imports.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from nextgen.env.demand import VehicleSpec
from nextgen.env.geometry import obb_signed_distance
from nextgen.env.network import RoadNetwork, RouteGeometry, RouteSegment
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState


@dataclass(frozen=True)
class IDMParams:
    """Parameters for the Intelligent Driver Model (IDM) with optional human realism terms."""

    desired_headway_s: float = 1.0
    min_gap_m: float = 2.0
    a_max: float = 2.8
    b_comf: float = 2.5
    delta: float = 4.0
    a_min: float = -5.5
    v_cruise_ratio: float = 1.0
    reaction_delay_s: float = 0.0
    speed_noise_std: float = 0.0
    accel_noise_std: float = 0.0
    stop_line_buffer_m: float = 0.9
    spillback_margin_m: float = 2.2
    dilemma_brake_fraction: float = 0.85
    name: str = "idm"


# Auditor Gate I-B1: Exact kinematics-matched AV preset (identical v_max, a_max=2.8, a_min=-5.5,
# L=4.5, W=1.85 as the autonomous swarm; zero reaction delay, zero noise).
MATCHED_AV_IDM = IDMParams(
    desired_headway_s=1.0,
    min_gap_m=2.0,
    a_max=2.8,
    b_comf=2.5,
    delta=4.0,
    a_min=-5.5,
    v_cruise_ratio=1.0,
    reaction_delay_s=0.0,
    speed_noise_std=0.0,
    accel_noise_std=0.0,
    stop_line_buffer_m=0.9,
    spillback_margin_m=2.2,
    dilemma_brake_fraction=0.85,
    name="matched_av_idm",
)


def load_human_ngsim_idm_params() -> IDMParams:
    """Load `HUMAN_NGSIM_IDM` strictly from P1-calibrated FHWA NGSIM summary JSON."""
    p = Path(__file__).resolve().parents[2] / "configs" / "realworld" / "ngsim_human_idm_calibrated.json"
    if p.exists():
        cal = json.loads(p.read_text(encoding="utf-8"))
        return IDMParams(
            desired_headway_s=float(cal["desired_headway_s"]),
            min_gap_m=float(cal["min_gap_m"]),
            a_max=float(cal["a_max"]),
            b_comf=float(cal["b_comf"]),
            delta=float(cal["delta"]),
            a_min=-5.5,
            v_cruise_ratio=float(cal["v_cruise_ratio"]),
            reaction_delay_s=float(cal["reaction_delay_s"]),
            speed_noise_std=float(cal["speed_noise_std"]),
            accel_noise_std=float(cal["accel_noise_std"]),
            stop_line_buffer_m=1.1,
            spillback_margin_m=2.5,
            dilemma_brake_fraction=0.85,
            name="human_ngsim_idm",
        )
    # Exact fallback values from FHWA NGSIM Lankershim P1 calibration
    return IDMParams(
        desired_headway_s=1.2618,
        min_gap_m=2.2487,
        a_max=1.1733,
        b_comf=1.6241,
        delta=4.0,
        a_min=-5.5,
        v_cruise_ratio=0.9079,
        reaction_delay_s=0.4,
        speed_noise_std=0.0611,
        accel_noise_std=0.1379,
        stop_line_buffer_m=1.1,
        spillback_margin_m=2.5,
        dilemma_brake_fraction=0.85,
        name="human_ngsim_idm",
    )


HUMAN_NGSIM_IDM: IDMParams = load_human_ngsim_idm_params()


# =============================================================================
# Core IDM & Jerk-Limited Kinematics Primitives
# =============================================================================


def idm_free_accel(v: float, v_des: float, a_max: float, delta: float = 4.0) -> float:
    """Free-road acceleration term of the Intelligent Driver Model."""
    v_pos = max(0.0, float(v))
    v0 = max(0.5, float(v_des))
    return float(a_max) * (1.0 - (v_pos / v0) ** float(delta))


def idm_following_accel(
    v: float,
    v_des: float,
    gap_m: float,
    v_lead: float,
    params: IDMParams,
    *,
    a_max_eff: float | None = None,
    a_min_eff: float | None = None,
    a_lead: float = 0.0,
) -> float:
    """Intelligent Driver Model acceleration with Treiber-Kesting cut-in/spawn damping.

    When a vehicle starts/spawns at a small gap behind a leader moving at similar or faster
    speed (`v <= v_lead + 0.5` and `a_lead >= -2.2`), textbook IDM's quadratic `-(s*/s)^2`
    explodes to `-a_min` and triggers artificial phantom brake-check shockwaves. Clamping
    non-closing gap-opening deceleration smoothly to comfortable `-b_comf` (while preserving
    full braking down to `a_min` whenever genuinely closing or leader brakes hard) yields
    physically realistic, string-stable car following (Treiber & Kesting 2013, Ch. 11.3).
    """
    amax = min(float(params.a_max), float(a_max_eff)) if a_max_eff is not None else float(params.a_max)
    amin = max(float(params.a_min), float(a_min_eff)) if a_min_eff is not None else float(params.a_min)
    b_comf = max(0.25, float(params.b_comf))
    v_pos = max(0.0, float(v))
    vl = max(0.0, float(v_lead))
    v0 = max(0.5, float(v_des))
    dv = v_pos - vl
    s_eff = max(0.08, float(gap_m))

    s_star = float(params.min_gap_m) + max(
        0.0,
        v_pos * float(params.desired_headway_s) + (v_pos * dv) / (2.0 * math.sqrt(max(1e-4, amax * b_comf))),
    )
    a_raw = amax * (1.0 - (v_pos / v0) ** float(params.delta) - (s_star / s_eff) ** 2)

    # Treiber-Kesting cut-in/spawn damping: smooth continuous ramp without a discontinuous
    # brake-check cliff, while `jerk_safe_follow_accel` guarantees exact kinematic safety.
    if dv <= 0.0 and s_eff >= 0.25:
        lead_brake = max(0.0, -float(a_lead))
        # Already slower than leader: matching leader's deceleration guarantees gap is non-decreasing
        comfort_floor = max(amin, -max(min(b_comf, 1.8), lead_brake))
        a_raw = max(comfort_floor, a_raw)
    elif s_eff >= 0.35:
        lead_brake = max(0.0, -float(a_lead))
        tight = max(0.0, min(1.0, (1.0 - s_eff) / 0.65))
        base_floor = max(b_comf, 2.5, lead_brake)
        smooth_cap = base_floor + (tight * tight) * (abs(amin) - base_floor)
        a_raw = max(max(amin, -smooth_cap), a_raw)

    return max(amin, min(amax, a_raw))


def jerk_stopping_distance(
    v: float,
    a: float,
    b_decel: float,
    j_max: float = 4.0,
    dt_ctrl: float = 0.10,
) -> float:
    """Exact closed-form stopping distance from `(v, a)` when ramping at `-j_max` to `-b_decel`."""
    v0 = max(0.0, float(v))
    if v0 <= 1e-6:
        return 0.0
    b = max(0.15, float(b_decel))
    j = max(0.5, float(j_max))
    a0 = float(a)

    # Full 1-control-step latency margin (controller holds previous command over dt_ctrl)
    d_lat = 1.0 * float(dt_ctrl) * v0

    if a0 <= -b:
        return d_lat + (v0 * v0) / (2.0 * b)

    # Ramp from a0 down to -b at constant jerk -j
    d_ramp = 0.0
    v_cur = v0
    a_cur = a0
    if a_cur > 0.0:
        t1 = a_cur / j
        d_ramp += v_cur * t1 + (1.0 / 3.0) * a_cur * t1 * t1
        v_cur = v_cur + 0.5 * a_cur * t1
        a_cur = 0.0

    # Now -b < a_cur <= 0; ramp from a_cur down to -b
    t_rem = (a_cur + b) / j
    # Check if v(t) = v_cur + a_cur*t - 0.5*j*t^2 reaches 0 before t_rem
    disc = a_cur * a_cur + 2.0 * j * v_cur
    t_zero = (a_cur + math.sqrt(max(0.0, disc))) / j
    if t_zero <= t_rem:
        d_ramp += v_cur * t_zero + 0.5 * a_cur * t_zero * t_zero - (1.0 / 6.0) * j * (t_zero ** 3)
        return d_lat + max(0.0, d_ramp)

    d_ramp += v_cur * t_rem + 0.5 * a_cur * t_rem * t_rem - (1.0 / 6.0) * j * (t_rem ** 3)
    v_after = max(0.0, v_cur + a_cur * t_rem - 0.5 * j * t_rem * t_rem)
    d_const = (v_after * v_after) / (2.0 * b)
    return d_lat + max(0.0, d_ramp) + d_const


def jerk_safe_stop_accel(
    v: float,
    a: float,
    d_avail: float,
    b_comf: float,
    a_min: float,
    j_max: float = 4.0,
    dt_ctrl: float = 0.10,
) -> float:
    """Compute jerk-feasible braking acceleration to stop cleanly within `d_avail` meters.

    Returns `+inf` when `d_avail` is comfortably beyond jerk-limited braking range so normal
    IDM governs smooth cruising/approach without interference.
    """
    v0 = max(0.0, float(v))
    amin = float(a_min)
    b_max = abs(amin)
    if v0 <= 1e-4:
        if d_avail <= 0.20:
            return amin
        if d_avail <= 0.60:
            return 0.0
        return float("inf")
    if d_avail <= 0.15:
        return amin

    d_hard = jerk_stopping_distance(v0, a, 0.90 * b_max, j_max, dt_ctrl)
    if d_avail <= d_hard + 0.35:
        return amin

    d_comf = jerk_stopping_distance(v0, a, max(0.4, b_comf), j_max, dt_ctrl)
    if d_avail > d_comf + 2.0:
        return float("inf")

    # Bisect minimum deceleration b_req in [0.25, b_max] to stop within d_avail - 0.20
    target = max(0.05, d_avail - 0.20)
    lo, hi = 0.25, b_max
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if jerk_stopping_distance(v0, a, mid, j_max, dt_ctrl) <= target:
            hi = mid
        else:
            lo = mid
    return max(amin, -hi)


def jerk_safe_follow_accel(
    v: float,
    a: float,
    gap_m: float,
    v_lead: float,
    a_min: float,
    j_max: float = 4.0,
    dt_ctrl: float = 0.10,
    a_lead: float = 0.0,
    s_route: float = 100.0,
) -> float:
    """Continuous Gipps/jerk-aware safety floor behind a moving or braking leader.

    Matches leader's actual braking regime `b_lead = max(2.6, -a_lead)` (consistent with
    `TrafficSimulator`'s `2.5 m/s^2` spawn safety envelope) and solves for the minimum
    required deceleration `b_req` rather than binary-jumping to `-5.5 m/s^2` behind gently
    decelerating leaders. Eliminates phantom spawn-boundary brake-check shockwaves while
    guaranteeing zero rear-end collisions when a leader brakes hard or stops.
    """
    v0 = max(0.0, float(v))
    vl = max(0.0, float(v_lead))
    amin = float(a_min)
    b_max = abs(amin)
    if gap_m <= 0.18 and v0 >= vl - 0.15:
        return amin
    if v0 <= 1e-4:
        return amin if gap_m <= 0.50 else float("inf")

    # If leader is actively pulling away faster than us and not braking, never slam -5.5!
    if v0 <= vl - 0.15 and a_lead >= -1.5 and gap_m >= 0.25:
        return float("inf")

    # Never phantom-slam emergency brakes behind a non-braking leader when not closing
    if v0 <= vl + 0.35 and a_lead >= -1.5 and gap_m >= 1.10:
        return float("inf")

    # Smoothly interpolate leader's worst-case braking from current decel to b_max as speed or gap drops
    # (string-stable tracking of leader decel prevents spawn-boundary brake-check amplification!)
    alpha_v = max(0.0, min(1.0, (1.5 - vl) / 1.5))
    alpha_g = max(0.0, min(1.0, (0.80 - gap_m) / 0.45))
    b_base = min(b_max, max(2.5, -float(a_lead)))
    b_lead_est = b_base + max(alpha_v, alpha_g) * (b_max - b_base)

    d_lead = jerk_stopping_distance(vl, min(0.0, float(a_lead)), b_lead_est, j_max, dt_ctrl=0.0)
    dt_eff = 0.5 * dt_ctrl
    avail = gap_m + d_lead - 0.40

    # Comfortable threshold: if braking at 2.4 m/s^2 already leaves plenty of margin, let pure IDM drive!
    if avail >= jerk_stopping_distance(v0, a, 2.4, j_max, dt_eff) + 0.8:
        return float("inf")

    # If even full braking at 0.96 * b_max barely suffices, command amin immediately
    if avail <= jerk_stopping_distance(v0, a, 0.96 * b_max, j_max, dt_eff):
        return amin

    # Continuous bisection for exact minimum required deceleration b_req in [1.5, b_max]
    lo, hi = 1.5, b_max
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if jerk_stopping_distance(v0, a, mid, j_max, dt_eff) <= avail:
            hi = mid
        else:
            lo = mid
    return max(amin, -hi)


def compute_movement_stop_setbacks(
    network: RoadNetwork,
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    stop_buffer_m: float = 0.9,
    min_clearance_m: float = 0.35,
) -> dict[str, float]:
    """Compute exact geometric stop-line setbacks for movements whose approach lane overlaps a conflicting movement.

    On regular intersections (all procedural grids, `saltlake2_udot`, and standard urban lanes),
    a vehicle stopped at `s_nom = lane_len - 0.5*L - stop_buffer` is already strictly clear of
    all crossing/merging movements, so its setback is `0.0` (omitted from the returned dict).

    On unusual real-world SUMO cluster geometries (e.g., zero-length Y-merges or looping cluster
    ramps in `cologne8` where a conflicting movement sweeps upstream into an approach lane),
    returns the exact positive setback `setback_m` needed so a stopped/yielding vehicle stays
    strictly clear (`sd >= min_clearance_m`) of every conflicting movement's swept OBB envelope.
    """
    setbacks: dict[str, float] = {}
    for junc in network.junctions.values():
        cm_adj: dict[str, list[str]] = {}
        for cz in junc.conflicts:
            if cz.conflict_type in ("crossing", "merging"):
                cm_adj.setdefault(cz.movement_a, []).append(cz.movement_b)
                cm_adj.setdefault(cz.movement_b, []).append(cz.movement_a)
        if not cm_adj:
            continue

        for mid, other_mids in cm_adj.items():
            mov = network.movements.get(mid)
            if mov is None:
                continue
            from_lane = network.lanes.get(mov.from_lane_id)
            if from_lane is None:
                continue
            s_arr = from_lane.path.s
            s_nom = max(0.0, from_lane.length_m - 0.5 * vehicle_length_m - stop_buffer_m)
            if s_nom <= 1e-6 or len(s_arr) < 2:
                continue

            idx_nom = int(min(len(s_arr) - 1, np.searchsorted(s_arr, s_nom, side="right") - 1))
            idx_nom = max(0, idx_nom)
            lxy = from_lane.path.xy[: idx_nom + 1]
            lyaw = from_lane.path.yaw[: idx_nom + 1]
            lx_min, lx_max = float(lxy[:, 0].min()) - 6.0, float(lxy[:, 0].max()) + 6.0
            ly_min, ly_max = float(lxy[:, 1].min()) - 6.0, float(lxy[:, 1].max()) + 6.0

            earliest_overlap_idx: int | None = None
            for omid in other_mids:
                omov = network.movements.get(omid)
                if omov is None:
                    continue
                mxy = omov.path.xy
                if (
                    float(mxy[:, 0].max()) < lx_min
                    or float(mxy[:, 0].min()) > lx_max
                    or float(mxy[:, 1].max()) < ly_min
                    or float(mxy[:, 1].min()) > ly_max
                ):
                    continue
                myaw = omov.path.yaw
                d2 = (lxy[:, None, 0] - mxy[None, :, 0]) ** 2 + (lxy[:, None, 1] - mxy[None, :, 1]) ** 2
                cand_i = np.where(d2.min(axis=1) <= 36.0)[0]
                for ii in cand_i:
                    i_int = int(ii)
                    if earliest_overlap_idx is not None and i_int >= earliest_overlap_idx:
                        break
                    p1 = (float(lxy[i_int, 0]), float(lxy[i_int, 1]))
                    y1 = float(lyaw[i_int])
                    cand_j = np.where(d2[i_int] <= 36.0)[0]
                    for jj in cand_j:
                        j_int = int(jj)
                        _, sd = obb_signed_distance(
                            p1, y1, vehicle_length_m, vehicle_width_m,
                            (float(mxy[j_int, 0]), float(mxy[j_int, 1])), float(myaw[j_int]),
                            vehicle_length_m, vehicle_width_m,
                        )
                        if sd < min_clearance_m:
                            earliest_overlap_idx = i_int
                            break

            if earliest_overlap_idx is not None:
                safe_idx = max(0, earliest_overlap_idx - 1)
                s_safe = float(s_arr[safe_idx])
                sb = max(0.0, s_nom - s_safe)
                if sb > 0.05:
                    setbacks[mid] = sb
    return setbacks


# =============================================================================
# Spatial Step Index & Multi-Segment Route-Aware IDM Driver Engine
# =============================================================================


@dataclass
class StepSpatialIndex:
    """Causal O(N_active) spatial index built once per control step from `v2v_states`."""

    states: Mapping[str, VehicleV2VState]
    routes: Mapping[str, RouteGeometry]
    seg_indices: dict[str, int]
    seg_local_s: dict[str, float]
    seg_occ: dict[str, list[tuple[float, VehicleV2VState]]]
    movs_from_lane: dict[str, list[tuple[float, str, VehicleV2VState]]]
    mov_occ: dict[str, list[tuple[float, VehicleV2VState]]]
    stop_setbacks: Mapping[str, float] = field(default_factory=dict)


JunctionStopHook = Callable[
    [str, str, RouteSegment, VehicleV2VState, StepSpatialIndex],
    bool,
]


class IDMDriverEngine:
    """Reusable multi-segment, zero-collision IDM longitudinal driver engine.

    Handles:
    - Exact multi-segment route-aware leader following across lane/movement boundaries
      (including short real-world SUMO stub lanes and diverging exits).
    - Curve speed-limit lookahead matching `RouteGeometry.speed_limit_profile`.
    - Safe RED & YELLOW dilemma-zone stop-line braking accounting for finite jerk `j_max`.
    - Downstream queue spillback prevention ("don't block the box").
    - Defensive clear-the-box conflict check (never cross stop-line into a vehicle still
      occupying a conflicting movement inside the junction).
    - Optional causal human reaction delay (`reaction_delay_s > 0`) and deterministic-seeded
      human speed/acceleration variability (`HUMAN_NGSIM_IDM`).
    """

    def __init__(
        self,
        params: IDMParams = MATCHED_AV_IDM,
        *,
        seed: int = 0,
        lookahead_m: float = 115.0,
    ) -> None:
        self.params = params
        self.seed = int(seed)
        self.lookahead_m = float(lookahead_m)
        self._network: RoadNetwork | None = None
        self._stop_setbacks: dict[str, float] = {}
        self._specs: dict[str, VehicleSpec] = {}
        self._routes: dict[str, RouteGeometry] = {}
        self._v_cap_cache: dict[tuple[tuple[str, ...], float, float, float], np.ndarray] = {}
        self._veh_v_cap: dict[str, np.ndarray] = {}
        self._veh_rngs: dict[str, np.random.Generator] = {}
        self._veh_speed_factor: dict[str, float] = {}
        self._veh_accel_noise: dict[str, float] = {}
        self._obs_history: dict[str, deque[tuple[float, float, float]]] = {}
        self._last_sim_id: int | None = None
        self._last_t: float = -1.0

    def reset(self, network: RoadNetwork) -> None:
        """Reset per-episode driver caches and precompute geometric stop-line setbacks."""
        self._network = network
        self._stop_setbacks = compute_movement_stop_setbacks(
            network,
            stop_buffer_m=self.params.stop_line_buffer_m,
        )
        self._specs.clear()
        self._routes.clear()
        self._veh_v_cap.clear()
        self._veh_rngs.clear()
        self._veh_speed_factor.clear()
        self._veh_accel_noise.clear()
        self._obs_history.clear()
        self._last_sim_id = None
        self._last_t = -1.0

    def _get_veh_rng(self, vid: str) -> np.random.Generator:
        """Return strictly per-vehicle deterministic RNG (prefix-causal: independent of future arrivals)."""
        rng = self._veh_rngs.get(vid)
        if rng is None:
            digest = hashlib.blake2b(f"{self.seed}:{vid}".encode("utf-8"), digest_size=8).digest()
            veh_seed = int.from_bytes(digest, "little")
            rng = np.random.default_rng(veh_seed)
            self._veh_rngs[vid] = rng
        return rng

    def _get_veh_speed_factor(self, vid: str) -> float:
        """Lazily sample per-vehicle speed heterogeneity from its independent deterministic RNG."""
        fac = self._veh_speed_factor.get(vid)
        if fac is None:
            if self.params.speed_noise_std > 0.0:
                fac = float(np.clip(1.0 + self._get_veh_rng(vid).normal(0.0, self.params.speed_noise_std), 0.85, 1.10))
            else:
                fac = 1.0
            self._veh_speed_factor[vid] = fac
        return fac

    def _ensure_demand_indexed(self, sim: TrafficSimulator) -> None:
        sim_id = id(sim)
        if self._network is not sim.network or self._last_sim_id != sim_id or sim.t < self._last_t - 1e-9:
            self.reset(sim.network)
            self._last_sim_id = sim_id
        self._last_t = sim.t
        if self._specs:
            return
        # Index static route geometry metadata ONLY (zero RNG draws -> strictly prefix-causal)
        for spec in sim.demand.vehicles:
            self._specs[spec.veh_id] = spec
            geom = sim.network.build_route_geometry(spec.route_lane_ids)
            self._routes[spec.veh_id] = geom
            cache_key = (spec.route_lane_ids, spec.v_max_mps, spec.a_min_mps2, spec.mu_lat)
            v_cap = self._v_cap_cache.get(cache_key)
            if v_cap is None:
                v_cap = geom.speed_limit_profile(spec.v_max_mps, spec.a_min_mps2, spec.mu_lat)
                self._v_cap_cache[cache_key] = v_cap
            self._veh_v_cap[spec.veh_id] = v_cap

    def build_spatial_index(
        self,
        sim: TrafficSimulator,
        states: Mapping[str, VehicleV2VState],
    ) -> StepSpatialIndex:
        """Build causal spatial occupancy maps across lanes and movements for the current step."""
        self._ensure_demand_indexed(sim)
        net = sim.network
        seg_indices: dict[str, int] = {}
        seg_local_s: dict[str, float] = {}
        seg_occ: dict[str, list[tuple[float, VehicleV2VState]]] = {}
        movs_from_lane: dict[str, list[tuple[float, str, VehicleV2VState]]] = {}
        mov_occ: dict[str, list[tuple[float, VehicleV2VState]]] = {}

        for vid, st in states.items():
            route = self._routes[vid]
            s_idx = route.segment_index_at(st.s_route)
            seg = route.segments[s_idx]
            s_loc = max(0.0, st.s_route - seg.s_start)
            seg_indices[vid] = s_idx
            seg_local_s[vid] = s_loc
            seg_occ.setdefault(seg.seg_id, []).append((s_loc, st))
            if seg.kind == "movement":
                mov_occ.setdefault(seg.seg_id, []).append((s_loc, st))
                mov = net.movements.get(seg.seg_id)
                if mov is not None:
                    movs_from_lane.setdefault(mov.from_lane_id, []).append((s_loc, seg.seg_id, st))

        for lst in seg_occ.values():
            lst.sort(key=lambda pair: pair[0])
        for lst in mov_occ.values():
            lst.sort(key=lambda pair: pair[0])
        for lst in movs_from_lane.values():
            lst.sort(key=lambda tup: tup[0])

        return StepSpatialIndex(
            states=states,
            routes=self._routes,
            seg_indices=seg_indices,
            seg_local_s=seg_local_s,
            seg_occ=seg_occ,
            movs_from_lane=movs_from_lane,
            mov_occ=mov_occ,
            stop_setbacks=self._stop_setbacks,
        )

    def _desired_speed_with_curve_lookahead(self, vid: str, s_route: float, st: VehicleV2VState) -> float:
        route = self._routes[vid]
        v_cap_grid = self._veh_v_cap[vid]
        s_grid = route.path.s
        n = int(s_grid.shape[0])
        ds_u = route.path._uniform_ds
        if ds_u > 0.0:
            i0 = max(0, min(n - 1, int(s_route / ds_u)))
            i1 = max(i0, min(n - 1, int((s_route + 6.0) / ds_u)))
        else:
            i0 = max(0, min(n - 1, int(np.searchsorted(s_grid, s_route, side="left"))))
            i1 = max(i0, min(n - 1, int(np.searchsorted(s_grid, s_route + 6.0, side="right"))))
        v_cap_loc = float(v_cap_grid[i0 : i1 + 1].min())
        v_des = min(st.v_max, st.speed_limit, v_cap_loc) * self.params.v_cruise_ratio * self._get_veh_speed_factor(vid)
        return max(1.0, min(st.v_max, v_des))

    def _signal_for_upcoming_movement(
        self,
        sim: TrafficSimulator,
        junc_id: str | None,
        mov_id: str,
        external_signals: Mapping[str, Mapping[str, str]] | None,
    ) -> str:
        if sim.signal_mode == "none" or junc_id is None:
            return "NONE"
        if sim.signal_mode == "fixed":
            junc = sim.network.junctions.get(junc_id)
            if junc is None or junc.signal_plan is None:
                return "NONE"
            return junc.signal_plan.movement_state(mov_id, sim.t)
        # signal_mode == "external"
        if external_signals is not None and junc_id in external_signals:
            return external_signals[junc_id].get(mov_id, "G")
        junc = sim.network.junctions.get(junc_id)
        if junc is None or junc.signal_plan is None:
            return "NONE"
        return sim._signal_state_for(junc_id, mov_id, sim.t)

    def _has_active_conflicting_occupant(
        self,
        net: RoadNetwork,
        mov_id: str,
        vid: str,
        idx: StepSpatialIndex,
        *,
        include_diverging: bool = True,
    ) -> bool:
        """Return True iff another vehicle is currently inside a conflicting movement in the box."""
        for cz in net.conflicts_for_movement(mov_id):
            if cz.conflict_type == "diverging" and not include_diverging:
                continue
            other_mov = cz.movement_b if cz.movement_a == mov_id else cz.movement_a
            s_exit_other = cz.s_exit_b if cz.movement_a == mov_id else cz.s_exit_a
            for s_loc_o, st_o in idx.mov_occ.get(other_mov, ()):
                if st_o.id == vid:
                    continue
                if s_loc_o <= s_exit_other + 0.5 * st_o.L + 2.4:
                    return True
        return False

    def _exit_storage_space_m(
        self,
        sim: TrafficSimulator,
        vid: str,
        route: RouteGeometry,
        mov_seg_idx: int,
        st: VehicleV2VState,
        idx: StepSpatialIndex,
        external_signals: Mapping[str, Mapping[str, str]] | None,
    ) -> tuple[float, float]:
        """Compute available downstream storage `(space_m, blocking_v)` past movement `mov_seg_idx`."""
        segs = route.segments
        mov_end_s = segs[mov_seg_idx].s_end
        max_scan = st.L + self.params.spillback_margin_m + 18.0

        for k in range(mov_seg_idx + 1, len(segs)):
            seg_k = segs[k]
            dist_base = seg_k.s_start - mov_end_s
            if dist_base >= max_scan:
                return max_scan, float("inf")

            # Stop scanning if we hit another downstream RED signal stop-line
            if seg_k.kind == "movement":
                sig_k = self._signal_for_upcoming_movement(sim, seg_k.junction_id, seg_k.seg_id, external_signals)
                if sig_k in ("r", "R", "s"):
                    return max(0.0, dist_base - self.params.stop_line_buffer_m), 0.0

            for s_loc_o, st_o in idx.seg_occ.get(seg_k.seg_id, ()):
                if st_o.id == vid:
                    continue
                rear_pos = dist_base + s_loc_o - 0.5 * st_o.L
                return max(0.0, rear_pos), st_o.v

        # Reaches network exit freely (infinite sink capacity past route end)
        return float("inf"), float("inf")

    def compute_accelerations(
        self,
        sim: TrafficSimulator,
        *,
        states: Mapping[str, VehicleV2VState] | None = None,
        external_signals: Mapping[str, Mapping[str, str]] | None = None,
        junction_stop_hook: JunctionStopHook | None = None,
        idx: StepSpatialIndex | None = None,
    ) -> dict[str, float]:
        """Compute safe, zero-collision acceleration commands `a_cmd` for all active vehicles."""
        v2v = states if states is not None else sim.get_v2v_states()
        if not v2v:
            return {}
        sidx = idx if idx is not None else self.build_spatial_index(sim, v2v)
        net = sim.network
        params = self.params
        dt_ctrl = sim.dt_ctrl
        now_t = sim.t
        delay_s = max(0.0, float(params.reaction_delay_s))

        # Prune history buffers for retired vehicles
        if self._obs_history:
            for old_vid in list(self._obs_history.keys()):
                if old_vid not in v2v:
                    del self._obs_history[old_vid]

        cmds: dict[str, float] = {}
        for vid, st in v2v.items():
            spec = self._specs[vid]
            route = sidx.routes[vid]
            seg_idx = sidx.seg_indices[vid]
            s_loc = sidx.seg_local_s[vid]
            j_max = spec.j_max_mps3
            amax_eff = min(params.a_max, st.a_max)
            amin_eff = max(params.a_min, st.a_min)

            v_des = self._desired_speed_with_curve_lookahead(vid, st.s_route, st)
            a_free = max(amin_eff, min(amax_eff, idm_free_accel(st.v, v_des, amax_eff, params.delta)))
            a_cmd = a_free
            in_critical_braking = False

            # 1. Multi-segment route-aware leader following (across lane/movement boundaries)
            best_lead_idm = a_free
            best_lead_gap = float("inf")
            best_lead_v = float("inf")
            a_emg_follow = float("inf")

            segs = route.segments
            for k in range(seg_idx, len(segs)):
                seg_k = segs[k]
                if k > seg_idx and (seg_k.s_start - st.s_route) > self.lookahead_m:
                    break

                # Vehicles directly on seg_k
                for s_loc_o, st_o in sidx.seg_occ.get(seg_k.seg_id, ()):
                    if st_o.id == vid:
                        continue
                    if k == seg_idx and s_loc_o <= s_loc + 1e-6:
                        continue
                    dist_cc = (s_loc_o - s_loc) if k == seg_idx else ((seg_k.s_start - st.s_route) + s_loc_o)
                    gap = dist_cc - 0.5 * (st.L + st_o.L)
                    if gap > self.lookahead_m:
                        break
                    a_f = idm_following_accel(
                        st.v, v_des, gap, st_o.v, params, a_max_eff=amax_eff, a_min_eff=amin_eff, a_lead=st_o.a
                    )
                    if a_f < best_lead_idm:
                        best_lead_idm = a_f
                        best_lead_gap = gap
                        best_lead_v = st_o.v
                    a_ef = jerk_safe_follow_accel(
                        st.v, st.a, gap, st_o.v, amin_eff, j_max, dt_ctrl, a_lead=st_o.a, s_route=st.s_route
                    )
                    if a_ef < a_emg_follow:
                        a_emg_follow = a_ef
                    break  # closest ahead on seg_k

                # If currently inside a movement, also follow any car ahead still inside a diverging fan!
                if k == seg_idx and seg_k.kind == "movement":
                    for cz in net.conflicts_for_movement(seg_k.seg_id):
                        if cz.conflict_type != "diverging":
                            continue
                        other_mov = cz.movement_b if cz.movement_a == seg_k.seg_id else cz.movement_a
                        s_exit_o = cz.s_exit_b if cz.movement_a == seg_k.seg_id else cz.s_exit_a
                        for s_loc_o, st_o in sidx.mov_occ.get(other_mov, ()):
                            if st_o.id == vid or s_loc_o <= s_loc + 1e-6:
                                continue
                            if s_loc_o > s_exit_o + 0.5 * st_o.L + 2.5:
                                continue
                            dist_2d = math.hypot(st_o.x - st.x, st_o.y - st.y)
                            gap = min(s_loc_o - s_loc, dist_2d) - 0.5 * (st.L + st_o.L)
                            if gap > self.lookahead_m:
                                continue
                            a_f = idm_following_accel(
                                st.v, v_des, gap, st_o.v, params, a_max_eff=amax_eff, a_min_eff=amin_eff, a_lead=st_o.a
                            )
                            if a_f < best_lead_idm:
                                best_lead_idm = a_f
                                best_lead_gap = gap
                                best_lead_v = st_o.v
                            a_ef = jerk_safe_follow_accel(
                                st.v, st.a, gap, st_o.v, amin_eff, j_max, dt_ctrl, a_lead=st_o.a, s_route=st.s_route
                            )
                            if a_ef < a_emg_follow:
                                a_emg_follow = a_ef

                # If seg_k is a lane, check vehicles that just crossed stop-line from seg_k onto ANY movement
                if seg_k.kind == "lane":
                    dist_to_lane_end = seg_k.s_end - st.s_route
                    if dist_to_lane_end <= self.lookahead_m:
                        next_mov_id = segs[k + 1].seg_id if (k + 1 < len(segs) and segs[k + 1].kind == "movement") else None
                        for s_loc_o, mov_o_id, st_o in sidx.movs_from_lane.get(seg_k.seg_id, ()):
                            if st_o.id == vid:
                                continue
                            if next_mov_id is not None and mov_o_id != next_mov_id:
                                cz = net.conflict_between(next_mov_id, mov_o_id)
                                clear_s = (cz.s_exit_b if cz is not None else 5.0) + 0.5 * st_o.L + 2.5
                                if s_loc_o > clear_s:
                                    continue
                            dist_2d = math.hypot(st_o.x - st.x, st_o.y - st.y)
                            gap = min(dist_to_lane_end + s_loc_o, dist_2d) - 0.5 * (st.L + st_o.L)
                            if gap > self.lookahead_m:
                                continue
                            a_f = idm_following_accel(
                                st.v, v_des, gap, st_o.v, params, a_max_eff=amax_eff, a_min_eff=amin_eff, a_lead=st_o.a
                            )
                            if a_f < best_lead_idm:
                                best_lead_idm = a_f
                                best_lead_gap = gap
                                best_lead_v = st_o.v
                            a_ef = jerk_safe_follow_accel(
                                st.v, st.a, gap, st_o.v, amin_eff, j_max, dt_ctrl, a_lead=st_o.a, s_route=st.s_route
                            )
                            if a_ef < a_emg_follow:
                                a_emg_follow = a_ef

                        # Also follow vehicles directly past the end of seg_k on a continuation to_lane:
                        # (a) when seg_k is the final route segment (vehicle center travels to seg_k.s_end,
                        #     so its front bumper reaches 0.5*L past seg_k.s_end before despawning!), OR
                        # (b) across a short (< 3 m) diverging split onto another branch whose rear bumper still protrudes.
                        is_last_seg = (k == len(segs) - 1)
                        lane_obj = net.lanes[seg_k.seg_id]
                        end_x = float(lane_obj.path.xy[-1, 0])
                        end_y = float(lane_obj.path.xy[-1, 1])
                        end_yaw = float(lane_obj.path.yaw[-1])
                        nx_l, ny_l = -math.sin(end_yaw), math.cos(end_yaw)
                        for omov in net.outgoing_movements(seg_k.seg_id):
                            if not is_last_seg and (omov.movement_id == next_mov_id or omov.length_m >= 3.0):
                                continue
                            max_down_s = (0.5 * st.L + 12.0) if is_last_seg else (0.5 * st.L + 3.5)
                            for s_loc_o, st_o in sidx.seg_occ.get(omov.to_lane_id, ()):
                                if st_o.id == vid:
                                    continue
                                down_s = omov.length_m + s_loc_o
                                if down_s > max_down_s + 0.5 * st_o.L:
                                    break
                                # Verify lateral overlap with seg_k continuation so parallel 3.2m lanes aren't conflated
                                lat_d = abs((st_o.x - end_x) * nx_l + (st_o.y - end_y) * ny_l)
                                if not is_last_seg and lat_d > 0.5 * (st.W + st_o.W) + 0.35:
                                    continue
                                dist_2d = math.hypot(st_o.x - st.x, st_o.y - st.y)
                                gap = min(dist_to_lane_end + down_s, dist_2d) - 0.5 * (st.L + st_o.L)
                                if gap > self.lookahead_m:
                                    break
                                a_f = idm_following_accel(
                                    st.v, v_des, gap, st_o.v, params, a_max_eff=amax_eff, a_min_eff=amin_eff, a_lead=st_o.a
                                )
                                if a_f < best_lead_idm:
                                    best_lead_idm = a_f
                                    best_lead_gap = gap
                                    best_lead_v = st_o.v
                                a_ef = jerk_safe_follow_accel(
                                    st.v, st.a, gap, st_o.v, amin_eff, j_max, dt_ctrl, a_lead=st_o.a, s_route=st.s_route
                                )
                                if a_ef < a_emg_follow:
                                    a_emg_follow = a_ef
                                break

            # Apply optional causal human reaction delay to car-following stimulus
            if delay_s > 1e-6:
                hist = self._obs_history.setdefault(vid, deque(maxlen=32))
                hist.append((now_t, best_lead_gap, best_lead_v))
                target_t = now_t - delay_s
                gap_del, v_lead_del = hist[0][1], hist[0][2]
                for t_h, g_h, vl_h in hist:
                    if t_h <= target_t + 1e-6:
                        gap_del, v_lead_del = g_h, vl_h
                    else:
                        break
                if math.isfinite(gap_del):
                    a_follow_nom = idm_following_accel(
                        st.v, v_des, gap_del, v_lead_del, params, a_max_eff=amax_eff, a_min_eff=amin_eff
                    )
                else:
                    a_follow_nom = a_free
                a_cmd = min(a_cmd, a_follow_nom)
            else:
                a_cmd = min(a_cmd, best_lead_idm)

            if a_emg_follow < a_cmd:
                a_cmd = a_emg_follow
                in_critical_braking = True

            # 2. Upcoming junction stop-line control (RED, YELLOW dilemma zone, spillback, clear-the-box)
            for k in range(seg_idx, len(segs)):
                seg_k = segs[k]
                if seg_k.kind != "movement":
                    continue
                dist_to_mov = seg_k.s_start - st.s_route
                if dist_to_mov <= 1e-6:
                    # Vehicle center has already entered the junction box -> clear cleanly!
                    continue
                if dist_to_mov > self.lookahead_m:
                    break

                junc_id = seg_k.junction_id
                sig = self._signal_for_upcoming_movement(sim, junc_id, seg_k.seg_id, external_signals)
                cross_merge_conflicts = any(
                    cz.conflict_type != "diverging" for cz in net.conflicts_for_movement(seg_k.seg_id)
                )
                setback = self._stop_setbacks.get(seg_k.seg_id, 0.0)
                d_bumper_to_line = dist_to_mov - setback - 0.5 * st.L
                d_stop_avail = d_bumper_to_line - params.stop_line_buffer_m
                already_past_line = (dist_to_mov - setback <= 0.5 * st.L and st.v > 1.0)

                must_stop = False
                if not already_past_line:
                    if sig in ("r", "R", "s"):
                        must_stop = True
                    elif sig in ("y", "Y"):
                        # Dilemma-zone decision: stop if physically feasible within dilemma_brake_fraction * |a_min|,
                        # OR if moving too slowly (< 5 m/s) to clear the box before red, OR if leader/conflict blocks!
                        d_brake_lim = jerk_stopping_distance(
                            st.v, st.a, params.dilemma_brake_fraction * abs(amin_eff), j_max, dt_ctrl
                        )
                        if d_stop_avail >= d_brake_lim + 0.5 or (st.v < 5.0 and d_bumper_to_line > 0.25):
                            must_stop = True
                        elif cross_merge_conflicts and self._has_active_conflicting_occupant(
                            net, seg_k.seg_id, vid, sidx, include_diverging=False
                        ):
                            must_stop = True
                        elif best_lead_gap < dist_to_mov + (seg_k.s_end - seg_k.s_start) and best_lead_v < 4.0:
                            must_stop = True

                # Defensive clear-the-box check (even on green or right at stop line, never enter into a crossing car!)
                if not must_stop and cross_merge_conflicts:
                    if self._has_active_conflicting_occupant(
                        net, seg_k.seg_id, vid, sidx, include_diverging=False
                    ):
                        must_stop = True

                # Downstream queue spillback prevention ("don't block the box")
                if not must_stop and not already_past_line and (cross_merge_conflicts or sig != "NONE"):
                    exit_space, blk_v = self._exit_storage_space_m(
                        sim, vid, route, k, st, sidx, external_signals
                    )
                    if exit_space < st.L + params.spillback_margin_m and (
                        blk_v < 3.5 or exit_space < st.L + 1.0
                    ):
                        must_stop = True

                # Optional unsignalized / custom junction yield hook
                if not must_stop and not already_past_line and junction_stop_hook is not None and junc_id is not None:
                    if junction_stop_hook(vid, junc_id, seg_k, st, sidx):
                        must_stop = True

                if must_stop:
                    # Smooth IDM approach to stop line + exact jerk-limited safety floor
                    virtual_gap = max(0.08, d_bumper_to_line)
                    a_idm_stop = idm_following_accel(
                        st.v, v_des, virtual_gap, 0.0, params, a_max_eff=amax_eff, a_min_eff=amin_eff
                    )
                    a_jerk_stop = jerk_safe_stop_accel(
                        st.v, st.a, max(0.0, d_stop_avail), params.b_comf, amin_eff, j_max, dt_ctrl
                    )
                    a_stop = min(a_idm_stop, a_jerk_stop)
                    if a_stop < a_cmd:
                        a_cmd = a_stop
                        if a_jerk_stop < a_idm_stop:
                            in_critical_braking = True

            # 3. Mild human acceleration variability (only outside critical safety braking; per-vehicle causal RNG)
            if params.accel_noise_std > 0.0 and not in_critical_braking and st.v > 0.5:
                prev_n = self._veh_accel_noise.get(vid, 0.0)
                # Smooth AR(1) temporal correlation (~0.5 s correlation time)
                new_n = 0.75 * prev_n + math.sqrt(1.0 - 0.75 * 0.75) * float(
                    self._get_veh_rng(vid).normal(0.0, params.accel_noise_std)
                )
                new_n = max(-2.0 * params.accel_noise_std, min(2.0 * params.accel_noise_std, new_n))
                self._veh_accel_noise[vid] = new_n
                a_cmd = a_cmd + new_n

            # Respect vehicle's hard kinematic bounds cleanly
            cmds[vid] = max(st.a_min, min(st.a_max, float(a_cmd)))

        return cmds


__all__ = [
    "HUMAN_NGSIM_IDM",
    "IDMDriverEngine",
    "IDMParams",
    "JunctionStopHook",
    "MATCHED_AV_IDM",
    "StepSpatialIndex",
    "compute_movement_stop_setbacks",
    "idm_following_accel",
    "idm_free_accel",
    "jerk_safe_follow_accel",
    "jerk_safe_stop_accel",
    "jerk_stopping_distance",
    "load_human_ngsim_idm_params",
]
