"""Unified 2D road network representation, procedural multi-intersection city grid builder,
signal plan validator (I-B2), and SUMO `.net.xml` importer via `sumolib`.

Pure NumPy + Python stdlib (+ lazy `sumolib` only inside `load_sumo_network`).
Zero imports from legacy `swarm/`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nextgen.env.geometry import (
    ConflictType,
    ConflictZone,
    PolylinePath,
    compute_movement_conflict_zone,
    cubic_bezier_polyline,
)

GRAVITY_MPS2: float = 9.81
TurnClass = Literal["L", "S", "R", "U"]
SignalStyle = Literal["split", "nema_protected"]


@dataclass(frozen=True)
class ApproachLane:
    """Directed road lane connecting `from_junction` exit to `to_junction` stop-line."""

    lane_id: str
    edge_id: str
    from_junction: str
    to_junction: str
    lane_index: int
    width_m: float
    speed_limit_mps: float
    path: PolylinePath
    is_entry: bool = False
    is_exit: bool = False

    @property
    def length_m(self) -> float:
        return self.path.total_length


@dataclass(frozen=True)
class Movement:
    """Directed lane-to-lane turning or straight path traversing a junction."""

    movement_id: str
    junction_id: str
    from_lane_id: str
    to_lane_id: str
    from_edge_id: str
    to_edge_id: str
    turn: TurnClass
    speed_limit_mps: float
    path: PolylinePath
    tl_link_index: int = -1

    @property
    def length_m(self) -> float:
        return self.path.total_length


@dataclass(frozen=True)
class Crosswalk:
    """Pedestrian crosswalk geometry slot on a junction approach (Phase 2 ready)."""

    crosswalk_id: str
    junction_id: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    width_m: float
    approach_edge_id: str | None = None


@dataclass(frozen=True)
class SignalPlan:
    """Fixed-time or coordinated traffic signal program for a single junction."""

    junction_id: str
    program_id: str
    movement_ids: tuple[str, ...]
    phases: tuple[tuple[float, str], ...]  # ((duration_s, state_str), ...)
    offset_s: float = 0.0
    is_valid: bool = True
    validation_errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Build O(1) lookup index lazily via object.__setattr__
        idx_map = {mid: i for i, mid in enumerate(self.movement_ids)}
        object.__setattr__(self, "_mov_to_idx", idx_map)
        cum = np.cumsum([max(0.0, float(d)) for d, _ in self.phases], dtype=np.float64)
        object.__setattr__(self, "_cum_durations", cum)

    @property
    def cycle_length_s(self) -> float:
        cum: np.ndarray = getattr(self, "_cum_durations")
        return float(cum[-1]) if cum.size > 0 else 0.0

    def phase_at(self, t: float) -> tuple[int, str, float]:
        """Return `(phase_idx, state_str, time_remaining_s)` at simulation time `t`."""
        cyc = self.cycle_length_s
        if cyc <= 0.0 or not self.phases:
            return 0, "", 0.0
        t_mod = (float(t) + self.offset_s) % cyc
        cum: np.ndarray = getattr(self, "_cum_durations")
        idx = int(np.searchsorted(cum, t_mod, side="right"))
        idx = min(idx, len(self.phases) - 1)
        rem = float(cum[idx] - t_mod)
        return idx, self.phases[idx][1], rem

    def movement_state(self, movement_id: str, t: float) -> str:
        """Return signal character (`'G'|'g'|'y'|'r'`) for `movement_id` at time `t`."""
        idx_map: dict[str, int] = getattr(self, "_mov_to_idx")
        m_idx = idx_map.get(movement_id)
        if m_idx is None:
            return "G"
        _, state_str, _ = self.phase_at(t)
        if m_idx >= len(state_str):
            return "G"
        return state_str[m_idx]


def validate_signal_plan(
    plan: SignalPlan,
    conflicts: Sequence[ConflictZone] = (),
    *,
    min_yellow_s: float = 2.5,
    require_all_red: bool = False,
    min_all_red_s: float = 0.5,
    allow_permissive_g: bool = False,
) -> tuple[bool, list[str]]:
    """Strictly validate a `SignalPlan` per audit invariant I-B2.

    Rejects:
    - Empty/non-positive phase durations or mismatched state string lengths.
    - Starved movements that never receive green (`G`/`g`) in the entire cycle.
    - Direct green (`G`/`g`) -> red (`r`/`R`/`s`) transitions without an intervening yellow
      (`y`/`Y`) clearance phase of duration `>= min_yellow_s`.
    - Yellow (`y`/`Y`) terminating directly back into green (`G`/`g`) without red clearance.
    - Simultaneous crossing conflicts:
      - Conflicting green/yellow overlap (`y` simultaneous with `G`/`g`/`y` on a crossing pair).
      - Simultaneous protected greens (`G`+`G`), and by default (`allow_permissive_g=False`)
        any simultaneous `'G'`/`'g'` on a crossing pair (since `nextgen` has no hidden yield logic).
    - Missing all-red clearance after yellow when `require_all_red=True`.
    """
    errors: list[str] = []
    n_mov = len(plan.movement_ids)
    n_ph = len(plan.phases)
    if n_ph == 0:
        return False, ["SignalPlan has zero phases."]
    if n_mov == 0:
        return False, ["SignalPlan controls zero movements."]

    for p_idx, (dur, state) in enumerate(plan.phases):
        if not math.isfinite(dur) or dur <= 0.0:
            errors.append(f"Phase {p_idx} has non-positive duration {dur}.")
        if len(state) != n_mov:
            errors.append(f"Phase {p_idx} state len {len(state)} != movement_ids len {n_mov}.")
    if errors:
        return False, errors

    def is_green(ch: str) -> bool:
        return ch in ("G", "g")

    def is_yellow(ch: str) -> bool:
        return ch in ("y", "Y")

    def is_red(ch: str) -> bool:
        return ch in ("r", "R", "s")

    mov_to_idx = {mid: i for i, mid in enumerate(plan.movement_ids)}

    # 1. Check no controlled movement is starved (every movement must receive green at least once)
    for m_idx, mid in enumerate(plan.movement_ids):
        if not any(is_green(state[m_idx]) for _, state in plan.phases):
            errors.append(f"Movement {mid} is starved (never receives green 'G'/'g' in cycle).")

    # 2. Check crossing conflict exclusivity (both green-green AND yellow-green / yellow-yellow)
    for cz in conflicts:
        if cz.conflict_type != "crossing":
            continue
        ia = mov_to_idx.get(cz.movement_a)
        ib = mov_to_idx.get(cz.movement_b)
        if ia is not None and ib is not None and ia != ib:
            for p_idx, (_, state) in enumerate(plan.phases):
                sa, sb = state[ia], state[ib]
                a_g, b_g = is_green(sa), is_green(sb)
                a_y, b_y = is_yellow(sa), is_yellow(sb)
                if a_y and b_y:
                    errors.append(
                        f"Phase {p_idx}: simultaneous crossing yellow '{sa}'/'{sb}' on "
                        f"({cz.movement_a}, {cz.movement_b})."
                    )
                elif (a_y and b_g) or (b_y and a_g):
                    other_g = sb if a_y else sa
                    if not allow_permissive_g or other_g == "G":
                        errors.append(
                            f"Phase {p_idx}: conflicting crossing clearance overlap '{sa}'/'{sb}' on "
                            f"({cz.movement_a}, {cz.movement_b})."
                        )
                elif a_g and b_g:
                    if not allow_permissive_g or (sa == "G" and sb == "G"):
                        errors.append(
                            f"Phase {p_idx}: simultaneous green '{sa}'/'{sb}' on crossing pair "
                            f"({cz.movement_a}, {cz.movement_b})."
                        )

    # 3. Check yellow (and optional all-red) clearance on every green termination,
    #    and verify yellow ALWAYS terminates in red (never G -> y -> G)
    any_green_transition = False
    any_yellow_seen = False
    for m_idx, mid in enumerate(plan.movement_ids):
        for p_idx in range(n_ph):
            st_cur = plan.phases[p_idx][1][m_idx]
            p_nxt = (p_idx + 1) % n_ph
            st_nxt = plan.phases[p_nxt][1][m_idx]

            if is_yellow(st_cur):
                any_yellow_seen = True
                if not is_yellow(st_nxt) and not is_red(st_nxt):
                    errors.append(
                        f"Movement {mid} transitions from yellow '{st_cur}' directly to '{st_nxt}' "
                        f"at phase {p_idx}->{p_nxt} without red clearance."
                    )

            if is_green(st_cur) and not is_green(st_nxt):
                any_green_transition = True
                if not is_yellow(st_nxt):
                    errors.append(
                        f"Movement {mid} transitions directly '{st_cur}'->'{st_nxt}' "
                        f"at phase {p_idx}->{p_nxt} with missing yellow clearance."
                    )
                    continue
                # Accumulate contiguous yellow duration
                y_dur = 0.0
                q = p_nxt
                steps = 0
                while steps < n_ph and is_yellow(plan.phases[q][1][m_idx]):
                    y_dur += float(plan.phases[q][0])
                    q = (q + 1) % n_ph
                    steps += 1
                if y_dur + 1e-6 < min_yellow_s:
                    errors.append(
                        f"Movement {mid} yellow clearance {y_dur:.2f}s < min_yellow_s={min_yellow_s:.2f}s "
                        f"after phase {p_idx}."
                    )
                if not is_red(plan.phases[q][1][m_idx]):
                    errors.append(
                        f"Movement {mid} yellow after phase {p_idx} does not terminate in red "
                        f"(lands on '{plan.phases[q][1][m_idx]}')."
                    )
                if require_all_red:
                    ar_dur = 0.0
                    r_steps = 0
                    while r_steps < n_ph and all(is_red(ch) for ch in plan.phases[q][1]):
                        ar_dur += float(plan.phases[q][0])
                        q = (q + 1) % n_ph
                        r_steps += 1
                    if ar_dur + 1e-6 < min_all_red_s:
                        errors.append(
                            f"Movement {mid} all-red clearance {ar_dur:.2f}s < min_all_red_s={min_all_red_s:.2f}s "
                            f"after yellow following phase {p_idx}."
                        )

    if any_green_transition and not any_yellow_seen:
        errors.append("SignalPlan switches greens to red with zero yellow phases in entire cycle.")

    return len(errors) == 0, errors


@dataclass(frozen=True)
class Junction:
    """Intersection or boundary node in the unified `RoadNetwork`."""

    junction_id: str
    xy: tuple[float, float]
    radius_m: float
    incoming_lane_ids: tuple[str, ...]
    outgoing_lane_ids: tuple[str, ...]
    movement_ids: tuple[str, ...]
    conflicts: tuple[ConflictZone, ...]
    signal_plan: SignalPlan | None = None
    crosswalks: tuple[Crosswalk, ...] = ()
    is_intersection: bool = True


@dataclass(frozen=True)
class RouteSegment:
    """One contiguous lane or movement segment along a stitched vehicle route."""

    kind: Literal["lane", "movement"]
    seg_id: str
    s_start: float
    s_end: float
    junction_id: str | None
    turn: TurnClass | Literal["NONE"]
    speed_limit_mps: float


@dataclass(frozen=True)
class RouteGeometry:
    """Stitched continuous 2D polyline & segment table for a multi-intersection route."""

    lane_ids: tuple[str, ...]
    movement_ids: tuple[str, ...]
    path: PolylinePath
    segments: tuple[RouteSegment, ...]
    seg_s_ends: np.ndarray  # float64 [M] for O(log M) segment lookup

    @property
    def total_length(self) -> float:
        return self.path.total_length

    def segment_index_at(self, s: float) -> int:
        idx = int(np.searchsorted(self.seg_s_ends, s, side="right"))
        return min(idx, len(self.segments) - 1)

    def segment_at(self, s: float) -> RouteSegment:
        return self.segments[self.segment_index_at(s)]

    def next_movement_segment(self, s: float) -> RouteSegment | None:
        """Return current movement segment if inside one, else the next upcoming movement."""
        idx = self.segment_index_at(s)
        for k in range(idx, len(self.segments)):
            if self.segments[k].kind == "movement":
                return self.segments[k]
        return None

    def speed_limit_profile(
        self,
        v_max_mps: float,
        a_min_mps2: float,
        mu_lat: float,
        *,
        lat_mu_fraction: float = 0.80,
        curve_brake_fraction: float = 0.55,
    ) -> np.ndarray:
        """Compute exact physically feasible ceiling `v_cap(s)` along `self.path.s`.

        Combines vehicle `v_max_mps`, per-segment `speed_limit_mps`, and lateral tire
        friction curve speed `sqrt(lat_mu_fraction * mu_lat * g / |kappa|)` with a
        backward braking pass at `curve_brake_fraction * |a_min|` so vehicles can ALWAYS
        track `v_cap(s)` while strictly obeying both `[a_min, a_max]` and the combined
        friction circle `sqrt(a_lon^2 + a_lat^2) <= mu_lat * g`.
        """
        s_grid = self.path.s
        n = int(s_grid.shape[0])
        seg_limits = np.full(n, float(v_max_mps), dtype=np.float64)
        for seg in self.segments:
            mask = (s_grid >= seg.s_start - 1e-9) & (s_grid <= seg.s_end + 1e-9)
            seg_limits[mask] = np.minimum(seg_limits[mask], seg.speed_limit_mps)

        abs_k = np.abs(self.path.kappa)
        # 5-point (+/-2 knot) cell-envelope curvature max guarantees smooth continuous
        # v_cap(s)^2 * |kappa(s)| <= lat_mu_fraction * mu_lat * g across sharp OSM vertices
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
            np.sqrt((lat_mu_fraction * mu_lat * GRAVITY_MPS2) / np.maximum(k_env, 1e-5)),
            float(v_max_mps),
        )
        v_cap = np.minimum(seg_limits, v_curve)
        v_cap = np.maximum(v_cap, 0.5)

        a_brake = max(
            0.5,
            min(curve_brake_fraction * abs(float(a_min_mps2)), 0.55 * float(mu_lat) * GRAVITY_MPS2),
        )
        # Backward braking pass: ensure v_cap[k] <= sqrt(v_cap[k+1]^2 + 2*a_brake*ds)
        for k in range(n - 2, -1, -1):
            ds = float(s_grid[k + 1] - s_grid[k])
            v_allow = math.sqrt(v_cap[k + 1] * v_cap[k + 1] + 2.0 * a_brake * ds)
            if v_allow < v_cap[k]:
                v_cap[k] = v_allow
        return v_cap

    def compute_free_flow_times(
        self,
        v_max_mps: float,
        a_max_mps2: float,
        a_min_mps2: float,
        mu_lat: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute `(v_cap_grid, cum_free_time_from_s, total_free_flow_time_s)`.

        Performs backward braking + forward acceleration pass from `v(0) = v_cap[0]` to
        obtain the exact minimum physically achievable travel time along the route.
        """
        v_cap = self.speed_limit_profile(v_max_mps, a_min_mps2, mu_lat)
        s_grid = self.path.s
        n = int(s_grid.shape[0])
        v_ff = v_cap.copy()
        a_acc = max(0.5, float(a_max_mps2))
        for k in range(1, n):
            ds = float(s_grid[k] - s_grid[k - 1])
            v_reach = math.sqrt(v_ff[k - 1] * v_ff[k - 1] + 2.0 * a_acc * ds)
            if v_reach < v_ff[k]:
                v_ff[k] = v_reach

        # Remaining free-flow time from each grid index k to end
        rem_t = np.zeros(n, dtype=np.float64)
        for k in range(n - 2, -1, -1):
            ds = float(s_grid[k + 1] - s_grid[k])
            v_avg = max(0.25, 0.5 * (v_ff[k] + v_ff[k + 1]))
            rem_t[k] = rem_t[k + 1] + ds / v_avg
        return v_cap, rem_t, float(rem_t[0])


class RoadNetwork:
    """Unified road network graph for procedural grids and imported SUMO `.net.xml` maps."""

    def __init__(
        self,
        *,
        name: str,
        junctions: dict[str, Junction],
        lanes: dict[str, ApproachLane],
        movements: dict[str, Movement],
        entry_lane_ids: Sequence[str],
        exit_lane_ids: Sequence[str],
    ) -> None:
        self.name = str(name)
        self.junctions = dict(junctions)
        self.lanes = dict(lanes)
        self.movements = dict(movements)
        self.entry_lane_ids = tuple(entry_lane_ids)
        self.exit_lane_ids = tuple(exit_lane_ids)

        # Precompute fast adjacency and conflict lookup tables
        out_by_lane: dict[str, list[Movement]] = {lid: [] for lid in self.lanes}
        mov_pair: dict[tuple[str, str], Movement] = {}
        for mov in self.movements.values():
            if mov.from_lane_id in out_by_lane:
                out_by_lane[mov.from_lane_id].append(mov)
            mov_pair[(mov.from_lane_id, mov.to_lane_id)] = mov
        self._out_movements: dict[str, tuple[Movement, ...]] = {
            lid: tuple(sorted(ms, key=lambda m: m.movement_id)) for lid, ms in out_by_lane.items()
        }
        self._mov_between: dict[tuple[str, str], Movement] = mov_pair

        conf_by_mov: dict[str, list[ConflictZone]] = {mid: [] for mid in self.movements}
        conf_pair: dict[tuple[str, str], ConflictZone] = {}
        for junc in self.junctions.values():
            for cz in junc.conflicts:
                conf_by_mov.setdefault(cz.movement_a, []).append(cz)
                conf_by_mov.setdefault(cz.movement_b, []).append(cz)
                conf_pair[(cz.movement_a, cz.movement_b)] = cz
                # Store symmetric reversed view for fast directed queries
                conf_pair[(cz.movement_b, cz.movement_a)] = ConflictZone(
                    movement_a=cz.movement_b,
                    movement_b=cz.movement_a,
                    conflict_type=cz.conflict_type,
                    s_enter_a=cz.s_enter_b,
                    s_exit_a=cz.s_exit_b,
                    s_enter_b=cz.s_enter_a,
                    s_exit_b=cz.s_exit_a,
                    conflict_xy=cz.conflict_xy,
                )
        self._conflicts_for_mov: dict[str, tuple[ConflictZone, ...]] = {
            mid: tuple(czs) for mid, czs in conf_by_mov.items()
        }
        self._conflict_between: dict[tuple[str, str], ConflictZone] = conf_pair

        # Compute bounding box across all lane polylines
        all_xy = [lane.path.xy for lane in self.lanes.values()]
        if all_xy:
            pts = np.concatenate(all_xy, axis=0)
            self.bounds = (
                float(pts[:, 0].min()),
                float(pts[:, 1].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].max()),
            )
        else:
            self.bounds = (0.0, 0.0, 0.0, 0.0)

        self._route_cache: dict[tuple[str, ...], RouteGeometry] = {}
        self._conflict_junctions: tuple[Junction, ...] = tuple(
            j for j in self.junctions.values() if j.is_intersection or len(j.conflicts) > 0
        )
        self._conflict_junction_ids: frozenset[str] = frozenset(
            j.junction_id for j in self._conflict_junctions
        )

    @property
    def intersections(self) -> list[Junction]:
        """All real intersections (excluding fringe dead-end boundary nodes)."""
        return [j for j in self.junctions.values() if j.is_intersection]

    @property
    def conflict_junctions(self) -> list[Junction]:
        """All junctions that are real intersections OR have geometric conflict zones (e.g. Y-merges)."""
        return list(self._conflict_junctions)

    @property
    def conflict_junction_ids(self) -> frozenset[str]:
        """O(1) set of junction IDs in `conflict_junctions`."""
        return self._conflict_junction_ids

    @property
    def max_speed_limit_mps(self) -> float:
        if not self.lanes:
            return 13.89
        return max(lane.speed_limit_mps for lane in self.lanes.values())

    def outgoing_movements(self, lane_id: str) -> tuple[Movement, ...]:
        return self._out_movements.get(lane_id, ())

    def movement_between(self, from_lane_id: str, to_lane_id: str) -> Movement | None:
        return self._mov_between.get((from_lane_id, to_lane_id))

    def conflicts_for_movement(self, movement_id: str) -> tuple[ConflictZone, ...]:
        return self._conflicts_for_mov.get(movement_id, ())

    def conflict_between(self, mov_a: str, mov_b: str) -> ConflictZone | None:
        """Return `ConflictZone` oriented with `(movement_a=mov_a, movement_b=mov_b)` or `None`."""
        return self._conflict_between.get((mov_a, mov_b))

    def shortest_lane_path(
        self,
        origin_lane_id: str,
        dest_lane_id: str,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[str, ...] | None:
        """Dijkstra shortest travel-time simple lane path from `origin_lane_id` to `dest_lane_id`.

        When `rng` is supplied, tiny random jitter (`<= 1e-4 s`) breaks ties among equal-length
        Manhattan shortest paths so multi-intersection traffic spreads evenly across interior blocks.
        """
        if origin_lane_id not in self.lanes or dest_lane_id not in self.lanes:
            return None
        if origin_lane_id == dest_lane_id:
            return (origin_lane_id,)

        dist: dict[str, float] = {origin_lane_id: 0.0}
        prev: dict[str, str] = {}
        pq: list[tuple[float, str]] = [(0.0, origin_lane_id)]

        while pq:
            d, cur = heapq.heappop(pq)
            if d > dist.get(cur, float("inf")) + 1e-12:
                continue
            if cur == dest_lane_id:
                path: list[str] = []
                node: str | None = cur
                while node is not None:
                    path.append(node)
                    node = prev.get(node)
                path.reverse()
                return tuple(path)

            for mov in self._out_movements.get(cur, ()):
                nxt = mov.to_lane_id
                nxt_lane = self.lanes[nxt]
                # Small turn preference neutrality + exact free-flow traversal time
                cost = (
                    mov.length_m / max(1.0, mov.speed_limit_mps)
                    + nxt_lane.length_m / max(1.0, nxt_lane.speed_limit_mps)
                )
                if rng is not None:
                    cost += float(rng.uniform(0.0, 1e-3))
                nd = d + cost
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    prev[nxt] = cur
                    heapq.heappush(pq, (nd, nxt))
        return None

    def build_route_geometry(self, lane_ids: Sequence[str]) -> RouteGeometry:
        """Stitch `[lane_0, mov_0, lane_1, ...]` into a cached continuous `RouteGeometry`."""
        key = tuple(lane_ids)
        cached = self._route_cache.get(key)
        if cached is not None:
            return cached
        if not key:
            raise ValueError("Route must contain at least one lane.")

        paths: list[PolylinePath] = []
        meta: list[tuple[Literal["lane", "movement"], str, str | None, TurnClass | Literal["NONE"], float]] = []
        mov_ids: list[str] = []

        for idx, lid in enumerate(key):
            lane = self.lanes[lid]
            paths.append(lane.path)
            meta.append(("lane", lid, lane.to_junction, "NONE", lane.speed_limit_mps))
            if idx + 1 < len(key):
                nxt_lid = key[idx + 1]
                mov = self.movement_between(lid, nxt_lid)
                if mov is None:
                    raise ValueError(f"No movement connecting lane {lid!r} -> {nxt_lid!r}.")
                mov_ids.append(mov.movement_id)
                paths.append(mov.path)
                meta.append(("movement", mov.movement_id, mov.junction_id, mov.turn, mov.speed_limit_mps))

        combined_path, intervals = PolylinePath.concat(paths, resample_ds=0.25)
        segments = tuple(
            RouteSegment(
                kind=m[0],
                seg_id=m[1],
                s_start=iv[0],
                s_end=iv[1],
                junction_id=m[2],
                turn=m[3],
                speed_limit_mps=m[4],
            )
            for m, iv in zip(meta, intervals)
        )
        seg_s_ends = np.array([s.s_end for s in segments], dtype=np.float64)
        geom = RouteGeometry(
            lane_ids=key,
            movement_ids=tuple(mov_ids),
            path=combined_path,
            segments=segments,
            seg_s_ends=seg_s_ends,
        )
        self._route_cache[key] = geom
        return geom


# =============================================================================
# Conflict Zone Precomputation Helper
# =============================================================================


def _compute_junction_conflicts(
    junction_movements: Sequence[Movement],
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    sample_ds: float = 0.25,
) -> tuple[ConflictZone, ...]:
    """Compute exact 2D swept-OBB conflict zones for all movement pairs at one junction."""
    n = len(junction_movements)
    if n < 2:
        return ()
    conflicts: list[ConflictZone] = []
    for i in range(n - 1):
        ma = junction_movements[i]
        for j in range(i + 1, n):
            mb = junction_movements[j]
            if ma.from_lane_id == mb.from_lane_id:
                ctype: ConflictType = "diverging"
            elif ma.to_lane_id == mb.to_lane_id:
                ctype = "merging"
            else:
                ctype = "crossing"
            cz = compute_movement_conflict_zone(
                ma.movement_id,
                ma.path,
                mb.movement_id,
                mb.path,
                conflict_type=ctype,
                length_m=vehicle_length_m,
                width_m=vehicle_width_m,
                sample_ds=sample_ds,
            )
            if cz is not None:
                conflicts.append(cz)
    return tuple(conflicts)


# =============================================================================
# Procedural Multi-Intersection City Grid Builder
# =============================================================================


def _resolve_block_lengths(spec: float | Sequence[float], count: int) -> list[float]:
    if count <= 0:
        return []
    if isinstance(spec, (int, float)):
        val = float(spec)
        if val <= 25.0:
            raise ValueError(f"Block length {val}m must be > 25m.")
        return [val] * count
    vals = [float(v) for v in spec]
    if len(vals) != count:
        raise ValueError(f"Expected {count} block lengths, got {len(vals)}.")
    if any(v <= 25.0 for v in vals):
        raise ValueError("All block lengths must be > 25m.")
    return vals


def _resolve_road_speed(
    speed_limit: float | tuple[float, float] | Mapping[Any, float] | Callable[[str, int], float],
    orientation: Literal["h", "v"],
    index: int,
) -> float:
    if isinstance(speed_limit, (int, float)):
        return float(speed_limit)
    if isinstance(speed_limit, tuple) and len(speed_limit) == 2:
        return float(speed_limit[0] if orientation == "h" else speed_limit[1])
    if callable(speed_limit):
        return float(speed_limit(orientation, index))
    if isinstance(speed_limit, Mapping):
        if (orientation, index) in speed_limit:
            return float(speed_limit[(orientation, index)])
        if orientation in speed_limit:
            return float(speed_limit[orientation])
        return float(speed_limit.get("default", 13.89))
    raise TypeError(f"Unsupported speed_limit specification: {type(speed_limit)!r}")


def _classify_turn(t_in: tuple[float, float], t_out: tuple[float, float]) -> TurnClass:
    dot = t_in[0] * t_out[0] + t_in[1] * t_out[1]
    cross = t_in[0] * t_out[1] - t_in[1] * t_out[0]
    if dot > 0.707:
        return "S"
    if dot < -0.707:
        return "U"
    return "L" if cross > 0.0 else "R"


def _build_grid_signal_plan(
    junction_id: str,
    movements: Sequence[Movement],
    conflicts: Sequence[ConflictZone],
    *,
    style: SignalStyle,
    green_s: float,
    yellow_s: float,
    all_red_s: float,
    offset_s: float,
) -> SignalPlan:
    """Construct a valid coordinated NEMA signal plan with explicit yellow + all-red clearance."""
    movs = tuple(sorted(movements, key=lambda m: m.movement_id))
    mov_ids = tuple(m.movement_id for m in movs)
    n = len(movs)

    def _encode(active_pred: Callable[[Movement], bool], active_ch: str = "G") -> str:
        return "".join(active_ch if active_pred(m) else "r" for m in movs)

    # Determine approach heading of each movement from its start tangent
    # Cardinal direction of travel: E (+x), W (-x), N (+y), S (-y)
    mov_dir: dict[str, str] = {}
    for m in movs:
        yaw0 = float(m.path.yaw[0])
        cx, cy = math.cos(yaw0), math.sin(yaw0)
        if abs(cx) >= abs(cy):
            mov_dir[m.movement_id] = "E" if cx > 0.0 else "W"
        else:
            mov_dir[m.movement_id] = "N" if cy > 0.0 else "S"

    groups: list[tuple[float, Callable[[Movement], bool]]] = []
    if style == "split":
        # 4-approach split-phase: zero left-turn blocking on 1-lane streets, 0 conflicts
        for d in ("E", "W", "N", "S"):
            if any(mov_dir[m.movement_id] == d for m in movs):
                groups.append((green_s, lambda m, _d=d: mov_dir[m.movement_id] == _d))
    elif style == "nema_protected":
        # 4-phase NEMA protected dual-ring: EW_SR, EW_L, NS_SR, NS_L
        ew_sr = lambda m: mov_dir[m.movement_id] in ("E", "W") and m.turn in ("S", "R")
        ew_l = lambda m: mov_dir[m.movement_id] in ("E", "W") and m.turn == "L"
        ns_sr = lambda m: mov_dir[m.movement_id] in ("N", "S") and m.turn in ("S", "R")
        ns_l = lambda m: mov_dir[m.movement_id] in ("N", "S") and m.turn == "L"
        for dur, pred in (
            (green_s, ew_sr),
            (max(8.0, 0.55 * green_s), ew_l),
            (green_s, ns_sr),
            (max(8.0, 0.55 * green_s), ns_l),
        ):
            if any(pred(m) for m in movs):
                groups.append((dur, pred))
    else:
        raise ValueError(f"Unknown signal_style: {style!r}")

    all_red_str = "r" * n
    phases: list[tuple[float, str]] = []
    for dur, pred in groups:
        phases.append((float(dur), _encode(pred, "G")))
        phases.append((float(yellow_s), _encode(pred, "y")))
        phases.append((float(all_red_s), all_red_str))

    plan = SignalPlan(
        junction_id=junction_id,
        program_id=f"nema_{style}",
        movement_ids=mov_ids,
        phases=tuple(phases),
        offset_s=float(offset_s),
    )
    ok, errs = validate_signal_plan(
        plan,
        conflicts,
        min_yellow_s=max(2.5, yellow_s - 1e-6),
        require_all_red=True,
        min_all_red_s=max(0.5, all_red_s - 1e-6),
    )
    return SignalPlan(
        junction_id=plan.junction_id,
        program_id=plan.program_id,
        movement_ids=plan.movement_ids,
        phases=plan.phases,
        offset_s=plan.offset_s,
        is_valid=ok,
        validation_errors=tuple(errs),
    )


def build_grid_network(
    rows: int,
    cols: int,
    block_lengths_x: float | Sequence[float] = 120.0,
    block_lengths_y: float | Sequence[float] = 120.0,
    *,
    lanes_per_direction: int = 1,
    lane_width: float = 3.5,
    speed_limit: float | tuple[float, float] | Mapping[Any, float] | Callable[[str, int], float] = 13.89,
    name: str | None = None,
    fringe_length: float = 90.0,
    junction_half_size: float | None = None,
    signal_style: SignalStyle | None = None,
    green_s: float = 14.0,
    yellow_s: float = 3.0,
    all_red_s: float = 1.0,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
) -> RoadNetwork:
    """Build a clean right-hand-traffic procedural `rows x cols` urban grid network.

    Supports arbitrary `1x1`, `1x2`, `2x2`, `2x3`, `3x3`, `4x4`, `lanes_per_direction >= 1`,
    asymmetric block lengths, and mixed speed limits. Parallel and opposing lanes are
    strictly separated by `lane_width` (`3.5 m > 1.85 m` vehicle width), while turns and
    cross-traffic follow smooth cubic Bezier arcs with exact precomputed unshrunk 2D
    swept-OBB conflict zones. For `lanes_per_direction >= 2`, lane index `0` is the
    rightmost (curb) lane (`S`/`R`), lane index `lanes_per_direction - 1` is the leftmost
    (inner) lane (`S`/`L`), and any middle lanes carry straight (`S`) movements.
    Generates valid coordinated NEMA fixed-time signal plans (`3.0 s` yellow + `1.0 s`
    all-red clearance) and 4 full-roadway crosswalk slots per intersection.
    """
    n_lanes = int(lanes_per_direction)
    if rows < 1 or cols < 1:
        raise ValueError(f"Grid requires rows >= 1 and cols >= 1, got ({rows}, {cols}).")
    if n_lanes < 1:
        raise ValueError(f"lanes_per_direction must be >= 1, got {lanes_per_direction}.")
    if lane_width <= vehicle_width_m + 0.2:
        raise ValueError(f"lane_width {lane_width}m must exceed vehicle_width {vehicle_width_m}m.")

    eff_j_half = (
        float(junction_half_size)
        if junction_half_size is not None
        else (9.0 if n_lanes == 1 else float(n_lanes) * float(lane_width) + 5.0)
    )
    min_j_half = float(n_lanes) * float(lane_width) + 2.0
    if eff_j_half < min_j_half:
        raise ValueError(
            f"junction_half_size {eff_j_half}m too small for {n_lanes} lane(s)/dir x lane_width {lane_width}m "
            f"(minimum {min_j_half:.2f}m)."
        )
    eff_signal_style: SignalStyle = (
        signal_style if signal_style is not None else ("split" if n_lanes == 1 else "nema_protected")
    )

    bx = _resolve_block_lengths(block_lengths_x, cols - 1)
    by = _resolve_block_lengths(block_lengths_y, rows - 1)
    net_name = name or f"grid_{rows}x{cols}"

    xs = [float(fringe_length)]
    for dx in bx:
        xs.append(xs[-1] + dx)
    ys = [float(fringe_length)]
    for dy in by:
        ys.append(ys[-1] + dy)

    node_xy: dict[str, tuple[float, float]] = {}
    is_real_inter: dict[str, bool] = {}

    for r in range(rows):
        for c in range(cols):
            jid = f"J_{r}_{c}"
            node_xy[jid] = (xs[c], ys[r])
            is_real_inter[jid] = True

    # Fringe boundary nodes
    for r in range(rows):
        node_xy[f"W_{r}"] = (0.0, ys[r])
        is_real_inter[f"W_{r}"] = False
        node_xy[f"E_{r}"] = (xs[-1] + float(fringe_length), ys[r])
        is_real_inter[f"E_{r}"] = False
    for c in range(cols):
        node_xy[f"S_{c}"] = (xs[c], 0.0)
        is_real_inter[f"S_{c}"] = False
        node_xy[f"N_{c}"] = (xs[c], ys[-1] + float(fringe_length))
        is_real_inter[f"N_{c}"] = False

    half_lw = 0.5 * float(lane_width)
    j_setback = float(eff_j_half)

    lanes: dict[str, ApproachLane] = {}
    entry_lane_ids: list[str] = []
    exit_lane_ids: list[str] = []

    def add_directed_lane(u: str, v: str, spd: float) -> None:
        ux, uy = node_xy[u]
        vx, vy = node_xy[v]
        dx, dy = vx - ux, vy - uy
        dist = math.hypot(dx, dy)
        tx, ty = dx / dist, dy / dist
        # Right-hand traffic offset: 90 deg clockwise from travel tangent = (ty, -tx)
        rx, ry = ty, -tx
        s0 = j_setback if is_real_inter[u] else 0.0
        s1 = dist - (j_setback if is_real_inter[v] else 0.0)
        if s1 - s0 < 5.0:
            raise ValueError(f"Road segment {u}->{v} too short ({s1 - s0:.2f}m) after junction setback.")

        edge_id = f"{u}_to_{v}"
        is_ent = not is_real_inter[u]
        is_ext = not is_real_inter[v]
        for lane_idx in range(n_lanes):
            # lane_idx=0 is rightmost/curb lane; lane_idx=n_lanes-1 is leftmost/inner lane.
            # When n_lanes==1, lat_off == half_lw identically (bit-for-bit backward compatible).
            lat_off = half_lw if n_lanes == 1 else (float(n_lanes) - 0.5 - float(lane_idx)) * float(lane_width)
            p0 = (ux + s0 * tx + lat_off * rx, uy + s0 * ty + lat_off * ry)
            p1 = (ux + s1 * tx + lat_off * rx, uy + s1 * ty + lat_off * ry)
            lane_id = f"{edge_id}_{lane_idx}"
            path = PolylinePath.from_points([p0, p1], resample_ds=0.5, smooth=False)
            lanes[lane_id] = ApproachLane(
                lane_id=lane_id,
                edge_id=edge_id,
                from_junction=u,
                to_junction=v,
                lane_index=lane_idx,
                width_m=float(lane_width),
                speed_limit_mps=float(spd),
                path=path,
                is_entry=is_ent,
                is_exit=is_ext,
            )
            if is_ent:
                entry_lane_ids.append(lane_id)
            if is_ext:
                exit_lane_ids.append(lane_id)

    # Horizontal bidirectional links (row by row)
    for r in range(rows):
        spd_h = _resolve_road_speed(speed_limit, "h", r)
        chain = [f"W_{r}"] + [f"J_{r}_{c}" for c in range(cols)] + [f"E_{r}"]
        for k in range(len(chain) - 1):
            add_directed_lane(chain[k], chain[k + 1], spd_h)
            add_directed_lane(chain[k + 1], chain[k], spd_h)

    # Vertical bidirectional links (col by col)
    for c in range(cols):
        spd_v = _resolve_road_speed(speed_limit, "v", c)
        chain = [f"S_{c}"] + [f"J_{r}_{c}" for r in range(rows)] + [f"N_{c}"]
        for k in range(len(chain) - 1):
            add_directed_lane(chain[k], chain[k + 1], spd_v)
            add_directed_lane(chain[k + 1], chain[k], spd_v)

    # Group incoming/outgoing lanes by node
    inc_by_node: dict[str, list[ApproachLane]] = {nid: [] for nid in node_xy}
    out_by_node: dict[str, list[ApproachLane]] = {nid: [] for nid in node_xy}
    for lane in lanes.values():
        inc_by_node[lane.to_junction].append(lane)
        out_by_node[lane.from_junction].append(lane)

    movements: dict[str, Movement] = {}
    junctions: dict[str, Junction] = {}

    mean_bx = float(np.mean(bx)) if bx else float(fringe_length)
    mean_by = float(np.mean(by)) if by else float(fringe_length)
    mean_spd = float(np.mean([l.speed_limit_mps for l in lanes.values()]))

    for nid, xy in node_xy.items():
        inc_lanes = sorted(inc_by_node[nid], key=lambda l: l.lane_id)
        out_lanes = sorted(out_by_node[nid], key=lambda l: l.lane_id)

        if not is_real_inter[nid]:
            junctions[nid] = Junction(
                junction_id=nid,
                xy=xy,
                radius_m=0.0,
                incoming_lane_ids=tuple(l.lane_id for l in inc_lanes),
                outgoing_lane_ids=tuple(l.lane_id for l in out_lanes),
                movement_ids=(),
                conflicts=(),
                signal_plan=None,
                crosswalks=(),
                is_intersection=False,
            )
            continue

        j_movs: list[Movement] = []
        for in_l in inc_lanes:
            p0 = (float(in_l.path.xy[-1, 0]), float(in_l.path.xy[-1, 1]))
            y0 = float(in_l.path.yaw[-1])
            t0 = (math.cos(y0), math.sin(y0))
            for out_l in out_lanes:
                # Exclude U-turns back to exact origin node
                if out_l.to_junction == in_l.from_junction:
                    continue
                p1 = (float(out_l.path.xy[0, 0]), float(out_l.path.xy[0, 1]))
                y1 = float(out_l.path.yaw[0])
                t1 = (math.cos(y1), math.sin(y1))
                turn = _classify_turn(t0, t1)
                if turn == "U":
                    continue
                if n_lanes >= 2:
                    # Multi-lane lane-discipline movements:
                    # - Straight: lane-preserving (no mid-box lane weave)
                    # - Right turn: rightmost/outer lane (0) -> rightmost/outer lane (0)
                    # - Left turn: leftmost/inner lane (n_lanes-1) -> leftmost/inner lane (n_lanes-1)
                    if turn == "S" and in_l.lane_index != out_l.lane_index:
                        continue
                    if turn == "R" and not (in_l.lane_index == 0 and out_l.lane_index == 0):
                        continue
                    if turn == "L" and not (
                        in_l.lane_index == n_lanes - 1 and out_l.lane_index == n_lanes - 1
                    ):
                        continue
                bez_pts = cubic_bezier_polyline(p0, t0, p1, t1, n_samples=41)
                mov_path = PolylinePath.from_points(bez_pts, resample_ds=0.20, smooth=False)
                mid = f"{in_l.lane_id}->{out_l.lane_id}"
                mov = Movement(
                    movement_id=mid,
                    junction_id=nid,
                    from_lane_id=in_l.lane_id,
                    to_lane_id=out_l.lane_id,
                    from_edge_id=in_l.edge_id,
                    to_edge_id=out_l.edge_id,
                    turn=turn,
                    speed_limit_mps=min(in_l.speed_limit_mps, out_l.speed_limit_mps),
                    path=mov_path,
                )
                movements[mid] = mov
                j_movs.append(mov)

        conflicts = _compute_junction_conflicts(
            j_movs,
            vehicle_length_m=vehicle_length_m,
            vehicle_width_m=vehicle_width_m,
            sample_ds=0.25,
        )

        # Coordinated arterial offset based on grid coordinates (r, c)
        _, r_str, c_str = nid.split("_")
        r_idx, c_idx = int(r_str), int(c_str)
        travel_offset = (c_idx * mean_bx + r_idx * mean_by) / max(1.0, mean_spd)
        sig_plan = _build_grid_signal_plan(
            nid,
            j_movs,
            conflicts,
            style=eff_signal_style,
            green_s=green_s,
            yellow_s=yellow_s,
            all_red_s=all_red_s,
            offset_s=travel_offset,
        )

        # 4 standard crosswalks positioned right inside stop-lines spanning the full roadway width
        jx, jy = xy
        cw_off = j_setback - 1.5
        cw_half_span = float(lane_width) + 0.5 if n_lanes == 1 else float(n_lanes) * float(lane_width) + 0.5
        crosswalks = (
            Crosswalk(f"{nid}_cw_W", nid, (jx - cw_off, jy - cw_half_span), (jx - cw_off, jy + cw_half_span), 3.0),
            Crosswalk(f"{nid}_cw_E", nid, (jx + cw_off, jy - cw_half_span), (jx + cw_off, jy + cw_half_span), 3.0),
            Crosswalk(f"{nid}_cw_S", nid, (jx - cw_half_span, jy - cw_off), (jx + cw_half_span, jy - cw_off), 3.0),
            Crosswalk(f"{nid}_cw_N", nid, (jx - cw_half_span, jy + cw_off), (jx + cw_half_span, jy + cw_off), 3.0),
        )

        junctions[nid] = Junction(
            junction_id=nid,
            xy=xy,
            radius_m=j_setback,
            incoming_lane_ids=tuple(l.lane_id for l in inc_lanes),
            outgoing_lane_ids=tuple(l.lane_id for l in out_lanes),
            movement_ids=tuple(sorted(m.movement_id for m in j_movs)),
            conflicts=conflicts,
            signal_plan=sig_plan,
            crosswalks=crosswalks,
            is_intersection=True,
        )

    return RoadNetwork(
        name=net_name,
        junctions=junctions,
        lanes=lanes,
        movements=movements,
        entry_lane_ids=sorted(entry_lane_ids),
        exit_lane_ids=sorted(exit_lane_ids),
    )


# =============================================================================
# SUMO `.net.xml` Importer (`sumolib`)
# =============================================================================


def _sumo_dir_to_turn(direction: str) -> TurnClass:
    d = str(direction).lower()
    if d == "s":
        return "S"
    if d == "l":
        return "L"
    if d == "r":
        return "R"
    return "U"


def _extract_sumo_via_points(
    net: Any,
    conn: Any,
    from_shape: list[tuple[float, float]],
    to_shape: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Extract full internal `:J` polyline across single or chained SUMO `via` lanes."""
    pts: list[tuple[float, float]] = [tuple(from_shape[-1][:2])]
    via_id = conn.getViaLaneID()
    visited: set[str] = set()
    hops = 0
    while via_id and via_id not in visited and hops < 5:
        visited.add(via_id)
        hops += 1
        try:
            via_lane = net.getLane(via_id)
        except Exception:
            break
        v_shape = [(float(p[0]), float(p[1])) for p in via_lane.getShape()]
        pts.extend(v_shape)
        # Follow chained internal connection if SUMO splits internal lane at an internal junction
        nxt_via = ""
        for out_c in via_lane.getOutgoing():
            cand_via = out_c.getViaLaneID()
            if cand_via and cand_via not in visited:
                nxt_via = cand_via
                break
            to_l = out_c.getToLane()
            if to_l is not None and to_l.getEdge().getFunction() == "internal":
                cand_id = to_l.getID()
                if cand_id not in visited:
                    nxt_via = cand_id
                    break
        via_id = nxt_via

    pts.append(tuple(to_shape[0][:2]))
    # Deduplicate adjacent near-identical points
    dedup: list[tuple[float, float]] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-4:
            dedup.append(pt)

    if len(dedup) < 2:
        # Zero-length internal gap: add tiny 0.2m continuation along approach tangent
        p_end = from_shape[-1]
        p_prev = from_shape[-2] if len(from_shape) >= 2 else (p_end[0] - 1.0, p_end[1])
        dx, dy = p_end[0] - p_prev[0], p_end[1] - p_prev[1]
        norm = max(1e-9, math.hypot(dx, dy))
        dedup = [(p_end[0], p_end[1]), (p_end[0] + 0.2 * dx / norm, p_end[1] + 0.2 * dy / norm)]
    return dedup


def load_sumo_network(
    net_xml_path: str | Path,
    *,
    name: str | None = None,
    include_uturns: bool = False,
    compute_conflict_zones: bool = True,
    strict_signals: bool = False,
    min_yellow_s: float = 2.5,
    allow_permissive_g: bool = False,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
) -> RoadNetwork:
    """Import a SUMO `.net.xml` (or `.net.xml.gz`) into our unified `RoadNetwork`.

    Extracts passenger approach lanes, exact internal `:J` turning polylines, crosswalks,
    swept-OBB conflict zones, and `<tlLogic>` signal programs. Every loaded `SignalPlan`
    is audited by `validate_signal_plan` (audit rule I-B2); broken zero-yellow plans
    (e.g. RESCO `saltlake2` dummy 5 s RL catalogs) are flagged `is_valid=False` (or raise
    `ValueError` if `strict_signals=True`).
    """
    import sumolib  # lazy optional dependency

    path = Path(net_xml_path)
    if not path.exists():
        raise FileNotFoundError(f"SUMO network not found: {path}")

    snet = sumolib.net.readNet(str(path), withInternal=True, withPrograms=True)
    net_name = name or path.name.replace(".net.xml.gz", "").replace(".net.xml", "")

    # 1. Extract all normal passenger lanes
    lanes: dict[str, ApproachLane] = {}
    raw_shapes: dict[str, list[tuple[float, float]]] = {}
    normal_edges = [e for e in snet.getEdges() if e.getFunction() == ""]

    for edge in normal_edges:
        from_node_id = str(edge.getFromNode().getID())
        to_node_id = str(edge.getToNode().getID())
        edge_id = str(edge.getID())
        for lane in edge.getLanes():
            if not lane.allows("passenger"):
                continue
            shape = [(float(p[0]), float(p[1])) for p in lane.getShape()]
            if len(shape) < 2:
                continue
            try:
                poly = PolylinePath.from_points(shape, resample_ds=0.5, smooth=False)
            except ValueError:
                continue
            if poly.total_length < 0.2:
                continue
            lid = str(lane.getID())
            raw_shapes[lid] = shape
            lanes[lid] = ApproachLane(
                lane_id=lid,
                edge_id=edge_id,
                from_junction=from_node_id,
                to_junction=to_node_id,
                lane_index=int(lane.getIndex()),
                width_m=float(lane.getWidth()),
                speed_limit_mps=float(lane.getSpeed()),
                path=poly,
            )

    # 2. Extract passenger-to-passenger connections / movements
    movements: dict[str, Movement] = {}
    movs_by_junc: dict[str, list[Movement]] = {}
    junc_to_tls: dict[str, str] = {}
    has_incoming_conn: set[str] = set()
    has_outgoing_conn: set[str] = set()

    for edge in normal_edges:
        for _, conns in edge.getOutgoing().items():
            for conn in conns:
                fl = conn.getFromLane()
                tl = conn.getToLane()
                if fl is None or tl is None:
                    continue
                fl_id = str(fl.getID())
                tl_id = str(tl.getID())
                if fl_id not in lanes or tl_id not in lanes:
                    continue
                turn = _sumo_dir_to_turn(conn.getDirection())
                if turn == "U" and not include_uturns:
                    continue

                jid = lanes[fl_id].to_junction
                via_pts = _extract_sumo_via_points(snet, conn, raw_shapes[fl_id], raw_shapes[tl_id])
                try:
                    mov_path = PolylinePath.from_points(via_pts, resample_ds=0.25, smooth=len(via_pts) > 3)
                except ValueError:
                    continue

                mid = f"{fl_id}->{tl_id}"
                if mid in movements:
                    continue
                tls_id = str(conn.getTLSID() or "")
                tl_idx = int(conn.getTLLinkIndex()) if tls_id else -1

                mov = Movement(
                    movement_id=mid,
                    junction_id=jid,
                    from_lane_id=fl_id,
                    to_lane_id=tl_id,
                    from_edge_id=lanes[fl_id].edge_id,
                    to_edge_id=lanes[tl_id].edge_id,
                    turn=turn,
                    speed_limit_mps=min(lanes[fl_id].speed_limit_mps, lanes[tl_id].speed_limit_mps),
                    path=mov_path,
                    tl_link_index=tl_idx,
                )
                movements[mid] = mov
                movs_by_junc.setdefault(jid, []).append(mov)
                if tls_id and jid not in junc_to_tls:
                    junc_to_tls[jid] = tls_id
                has_outgoing_conn.add(fl_id)
                has_incoming_conn.add(tl_id)

    # Mark entry/exit perimeter lanes
    entry_lane_ids: list[str] = []
    exit_lane_ids: list[str] = []
    updated_lanes: dict[str, ApproachLane] = {}
    for lid, lane in lanes.items():
        is_ent = (lid not in has_incoming_conn) and (lid in has_outgoing_conn)
        is_ext = (lid not in has_outgoing_conn) and (lid in has_incoming_conn)
        updated_lanes[lid] = ApproachLane(
            lane_id=lane.lane_id,
            edge_id=lane.edge_id,
            from_junction=lane.from_junction,
            to_junction=lane.to_junction,
            lane_index=lane.lane_index,
            width_m=lane.width_m,
            speed_limit_mps=lane.speed_limit_mps,
            path=lane.path,
            is_entry=is_ent,
            is_exit=is_ext,
        )
        if is_ent:
            entry_lane_ids.append(lid)
        if is_ext:
            exit_lane_ids.append(lid)
    lanes = updated_lanes

    # 3. Extract pedestrian crosswalks
    crosswalks_by_junc: dict[str, list[Crosswalk]] = {}
    for edge in snet.getEdges():
        if edge.getFunction() != "crossing":
            continue
        for lane in edge.getLanes():
            shp = lane.getShape()
            if len(shp) < 2:
                continue
            # Crossing edge ID in SUMO is `:<junction_id>_c<idx>`
            eid = str(edge.getID())
            jid = eid[1:].rsplit("_c", 1)[0] if eid.startswith(":") and "_c" in eid else str(edge.getFromNode().getID())
            cw = Crosswalk(
                crosswalk_id=str(lane.getID()),
                junction_id=jid,
                start_xy=(float(shp[0][0]), float(shp[0][1])),
                end_xy=(float(shp[-1][0]), float(shp[-1][1])),
                width_m=float(lane.getWidth()),
            )
            crosswalks_by_junc.setdefault(jid, []).append(cw)

    # 4. Extract & validate SUMO `<tlLogic>` signal programs
    tls_programs: dict[str, tuple[str, list[tuple[float, str]], float]] = {}
    for tl in snet.getTrafficLights():
        tid = str(tl.getID())
        progs = tl.getPrograms()
        if not progs:
            continue
        chosen_pid = "fixed" if "fixed" in progs else ("0" if "0" in progs else next(iter(progs)))
        prog = progs[chosen_pid]
        phases = [(float(ph.duration), str(ph.state)) for ph in prog.getPhases()]
        offset = float(prog.getOffset()) if hasattr(prog, "getOffset") else 0.0
        tls_programs[tid] = (str(chosen_pid), phases, offset)

    # Group lanes by node
    inc_by_node: dict[str, list[str]] = {}
    out_by_node: dict[str, list[str]] = {}
    for lane in lanes.values():
        inc_by_node.setdefault(lane.to_junction, []).append(lane.lane_id)
        out_by_node.setdefault(lane.from_junction, []).append(lane.lane_id)

    # 5. Build Junction objects with swept-OBB conflicts and validated SignalPlans
    junctions: dict[str, Junction] = {}
    relevant_node_ids = set(inc_by_node.keys()) | set(out_by_node.keys())
    node_map = {str(n.getID()): n for n in snet.getNodes()}

    for nid in sorted(relevant_node_ids):
        snode = node_map.get(nid)
        coord = snode.getCoord() if snode is not None else (0.0, 0.0)
        xy = (float(coord[0]), float(coord[1]))
        inc_ids = tuple(sorted(inc_by_node.get(nid, ())))
        out_ids = tuple(sorted(out_by_node.get(nid, ())))
        j_movs = sorted(movs_by_junc.get(nid, ()), key=lambda m: m.movement_id)

        # Estimate junction radius from distances of incoming/outgoing endpoints to center
        radii = [
            math.hypot(float(lanes[lid].path.xy[-1, 0]) - xy[0], float(lanes[lid].path.xy[-1, 1]) - xy[1])
            for lid in inc_ids
        ] + [
            math.hypot(float(lanes[lid].path.xy[0, 0]) - xy[0], float(lanes[lid].path.xy[0, 1]) - xy[1])
            for lid in out_ids
        ]
        radius_m = float(np.median(radii)) if radii else 0.0

        # Real intersection if >= 2 distinct incoming edges or >= 3 connected movements with crossing potential
        inc_edges = {lanes[lid].edge_id for lid in inc_ids}
        out_edges = {lanes[lid].edge_id for lid in out_ids}
        tls_key = junc_to_tls.get(nid, nid)
        is_inter = (len(inc_edges) >= 2 and len(out_edges) >= 2) or (tls_key in tls_programs)

        conflicts: tuple[ConflictZone, ...] = ()
        if compute_conflict_zones and len(j_movs) >= 2:
            conflicts = _compute_junction_conflicts(
                j_movs,
                vehicle_length_m=vehicle_length_m,
                vehicle_width_m=vehicle_width_m,
                sample_ds=0.35,
            )

        sig_plan: SignalPlan | None = None
        if tls_key in tls_programs:
            prog_id, raw_phases, offset = tls_programs[tls_key]
            ctrl_movs = [m for m in j_movs if m.tl_link_index >= 0]
            if ctrl_movs and raw_phases:
                mov_ids = tuple(m.movement_id for m in ctrl_movs)
                projected_phases: list[tuple[float, str]] = []
                for dur, state_str in raw_phases:
                    chars = [
                        state_str[m.tl_link_index] if 0 <= m.tl_link_index < len(state_str) else "G"
                        for m in ctrl_movs
                    ]
                    projected_phases.append((dur, "".join(chars)))
                raw_plan = SignalPlan(
                    junction_id=nid,
                    program_id=prog_id,
                    movement_ids=mov_ids,
                    phases=tuple(projected_phases),
                    offset_s=offset,
                )
                ok, errs = validate_signal_plan(
                    raw_plan,
                    conflicts,
                    min_yellow_s=min_yellow_s,
                    require_all_red=False,
                    allow_permissive_g=allow_permissive_g,
                )
                sig_plan = SignalPlan(
                    junction_id=raw_plan.junction_id,
                    program_id=raw_plan.program_id,
                    movement_ids=raw_plan.movement_ids,
                    phases=raw_plan.phases,
                    offset_s=raw_plan.offset_s,
                    is_valid=ok,
                    validation_errors=tuple(errs),
                )
                if strict_signals and not ok:
                    raise ValueError(
                        f"Invalid SignalPlan at junction {nid!r} in {path.name}: {errs[:3]}"
                    )

        junctions[nid] = Junction(
            junction_id=nid,
            xy=xy,
            radius_m=radius_m,
            incoming_lane_ids=inc_ids,
            outgoing_lane_ids=out_ids,
            movement_ids=tuple(m.movement_id for m in j_movs),
            conflicts=conflicts,
            signal_plan=sig_plan,
            crosswalks=tuple(crosswalks_by_junc.get(nid, ())),
            is_intersection=is_inter,
        )

    return RoadNetwork(
        name=net_name,
        junctions=junctions,
        lanes=lanes,
        movements=movements,
        entry_lane_ids=sorted(entry_lane_ids),
        exit_lane_ids=sorted(exit_lane_ids),
    )


__all__ = [
    "ApproachLane",
    "Crosswalk",
    "GRAVITY_MPS2",
    "Junction",
    "Movement",
    "RoadNetwork",
    "RouteGeometry",
    "RouteSegment",
    "SignalPlan",
    "SignalStyle",
    "TurnClass",
    "build_grid_network",
    "load_sumo_network",
    "validate_signal_plan",
]
