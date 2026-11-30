"""Unified 2D road network graph, signal-plan validator, and route geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math
from typing import Literal

import numpy as np

from nextgen.env.geometry import (
    GRAVITY_MPS2,
    ConflictType,
    ConflictZone,
    PolylinePath,
    backward_brake_pass,
    compute_movement_conflict_zone,
    curvature_envelope,
)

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
    """Pedestrian crosswalk geometry on a junction approach or exit."""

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
        idx = min(int(np.searchsorted(cum, t_mod, side="right")), len(self.phases) - 1)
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


def _is_green(ch: str) -> bool:
    return ch in ("G", "g")


def _is_yellow(ch: str) -> bool:
    return ch in ("y", "Y")


def _is_red(ch: str) -> bool:
    return ch in ("r", "R", "s")


def validate_signal_plan(
    plan: SignalPlan,
    conflicts: Sequence[ConflictZone] = (),
    *,
    min_yellow_s: float = 2.5,
    require_all_red: bool = False,
    min_all_red_s: float = 0.5,
    allow_permissive_g: bool = False,
) -> tuple[bool, list[str]]:
    """Strictly validate a `SignalPlan` for clearance timing and crossing exclusivity.

    Rejects zero/non-finite phase durations, mismatched state string lengths, starved
    movements, missing/short yellow or all-red clearance, yellow returning straight to
    green, and simultaneous green/yellow on crossing conflict pairs.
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

    mov_to_idx = {mid: i for i, mid in enumerate(plan.movement_ids)}

    for m_idx, mid in enumerate(plan.movement_ids):
        if not any(_is_green(state[m_idx]) for _, state in plan.phases):
            errors.append(f"Movement {mid} is starved (never receives green 'G'/'g' in cycle).")

    for cz in conflicts:
        if cz.conflict_type != "crossing":
            continue
        ia = mov_to_idx.get(cz.movement_a)
        ib = mov_to_idx.get(cz.movement_b)
        if ia is None or ib is None or ia == ib:
            continue
        for p_idx, (_, state) in enumerate(plan.phases):
            sa, sb = state[ia], state[ib]
            a_g, b_g = _is_green(sa), _is_green(sb)
            a_y, b_y = _is_yellow(sa), _is_yellow(sb)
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

    any_green_transition = False
    any_yellow_seen = False
    for m_idx, mid in enumerate(plan.movement_ids):
        for p_idx in range(n_ph):
            st_cur = plan.phases[p_idx][1][m_idx]
            p_nxt = (p_idx + 1) % n_ph
            st_nxt = plan.phases[p_nxt][1][m_idx]

            if _is_yellow(st_cur):
                any_yellow_seen = True
                if not _is_yellow(st_nxt) and not _is_red(st_nxt):
                    errors.append(
                        f"Movement {mid} transitions from yellow '{st_cur}' directly to '{st_nxt}' "
                        f"at phase {p_idx}->{p_nxt} without red clearance."
                    )

            if _is_green(st_cur) and not _is_green(st_nxt):
                any_green_transition = True
                if not _is_yellow(st_nxt):
                    errors.append(
                        f"Movement {mid} transitions directly '{st_cur}'->'{st_nxt}' "
                        f"at phase {p_idx}->{p_nxt} with missing yellow clearance."
                    )
                    continue
                y_dur = 0.0
                q = p_nxt
                steps = 0
                while steps < n_ph and _is_yellow(plan.phases[q][1][m_idx]):
                    y_dur += float(plan.phases[q][0])
                    q = (q + 1) % n_ph
                    steps += 1
                if y_dur + 1e-6 < min_yellow_s:
                    errors.append(
                        f"Movement {mid} yellow clearance {y_dur:.2f}s < "
                        f"min_yellow_s={min_yellow_s:.2f}s after phase {p_idx}."
                    )
                if not _is_red(plan.phases[q][1][m_idx]):
                    errors.append(
                        f"Movement {mid} yellow after phase {p_idx} does not terminate in red "
                        f"(lands on '{plan.phases[q][1][m_idx]}')."
                    )
                if require_all_red:
                    ar_dur = 0.0
                    r_steps = 0
                    while r_steps < n_ph and all(_is_red(ch) for ch in plan.phases[q][1]):
                        ar_dur += float(plan.phases[q][0])
                        q = (q + 1) % n_ph
                        r_steps += 1
                    if ar_dur + 1e-6 < min_all_red_s:
                        errors.append(
                            f"Movement {mid} all-red clearance {ar_dur:.2f}s < "
                            f"min_all_red_s={min_all_red_s:.2f}s after yellow following phase {p_idx}."
                        )

    if any_green_transition and not any_yellow_seen:
        errors.append("SignalPlan switches greens to red with zero yellow phases in entire cycle.")

    return len(errors) == 0, errors


@dataclass(frozen=True)
class Junction:
    """Intersection or boundary node in a `RoadNetwork`."""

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
    """Stitched continuous 2D polyline and segment table for a multi-intersection route."""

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
        """Return the current movement segment if inside one, else the next upcoming movement."""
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
        """Compute physically feasible speed ceiling `v_cap(s)` along `self.path.s`.

        Combines vehicle `v_max_mps`, per-segment speed limits, and lateral tire friction
        with a backward braking pass so vehicles can always track `v_cap(s)` inside the
        combined friction circle `sqrt(a_lon^2 + a_lat^2) <= mu_lat * g`.
        """
        s_grid = self.path.s
        n = int(s_grid.shape[0])
        seg_limits = np.full(n, float(v_max_mps), dtype=np.float64)
        for seg in self.segments:
            mask = (s_grid >= seg.s_start - 1e-9) & (s_grid <= seg.s_end + 1e-9)
            seg_limits[mask] = np.minimum(seg_limits[mask], seg.speed_limit_mps)

        k_env = curvature_envelope(np.abs(self.path.kappa))
        v_curve = np.where(
            k_env > 1e-5,
            np.sqrt((lat_mu_fraction * mu_lat * GRAVITY_MPS2) / np.maximum(k_env, 1e-5)),
            float(v_max_mps),
        )
        v_cap = np.maximum(np.minimum(seg_limits, v_curve), 0.5)
        a_brake = max(
            0.5,
            min(curve_brake_fraction * abs(float(a_min_mps2)), 0.55 * float(mu_lat) * GRAVITY_MPS2),
        )
        return backward_brake_pass(s_grid, v_cap, a_brake)

    def compute_free_flow_times(
        self,
        v_max_mps: float,
        a_max_mps2: float,
        a_min_mps2: float,
        mu_lat: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute `(v_cap_grid, cum_free_time_from_s, total_free_flow_time_s)`."""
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
        """All real intersections (excluding fringe boundary nodes)."""
        return [j for j in self.junctions.values() if j.is_intersection]

    @property
    def conflict_junctions(self) -> list[Junction]:
        """All junctions that are real intersections or carry geometric conflict zones."""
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
        """Dijkstra shortest travel-time lane path from `origin_lane_id` to `dest_lane_id`.

        Passing `rng` adds tiny tie-breaking jitter (`<= 1e-3 s`) so equal-length Manhattan
        routes spread evenly across interior blocks.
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
        meta: list[
            tuple[Literal["lane", "movement"], str, str | None, TurnClass | Literal["NONE"], float]
        ] = []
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
                meta.append(
                    ("movement", mov.movement_id, mov.junction_id, mov.turn, mov.speed_limit_mps)
                )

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
        geom = RouteGeometry(
            lane_ids=key,
            movement_ids=tuple(mov_ids),
            path=combined_path,
            segments=segments,
            seg_s_ends=np.array([s.s_end for s in segments], dtype=np.float64),
        )
        self._route_cache[key] = geom
        return geom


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


# Re-export builders so callers importing from `nextgen.env.network` stay unaffected.
from nextgen.env.grid_builder import build_grid_network  # noqa: E402
from nextgen.env.sumo_loader import load_sumo_network  # noqa: E402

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
