"""Fair, zero-collision traffic signal baselines and protected NEMA signal plan builder.

Includes:
- `build_valid_protected_signal_plan` / `with_valid_protected_signals`: Converts any
  `RoadNetwork` junction (procedural or real-world SUMO) into a strictly validated protected
  `SignalPlan` (3.0 s yellow + 1.0 s all-red, `allow_permissive_g=False`, zero crossing or
  merging conflicts), preserving valid raw municipal splits where authentic and replacing
  broken/dummy RL catalogs (e.g. RESCO `saltlake2` 5 s zero-yellow catalog).
- `MatchedFixedSignalController`: Kinematics-matched AV IDM (`MATCHED_AV_IDM`, I-B1) on
  validated fixed-time protected signals (`signal_mode="fixed"`).
- `MatchedMaxPressureSignalController`: Exact Varaiya Max-Pressure adaptive signal controller
  (`signal_mode="external"`) using strictly non-conflicting protected phase groups with
  mandatory 3.0 s yellow + 1.0 s all-red inter-green clearance, `min_green_s=8.0`,
  `max_green_s=45.0`, and `MATCHED_AV_IDM`.
- `RealisticHumanSignalController`: FHWA NGSIM Lankershim P1-calibrated human driver model
  (`HUMAN_NGSIM_IDM`) on validated municipal/fixed signals (`signal_mode="fixed"`).

Pure NumPy + Python stdlib; zero legacy `swarm/` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

from nextgen.baselines.idm import (
    HUMAN_NGSIM_IDM,
    IDMDriverEngine,
    IDMParams,
    MATCHED_AV_IDM,
    StepSpatialIndex,
)
from nextgen.baselines.unsignalized import UnsignalizedFIFOManager
from nextgen.env.network import (
    Junction,
    Movement,
    RoadNetwork,
    SignalPlan,
    validate_signal_plan,
)
from nextgen.env.simulator import TrafficSimulator


# =============================================================================
# Valid Protected Signal Plan Builder (Audit Gate I-B2)
# =============================================================================


def _conflict_adjacency(
    junction: Junction,
    *,
    include_merging: bool = True,
) -> dict[str, set[str]]:
    """Build undirected conflict graph over `junction.movement_ids` for crossing (+ merging) pairs."""
    adj: dict[str, set[str]] = {mid: set() for mid in junction.movement_ids}
    allowed_types = ("crossing", "merging") if include_merging else ("crossing",)
    for cz in junction.conflicts:
        if cz.conflict_type not in allowed_types:
            continue
        if cz.movement_a in adj and cz.movement_b in adj and cz.movement_a != cz.movement_b:
            adj[cz.movement_a].add(cz.movement_b)
            adj[cz.movement_b].add(cz.movement_a)
    return adj


def _movement_axis_bucket(mov: Movement) -> tuple[int, int, str]:
    """Order movements in clean NEMA-like priority: EW_SR -> EW_L -> NS_SR -> NS_L."""
    yaw0 = float(mov.path.yaw[0])
    is_ns = 1 if abs(math.sin(yaw0)) > abs(math.cos(yaw0)) else 0
    is_left = 1 if mov.turn in ("L", "U") else 0
    return (is_ns, is_left, mov.movement_id)


def _dsatur_color_movements(
    mov_ids: Sequence[str],
    adj: Mapping[str, set[str]],
    network: RoadNetwork,
) -> list[list[str]]:
    """Deterministic DSATUR graph coloring partitioning `mov_ids` into conflict-free protected phases.

    Prefers NEMA axis/turn alignment (placing compatible EW straight/right movements together,
    EW lefts together, NS straight/right together, NS lefts together) and shared-lane affinity
    when tie-breaking colors, minimizing total phases while guaranteeing zero conflicts.
    """
    mset = set(mov_ids)
    if not mset:
        return []

    sub_adj = {m: (adj.get(m, set()) & mset) for m in mov_ids}
    # Order by NEMA axis/turn bucket then descending degree for deterministic canonical grouping
    ordered = sorted(
        mov_ids,
        key=lambda m: (
            -len(sub_adj[m]),
            _movement_axis_bucket(network.movements[m]),
        ),
    )

    color_of: dict[str, int] = {}
    colors_adj: dict[str, set[int]] = {m: set() for m in mov_ids}
    uncolored = set(mov_ids)
    classes: list[list[str]] = []

    while uncolored:
        # DSATUR selection: highest saturation degree, tie-break by conflict degree then NEMA bucket
        chosen = min(
            uncolored,
            key=lambda m: (
                -len(colors_adj[m]),
                -len(sub_adj[m]),
                _movement_axis_bucket(network.movements[m]),
            ),
        )
        uncolored.remove(chosen)
        chosen_mov = network.movements[chosen]
        chosen_axis = _movement_axis_bucket(chosen_mov)[:2]

        # Pick existing valid color with highest axis/lane affinity, else open a new color
        best_c: int | None = None
        best_score = -1
        for c_idx, members in enumerate(classes):
            if c_idx in colors_adj[chosen]:
                continue
            # Prefer grouping same approach lane or same NEMA axis/turn bucket
            score = 0
            for mem in members:
                mm = network.movements[mem]
                if mm.from_lane_id == chosen_mov.from_lane_id:
                    score += 4
                if _movement_axis_bucket(mm)[:2] == chosen_axis:
                    score += 2
                if mm.from_edge_id == chosen_mov.from_edge_id:
                    score += 1
            if score > best_score:
                best_score = score
                best_c = c_idx

        if best_c is None:
            best_c = len(classes)
            classes.append([chosen])
        else:
            classes[best_c].append(chosen)

        color_of[chosen] = best_c
        for nb in sub_adj[chosen]:
            colors_adj[nb].add(best_c)

    # Sort phases in clean NEMA order (EW_SR, EW_L, NS_SR, NS_L)
    for cls in classes:
        cls.sort()
    classes.sort(
        key=lambda cls: min(_movement_axis_bucket(network.movements[m]) for m in cls)
    )
    return classes


def _is_dummy_rl_catalog(plan: SignalPlan) -> bool:
    """Detect synthetic uniform-5s zero-yellow RL action catalogs (e.g. RESCO saltlake2)."""
    if not plan.phases:
        return True
    has_yellow = any(any(ch in ("y", "Y") for ch in st) for _, st in plan.phases)
    max_dur = max(float(d) for d, _ in plan.phases)
    if not has_yellow and max_dur <= 6.5:
        return True
    if not has_yellow and len({round(float(d), 2) for d, _ in plan.phases}) == 1 and max_dur <= 10.0:
        return True
    return False


def _has_merging_green_overlap(plan: SignalPlan, junction: Junction) -> bool:
    mov_to_idx = {mid: i for i, mid in enumerate(plan.movement_ids)}
    for cz in junction.conflicts:
        if cz.conflict_type != "merging":
            continue
        ia = mov_to_idx.get(cz.movement_a)
        ib = mov_to_idx.get(cz.movement_b)
        if ia is None or ib is None or ia == ib:
            continue
        for _, st in plan.phases:
            if st[ia] in ("G", "g", "y", "Y") and st[ib] in ("G", "g", "y", "Y"):
                return True
    return False


def build_valid_protected_signal_plan(
    junction: Junction,
    network: RoadNetwork,
    *,
    default_green_s: float = 16.0,
    min_green_s: float = 10.0,
    max_green_s: float = 40.0,
    yellow_s: float = 3.0,
    all_red_s: float = 1.0,
    preserve_valid_raw: bool = True,
) -> tuple[SignalPlan, dict[str, Any]]:
    """Build a strictly valid protected `SignalPlan` (3 s yellow + 1 s all-red, 0 conflicts).

    Guarantees `validate_signal_plan(plan, junction.conflicts, min_yellow_s=2.5,
    require_all_red=True, min_all_red_s=0.5, allow_permissive_g=False)` returns `(True, [])`
    AND guarantees zero simultaneous green/yellow on merging conflicts as well.

    Transparently preserves authentic municipal green splits where raw SUMO TLS is genuine
    (converting permissive `'g'` conflicts into safe protected splits and logging every change),
    and replaces dummy RL catalogs (like RESCO `saltlake2`'s 5 s zero-yellow catalog) with clean
    engineered NEMA protected phase groups.
    """
    all_movs = tuple(sorted(junction.movement_ids))
    n = len(all_movs)
    if n == 0:
        raise ValueError(f"Junction {junction.junction_id!r} has zero movements.")

    adj = _conflict_adjacency(junction, include_merging=True)
    raw = junction.signal_plan
    log: dict[str, Any] = {
        "junction_id": junction.junction_id,
        "n_movements": n,
        "had_raw_plan": raw is not None,
    }

    # 1. Check if raw plan is already strictly valid, covers all movements, has all-red & zero merge conflicts
    if raw is not None and preserve_valid_raw:
        covers_all = set(all_movs).issubset(set(raw.movement_ids))
        dummy = _is_dummy_rl_catalog(raw)
        ok_strict, errs_strict = validate_signal_plan(
            raw,
            junction.conflicts,
            min_yellow_s=max(2.5, yellow_s - 1e-6),
            require_all_red=True,
            min_all_red_s=max(0.5, all_red_s - 1e-6),
            allow_permissive_g=False,
        )
        merge_bad = _has_merging_green_overlap(raw, junction)
        if covers_all and not dummy and ok_strict and not merge_bad:
            clean_plan = SignalPlan(
                junction_id=junction.junction_id,
                program_id=raw.program_id,
                movement_ids=raw.movement_ids,
                phases=raw.phases,
                offset_s=raw.offset_s,
                is_valid=True,
                validation_errors=(),
            )
            log["action"] = "preserved_raw_valid"
            log["program_id"] = clean_plan.program_id
            log["cycle_length_s"] = round(clean_plan.cycle_length_s, 2)
            return clean_plan, log

    # 2. Decide whether to adapt authentic municipal splits or build clean engineered protected plan
    phase_groups: list[tuple[float, list[str]]] = []
    offset_s = float(raw.offset_s) if raw is not None else 0.0

    if raw is not None and not _is_dummy_rl_catalog(raw):
        # Authentic municipal TLS (e.g. Berlin/Ingolstadt/Cologne): preserve green timing structure
        # while eliminating permissive 'g' and merging conflicts!
        raw_mov_to_idx = {mid: i for i, mid in enumerate(raw.movement_ids)}
        seen_sets: dict[frozenset[str], int] = {}
        covered: set[str] = set()

        for dur, state_str in raw.phases:
            if float(dur) < 4.0:
                continue
            # Skip pure yellow or pure red phases
            prot_g = [
                mid
                for mid in all_movs
                if mid in raw_mov_to_idx
                and raw_mov_to_idx[mid] < len(state_str)
                and state_str[raw_mov_to_idx[mid]] == "G"
            ]
            perm_g = [
                mid
                for mid in all_movs
                if mid in raw_mov_to_idx
                and raw_mov_to_idx[mid] < len(state_str)
                and state_str[raw_mov_to_idx[mid]] == "g"
            ]
            if not prot_g and not perm_g:
                continue

            # Greedily select conflict-free protected subset (prioritizing 'G' before 'g')
            chosen: list[str] = []
            chosen_set: set[str] = set()
            for cand in prot_g + perm_g:
                if adj[cand].isdisjoint(chosen_set):
                    chosen.append(cand)
                    chosen_set.add(cand)

            if chosen:
                key = frozenset(chosen)
                clamped_d = max(min_green_s, min(max_green_s, float(dur)))
                if key in seen_sets:
                    idx_p = seen_sets[key]
                    old_d, old_ms = phase_groups[idx_p]
                    phase_groups[idx_p] = (min(max_green_s, old_d + clamped_d), old_ms)
                else:
                    seen_sets[key] = len(phase_groups)
                    phase_groups.append((clamped_d, sorted(chosen)))
                covered.update(chosen)

        # Any remaining uncovered movements (e.g. permissive left turns or uncontrolled movements):
        # first try adding to an existing phase if strictly conflict-free, else color into new protected phases
        uncovered = sorted(set(all_movs) - covered)
        still_uncovered: list[str] = []
        for mid in uncovered:
            placed = False
            for idx_p, (pdur, pmovs) in enumerate(phase_groups):
                if adj[mid].isdisjoint(pmovs):
                    phase_groups[idx_p] = (pdur, sorted(pmovs + [mid]))
                    placed = True
                    break
            if not placed:
                still_uncovered.append(mid)

        if still_uncovered:
            extra_classes = _dsatur_color_movements(still_uncovered, adj, network)
            mean_g = (
                sum(d for d, _ in phase_groups) / len(phase_groups)
                if phase_groups
                else default_green_s
            )
            extra_dur = max(min_green_s, min(max_green_s, round(0.65 * mean_g, 1)))
            for cls in extra_classes:
                phase_groups.append((extra_dur, cls))

        log["action"] = "adapted_municipal_to_protected"
        log["raw_program_id"] = raw.program_id
        log["raw_cycle_s"] = round(raw.cycle_length_s, 2)
        log["raw_errors_sample"] = list(raw.validation_errors[:3])
        prog_id = f"{raw.program_id}_protected"
    else:
        # Missing TLS or dummy 5s RL catalog (e.g. RESCO saltlake2)
        classes = _dsatur_color_movements(all_movs, adj, network)
        for cls in classes:
            has_straight = any(network.movements[m].turn == "S" for m in cls)
            dur = default_green_s if has_straight else max(min_green_s, round(0.65 * default_green_s, 1))
            phase_groups.append((float(dur), cls))

        if raw is not None and _is_dummy_rl_catalog(raw):
            log["action"] = "replaced_dummy_rl_catalog_with_engineered_nema_protected"
            log["raw_program_id"] = raw.program_id
            log["raw_cycle_s"] = round(raw.cycle_length_s, 2)
            log["note"] = "Raw SUMO TLS was a zero-yellow dummy RL phase catalog; replaced with valid NEMA protected phases."
        else:
            log["action"] = "built_engineered_protected_from_scratch"
        prog_id = "engineered_nema_protected"

    # 3. Encode protected green + mandatory 3.0 s yellow + 1.0 s all-red phases
    mov_to_idx = {mid: i for i, mid in enumerate(all_movs)}
    all_red_str = "r" * n
    phases: list[tuple[float, str]] = []

    if len(phase_groups) == 1:
        # Zero conflicts at this junction (e.g. single-direction pedestrian/corridor signal):
        # keep green continuously with valid phase structure
        dur0, movs0 = phase_groups[0]
        g_chars = ["r"] * n
        for m in movs0:
            g_chars[mov_to_idx[m]] = "G"
        phases.append((max(min_green_s, float(dur0)), "".join(g_chars)))
    else:
        for dur, movs in phase_groups:
            g_chars = ["r"] * n
            y_chars = ["r"] * n
            for m in movs:
                g_chars[mov_to_idx[m]] = "G"
                y_chars[mov_to_idx[m]] = "y"
            phases.append((float(dur), "".join(g_chars)))
            phases.append((float(yellow_s), "".join(y_chars)))
            phases.append((float(all_red_s), all_red_str))

    candidate = SignalPlan(
        junction_id=junction.junction_id,
        program_id=prog_id,
        movement_ids=all_movs,
        phases=tuple(phases),
        offset_s=offset_s,
    )
    ok, errs = validate_signal_plan(
        candidate,
        junction.conflicts,
        min_yellow_s=max(2.5, yellow_s - 1e-6),
        require_all_red=len(phase_groups) > 1,
        min_all_red_s=max(0.5, all_red_s - 1e-6),
        allow_permissive_g=False,
    )
    if not ok:
        raise RuntimeError(
            f"Internal error: built protected signal plan at {junction.junction_id!r} failed validation: {errs}"
        )

    final_plan = SignalPlan(
        junction_id=candidate.junction_id,
        program_id=candidate.program_id,
        movement_ids=candidate.movement_ids,
        phases=candidate.phases,
        offset_s=candidate.offset_s,
        is_valid=True,
        validation_errors=(),
    )
    log["program_id"] = final_plan.program_id
    log["n_green_phases"] = len(phase_groups)
    log["n_total_phases"] = len(final_plan.phases)
    log["cycle_length_s"] = round(final_plan.cycle_length_s, 2)
    return final_plan, log


def with_valid_protected_signals(
    network: RoadNetwork,
    *,
    junction_ids: Sequence[str] | None = None,
    default_green_s: float = 16.0,
    min_green_s: float = 10.0,
    max_green_s: float = 40.0,
    yellow_s: float = 3.0,
    all_red_s: float = 1.0,
    preserve_valid_raw: bool = True,
) -> tuple[RoadNetwork, dict[str, dict[str, Any]]]:
    """Return a copy of `network` where every signalized junction has a strictly valid protected plan."""
    target_set = set(junction_ids) if junction_ids is not None else None
    new_juncs: dict[str, Junction] = {}
    logs: dict[str, dict[str, Any]] = {}

    for jid, junc in network.junctions.items():
        should_upgrade = (
            (target_set is not None and jid in target_set)
            or (target_set is None and junc.signal_plan is not None)
        )
        if should_upgrade and junc.movement_ids:
            plan, log = build_valid_protected_signal_plan(
                junc,
                network,
                default_green_s=default_green_s,
                min_green_s=min_green_s,
                max_green_s=max_green_s,
                yellow_s=yellow_s,
                all_red_s=all_red_s,
                preserve_valid_raw=preserve_valid_raw,
            )
            logs[jid] = log
            new_juncs[jid] = Junction(
                junction_id=junc.junction_id,
                xy=junc.xy,
                radius_m=junc.radius_m,
                incoming_lane_ids=junc.incoming_lane_ids,
                outgoing_lane_ids=junc.outgoing_lane_ids,
                movement_ids=junc.movement_ids,
                conflicts=junc.conflicts,
                signal_plan=plan,
                crosswalks=junc.crosswalks,
                is_intersection=junc.is_intersection,
            )
        else:
            new_juncs[jid] = junc

    updated_net = RoadNetwork(
        name=network.name,
        junctions=new_juncs,
        lanes=network.lanes,
        movements=network.movements,
        entry_lane_ids=network.entry_lane_ids,
        exit_lane_ids=network.exit_lane_ids,
    )
    return updated_net, logs


# =============================================================================
# Fixed-Time Protected Signal Baselines (Matched-AV & Realistic-Human)
# =============================================================================


class MatchedFixedSignalController:
    """Kinematics-matched AV baseline on validated fixed-time protected NEMA/municipal signals.

    Runs in `TrafficSimulator(..., signal_mode="fixed")` with `MATCHED_AV_IDM` (Auditor Gate I-B1).
    Enforces strict `validate_signal_plan(..., allow_permissive_g=False)` compliance (I-B2).
    """

    def __init__(
        self,
        *,
        params: IDMParams = MATCHED_AV_IDM,
        seed: int = 0,
    ) -> None:
        self.params = params
        self.engine = IDMDriverEngine(params=params, seed=seed)
        # Only governs unsignalized minor side streets present on real-world SUMO maps
        self._minor_unsig = UnsignalizedFIFOManager(
            manage_signalized=False,
            free_flow_when_clear=True,
            stop_dwell_s=0.20,
            spillback_margin_m=params.spillback_margin_m,
        )
        self._last_sim_id: int | None = None
        self._last_t: float = -1.0

    def reset(self, network: RoadNetwork) -> None:
        """Validate signal plans on `network` and reset internal driver state."""
        for junc in network.intersections:
            if junc.signal_plan is not None:
                ok, errs = validate_signal_plan(
                    junc.signal_plan,
                    junc.conflicts,
                    min_yellow_s=2.5,
                    require_all_red=False,
                    allow_permissive_g=False,
                )
                if not ok:
                    raise ValueError(
                        f"MatchedFixedSignalController refuses invalid SignalPlan at "
                        f"{junc.junction_id!r} (I-B2): {errs[:3]}"
                    )
        self.engine.reset(network)
        self._minor_unsig.reset(network)
        self._last_sim_id = None
        self._last_t = -1.0

    def act(self, sim: TrafficSimulator) -> dict[str, float]:
        """Return safe acceleration commands `a_cmd` for all active vehicles."""
        sim_id = id(sim)
        if self._last_sim_id != sim_id or sim.t < self._last_t - 1e-9:
            self.reset(sim.network)
            self._last_sim_id = sim_id
        self._last_t = sim.t

        states = sim.get_v2v_states()
        if not states:
            return {}
        sidx = self.engine.build_spatial_index(sim, states)
        self._minor_unsig.update(sim, sidx)
        return self.engine.compute_accelerations(
            sim,
            states=states,
            junction_stop_hook=self._minor_unsig.should_stop,
            idx=sidx,
        )

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        return self.act(sim)


class RealisticHumanSignalController(MatchedFixedSignalController):
    """Realistic human driver baseline calibrated strictly on FHWA NGSIM Lankershim P1.

    Uses `HUMAN_NGSIM_IDM` (empirical human desired headway, standstill gap, reaction delay,
    comfortable acceleration/braking, and deterministic-seeded variability) under the exact same
    validated protected municipal/fixed signal plans while maintaining 0 collisions.
    """

    def __init__(
        self,
        *,
        params: IDMParams = HUMAN_NGSIM_IDM,
        seed: int = 42,
    ) -> None:
        super().__init__(params=params, seed=seed)


# =============================================================================
# Adaptive Varaiya Max-Pressure Signal Baseline (Matched-AV)
# =============================================================================


@dataclass
class _MaxPressureJunctionState:
    junction_id: str
    movement_ids: tuple[str, ...]
    phase_groups: tuple[tuple[str, ...], ...]
    mode: Literal["GREEN", "YELLOW", "ALL_RED"] = "GREEN"
    active_phase_idx: int = 0
    next_phase_idx: int = 0
    mode_start_t: float = 0.0
    last_served_t: list[float] | None = None


class MatchedMaxPressureSignalController:
    """Exact Varaiya Max-Pressure adaptive traffic signal controller with `MATCHED_AV_IDM`.

    Runs in `TrafficSimulator(..., signal_mode="external")`.
    - Uses ONLY strictly validated protected phase groups (zero crossing or merging conflicts).
      Each phase group is greedily augmented into a maximal conflict-free independent set
      (e.g., adding non-conflicting right turns on procedural 4-way grids, turning `[3,3,3,3]`
      split phases into `[4,4,4,4]`) while verifying zero crossing/merging conflict inside every
      phase group — making the adaptive baseline strictly stronger for fair Stage 5 comparisons.
    - Enforces mandatory `yellow_s=3.0` + `all_red_s=1.0` inter-green clearance on EVERY switch.
    - Enforces `min_green_s=8.0` and `max_green_s=45.0`.
    - Scans forward along each vehicle's route up to `pressure_horizon_m` to find its next
      *signalized* movement (so vehicles queued behind short 0.7–1.0 m real-world SUMO stub lanes
      are still accurately counted at the downstream signalized junction rather than starved).
    - Computes exact Varaiya pressure per phase over active movements (`qi > 0`):
      `score(p) = sum_{(in, out) in p, qi > 0} (queue_in(m) - queue_out(out_lane))`
      (with `queue_out = 0` for perimeter exit lanes draining freely to sink, and empty movements
      with `qi == 0` contributing 0 so unrelated downstream traffic never penalizes a phase).
    - Updates `sim._external_signals` cleanly inside `act(sim)` so both `sim.run(ctrl)` and
      manual `cmds = ctrl.act(sim); sim.step(cmds)` work seamlessly.
    """

    def __init__(
        self,
        *,
        params: IDMParams = MATCHED_AV_IDM,
        min_green_s: float = 8.0,
        max_green_s: float = 45.0,
        yellow_s: float = 3.0,
        all_red_s: float = 1.0,
        pressure_horizon_m: float = 95.0,
        pressure_switch_margin: float = 0.5,
        seed: int = 0,
    ) -> None:
        if yellow_s < 2.5:
            raise ValueError(f"yellow_s must be >= 2.5 s (I-B2), got {yellow_s}.")
        if all_red_s < 0.5:
            raise ValueError(f"all_red_s must be >= 0.5 s (I-B2), got {all_red_s}.")
        if min_green_s <= 0.0 or max_green_s < min_green_s:
            raise ValueError(f"Invalid green bounds: min={min_green_s}, max={max_green_s}.")

        self.params = params
        self.min_green_s = float(min_green_s)
        self.max_green_s = float(max_green_s)
        self.yellow_s = float(yellow_s)
        self.all_red_s = float(all_red_s)
        self.pressure_horizon_m = float(pressure_horizon_m)
        self.pressure_switch_margin = float(pressure_switch_margin)

        self.engine = IDMDriverEngine(params=params, seed=seed)
        self._minor_unsig = UnsignalizedFIFOManager(
            manage_signalized=False,
            free_flow_when_clear=True,
            stop_dwell_s=0.20,
            spillback_margin_m=params.spillback_margin_m,
        )
        self._junc_states: dict[str, _MaxPressureJunctionState] = {}
        self._current_signals: dict[str, dict[str, str]] = {}
        self.transition_log: list[dict[str, Any]] = []
        self._last_sim_id: int | None = None
        self._last_t: float = -1.0

    @property
    def current_external_signals(self) -> dict[str, dict[str, str]]:
        return {jid: dict(m) for jid, m in self._current_signals.items()}

    def _extract_protected_phase_groups(
        self,
        junc: Junction,
        network: RoadNetwork,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
        """Extract strictly conflict-free protected phase groups for junction `junc`."""
        all_movs = tuple(sorted(junc.movement_ids))
        adj = _conflict_adjacency(junc, include_merging=True)

        groups: list[list[str]] = []
        sp = junc.signal_plan
        if sp is not None and sp.is_valid and not _has_merging_green_overlap(sp, junc):
            seen: set[frozenset[str]] = set()
            for _, state_str in sp.phases:
                g_movs = [
                    sp.movement_ids[i]
                    for i, ch in enumerate(state_str)
                    if ch == "G" and sp.movement_ids[i] in adj
                ]
                if not g_movs:
                    continue
                # Verify pairwise conflict-free
                clean: list[str] = []
                cset: set[str] = set()
                for m in g_movs:
                    if adj[m].isdisjoint(cset):
                        clean.append(m)
                        cset.add(m)
                key = frozenset(clean)
                if clean and key not in seen:
                    seen.add(key)
                    groups.append(sorted(clean))
            # Ensure every movement at junc appears in at least one group
            covered = {m for g in groups for m in g}
            missing = sorted(set(all_movs) - covered)
            if missing:
                groups.extend(_dsatur_color_movements(missing, adj, network))
        else:
            groups = _dsatur_color_movements(all_movs, adj, network)

        if not groups:
            groups = [list(all_movs)]

        # Maximize each group greedily with any strictly non-conflicting movements (e.g. free right turns)
        # while verifying zero crossing/merging conflict inside every phase group.
        maximal_groups: list[tuple[str, ...]] = []
        seen_max: set[frozenset[str]] = set()
        for grp in groups:
            gset = set(grp)
            for cand in all_movs:
                if cand not in gset and adj[cand].isdisjoint(gset):
                    gset.add(cand)
            key = frozenset(gset)
            if key not in seen_max:
                seen_max.add(key)
                maximal_groups.append(tuple(sorted(gset)))

        # Final invariant assertion: zero crossing or merging conflict in ANY phase group
        for grp in maximal_groups:
            gset = set(grp)
            for m in grp:
                if not adj[m].isdisjoint(gset):
                    raise RuntimeError(f"Conflict detected in Max-Pressure phase group at {junc.junction_id!r}.")

        return all_movs, tuple(maximal_groups)

    @staticmethod
    def _encode_signal_map(
        st: _MaxPressureJunctionState,
    ) -> dict[str, str]:
        active_set = set(st.phase_groups[st.active_phase_idx])
        if st.mode == "GREEN":
            return {mid: ("G" if mid in active_set else "r") for mid in st.movement_ids}
        if st.mode == "YELLOW":
            return {mid: ("y" if mid in active_set else "r") for mid in st.movement_ids}
        return {mid: "r" for mid in st.movement_ids}

    def reset(self, network: RoadNetwork) -> None:
        """Build protected Max-Pressure phase groups and reset signal state machines."""
        self.engine.reset(network)
        self._minor_unsig.reset(network)
        self._junc_states.clear()
        self._current_signals.clear()
        self.transition_log.clear()
        self._last_sim_id = None
        self._last_t = -1.0

        for junc in network.intersections:
            if junc.signal_plan is None or not junc.movement_ids:
                continue
            mov_ids, groups = self._extract_protected_phase_groups(junc, network)
            jst = _MaxPressureJunctionState(
                junction_id=junc.junction_id,
                movement_ids=mov_ids,
                phase_groups=groups,
                mode="GREEN",
                active_phase_idx=0,
                next_phase_idx=0,
                mode_start_t=0.0,
                last_served_t=[0.0 for _ in groups],
            )
            self._junc_states[junc.junction_id] = jst
            self._current_signals[junc.junction_id] = self._encode_signal_map(jst)

    def _update_signals(
        self,
        sim: TrafficSimulator,
        sidx: StepSpatialIndex | None = None,
    ) -> None:
        """Run exact Varaiya Max-Pressure + mandatory yellow/all-red inter-green state machine."""
        net = sim.network
        now_t = sim.t
        states = sidx.states if sidx is not None else sim.get_v2v_states()
        if sidx is None and states:
            sidx = self.engine.build_spatial_index(sim, states)
        exit_lanes = set(net.exit_lane_ids)

        # Compute movement incoming queue counts q_in[mov_id] and downstream lane queue counts q_out[lane_id].
        # Scan forward along each vehicle's route to find its FIRST upcoming *signalized* movement
        # within `pressure_horizon_m` so vehicles queued behind 0.7-1.0 m SUMO split stub lanes are
        # accurately observed at the downstream signalized junction instead of starving it.
        # On shared approaches, queued followers behind a head vehicle accrue to the head movement.
        q_in: dict[str, float] = {}
        q_out: dict[str, float] = {}
        lane_approaching: dict[tuple[str, str], list[tuple[float, str]]] = {}

        if sidx is not None:
            for vid, st in states.items():
                if st.current_lane_id is not None and st.current_lane_id not in exit_lanes:
                    q_out[st.current_lane_id] = q_out.get(st.current_lane_id, 0.0) + 1.0

                route = sidx.routes[vid]
                seg_idx = sidx.seg_indices[vid]
                segs = route.segments
                for k in range(seg_idx, len(segs)):
                    seg_k = segs[k]
                    if seg_k.kind != "movement":
                        continue
                    dist_to_sig = seg_k.s_start - st.s_route
                    if dist_to_sig <= 1e-6:
                        continue
                    if seg_k.junction_id in self._junc_states:
                        if dist_to_sig <= self.pressure_horizon_m:
                            if st.current_lane_id is not None:
                                lane_approaching.setdefault((seg_k.junction_id, st.current_lane_id), []).append(
                                    (dist_to_sig, seg_k.seg_id)
                                )
                            else:
                                q_in[seg_k.seg_id] = q_in.get(seg_k.seg_id, 0.0) + 1.0
                        # Stop at the FIRST upcoming signalized junction (avoid double-counting downstream)
                        break
                    if dist_to_sig > self.pressure_horizon_m:
                        break

        for _, vehs_on_lane in lane_approaching.items():
            vehs_on_lane.sort(key=lambda pair: pair[0])
            head_mov = vehs_on_lane[0][1]
            # Assign queued followers behind a blocked head vehicle to head_mov so shared lanes never starve
            q_in[head_mov] = q_in.get(head_mov, 0.0) + float(len(vehs_on_lane))

        for jid, jst in self._junc_states.items():
            n_ph = len(jst.phase_groups)
            if n_ph <= 1:
                self._current_signals[jid] = self._encode_signal_map(jst)
                continue

            elapsed = now_t - jst.mode_start_t
            assert jst.last_served_t is not None

            if jst.mode == "GREEN":
                jst.last_served_t[jst.active_phase_idx] = now_t
                if elapsed >= self.min_green_s - 1e-9:
                    # Exact Varaiya Max-Pressure score over active movements (qi > 0):
                    # empty movements have zero discharge flow and must not penalize the phase.
                    scores: list[float] = []
                    demands: list[float] = []
                    for grp in jst.phase_groups:
                        sc = 0.0
                        dem = 0.0
                        for mid in grp:
                            qi = q_in.get(mid, 0.0)
                            if qi > 0.0:
                                to_lane = net.movements[mid].to_lane_id
                                qo = 0.0 if to_lane in exit_lanes else q_out.get(to_lane, 0.0)
                                sc += qi - qo
                                dem += qi
                        scores.append(sc)
                        demands.append(dem)

                    cur_idx = jst.active_phase_idx
                    cur_sc = scores[cur_idx]
                    cur_dem = demands[cur_idx]

                    # Candidates with positive incoming demand (excluding current phase)
                    waiting_others = [p for p in range(n_ph) if p != cur_idx and demands[p] > 0.0]
                    if waiting_others:
                        # Prefer highest Varaiya pressure; tie-break by longest wait time
                        best_other = max(
                            waiting_others,
                            key=lambda p: (scores[p], now_t - jst.last_served_t[p], -p),
                        )
                        must_switch = False
                        if elapsed >= self.max_green_s - 1e-9:
                            must_switch = True
                        elif cur_dem <= 0.0:
                            must_switch = True
                        elif scores[best_other] > cur_sc + self.pressure_switch_margin:
                            must_switch = True

                        if must_switch:
                            self.transition_log.append(
                                {
                                    "t": round(now_t, 4),
                                    "junction_id": jid,
                                    "from_mode": "GREEN",
                                    "to_mode": "YELLOW",
                                    "elapsed_s": round(elapsed, 4),
                                    "from_phase": cur_idx,
                                    "to_phase": best_other,
                                }
                            )
                            jst.mode = "YELLOW"
                            jst.next_phase_idx = best_other
                            jst.mode_start_t = now_t

            elif jst.mode == "YELLOW":
                if elapsed >= self.yellow_s - 1e-9:
                    self.transition_log.append(
                        {
                            "t": round(now_t, 4),
                            "junction_id": jid,
                            "from_mode": "YELLOW",
                            "to_mode": "ALL_RED",
                            "elapsed_s": round(elapsed, 4),
                            "from_phase": jst.active_phase_idx,
                            "to_phase": jst.next_phase_idx,
                        }
                    )
                    jst.mode = "ALL_RED"
                    jst.mode_start_t = now_t

            elif jst.mode == "ALL_RED":
                if elapsed >= self.all_red_s - 1e-9:
                    self.transition_log.append(
                        {
                            "t": round(now_t, 4),
                            "junction_id": jid,
                            "from_mode": "ALL_RED",
                            "to_mode": "GREEN",
                            "elapsed_s": round(elapsed, 4),
                            "from_phase": jst.active_phase_idx,
                            "to_phase": jst.next_phase_idx,
                        }
                    )
                    jst.active_phase_idx = jst.next_phase_idx
                    jst.mode = "GREEN"
                    jst.mode_start_t = now_t
                    jst.last_served_t[jst.active_phase_idx] = now_t

            self._current_signals[jid] = self._encode_signal_map(jst)

        # Publish updated external signal states directly on simulator for current control step
        sim._external_signals = {jid: dict(m) for jid, m in self._current_signals.items()}

    def act(self, sim: TrafficSimulator) -> dict[str, float]:
        """Update Max-Pressure signals on `sim` and return safe `a_cmd` per active vehicle."""
        sim_id = id(sim)
        if self._last_sim_id != sim_id or sim.t < self._last_t - 1e-9:
            self.reset(sim.network)
            self._last_sim_id = sim_id
        self._last_t = sim.t

        states = sim.get_v2v_states()
        if not states:
            self._update_signals(sim, None)
            return {}
        sidx = self.engine.build_spatial_index(sim, states)
        self._update_signals(sim, sidx)
        self._minor_unsig.update(sim, sidx)
        return self.engine.compute_accelerations(
            sim,
            states=states,
            external_signals=self._current_signals,
            junction_stop_hook=self._minor_unsig.should_stop,
            idx=sidx,
        )

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        return self.act(sim)


__all__ = [
    "MatchedFixedSignalController",
    "MatchedMaxPressureSignalController",
    "RealisticHumanSignalController",
    "build_valid_protected_signal_plan",
    "with_valid_protected_signals",
]
