"""Baseline traffic controllers: Fixed-Time TLS, Gap-Actuated TLS, Max-Pressure TLS,
Decentralized Unregulated Unsignalized, and Dresner-Stone FCFS AIM.

Implements :class:`~swarm.contracts.PolicyControllerProtocol` for:
1. ``FixedSignalController`` (``fixed_signal``): Native SUMO fixed-time TLS baseline
   (``tls_desired_greens=None``, ``broadcast_edge_costs=None``).
2. ``ActuatedSignalController`` (``actuated_signal``): Native SUMO gap-actuated TLS baseline
   (``tls_desired_greens=None``, ``broadcast_edge_costs=None``).
3. ``MaxPressureSignalController`` (``max_pressure_signal``): Varaiya (2013) & Gregoire et al.
   (2015) capacity-aware adaptive Max-Pressure TLS baseline solving exact Maximum-Weight
   Independent Set (MWIS) over conflict-free TLS phase link groups using filtered
   :class:`~swarm.contracts.SwarmBeliefState` and shared ``B_comm`` V2X turn-intent polling.
4. ``UnregulatedUnsignalizedController`` (``unregulated_unsignalized``): Fair decentralized
   zero-signal / zero-stop-sign baseline allowing native SUMO/IDM gap acceptance with zero DBN
   coordination (``tls_desired_greens=None``, ``target_speeds={}``, ``v2x_polls=()``).
5. ``FCFSReservationController`` (``fcfs_reservation``): Multi-intersection Dresner-Stone
   Autonomous Intersection Management (AIM) First-Come-First-Served reservation baseline using
   the exact same filtered :class:`~swarm.contracts.SwarmBeliefState`,
   :class:`~swarm.control.safety.ObservableSafetyFilter`, Eco-Glide speed profiler, and
   shared ``B_comm`` V2X budget as the DBN coordinators.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import importlib
import math
import time

import numpy as np

from ..config import ControlConfig, ObservationConfig
from ..contracts import (
    BeliefTrackerProtocol,
    DBNStateSnapshot,
    JunctionSpec,
    LongitudinalMode,
    ObservationBatch,
    RoadTopology,
    SwarmBeliefState,
    SwarmControlAction,
)
from ..logging_utils import (
    ConfigValidationError,
    NumericalInvariantError,
    require_finite,
)
from .ecoglide import compute_ecoglide_speeds
from .maxsum import is_junction_regulated_tls
from .safety import ObservableSafetyFilter, select_actuated_target_speeds
from .scheduler import (
    PriorityDAGScheduler,
    ScheduleResult,
    are_tls_links_compatible,
    verify_conflict_free_greens,
)
from .v2x import VoIV2XSelector


def _build_default_belief_tracker(
    topology: RoadTopology,
    observation_config: ObservationConfig,
    prediction_horizon_s: float = 6.0,
) -> BeliefTrackerProtocol:
    """Lazily instantiate ``swarm.env.CityBeliefTracker`` without eager cross-slice import cycles."""
    belief_mod = importlib.import_module("..env.belief", package=__package__)
    tracker_cls = getattr(belief_mod, "CityBeliefTracker", None)
    if tracker_cls is None:
        raise ConfigValidationError(
            "swarm.env.belief.CityBeliefTracker is unavailable for lazy controller initialization."
        )
    tracker: BeliefTrackerProtocol = tracker_cls(
        topology=topology,
        observation_config=observation_config,
        prediction_horizon_s=prediction_horizon_s,
    )
    return tracker


class _NativeSignalBaselineController:
    """Shared implementation for SUMO native fixed-time, gap-actuated, and decentralized unregulated baselines."""

    def __init__(
        self,
        policy_id: str,
        topology: RoadTopology,
        control_config: ControlConfig | None = None,
        *,
        belief_tracker: BeliefTrackerProtocol | None = None,
    ) -> None:
        if policy_id not in ("fixed_signal", "actuated_signal", "unregulated_unsignalized"):
            raise ConfigValidationError(
                f"Invalid passive baseline policy_id {policy_id!r}.",
                context={"policy_id": policy_id},
            )
        self._policy_name = policy_id
        self._topology = topology
        self._control_config = control_config or ControlConfig()
        self._belief_tracker = belief_tracker
        self._last_belief_state: SwarmBeliefState | None = None
        self._prev_sim_time: float = 0.0
        self._has_stepped: bool = False

    @property
    def policy_name(self) -> str:
        """Return canonical baseline policy identifier."""
        return self._policy_name

    @property
    def last_dbn_snapshot(self) -> DBNStateSnapshot | None:
        """Return ``None`` (passive SUMO baselines do not maintain a DBN graph)."""
        return None

    @property
    def last_belief_state(self) -> SwarmBeliefState | None:
        """Return latest filtered belief state if an optional tracker was attached, else ``None``."""
        return self._last_belief_state

    def reset(self) -> None:
        """Reset episode state and optional belief tracker."""
        if self._belief_tracker is not None:
            self._belief_tracker.reset()
        self._last_belief_state = None
        self._prev_sim_time = 0.0
        self._has_stepped = False

    def act(self, obs_batch: ObservationBatch) -> SwarmControlAction:
        """Emit a pass-through action allowing SUMO's native junction/TLS logic and IDM physics to run."""
        t0 = time.perf_counter()
        require_finite(obs_batch.sim_time, "ObservationBatch.sim_time")
        require_finite(obs_batch.dt, "ObservationBatch.dt")
        dt = float(obs_batch.dt)
        if dt <= 0.0:
            raise NumericalInvariantError(
                f"ObservationBatch.dt must be positive, got {dt}.",
                context={"dt": dt, "sim_time": obs_batch.sim_time},
            )

        now = float(obs_batch.sim_time)
        if self._has_stepped and now < self._prev_sim_time - 1e-9:
            raise NumericalInvariantError(
                f"Non-monotonic ObservationBatch.sim_time={now} < prev={self._prev_sim_time} "
                f"in {self._policy_name}; call reset() between episodes.",
                context={"sim_time": now, "prev_sim_time": self._prev_sim_time},
            )

        if self._belief_tracker is not None:
            if self._has_stepped:
                step_dt = now - self._prev_sim_time if now > self._prev_sim_time + 1e-9 else dt
                self._belief_tracker.predict(
                    dt=step_dt,
                    post_safety_accels={},
                    v2x_polled_ids=(),
                    sim_time=self._prev_sim_time,
                )
            self._last_belief_state = self._belief_tracker.observe(obs_batch)

        modes = {vid: LongitudinalMode.CRUISE for vid in sorted(obs_batch.active_veh_ids)}
        self._prev_sim_time = now
        self._has_stepped = True
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return SwarmControlAction(
            sim_time=now,
            target_speeds={},
            post_safety_accels={},
            modes=modes,
            tls_desired_greens=None,
            broadcast_edge_costs=None,
            reroute_hysteresis_s=self._control_config.reroute_hysteresis_s,
            v2x_polls=(),
            safety_clamp_count=0,
            zero_speed_deadzone_count=0,
            control_latency_ms=latency_ms,
        )


class FixedSignalController(_NativeSignalBaselineController):
    """SUMO native fixed-cycle multi-phase traffic light baseline (``fixed_signal``)."""

    def __init__(
        self,
        topology: RoadTopology,
        control_config: ControlConfig | None = None,
        *,
        belief_tracker: BeliefTrackerProtocol | None = None,
    ) -> None:
        super().__init__(
            policy_id="fixed_signal",
            topology=topology,
            control_config=control_config,
            belief_tracker=belief_tracker,
        )


class ActuatedSignalController(_NativeSignalBaselineController):
    """SUMO native gap-actuated traffic light baseline (``actuated_signal``)."""

    def __init__(
        self,
        topology: RoadTopology,
        control_config: ControlConfig | None = None,
        *,
        belief_tracker: BeliefTrackerProtocol | None = None,
    ) -> None:
        super().__init__(
            policy_id="actuated_signal",
            topology=topology,
            control_config=control_config,
            belief_tracker=belief_tracker,
        )


class UnregulatedUnsignalizedController(_NativeSignalBaselineController):
    """Decentralized zero-light / zero-stop-sign native SUMO/IDM baseline (``unregulated_unsignalized``)."""

    def __init__(
        self,
        topology: RoadTopology,
        control_config: ControlConfig | None = None,
        *,
        belief_tracker: BeliefTrackerProtocol | None = None,
    ) -> None:
        super().__init__(
            policy_id="unregulated_unsignalized",
            topology=topology,
            control_config=control_config,
            belief_tracker=belief_tracker,
        )


@dataclass(frozen=True)
class _LinkGroupPressure:
    """Aggregated Varaiya (2013) pressure weight for a conflict-free TLS link group."""

    links: frozenset[int]
    raw_weight: float
    effective_weight: float
    upstream_demand: float
    has_emergency: bool


@dataclass
class _MpTlsHoldRecord:
    """Live-green-aware minimum-green hold record for Max-Pressure TLS control."""

    green_links: frozenset[int]
    requested_at: float
    green_started_at: float | None = None


def _are_mp_links_live_green(
    links: frozenset[int],
    tls_id: str,
    tls_states: dict[str, str],
) -> bool:
    """Return ``True`` when all ``links`` are currently ``'G'``/``'g'`` in ``tls_states`` (or untracked)."""
    ryg = tls_states.get(tls_id)
    if ryg is None or not links:
        return True
    return all(0 <= idx < len(ryg) and ryg[idx] in ("G", "g") for idx in links)


def _solve_exact_mwis_links(
    pos_groups: list[_LinkGroupPressure],
    foe_matrix: np.ndarray,
    junction_id: str,
) -> frozenset[int]:
    """Solve exact branch-and-bound Maximum-Weight Independent Set over positive-pressure TLS link groups."""
    if not pos_groups:
        return frozenset()

    # Urban intersections typically have 4..12 turn groups; cap exact B&B at top 20 and greedily extend tail.
    core = pos_groups[:20]
    tail = pos_groups[20:]
    k = len(core)

    compat_mask = [0] * k
    for i in range(k):
        mask = 0
        for j in range(k):
            if i != j and are_tls_links_compatible(core[i].links, core[j].links, foe_matrix, junction_id):
                mask |= 1 << j
        compat_mask[i] = mask

    suffix_weights = [0.0] * (k + 1)
    for i in range(k - 1, -1, -1):
        suffix_weights[i] = suffix_weights[i + 1] + max(0.0, core[i].effective_weight)

    best_weight = 0.0
    best_mask = 0

    def _branch(idx: int, chosen_mask: int, allowed_mask: int, cur_weight: float) -> None:
        nonlocal best_weight, best_mask
        if cur_weight > best_weight + 1e-12:
            best_weight = cur_weight
            best_mask = chosen_mask
        if idx >= k:
            return
        if cur_weight + suffix_weights[idx] <= best_weight + 1e-12:
            return

        bit = 1 << idx
        if allowed_mask & bit:
            _branch(
                idx + 1,
                chosen_mask | bit,
                allowed_mask & compat_mask[idx],
                cur_weight + core[idx].effective_weight,
            )
        _branch(idx + 1, chosen_mask, allowed_mask, cur_weight)

    _branch(0, 0, (1 << k) - 1, 0.0)

    selected: set[int] = set()
    for i in range(k):
        if best_mask & (1 << i):
            selected.update(core[i].links)

    for g in tail:
        if are_tls_links_compatible(g.links, selected, foe_matrix, junction_id):
            selected.update(g.links)

    return frozenset(selected)


class MaxPressureSignalController:
    """Varaiya (2013) & Gregoire et al. (2015) capacity-aware Max-Pressure adaptive TLS baseline.

    Computes turn-weighted upstream approach queues minus downstream corridor backpressure
    strictly from :class:`~swarm.contracts.SwarmBeliefState` (using the exact same filtered
    beliefs and shared ``B_comm`` V2X turn-intent budget as ``fcfs_reservation`` and DBN policies,
    with zero longitudinal ``setSpeed`` overrides or dynamic route broadcasts), and selects the
    exact Maximum-Weight Independent Set of conflict-free TLS green links at every regulated
    intersection subject to ``max_pressure_min_green_s`` minimum-green holds.
    """

    def __init__(
        self,
        topology: RoadTopology,
        control_config: ControlConfig | None = None,
        observation_config: ObservationConfig | None = None,
        *,
        belief_tracker: BeliefTrackerProtocol | None = None,
        prediction_horizon_s: float = 6.0,
    ) -> None:
        self._topology = topology
        self._control_config = control_config or ControlConfig()
        self._obs_config = observation_config or ObservationConfig()
        self._belief_tracker: BeliefTrackerProtocol = (
            belief_tracker
            if belief_tracker is not None
            else _build_default_belief_tracker(
                topology=topology,
                observation_config=self._obs_config,
                prediction_horizon_s=prediction_horizon_s,
            )
        )
        self._v2x_selector = VoIV2XSelector(self._obs_config)

        self._tls_holds: dict[str, _MpTlsHoldRecord] = {}
        self._last_belief_state: SwarmBeliefState | None = None
        self._prev_v2x_polls: tuple[str, ...] = ()
        self._prev_sim_time: float = 0.0
        self._has_stepped: bool = False

    @property
    def policy_name(self) -> str:
        """Return canonical policy identifier ``'max_pressure_signal'``."""
        return "max_pressure_signal"

    @property
    def last_dbn_snapshot(self) -> DBNStateSnapshot | None:
        """Return ``None`` (Max-Pressure does not construct a DBN)."""
        return None

    @property
    def last_belief_state(self) -> SwarmBeliefState | None:
        """Return the filtered :class:`SwarmBeliefState` from the most recent ``act`` call."""
        return self._last_belief_state

    def reset(self) -> None:
        """Reset belief filter, minimum-green phase timers, and V2X cooldowns."""
        self._belief_tracker.reset()
        self._v2x_selector.reset()
        self._tls_holds.clear()
        self._last_belief_state = None
        self._prev_v2x_polls = ()
        self._prev_sim_time = 0.0
        self._has_stepped = False

    def _compute_downstream_corridor_pressures(
        self,
        belief: SwarmBeliefState,
        vehs_by_corridor: dict[str, list[str]],
    ) -> dict[str, float]:
        """Compute normalized downstream corridor queue pressure ``q_down(c)`` (0.0 on exit fringes)."""
        pressures: dict[str, float] = {}
        for cid, corr in self._topology.corridors.items():
            if corr.is_exit_fringe:
                pressures[cid] = 0.0
                continue

            c_stats = belief.corridors.get(cid)
            eff_lanes = max(1, c_stats.effective_lanes if c_stats is not None else corr.base_lanes)
            v_lim = max(3.5, corr.speed_limit_mps)

            veh_units = 0.0
            for vid in vehs_by_corridor.get(cid, ()):
                veh = belief.vehicles[vid]
                if veh.in_junction_id is not None:
                    continue
                if veh.mean_v_mps <= 2.0:
                    entry_spill_bonus = 0.35 if veh.mean_s_m <= 25.0 else 0.0
                    veh_units += 1.0 + entry_spill_bonus
                else:
                    slow_frac = min(1.0, max(0.0, 1.0 - veh.mean_v_mps / (0.80 * v_lim)))
                    veh_units += max(0.20, slow_frac)

            q_veh = veh_units / float(eff_lanes)

            p_tail = c_stats.tail_blockage_prob if c_stats is not None else 0.0
            occ = c_stats.occupancy_ratio if c_stats is not None else 0.0
            storage_cap = (
                float(c_stats.storage_capacity)
                if c_stats is not None and c_stats.storage_capacity > 0
                else max(2.0, corr.length_m / 7.5) * float(eff_lanes)
            )
            cap_per_lane = max(2.0, storage_cap / float(eff_lanes))
            curb_block = max(
                (float(belief.curb_blockages_by_edge.get(eid, 0.0)) for eid in corr.edges),
                default=0.0,
            )
            q_cap = cap_per_lane * (
                0.65 * p_tail
                + 0.50 * max(0.0, occ - 0.50) / 0.50
                + 0.35 * min(1.0, max(0.0, curb_block))
            )
            pressures[cid] = q_veh + q_cap

        return pressures

    def _select_junction_greens(
        self,
        junc_group: Sequence[JunctionSpec],
        belief: SwarmBeliefState,
        vehs_by_corridor: dict[str, list[str]],
        down_pressures: dict[str, float],
    ) -> tuple[frozenset[int], int]:
        """Select conflict-free Max-Pressure TLS green links across ``junc_group`` (single or joined TLS)."""
        assert junc_group and junc_group[0].tls_id is not None
        primary_junc = junc_group[0]
        tls_id = primary_junc.tls_id
        assert tls_id is not None
        n_links = primary_junc.num_tls_links
        if len(junc_group) == 1:
            foe = primary_junc.tls_link_foe_matrix
        else:
            foe = np.logical_or.reduce([j.tls_link_foe_matrix for j in junc_group])
            np.fill_diagonal(foe, False)

        tls_state_str = belief.tls_states.get(tls_id, "")
        raw_cur_greens = frozenset(
            idx
            for idx, ch in enumerate(tls_state_str[:n_links])
            if ch in ("G", "g")
        )
        current_green_links = (
            raw_cur_greens
            if raw_cur_greens and are_tls_links_compatible(raw_cur_greens, frozenset(), foe, primary_junc.junction_id)
            else frozenset()
        )

        grip_scale = math.sqrt(min(1.10, max(0.25, float(belief.grip_mu) / 0.85)))
        ped_thresh = self._control_config.crosswalk_conflict_prob_threshold
        emerg_horizon_s = self._control_config.emergency_preempt_horizon_s

        # Aggregate Varaiya weights by distinct self-compatible TLS link group across all sub-junctions of tls_id
        agg_raw_weight: dict[frozenset[int], float] = {}
        agg_up_demand: dict[frozenset[int], float] = {}
        agg_emergency: dict[frozenset[int], bool] = {}
        emergency_preempts = 0
        seen_corridors: set[str] = set()
        group_junc_ids = {j.junction_id for j in junc_group}
        all_group_crosswalks = tuple(cw for j in junc_group for cw in j.crosswalks)

        for sub_junc in junc_group:
            for cid in sub_junc.incoming_corridors:
                if cid in seen_corridors:
                    continue
                seen_corridors.add(cid)
                corr = self._topology.corridors.get(cid)
                if corr is None or not corr.turn_options:
                    continue
                n_turns = len(corr.turn_options)
                approach_vids = vehs_by_corridor.get(cid, [])

                for t_idx, t_opt in enumerate(corr.turn_options):
                    if t_opt.tls_id != tls_id:
                        continue
                    valid_links = frozenset(idx for idx in t_opt.tls_link_indices if 0 <= idx < n_links)
                    if not valid_links or not are_tls_links_compatible(
                        valid_links, frozenset(), foe, sub_junc.junction_id
                    ):
                        continue

                    m_lanes = float(max(1, len(valid_links)))
                    up_units = 0.0
                    max_wait_s = 0.0
                    emerg_boost = 0.0
                    mov_has_emerg = False

                    for vid in approach_vids:
                        veh = belief.vehicles[vid]
                        if veh.turn_probs and len(veh.turn_probs) == n_turns:
                            p_turn = float(veh.turn_probs[t_idx])
                        else:
                            p_turn = 1.0 / float(n_turns)
                        if p_turn <= 1e-4:
                            continue

                        if veh.in_junction_id in group_junc_ids:
                            if valid_links & current_green_links:
                                up_units += 0.25 * p_turn
                            continue
                        if veh.in_junction_id is not None:
                            continue

                        d_rem = max(0.0, corr.length_m - veh.mean_s_m)
                        if veh.mean_v_mps <= 2.5 or veh.wait_time_s > 1.0:
                            u_up = 1.0 + min(0.60, 0.015 * max(0.0, veh.wait_time_s))
                        elif veh.free_eta_s <= 10.0 or d_rem <= 90.0:
                            u_up = min(0.95, max(0.20, 1.0 - d_rem / 115.0))
                        else:
                            u_up = 0.08

                        up_units += p_turn * u_up
                        if p_turn >= 0.25:
                            max_wait_s = max(max_wait_s, veh.wait_time_s)
                        if (
                            veh.is_emergency
                            and p_turn >= 0.20
                            and (veh.free_eta_s <= emerg_horizon_s or d_rem <= 95.0)
                        ):
                            emerg_boost += 60.0 * p_turn
                            mov_has_emerg = True

                    q_up = up_units / m_lanes
                    q_down = down_pressures.get(t_opt.to_corridor, 0.0)

                    # Pedestrian crosswalk service scaling for conflicting turns
                    ped_factor = 1.0
                    for cw_spec in all_group_crosswalks:
                        cw_bel = belief.crosswalks.get(cw_spec.crosswalk_id)
                        if cw_bel is None:
                            continue
                        p_ped = max(float(cw_bel.occupancy_prob), float(cw_bel.jaywalk_prob))
                        if p_ped < ped_thresh:
                            continue
                        turn_conflicts_cw = (cid, t_idx) in cw_spec.conflicting_turns or (
                            cw_spec.tls_link_index is not None
                            and 0 <= cw_spec.tls_link_index < n_links
                            and not are_tls_links_compatible(
                                (cw_spec.tls_link_index,), valid_links, foe, primary_junc.junction_id
                            )
                        )
                        if turn_conflicts_cw:
                            ped_factor = min(ped_factor, max(0.25, 1.0 - 0.60 * p_ped))

                    abs_ang = abs(t_opt.angle_rad)
                    turn_scale = 1.0 if abs_ang <= 0.35 else (0.80 if abs_ang > 0.70 else 0.88)
                    sat_rate_vps = 0.52 * m_lanes * grip_scale * turn_scale * ped_factor

                    to_stats = belief.corridors.get(t_opt.to_corridor)
                    p_tail_down = to_stats.tail_blockage_prob if to_stats is not None else 0.0
                    starvation_bonus = (
                        0.08 * (max_wait_s - 35.0)
                        if (max_wait_s >= 35.0 and up_units >= 0.25 and p_tail_down < 0.80)
                        else 0.0
                    )

                    mov_weight = sat_rate_vps * (q_up - q_down) + starvation_bonus
                    if mov_has_emerg:
                        mov_weight = max(mov_weight, 50.0) + emerg_boost
                        emergency_preempts += 1

                    agg_raw_weight[valid_links] = agg_raw_weight.get(valid_links, 0.0) + mov_weight
                    agg_up_demand[valid_links] = agg_up_demand.get(valid_links, 0.0) + up_units
                    agg_emergency[valid_links] = agg_emergency.get(valid_links, False) or mov_has_emerg

        all_groups: list[_LinkGroupPressure] = []
        for links, raw_w in agg_raw_weight.items():
            hyst_bonus = 0.02 * float(len(links & current_green_links)) if raw_w > 1e-6 else 0.0
            all_groups.append(
                _LinkGroupPressure(
                    links=links,
                    raw_weight=raw_w,
                    effective_weight=raw_w + hyst_bonus,
                    upstream_demand=agg_up_demand[links],
                    has_emergency=agg_emergency[links],
                )
            )

        pos_groups = sorted(
            (g for g in all_groups if g.raw_weight > 1e-6),
            key=lambda g: (-g.effective_weight, -len(g.links), tuple(sorted(g.links))),
        )
        nonneg_groups = sorted(
            (g for g in all_groups if g.raw_weight >= -1e-6),
            key=lambda g: (
                -g.raw_weight,
                -len(g.links & current_green_links),
                -len(g.links),
                tuple(sorted(g.links)),
            ),
        )

        if pos_groups:
            chosen_set = set(_solve_exact_mwis_links(pos_groups, foe, primary_junc.junction_id))
            # Greedily pad compatible zero/positive-pressure links (never negative-backpressure links)
            for g in nonneg_groups:
                if are_tls_links_compatible(g.links, chosen_set, foe, primary_junc.junction_id):
                    chosen_set.update(g.links)
            chosen_links = frozenset(chosen_set)
        else:
            # No strictly positive pressure: retain current green ONLY if none of its movements have negative weight
            cur_has_neg = any(
                g.raw_weight < -1e-6 and bool(g.links & current_green_links)
                for g in all_groups
            )
            if current_green_links and not cur_has_neg:
                chosen_set = set(current_green_links)
                for g in nonneg_groups:
                    if are_tls_links_compatible(g.links, chosen_set, foe, primary_junc.junction_id):
                        chosen_set.update(g.links)
                chosen_links = frozenset(chosen_set)
            else:
                chosen_set = set()
                for g in nonneg_groups:
                    if are_tls_links_compatible(g.links, chosen_set, foe, primary_junc.junction_id):
                        chosen_set.update(g.links)
                chosen_links = frozenset(chosen_set)

        # Enforce live-green-aware max_pressure_min_green_s hold unless emergency preempts or held links spill back
        hold = self._tls_holds.get(tls_id)
        min_green_s = self._control_config.max_pressure_min_green_s
        emerg_links: set[int] = set()
        for g in all_groups:
            if g.has_emergency and are_tls_links_compatible(g.links, emerg_links, foe, primary_junc.junction_id):
                emerg_links.update(g.links)

        if hold is not None and hold.green_links and are_tls_links_compatible(
            hold.green_links, frozenset(), foe, primary_junc.junction_id
        ):
            if hold.green_started_at is None and _are_mp_links_live_green(
                hold.green_links, tls_id, belief.tls_states
            ):
                hold.green_started_at = belief.sim_time

            if hold.green_started_at is not None:
                hold_active = (belief.sim_time - hold.green_started_at) < min_green_s - 1e-9
            else:
                max_trans = 2.0 * min_green_s + self._control_config.tls_yellow_clearance_s + 1.0
                hold_active = (belief.sim_time - hold.requested_at) < max_trans - 1e-9

            override_emerg = bool(emerg_links) and not emerg_links.issubset(hold.green_links)
            held_spilled = any(
                g.raw_weight < -1e-6 and g.links.issubset(hold.green_links)
                for g in all_groups
            )
            if (
                hold_active
                and not override_emerg
                and not held_spilled
                and chosen_links != hold.green_links
                and not chosen_links.issuperset(hold.green_links)
            ):
                chosen_links = hold.green_links

        if hold is None or chosen_links != hold.green_links:
            is_superset = hold is not None and bool(hold.green_links) and chosen_links.issuperset(hold.green_links)
            started_at = (
                hold.green_started_at
                if is_superset and hold is not None
                else (
                    belief.sim_time
                    if _are_mp_links_live_green(chosen_links, tls_id, belief.tls_states)
                    else None
                )
            )
            self._tls_holds[tls_id] = _MpTlsHoldRecord(
                green_links=chosen_links,
                requested_at=belief.sim_time,
                green_started_at=started_at,
            )

        for sub_junc in junc_group:
            verify_conflict_free_greens(sub_junc, chosen_links)
        return chosen_links, emergency_preempts

    def act(self, obs_batch: ObservationBatch) -> SwarmControlAction:
        """Advance belief filter and compute conflict-free Varaiya Max-Pressure TLS link grants."""
        t0 = time.perf_counter()
        require_finite(obs_batch.sim_time, "ObservationBatch.sim_time")
        require_finite(obs_batch.dt, "ObservationBatch.dt")
        dt = float(obs_batch.dt)
        if dt <= 0.0:
            raise NumericalInvariantError(
                f"ObservationBatch.dt must be positive, got {dt}.",
                context={"dt": dt, "sim_time": obs_batch.sim_time},
            )

        now = float(obs_batch.sim_time)
        if self._has_stepped:
            if now < self._prev_sim_time - 1e-9:
                raise NumericalInvariantError(
                    f"Non-monotonic ObservationBatch.sim_time={now} < prev={self._prev_sim_time} "
                    "in MaxPressureSignalController; call reset() between episodes.",
                    context={"sim_time": now, "prev_sim_time": self._prev_sim_time},
                )
            step_dt = now - self._prev_sim_time if now > self._prev_sim_time + 1e-9 else dt
            self._belief_tracker.predict(
                dt=step_dt,
                post_safety_accels={},
                v2x_polled_ids=self._prev_v2x_polls,
                sim_time=self._prev_sim_time,
            )

        belief = self._belief_tracker.observe(obs_batch)
        self._last_belief_state = belief

        vehs_by_corridor: dict[str, list[str]] = {}
        for vid in sorted(belief.vehicles):
            cid = belief.vehicles[vid].corridor_id
            vehs_by_corridor.setdefault(cid, []).append(vid)

        down_pressures = self._compute_downstream_corridor_pressures(belief, vehs_by_corridor)

        tls_desired_greens: dict[str, frozenset[int]] = {}
        total_emergency_preempts = 0
        juncs_by_tls: dict[str, list[JunctionSpec]] = {}
        for jid in sorted(self._topology.junctions):
            junc = self._topology.junctions[jid]
            if not is_junction_regulated_tls(junc, belief) or junc.tls_id is None:
                continue
            juncs_by_tls.setdefault(junc.tls_id, []).append(junc)

        for tls_id, junc_group in juncs_by_tls.items():
            greens, n_emerg = self._select_junction_greens(
                junc_group=junc_group,
                belief=belief,
                vehs_by_corridor=vehs_by_corridor,
                down_pressures=down_pressures,
            )
            tls_desired_greens[tls_id] = greens
            total_emergency_preempts += n_emerg

        v2x_polls = self._v2x_selector.select_polls(
            belief=belief,
            topology=self._topology,
            dbn_snapshot=None,
        )

        modes = {vid: LongitudinalMode.CRUISE for vid in sorted(belief.vehicles)}
        self._prev_v2x_polls = v2x_polls
        self._prev_sim_time = now
        self._has_stepped = True
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return SwarmControlAction(
            sim_time=now,
            target_speeds={},
            post_safety_accels={},
            modes=modes,
            tls_desired_greens=tls_desired_greens,
            broadcast_edge_costs=None,
            reroute_hysteresis_s=self._control_config.reroute_hysteresis_s,
            v2x_polls=v2x_polls,
            safety_clamp_count=0,
            zero_speed_deadzone_count=0,
            control_latency_ms=latency_ms,
            emergency_preempt_count=total_emergency_preempts,
        )


class FCFSReservationController:
    """Multi-intersection Dresner-Stone AIM First-Come-First-Served reservation controller."""

    def __init__(
        self,
        topology: RoadTopology,
        control_config: ControlConfig | None = None,
        observation_config: ObservationConfig | None = None,
        *,
        belief_tracker: BeliefTrackerProtocol | None = None,
        prediction_horizon_s: float = 6.0,
    ) -> None:
        self._topology = topology
        self._control_config = control_config or ControlConfig()
        self._obs_config = observation_config or ObservationConfig()
        self._belief_tracker: BeliefTrackerProtocol = (
            belief_tracker
            if belief_tracker is not None
            else _build_default_belief_tracker(
                topology=topology,
                observation_config=self._obs_config,
                prediction_horizon_s=prediction_horizon_s,
            )
        )
        self._scheduler = PriorityDAGScheduler(self._control_config)
        self._safety_filter = ObservableSafetyFilter(self._control_config)
        self._v2x_selector = VoIV2XSelector(self._obs_config)

        self._last_belief_state: SwarmBeliefState | None = None
        self._last_schedule: ScheduleResult | None = None
        self._prev_post_safety_accels: dict[str, float] = {}
        self._prev_v2x_polls: tuple[str, ...] = ()
        self._speed_controlled_vehs: set[str] = set()
        self._prev_sim_time: float = 0.0
        self._has_stepped: bool = False

    @property
    def policy_name(self) -> str:
        """Return canonical policy identifier ``'fcfs_reservation'``."""
        return "fcfs_reservation"

    @property
    def last_dbn_snapshot(self) -> DBNStateSnapshot | None:
        """Return ``None`` (FCFS AIM does not construct a DBN)."""
        return None

    @property
    def last_belief_state(self) -> SwarmBeliefState | None:
        """Return the filtered :class:`SwarmBeliefState` from the most recent ``act`` call."""
        return self._last_belief_state

    @property
    def last_schedule(self) -> ScheduleResult | None:
        """Return the decoded FCFS :class:`ScheduleResult` from the most recent ``act`` call."""
        return self._last_schedule

    def reset(self) -> None:
        """Reset belief filter, TLS minimum-green holds, and V2X cooldowns."""
        self._belief_tracker.reset()
        self._scheduler.reset()
        self._v2x_selector.reset()
        self._last_belief_state = None
        self._last_schedule = None
        self._prev_post_safety_accels = {}
        self._prev_v2x_polls = ()
        self._speed_controlled_vehs.clear()
        self._prev_sim_time = 0.0
        self._has_stepped = False

    def act(self, obs_batch: ObservationBatch) -> SwarmControlAction:
        """Advance belief filter and compute conflict-free FCFS AIM longitudinal & TLS actions."""
        t0 = time.perf_counter()
        require_finite(obs_batch.sim_time, "ObservationBatch.sim_time")
        require_finite(obs_batch.dt, "ObservationBatch.dt")
        dt = float(obs_batch.dt)
        if dt <= 0.0:
            raise NumericalInvariantError(
                f"ObservationBatch.dt must be positive, got {dt}.",
                context={"dt": dt, "sim_time": obs_batch.sim_time},
            )

        now = float(obs_batch.sim_time)
        if self._has_stepped:
            if now < self._prev_sim_time - 1e-9:
                raise NumericalInvariantError(
                    f"Non-monotonic ObservationBatch.sim_time={now} < prev={self._prev_sim_time} "
                    "in FCFSReservationController; call reset() between episodes.",
                    context={"sim_time": now, "prev_sim_time": self._prev_sim_time},
                )
            step_dt = now - self._prev_sim_time if now > self._prev_sim_time + 1e-9 else dt
            self._belief_tracker.predict(
                dt=step_dt,
                post_safety_accels=self._prev_post_safety_accels,
                v2x_polled_ids=self._prev_v2x_polls,
                sim_time=self._prev_sim_time,
            )

        belief = self._belief_tracker.observe(obs_batch)
        self._last_belief_state = belief

        # Pure Dresner-Stone AIM: First-Come-First-Served slot reservation without predictive DBN spillback gate.
        schedule = self._scheduler.decode(
            belief=belief,
            topology=self._topology,
            maxsum_result=None,
            dbn_snapshot=None,
            enable_spillback_gate=False,
        )
        self._last_schedule = schedule

        glide = compute_ecoglide_speeds(
            belief=belief,
            topology=self._topology,
            schedule=schedule,
            control_config=self._control_config,
            base_modes=None,
        )
        safety = self._safety_filter.apply(
            belief=belief,
            topology=self._topology,
            desired_speeds=glide.desired_speeds,
            must_hold_stopline=schedule.must_hold_stopline,
            schedule=schedule,
        )
        v2x_polls = self._v2x_selector.select_polls(
            belief=belief,
            topology=self._topology,
            dbn_snapshot=None,
        )

        v_dead = self._control_config.zero_speed_deadzone_mps
        modes: dict[str, LongitudinalMode] = {}
        for vid, mode in glide.effective_modes.items():
            veh = belief.vehicles[vid]
            if veh.in_junction_id is None and safety.target_speeds.get(vid, 0.0) <= v_dead:
                modes[vid] = LongitudinalMode.YIELD
            else:
                modes[vid] = mode

        actuated_speeds, self._speed_controlled_vehs = select_actuated_target_speeds(
            belief=belief,
            topology=self._topology,
            safety=safety,
            control_config=self._control_config,
            must_hold_stopline=schedule.must_hold_stopline,
            granted_vehicles=schedule.granted_vehicles,
            previously_controlled=self._speed_controlled_vehs,
            weaving_vehicles=schedule.weaving_vehicles,
        )
        post_shield_weaving_speeds = {
            vid: actuated_speeds[vid]
            for vid in glide.weaving_target_speeds
            if vid in actuated_speeds and actuated_speeds[vid] >= 0.0
        }

        self._prev_post_safety_accels = dict(safety.post_safety_accels)
        self._prev_v2x_polls = v2x_polls
        self._prev_sim_time = now
        self._has_stepped = True

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SwarmControlAction(
            sim_time=now,
            target_speeds=actuated_speeds,
            post_safety_accels=safety.post_safety_accels,
            modes=modes,
            tls_desired_greens=schedule.tls_desired_greens,
            broadcast_edge_costs=None,
            reroute_hysteresis_s=self._control_config.reroute_hysteresis_s,
            v2x_polls=v2x_polls,
            safety_clamp_count=safety.safety_clamp_count,
            zero_speed_deadzone_count=safety.zero_speed_deadzone_count,
            control_latency_ms=latency_ms,
            arrival_time_offsets_s=schedule.arrival_time_offsets_s,
            weaving_target_speeds=post_shield_weaving_speeds,
            cbf_clamp_count=safety.cbf_clamp_count,
            pedestrian_yield_count=safety.pedestrian_yield_count,
            emergency_preempt_count=safety.emergency_preempt_count,
        )


__all__ = [
    "ActuatedSignalController",
    "FCFSReservationController",
    "FixedSignalController",
    "MaxPressureSignalController",
    "UnregulatedUnsignalizedController",
]
