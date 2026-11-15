"""Sequential Priority-DAG conflict-free TLS link and 2D conflict-cell micro-slot decoder.

Decodes either factored Damped Max-Sum preferences (with 2-hop DBN cascade priority, continuous
weaving offsets, and spillback backpressure gating) or First-Come-First-Served (Dresner-Stone AIM)
arrivals into:
1. Guaranteed conflict-free TLS green link sets ``tls_desired_greens`` verified against
   ``JunctionSpec.tls_link_foe_matrix`` (omitted for ``unregulated`` signal-free junctions),
2. Exact 2D swept-polygon :class:`~swarm.contracts.ConflictCellSpec` micro-slot reservations
   allowing orthogonal and non-conflicting streams to interleave smoothly through 0.8-1.5 s gaps
   without stopping (``weaving_vehicles`` & ``arrival_time_offsets_s``),
3. Conservative conflict-cell occupancy reservations around uncoordinated human drivers
   (``not veh.is_v2x_av``), strict crosswalk/jaywalker pedestrian holds, and preemptive green-wave
   lane flushing for approaching ``is_emergency`` vehicles.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import heapq
import math

import numpy as np

from ..config import ControlConfig
from ..contracts import (
    CorridorSpec,
    CrosswalkBelief,
    DBNStateSnapshot,
    JunctionSpec,
    LongitudinalMode,
    RelationType,
    RoadTopology,
    SwarmBeliefState,
    TurnOption,
    VehicleBelief,
)
from ..logging_utils import (
    NumericalInvariantError,
    TopologyIntegrityError,
    require_finite,
    require_probability_range,
    require_probability_simplex,
)
from .maxsum import (
    MaxSumResult,
    compute_expected_outgoing_spillback,
    is_junction_regulated_tls,
)

_PLANNING_HORIZON_S: float = 12.0
_IMMEDIATE_GRANT_SLACK_S: float = 0.85
_WEAVING_GRANT_SLACK_S: float = 0.25
_JUNCTION_TRAVERSAL_WIDTH_M: float = 14.0
_Z95_ONE_SIDED: float = 1.645
_DRY_GRIP_MU: float = 0.85


@dataclass(frozen=True)
class ScheduleResult:
    """Conflict-free TLS green sets, granted/weaving/hold sets, and micro-slot timing offsets."""

    tls_desired_greens: dict[str, frozenset[int]]
    granted_vehicles: frozenset[str]
    must_hold_stopline: frozenset[str]
    scheduled_start_s: dict[str, float]
    scheduled_end_s: dict[str, float]
    arrival_time_offsets_s: dict[str, float] = field(default_factory=dict)
    weaving_vehicles: frozenset[str] = frozenset()
    crosswalk_held_vehicles: frozenset[str] = frozenset()
    emergency_preempted_vehicles: frozenset[str] = frozenset()


@dataclass
class _TlsHoldRecord:
    green_links: frozenset[int]
    requested_at: float
    green_started_at: float | None = None


def _are_links_live_green(
    links: Iterable[int],
    tls_id: str,
    tls_states: Mapping[str, str],
) -> bool:
    """Return ``True`` when all ``links`` are currently ``'G'``/``'g'`` in ``tls_states`` (or untracked)."""
    ryg = tls_states.get(tls_id)
    if ryg is None:
        return True
    link_list = list(links)
    if not link_list:
        return True
    return all(0 <= idx < len(ryg) and ryg[idx] in ("G", "g") for idx in link_list)


def are_tls_links_compatible(
    candidate_links: Iterable[int],
    existing_greens: frozenset[int] | set[int],
    foe_matrix: np.ndarray,
    junction_id: str,
) -> bool:
    """Return ``True`` iff ``candidate_links`` have zero internal or external conflicts in ``foe_matrix``."""
    cand_list = list(dict.fromkeys(int(idx) for idx in candidate_links))
    n_links = foe_matrix.shape[0]
    for idx, l_a in enumerate(cand_list):
        if l_a < 0 or l_a >= n_links:
            raise TopologyIntegrityError(
                f"TLS link index {l_a} out of bounds [0, {n_links}) at junction {junction_id!r}.",
                context={"junction_id": junction_id, "link_index": l_a, "num_tls_links": n_links},
            )
        for l_b in cand_list[idx + 1 :]:
            if l_b < 0 or l_b >= n_links:
                raise TopologyIntegrityError(
                    f"TLS link index {l_b} out of bounds [0, {n_links}) at junction {junction_id!r}.",
                    context={"junction_id": junction_id, "link_index": l_b, "num_tls_links": n_links},
                )
            if bool(foe_matrix[l_a, l_b]) or bool(foe_matrix[l_b, l_a]):
                return False
        for l_prev in existing_greens:
            if l_a == l_prev:
                continue
            if bool(foe_matrix[l_a, l_prev]) or bool(foe_matrix[l_prev, l_a]):
                return False
    return True


def verify_conflict_free_greens(
    junction: JunctionSpec,
    green_links: frozenset[int] | set[int],
) -> None:
    """Fail loudly if any pair of granted links in ``green_links`` conflicts in ``tls_link_foe_matrix``."""
    ordered = sorted(green_links)
    n_links = junction.num_tls_links
    for idx, l_a in enumerate(ordered):
        if l_a < 0 or l_a >= n_links:
            raise TopologyIntegrityError(
                f"Granted TLS link {l_a} out of bounds [0, {n_links}) on {junction.junction_id!r}.",
                context={"junction_id": junction.junction_id, "link_index": l_a, "num_tls_links": n_links},
            )
        for l_b in ordered[idx + 1 :]:
            if bool(junction.tls_link_foe_matrix[l_a, l_b]) or bool(junction.tls_link_foe_matrix[l_b, l_a]):
                raise NumericalInvariantError(
                    f"Conflicting TLS links ({l_a}, {l_b}) simultaneously granted at {junction.junction_id!r}.",
                    context={"junction_id": junction.junction_id, "link_a": l_a, "link_b": l_b},
                )


def _pair_turn_conflict_prob(
    topology: RoadTopology,
    junction_id: str,
    veh_a: VehicleBelief,
    corr_a: CorridorSpec,
    veh_b: VehicleBelief,
    corr_b: CorridorSpec,
    open_lanes_by_edge: Mapping[str, int] | None = None,
    belief: SwarmBeliefState | None = None,
) -> float:
    """Compute belief-expected turn conflict probability ``P(conflict(a, b))`` at ``junction_id``."""
    junc = topology.junctions.get(junction_id)
    if junc is None:
        raise TopologyIntegrityError(
            f"Unknown junction_id {junction_id!r} in _pair_turn_conflict_prob.",
            context={"junction_id": junction_id},
        )

    a_clearing = veh_a.in_junction_id == junction_id and corr_a.to_junction != junction_id
    b_clearing = veh_b.in_junction_id == junction_id and corr_b.to_junction != junction_id

    if not a_clearing and corr_a.to_junction != junction_id:
        raise TopologyIntegrityError(
            f"Vehicle {veh_a.veh_id!r} corridor {corr_a.corridor_id!r} targets junction "
            f"{corr_a.to_junction!r}, not {junction_id!r} (in_junction_id={veh_a.in_junction_id!r}).",
            context={
                "junction_id": junction_id,
                "veh_id": veh_a.veh_id,
                "corridor_id": corr_a.corridor_id,
                "corridor_to_junction": corr_a.to_junction,
                "in_junction_id": veh_a.in_junction_id,
            },
        )
    if not b_clearing and corr_b.to_junction != junction_id:
        raise TopologyIntegrityError(
            f"Vehicle {veh_b.veh_id!r} corridor {corr_b.corridor_id!r} targets junction "
            f"{corr_b.to_junction!r}, not {junction_id!r} (in_junction_id={veh_b.in_junction_id!r}).",
            context={
                "junction_id": junction_id,
                "veh_id": veh_b.veh_id,
                "corridor_id": corr_b.corridor_id,
                "corridor_to_junction": corr_b.to_junction,
                "in_junction_id": veh_b.in_junction_id,
            },
        )

    if a_clearing and b_clearing:
        return 0.0

    is_signalized_tls = is_junction_regulated_tls(junc, belief)
    open_lanes = open_lanes_by_edge if open_lanes_by_edge is not None else (
        belief.open_lanes_by_edge if belief is not None else {}
    )

    if a_clearing or b_clearing:
        if is_signalized_tls:
            # At signalized TLS junctions, verify_conflict_free_greens + 3.0s yellow clearance
            # enforce cross-phase separation; longitudinal spacing is enforced by leader headway & IDM.
            return 0.0

        veh_app, corr_app, corr_clear = (
            (veh_b, corr_b, corr_a) if a_clearing else (veh_a, corr_a, corr_b)
        )
        if not corr_app.turn_options:
            return 0.0
        clearing_feeders = [
            (in_cid, opt_c)
            for in_cid in junc.incoming_corridors
            if not topology.corridors[in_cid].is_exit_fringe
            for opt_c in topology.corridors[in_cid].turn_options
            if opt_c.to_corridor == corr_clear.corridor_id
        ]
        if not clearing_feeders:
            return 0.0
        clear_open_lanes = topology.effective_lanes(corr_clear.corridor_id, open_lanes)
        total_clear = 0.0
        for opt_app in corr_app.turn_options:
            p_app = float(veh_app.turn_probs[opt_app.turn_idx])
            if p_app <= 1e-6:
                continue
            conflicts = any(
                (
                    in_cid != corr_app.corridor_id
                    and (
                        (
                            opt_c.to_corridor == opt_app.to_corridor
                            and (not junc.conflict_cells or clear_open_lanes <= 1)
                        )
                        or topology.turn_conflict(junction_id, opt_c, opt_app)
                    )
                )
                or (
                    in_cid == corr_app.corridor_id
                    and (
                        topology.turn_conflict(junction_id, opt_c, opt_app)
                        or (opt_c.to_corridor == opt_app.to_corridor and clear_open_lanes <= 1)
                    )
                )
                for in_cid, opt_c in clearing_feeders
            )
            if conflicts:
                total_clear += p_app
        return max(0.0, min(1.0, total_clear))

    if not corr_a.turn_options or not corr_b.turn_options:
        return 0.0

    same_corridor = corr_a.corridor_id == corr_b.corridor_id
    if same_corridor and veh_a.lane_index == veh_b.lane_index:
        # Same-lane longitudinal headway (idm_time_headway_s) is enforced directly on lane leaders.
        return 0.0

    total = 0.0
    for opt_a in corr_a.turn_options:
        p_a = float(veh_a.turn_probs[opt_a.turn_idx])
        if p_a <= 1e-6:
            continue
        for opt_b in corr_b.turn_options:
            p_b = float(veh_b.turn_probs[opt_b.turn_idx])
            if p_b <= 1e-6:
                continue
            if same_corridor:
                # Parallel lanes on the same approach discharge side-by-side into multi-lane outgoing
                # corridors; conflict ONLY on crossing turn paths or single-lane merge bottlenecks.
                has_conflict = topology.turn_conflict(junction_id, opt_a, opt_b) or (
                    opt_a.to_corridor == opt_b.to_corridor
                    and topology.effective_lanes(opt_a.to_corridor, open_lanes) <= 1
                )
            elif junc.conflict_cells:
                has_conflict = topology.turn_conflict(junction_id, opt_a, opt_b) or (
                    opt_a.to_corridor == opt_b.to_corridor
                    and topology.effective_lanes(opt_a.to_corridor, open_lanes) <= 1
                )
            else:
                has_conflict = opt_a.to_corridor == opt_b.to_corridor or topology.turn_conflict(
                    junction_id, opt_a, opt_b
                )
            if has_conflict:
                total += p_a * p_b
    return max(0.0, min(1.0, total))


def _physical_slot_duration(
    veh: VehicleBelief,
    corr: CorridorSpec,
    cfg: ControlConfig,
) -> float:
    """Compute physical intersection occupancy duration + 1.645 * eta_std_s (zero +1.5*delays bloat)."""
    v_cross = max(3.5, min(corr.speed_limit_mps, max(float(veh.mean_v_mps), 0.75 * corr.speed_limit_mps)))
    phys_len = _JUNCTION_TRAVERSAL_WIDTH_M + float(veh.length_m) + cfg.idm_min_gap_m
    eta_unc = max(0.30 if not veh.is_v2x_av else 0.0, float(veh.eta_std_s))
    return phys_len / v_cross + _Z95_ONE_SIDED * eta_unc


def _crossing_speed_estimate(
    veh: VehicleBelief,
    corr: CorridorSpec,
    opt: TurnOption,
    cfg: ControlConfig,
    grip_mu: float,
) -> float:
    """Estimate realistic physical traversal speed along ``opt`` accounting for turn radius & grip."""
    v_lim = corr.speed_limit_mps
    if abs(float(opt.angle_rad)) > 0.25:
        rho = max(0.20, min(1.15, float(grip_mu) / _DRY_GRIP_MU))
        a_lat = min(float(veh.max_lat_accel_mps2) * rho, 0.60 * float(grip_mu) * 9.81)
        v_turn = math.sqrt(max(2.25, a_lat * max(4.0, float(opt.turn_radius_m))))
        v_lim = min(v_lim, max(cfg.min_glide_speed_mps, v_turn))
    return max(3.5, min(v_lim, max(float(veh.mean_v_mps), 0.78 * v_lim)))


def _pair_forbidden_stopline_interval(
    topology: RoadTopology,
    junc: JunctionSpec,
    veh_i: VehicleBelief,
    corr_i: CorridorSpec,
    veh_j: VehicleBelief,
    corr_j: CorridorSpec,
    t_start_j: float,
    t_end_j: float,
    cfg: ControlConfig,
    belief: SwarmBeliefState,
    dbn_edge_hw: float = 0.0,
) -> tuple[float, float] | None:
    """Compute forbidden stopline start interval ``(L_forbid, U_forbid)`` for ``veh_i`` vs ``veh_j``."""
    jid = junc.junction_id
    if veh_j.in_junction_id == jid:
        return (-1e6, t_end_j)

    if not junc.conflict_cells:
        if is_junction_regulated_tls(junc, belief):
            return (-1e6, t_end_j)
        dur_i = _physical_slot_duration(veh_i, corr_i, cfg)
        return (t_start_j - dur_i, t_end_j)

    pos_std_i = math.sqrt(max(0.0, float(veh_i.cov_2x2[0, 0])))
    pos_std_j = math.sqrt(max(0.0, float(veh_j.cov_2x2[0, 0])))
    u_i = 0.5 * cfg.uncertainty_safety_beta * pos_std_i
    u_j = 0.5 * cfg.uncertainty_safety_beta * pos_std_j + (0.65 if not veh_j.is_v2x_av else 0.0)
    eta_std_i = max(0.0, float(veh_i.eta_std_s))
    eta_std_j = max(0.30 if not veh_j.is_v2x_av else 0.0, float(veh_j.eta_std_s))
    rho = max(0.25, min(1.15, float(belief.grip_mu) / _DRY_GRIP_MU))
    grip_scale = 1.0 / math.sqrt(min(1.0, rho))

    l_min = math.inf
    u_max = -math.inf

    for opt_i in corr_i.turn_options:
        p_i = float(veh_i.turn_probs[opt_i.turn_idx])
        if p_i <= 0.04:
            continue
        for opt_j in corr_j.turn_options:
            p_j = float(veh_j.turn_probs[opt_j.turn_idx])
            if p_i * p_j < 0.04:
                continue
            cell = topology.find_conflict_cell(
                jid,
                (corr_i.corridor_id, opt_i.turn_idx),
                (corr_j.corridor_id, opt_j.turn_idx),
            )
            single_lane_merge = (
                cell is None
                and opt_i.to_corridor == opt_j.to_corridor
                and topology.effective_lanes(opt_i.to_corridor, belief.open_lanes_by_edge) <= 1
            )
            if cell is None and not single_lane_merge:
                continue

            v_i = _crossing_speed_estimate(veh_i, corr_i, opt_i, cfg, belief.grip_mu)
            v_j = _crossing_speed_estimate(veh_j, corr_j, opt_j, cfg, belief.grip_mu)

            if cell is not None:
                sin_a = max(0.35, abs(math.sin(float(cell.crossing_angle_rad))))
                d_lat = min(4.2, 0.5 * (float(veh_i.width_m) + float(veh_j.width_m)) / sin_a)
                s_i_in, s_i_out = float(cell.s_a_in_m), float(cell.s_a_out_m)
                s_j_in, s_j_out = float(cell.s_b_in_m), float(cell.s_b_out_m)
                is_merge_cell = bool(cell.is_merge)
            else:
                d_lat = 1.0
                s_i_in, s_i_out = 10.0, 14.0
                s_j_in, s_j_out = 10.0, 14.0
                is_merge_cell = True

            tau_j_enter = max(0.0, (s_j_in - 0.5 * float(veh_j.length_m) - d_lat - u_j) / v_j)
            tau_j_clear = (s_j_out + 0.5 * float(veh_j.length_m) + d_lat + u_j) / v_j
            tau_i_enter = max(0.0, (s_i_in - 0.5 * float(veh_i.length_m) - d_lat - u_i) / v_i)
            tau_i_clear = (s_i_out + 0.5 * float(veh_i.length_m) + d_lat + u_i) / v_i

            base_hw = max(
                cfg.weaving_min_headway_s * (1.10 if is_merge_cell else 0.82),
                min(1.45, dbn_edge_hw) if dbn_edge_hw > 0.0 else 0.0,
            )
            phys_margin_s = (
                cfg.cbf_conflict_margin_m / max(4.5, 0.5 * (v_i + v_j))
                + 0.65 * _Z95_ONE_SIDED * math.sqrt(eta_std_i * eta_std_i + eta_std_j * eta_std_j)
            )
            dt_gap = max(base_hw, phys_margin_s) * grip_scale
            if veh_j.is_emergency and not veh_i.is_emergency:
                dt_gap += 0.55

            l_cell = (t_start_j + tau_j_enter) - dt_gap - tau_i_clear
            u_cell = (t_start_j + tau_j_clear) + dt_gap - tau_i_enter
            l_min = min(l_min, l_cell)
            u_max = max(u_max, u_cell)

    if not math.isfinite(l_min) or u_max <= l_min:
        return None
    return (l_min, u_max)


def _crosswalk_clear_delay_s(
    veh: VehicleBelief,
    corr: CorridorSpec,
    junc: JunctionSpec,
    topology: RoadTopology,
    belief: SwarmBeliefState,
    cfg: ControlConfig,
) -> float:
    """Return required wait time ``[s]`` until conflicting pedestrians clear ``junc`` crosswalks."""
    if not belief.crosswalks or corr.is_exit_fringe:
        return 0.0

    jid = junc.junction_id
    thresh = cfg.crosswalk_conflict_prob_threshold
    max_clear_s = 0.0

    checked_ids: set[str] = set()
    for opt in corr.turn_options:
        if float(veh.turn_probs[opt.turn_idx]) < 0.08:
            continue
        for cw_spec in topology.conflicting_crosswalks(jid, (corr.corridor_id, opt.turn_idx)):
            checked_ids.add(cw_spec.crosswalk_id)
            cw_bel = belief.crosswalks.get(cw_spec.crosswalk_id)
            if cw_bel is None:
                continue
            max_clear_s = max(max_clear_s, _eval_single_crosswalk_delay(cw_bel, thresh))

    # Also check dynamic approach/exit jaywalk zones on corr.edges, likely outgoing corridors, or jid.
    likely_out_corrs = {
        opt.to_corridor
        for opt in corr.turn_options
        if float(veh.turn_probs[opt.turn_idx]) >= 0.10
    }
    for cw_id, cw_bel in belief.crosswalks.items():
        if cw_id in checked_ids:
            continue
        on_approach_edge = bool(cw_bel.edge_id) and cw_bel.edge_id in corr.edges
        if on_approach_edge and cw_bel.corridor_pos_m is not None:
            if float(cw_bel.corridor_pos_m) < float(veh.mean_s_m) - 1.5:
                continue
        on_near_exit_edge = False
        if bool(cw_bel.edge_id) and cw_bel.corridor_pos_m is not None:
            out_cid = topology.edge_to_corridor.get(cw_bel.edge_id)
            if out_cid in likely_out_corrs:
                s_exit = float(topology.edge_offset_in_corridor.get(cw_bel.edge_id, 0.0)) + float(
                    cw_bel.corridor_pos_m
                )
                if s_exit <= 22.0:
                    on_near_exit_edge = True
        is_unmapped_junc_cw = cw_bel.junction_id == jid and (
            cw_id not in topology.crosswalks
            or not topology.crosswalks[cw_id].conflicting_turns
            or topology.crosswalks[cw_id].edge_id in corr.edges
            or topology.edge_to_corridor.get(topology.crosswalks[cw_id].edge_id) in likely_out_corrs
        )
        if on_approach_edge or on_near_exit_edge or is_unmapped_junc_cw:
            max_clear_s = max(max_clear_s, _eval_single_crosswalk_delay(cw_bel, thresh))

    return max_clear_s


def _eval_single_crosswalk_delay(cw_bel: CrosswalkBelief, prob_thresh: float) -> float:
    require_probability_range(cw_bel.occupancy_prob, f"CrosswalkBelief[{cw_bel.crosswalk_id}].occupancy_prob")
    require_probability_range(cw_bel.jaywalk_prob, f"CrosswalkBelief[{cw_bel.crosswalk_id}].jaywalk_prob")
    require_finite(cw_bel.expected_ped_count, f"CrosswalkBelief[{cw_bel.crosswalk_id}].expected_ped_count")
    require_finite(cw_bel.estimated_clear_eta_s, f"CrosswalkBelief[{cw_bel.crosswalk_id}].estimated_clear_eta_s")

    occ_p = float(cw_bel.occupancy_prob)
    jw_p = float(cw_bel.jaywalk_prob)
    ped_cnt = float(cw_bel.expected_ped_count)
    if max(occ_p, jw_p) < prob_thresh and ped_cnt < 0.25:
        return 0.0
    safety_buf = 1.4 if jw_p >= prob_thresh else 1.8
    return max(1.5, float(cw_bel.estimated_clear_eta_s)) + safety_buf


class PriorityDAGScheduler:
    """Multi-intersection conflict-free TLS link & 2D conflict-cell micro-slot decoder."""

    def __init__(self, control_config: ControlConfig) -> None:
        self._cfg = control_config
        self._tls_holds: dict[str, _TlsHoldRecord] = {}
        self._tls_red_elapsed_s: dict[str, np.ndarray] = {}
        self._last_decode_time: float | None = None

    def reset(self) -> None:
        """Clear per-TLS minimum-green hold and red-starvation state across episodes."""
        self._tls_holds.clear()
        self._tls_red_elapsed_s.clear()
        self._last_decode_time = None

    def decode(
        self,
        belief: SwarmBeliefState,
        topology: RoadTopology,
        *,
        maxsum_result: MaxSumResult | None = None,
        dbn_snapshot: DBNStateSnapshot | None = None,
        enable_spillback_gate: bool = True,
    ) -> ScheduleResult:
        """Decode conflict-free per-junction TLS green sets and 2D conflict-cell reservations."""
        require_finite(belief.sim_time, "SwarmBeliefState.sim_time")
        require_finite(belief.grip_mu, "SwarmBeliefState.grip_mu")
        now_sim = float(belief.sim_time)
        dt_red = (
            max(0.0, float(belief.dt))
            if self._last_decode_time is None
            else max(0.0, min(5.0, now_sim - self._last_decode_time))
        )
        self._last_decode_time = now_sim
        for tls_id, ryg in belief.tls_states.items():
            red_arr = self._tls_red_elapsed_s.get(tls_id)
            if red_arr is None or red_arr.shape != (len(ryg),):
                red_arr = np.zeros(len(ryg), dtype=np.float64)
                self._tls_red_elapsed_s[tls_id] = red_arr
            for idx, ch in enumerate(ryg):
                if ch in ("G", "g"):
                    red_arr[idx] = 0.0
                else:
                    red_arr[idx] += dt_red

        cfg = self._cfg
        theta_spill = cfg.spillback_threshold
        theta_risk = cfg.conflict_risk_threshold

        # Lookup pair target headways from DBN snapshot edges when available.
        dbn_pair_hw: dict[tuple[str, str], float] = {}
        if dbn_snapshot is not None:
            for edge in dbn_snapshot.edges:
                if edge.relation == RelationType.SAME_JUNCTION_CONFLICT:
                    hw = float(edge.target_headway_s)
                    dbn_pair_hw[(edge.src_id, edge.dst_id)] = hw
                    dbn_pair_hw[(edge.dst_id, edge.src_id)] = hw

        # Precompute corridor spillback risks and remaining storage capacities.
        corridor_q_spill: dict[str, float] = {}
        corridor_rem_slots: dict[str, int] = {}
        active_by_corridor: dict[str, list[VehicleBelief]] = {cid: [] for cid in topology.corridors}
        in_junction_by_jid: dict[str, list[VehicleBelief]] = {jid: [] for jid in topology.junctions}

        for vid in sorted(belief.vehicles):
            veh = belief.vehicles[vid]
            if veh.corridor_id not in topology.corridors:
                raise TopologyIntegrityError(
                    f"Vehicle {vid!r} references unknown corridor {veh.corridor_id!r} in scheduler.",
                    context={"veh_id": vid, "corridor_id": veh.corridor_id},
                )
            if veh.in_junction_id is not None:
                if veh.in_junction_id not in in_junction_by_jid:
                    raise TopologyIntegrityError(
                        f"Vehicle {vid!r} references unknown in_junction_id {veh.in_junction_id!r}.",
                        context={"veh_id": vid, "in_junction_id": veh.in_junction_id},
                    )
                in_junction_by_jid[veh.in_junction_id].append(veh)
            else:
                active_by_corridor[veh.corridor_id].append(veh)

        for cid, corr in topology.corridors.items():
            cap = topology.effective_capacity(cid, belief.open_lanes_by_edge)
            if cid in belief.corridors:
                occ_count = int(belief.corridors[cid].active_count)
                base_tail_q = float(belief.corridors[cid].tail_blockage_prob)
                require_probability_range(base_tail_q, f"CorridorBeliefStats[{cid}].tail_blockage_prob")
            else:
                occ_count = len(active_by_corridor[cid])
                base_tail_q = 0.0

            if dbn_snapshot is not None and cid in dbn_snapshot.corridor_spillback_pred:
                q_pred = float(dbn_snapshot.corridor_spillback_pred[cid])
                require_probability_range(q_pred, f"corridor_spillback_pred[{cid}]")
                corridor_q_spill[cid] = max(0.0, min(1.0, q_pred))
            else:
                corridor_q_spill[cid] = max(0.0, min(1.0, base_tail_q))

            if enable_spillback_gate and corridor_q_spill[cid] > theta_spill and not corr.is_exit_fringe:
                corridor_rem_slots[cid] = 0
            else:
                corridor_rem_slots[cid] = max(0, cap - occ_count)

        tls_desired_greens: dict[str, frozenset[int]] = {}
        granted_vehicles: set[str] = set()
        must_hold_stopline: set[str] = set()
        weaving_vehicles: set[str] = set()
        crosswalk_held_vehicles: set[str] = set()
        emergency_preempted_vehicles: set[str] = set()
        scheduled_start_s: dict[str, float] = {}
        scheduled_end_s: dict[str, float] = {}
        arrival_time_offsets_s: dict[str, float] = {}

        # Vehicles currently inside junctions or cruising on exit-fringe corridors are free to proceed.
        for veh in belief.vehicles.values():
            corr = topology.corridors[veh.corridor_id]
            if veh.in_junction_id is not None or corr.is_exit_fringe:
                granted_vehicles.add(veh.veh_id)
                scheduled_start_s[veh.veh_id] = 0.0
                scheduled_end_s[veh.veh_id] = _physical_slot_duration(veh, corr, cfg)
                arrival_time_offsets_s[veh.veh_id] = 0.0

        # Decode each junction across the city road network, accumulating joined TLS link sets jointly.
        tls_active_greens_by_id: dict[str, set[int]] = {}
        tls_juncs_by_id: dict[str, list[JunctionSpec]] = {}
        tls_approaching_by_id: dict[str, list[VehicleBelief]] = {}
        for jid in sorted(topology.junctions):
            junc = topology.junctions[jid]
            is_signalized_tls = is_junction_regulated_tls(junc, belief)

            approaching: list[VehicleBelief] = []
            far_cruising: list[VehicleBelief] = []
            for in_cid in junc.incoming_corridors:
                in_corr = topology.corridors[in_cid]
                if in_corr.is_exit_fringe:
                    continue
                for veh in active_by_corridor[in_cid]:
                    if not in_corr.is_exit_fringe and len(veh.turn_probs) != len(in_corr.turn_options):
                        raise NumericalInvariantError(
                            f"Vehicle {veh.veh_id!r} turn_probs len {len(veh.turn_probs)} != "
                            f"{len(in_corr.turn_options)} on corridor {in_cid!r}.",
                            context={"veh_id": veh.veh_id, "corridor_id": in_cid},
                        )
                    require_probability_simplex(veh.turn_probs, f"VehicleBelief[{veh.veh_id}].turn_probs")
                    horizon = max(_PLANNING_HORIZON_S, cfg.emergency_preempt_horizon_s if veh.is_emergency else 0.0)
                    if float(veh.free_eta_s) <= horizon:
                        approaching.append(veh)
                    else:
                        far_cruising.append(veh)

            # Far vehicles (> planning horizon) cruise freely unless outgoing corridor is spilled back.
            for veh in far_cruising:
                in_corr = topology.corridors[veh.corridor_id]
                q_out = (
                    maxsum_result.expected_out_spillback[veh.veh_id]
                    if maxsum_result is not None and veh.veh_id in maxsum_result.expected_out_spillback
                    else compute_expected_outgoing_spillback(veh, in_corr, belief, dbn_snapshot)
                )
                if not (enable_spillback_gate and q_out > theta_spill):
                    granted_vehicles.add(veh.veh_id)
                scheduled_start_s[veh.veh_id] = float(veh.free_eta_s)
                scheduled_end_s[veh.veh_id] = float(veh.free_eta_s) + _physical_slot_duration(veh, in_corr, cfg)
                arrival_time_offsets_s[veh.veh_id] = 0.0

            # Establish same-lane physical leader map AND identify vehicles flushing ahead of emergency vehicles.
            lane_leader: dict[str, str] = {}
            emergency_flush_ids: set[str] = set()
            by_lane: dict[tuple[str, int], list[VehicleBelief]] = {}
            for veh in approaching:
                by_lane.setdefault((veh.corridor_id, veh.lane_index), []).append(veh)
                if veh.is_emergency and float(veh.free_eta_s) <= cfg.emergency_preempt_horizon_s:
                    emergency_flush_ids.add(veh.veh_id)

            for lane_vehs in by_lane.values():
                if len(lane_vehs) > 1:
                    desc_s = sorted(lane_vehs, key=lambda v: (-float(v.mean_s_m), v.veh_id))
                    for idx in range(1, len(desc_s)):
                        lane_leader[desc_s[idx].veh_id] = desc_s[idx - 1].veh_id
                    # Propagate emergency lane-flushing priority upstream to all leaders blocking an emergency vehicle!
                    has_emerg_behind = False
                    for v_rev in reversed(desc_s):
                        if v_rev.veh_id in emergency_flush_ids:
                            has_emerg_behind = True
                        elif has_emerg_behind:
                            emergency_flush_ids.add(v_rev.veh_id)

            ordered_approaching = self._sort_approaching_vehicles(
                approaching=approaching,
                junc=junc,
                topology=topology,
                belief=belief,
                lane_leader=lane_leader,
                emergency_flush_ids=emergency_flush_ids,
                is_signalized_tls=is_signalized_tls,
                corridor_q_spill=corridor_q_spill,
                corridor_rem_slots=corridor_rem_slots,
                enable_spillback_gate=enable_spillback_gate,
                maxsum_result=maxsum_result,
                dbn_snapshot=dbn_snapshot,
            )

            if is_signalized_tls:
                assert junc.tls_id is not None
                active_green_links = tls_active_greens_by_id.setdefault(junc.tls_id, set())
                tls_juncs_by_id.setdefault(junc.tls_id, []).append(junc)
                tls_approaching_by_id.setdefault(junc.tls_id, []).extend(approaching)
                retained = self._retained_min_hold_greens(
                    junc=junc,
                    topology=topology,
                    belief=belief,
                    approaching=approaching,
                    emergency_flush_ids=emergency_flush_ids,
                    corridor_q_spill=corridor_q_spill,
                    corridor_rem_slots=corridor_rem_slots,
                    sim_time=float(belief.sim_time),
                    enable_spillback_gate=enable_spillback_gate,
                )
                for r_idx in sorted(retained):
                    if are_tls_links_compatible(
                        (r_idx,), active_green_links, junc.tls_link_foe_matrix, junc.junction_id
                    ):
                        active_green_links.add(r_idx)
            else:
                active_green_links = set()

            scheduled_at_junc: list[VehicleBelief] = list(in_junction_by_jid[jid])
            for in_v in in_junction_by_jid[jid]:
                in_c = topology.corridors[in_v.corridor_id]
                scheduled_start_s[in_v.veh_id] = 0.0
                scheduled_end_s[in_v.veh_id] = max(0.6, 0.5 * _physical_slot_duration(in_v, in_c, cfg))

            for veh in ordered_approaching:
                vid = veh.veh_id
                corr = topology.corridors[veh.corridor_id]
                opt_map = max(corr.turn_options, key=lambda o: (float(veh.turn_probs[o.turn_idx]), -o.turn_idx))
                out_cid = opt_map.to_corridor
                out_corr = topology.corridors[out_cid]
                is_emerg_prio = vid in emergency_flush_ids

                # Uncoordinated human drivers at unregulated junctions cannot be held via setSpeed;
                # register their predicted uncontrolled trajectory so AVs weave around them!
                if not is_signalized_tls and not veh.is_v2x_av:
                    t_hum = max(0.0, float(veh.free_eta_s))
                    same_lane_lead_id = lane_leader.get(vid)
                    if same_lane_lead_id is not None and same_lane_lead_id in scheduled_start_s:
                        lead_st = scheduled_start_s[same_lane_lead_id]
                        if math.isfinite(lead_st):
                            t_hum = max(t_hum, lead_st + cfg.idm_time_headway_s)
                    dur_hum = _physical_slot_duration(veh, corr, cfg)
                    scheduled_start_s[vid] = t_hum
                    scheduled_end_s[vid] = t_hum + dur_hum
                    arrival_time_offsets_s[vid] = max(0.0, t_hum - max(0.0, float(veh.free_eta_s)))
                    granted_vehicles.add(vid)
                    scheduled_at_junc.append(veh)
                    continue

                q_out_expected = (
                    maxsum_result.expected_out_spillback[vid]
                    if maxsum_result is not None and vid in maxsum_result.expected_out_spillback
                    else compute_expected_outgoing_spillback(veh, corr, belief, dbn_snapshot)
                )
                q_out_map = corridor_q_spill.get(out_cid, 0.0)
                spilled_out = (
                    not is_emerg_prio
                    and enable_spillback_gate
                    and not out_corr.is_exit_fringe
                    and (q_out_expected > theta_spill or q_out_map > theta_spill)
                )
                no_storage = (
                    not is_emerg_prio
                    and not out_corr.is_exit_fringe
                    and corridor_rem_slots.get(out_cid, 1) <= 0
                )
                same_lane_lead_id = lane_leader.get(vid)
                same_lane_blocked = (
                    same_lane_lead_id is not None and same_lane_lead_id in must_hold_stopline
                )

                if spilled_out or no_storage or same_lane_blocked:
                    if veh.is_v2x_av:
                        must_hold_stopline.add(vid)
                    scheduled_start_s[vid] = math.inf
                    scheduled_end_s[vid] = math.inf
                    arrival_time_offsets_s[vid] = 0.0
                    continue

                # Compute earliest crossing start time respecting same-lane leader & crosswalk pedestrians.
                t_free = max(0.0, float(veh.free_eta_s))
                t_earliest = t_free
                if same_lane_lead_id is not None and same_lane_lead_id in scheduled_start_s:
                    lead_start = scheduled_start_s[same_lane_lead_id]
                    if math.isfinite(lead_start):
                        lead_hw = (
                            max(0.85, cfg.weaving_min_headway_s)
                            if (not is_signalized_tls and junc.conflict_cells)
                            else cfg.idm_time_headway_s
                        )
                        t_earliest = max(t_earliest, lead_start + lead_hw)
                    else:
                        if veh.is_v2x_av:
                            must_hold_stopline.add(vid)
                        scheduled_start_s[vid] = math.inf
                        scheduled_end_s[vid] = math.inf
                        arrival_time_offsets_s[vid] = 0.0
                        continue

                ped_clear_s = _crosswalk_clear_delay_s(veh, corr, junc, topology, belief, cfg)
                if ped_clear_s > 0.0:
                    t_earliest = max(t_earliest, ped_clear_s)
                    if t_free <= ped_clear_s + 0.6 and veh.is_v2x_av:
                        crosswalk_held_vehicles.add(vid)

                # Sweep exact 2D ConflictCellSpec forbidden intervals across earlier scheduled vehicles.
                forbidden_intervals: list[tuple[float, float, bool]] = []
                for earlier in scheduled_at_junc:
                    earlier_corr = topology.corridors[earlier.corridor_id]
                    p_conf = _pair_turn_conflict_prob(
                        topology,
                        jid,
                        veh,
                        corr,
                        earlier,
                        earlier_corr,
                        open_lanes_by_edge=belief.open_lanes_by_edge,
                        belief=belief,
                    )
                    eff_thresh = 0.08 if (earlier.is_emergency and not is_emerg_prio) else theta_risk
                    if p_conf <= eff_thresh:
                        continue
                    iv = _pair_forbidden_stopline_interval(
                        topology=topology,
                        junc=junc,
                        veh_i=veh,
                        corr_i=corr,
                        veh_j=earlier,
                        corr_j=earlier_corr,
                        t_start_j=scheduled_start_s[earlier.veh_id],
                        t_end_j=scheduled_end_s[earlier.veh_id],
                        cfg=cfg,
                        belief=belief,
                        dbn_edge_hw=dbn_pair_hw.get((earlier.veh_id, vid), 0.0),
                    )
                    if iv is not None:
                        forbidden_intervals.append((iv[0], iv[1], earlier.veh_id in emergency_flush_ids))

                t_start = t_earliest
                delayed_by_emergency = False
                if forbidden_intervals:
                    forbidden_intervals.sort(key=lambda item: item[0])
                    for l_forbid, u_forbid, is_emerg_iv in forbidden_intervals:
                        if t_start > l_forbid + 1e-6 and t_start < u_forbid - 1e-6:
                            t_start = u_forbid
                            if is_emerg_iv and not is_emerg_prio:
                                delayed_by_emergency = True

                # Incorporate DBN learned continuous arrival offset as soft guide when weaving is active.
                if (
                    not is_signalized_tls
                    and dbn_snapshot is not None
                    and vid in dbn_snapshot.weaving_arrival_offsets_s
                    and t_start > t_free + 0.05
                ):
                    dbn_off = max(0.0, float(dbn_snapshot.weaving_arrival_offsets_s[vid]))
                    if dbn_off > 0.0:
                        t_start = max(t_start, min(t_start + 0.35, t_free + dbn_off))

                dur = _physical_slot_duration(veh, corr, cfg)
                t_end = t_start + dur
                offset_s = max(0.0, t_start - t_free)
                arrival_time_offsets_s[vid] = offset_s
                if delayed_by_emergency and veh.is_v2x_av:
                    emergency_preempted_vehicles.add(vid)

                mode_allows_entry = (
                    True
                    if (maxsum_result is None or is_emerg_prio)
                    else maxsum_result.modes.get(vid, LongitudinalMode.CRUISE) != LongitudinalMode.YIELD
                )

                if is_signalized_tls:
                    assert junc.tls_id is not None
                    chosen_links = self._select_vehicle_tls_links(
                        veh=veh,
                        corr=corr,
                        opt_map=opt_map,
                        junc=junc,
                        active_green_links=active_green_links,
                        corridor_q_spill=corridor_q_spill,
                        corridor_rem_slots=corridor_rem_slots,
                        topology=topology,
                        enable_spillback_gate=enable_spillback_gate,
                    )
                    tls_ok = not (opt_map.tls_link_indices and not chosen_links)
                    if tls_ok and vid not in crosswalk_held_vehicles:
                        active_green_links.update(chosen_links)
                        if _are_links_live_green(chosen_links, junc.tls_id, belief.tls_states):
                            granted_vehicles.add(vid)
                            if not out_corr.is_exit_fringe and float(veh.free_eta_s) <= 2.0:
                                corridor_rem_slots[out_cid] = max(0, corridor_rem_slots.get(out_cid, 1) - 1)
                            scheduled_start_s[vid] = t_start
                            scheduled_end_s[vid] = t_end
                            scheduled_at_junc.append(veh)
                        else:
                            wait_green_start = max(t_start, cfg.tls_yellow_clearance_s)
                            scheduled_start_s[vid] = wait_green_start
                            scheduled_end_s[vid] = wait_green_start + dur
                            arrival_time_offsets_s[vid] = max(0.0, wait_green_start - t_free)
                    else:
                        if vid in crosswalk_held_vehicles and veh.is_v2x_av:
                            must_hold_stopline.add(vid)
                        if not tls_ok and emergency_flush_ids and not is_emerg_prio and veh.is_v2x_av:
                            emergency_preempted_vehicles.add(vid)
                        scheduled_start_s[vid] = ped_clear_s if vid in crosswalk_held_vehicles else math.inf
                        scheduled_end_s[vid] = (
                            ped_clear_s + dur if vid in crosswalk_held_vehicles else math.inf
                        )
                else:
                    grant_slack = _WEAVING_GRANT_SLACK_S if junc.conflict_cells else _IMMEDIATE_GRANT_SLACK_S
                    d_rem = max(0.0, corr.length_m - float(veh.mean_s_m))
                    can_glide_nonstop = (
                        vid not in crosswalk_held_vehicles
                        and d_rem >= 10.0
                        and (d_rem / max(t_start, 0.5)) >= cfg.min_glide_speed_mps
                    )
                    cell_verified_zero_conflict = bool(junc.conflict_cells) and offset_s <= 0.05
                    if (
                        (mode_allows_entry or cell_verified_zero_conflict)
                        and vid not in crosswalk_held_vehicles
                        and offset_s <= grant_slack
                    ):
                        granted_vehicles.add(vid)
                        if not out_corr.is_exit_fringe and float(veh.free_eta_s) <= 2.0:
                            corridor_rem_slots[out_cid] = max(0, corridor_rem_slots.get(out_cid, 1) - 1)
                        scheduled_start_s[vid] = t_start
                        scheduled_end_s[vid] = t_end
                        scheduled_at_junc.append(veh)
                    elif can_glide_nonstop:
                        # Continuous non-stop Eco-Glide micro-slot weaving!
                        weaving_vehicles.add(vid)
                        scheduled_start_s[vid] = t_start
                        scheduled_end_s[vid] = t_end
                        scheduled_at_junc.append(veh)
                    else:
                        scheduled_start_s[vid] = t_start
                        scheduled_end_s[vid] = t_end
                        scheduled_at_junc.append(veh)
                        if veh.is_v2x_av:
                            must_hold_stopline.add(vid)

            if not is_signalized_tls and junc.tls_id is not None and junc.tls_id not in tls_juncs_by_id:
                # Clear stale hold record if junction was live-toggled to unregulated mode.
                self._tls_holds.pop(junc.tls_id, None)

        # Complete non-conflicting compatible green phases across single & joined regulated TLS controllers.
        now_t = float(belief.sim_time)
        for tls_id, junc_group in tls_juncs_by_id.items():
            primary_junc = junc_group[0]
            group_greens = tls_active_greens_by_id[tls_id]
            self._fill_compatible_greens(
                junc_group=junc_group,
                topology=topology,
                belief=belief,
                approaching=tls_approaching_by_id[tls_id],
                maxsum_result=maxsum_result,
                dbn_snapshot=dbn_snapshot,
                active_green_links=group_greens,
                corridor_q_spill=corridor_q_spill,
                corridor_rem_slots=corridor_rem_slots,
                enable_spillback_gate=enable_spillback_gate,
            )
            final_greens = frozenset(group_greens)
            for sub_junc in junc_group:
                verify_conflict_free_greens(sub_junc, final_greens)
            prev_hold = self._tls_holds.get(tls_id)
            live_green_now = _are_links_live_green(final_greens, tls_id, belief.tls_states)
            if prev_hold is None or not are_tls_links_compatible(
                final_greens,
                prev_hold.green_links,
                primary_junc.tls_link_foe_matrix,
                primary_junc.junction_id,
            ):
                self._tls_holds[tls_id] = _TlsHoldRecord(
                    green_links=final_greens,
                    requested_at=now_t,
                    green_started_at=now_t if live_green_now else None,
                )
            else:
                started_at = prev_hold.green_started_at
                if started_at is None and live_green_now:
                    started_at = now_t
                if (
                    started_at is not None
                    and (now_t - started_at) >= cfg.tls_min_green_hold_s - 1e-9
                    and final_greens != prev_hold.green_links
                ):
                    self._tls_holds[tls_id] = _TlsHoldRecord(
                        green_links=final_greens,
                        requested_at=now_t,
                        green_started_at=now_t if live_green_now else None,
                    )
                else:
                    prev_hold.green_links = final_greens
                    prev_hold.green_started_at = started_at
            tls_desired_greens[tls_id] = final_greens

        return ScheduleResult(
            tls_desired_greens=tls_desired_greens,
            granted_vehicles=frozenset(granted_vehicles),
            must_hold_stopline=frozenset(must_hold_stopline),
            scheduled_start_s=scheduled_start_s,
            scheduled_end_s=scheduled_end_s,
            arrival_time_offsets_s=arrival_time_offsets_s,
            weaving_vehicles=frozenset(weaving_vehicles),
            crosswalk_held_vehicles=frozenset(crosswalk_held_vehicles),
            emergency_preempted_vehicles=frozenset(emergency_preempted_vehicles),
        )

    def _sort_approaching_vehicles(
        self,
        approaching: list[VehicleBelief],
        junc: JunctionSpec,
        topology: RoadTopology,
        belief: SwarmBeliefState,
        lane_leader: Mapping[str, str],
        emergency_flush_ids: set[str],
        is_signalized_tls: bool,
        corridor_q_spill: Mapping[str, float],
        corridor_rem_slots: Mapping[str, int],
        enable_spillback_gate: bool,
        maxsum_result: MaxSumResult | None,
        dbn_snapshot: DBNStateSnapshot | None,
    ) -> list[VehicleBelief]:
        if not approaching:
            return []

        grip_rho = max(0.25, min(1.15, float(belief.grip_mu) / _DRY_GRIP_MU))
        dt_step = max(0.1, float(belief.dt))

        def _is_kinematically_committed(v: VehicleBelief) -> bool:
            if is_signalized_tls or float(v.mean_v_mps) <= 2.8:
                return False
            in_c = topology.corridors[v.corridor_id]
            d_rem_v = max(0.0, in_c.length_m - float(v.mean_s_m))
            if d_rem_v > 24.0:
                return False
            b_commit = max(1.0, 1.15 * float(v.comfort_decel_mps2) * grip_rho)
            stop_dist = (float(v.mean_v_mps) ** 2) / (2.0 * b_commit) + 0.65 * float(v.mean_v_mps) * dt_step
            return stop_dist >= max(0.0, d_rem_v - 1.5)

        def _preempt_tier(v: VehicleBelief) -> int:
            # Emergency vehicles + leaders flushing their lane come first; at unregulated junctions,
            # uncoordinated humans come next, followed by kinematically committed AVs that cannot stop!
            if v.veh_id in emergency_flush_ids:
                return -3
            if not is_signalized_tls and not v.is_v2x_av:
                return -2
            if _is_kinematically_committed(v):
                return -1
            return 0

        if maxsum_result is None:
            def _rank_key(v: VehicleBelief) -> tuple[int, int, float, float, float, str]:
                if is_signalized_tls:
                    return (_preempt_tier(v), 0, float(v.entered_at), float(v.free_eta_s), 0.0, v.veh_id)
                return (_preempt_tier(v), 0, float(v.free_eta_s), float(v.entered_at), 0.0, v.veh_id)
        else:
            is_sig = is_signalized_tls
            theta_spill = self._cfg.spillback_threshold
            movement_own_pressure: dict[tuple[str, int], float] = {}
            movement_queued_count: dict[tuple[str, int], int] = {}
            movement_close_count: dict[tuple[str, int], int] = {}
            movement_links: dict[tuple[str, int], tuple[int, ...]] = {}
            movement_spilled: dict[tuple[str, int], bool] = {}
            veh_map_turn: dict[str, tuple[str, int]] = {}
            for v_item in approaching:
                in_c = topology.corridors[v_item.corridor_id]
                if not in_c.turn_options:
                    continue
                opt_m = max(in_c.turn_options, key=lambda o: (float(v_item.turn_probs[o.turn_idx]), -o.turn_idx))
                m_key = (v_item.corridor_id, opt_m.turn_idx)
                veh_map_turn[v_item.veh_id] = m_key
                movement_links[m_key] = opt_m.tls_link_indices
                out_c = topology.corridors[opt_m.to_corridor]
                q_exp = maxsum_result.expected_out_spillback.get(v_item.veh_id, 0.0)
                is_spilled = (
                    v_item.veh_id not in emergency_flush_ids
                    and enable_spillback_gate
                    and not out_c.is_exit_fringe
                    and (
                        q_exp > theta_spill
                        or corridor_q_spill.get(opt_m.to_corridor, 0.0) > theta_spill
                        or corridor_rem_slots.get(opt_m.to_corridor, 1) <= 0
                    )
                )
                movement_spilled[m_key] = is_spilled
                if is_spilled:
                    continue
                movement_own_pressure.setdefault(m_key, 0.0)

                w_s = min(60.0, max(0.0, float(v_item.wait_time_s)))
                c_s = (
                    max(0.0, float(dbn_snapshot.cascade_score.get(v_item.veh_id, 0.0)))
                    if dbn_snapshot is not None
                    else 0.0
                )
                is_slow_queue = float(v_item.mean_v_mps) < 2.5
                if is_slow_queue or w_s > 1.0:
                    movement_queued_count[m_key] = movement_queued_count.get(m_key, 0) + 1
                if float(v_item.free_eta_s) <= 4.5:
                    movement_close_count[m_key] = movement_close_count.get(m_key, 0) + 1

                if float(v_item.free_eta_s) <= 10.0 or is_slow_queue or v_item.veh_id in emergency_flush_ids:
                    q_bonus = 0.85 if is_slow_queue else 0.0
                    em_bonus = 25.0 if v_item.veh_id in emergency_flush_ids else 0.0
                    movement_own_pressure[m_key] = (
                        movement_own_pressure.get(m_key, 0.0) + q_bonus + 0.12 * w_s + 0.45 * c_s + em_bonus
                    )

            if is_sig and junc.tls_id is not None:
                red_arr = self._tls_red_elapsed_s.get(junc.tls_id)
                prev_hold = self._tls_holds.get(junc.tls_id)
                now_t = float(belief.sim_time)
                for m_key, links_a in movement_links.items():
                    if movement_spilled.get(m_key, False) or not links_a:
                        continue
                    mu_scale = min(2.0, 0.65 + 0.35 * float(len(links_a)))
                    base_mp = movement_own_pressure.get(m_key, 0.0) * mu_scale
                    if red_arr is not None and movement_queued_count.get(m_key, 0) > 0:
                        max_red_s = max(
                            (float(red_arr[idx]) for idx in links_a if 0 <= idx < len(red_arr)),
                            default=0.0,
                        )
                        if max_red_s > 24.0:
                            base_mp += 0.30 * (min(70.0, max_red_s) - 24.0)
                    if (
                        prev_hold is not None
                        and prev_hold.green_started_at is not None
                        and (now_t - prev_hold.green_started_at) < 26.0
                        and movement_close_count.get(m_key, 0) > 0
                        and set(links_a).issubset(prev_hold.green_links)
                    ):
                        base_mp += 1.60 * mu_scale
                    movement_own_pressure[m_key] = base_mp

            coalition_pressure: dict[tuple[str, int], float] = {}
            for m_key, own_p in movement_own_pressure.items():
                total_p = own_p
                links_a = movement_links.get(m_key, ())
                if is_sig and links_a:
                    for other_key, other_p in movement_own_pressure.items():
                        if other_key == m_key or other_p <= 0.0:
                            continue
                        links_b = movement_links.get(other_key, ())
                        if links_b and are_tls_links_compatible(
                            links_b,
                            frozenset(links_a),
                            junc.tls_link_foe_matrix,
                            junc.junction_id,
                        ):
                            weight_b = 0.25 if other_key[0] == m_key[0] else 0.90
                            total_p += weight_b * other_p
                coalition_pressure[m_key] = total_p

            def _rank_key(v: VehicleBelief) -> tuple[int, int, float, float, float, str]:
                vid = v.veh_id
                m_key = veh_map_turn.get(vid)
                is_spilled = movement_spilled.get(m_key, False) if m_key is not None else False
                prec = (
                    float(dbn_snapshot.precedence_scores[vid])
                    if dbn_snapshot is not None and vid in dbn_snapshot.precedence_scores
                    else -float(v.free_eta_s)
                )
                if is_sig:
                    wants_cross = 0 if is_spilled else 1
                    raw_pref = float(maxsum_result.net_crossing_preference.get(vid, 0.0))
                    base_pref = raw_pref if is_spilled else max(-1.5, raw_pref)
                    coal_p = coalition_pressure.get(m_key, 0.0) if m_key is not None else 0.0
                    net_q = base_pref + coal_p
                    return (_preempt_tier(v), -wants_cross, -net_q, -prec, float(v.free_eta_s), vid)

                # Signal-free continuous weaving: anchor scheduling on physical arrival time with bounded
                # DBN 2-hop cascade & wait-time priority bonus (eliminates slow-vehicle priority ping-pong!).
                c_s = (
                    max(0.0, float(dbn_snapshot.cascade_score.get(vid, 0.0)))
                    if dbn_snapshot is not None
                    else 0.0
                )
                w_s = min(60.0, max(0.0, float(v.wait_time_s)))
                base_pref = float(maxsum_result.net_crossing_preference.get(vid, 0.0))
                dbn_weave_adv_s = min(1.35, 0.28 * c_s + 0.06 * w_s + 0.08 * max(0.0, base_pref))
                eff_eta_s = float(v.free_eta_s) - dbn_weave_adv_s
                return (
                    _preempt_tier(v),
                    1 if is_spilled else 0,
                    eff_eta_s,
                    -prec,
                    float(v.entered_at),
                    vid,
                )

        # Enforce physical same-lane FIFO partial order (lane head MUST precede its followers)
        # while sorting across competing lanes/corridors by priority key.
        veh_by_id = {v.veh_id: v for v in approaching}
        same_lane_follower: dict[str, str] = {}
        for follower_id, lead_id in lane_leader.items():
            if follower_id in veh_by_id and lead_id in veh_by_id:
                same_lane_follower[lead_id] = follower_id

        heap: list[tuple[tuple[int, int, float, float, float, str], VehicleBelief]] = []
        for v in approaching:
            if v.veh_id not in lane_leader or lane_leader[v.veh_id] not in veh_by_id:
                heapq.heappush(heap, (_rank_key(v), v))

        ordered: list[VehicleBelief] = []
        while heap:
            _, cur = heapq.heappop(heap)
            ordered.append(cur)
            nxt_id = same_lane_follower.get(cur.veh_id)
            if nxt_id is not None:
                nxt_veh = veh_by_id[nxt_id]
                heapq.heappush(heap, (_rank_key(nxt_veh), nxt_veh))
        return ordered

    def _retained_min_hold_greens(
        self,
        junc: JunctionSpec,
        topology: RoadTopology,
        belief: SwarmBeliefState,
        approaching: list[VehicleBelief],
        emergency_flush_ids: set[str],
        corridor_q_spill: Mapping[str, float],
        corridor_rem_slots: Mapping[str, int],
        sim_time: float,
        enable_spillback_gate: bool,
    ) -> set[int]:
        assert junc.tls_id is not None
        hold = self._tls_holds.get(junc.tls_id)
        if hold is None or not hold.green_links:
            return set()

        # Preempt min-green hold immediately if an emergency vehicle needs conflicting TLS links!
        if emergency_flush_ids:
            emerg_links: set[int] = set()
            for v_em in approaching:
                if v_em.veh_id in emergency_flush_ids and v_em.is_emergency:
                    in_c = topology.corridors[v_em.corridor_id]
                    if in_c.turn_options:
                        opt_em = max(
                            in_c.turn_options,
                            key=lambda o: (float(v_em.turn_probs[o.turn_idx]), -o.turn_idx),
                        )
                        emerg_links.update(opt_em.tls_link_indices)
            if emerg_links and not are_tls_links_compatible(
                emerg_links, hold.green_links, junc.tls_link_foe_matrix, junc.junction_id
            ):
                return set()

        if hold.green_started_at is None and _are_links_live_green(
            hold.green_links, junc.tls_id, belief.tls_states
        ):
            hold.green_started_at = sim_time

        if hold.green_started_at is not None:
            if (sim_time - hold.green_started_at) >= self._cfg.tls_min_green_hold_s - 1e-9:
                return set()
        else:
            max_transition_hold = (
                2.0 * self._cfg.tls_min_green_hold_s + self._cfg.tls_yellow_clearance_s + 1.0
            )
            if (sim_time - hold.requested_at) >= max_transition_hold - 1e-9:
                return set()

        theta_spill = self._cfg.spillback_threshold
        valid_links: set[int] = set()
        for in_cid in junc.incoming_corridors:
            in_corr = topology.corridors[in_cid]
            for opt in in_corr.turn_options:
                out_corr = topology.corridors[opt.to_corridor]
                spilled = (
                    enable_spillback_gate
                    and not out_corr.is_exit_fringe
                    and (
                        corridor_q_spill.get(opt.to_corridor, 0.0) > theta_spill
                        or corridor_rem_slots.get(opt.to_corridor, 1) <= 0
                    )
                )
                if spilled:
                    continue
                if opt.tls_link_indices and set(opt.tls_link_indices).issubset(hold.green_links):
                    if are_tls_links_compatible(
                        opt.tls_link_indices,
                        valid_links,
                        junc.tls_link_foe_matrix,
                        junc.junction_id,
                    ):
                        valid_links.update(opt.tls_link_indices)
        return valid_links

    def _select_vehicle_tls_links(
        self,
        veh: VehicleBelief,
        corr: CorridorSpec,
        opt_map: TurnOption,
        junc: JunctionSpec,
        active_green_links: set[int],
        corridor_q_spill: Mapping[str, float],
        corridor_rem_slots: Mapping[str, int],
        topology: RoadTopology,
        enable_spillback_gate: bool,
    ) -> tuple[int, ...]:
        del veh, corr, corridor_q_spill, corridor_rem_slots, topology, enable_spillback_gate
        if not opt_map.tls_link_indices:
            return ()
        if not are_tls_links_compatible(
            opt_map.tls_link_indices,
            active_green_links,
            junc.tls_link_foe_matrix,
            junc.junction_id,
        ):
            return ()
        return tuple(opt_map.tls_link_indices)

    def _fill_compatible_greens(
        self,
        junc_group: Sequence[JunctionSpec],
        topology: RoadTopology,
        belief: SwarmBeliefState,
        approaching: list[VehicleBelief],
        maxsum_result: MaxSumResult | None,
        dbn_snapshot: DBNStateSnapshot | None,
        active_green_links: set[int],
        corridor_q_spill: Mapping[str, float],
        corridor_rem_slots: Mapping[str, int],
        enable_spillback_gate: bool,
    ) -> None:
        primary_junc = junc_group[0]
        foe_mat = (
            primary_junc.tls_link_foe_matrix
            if len(junc_group) == 1
            else np.logical_or.reduce([j.tls_link_foe_matrix for j in junc_group])
        )
        theta_spill = self._cfg.spillback_threshold
        cw_thresh = self._cfg.crosswalk_conflict_prob_threshold
        turn_pressure: dict[tuple[str, int], float] = {}
        for veh in approaching:
            in_corr = topology.corridors[veh.corridor_id]
            base_p = 1.0 + 0.08 * min(60.0, max(0.0, float(veh.wait_time_s)))
            if veh.is_emergency:
                base_p += 30.0
            if maxsum_result is not None:
                base_p += max(0.0, float(maxsum_result.net_crossing_preference.get(veh.veh_id, 0.0)))
            if dbn_snapshot is not None:
                base_p += 0.5 * max(0.0, float(dbn_snapshot.cascade_score.get(veh.veh_id, 0.0)))
            for opt in in_corr.turn_options:
                prob_t = float(veh.turn_probs[opt.turn_idx])
                if prob_t > 1e-6:
                    key = (veh.corridor_id, opt.turn_idx)
                    turn_pressure[key] = turn_pressure.get(key, 0.0) + base_p * prob_t

        candidates: list[tuple[int, float, float, str, int, tuple[int, ...]]] = []
        seen_in_cids: set[str] = set()

        for sub_junc in junc_group:
            for in_cid in sub_junc.incoming_corridors:
                if in_cid in seen_in_cids:
                    continue
                seen_in_cids.add(in_cid)
                in_corr = topology.corridors[in_cid]
                occ = float(belief.corridors[in_cid].occupancy_ratio) if in_cid in belief.corridors else 0.0
                n_opts = len(in_corr.turn_options)
                for opt in in_corr.turn_options:
                    if not opt.tls_link_indices:
                        continue
                    out_corr = topology.corridors[opt.to_corridor]
                    if not out_corr.is_exit_fringe:
                        if enable_spillback_gate and corridor_q_spill.get(opt.to_corridor, 0.0) > theta_spill:
                            continue
                        if corridor_rem_slots.get(opt.to_corridor, 1) <= 0:
                            continue
                    # Avoid padding idle turns across actively occupied pedestrian crosswalks.
                    if belief.crosswalks and turn_pressure.get((in_cid, opt.turn_idx), 0.0) < 1e-6:
                        cw_busy = any(
                            cw_spec.crosswalk_id in belief.crosswalks
                            and max(
                                float(belief.crosswalks[cw_spec.crosswalk_id].occupancy_prob),
                                float(belief.crosswalks[cw_spec.crosswalk_id].jaywalk_prob),
                            )
                            >= cw_thresh
                            for cw_spec in topology.conflicting_crosswalks(sub_junc.junction_id, (in_cid, opt.turn_idx))
                        )
                        if cw_busy:
                            continue
                    is_prot_left = 1 if (n_opts >= 3 and float(opt.angle_rad) > 0.45) else 0
                    mu_links = min(2.0, 0.65 + 0.35 * float(len(opt.tls_link_indices)))
                    pressure = (turn_pressure.get((in_cid, opt.turn_idx), 0.0) + 0.5 * occ) * mu_links
                    candidates.append(
                        (is_prot_left, -pressure, abs(float(opt.angle_rad)), in_cid, opt.turn_idx, opt.tls_link_indices)
                    )

        candidates.sort()
        for _, _, _, _, _, link_tuple in candidates:
            if are_tls_links_compatible(
                link_tuple,
                active_green_links,
                foe_mat,
                primary_junc.junction_id,
            ):
                active_green_links.update(link_tuple)


__all__ = [
    "PriorityDAGScheduler",
    "ScheduleResult",
    "are_tls_links_compatible",
    "verify_conflict_free_greens",
]
