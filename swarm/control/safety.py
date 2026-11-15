"""Non-cheating 2D Conflict-Spline Control Barrier Function (CBF) & observable kinematic safety shield.

Enforces longitudinal car-following safety, 2D swept-polygon conflict-cell mutual exclusion,
wet-weather surface friction scaling (``belief.grip_mu``), sharp-turn lateral acceleration caps,
strict pedestrian crosswalk & jaywalker yielding, emergency vehicle preemption, and anti-creep
deadzones using STRICTLY observable :class:`~swarm.contracts.SwarmBeliefState` and static
:class:`~swarm.contracts.RoadTopology` contracts (Boundary Lock C).

Uncoordinated human-driven vehicles (``not veh.is_v2x_av``) are NEVER actuated via ``setSpeed``;
instead, autonomous vehicles conservatively inflate human conflict-cell occupancy and shield
their own trajectories around human drivers.
"""

from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet
from dataclasses import dataclass
import math

from ..config import ControlConfig
from ..contracts import (
    CorridorSpec,
    JunctionSpec,
    RoadTopology,
    SwarmBeliefState,
    VehicleBelief,
)
from ..logging_utils import (
    NumericalInvariantError,
    TopologyIntegrityError,
    require_finite,
    require_probability_range,
    require_psd_covariance,
)
from .maxsum import is_junction_regulated_tls
from .scheduler import ScheduleResult, _pair_turn_conflict_prob

_DRY_GRIP_MU: float = 0.85
_GRAVITY_MPS2: float = 9.81
_Z95_ONE_SIDED: float = 1.645
_CBF_INTERACTION_HORIZON_S: float = 9.0


@dataclass(frozen=True)
class SafetyFilterResult:
    """Post-safety speed targets, realized acceleration commands, and CBF/regime intervention counters."""

    target_speeds: dict[str, float]
    post_safety_accels: dict[str, float]
    safety_clamp_count: int
    zero_speed_deadzone_count: int
    cbf_clamp_count: int = 0
    pedestrian_yield_count: int = 0
    emergency_preempt_count: int = 0
    shield_active_vehicles: frozenset[str] = frozenset()


class ObservableSafetyFilter:
    """Observable IDM + 2D Conflict-Spline CBF + crosswalk/weather kinematic safety shield."""

    def __init__(self, control_config: ControlConfig) -> None:
        self._cfg = control_config

    @property
    def config(self) -> ControlConfig:
        """Return the immutable :class:`ControlConfig` governing this safety filter."""
        return self._cfg

    def apply(
        self,
        belief: SwarmBeliefState,
        topology: RoadTopology,
        desired_speeds: Mapping[str, float],
        must_hold_stopline: AbstractSet[str] = frozenset(),
        *,
        schedule: ScheduleResult | None = None,
    ) -> SafetyFilterResult:
        """Filter ``desired_speeds`` into physically safe speeds and post-safety accelerations."""
        require_finite(belief.sim_time, "SwarmBeliefState.sim_time")
        require_finite(belief.dt, "SwarmBeliefState.dt")
        require_finite(belief.grip_mu, "SwarmBeliefState.grip_mu")
        dt = float(belief.dt)
        if dt <= 0.0:
            raise NumericalInvariantError(
                f"SwarmBeliefState.dt must be positive, got {dt}.",
                context={"dt": dt, "sim_time": belief.sim_time},
            )
        mu = float(belief.grip_mu)
        if mu <= 0.0:
            raise NumericalInvariantError(
                f"SwarmBeliefState.grip_mu must be positive, got {mu}.",
                context={"grip_mu": mu, "sim_time": belief.sim_time},
            )
        rho = max(0.18, min(1.15, mu / _DRY_GRIP_MU))

        cfg = self._cfg
        s_0 = cfg.idm_min_gap_m
        beta_unc = cfg.uncertainty_safety_beta
        v_dead = cfg.zero_speed_deadzone_mps
        t_hw_eff = cfg.idm_time_headway_s / max(0.55, math.sqrt(min(1.0, rho)))

        # Index corridor-lane queues and junction-approaching vehicles from filtered beliefs.
        lane_queues: dict[tuple[str, int], list[VehicleBelief]] = {}
        by_target_junc: dict[str, list[VehicleBelief]] = {jid: [] for jid in topology.junctions}
        for veh in belief.vehicles.values():
            corr_v = topology.corridors.get(veh.corridor_id)
            if corr_v is None:
                raise TopologyIntegrityError(
                    f"Vehicle {veh.veh_id!r} references unknown corridor {veh.corridor_id!r}.",
                    context={"veh_id": veh.veh_id, "corridor_id": veh.corridor_id},
                )
            if veh.in_junction_id is None:
                lane_queues.setdefault((veh.corridor_id, veh.lane_index), []).append(veh)
                if not corr_v.is_exit_fringe and float(veh.free_eta_s) <= _CBF_INTERACTION_HORIZON_S:
                    by_target_junc[corr_v.to_junction].append(veh)
            else:
                if veh.in_junction_id not in by_target_junc:
                    raise TopologyIntegrityError(
                        f"Vehicle {veh.veh_id!r} references unknown in_junction_id {veh.in_junction_id!r}.",
                        context={"veh_id": veh.veh_id, "in_junction_id": veh.in_junction_id},
                    )
                by_target_junc[veh.in_junction_id].append(veh)

        belief_leaders: dict[str, VehicleBelief] = {}
        for queue in lane_queues.values():
            if len(queue) > 1:
                ordered = sorted(queue, key=lambda item: (item.mean_s_m, item.veh_id))
                for idx in range(len(ordered) - 1):
                    belief_leaders[ordered[idx].veh_id] = ordered[idx + 1]

        target_speeds: dict[str, float] = {}
        post_safety_accels: dict[str, float] = {}
        shield_active: set[str] = set()
        clamp_count = 0
        deadzone_count = 0
        cbf_clamp_count = 0
        ped_yield_count = 0
        emerg_preempt_count = 0

        for veh_id in sorted(belief.vehicles):
            veh = belief.vehicles[veh_id]
            corr = topology.corridors[veh.corridor_id]

            require_finite(veh.mean_s_m, f"VehicleBelief[{veh_id}].mean_s_m")
            require_finite(veh.mean_v_mps, f"VehicleBelief[{veh_id}].mean_v_mps")
            require_finite(veh.length_m, f"VehicleBelief[{veh_id}].length_m")
            require_finite(veh.width_m, f"VehicleBelief[{veh_id}].width_m")
            require_psd_covariance(veh.cov_2x2, f"VehicleBelief[{veh_id}].cov_2x2")

            v_max = corr.speed_limit_mps
            v_ego = min(v_max, max(0.0, float(veh.mean_v_mps)))
            ego_pos_var = max(0.0, float(veh.cov_2x2[0, 0]))
            ego_pos_std = math.sqrt(ego_pos_var)

            if not veh.is_v2x_av:
                # Uncoordinated human vehicle: never actuated via setSpeed; propagate passive kinematics.
                require_finite(veh.accel_est_mps2, f"VehicleBelief[{veh_id}].accel_est_mps2")
                b_max_h = min(rho * float(veh.max_decel_mps2), 0.88 * mu * _GRAVITY_MPS2)
                a_max_h = float(veh.max_accel_mps2) * min(1.0, 0.35 + 0.65 * rho)
                target_speeds[veh_id] = v_ego
                post_safety_accels[veh_id] = max(-b_max_h, min(a_max_h, float(veh.accel_est_mps2)))
                continue

            base_a_max = (
                max(cfg.comfort_accel_mps2, float(veh.max_accel_mps2))
                if veh.is_emergency
                else min(cfg.comfort_accel_mps2, float(veh.max_accel_mps2))
            )
            a_comf = base_a_max * min(1.0, 0.35 + 0.65 * rho)
            b_comf = min(cfg.comfort_decel_mps2, float(veh.comfort_decel_mps2)) * min(
                1.0, 0.25 + 0.75 * rho
            )
            b_max = min(
                rho * min(cfg.max_decel_mps2, float(veh.max_decel_mps2)),
                0.88 * mu * _GRAVITY_MPS2,
            )
            two_sqrt_ab = 2.0 * math.sqrt(max(1e-4, a_comf * b_comf))

            raw_desired = desired_speeds.get(veh_id, v_max)
            require_finite(raw_desired, f"desired_speeds[{veh_id}]")
            v_des = min(v_max, max(0.0, float(raw_desired)))

            a_req = min(a_comf, max(-b_max, (v_des - v_ego) / dt))
            v_safety_cap = v_max
            shield_triggered = False
            cbf_triggered = False
            ped_triggered = False
            emerg_triggered = (
                schedule is not None and veh_id in schedule.emergency_preempted_vehicles
            )

            # 1. Observable front-leader uncertainty-inflated IDM + kinematic gap constraint.
            obs_gap_m, obs_lead_v, lead_pos_var = self._resolve_observable_leader(
                veh=veh,
                belief=belief,
                belief_leaders=belief_leaders,
                ego_pos_var=ego_pos_var,
            )
            if obs_gap_m is not None and obs_lead_v is not None:
                raw_u_margin = beta_unc * math.sqrt(max(0.0, ego_pos_var + lead_pos_var))
                u_margin = min(1.0, v_ego / 4.0) * raw_u_margin
                delta_v = v_ego - obs_lead_v
                s_star = s_0 + u_margin + max(
                    0.0,
                    0.85 * v_ego * t_hw_eff + (v_ego * delta_v) / two_sqrt_ab,
                )
                net_clearance = max(0.0, obs_gap_m - s_0 - u_margin)
                is_held_queue = veh_id in must_hold_stopline
                already_stopped_in_queue = (
                    is_held_queue and v_ego <= 0.75 and obs_lead_v <= 0.75 and obs_gap_m <= s_0 + 3.50
                )
                arriving_at_stopped_leader = obs_lead_v <= 0.25 and obs_gap_m <= s_0 + 0.55
                if already_stopped_in_queue or arriving_at_stopped_leader:
                    v_lead_cap = 0.0
                else:
                    v_kin_lead = math.sqrt(obs_lead_v * obs_lead_v + 2.0 * b_comf * net_clearance)
                    if obs_gap_m < s_star and delta_v > 0.0:
                        eff_gap_denom = max(0.25, obs_gap_m)
                        if v_des <= v_dead:
                            a_free = -b_comf
                        else:
                            v_ref = max(v_max, v_des, v_dead)
                            a_free = a_comf * (1.0 - (v_ego / v_ref) ** 4)
                        a_idm = a_free - a_comf * ((s_star / eff_gap_denom) ** 2)
                        v_idm_cap = max(0.0, v_ego + a_idm * dt)
                        v_lead_cap = min(v_kin_lead, v_idm_cap)
                    else:
                        v_lead_cap = v_kin_lead
                v_safety_cap = min(v_safety_cap, v_lead_cap)

            # 2. Observable stop-line hold envelope for ungranted / backpressure-held approaches.
            if veh_id in must_hold_stopline and veh.in_junction_id is None:
                raw_dist_to_line = corr.length_m - float(veh.mean_s_m)
                d_stop = max(0.0, raw_dist_to_line - 0.6 - beta_unc * ego_pos_std)
                if d_stop <= 1.25 or (v_ego <= 0.85 and raw_dist_to_line <= 5.5):
                    v_stop_max = 0.0
                else:
                    is_unreg_stop = not corr.is_exit_fringe and not is_junction_regulated_tls(
                        topology.junctions[corr.to_junction], belief
                    )
                    d_stop_eff = max(0.0, d_stop - (0.55 * v_ego * dt if is_unreg_stop else 0.0))
                    b_stop_eff = min(b_max, 1.25 * b_comf) if is_unreg_stop else b_comf
                    v_stop_max = 0.0 if d_stop_eff <= 0.85 else math.sqrt(2.0 * b_stop_eff * d_stop_eff)
                v_safety_cap = min(v_safety_cap, v_stop_max)

            # 3. Surface-friction & vehicle-class lateral turn speed limit:
            #    v_turn <= sqrt(min(a_lat_max * (mu / 0.85), 0.60 * mu * g) * R_turn)
            if not corr.is_exit_fringe and corr.turn_options and veh.in_junction_id is None:
                opt_dom = max(
                    corr.turn_options,
                    key=lambda o: (float(veh.turn_probs[o.turn_idx]), -o.turn_idx),
                )
                if abs(float(opt_dom.angle_rad)) > 0.25 and float(veh.turn_probs[opt_dom.turn_idx]) >= 0.45:
                    a_lat_eff = min(float(veh.max_lat_accel_mps2) * rho, 0.60 * mu * _GRAVITY_MPS2)
                    v_turn_lim = math.sqrt(max(2.25, a_lat_eff * max(4.0, float(opt_dom.turn_radius_m))))
                    d_turn = max(0.0, corr.length_m - float(veh.mean_s_m) - beta_unc * ego_pos_std)
                    v_turn_cap = math.sqrt(v_turn_lim * v_turn_lim + 2.0 * b_comf * d_turn)
                    on_pocket_edge = len(corr.edges) <= 1 or veh.edge_id == corr.edges[-1]
                    if on_pocket_edge and v_turn_cap < v_max - 0.15 and d_turn <= 22.0:
                        shield_triggered = True
                    if on_pocket_edge or d_turn <= 18.0:
                        v_safety_cap = min(v_safety_cap, v_turn_cap)

            # 4. Observable pedestrian crosswalk & mid-block/exit jaywalker yielding shield.
            if belief.crosswalks:
                v_ped_cap, ped_hit = self._compute_pedestrian_speed_cap(
                    veh=veh,
                    corr=corr,
                    topology=topology,
                    belief=belief,
                    b_comf=b_comf,
                    ego_pos_std=ego_pos_std,
                )
                if ped_hit:
                    ped_triggered = True
                    shield_triggered = True
                    v_safety_cap = min(v_safety_cap, v_ped_cap)

            # 5. 2D Conflict-Spline Control Barrier Function (CBF) Shield (unregulated weaving,
            #    uncontrolled human drivers, in-junction foes, & emergency preemption).
            if (
                veh.in_junction_id is None
                and not corr.is_exit_fringe
                and float(veh.free_eta_s) <= _CBF_INTERACTION_HORIZON_S
            ):
                to_junc = topology.junctions[corr.to_junction]
                peers = by_target_junc.get(to_junc.junction_id, [])
                if peers and (
                    not is_junction_regulated_tls(to_junc, belief)
                    or any(
                        p.veh_id != veh_id and (p.is_emergency or p.in_junction_id == to_junc.junction_id)
                        for p in peers
                    )
                ):
                    v_cbf_cap, cbf_hit, em_hit = self._compute_2d_conflict_cbf_cap(
                        veh=veh,
                        corr=corr,
                        junc=to_junc,
                        peers=peers,
                        topology=topology,
                        belief=belief,
                        schedule=schedule,
                        v_ego=v_ego,
                        v_des=v_des,
                        a_comf=a_comf,
                        b_comf=b_comf,
                        b_max=b_max,
                        dt=dt,
                        ego_pos_var=ego_pos_var,
                        ego_pos_std=ego_pos_std,
                        rho=rho,
                    )
                    if cbf_hit:
                        cbf_triggered = True
                        shield_triggered = True
                        v_safety_cap = min(v_safety_cap, v_cbf_cap)
                    if em_hit:
                        emerg_triggered = True
                        shield_triggered = True

            v_req_next = min(v_max, max(0.0, v_ego + a_req * dt))
            has_safety_clamp = v_safety_cap < v_des - 1e-9
            if has_safety_clamp:
                v_next_raw = min(v_des, max(0.0, max(v_ego - b_max * dt, v_safety_cap)))
            else:
                v_next_raw = v_des

            # 6. Zero-speed deadzone (v < 0.15 m/s => 0) eliminating clipped-Kalman queue creep.
            if v_next_raw < v_dead:
                if v_next_raw > 1e-9 or (1e-3 < v_ego < v_dead and v_des > 0.0):
                    deadzone_count += 1
                v_safe = 0.0
                a_post = max(-b_max, min(0.0, -v_ego / dt))
            else:
                v_safe = v_next_raw
                a_post = min(a_comf, max(-b_max, (v_safe - v_ego) / dt))

            if has_safety_clamp and v_req_next - v_safe > 0.05:
                clamp_count += 1
            if cbf_triggered and v_safe < v_des - 0.02:
                cbf_clamp_count += 1
            if ped_triggered and (v_safe < v_des - 0.02 or v_safe <= v_dead):
                ped_yield_count += 1
            if emerg_triggered and (v_safe < v_max - 0.10 or veh_id in must_hold_stopline):
                emerg_preempt_count += 1
            if shield_triggered and v_safe < v_max - 0.05:
                shield_active.add(veh_id)

            require_finite(v_safe, f"SafetyFilterResult.target_speeds[{veh_id}]")
            require_finite(a_post, f"SafetyFilterResult.post_safety_accels[{veh_id}]")
            target_speeds[veh_id] = v_safe
            post_safety_accels[veh_id] = a_post

        return SafetyFilterResult(
            target_speeds=target_speeds,
            post_safety_accels=post_safety_accels,
            safety_clamp_count=clamp_count,
            zero_speed_deadzone_count=deadzone_count,
            cbf_clamp_count=cbf_clamp_count,
            pedestrian_yield_count=ped_yield_count,
            emergency_preempt_count=emerg_preempt_count,
            shield_active_vehicles=frozenset(shield_active),
        )

    def _compute_pedestrian_speed_cap(
        self,
        veh: VehicleBelief,
        corr: CorridorSpec,
        topology: RoadTopology,
        belief: SwarmBeliefState,
        b_comf: float,
        ego_pos_std: float,
    ) -> tuple[float, bool]:
        """Compute smooth braking barrier upstream of occupied crosswalks and jaywalkers."""
        cfg = self._cfg
        thresh = cfg.crosswalk_conflict_prob_threshold
        margin_m = cfg.crosswalk_yield_margin_m
        beta_unc = cfg.uncertainty_safety_beta
        v_cap = corr.speed_limit_mps
        triggered = False
        checked_ids: set[str] = set()

        # In-junction AV emergency shield strictly for near-exit outgoing-edge jaywalkers (corridor_pos_m <= 16m).
        if veh.in_junction_id is not None:
            jid_in = veh.in_junction_id
            junc_in = topology.junctions.get(jid_in)
            likely_out: set[str] = set()
            if junc_in is not None and corr.corridor_id in junc_in.incoming_corridors:
                for opt in corr.turn_options:
                    if float(veh.turn_probs[opt.turn_idx]) >= 0.10:
                        likely_out.add(opt.to_corridor)
            else:
                likely_out.add(corr.corridor_id)

            for cw_id, cw_bel in belief.crosswalks.items():
                require_probability_range(cw_bel.occupancy_prob, f"CrosswalkBelief[{cw_id}].occupancy_prob")
                require_probability_range(cw_bel.jaywalk_prob, f"CrosswalkBelief[{cw_id}].jaywalk_prob")
                require_finite(cw_bel.expected_ped_count, f"CrosswalkBelief[{cw_id}].expected_ped_count")
                if (
                    max(float(cw_bel.occupancy_prob), float(cw_bel.jaywalk_prob)) < thresh
                    and float(cw_bel.expected_ped_count) < 0.25
                ):
                    continue
                if bool(cw_bel.edge_id) and cw_bel.corridor_pos_m is not None:
                    out_cid = topology.edge_to_corridor.get(cw_bel.edge_id)
                    if out_cid in likely_out:
                        s_exit = float(topology.edge_offset_in_corridor.get(cw_bel.edge_id, 0.0)) + float(
                            cw_bel.corridor_pos_m
                        )
                        if s_exit <= 16.0:
                            return 0.0, True
            return v_cap, False

        # A. Mid-block / corridor jaywalker or approach crosswalk on veh's current corridor.
        for cw_id, cw_bel in belief.crosswalks.items():
            if not cw_bel.edge_id or cw_bel.edge_id not in corr.edges:
                continue
            require_probability_range(cw_bel.occupancy_prob, f"CrosswalkBelief[{cw_id}].occupancy_prob")
            require_probability_range(cw_bel.jaywalk_prob, f"CrosswalkBelief[{cw_id}].jaywalk_prob")
            require_finite(cw_bel.expected_ped_count, f"CrosswalkBelief[{cw_id}].expected_ped_count")
            occ_p = float(cw_bel.occupancy_prob)
            jw_p = float(cw_bel.jaywalk_prob)
            ped_cnt = float(cw_bel.expected_ped_count)
            if max(occ_p, jw_p) < thresh and ped_cnt < 0.25:
                continue

            s_cw = float(cw_bel.corridor_pos_m) if cw_bel.corridor_pos_m is not None else corr.length_m
            if s_cw < float(veh.mean_s_m) - 1.5:
                continue
            checked_ids.add(cw_id)
            d_ped = max(
                0.0,
                s_cw - float(veh.mean_s_m) - 0.5 * float(veh.length_m) - margin_m - beta_unc * ego_pos_std,
            )
            v_cw = 0.0 if d_ped <= 1.25 else math.sqrt(2.0 * b_comf * d_ped)
            if v_cw < corr.speed_limit_mps - 0.05:
                triggered = True
                v_cap = min(v_cap, v_cw)

        # B. Junction crosswalks conflicting with veh's turn distribution.
        if not corr.is_exit_fringe:
            jid = corr.to_junction
            d_stopline = max(0.0, corr.length_m - float(veh.mean_s_m))
            for opt in corr.turn_options:
                if float(veh.turn_probs[opt.turn_idx]) < 0.08:
                    continue
                for cw_spec in topology.conflicting_crosswalks(jid, (corr.corridor_id, opt.turn_idx)):
                    if cw_spec.crosswalk_id in checked_ids:
                        continue
                    cw_bel = belief.crosswalks.get(cw_spec.crosswalk_id)
                    if cw_bel is None:
                        continue
                    checked_ids.add(cw_spec.crosswalk_id)
                    occ_p = float(cw_bel.occupancy_prob)
                    jw_p = float(cw_bel.jaywalk_prob)
                    ped_cnt = float(cw_bel.expected_ped_count)
                    if max(occ_p, jw_p) < thresh and ped_cnt < 0.25:
                        continue
                    d_ped = max(
                        0.0,
                        d_stopline - max(0.8, 0.5 * margin_m) - beta_unc * ego_pos_std,
                    )
                    clear_eta = max(0.0, float(cw_bel.estimated_clear_eta_s))
                    if clear_eta > 0.0 and d_ped > 18.0 and (d_ped / (clear_eta + 1.5)) >= cfg.min_glide_speed_mps:
                        v_cw = min(corr.speed_limit_mps, d_ped / (clear_eta + 1.5))
                    else:
                        v_cw = 0.0 if d_ped <= 1.25 else math.sqrt(2.0 * b_comf * d_ped)
                    if v_cw < corr.speed_limit_mps - 0.05:
                        triggered = True
                        v_cap = min(v_cap, v_cw)

            # Unmapped dynamic junction jaywalk & near-exit outgoing-corridor jaywalk observations.
            likely_out_corrs = {
                opt.to_corridor
                for opt in corr.turn_options
                if float(veh.turn_probs[opt.turn_idx]) >= 0.10
            }
            for cw_id, cw_bel in belief.crosswalks.items():
                if cw_id in checked_ids:
                    continue
                is_unmapped_junc = cw_bel.junction_id == jid and (
                    cw_id not in topology.crosswalks
                    or not topology.crosswalks[cw_id].conflicting_turns
                    or topology.crosswalks[cw_id].edge_id in corr.edges
                    or topology.edge_to_corridor.get(topology.crosswalks[cw_id].edge_id) in likely_out_corrs
                )
                is_near_exit_jw = False
                if bool(cw_bel.edge_id) and cw_bel.corridor_pos_m is not None:
                    out_cid = topology.edge_to_corridor.get(cw_bel.edge_id)
                    if out_cid in likely_out_corrs:
                        s_exit = float(topology.edge_offset_in_corridor.get(cw_bel.edge_id, 0.0)) + float(
                            cw_bel.corridor_pos_m
                        )
                        if s_exit <= 22.0:
                            is_near_exit_jw = True
                if not is_unmapped_junc and not is_near_exit_jw:
                    continue
                occ_p = float(cw_bel.occupancy_prob)
                jw_p = float(cw_bel.jaywalk_prob)
                ped_cnt = float(cw_bel.expected_ped_count)
                if max(occ_p, jw_p) < thresh and ped_cnt < 0.25:
                    continue
                d_ped = max(0.0, d_stopline - max(0.8, 0.5 * margin_m) - beta_unc * ego_pos_std)
                v_cw = 0.0 if d_ped <= 1.25 else math.sqrt(2.0 * b_comf * d_ped)
                if v_cw < corr.speed_limit_mps - 0.05:
                    triggered = True
                    v_cap = min(v_cap, v_cw)

        return v_cap, triggered

    def _compute_2d_conflict_cbf_cap(
        self,
        *,
        veh: VehicleBelief,
        corr: CorridorSpec,
        junc: JunctionSpec,
        peers: list[VehicleBelief],
        topology: RoadTopology,
        belief: SwarmBeliefState,
        schedule: ScheduleResult | None,
        v_ego: float,
        v_des: float,
        a_comf: float,
        b_comf: float,
        b_max: float,
        dt: float,
        ego_pos_var: float,
        ego_pos_std: float,
        rho: float,
    ) -> tuple[float, bool, bool]:
        """Apply Zeroing Control Barrier Function (CBF) over 2D swept-polygon conflict cells."""
        cfg = self._cfg
        jid = junc.junction_id
        is_reg_tls = is_junction_regulated_tls(junc, belief)
        beta_unc = cfg.uncertainty_safety_beta
        alpha_cbf = cfg.cbf_alpha
        m_cbf = cfg.cbf_conflict_margin_m
        d_stopline = max(0.0, corr.length_m - float(veh.mean_s_m))
        grip_hw_scale = 1.0 / math.sqrt(min(1.0, rho))

        v_cbf_min = corr.speed_limit_mps
        cbf_hit = False
        emerg_hit = False

        ego_sched_t = (
            schedule.scheduled_start_s.get(veh.veh_id, float(veh.free_eta_s))
            if schedule is not None
            else float(veh.free_eta_s)
        )

        for other in peers:
            if other.veh_id == veh.veh_id:
                continue
            if (
                other.in_junction_id is None
                and other.corridor_id == veh.corridor_id
                and other.lane_index == veh.lane_index
            ):
                continue

            # At regulated signalized junctions, only shield against emergency preemption or active clearing foes.
            if is_reg_tls and not other.is_emergency and other.in_junction_id != jid:
                continue

            other_corr = topology.corridors[other.corridor_id]
            p_conf = _pair_turn_conflict_prob(
                topology,
                jid,
                veh,
                corr,
                other,
                other_corr,
                open_lanes_by_edge=belief.open_lanes_by_edge,
                belief=belief,
            )
            eff_thresh = 0.08 if (other.is_emergency and not veh.is_emergency) else cfg.conflict_risk_threshold
            if p_conf <= eff_thresh:
                continue

            # Determine right-of-way precedence for the shared 2D conflict cell.
            oth_in_junc = other.in_junction_id == jid
            oth_is_emerg = other.is_emergency and not veh.is_emergency
            oth_is_human = not other.is_v2x_av
            oth_sched_t = (
                schedule.scheduled_start_s.get(other.veh_id, float(other.free_eta_s))
                if (schedule is not None and other.is_v2x_av)
                else float(other.free_eta_s)
            )

            other_has_priority = (
                oth_in_junc
                or oth_is_emerg
                or oth_is_human
                or (
                    schedule is not None
                    and (
                        oth_sched_t < ego_sched_t - 1e-6
                        or (
                            abs(oth_sched_t - ego_sched_t) <= 1e-6
                            and (float(other.free_eta_s), other.veh_id) < (float(veh.free_eta_s), veh.veh_id)
                        )
                    )
                )
                or (
                    schedule is None
                    and (float(other.free_eta_s), other.veh_id) < (float(veh.free_eta_s), veh.veh_id)
                )
            )
            if not other_has_priority:
                continue

            # Resolve exact 2D ConflictCellSpec arc-lengths along internal junction splines.
            s_ego_in, s_ego_out, s_oth_in, s_oth_out, d_lat = self._resolve_pair_cell_geometry(
                topology=topology,
                junc=junc,
                veh_ego=veh,
                corr_ego=corr,
                veh_oth=other,
                corr_oth=other_corr,
                belief=belief,
            )

            require_psd_covariance(other.cov_2x2, f"VehicleBelief[{other.veh_id}].cov_2x2")
            oth_pos_var = max(0.0, float(other.cov_2x2[0, 0]))
            joint_u_m = beta_unc * math.sqrt(ego_pos_var + oth_pos_var) + (0.85 if oth_is_human else 0.0)

            if oth_in_junc:
                v_oth = max(3.0, float(other.mean_v_mps))
                t_oth_in = 0.0
                t_oth_out = (
                    (max(4.0, s_oth_out) + 0.5 * float(other.length_m) + d_lat + m_cbf) / v_oth
                    + 0.5 * max(0.0, float(other.eta_std_s))
                )
            else:
                v_oth = max(
                    3.5,
                    float(other.mean_v_mps)
                    if float(other.mean_v_mps) > 2.5
                    else 0.72 * other_corr.speed_limit_mps,
                )
                t_oth_base = max(0.0, oth_sched_t if math.isfinite(oth_sched_t) else float(other.free_eta_s))
                oth_eta_unc = _Z95_ONE_SIDED * max(0.32 if oth_is_human else 0.0, float(other.eta_std_s))
                t_oth_in = max(
                    0.0,
                    t_oth_base
                    + max(0.0, (s_oth_in - 0.5 * float(other.length_m) - d_lat) / v_oth)
                    - 0.5 * oth_eta_unc,
                )
                t_oth_out = (
                    t_oth_base
                    + (s_oth_out + 0.5 * float(other.length_m) + d_lat + m_cbf) / v_oth
                    + oth_eta_unc
                )

            # Check whether ego can safely clear the 2D conflict cell BEFORE other enters it!
            if not oth_in_junc and not oth_is_emerg:
                v_proj = max(3.5, min(max(v_des, cfg.min_glide_speed_mps), max(v_ego, 0.78 * corr.speed_limit_mps)))
                t_ego_clear = (
                    (d_stopline + s_ego_out + 0.5 * float(veh.length_m) + d_lat + m_cbf + joint_u_m) / v_proj
                    + 0.65 * _Z95_ONE_SIDED * max(0.0, float(veh.eta_std_s))
                )
                req_pre_gap = cfg.weaving_min_headway_s * (0.95 if oth_is_human else 0.80) * grip_hw_scale
                if (
                    t_ego_clear + req_pre_gap <= t_oth_in
                    and (schedule is None or oth_is_human or ego_sched_t <= oth_sched_t)
                ):
                    continue

            post_hw = cfg.weaving_min_headway_s * (0.65 if oth_is_emerg else 0.30) * grip_hw_scale
            t_req_entry = t_oth_out + post_hw
            cell_entry_offset = max(0.0, s_ego_in - 0.5 * float(veh.length_m) - d_lat)
            d_cell_entry = d_stopline + cell_entry_offset
            d_cell_guard = max(
                0.0,
                d_cell_entry - m_cbf - joint_u_m,
            )
            d_hold_stopline = max(0.0, d_stopline - 0.6 - beta_unc * ego_pos_std)

            if not oth_in_junc and v_ego <= 0.6 and d_cell_guard > 4.0:
                a_eff = max(0.35, a_comf)
                v_cap_reach = max(v_des, 1.0)
                d_acc = max(0.0, (v_cap_reach * v_cap_reach - v_ego * v_ego) / (2.0 * a_eff))
                if d_cell_guard <= d_acc:
                    t_ego_reach = (-v_ego + math.sqrt(max(0.0, v_ego * v_ego + 2.0 * a_eff * d_cell_guard))) / a_eff
                else:
                    t_ego_reach = (v_cap_reach - v_ego) / a_eff + (d_cell_guard - d_acc) / v_cap_reach
            else:
                t_ego_reach = d_cell_guard / max(v_des, 0.35)

            if t_req_entry <= 0.05 or (t_ego_reach >= t_req_entry and d_cell_guard > 1.5):
                continue

            # Zeroing Control Barrier Function (ZCBF): dh/dt + alpha_cbf * h >= 0
            v_pace = d_cell_guard / max(t_req_entry, 0.35)
            if v_pace >= cfg.min_glide_speed_mps and d_hold_stopline > 8.0:
                h_val = d_cell_guard - (v_ego * v_ego) / max(0.5, 2.0 * b_max)
                a_cbf = b_max * ((alpha_cbf * h_val) / max(v_ego, 0.5) - 1.0)
                v_zcbf = max(0.0, v_ego + a_cbf * dt)
                v_pair_cap = min(v_pace, max(v_zcbf, cfg.min_glide_speed_mps) if h_val >= 0.0 else v_zcbf)
            else:
                # Cannot sustain minimum glide speed before cell entry -> hold safely behind stopline!
                d_eff = max(0.0, min(d_cell_guard, d_hold_stopline) - 0.55 * v_ego * dt)
                if d_eff <= 1.25:
                    v_pair_cap = 0.0
                else:
                    h_val = d_eff - (v_ego * v_ego) / max(0.5, 2.0 * b_max)
                    a_cbf = b_max * ((alpha_cbf * h_val) / max(v_ego, 0.5) - 1.0)
                    v_zcbf = max(0.0, v_ego + a_cbf * dt)
                    v_comf_hold = math.sqrt(2.0 * min(b_max, 1.25 * b_comf) * d_eff)
                    v_pair_cap = min(v_pace, v_comf_hold, v_zcbf if h_val < 1.5 else corr.speed_limit_mps)

            if v_pair_cap < v_des - 0.02:
                cbf_hit = True
                if oth_is_emerg:
                    emerg_hit = True
                v_cbf_min = min(v_cbf_min, max(0.0, v_pair_cap))

        return v_cbf_min, cbf_hit, emerg_hit

    @staticmethod
    def _resolve_pair_cell_geometry(
        *,
        topology: RoadTopology,
        junc: JunctionSpec,
        veh_ego: VehicleBelief,
        corr_ego: CorridorSpec,
        veh_oth: VehicleBelief,
        corr_oth: CorridorSpec,
        belief: SwarmBeliefState,
    ) -> tuple[float, float, float, float, float]:
        """Return conservative ``(s_ego_in, s_ego_out, s_oth_in, s_oth_out, d_lat)`` over 2D cells."""
        if not junc.conflict_cells or veh_oth.in_junction_id == junc.junction_id:
            return (0.0, 14.0, 0.0, 14.0, 1.0)

        jid = junc.junction_id
        s_e_in = math.inf
        s_e_out = 0.0
        s_o_in = math.inf
        s_o_out = 0.0
        d_lat_max = 0.9

        for opt_e in corr_ego.turn_options:
            p_e = float(veh_ego.turn_probs[opt_e.turn_idx])
            if p_e <= 0.04:
                continue
            for opt_o in corr_oth.turn_options:
                p_o = float(veh_oth.turn_probs[opt_o.turn_idx])
                if p_e * p_o < 0.04:
                    continue
                cell = topology.find_conflict_cell(
                    jid,
                    (corr_ego.corridor_id, opt_e.turn_idx),
                    (corr_oth.corridor_id, opt_o.turn_idx),
                )
                if cell is not None:
                    sin_a = max(0.35, abs(math.sin(float(cell.crossing_angle_rad))))
                    d_lat = min(4.2, 0.5 * (float(veh_ego.width_m) + float(veh_oth.width_m)) / sin_a)
                    s_e_in = min(s_e_in, float(cell.s_a_in_m))
                    s_e_out = max(s_e_out, float(cell.s_a_out_m))
                    s_o_in = min(s_o_in, float(cell.s_b_in_m))
                    s_o_out = max(s_o_out, float(cell.s_b_out_m))
                    d_lat_max = max(d_lat_max, d_lat)
                elif (
                    opt_e.to_corridor == opt_o.to_corridor
                    and topology.effective_lanes(opt_e.to_corridor, belief.open_lanes_by_edge) <= 1
                ):
                    s_e_in = min(s_e_in, 10.0)
                    s_e_out = max(s_e_out, 14.0)
                    s_o_in = min(s_o_in, 10.0)
                    s_o_out = max(s_o_out, 14.0)
                    d_lat_max = max(d_lat_max, 1.0)

        if not math.isfinite(s_e_in):
            return (0.0, 14.0, 0.0, 14.0, 1.0)
        return (s_e_in, s_e_out, s_o_in, s_o_out, d_lat_max)

    @staticmethod
    def _resolve_observable_leader(
        veh: VehicleBelief,
        belief: SwarmBeliefState,
        belief_leaders: Mapping[str, VehicleBelief],
        ego_pos_var: float,
    ) -> tuple[float | None, float | None, float]:
        """Extract purely observable front-leader gap, speed, and longitudinal variance."""
        if veh.noisy_leader_gap_m is not None and float(veh.obs_age_s) <= 1e-6:
            require_finite(veh.noisy_leader_gap_m, f"VehicleBelief[{veh.veh_id}].noisy_leader_gap_m")
            gap_m = float(veh.noisy_leader_gap_m)
            lead_bel = belief.vehicles.get(veh.leader_id) if veh.leader_id is not None else None
            if veh.noisy_leader_speed_mps is not None:
                require_finite(
                    veh.noisy_leader_speed_mps,
                    f"VehicleBelief[{veh.veh_id}].noisy_leader_speed_mps",
                )
                raw_lead_v = max(0.0, float(veh.noisy_leader_speed_mps))
                if lead_bel is not None:
                    require_finite(lead_bel.mean_v_mps, f"VehicleBelief[{lead_bel.veh_id}].mean_v_mps")
                    filt_v = max(0.0, float(lead_bel.mean_v_mps))
                    if raw_lead_v <= 0.25 or filt_v <= 0.25:
                        lead_v = min(raw_lead_v, filt_v)
                    else:
                        lead_v = 0.5 * raw_lead_v + 0.5 * filt_v
                else:
                    lead_v = raw_lead_v
            elif lead_bel is not None:
                require_finite(lead_bel.mean_v_mps, f"VehicleBelief[{lead_bel.veh_id}].mean_v_mps")
                lead_v = max(0.0, float(lead_bel.mean_v_mps))
            else:
                lead_v = max(0.0, float(veh.mean_v_mps))

            if (
                lead_bel is not None
                and lead_bel.corridor_id == veh.corridor_id
                and lead_bel.lane_index == veh.lane_index
                and lead_bel.in_junction_id is None
            ):
                require_finite(lead_bel.mean_s_m, f"VehicleBelief[{lead_bel.veh_id}].mean_s_m")
                require_finite(lead_bel.length_m, f"VehicleBelief[{lead_bel.veh_id}].length_m")
                filtered_gap = (
                    float(lead_bel.mean_s_m)
                    - float(veh.mean_s_m)
                    - 0.5 * (float(lead_bel.length_m) + float(veh.length_m))
                )
                gap_m = 0.5 * gap_m + 0.5 * filtered_gap

            if lead_bel is not None:
                require_psd_covariance(lead_bel.cov_2x2, f"VehicleBelief[{lead_bel.veh_id}].cov_2x2")
                lead_var = max(0.0, float(lead_bel.cov_2x2[0, 0]))
            else:
                lead_var = max(0.25, ego_pos_var)
            return gap_m, lead_v, lead_var

        fallback_lead = belief_leaders.get(veh.veh_id)
        if fallback_lead is not None:
            require_finite(fallback_lead.mean_s_m, f"VehicleBelief[{fallback_lead.veh_id}].mean_s_m")
            require_finite(fallback_lead.mean_v_mps, f"VehicleBelief[{fallback_lead.veh_id}].mean_v_mps")
            require_finite(fallback_lead.length_m, f"VehicleBelief[{fallback_lead.veh_id}].length_m")
            require_psd_covariance(fallback_lead.cov_2x2, f"VehicleBelief[{fallback_lead.veh_id}].cov_2x2")
            bumper_gap = (
                float(fallback_lead.mean_s_m)
                - float(veh.mean_s_m)
                - 0.5 * (float(fallback_lead.length_m) + float(veh.length_m))
            )
            lead_v = max(0.0, float(fallback_lead.mean_v_mps))
            lead_var = max(0.0, float(fallback_lead.cov_2x2[0, 0]))
            return bumper_gap, lead_v, lead_var

        return None, None, 0.0


def select_actuated_target_speeds(
    belief: SwarmBeliefState,
    topology: RoadTopology,
    safety: SafetyFilterResult,
    control_config: ControlConfig,
    must_hold_stopline: AbstractSet[str],
    granted_vehicles: AbstractSet[str],
    previously_controlled: AbstractSet[str],
    weaving_vehicles: AbstractSet[str] = frozenset(),
) -> tuple[dict[str, float], set[str]]:
    """Select active longitudinal speed overrides for AVs ONLY and release via ``-1.0``.

    Uncoordinated human drivers (``not veh.is_v2x_av``) NEVER receive ``setSpeed`` commands.
    """
    lane_queues: dict[tuple[str, int], list[VehicleBelief]] = {}
    for q_veh in belief.vehicles.values():
        if q_veh.in_junction_id is None:
            lane_queues.setdefault((q_veh.corridor_id, q_veh.lane_index), []).append(q_veh)
    same_lane_lead_id: dict[str, str] = {}
    for q_list in lane_queues.values():
        if len(q_list) > 1:
            ordered = sorted(q_list, key=lambda item: (float(item.mean_s_m), item.veh_id))
            for idx in range(len(ordered) - 1):
                same_lane_lead_id[ordered[idx].veh_id] = ordered[idx + 1].veh_id

    out_speeds: dict[str, float] = {}
    now_controlled: set[str] = set()
    s_0 = control_config.idm_min_gap_m
    rho = max(0.18, min(1.15, float(belief.grip_mu) / _DRY_GRIP_MU))

    for vid in sorted(belief.vehicles):
        veh = belief.vehicles[vid]
        if not veh.is_v2x_av:
            # Strict mixed-traffic invariant: human drivers cannot be speed-commanded!
            continue

        if veh.in_junction_id is not None:
            if vid in safety.shield_active_vehicles and float(safety.target_speeds[vid]) <= 0.15:
                out_speeds[vid] = float(safety.target_speeds[vid])
                now_controlled.add(vid)
            elif vid in previously_controlled:
                out_speeds[vid] = -1.0
            continue

        corr = topology.corridors[veh.corridor_id]
        d_rem = max(0.0, float(corr.length_m) - float(veh.mean_s_m))
        in_final_pocket = len(corr.edges) <= 1 or veh.edge_id == corr.edges[-1]
        lead_id = same_lane_lead_id.get(vid)
        has_held_same_lane_leader = lead_id is not None and lead_id in must_hold_stopline

        is_unregulated_approach = (
            not corr.is_exit_fringe
            and not is_junction_regulated_tls(topology.junctions[corr.to_junction], belief)
        )
        needs_stopline_hold = (
            vid in must_hold_stopline
            and in_final_pocket
            and not has_held_same_lane_leader
        )
        needs_unsig_pacing = (
            is_unregulated_approach
            and (vid not in granted_vehicles or vid in weaving_vehicles)
            and (in_final_pocket or d_rem <= 65.0)
            and not has_held_same_lane_leader
        )
        needs_active_shield = vid in safety.shield_active_vehicles
        b_max_eff = rho * min(control_config.max_decel_mps2, float(veh.max_decel_mps2))
        needs_emergency_clamp = (
            veh.noisy_leader_gap_m is not None
            and float(veh.noisy_leader_gap_m) < s_0 + 0.6
            and safety.post_safety_accels.get(vid, 0.0) <= -0.80 * b_max_eff
        )

        if needs_stopline_hold or needs_unsig_pacing or needs_active_shield or needs_emergency_clamp:
            out_speeds[vid] = float(safety.target_speeds[vid])
            now_controlled.add(vid)
        elif vid in previously_controlled:
            out_speeds[vid] = -1.0

    return out_speeds, now_controlled


__all__ = [
    "ObservableSafetyFilter",
    "SafetyFilterResult",
    "select_actuated_target_speeds",
]
