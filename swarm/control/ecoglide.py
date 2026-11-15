"""Smooth Eco-Glide longitudinal speed profiler and continuous weaving trajectory generator.

Maps discrete :class:`~swarm.contracts.LongitudinalMode` assignments and :class:`ScheduleResult`
2D conflict-cell micro-slot reservations into continuous, physically smooth desired speeds ``[m/s]``
so vehicles weave continuously through unregulated intersections without hard stop-and-go
shockwaves while respecting wet-weather surface grip and turn curvature speed limits.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math

from ..config import ControlConfig
from ..contracts import LongitudinalMode, RoadTopology, SwarmBeliefState
from ..logging_utils import (
    NumericalInvariantError,
    TopologyIntegrityError,
    require_finite,
    require_psd_covariance,
)
from .maxsum import is_junction_regulated_tls
from .scheduler import ScheduleResult

_DRY_GRIP_MU: float = 0.85
_GRAVITY_MPS2: float = 9.81


@dataclass(frozen=True)
class EcoGlideProfile:
    """Continuous desired longitudinal speeds ``[m/s]``, weaving speeds, and realized modes."""

    desired_speeds: dict[str, float]
    effective_modes: dict[str, LongitudinalMode]
    weaving_target_speeds: dict[str, float] = field(default_factory=dict)


def compute_ecoglide_speeds(
    belief: SwarmBeliefState,
    topology: RoadTopology,
    schedule: ScheduleResult,
    control_config: ControlConfig,
    base_modes: Mapping[str, LongitudinalMode] | None = None,
) -> EcoGlideProfile:
    """Compute smooth non-stopping weaving glide or comfortable braking speeds for tracked vehicles."""
    require_finite(belief.dt, "SwarmBeliefState.dt")
    require_finite(belief.grip_mu, "SwarmBeliefState.grip_mu")
    dt = float(belief.dt)
    if dt <= 0.0:
        raise NumericalInvariantError(
            f"SwarmBeliefState.dt must be positive in Eco-Glide, got {dt}.",
            context={"dt": dt},
        )
    grip_mu = float(belief.grip_mu)
    if grip_mu <= 0.0:
        raise NumericalInvariantError(
            f"SwarmBeliefState.grip_mu must be positive in Eco-Glide, got {grip_mu}.",
            context={"grip_mu": grip_mu},
        )
    rho = max(0.18, min(1.15, grip_mu / _DRY_GRIP_MU))

    cfg = control_config
    v_dead = cfg.zero_speed_deadzone_mps

    lane_queues: dict[tuple[str, int], list[str]] = {}
    for q_vid, q_veh in belief.vehicles.items():
        if q_veh.in_junction_id is None:
            lane_queues.setdefault((q_veh.corridor_id, q_veh.lane_index), []).append(q_vid)
    same_lane_lead: dict[str, str] = {}
    for q_vids in lane_queues.values():
        if len(q_vids) > 1:
            ordered_q = sorted(q_vids, key=lambda item: (float(belief.vehicles[item].mean_s_m), item))
            for q_i in range(len(ordered_q) - 1):
                same_lane_lead[ordered_q[q_i]] = ordered_q[q_i + 1]

    desired_speeds: dict[str, float] = {}
    effective_modes: dict[str, LongitudinalMode] = {}
    weaving_target_speeds: dict[str, float] = {}

    for vid in sorted(belief.vehicles):
        veh = belief.vehicles[vid]
        corr = topology.corridors.get(veh.corridor_id)
        if corr is None:
            raise TopologyIntegrityError(
                f"Vehicle {vid!r} references unknown corridor {veh.corridor_id!r} in Eco-Glide.",
                context={"veh_id": vid, "corridor_id": veh.corridor_id},
            )
        require_finite(veh.mean_s_m, f"VehicleBelief[{vid}].mean_s_m")
        require_finite(veh.mean_v_mps, f"VehicleBelief[{vid}].mean_v_mps")
        require_psd_covariance(veh.cov_2x2, f"VehicleBelief[{vid}].cov_2x2")

        v_max = corr.speed_limit_mps
        v_min_glide = min(v_max, cfg.min_glide_speed_mps)
        v_cur = min(v_max, max(0.0, float(veh.mean_v_mps)))
        pos_std = math.sqrt(max(0.0, float(veh.cov_2x2[0, 0])))

        if not veh.is_v2x_av:
            desired_speeds[vid] = v_cur
            effective_modes[vid] = LongitudinalMode.CRUISE
            continue

        b_comf = min(cfg.comfort_decel_mps2, float(veh.comfort_decel_mps2)) * min(
            1.0, 0.25 + 0.75 * rho
        )

        # Lateral turn curvature envelope under observable grip_mu for committed sharp turns.
        v_turn_env = v_max
        if not corr.is_exit_fringe and corr.turn_options:
            opt_dom = max(corr.turn_options, key=lambda o: (float(veh.turn_probs[o.turn_idx]), -o.turn_idx))
            if abs(float(opt_dom.angle_rad)) > 0.25 and float(veh.turn_probs[opt_dom.turn_idx]) >= 0.45:
                a_lat_eff = min(float(veh.max_lat_accel_mps2) * rho, 0.60 * grip_mu * _GRAVITY_MPS2)
                v_turn_lim = math.sqrt(max(2.25, a_lat_eff * max(4.0, float(opt_dom.turn_radius_m))))
                d_turn = (
                    max(0.0, corr.length_m - float(veh.mean_s_m) - cfg.uncertainty_safety_beta * pos_std)
                    if veh.in_junction_id is None
                    else 0.0
                )
                v_turn_env = min(v_max, math.sqrt(v_turn_lim * v_turn_lim + 2.0 * b_comf * d_turn))

        if veh.in_junction_id is not None:
            desired_speeds[vid] = v_turn_env
            effective_modes[vid] = LongitudinalMode.GO_WAVE
            continue

        lead_id = same_lane_lead.get(vid)
        if lead_id is not None and vid in schedule.must_hold_stopline and v_cur <= 0.75:
            lead_v_bel = belief.vehicles[lead_id]
            est_gap = (
                float(lead_v_bel.mean_s_m)
                - float(veh.mean_s_m)
                - 0.5 * (float(lead_v_bel.length_m) + float(veh.length_m))
            )
            if float(lead_v_bel.mean_v_mps) <= 0.75 and est_gap <= cfg.idm_min_gap_m + 3.50:
                desired_speeds[vid] = 0.0
                effective_modes[vid] = LongitudinalMode.YIELD
                continue

        d_stop = max(0.0, corr.length_m - float(veh.mean_s_m) - 0.6 - cfg.uncertainty_safety_beta * pos_std)
        d_line = max(0.0, corr.length_m - float(veh.mean_s_m))
        v_comf_stop = min(v_turn_env, math.sqrt(2.0 * b_comf * d_stop))
        m_base = base_modes.get(vid, LongitudinalMode.CRUISE) if base_modes is not None else LongitudinalMode.CRUISE
        to_junc = topology.junctions.get(corr.to_junction) if not corr.is_exit_fringe else None
        is_signalized_approach = to_junc is not None and is_junction_regulated_tls(to_junc, belief)

        if vid in schedule.must_hold_stopline:
            if v_comf_stop < v_dead or d_stop <= 1.25 or (v_cur <= 0.85 and d_line <= 5.5):
                v_des = 0.0
                eff_mode = LongitudinalMode.YIELD
            elif d_stop > 18.0 and v_comf_stop >= v_min_glide and m_base == LongitudinalMode.ECO_GLIDE:
                v_des = v_comf_stop
                eff_mode = LongitudinalMode.ECO_GLIDE
            else:
                v_des = v_comf_stop
                eff_mode = LongitudinalMode.YIELD
        elif vid in schedule.granted_vehicles:
            t_slot = schedule.scheduled_start_s.get(vid, float(veh.free_eta_s))
            if m_base == LongitudinalMode.GO_WAVE or veh.is_emergency:
                v_des = v_turn_env
                eff_mode = LongitudinalMode.GO_WAVE
            elif m_base == LongitudinalMode.ECO_GLIDE:
                if (
                    not is_signalized_approach
                    and math.isfinite(t_slot)
                    and t_slot > float(veh.free_eta_s) + 0.25
                ):
                    v_pace = d_line / max(t_slot, 0.5)
                    v_des = min(v_turn_env, max(v_min_glide, v_pace))
                    weaving_target_speeds[vid] = v_des
                else:
                    v_des = min(v_turn_env, max(v_min_glide, 0.96 * v_max))
                eff_mode = LongitudinalMode.ECO_GLIDE
            else:
                v_des = v_turn_env
                eff_mode = LongitudinalMode.CRUISE
        else:
            # Continuous non-stop weaving / deferred slot Eco-Glide arrival pacing.
            t_slot = schedule.scheduled_start_s.get(vid, math.inf)
            if math.isfinite(t_slot) and t_slot > 0.40:
                if not is_signalized_approach:
                    v_avg_weave = d_line / t_slot
                    v_kin_weave = max(v_min_glide, 2.0 * v_avg_weave - v_cur)
                    v_cand = 0.65 * v_avg_weave + 0.35 * v_kin_weave
                    if v_avg_weave >= v_min_glide and d_line >= 8.0:
                        v_des = min(v_turn_env, max(v_min_glide, v_cand))
                        eff_mode = LongitudinalMode.ECO_GLIDE
                        weaving_target_speeds[vid] = v_des
                    else:
                        v_des = 0.0 if v_comf_stop < v_dead else min(v_min_glide, v_comf_stop)
                        eff_mode = LongitudinalMode.ECO_GLIDE if v_des >= v_min_glide else LongitudinalMode.YIELD
                else:
                    v_kin_glide = 2.0 * d_stop / t_slot - v_cur
                    v_avg_glide = d_stop / t_slot
                    v_cand = v_kin_glide if v_kin_glide >= v_min_glide else v_avg_glide
                    if v_cand >= v_min_glide and v_comf_stop >= v_min_glide:
                        v_des = min(v_turn_env, v_comf_stop, max(v_min_glide, v_cand))
                        eff_mode = LongitudinalMode.ECO_GLIDE
                    else:
                        v_des = min(v_min_glide, v_comf_stop)
                        if v_des < v_dead:
                            v_des = 0.0
                        eff_mode = LongitudinalMode.ECO_GLIDE if v_des >= v_min_glide else LongitudinalMode.YIELD
            else:
                v_des = 0.0 if v_comf_stop < v_dead else v_comf_stop
                if is_signalized_approach and d_stop > 35.0 and v_des >= 0.90 * v_turn_env:
                    eff_mode = (
                        LongitudinalMode.CRUISE
                        if m_base == LongitudinalMode.YIELD
                        else m_base
                    )
                else:
                    eff_mode = LongitudinalMode.YIELD

        require_finite(v_des, f"EcoGlideProfile.desired_speeds[{vid}]")
        desired_speeds[vid] = v_des
        effective_modes[vid] = eff_mode

    return EcoGlideProfile(
        desired_speeds=desired_speeds,
        effective_modes=effective_modes,
        weaving_target_speeds=weaving_target_speeds,
    )


__all__ = [
    "EcoGlideProfile",
    "compute_ecoglide_speeds",
]
