"""Range-limited noisy radar, crosswalk/jaywalk sensors, Gilbert-Elliott V2X bursts, and turn likelihoods.

Firewall note (Boundary Lock C):
- This module does NOT import ``libsumo``, ``traci``, ``sumolib``, ``VehicleRawTelemetry``,
  ``PedestrianRawTelemetry``, ``GroundTruthStepRecord``, or ``EpisodeMetrics``.
- Non-autonomous human vehicles (``is_v2x_av == False``) NEVER respond to V2X polls or emit ``V2XPacket``s.
- All random noise, Gilbert-Elliott channel transitions, and dropout realizations are keyed
  deterministically by ``(episode_seed, stream_id, step_idx, crc32(entity_id))`` so policies
  evaluated on identical seeds experience paired observation noise on shared states.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import zlib

import numpy as np

from ..config import ObservationConfig
from ..contracts import (
    CorridorSpec,
    CrosswalkObservation,
    DepartedVehicleEvent,
    JunctionControlMode,
    LEFT_TURN_THRESHOLD_RAD,
    NoisyVehicleObservation,
    ObservationBatch,
    RoadTopology,
    V2XPacket,
)
from ..logging_utils import require_finite, require_probability_simplex


@dataclass(frozen=True)
class ObservableSourceVehicle:
    """Minimal physical sensor-target input supplied by ``SumoSimulationAdapter`` before noise."""

    veh_id: str
    edge_id: str
    corridor_id: str
    in_junction_id: str | None
    lane_index: int
    corridor_pos_m: float
    speed_mps: float
    turn_signal: int
    true_turn_idx: int | None
    leader_id: str | None
    leader_gap_m: float | None
    leader_speed_mps: float | None
    vtype_id: str = "passenger_urban"
    wheelbase_m: float = 2.70
    is_v2x_av: bool = True
    is_emergency: bool = False
    max_accel_mps2: float = 2.20
    comfort_decel_mps2: float = 2.40
    max_decel_mps2: float = 8.00
    max_lat_accel_mps2: float = 2.40
    max_jerk_mps3: float = 1.80


@dataclass(frozen=True)
class ObservableSourceCrosswalk:
    """Minimal physical pedestrian crossing/jaywalk sensor input before roadside detector noise."""

    crosswalk_id: str
    junction_id: str
    edge_id: str
    corridor_pos_m: float | None
    true_ped_count: int
    approaching_count: int = 0
    has_jaywalker: bool = False
    true_clear_eta_s: float = 0.0


def _entity_crc32(entity_id: str) -> int:
    return int(zlib.crc32(entity_id.encode("utf-8")) & 0xFFFFFFFF)


def _sample_turn_likelihood(
    rng: np.random.Generator,
    spec: CorridorSpec,
    true_turn_idx: int | None,
    turn_signal: int,
    base_accuracy: float,
    *,
    is_v2x: bool,
) -> tuple[float, ...]:
    """Sample a calibrated categorical likelihood vector over ``spec.turn_options``."""
    k_turns = len(spec.turn_options)
    if k_turns == 0:
        return ()
    if k_turns == 1:
        return (1.0,)

    acc = float(base_accuracy)
    if not is_v2x and turn_signal != 0:
        acc = min(0.94, max(acc, 0.86))
    acc = float(np.clip(acc, 1.0 / k_turns + 1e-3 if k_turns > 1 else 1.0, 0.995))

    if true_turn_idx is not None and 0 <= true_turn_idx < k_turns:
        target_idx = true_turn_idx
    elif turn_signal != 0:
        matching = [
            t.turn_idx
            for t in spec.turn_options
            if (turn_signal > 0 and t.angle_rad > LEFT_TURN_THRESHOLD_RAD)
            or (turn_signal < 0 and t.angle_rad < -LEFT_TURN_THRESHOLD_RAD)
        ]
        target_idx = matching[int(rng.integers(len(matching)))] if matching else int(rng.integers(k_turns))
    elif not is_v2x:
        # Unsignaled human vehicle upstream of lane-commitment window: strictly uninformative uniform likelihood
        uniform = tuple(1.0 / float(k_turns) for _ in range(k_turns))
        require_probability_simplex(uniform, f"turn_likelihood[{spec.corridor_id}]")
        return uniform
    else:
        target_idx = int(rng.integers(k_turns))

    if float(rng.random()) < acc:
        observed_idx = target_idx
    else:
        other_indices = [idx for idx in range(k_turns) if idx != target_idx]
        observed_idx = other_indices[int(rng.integers(len(other_indices)))]

    off_prob = (1.0 - acc) / float(k_turns - 1)
    probs = [acc if idx == observed_idx else off_prob for idx in range(k_turns)]
    total = sum(probs)
    normalized = tuple(float(p / total) for p in probs)
    require_probability_simplex(normalized, f"turn_likelihood[{spec.corridor_id}]")
    return normalized


class ObservationChannel:
    """Simulates range-limited Gaussian radar, crosswalk cameras, and Gilbert-Elliott V2X packets."""

    def __init__(
        self,
        config: ObservationConfig,
        topology: RoadTopology,
        seed: int = 0,
    ) -> None:
        self._config = config
        self._topology = topology
        self._seed = int(seed)
        self._in_flight_v2x: list[tuple[int, V2XPacket]] = []
        self._last_poll_time: dict[str, float] = {}
        self._ge_in_bad_state: bool = False
        self._last_ge_step: int = -1
        self._v2x_dropout_override: float | None = None
        self._sensor_dropout_override: float | None = None
        self._burst_active_override: bool | None = None

        self.total_v2x_sent: int = 0
        self.total_v2x_delivered: int = 0
        self.total_v2x_dropped: int = 0

    def reset(self, seed: int) -> None:
        """Clear in-flight V2X packets, reset Gilbert-Elliott state, and re-seed RNG streams."""
        self._seed = int(seed)
        self._in_flight_v2x.clear()
        self._last_poll_time.clear()
        self._ge_in_bad_state = False
        self._last_ge_step = -1
        self._v2x_dropout_override = None
        self._sensor_dropout_override = None
        self._burst_active_override = None
        self.total_v2x_sent = 0
        self.total_v2x_delivered = 0
        self.total_v2x_dropped = 0

    def set_wireless_overrides(
        self,
        *,
        v2x_dropout_prob: float | None = None,
        sensor_dropout_prob: float | None = None,
        burst_active: bool | None = None,
    ) -> None:
        """Apply live or scheduled wireless interference overrides cleanly."""
        if v2x_dropout_prob is not None:
            require_finite(v2x_dropout_prob, "v2x_dropout_prob")
            self._v2x_dropout_override = float(np.clip(v2x_dropout_prob, 0.0, 0.999))
        if sensor_dropout_prob is not None:
            require_finite(sensor_dropout_prob, "sensor_dropout_prob")
            self._sensor_dropout_override = float(np.clip(sensor_dropout_prob, 0.0, 0.999))
        if burst_active is not None:
            self._burst_active_override = bool(burst_active)
            if not burst_active and v2x_dropout_prob is None and sensor_dropout_prob is None:
                self._v2x_dropout_override = None
                self._sensor_dropout_override = None

    def _advance_gilbert_elliott_if_needed(self, step_idx: int) -> None:
        if not self._config.v2x_ge_enabled or step_idx <= self._last_ge_step:
            return
        for s_i in range(max(0, self._last_ge_step + 1), step_idx + 1):
            ge_rng = np.random.default_rng(np.random.SeedSequence([self._seed, 505, s_i]))
            u = float(ge_rng.random())
            if self._ge_in_bad_state:
                if u < self._config.v2x_ge_p_b2g:
                    self._ge_in_bad_state = False
            else:
                if u < self._config.v2x_ge_p_g2b:
                    self._ge_in_bad_state = True
        self._last_ge_step = step_idx

    def _effective_v2x_dropout_prob(self, step_idx: int) -> float:
        self._advance_gilbert_elliott_if_needed(step_idx)
        if self._config.v2x_ge_enabled:
            base = (
                self._config.v2x_ge_bad_dropout_prob
                if self._ge_in_bad_state
                else self._config.v2x_ge_good_dropout_prob
            )
        else:
            base = self._config.v2x_dropout_prob

        if self._v2x_dropout_override is not None:
            return float(self._v2x_dropout_override)
        if self._burst_active_override is True:
            return max(base, self._config.v2x_ge_bad_dropout_prob)
        return float(base)

    def _effective_sensor_dropout_prob(self) -> float:
        if self._sensor_dropout_override is not None:
            return float(self._sensor_dropout_override)
        if self._burst_active_override is True:
            return max(self._config.sensor_dropout_prob, 0.35)
        return float(self._config.sensor_dropout_prob)

    def is_wireless_dropout_active(self, step_idx: int) -> bool:
        """Return whether a burst interference / Gilbert-Elliott Bad state is active."""
        self._advance_gilbert_elliott_if_needed(step_idx)
        if self._burst_active_override is not None:
            return bool(self._burst_active_override)
        if self._v2x_dropout_override is not None and self._v2x_dropout_override >= 0.45:
            return True
        return bool(self._config.v2x_ge_enabled and self._ge_in_bad_state)

    def enqueue_v2x_polls(
        self,
        polled_veh_ids: Sequence[str],
        *,
        sim_time: float,
        step_idx: int,
        dt: float,
        source_by_id: Mapping[str, ObservableSourceVehicle],
    ) -> int:
        """Process budgeted V2X queries for step ``step_idx`` (AVs only; humans never respond)."""
        if self._config.v2x_budget_per_step <= 0 or not polled_veh_ids:
            return 0

        v2x_drop_prob = self._effective_v2x_dropout_prob(step_idx)
        deduped = list(dict.fromkeys(polled_veh_ids))
        sent_this_step = 0

        for vid in deduped:
            if sent_this_step >= self._config.v2x_budget_per_step:
                break
            src = source_by_id.get(vid)
            # HARD HONESTY GUARD: Non-autonomous human vehicles have no V2X transceiver
            if src is None or not src.is_v2x_av:
                continue
            last_t = self._last_poll_time.get(vid, -1e9)
            if sim_time - last_t < self._config.v2x_poll_cooldown_s - 1e-9:
                continue

            self._last_poll_time[vid] = sim_time
            sent_this_step += 1
            self.total_v2x_sent += 1

            rng = np.random.default_rng(
                np.random.SeedSequence([self._seed, 303, step_idx, _entity_crc32(vid)])
            )
            if float(rng.random()) < v2x_drop_prob:
                self.total_v2x_dropped += 1
                continue

            spec = self._topology.corridors[src.corridor_id]
            delay_steps = 1 + int(rng.integers(self._config.v2x_max_delay_steps + 1))
            due_step = step_idx + delay_steps
            recv_time = float(sim_time + delay_steps * dt)

            noisy_pos = float(
                np.clip(
                    src.corridor_pos_m + float(rng.normal(0.0, self._config.v2x_pos_noise_std_m)),
                    0.0,
                    spec.length_m,
                )
            )
            noisy_spd = max(
                0.0,
                float(src.speed_mps + float(rng.normal(0.0, self._config.v2x_speed_noise_std_mps))),
            )
            if src.speed_mps < 0.05 and noisy_spd < 0.20:
                noisy_spd = 0.0

            turn_like = _sample_turn_likelihood(
                rng,
                spec,
                src.true_turn_idx,
                src.turn_signal,
                self._config.v2x_turn_accuracy,
                is_v2x=True,
            )
            pkt = V2XPacket(
                veh_id=vid,
                sent_time=float(sim_time),
                received_time=recv_time,
                edge_id=src.edge_id,
                corridor_id=src.corridor_id,
                lane_index=src.lane_index,
                noisy_corridor_pos_m=noisy_pos,
                noisy_speed_mps=noisy_spd,
                pos_noise_std=self._config.v2x_pos_noise_std_m,
                speed_noise_std=self._config.v2x_speed_noise_std_mps,
                turn_likelihood=turn_like,
                is_emergency=src.is_emergency,
            )
            self._in_flight_v2x.append((due_step, pkt))

        return sent_this_step

    def step_observations(
        self,
        *,
        sim_time: float,
        step_idx: int,
        dt: float,
        active_veh_ids: Sequence[str],
        departed: Sequence[DepartedVehicleEvent],
        arrived_veh_ids: Sequence[str],
        source_by_id: Mapping[str, ObservableSourceVehicle],
        open_lanes_by_edge: Mapping[str, int],
        tls_states: Mapping[str, str],
        crosswalk_sources: Sequence[ObservableSourceCrosswalk] = (),
        grip_mu: float = 0.85,
        sensor_range_scale: float = 1.0,
        junction_control_modes: Mapping[str, JunctionControlMode] | None = None,
        curb_blockages_by_edge: Mapping[str, float] | None = None,
    ) -> tuple[ObservationBatch, int]:
        """Deliver due V2X packets and sample noisy roadside radar & crosswalk detectors."""
        require_finite(sim_time, "ObservationChannel.sim_time")
        require_finite(dt, "ObservationChannel.dt")
        require_finite(grip_mu, "ObservationChannel.grip_mu")
        require_finite(sensor_range_scale, "ObservationChannel.sensor_range_scale")

        active_set = set(active_veh_ids)
        for stale_id in [k for k in self._last_poll_time if k not in active_set]:
            del self._last_poll_time[stale_id]

        delivered_packets: list[V2XPacket] = []
        remaining_flight: list[tuple[int, V2XPacket]] = []
        for due_step, pkt in self._in_flight_v2x:
            if due_step <= step_idx:
                if pkt.veh_id in active_set:
                    delivered_packets.append(pkt)
                    self.total_v2x_delivered += 1
            else:
                if pkt.veh_id in active_set:
                    remaining_flight.append((due_step, pkt))
        self._in_flight_v2x = remaining_flight

        radar_list: list[NoisyVehicleObservation] = []
        r_range = max(5.0, float(self._config.radar_range_m * sensor_range_scale))
        exit_tail_range = min(25.0, 0.5 * r_range)
        sensor_drop_prob = self._effective_sensor_dropout_prob()

        for vid in active_veh_ids:
            src = source_by_id[vid]
            spec = self._topology.corridors[src.corridor_id]
            dist_to_stopline = max(0.0, spec.length_m - src.corridor_pos_m)

            in_range = (
                src.in_junction_id is not None
                or dist_to_stopline <= r_range
                or (not spec.is_entry_fringe and src.corridor_pos_m <= exit_tail_range)
                or src.is_emergency
            )
            if not in_range:
                continue

            rng = np.random.default_rng(
                np.random.SeedSequence([self._seed, 202, step_idx, _entity_crc32(vid)])
            )
            if float(rng.random()) < sensor_drop_prob:
                continue

            pos_std = self._config.pos_noise_std_m
            spd_std = self._config.speed_noise_std_mps
            noisy_pos = float(
                np.clip(src.corridor_pos_m + float(rng.normal(0.0, pos_std)), 0.0, spec.length_m)
            )
            noisy_spd = max(0.0, float(src.speed_mps + float(rng.normal(0.0, spd_std))))
            if src.speed_mps < 0.05 and noisy_spd < 0.15:
                noisy_spd = 0.0

            turn_like = _sample_turn_likelihood(
                rng,
                spec,
                src.true_turn_idx,
                src.turn_signal,
                self._config.turn_sensor_accuracy,
                is_v2x=False,
            )

            noisy_gap: float | None = None
            noisy_lead_spd: float | None = None
            lead_id: str | None = None
            if (
                src.leader_id is not None
                and src.leader_gap_m is not None
                and src.leader_speed_mps is not None
                and src.leader_gap_m <= r_range
                and math.isfinite(src.leader_gap_m)
            ):
                lead_id = src.leader_id
                gap_sigma = math.sqrt(2.0) * 0.5 * pos_std
                noisy_gap = max(0.1, float(src.leader_gap_m + float(rng.normal(0.0, gap_sigma))))
                noisy_lead_spd = max(
                    0.0, float(src.leader_speed_mps + float(rng.normal(0.0, spd_std)))
                )

            radar_list.append(
                NoisyVehicleObservation(
                    veh_id=vid,
                    obs_time=float(sim_time),
                    edge_id=src.edge_id,
                    corridor_id=src.corridor_id,
                    in_junction_id=src.in_junction_id,
                    lane_index=src.lane_index,
                    noisy_corridor_pos_m=noisy_pos,
                    noisy_speed_mps=noisy_spd,
                    pos_noise_std=pos_std,
                    speed_noise_std=spd_std,
                    turn_likelihood=turn_like,
                    noisy_leader_gap_m=noisy_gap,
                    noisy_leader_speed_mps=noisy_lead_spd,
                    leader_id=lead_id,
                    is_v2x_av=src.is_v2x_av,
                    is_emergency=src.is_emergency,
                )
            )

        # Sample roadside pedestrian crosswalk & jaywalk detectors
        cw_obs_list: list[CrosswalkObservation] = []
        cw_drop = self._config.crosswalk_dropout_prob
        cw_acc = self._config.crosswalk_detection_accuracy
        eta_sigma_s = self._config.crosswalk_pos_noise_std_m / 1.34

        for cw_src in crosswalk_sources:
            cw_rng = np.random.default_rng(
                np.random.SeedSequence([self._seed, 404, step_idx, _entity_crc32(cw_src.crosswalk_id)])
            )
            if float(cw_rng.random()) < cw_drop:
                continue

            true_occ = cw_src.true_ped_count > 0
            if cw_src.true_ped_count >= 2:
                obs_occ = True if float(cw_rng.random()) < min(0.995, cw_acc + 0.04) else False
            else:
                obs_occ = true_occ if float(cw_rng.random()) < cw_acc else (not true_occ)

            if cw_src.true_ped_count > 0:
                noisy_cnt = max(0.0, float(cw_src.true_ped_count) + float(cw_rng.normal(0.0, 0.35)))
                if not obs_occ:
                    noisy_cnt = min(noisy_cnt, 0.25)
            else:
                noisy_cnt = float(cw_rng.uniform(0.55, 1.15)) if obs_occ else 0.0

            noisy_app = (
                max(0.0, float(cw_src.approaching_count) + float(cw_rng.normal(0.0, 0.30)))
                if cw_src.approaching_count > 0
                else 0.0
            )
            if cw_src.has_jaywalker:
                jw_det = float(cw_rng.random()) < cw_acc
            else:
                jw_det = bool(obs_occ and float(cw_rng.random()) < (1.0 - cw_acc) * 0.25)

            noisy_eta = (
                max(0.0, float(cw_src.true_clear_eta_s) + float(cw_rng.normal(0.0, eta_sigma_s)))
                if obs_occ
                else 0.0
            )

            cw_obs_list.append(
                CrosswalkObservation(
                    crosswalk_id=cw_src.crosswalk_id,
                    junction_id=cw_src.junction_id,
                    obs_time=float(sim_time),
                    noisy_ped_count=noisy_cnt,
                    occupied=obs_occ,
                    approaching_count=noisy_app,
                    jaywalk_detected=jw_det,
                    edge_id=cw_src.edge_id,
                    corridor_pos_m=cw_src.corridor_pos_m,
                    estimated_clear_eta_s=noisy_eta,
                    detection_confidence=cw_acc,
                )
            )

        resolved_modes: dict[str, JunctionControlMode] = (
            dict(junction_control_modes)
            if junction_control_modes is not None
            else {jid: jspec.control_mode for jid, jspec in self._topology.junctions.items()}
        )
        resolved_curb: dict[str, float] = (
            dict(curb_blockages_by_edge) if curb_blockages_by_edge is not None else {}
        )

        batch = ObservationBatch(
            sim_time=float(sim_time),
            dt=float(dt),
            active_veh_ids=tuple(active_veh_ids),
            departed=tuple(departed),
            arrived_veh_ids=tuple(arrived_veh_ids),
            radar_obs=tuple(radar_list),
            v2x_packets=tuple(delivered_packets),
            open_lanes_by_edge=dict(open_lanes_by_edge),
            tls_states=dict(tls_states),
            crosswalk_obs=tuple(cw_obs_list),
            grip_mu=float(grip_mu),
            junction_control_modes=resolved_modes,
            curb_blockages_by_edge=resolved_curb,
            wireless_dropout_active=self.is_wireless_dropout_active(step_idx),
        )
        return batch, len(delivered_packets)


__all__ = [
    "ObservableSourceCrosswalk",
    "ObservableSourceVehicle",
    "ObservationChannel",
]
