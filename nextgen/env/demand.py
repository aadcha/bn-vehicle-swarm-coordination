"""Unbiased randomized O-D demand generator and SHA-256 cohort parity verification (I-R1).

Pure NumPy + Python stdlib; zero legacy swarm imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from nextgen.env.network import RoadNetwork


@dataclass(frozen=True)
class VehicleSpec:
    """Immutable exogenous specification for one vehicle in a demand cohort."""

    veh_id: str
    t_arrive: float
    origin_lane_id: str
    dest_lane_id: str
    route_lane_ids: tuple[str, ...]
    route_edges: tuple[str, ...]
    length_m: float = 4.5
    width_m: float = 1.85
    v_max_mps: float = 13.89
    a_max_mps2: float = 2.8
    a_min_mps2: float = -5.5
    j_max_mps3: float = 4.0
    mu_lat: float = 0.65
    wheelbase_m: float = 2.75
    vtype: str = "passenger"

    def __post_init__(self) -> None:
        if self.t_arrive < 0.0:
            raise ValueError(f"Vehicle {self.veh_id}: t_arrive must be >= 0, got {self.t_arrive}.")
        if not self.route_lane_ids:
            raise ValueError(f"Vehicle {self.veh_id}: route_lane_ids cannot be empty.")
        if self.length_m <= 0.0 or self.width_m <= 0.0:
            raise ValueError(f"Vehicle {self.veh_id}: dimensions must be positive.")
        if self.v_max_mps <= 0.0 or self.a_max_mps2 <= 0.0 or self.a_min_mps2 >= 0.0:
            raise ValueError(f"Vehicle {self.veh_id}: invalid kinematic limits.")
        if self.j_max_mps3 <= 0.0 or self.mu_lat <= 0.0:
            raise ValueError(f"Vehicle {self.veh_id}: j_max and mu_lat must be positive.")


def compute_cohort_sha256(vehicles: Sequence[VehicleSpec]) -> str:
    """Compute canonical deterministic SHA-256 hash over all exogenous route & kinematic fields."""
    canonical = [
        [
            v.veh_id,
            round(float(v.t_arrive), 6),
            list(v.route_lane_ids),
            list(v.route_edges),
            round(float(v.length_m), 4),
            round(float(v.width_m), 4),
            round(float(v.v_max_mps), 4),
            round(float(v.a_max_mps2), 4),
            round(float(v.a_min_mps2), 4),
            round(float(v.j_max_mps3), 4),
            round(float(v.mu_lat), 4),
            round(float(v.wheelbase_m), 4),
            str(v.vtype),
        ]
        for v in vehicles
    ]
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class DemandCohort:
    """Pre-determined, SHA-256-verified exogenous vehicle arrival stream."""

    network_name: str
    seed: int
    duration_s: float
    arrival_rate_veh_per_s: float
    vehicles: tuple[VehicleSpec, ...]
    cohort_sha256: str

    def verify_integrity(self) -> bool:
        return compute_cohort_sha256(self.vehicles) == self.cohort_sha256


def verify_cohort_parity(cohort_a: DemandCohort, cohort_b: DemandCohort) -> bool:
    """Return True iff both cohorts are intact and have identical SHA-256 hashes (100% parity)."""
    return (
        cohort_a.verify_integrity()
        and cohort_b.verify_integrity()
        and cohort_a.cohort_sha256 == cohort_b.cohort_sha256
    )


def make_custom_demand(
    network: RoadNetwork,
    vehicles: Sequence[VehicleSpec],
    *,
    seed: int = 0,
    duration_s: float | None = None,
) -> DemandCohort:
    """Build a verified `DemandCohort` from explicit `VehicleSpec` entries (e.g. unit tests / real flows)."""
    ordered = tuple(sorted(vehicles, key=lambda v: (v.t_arrive, v.veh_id)))
    for v in ordered:
        # Validate route continuity in network
        for lid in v.route_lane_ids:
            if lid not in network.lanes:
                raise ValueError(f"Vehicle {v.veh_id}: unknown lane {lid!r} in network {network.name!r}.")
        for k in range(len(v.route_lane_ids) - 1):
            if network.movement_between(v.route_lane_ids[k], v.route_lane_ids[k + 1]) is None:
                raise ValueError(
                    f"Vehicle {v.veh_id}: disconnected route {v.route_lane_ids[k]!r}->{v.route_lane_ids[k + 1]!r}."
                )
    dur = float(duration_s) if duration_s is not None else (
        max((v.t_arrive for v in ordered), default=0.0) + 1.0
    )
    rate = len(ordered) / max(dur, 1e-6)
    return DemandCohort(
        network_name=network.name,
        seed=int(seed),
        duration_s=dur,
        arrival_rate_veh_per_s=rate,
        vehicles=ordered,
        cohort_sha256=compute_cohort_sha256(ordered),
    )


def generate_random_demand(
    network: RoadNetwork,
    seed: int,
    duration_s: float,
    arrival_rate_veh_per_s: float,
    *,
    length_m: float = 4.5,
    width_m: float = 1.85,
    v_max_mps: float | None = None,
    a_max_mps2: float = 2.8,
    a_min_mps2: float = -5.5,
    j_max_mps3: float = 4.0,
    mu_lat: float = 0.65,
    wheelbase_m: float = 2.75,
    per_entry_weights: Mapping[str, float] | None = None,
    min_route_lanes: int = 2,
) -> DemandCohort:
    """Generate an unbiased exogenous Poisson O-D arrival cohort across all perimeter entries.

    Routes are pre-determined at initialization by uniformly sampling valid perimeter
    `(origin_lane, exit_lane)` pairs and choosing an unbiased shortest simple path (with
    random tie-breaking across equal-length Manhattan routes).
    """
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}.")
    if arrival_rate_veh_per_s < 0.0:
        raise ValueError(f"arrival_rate_veh_per_s must be >= 0, got {arrival_rate_veh_per_s}.")

    rng = np.random.default_rng(int(seed))
    eff_v_max = float(v_max_mps) if v_max_mps is not None else float(network.max_speed_limit_mps)

    # Precompute valid reachable exit lanes for every perimeter entry lane
    valid_exits_by_entry: dict[str, list[str]] = {}
    for ent_id in network.entry_lane_ids:
        ent_lane = network.lanes[ent_id]
        exits: list[str] = []
        for ext_id in network.exit_lane_ids:
            ext_lane = network.lanes[ext_id]
            # Exclude immediate back-out reversal to the exact same fringe node
            if ext_lane.to_junction == ent_lane.from_junction:
                continue
            path = network.shortest_lane_path(ent_id, ext_id)
            if path is not None and len(path) >= min_route_lanes:
                exits.append(ext_id)
        if exits:
            valid_exits_by_entry[ent_id] = sorted(exits)

    valid_entries = sorted(valid_exits_by_entry.keys())
    if not valid_entries:
        raise ValueError(f"Network {network.name!r} has no valid entry->exit O-D pairs.")

    if per_entry_weights is not None:
        raw_w = np.array([max(0.0, float(per_entry_weights.get(eid, 1.0))) for eid in valid_entries], dtype=np.float64)
        if float(raw_w.sum()) <= 0.0:
            raise ValueError("per_entry_weights must have positive total weight.")
        entry_probs = raw_w / raw_w.sum()
    else:
        entry_probs = np.full(len(valid_entries), 1.0 / len(valid_entries), dtype=np.float64)

    # Sample exogenous homogeneous Poisson arrival timestamps in [0, duration_s)
    arrivals: list[float] = []
    if arrival_rate_veh_per_s > 0.0:
        t_cur = float(rng.exponential(1.0 / arrival_rate_veh_per_s))
        while t_cur < duration_s:
            arrivals.append(round(t_cur, 6))
            t_cur += float(rng.exponential(1.0 / arrival_rate_veh_per_s))

    specs: list[VehicleSpec] = []
    for idx, t_arr in enumerate(arrivals):
        ent_idx = int(rng.choice(len(valid_entries), p=entry_probs))
        origin_id = valid_entries[ent_idx]
        cand_exits = valid_exits_by_entry[origin_id]
        dest_id = cand_exits[int(rng.integers(0, len(cand_exits)))]

        route_lanes = network.shortest_lane_path(origin_id, dest_id, rng=rng)
        if route_lanes is None:
            # Fallback deterministic shortest path (guaranteed non-None by precheck)
            route_lanes = network.shortest_lane_path(origin_id, dest_id)
        assert route_lanes is not None

        route_edges = tuple(network.lanes[lid].edge_id for lid in route_lanes)
        specs.append(
            VehicleSpec(
                veh_id=f"veh_{idx:05d}",
                t_arrive=t_arr,
                origin_lane_id=origin_id,
                dest_lane_id=dest_id,
                route_lane_ids=route_lanes,
                route_edges=route_edges,
                length_m=float(length_m),
                width_m=float(width_m),
                v_max_mps=eff_v_max,
                a_max_mps2=float(a_max_mps2),
                a_min_mps2=float(a_min_mps2),
                j_max_mps3=float(j_max_mps3),
                mu_lat=float(mu_lat),
                wheelbase_m=float(wheelbase_m),
            )
        )

    ordered = tuple(sorted(specs, key=lambda v: (v.t_arrive, v.veh_id)))
    return DemandCohort(
        network_name=network.name,
        seed=int(seed),
        duration_s=float(duration_s),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
        vehicles=ordered,
        cohort_sha256=compute_cohort_sha256(ordered),
    )


__all__ = [
    "DemandCohort",
    "VehicleSpec",
    "compute_cohort_sha256",
    "generate_random_demand",
    "make_custom_demand",
    "verify_cohort_parity",
]
