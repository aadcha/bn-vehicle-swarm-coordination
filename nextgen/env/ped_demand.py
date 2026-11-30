"""Exogenous crosswalk pedestrian demand generator and SHA-256 cohort parity."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Literal

import numpy as np

from nextgen.env.crosswalk import (
    DEFAULT_CROSSWALK_LAT_BAND_M,
    DEFAULT_PED_RADIUS_M,
    crosswalk_geometry,
)
from nextgen.env.network import Crosswalk, Junction, RoadNetwork

DEFAULT_PED_CURB_APPROACH_S: float = 1.5
DEFAULT_PED_CURB_WAIT_S: float = 0.5
DEFAULT_PED_SPEED_MIN_MPS: float = 1.2
DEFAULT_PED_SPEED_MAX_MPS: float = 1.6
DEFAULT_PED_SPEED_MEAN_MPS: float = 1.4
DEFAULT_PED_SPEED_STD_MPS: float = 0.12
DEFAULT_PED_FDW_SPEED_MPS: float = 1.2


@dataclass(frozen=True)
class PedestrianSpec:
    """Immutable exogenous specification for one crosswalk pedestrian arrival."""

    ped_id: str
    t_arrive: float
    junction_id: str
    crosswalk_id: str
    direction: Literal[1, -1]
    v_walk_mps: float = DEFAULT_PED_SPEED_MEAN_MPS
    radius_m: float = DEFAULT_PED_RADIUS_M
    curb_approach_s: float = DEFAULT_PED_CURB_APPROACH_S
    curb_wait_s: float = DEFAULT_PED_CURB_WAIT_S
    lat_offset_m: float = 0.0
    platoon_id: int = 0

    def __post_init__(self) -> None:
        if self.t_arrive < 0.0:
            raise ValueError(
                f"Pedestrian {self.ped_id}: t_arrive must be >= 0, got {self.t_arrive}."
            )
        if self.direction not in (1, -1):
            raise ValueError(
                f"Pedestrian {self.ped_id}: direction must be +1 or -1, got {self.direction}."
            )
        if self.v_walk_mps <= 0.0:
            raise ValueError(
                f"Pedestrian {self.ped_id}: v_walk_mps must be > 0, got {self.v_walk_mps}."
            )
        if self.radius_m <= 0.0:
            raise ValueError(
                f"Pedestrian {self.ped_id}: radius_m must be > 0, got {self.radius_m}."
            )
        if self.curb_approach_s < 0.0 or self.curb_wait_s < 0.0:
            raise ValueError(
                f"Pedestrian {self.ped_id}: curb_approach_s and curb_wait_s must be >= 0."
            )


def compute_ped_cohort_sha256(pedestrians: Sequence[PedestrianSpec]) -> str:
    """Compute canonical deterministic SHA-256 hash over all exogenous pedestrian specs."""
    canonical = [
        [
            p.ped_id,
            round(float(p.t_arrive), 6),
            str(p.junction_id),
            str(p.crosswalk_id),
            int(p.direction),
            round(float(p.v_walk_mps), 4),
            round(float(p.radius_m), 4),
            round(float(p.curb_approach_s), 4),
            round(float(p.curb_wait_s), 4),
            round(float(p.lat_offset_m), 4),
            int(p.platoon_id),
        ]
        for p in pedestrians
    ]
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class PedestrianCohort:
    """Pre-determined, SHA-256-verified exogenous pedestrian arrival stream."""

    network_name: str
    seed: int
    duration_s: float
    arrival_rate_per_junction_s: float
    pedestrians: tuple[PedestrianSpec, ...]
    ped_cohort_sha256: str

    def verify_integrity(self) -> bool:
        return compute_ped_cohort_sha256(self.pedestrians) == self.ped_cohort_sha256


def verify_ped_cohort_parity(cohort_a: PedestrianCohort, cohort_b: PedestrianCohort) -> bool:
    """Return True iff both pedestrian cohorts are intact and share the same SHA-256 digest."""
    return (
        cohort_a.verify_integrity()
        and cohort_b.verify_integrity()
        and cohort_a.ped_cohort_sha256 == cohort_b.ped_cohort_sha256
    )


def _sample_truncated_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    lo: float,
    hi: float,
) -> float:
    for _ in range(16):
        val = float(rng.normal(mean, std))
        if lo <= val <= hi:
            return val
    return float(max(lo, min(hi, rng.uniform(lo, hi))))


def make_custom_pedestrian_demand(
    network: RoadNetwork,
    pedestrians: Sequence[PedestrianSpec],
    *,
    seed: int = 0,
    duration_s: float | None = None,
) -> PedestrianCohort:
    """Build a verified `PedestrianCohort` from explicit `PedestrianSpec` entries."""
    cw_by_id: dict[str, Crosswalk] = {
        cw.crosswalk_id: cw for j in network.junctions.values() for cw in j.crosswalks
    }
    ordered = tuple(sorted(pedestrians, key=lambda p: (p.t_arrive, p.ped_id)))
    for p in ordered:
        if p.junction_id not in network.junctions:
            raise ValueError(f"Pedestrian {p.ped_id}: unknown junction {p.junction_id!r}.")
        cw = cw_by_id.get(p.crosswalk_id)
        if cw is None:
            raise ValueError(f"Pedestrian {p.ped_id}: unknown crosswalk {p.crosswalk_id!r}.")
        if cw.junction_id != p.junction_id:
            raise ValueError(
                f"Pedestrian {p.ped_id}: crosswalk {p.crosswalk_id!r} belongs to "
                f"{cw.junction_id!r}, not {p.junction_id!r}."
            )
    dur = (
        float(duration_s)
        if duration_s is not None
        else max((p.t_arrive for p in ordered), default=0.0) + 1.0
    )
    n_junc = max(1, sum(1 for j in network.junctions.values() if j.crosswalks))
    rate = len(ordered) / max(dur * n_junc, 1e-6)
    return PedestrianCohort(
        network_name=network.name,
        seed=int(seed),
        duration_s=dur,
        arrival_rate_per_junction_s=rate,
        pedestrians=ordered,
        ped_cohort_sha256=compute_ped_cohort_sha256(ordered),
    )


def generate_pedestrian_demand(
    network: RoadNetwork,
    seed: int,
    duration_s: float,
    arrival_rate_per_junction_s: float = 0.12,
    *,
    ped_radius_m: float = DEFAULT_PED_RADIUS_M,
    v_walk_mean_mps: float = DEFAULT_PED_SPEED_MEAN_MPS,
    v_walk_std_mps: float = DEFAULT_PED_SPEED_STD_MPS,
    v_walk_min_mps: float = DEFAULT_PED_SPEED_MIN_MPS,
    v_walk_max_mps: float = DEFAULT_PED_SPEED_MAX_MPS,
    curb_approach_s: float = DEFAULT_PED_CURB_APPROACH_S,
    curb_wait_s: float = DEFAULT_PED_CURB_WAIT_S,
    platoon_probs: tuple[float, float, float] = (0.65, 0.25, 0.10),
    intersections_only: bool = True,
    min_crosswalk_len_m: float = 0.5,
) -> PedestrianCohort:
    """Generate deterministic SHA-256-verified individual and small-platoon crosswalk arrivals."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}.")
    if arrival_rate_per_junction_s < 0.0:
        raise ValueError(
            f"arrival_rate_per_junction_s must be >= 0, got {arrival_rate_per_junction_s}."
        )

    def _valid_cws(junc: Junction) -> list[Crosswalk]:
        out = [cw for cw in junc.crosswalks if crosswalk_geometry(cw)[6] >= min_crosswalk_len_m]
        return sorted(out, key=lambda c: c.crosswalk_id)

    junc_cws: list[tuple[str, list[Crosswalk]]] = []
    cand_juncs = network.intersections if intersections_only else list(network.junctions.values())
    for j in sorted(cand_juncs, key=lambda x: x.junction_id):
        cws = _valid_cws(j)
        if cws:
            junc_cws.append((j.junction_id, cws))
    if not junc_cws and intersections_only:
        for j in sorted(network.junctions.values(), key=lambda x: x.junction_id):
            cws = _valid_cws(j)
            if cws:
                junc_cws.append((j.junction_id, cws))

    if not junc_cws or arrival_rate_per_junction_s == 0.0:
        return PedestrianCohort(
            network_name=network.name,
            seed=int(seed),
            duration_s=float(duration_s),
            arrival_rate_per_junction_s=float(arrival_rate_per_junction_s),
            pedestrians=(),
            ped_cohort_sha256=compute_ped_cohort_sha256(()),
        )

    p_arr = np.asarray(platoon_probs, dtype=np.float64)
    p_arr = p_arr / max(1e-12, float(p_arr.sum()))
    sizes = np.arange(1, len(p_arr) + 1, dtype=np.int64)
    expected_platoon_size = float(np.dot(sizes, p_arr))
    platoon_rate_per_junc = float(arrival_rate_per_junction_s) / max(1e-6, expected_platoon_size)

    # Decorrelate from vehicle demand RNG when callers reuse the same episode seed
    rng = np.random.default_rng(int(seed) + 791_937)

    raw_specs: list[PedestrianSpec] = []
    platoon_counter = 0

    for jid, cws in junc_cws:
        t_cur = float(rng.exponential(1.0 / platoon_rate_per_junc))
        while t_cur < duration_s:
            cw = cws[int(rng.integers(0, len(cws)))]
            direction: Literal[1, -1] = 1 if int(rng.integers(0, 2)) == 0 else -1
            k_sz = int(rng.choice(sizes, p=p_arr))
            base_v = _sample_truncated_normal(
                rng, v_walk_mean_mps, v_walk_std_mps, v_walk_min_mps, v_walk_max_mps
            )
            max_lat = min(DEFAULT_CROSSWALK_LAT_BAND_M, 0.25 * max(0.0, float(cw.width_m)))

            if k_sz == 1:
                lat_vals = [float(rng.uniform(-0.5 * max_lat, 0.5 * max_lat))]
            else:
                lat_vals = np.linspace(-max_lat, max_lat, k_sz).tolist()

            for m_idx in range(k_sz):
                jitter = 0.0 if m_idx == 0 else float(rng.uniform(0.0, 0.20))
                t_m = round(min(duration_s - 1e-4, t_cur + jitter), 6)
                v_m = float(
                    max(v_walk_min_mps, min(v_walk_max_mps, base_v + float(rng.normal(0.0, 0.04))))
                )
                raw_specs.append(
                    PedestrianSpec(
                        ped_id="",  # assigned canonically after global timestamp sort
                        t_arrive=t_m,
                        junction_id=jid,
                        crosswalk_id=cw.crosswalk_id,
                        direction=direction,
                        v_walk_mps=round(v_m, 4),
                        radius_m=float(ped_radius_m),
                        curb_approach_s=float(curb_approach_s),
                        curb_wait_s=float(curb_wait_s),
                        lat_offset_m=round(float(lat_vals[m_idx]), 4),
                        platoon_id=platoon_counter,
                    )
                )
            platoon_counter += 1
            t_cur += float(rng.exponential(1.0 / platoon_rate_per_junc))

    raw_specs.sort(
        key=lambda p: (p.t_arrive, p.junction_id, p.crosswalk_id, p.platoon_id, p.lat_offset_m)
    )
    ordered = tuple(
        PedestrianSpec(
            ped_id=f"ped_{idx:05d}",
            t_arrive=p.t_arrive,
            junction_id=p.junction_id,
            crosswalk_id=p.crosswalk_id,
            direction=p.direction,
            v_walk_mps=p.v_walk_mps,
            radius_m=p.radius_m,
            curb_approach_s=p.curb_approach_s,
            curb_wait_s=p.curb_wait_s,
            lat_offset_m=p.lat_offset_m,
            platoon_id=p.platoon_id,
        )
        for idx, p in enumerate(raw_specs)
    )
    return PedestrianCohort(
        network_name=network.name,
        seed=int(seed),
        duration_s=float(duration_s),
        arrival_rate_per_junction_s=float(arrival_rate_per_junction_s),
        pedestrians=ordered,
        ped_cohort_sha256=compute_ped_cohort_sha256(ordered),
    )


__all__ = [
    "DEFAULT_PED_CURB_APPROACH_S",
    "DEFAULT_PED_CURB_WAIT_S",
    "DEFAULT_PED_FDW_SPEED_MPS",
    "DEFAULT_PED_SPEED_MAX_MPS",
    "DEFAULT_PED_SPEED_MEAN_MPS",
    "DEFAULT_PED_SPEED_MIN_MPS",
    "DEFAULT_PED_SPEED_STD_MPS",
    "PedestrianCohort",
    "PedestrianSpec",
    "compute_ped_cohort_sha256",
    "generate_pedestrian_demand",
    "make_custom_pedestrian_demand",
    "verify_ped_cohort_parity",
]
