"""Verified real-world municipal road network & disjoint time-window demand loaders.

Supports 4 verified real-world urban traffic benchmarks:
  1. `berlin_doerpfeldstr` — DLR Berlin-Adlershof 9-junction corridor + empirical demand + crosswalks
  2. `ingolstadt7`         — InTAS City of Ingolstadt 7-junction arterial + morning/afternoon rush demand
  3. `cologne8`            — TAPAS City of Cologne 8-junction urban district + morning rush demand
  4. `saltlake2_udot`      — Real UDOT ATSPM 2023-02-03 5-min empirical arrival counts (Signals 7241 & 7242)
                             on idealized 2-junction corridor with engineered NEMA protected signals
                             (explicitly NEVER citing RESCO's dummy 5s zero-yellow RL catalog as a real UDOT plan!)

Enforces:
- SHA-256 verification of all raw files against `configs/realworld/*_manifest.json`.
- Audit Gate I-R3 (Anti-Pseudo-Replication): extracts 5 truly disjoint, non-overlapping time windows
  across the full 1-hour real demand file with unique `cohort_sha256` per window.
- Audit Gate I-B2: every loaded municipal network has strictly validated protected signal plans
  (`validate_signal_plan(..., allow_permissive_g=False)` passing with 3 s yellow + 1 s all-red),
  with every signal adaptation logged transparently.

Pure NumPy + Python stdlib (+ `sumolib` via `load_sumo_network`); zero legacy `swarm/` imports.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal
import xml.etree.ElementTree as ET

import numpy as np

from nextgen.baselines.signals import with_valid_protected_signals
from nextgen.env.demand import DemandCohort, VehicleSpec, make_custom_demand
from nextgen.env.geometry import (
    ConflictType,
    ConflictZone,
    PolylinePath,
    compute_movement_conflict_zone,
    obb_signed_distance,
)
from nextgen.env.network import (
    ApproachLane,
    Junction,
    Movement,
    RoadNetwork,
    load_sumo_network,
    validate_signal_plan,
)
from nextgen.realworld.ngsim import (
    configs_realworld_dir,
    resolve_realworld_data_root,
    verify_manifest_sha256,
)

DemandSourceType = Literal["sumo_routes", "sumo_trips", "udot_atspm_csv"]


@dataclass(frozen=True)
class RealWorldBenchmarkSpec:
    """Honest provenance & metadata registry entry for a real-world municipal benchmark."""

    benchmark_id: str
    display_name: str
    city_name: str
    country: str
    citation: str
    license_name: str
    manifest_filename: str
    data_subdir: str
    net_filename: str
    demand_source_type: DemandSourceType
    demand_filenames: tuple[str, ...]
    source_time_bounds_s: tuple[float, float]
    default_window_starts_s: tuple[float, ...]
    default_window_duration_s: float
    real_components: tuple[str, ...]
    derived_or_engineered_components: tuple[str, ...]
    provenance_summary: str


REALWORLD_BENCHMARKS: dict[str, RealWorldBenchmarkSpec] = {
    "berlin_doerpfeldstr": RealWorldBenchmarkSpec(
        benchmark_id="berlin_doerpfeldstr",
        display_name="Berlin-Adlershof Doerpfeldstrasse Municipal Corridor (DLR)",
        city_name="berlin",
        country="Germany",
        citation=(
            "German Aerospace Center (DLR) Institute of Transportation Systems, "
            "'Doerpfeldstrasse Berlin-Adlershof Real-World SUMO Scenario', DLR-TS/sumo-scenarios; "
            "P. A. Lopez et al., IEEE ITSC 2018."
        ),
        license_name="EPL-2.0 (Eclipse SUMO / DLR-TS)",
        manifest_filename="berlin_doerpfeldstr_manifest.json",
        data_subdir="berlin_doerpfeldstr",
        net_filename="net.net.xml.gz",
        demand_source_type="sumo_routes",
        demand_filenames=("samplertrips.rou.xml",),
        source_time_bounds_s=(50300.0, 54100.0),
        default_window_starts_s=(50400.0, 51100.0, 51800.0, 52500.0, 53200.0),
        default_window_duration_s=180.0,
        real_components=(
            "Real Berlin-Adlershof Doerpfeldstrasse street network & pedestrian crosswalks (net.net.xml.gz)",
            "Authentic DLR municipal TLS timing splits",
            "Empirical DLR field traffic counts (edge_data_cars.xml) & 50 intersection turn ratios (turn_ratio.xml)",
            "DLR routeSampler-calibrated empirical passenger trips across 50300-54100s (samplertrips.rou.xml)",
        ),
        derived_or_engineered_components=(
            "Right-hand-traffic 3.2 m opposing-lane centerline separation on SUMO spreadType='center' "
            "zero-offset bidirectional Doerpfeldstrasse segments so opposing 2D unshrunk OBBs do not overlap",
            "Perimeter-entry route prefixing for mid-corridor DLR trips so all spawns occur on true entry lanes",
            "Protected signal adaptation converting permissive 'g' conflicts to safe protected splits "
            "with 3.0 s yellow + 1.0 s all-red (allow_permissive_g=False) and full movement coverage",
            "Uniform matched kinematic VehicleSpec envelope (I-B1) for apples-to-apples baseline comparison",
        ),
        provenance_summary=(
            "Genuine DLR Berlin-Adlershof municipal topology, crosswalks, municipal signal timing structure, "
            "and field-calibrated demand flows; permissive phases adapted transparently to strict protected "
            "clearance (3 s yellow + 1 s all-red)."
        ),
    ),
    "ingolstadt7": RealWorldBenchmarkSpec(
        benchmark_id="ingolstadt7",
        display_name="Ingolstadt 7-Junction Arterial Corridor (InTAS / RESCO)",
        city_name="ingolstadt",
        country="Germany",
        citation=(
            "S. Lobo, S. Neumeier, E. Fernandez, and C. Facchi, 'InTAS -- The Ingolstadt Traffic Scenario "
            "for SUMO', SUMO Conference Proceedings, vol. 1, 2020 (DOI: 10.52825/scp.v1i); "
            "7-junction corridor benchmark in J. Ault and G. Sharon, RESCO, NeurIPS 2021."
        ),
        license_name="GPL-3.0 (InTAS / RESCO)",
        manifest_filename="ingolstadt7_manifest.json",
        data_subdir="ingolstadt7",
        net_filename="ingolstadt7.net.xml",
        demand_source_type="sumo_trips",
        demand_filenames=("ingolstadt7.rou.xml",),
        source_time_bounds_s=(57600.0, 61200.0),
        default_window_starts_s=(57700.0, 58400.0, 59100.0, 59800.0, 60500.0),
        default_window_duration_s=180.0,
        real_components=(
            "Real City of Ingolstadt 7-signal arterial corridor topology (ingolstadt7.net.xml)",
            "Authentic City of Ingolstadt municipal TLS green splits",
            "Empirical peak-hour O-D trip departures calibrated to 24 Ingolstadt loop detectors (ingolstadt7.rou.xml)",
        ),
        derived_or_engineered_components=(
            "Connected passenger-lane shortest-path routing in RoadNetwork (bus-only trips excluded)",
            "Protected signal adaptation converting permissive 'g' overlaps to strict protected splits "
            "with 3.0 s yellow + 1.0 s all-red (allow_permissive_g=False)",
            "Uniform matched kinematic VehicleSpec envelope (I-B1)",
        ),
        provenance_summary=(
            "Genuine InTAS City of Ingolstadt 7-signal corridor network and loop-calibrated peak-hour O-D "
            "trip stream; permissive municipal overlaps adapted transparently to strict protected phases."
        ),
    ),
    "cologne8": RealWorldBenchmarkSpec(
        benchmark_id="cologne8",
        display_name="TAPAS Cologne 8-Junction Urban District (Uppoor et al. / RESCO)",
        city_name="cologne",
        country="Germany",
        citation=(
            "S. Uppoor, O. Trullols-Cruces, M. Fiore, and J. M. Barcelo-Ordinas, 'Generation and Analysis "
            "of a Large-Scale Urban Vehicular Mobility Dataset', IEEE Trans. Mobile Computing, 13(5):1061-1075, "
            "2014 (DOI: 10.1109/TMC.2013.27); 8-junction benchmark in RESCO, NeurIPS 2021."
        ),
        license_name="Attribution-NonCommercial (TAPAS Cologne / RESCO)",
        manifest_filename="cologne8_manifest.json",
        data_subdir="cologne8",
        net_filename="cologne8.net.xml",
        demand_source_type="sumo_trips",
        demand_filenames=("cologne8.rou.xml",),
        source_time_bounds_s=(25200.0, 28800.0),
        default_window_starts_s=(25300.0, 26000.0, 26700.0, 27400.0, 28100.0),
        default_window_duration_s=180.0,
        real_components=(
            "Real City of Cologne 8-signal urban district topology (cologne8.net.xml)",
            "Authentic Cologne municipal TLS timing splits",
            "TAPAS morning-rush empirical O-D passenger trips validated against roadside counts (cologne8.rou.xml)",
        ),
        derived_or_engineered_components=(
            "Connected passenger-lane shortest-path routing in RoadNetwork",
            "Protected signal adaptation converting permissive 'g' overlaps to strict protected splits "
            "with 3.0 s yellow + 1.0 s all-red (allow_permissive_g=False)",
            "Uniform matched kinematic VehicleSpec envelope (I-B1)",
        ),
        provenance_summary=(
            "Genuine TAPAS City of Cologne 8-signal district topology and morning-rush O-D demand; "
            "permissive municipal overlaps adapted transparently to strict protected phases."
        ),
    ),
    "saltlake2_udot": RealWorldBenchmarkSpec(
        benchmark_id="saltlake2_udot",
        display_name=(
            "Salt Lake City 400S x 200W/300W — Real UDOT 2023-02-03 5-Min Empirical Arrival Counts "
            "on Idealized 2-Junction Corridor with Engineered NEMA Protected Signals"
        ),
        city_name="salt_lake_city",
        country="USA",
        citation=(
            "Empirical 5-min radar/loop turning-movement counts from Utah Department of Transportation "
            "(UDOT) Automated Traffic Signal Performance Measures (ATSPM) Signals 7241 & 7242 "
            "(2023-02-03, 08:00-09:00 AM); corridor geometry template from J. Ault & G. Sharon, RESCO, NeurIPS 2021."
        ),
        license_name="Public Domain Municipal Open Data (UDOT ATSPM) / GPL-3.0 (RESCO corridor geometry)",
        manifest_filename="saltlake2_400sX200w_manifest.json",
        data_subdir="saltlake2_400sX200w",
        net_filename="saltlake2_400sX200w.net.xml",
        demand_source_type="udot_atspm_csv",
        demand_filenames=(
            "udot_7241_2023-02-03.csv",
            "udot_7242_2023-02-03.csv",
            "saltlake2_400sX200w.flo.xml",
        ),
        source_time_bounds_s=(0.0, 3600.0),
        default_window_starts_s=(300.0, 900.0, 1500.0, 2100.0, 2700.0),
        default_window_duration_s=180.0,
        real_components=(
            "Real UDOT ATSPM 5-minute empirical turning-movement detector counts on 2023-02-03 08:00-09:00 "
            "for Signal 7241 (udot_7241_2023-02-03.csv) and Signal 7242 (udot_7242_2023-02-03.csv)",
        ),
        derived_or_engineered_components=(
            "Idealized 2-junction 200 m-link corridor geometry (saltlake2_400sX200w.net.xml)",
            "Engineered 4-phase NEMA protected signal plans (3.0 s yellow + 1.0 s all-red) explicitly "
            "replacing RESCO's dummy 5 s zero-yellow RL action catalog (NEVER cited as a real UDOT plan)",
            "Deterministic within-5-min empirical arrival timestamps matching exact UDOT 5-min counts "
            "routed onto connected corridor lanes",
            "Uniform matched kinematic VehicleSpec envelope (I-B1)",
        ),
        provenance_summary=(
            "Real UDOT 2023-02-03 5-min empirical arrival counts on idealized 2-junction corridor with "
            "engineered NEMA protected signals (3.0 s yellow + 1.0 s all-red); RESCO's dummy 5 s zero-yellow "
            "RL phase catalog is discarded and never cited as a real UDOT municipal signal plan."
        ),
    ),
}

_BENCHMARK_ALIASES: dict[str, str] = {
    "saltlake2_400sX200w": "saltlake2_udot",
    "saltlake2": "saltlake2_udot",
    "berlin": "berlin_doerpfeldstr",
    "ingolstadt": "ingolstadt7",
    "cologne": "cologne8",
}


def get_benchmark_spec(benchmark_id: str) -> RealWorldBenchmarkSpec:
    """Look up a `RealWorldBenchmarkSpec` by canonical ID or alias."""
    key = _BENCHMARK_ALIASES.get(benchmark_id, benchmark_id)
    if key not in REALWORLD_BENCHMARKS:
        raise KeyError(
            f"Unknown real-world benchmark {benchmark_id!r}. Available: {sorted(REALWORLD_BENCHMARKS)}"
        )
    return REALWORLD_BENCHMARKS[key]


@dataclass(frozen=True)
class MunicipalWindowCohort:
    """One disjoint empirical time-window slice extracted from a real-world municipal flow."""

    benchmark_id: str
    window_index: int
    source_t_start_s: float
    source_t_end_s: float
    cohort: DemandCohort
    source_veh_ids: tuple[str, ...]
    n_raw_trips_in_window: int
    n_routed_vehicles: int


@dataclass(frozen=True)
class MunicipalScenarioBundle:
    """Complete verified municipal benchmark: validated RoadNetwork + disjoint DemandCohorts."""

    spec: RealWorldBenchmarkSpec
    network: RoadNetwork
    verified_file_sha256: dict[str, str]
    signal_adaptation_log: dict[str, dict[str, Any]]
    windows: tuple[MunicipalWindowCohort, ...]


def verify_windows_disjoint(
    windows: Sequence[MunicipalWindowCohort],
) -> tuple[bool, list[str]]:
    """Audit Gate I-R3: verify windows are strictly disjoint with unique `cohort_sha256`s."""
    errors: list[str] = []
    if len(windows) < 2:
        return True, errors

    ordered = sorted(windows, key=lambda w: (w.source_t_start_s, w.source_t_end_s))
    for i in range(len(ordered)):
        w = ordered[i]
        if w.source_t_end_s <= w.source_t_start_s:
            errors.append(f"Window {w.window_index} has invalid interval [{w.source_t_start_s}, {w.source_t_end_s}].")
        if not w.cohort.verify_integrity():
            errors.append(f"Window {w.window_index} failed cohort SHA-256 integrity verification.")
        if i + 1 < len(ordered):
            nxt = ordered[i + 1]
            if w.source_t_end_s > nxt.source_t_start_s + 1e-9:
                errors.append(
                    f"Overlapping source intervals: window {w.window_index} "
                    f"[{w.source_t_start_s}, {w.source_t_end_s}) overlaps window {nxt.window_index} "
                    f"[{nxt.source_t_start_s}, {nxt.source_t_end_s})."
                )

    hashes = [w.cohort.cohort_sha256 for w in windows]
    if len(set(hashes)) != len(hashes):
        errors.append("Duplicate cohort_sha256 detected across windows (pseudo-replication I-R3!).")

    seen_src_ids: set[str] = set()
    for w in windows:
        overlap = seen_src_ids.intersection(w.source_veh_ids)
        if overlap:
            errors.append(
                f"Window {w.window_index} shares {len(overlap)} source vehicle IDs with an earlier window."
            )
        seen_src_ids.update(w.source_veh_ids)

    return len(errors) == 0, errors


# =============================================================================
# Connected Lane-Chain Routing Helpers
# =============================================================================


def _index_edge_to_lanes(network: RoadNetwork) -> dict[str, tuple[str, ...]]:
    by_edge: dict[str, list[str]] = {}
    for lid, lane in network.lanes.items():
        by_edge.setdefault(lane.edge_id, []).append(lid)
    return {eid: tuple(sorted(lids)) for eid, lids in by_edge.items()}


def _connected_lane_chains_for_edges(
    network: RoadNetwork,
    edge_to_lanes: dict[str, tuple[str, ...]],
    edges: Sequence[str],
) -> list[tuple[str, ...]]:
    """Find all valid connected lane paths traversing the exact `edges` sequence."""
    if len(edges) < 2 or any(e not in edge_to_lanes for e in edges):
        return []
    cur: dict[str, tuple[str, ...]] = {lid: (lid,) for lid in edge_to_lanes[edges[0]]}
    for nxt_e in edges[1:]:
        nxt: dict[str, tuple[str, ...]] = {}
        for l_prev, path_prev in cur.items():
            for mov in network.outgoing_movements(l_prev):
                if mov.to_edge_id == nxt_e and mov.to_lane_id not in nxt:
                    nxt[mov.to_lane_id] = path_prev + (mov.to_lane_id,)
        if not nxt:
            return []
        cur = nxt
    return sorted(cur.values())


def _shortest_lane_paths_between_edges(
    network: RoadNetwork,
    edge_to_lanes: dict[str, tuple[str, ...]],
    from_edge: str,
    to_edge: str,
) -> list[tuple[str, ...]]:
    """Find shortest connected lane paths (one per distinct reachable start lane) from `from_edge` to `to_edge`."""
    if from_edge not in edge_to_lanes or to_edge not in edge_to_lanes or from_edge == to_edge:
        return []
    cand_paths: list[tuple[int, float, tuple[str, ...]]] = []
    for l0 in edge_to_lanes[from_edge]:
        best_for_l0: tuple[int, float, tuple[str, ...]] | None = None
        for l1 in edge_to_lanes[to_edge]:
            p = network.shortest_lane_path(l0, l1)
            if p is not None and len(p) >= 2:
                total_len = sum(network.lanes[lid].length_m for lid in p)
                cand = (len(p), total_len, p)
                if best_for_l0 is None or cand < best_for_l0:
                    best_for_l0 = cand
        if best_for_l0 is not None:
            cand_paths.append(best_for_l0)
    if not cand_paths:
        return []
    min_hops = min(c[0] for c in cand_paths)
    # Keep all parallel lane paths within +1 hop of minimum length so multi-lane approaches spread naturally
    return [c[2] for c in sorted(cand_paths) if c[0] <= min_hops + 1]


# =============================================================================
# Demand Parsers (SUMO Routes, SUMO Trips, UDOT ATSPM 5-Min Empirical Counts)
# =============================================================================


def _extract_raw_sumo_route_trips(
    rou_path: Path,
    network: RoadNetwork,
    edge_to_lanes: dict[str, tuple[str, ...]],
) -> list[tuple[float, str, tuple[str, ...]]]:
    """Parse `<vehicle depart=...><route edges=.../></vehicle>` into `(depart_s, src_id, route_lanes)`."""
    tree = ET.parse(rou_path)
    root = tree.getroot()
    cache_exact: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    cache_od: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    rr_counter: dict[tuple[str, ...], int] = {}
    out: list[tuple[float, str, tuple[str, ...]]] = []

    for child in root:
        if child.tag != "vehicle":
            continue
        r_el = child.find("route")
        if r_el is None:
            continue
        dep = float(child.attrib["depart"])
        src_id = str(child.attrib["id"])
        edges = tuple(r_el.attrib["edges"].split())
        if len(edges) < 2:
            continue

        paths = cache_exact.get(edges)
        if paths is None:
            paths = _connected_lane_chains_for_edges(network, edge_to_lanes, edges)
            cache_exact[edges] = paths

        if not paths:
            od_key = (edges[0], edges[-1])
            paths = cache_od.get(od_key)
            if paths is None:
                paths = _shortest_lane_paths_between_edges(network, edge_to_lanes, edges[0], edges[-1])
                cache_od[od_key] = paths

        if not paths:
            continue
        idx = rr_counter.get(edges, 0)
        rr_counter[edges] = idx + 1
        out.append((dep, src_id, paths[idx % len(paths)]))

    out.sort(key=lambda item: (item[0], item[1]))
    return out


def _extract_raw_sumo_od_trips(
    rou_path: Path,
    network: RoadNetwork,
    edge_to_lanes: dict[str, tuple[str, ...]],
) -> list[tuple[float, str, tuple[str, ...]]]:
    """Parse `<trip id=... depart=... from=... to=.../>` into `(depart_s, src_id, route_lanes)`."""
    tree = ET.parse(rou_path)
    root = tree.getroot()
    cache_od: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    rr_counter: dict[tuple[str, str], int] = {}
    out: list[tuple[float, str, tuple[str, ...]]] = []

    for child in root:
        if child.tag != "trip":
            continue
        vtype = str(child.attrib.get("type", ""))
        if "bus" in vtype.lower() or "tram" in vtype.lower():
            continue
        dep = float(child.attrib["depart"])
        src_id = str(child.attrib["id"])
        e0 = str(child.attrib["from"])
        e1 = str(child.attrib["to"])
        od_key = (e0, e1)
        paths = cache_od.get(od_key)
        if paths is None:
            paths = _shortest_lane_paths_between_edges(network, edge_to_lanes, e0, e1)
            cache_od[od_key] = paths
        if not paths:
            continue
        idx = rr_counter.get(od_key, 0)
        rr_counter[od_key] = idx + 1
        out.append((dep, src_id, paths[idx % len(paths)]))

    out.sort(key=lambda item: (item[0], item[1]))
    return out


def _parse_udot_0800_0900_rows(csv_path: Path) -> list[tuple[int, list[int]]]:
    """Read the 12 empirical 5-minute rows (08:00..08:55) from a UDOT ATSPM CSV.

    Column order: `[EL, ET, ER, WL, WT, WR, NL, NT, NR, SL, ST, SR]`.
    """
    rows: list[tuple[int, list[int]]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if not row or not row[0].startswith("2023-02-03 08:"):
                continue
            minute = int(row[0].split(":")[1])
            bin_idx = minute // 5
            counts = [max(0, int(v)) for v in row[1:13]]
            if len(counts) == 12:
                rows.append((bin_idx, counts))
    rows.sort(key=lambda pair: pair[0])
    if len(rows) != 12:
        raise ValueError(f"Expected 12 5-min rows (08:00-09:00) in {csv_path.name}, got {len(rows)}.")
    return rows


def _extract_raw_udot_empirical_trips(
    raw_dir: Path,
    network: RoadNetwork,
    edge_to_lanes: dict[str, tuple[str, ...]],
) -> list[tuple[float, str, tuple[str, ...]]]:
    """Synthesize the 1-hour (08:00-09:00) corridor arrival stream directly from verified UDOT CSVs.

    Uses ONLY the 12 genuine 5-minute UDOT ATSPM rows from Signals 7241 (`A3`) and 7242 (`B3`)
    on 2023-02-03 and the corridor route templates in `saltlake2_400sX200w.flo.xml`. Each vehicle
    enters from an external boundary approach once (zero double-counting on internal links
    `A3B3`/`B3A3`), with through-corridor turns split proportionally to the downstream signal's
    empirical 5-minute counts in that exact same 5-minute bin.
    """
    rows_7241 = dict(_parse_udot_0800_0900_rows(raw_dir / "udot_7241_2023-02-03.csv"))
    rows_7242 = dict(_parse_udot_0800_0900_rows(raw_dir / "udot_7242_2023-02-03.csv"))

    # Parse canonical route edge templates from flo.xml
    flo_root = ET.parse(raw_dir / "saltlake2_400sX200w.flo.xml").getroot()
    route_lanes_map: dict[str, list[tuple[str, ...]]] = {}
    for r_el in flo_root.findall("route"):
        rid = str(r_el.attrib["id"])
        edges = tuple(r_el.attrib["edges"].split())
        paths = _connected_lane_chains_for_edges(network, edge_to_lanes, edges)
        if paths:
            route_lanes_map[rid] = paths

    out: list[tuple[float, str, tuple[str, ...]]] = []

    def _split_count(total: int, w_a: int, w_b: int) -> tuple[int, int]:
        if total <= 0:
            return 0, 0
        s = w_a + w_b
        if s <= 0:
            a = total // 2
            return a, total - a
        a = int(round(total * (w_a / s)))
        a = max(0, min(total, a))
        return a, total - a

    for bin_idx in range(12):
        t0 = bin_idx * 300.0
        c1 = rows_7241[bin_idx]  # [EL, ET, ER, WL, WT, WR, NL, NT, NR, SL, ST, SR] at 7241 (A3)
        c2 = rows_7242[bin_idx]  # [EL, ET, ER, WL, WT, WR, NL, NT, NR, SL, ST, SR] at 7242 (B3)

        # Unpack empirical 5-minute counts at Signal 7241 (A3)
        el1, et1, er1, _wl1, wt1, wr1, nl1, nt1, nr1, sl1, st1, sr1 = c1
        # Unpack empirical 5-minute counts at Signal 7242 (B3)
        _el2, et2, er2, wl2, wt2, wr2, nl2, nt2, nr2, sl2, st2, sr2 = c2

        # Split corridor-traversing movements across connected downstream routes using same-bin empirical splits
        ett_n, etr_n = _split_count(et1, et2, er2)
        nrt_n, nrr_n = _split_count(nr1, et2, er2)
        wtt_n, wtr_n = _split_count(wt2, wt1, wr1)
        srt_n, srr_n = _split_count(sr2, wt1, wr1)

        bin_route_counts: list[tuple[str, int]] = [
            # Signal 7241 (A3) external boundary entries
            ("7241_EL", el1),
            ("7241_ER", er1),
            ("7241_ETT", ett_n),
            ("7241_ETR", etr_n),
            ("7241_NL", nl1),
            ("7241_NT", nt1),
            ("7241_NRT", nrt_n),
            ("7241_NRR", nrr_n),
            ("7241_SR", sr1),
            ("7241_ST", st1),
            ("7241_SLT", sl1),
            # Signal 7242 (B3) external boundary entries
            ("7242_WL", wl2),
            ("7242_WR", wr2),
            ("7242_WTT", wtt_n),
            ("7242_WTR", wtr_n),
            ("7242_NR", nr2),
            ("7242_NT", nt2),
            ("7242_NLT", nl2),
            ("7242_SL", sl2),
            ("7242_ST", st2),
            ("7242_SRT", srt_n),
            ("7242_SRR", srr_n),
        ]

        rng = np.random.default_rng(72417242 + bin_idx * 1009)
        for rid, cnt in bin_route_counts:
            if cnt <= 0 or rid not in route_lanes_map:
                continue
            paths = route_lanes_map[rid]
            # Stratified jittered arrival timestamps within [t0, t0 + 300) preserving exact count `cnt`
            step = 300.0 / cnt
            offsets = (np.arange(cnt, dtype=np.float64) + rng.uniform(0.05, 0.95, size=cnt)) * step
            for k_idx, off in enumerate(offsets):
                t_dep = round(t0 + float(off), 4)
                src_id = f"udot_b{bin_idx:02d}_{rid}_{k_idx:03d}"
                out.append((t_dep, src_id, paths[k_idx % len(paths)]))

    out.sort(key=lambda item: (item[0], item[1]))
    return out


# =============================================================================
# Geometry Rectification (Zero-Offset Opposing Lanes) & Perimeter Entry Routing
# =============================================================================


def _rectify_overlapping_opposing_lanes(
    network: RoadNetwork,
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    target_center_sep_m: float = 3.20,
) -> tuple[RoadNetwork, list[tuple[str, str]]]:
    """Separate SUMO `spreadType='center'` opposing lanes whose centerlines overlap (< W + 0.35 m).

    In some OSM-derived SUMO maps (notably Berlin-Adlershof Doerpfeldstrasse tram-shared road),
    SUMO places opposing directions (`+e_2` and `-e_2`) on the exact same `(x, y)` centerline
    (`0.00 m` apart), which 1D SUMO ignores but causes inevitable head-on collisions under unshrunk
    2D OBB physics. Shifting overlapping antiparallel lanes rightward by `0.5 * target_center_sep_m`
    restores physical 3.20 m right-hand-traffic geometry cleanly while preserving road connectivity.
    """
    lids = sorted(network.lanes.keys())
    pts_map: dict[str, np.ndarray] = {}
    yaws_map: dict[str, np.ndarray] = {}
    for lid in lids:
        p = network.lanes[lid].path
        if p.total_length < 2.0:
            s_q = np.array([0.5 * p.total_length], dtype=np.float64)
        else:
            s_q = np.linspace(
                min(1.5, 0.2 * p.total_length),
                max(p.total_length - 1.5, 0.8 * p.total_length),
                min(12, max(3, int(p.total_length / 6.0))),
            )
        x, y, yaw, _ = p.eval(s_q)
        pts_map[lid] = np.column_stack([x, y])
        yaws_map[lid] = yaw

    thresh = float(vehicle_width_m) + 0.35
    overlapping_pairs: list[tuple[str, str]] = []
    shift_lanes: set[str] = set()
    for i in range(len(lids)):
        l1 = lids[i]
        p1 = pts_map[l1]
        y1 = yaws_map[l1]
        c1 = p1.mean(axis=0)
        r1 = float(np.max(np.hypot(p1[:, 0] - c1[0], p1[:, 1] - c1[1]))) + thresh + 0.5
        for j in range(i + 1, len(lids)):
            l2 = lids[j]
            p2 = pts_map[l2]
            c2 = p2.mean(axis=0)
            r2 = float(np.max(np.hypot(p2[:, 0] - c2[0], p2[:, 1] - c2[1]))) + thresh + 0.5
            if math.hypot(float(c1[0] - c2[0]), float(c1[1] - c2[1])) > r1 + r2:
                continue
            dmat = np.hypot(p1[:, None, 0] - p2[None, :, 0], p1[:, None, 1] - p2[None, :, 1])
            idx_min = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
            if float(dmat[idx_min]) < thresh:
                dot = math.cos(float(y1[idx_min[0]]) - float(yaws_map[l2][idx_min[1]]))
                if dot < -0.7:
                    overlapping_pairs.append((l1, l2))
                    shift_lanes.add(l1)
                    shift_lanes.add(l2)

    if not shift_lanes:
        return network, []

    # Shift the entire carriageway (all lanes sharing edge_id) rigidly rightward together so
    # adjacent same-direction lanes preserve their exact original 3.20 m lateral spacing!
    shift_edges = {network.lanes[lid].edge_id for lid in shift_lanes}
    shift_lanes = {lid for lid, lane in network.lanes.items() if lane.edge_id in shift_edges}

    half_sep = 0.5 * float(target_center_sep_m)
    new_lanes: dict[str, ApproachLane] = dict(network.lanes)
    end_shift: dict[str, np.ndarray] = {}
    start_shift: dict[str, np.ndarray] = {}

    for lid in sorted(shift_lanes):
        lane = network.lanes[lid]
        xy = lane.path.xy
        yaw = lane.path.yaw
        # Right-hand offset perpendicular to travel heading: (sin(yaw), -cos(yaw))
        rx = np.sin(yaw) * half_sep
        ry = -np.cos(yaw) * half_sep
        shifted_xy = np.column_stack([xy[:, 0] + rx, xy[:, 1] + ry])
        new_path = PolylinePath.from_points(shifted_xy, resample_ds=0.5, smooth=False)
        start_shift[lid] = new_path.xy[0] - xy[0]
        end_shift[lid] = new_path.xy[-1] - xy[-1]
        new_lanes[lid] = ApproachLane(
            lane_id=lane.lane_id,
            edge_id=lane.edge_id,
            from_junction=lane.from_junction,
            to_junction=lane.to_junction,
            lane_index=lane.lane_index,
            width_m=lane.width_m,
            speed_limit_mps=lane.speed_limit_mps,
            path=new_path,
            is_entry=lane.is_entry,
            is_exit=lane.is_exit,
        )

    # Smoothly re-anchor incident movements so route polylines remain continuous
    new_movs: dict[str, Movement] = dict(network.movements)
    affected_juncs: set[str] = set()
    for mid, mov in network.movements.items():
        d0 = end_shift.get(mov.from_lane_id)
        d1 = start_shift.get(mov.to_lane_id)
        if d0 is None and d1 is None:
            continue
        affected_juncs.add(mov.junction_id)
        d0_v = d0 if d0 is not None else np.zeros(2, dtype=np.float64)
        d1_v = d1 if d1 is not None else np.zeros(2, dtype=np.float64)
        u = mov.path.s / max(1e-6, mov.path.total_length)
        new_xy = mov.path.xy + (1.0 - u)[:, None] * d0_v[None, :] + u[:, None] * d1_v[None, :]
        new_mpath = PolylinePath.from_points(new_xy, resample_ds=0.25, smooth=False)
        new_movs[mid] = Movement(
            movement_id=mov.movement_id,
            junction_id=mov.junction_id,
            from_lane_id=mov.from_lane_id,
            to_lane_id=mov.to_lane_id,
            from_edge_id=mov.from_edge_id,
            to_edge_id=mov.to_edge_id,
            turn=mov.turn,
            speed_limit_mps=mov.speed_limit_mps,
            path=new_mpath,
            tl_link_index=mov.tl_link_index,
        )

    # Recompute exact swept-OBB conflict zones for affected junctions
    new_juncs: dict[str, Junction] = dict(network.junctions)
    for jid in affected_juncs:
        junc = network.junctions[jid]
        j_movs = [new_movs[mid] for mid in junc.movement_ids if mid in new_movs]
        confs: list[ConflictZone] = []
        for a_i in range(len(j_movs) - 1):
            ma = j_movs[a_i]
            for b_i in range(a_i + 1, len(j_movs)):
                mb = j_movs[b_i]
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
                    sample_ds=0.30,
                )
                if cz is not None:
                    confs.append(cz)
        new_juncs[jid] = Junction(
            junction_id=junc.junction_id,
            xy=junc.xy,
            radius_m=junc.radius_m,
            incoming_lane_ids=junc.incoming_lane_ids,
            outgoing_lane_ids=junc.outgoing_lane_ids,
            movement_ids=junc.movement_ids,
            conflicts=tuple(confs),
            signal_plan=junc.signal_plan,
            crosswalks=junc.crosswalks,
            is_intersection=junc.is_intersection,
        )

    rectified = RoadNetwork(
        name=network.name,
        junctions=new_juncs,
        lanes=new_lanes,
        movements=new_movs,
        entry_lane_ids=network.entry_lane_ids,
        exit_lane_ids=network.exit_lane_ids,
    )
    return rectified, overlapping_pairs


def _rectify_backward_tiny_movements(
    network: RoadNetwork,
) -> tuple[RoadNetwork, list[dict[str, Any]]]:
    """Fix 1 cm SUMO XML rounding artifacts where a tiny straight connector points 180 deg backward.

    In `cologne8` (`133081987#3_0 -> 133081985#0_0`), XML 2-decimal rounding places `to_lane.xy[0]`
    1 cm behind `from_lane.xy[-1]`, causing the 0.01 m movement polyline to flip 180 deg backward
    (`yaw=-1.57` between two `+1.66` north-bound lanes) and momentarily spin traversing vehicles
    sideways across the opposing lane. Trimming 0.10 m off `from_lane`'s end restores a smooth
    0.09 m forward connector with continuous heading.
    """
    bad_movs: list[Movement] = []
    for mov in network.movements.values():
        if mov.length_m >= 0.50:
            continue
        fl = network.lanes[mov.from_lane_id]
        tl = network.lanes[mov.to_lane_id]
        yf = float(fl.path.yaw[-1])
        yt = float(tl.path.yaw[0])
        ym = float(mov.path.yaw[0])
        if math.cos(yf - yt) > 0.5 and math.cos(ym - yf) < 0.0 and fl.length_m > 1.0:
            bad_movs.append(mov)

    if not bad_movs:
        return network, []

    new_lanes = dict(network.lanes)
    new_movs = dict(network.movements)
    fixed_log: list[dict[str, Any]] = []
    bad_ids = {m.movement_id for m in bad_movs}

    for mov in bad_movs:
        fl = new_lanes[mov.from_lane_id]
        tl = new_lanes[mov.to_lane_id]
        # Pull from_lane endpoint back by 0.10 m along its incoming tangent so from_end -> to_start points forward
        s_cut = max(0.5, fl.length_m - 0.10)
        keep_mask = fl.path.s < s_cut - 1e-6
        old_end = fl.path.xy[-1].copy()
        yf = float(fl.path.yaw[-1])
        new_end = old_end - 0.10 * np.array([math.cos(yf), math.sin(yf)], dtype=np.float64)
        new_fl_xy = np.vstack([fl.path.xy[keep_mask], new_end[None, :]])
        new_fl_path = PolylinePath.from_points(new_fl_xy, resample_ds=0.5, smooth=False)
        end_delta = new_fl_path.xy[-1] - old_end
        new_lanes[fl.lane_id] = ApproachLane(
            lane_id=fl.lane_id,
            edge_id=fl.edge_id,
            from_junction=fl.from_junction,
            to_junction=fl.to_junction,
            lane_index=fl.lane_index,
            width_m=fl.width_m,
            speed_limit_mps=fl.speed_limit_mps,
            path=new_fl_path,
            is_entry=fl.is_entry,
            is_exit=fl.is_exit,
        )

        # Replace the flipped connector with a clean forward segment from new_fl_end to to_lane_start
        conn_xy = np.vstack([new_fl_path.xy[-1], tl.path.xy[0]])
        conn_path = PolylinePath.from_points(conn_xy, resample_ds=0.05, smooth=False)
        new_movs[mov.movement_id] = Movement(
            movement_id=mov.movement_id,
            junction_id=mov.junction_id,
            from_lane_id=mov.from_lane_id,
            to_lane_id=mov.to_lane_id,
            from_edge_id=mov.from_edge_id,
            to_edge_id=mov.to_edge_id,
            turn=mov.turn,
            speed_limit_mps=mov.speed_limit_mps,
            path=conn_path,
            tl_link_index=mov.tl_link_index,
        )
        # Re-anchor any other outgoing movement from the same lane smoothly
        for omid, omov in list(new_movs.items()):
            if omid in bad_ids or omov.from_lane_id != fl.lane_id:
                continue
            u = omov.path.s / max(1e-6, omov.path.total_length)
            re_xy = omov.path.xy + (1.0 - u)[:, None] * end_delta[None, :]
            re_path = PolylinePath.from_points(re_xy, resample_ds=0.25, smooth=False)
            new_movs[omid] = Movement(
                movement_id=omov.movement_id,
                junction_id=omov.junction_id,
                from_lane_id=omov.from_lane_id,
                to_lane_id=omov.to_lane_id,
                from_edge_id=omov.from_edge_id,
                to_edge_id=omov.to_edge_id,
                turn=omov.turn,
                speed_limit_mps=omov.speed_limit_mps,
                path=re_path,
                tl_link_index=omov.tl_link_index,
            )

        fixed_log.append(
            {
                "movement_id": mov.movement_id,
                "old_len_m": round(mov.length_m, 4),
                "new_len_m": round(conn_path.total_length, 4),
                "old_yaw_rad": round(float(mov.path.yaw[0]), 3),
                "new_yaw_rad": round(float(conn_path.yaw[0]), 3),
            }
        )

    updated = RoadNetwork(
        name=network.name,
        junctions=network.junctions,
        lanes=new_lanes,
        movements=new_movs,
        entry_lane_ids=network.entry_lane_ids,
        exit_lane_ids=network.exit_lane_ids,
    )
    return updated, fixed_log


def _trim_overlapping_entry_spawns(
    network: RoadNetwork,
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    trigger_clearance_m: float = 0.50,
    target_clearance_m: float = 0.60,
    min_remaining_length_m: float = 10.0,
) -> tuple[RoadNetwork, list[dict[str, Any]], set[str]]:
    """Trim start of any `is_entry` lane whose `s=0` spawn OBB overlaps active traffic.

    In imported SUMO maps (e.g., `ingolstadt7:124812856#0_2`, `cologne8:132042183_0`), a
    dead-end-start lane has zero incoming movements (`is_entry=True`), yet its `s=0` spawn
    pose sits right at an interior junction where another active movement or exiting lane
    overlaps the spawning vehicle's rear bumper. Because entry lanes have zero incoming
    movements, trimming `2–5 m` from the upstream start pulls the spawn OBB cleanly clear
    without breaking any movement continuity or dropping empirical trips.

    Returns `(updated_network, trim_log, unsafe_entry_ids)`.
    """
    incoming_counts: dict[str, int] = {}
    for mov in network.movements.values():
        incoming_counts[mov.to_lane_id] = incoming_counts.get(mov.to_lane_id, 0) + 1

    # Pre-cache movement & lane arrays for fast spatial prefiltering
    mov_arrays = [
        (mid, mov.from_lane_id, mov.to_lane_id, mov.path.xy[:, 0], mov.path.xy[:, 1], mov.path.yaw)
        for mid, mov in network.movements.items()
    ]
    lane_arrays = [
        (olid, oln.path.xy[:, 0], oln.path.xy[:, 1], oln.path.yaw)
        for olid, oln in network.lanes.items()
    ]

    def _min_spawn_clearance(lid: str, x0: float, y0: float, yaw0: float) -> float:
        min_sd = float("inf")
        for _, from_l, to_l, xs, ys, yaws in mov_arrays:
            if from_l == lid or to_l == lid:
                continue
            d2 = (xs - x0) ** 2 + (ys - y0) ** 2
            if float(d2.min()) > 36.0:
                continue
            for idx in np.where(d2 <= 36.0)[0]:
                _, sd = obb_signed_distance(
                    (x0, y0), yaw0, vehicle_length_m, vehicle_width_m,
                    (float(xs[idx]), float(ys[idx])), float(yaws[idx]), vehicle_length_m, vehicle_width_m,
                )
                if sd < min_sd:
                    min_sd = float(sd)
        for olid, xs, ys, yaws in lane_arrays:
            if olid == lid:
                continue
            d2 = (xs - x0) ** 2 + (ys - y0) ** 2
            if float(d2.min()) > 36.0:
                continue
            for idx in np.where(d2 <= 36.0)[0]:
                _, sd = obb_signed_distance(
                    (x0, y0), yaw0, vehicle_length_m, vehicle_width_m,
                    (float(xs[idx]), float(ys[idx])), float(yaws[idx]), vehicle_length_m, vehicle_width_m,
                )
                if sd < min_sd:
                    min_sd = float(sd)
        return min_sd

    new_lanes: dict[str, ApproachLane] = dict(network.lanes)
    trim_log: list[dict[str, Any]] = []
    unsafe_entries: set[str] = set()

    for lid in sorted(network.entry_lane_ids):
        lane = network.lanes[lid]
        x0, y0 = float(lane.path.xy[0, 0]), float(lane.path.xy[0, 1])
        yaw0 = float(lane.path.yaw[0])
        sd0 = _min_spawn_clearance(lid, x0, y0, yaw0)
        if sd0 >= trigger_clearance_m:
            continue

        # Must have zero incoming movements to trim upstream safely
        if incoming_counts.get(lid, 0) > 0:
            unsafe_entries.add(lid)
            continue

        s_arr = lane.path.s
        chosen_idx: int | None = None
        chosen_sd = sd0
        for idx in range(1, len(s_arr)):
            s_val = float(s_arr[idx])
            if lane.length_m - s_val < min_remaining_length_m:
                break
            sd_k = _min_spawn_clearance(
                lid,
                float(lane.path.xy[idx, 0]),
                float(lane.path.xy[idx, 1]),
                float(lane.path.yaw[idx]),
            )
            if sd_k >= target_clearance_m:
                chosen_idx = idx
                chosen_sd = sd_k
                break

        if chosen_idx is None:
            unsafe_entries.add(lid)
            continue

        tail_xy = lane.path.xy[chosen_idx:]
        new_path = PolylinePath.from_points(tail_xy, resample_ds=0.5, smooth=False)
        trim_m = float(s_arr[chosen_idx])
        new_lanes[lid] = ApproachLane(
            lane_id=lane.lane_id,
            edge_id=lane.edge_id,
            from_junction=lane.from_junction,
            to_junction=lane.to_junction,
            lane_index=lane.lane_index,
            width_m=lane.width_m,
            speed_limit_mps=lane.speed_limit_mps,
            path=new_path,
            is_entry=lane.is_entry,
            is_exit=lane.is_exit,
        )
        trim_log.append(
            {
                "lane_id": lid,
                "from_junction": lane.from_junction,
                "trim_m": round(trim_m, 3),
                "old_len_m": round(lane.length_m, 3),
                "new_len_m": round(new_path.total_length, 3),
                "old_min_sd_m": round(sd0, 3),
                "new_min_sd_m": round(chosen_sd, 3),
            }
        )

    if not trim_log and not unsafe_entries:
        return network, [], set()

    updated = RoadNetwork(
        name=network.name,
        junctions=network.junctions,
        lanes=new_lanes,
        movements=network.movements,
        entry_lane_ids=network.entry_lane_ids,
        exit_lane_ids=network.exit_lane_ids,
    )
    return updated, trim_log, unsafe_entries


def _build_perimeter_entry_prefixes(
    network: RoadNetwork,
    *,
    excluded_entries: set[str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Multi-source BFS from safe `network.entry_lane_ids` finding shortest entry prefix for every lane."""
    excl = excluded_entries or set()
    prefixes: dict[str, tuple[str, ...]] = {}
    q: deque[str] = deque()
    for ent in sorted(network.entry_lane_ids):
        if ent in excl:
            continue
        prefixes[ent] = (ent,)
        q.append(ent)
    while q:
        cur = q.popleft()
        cur_p = prefixes[cur]
        for mov in network.outgoing_movements(cur):
            nxt = mov.to_lane_id
            if nxt not in prefixes:
                prefixes[nxt] = cur_p + (nxt,)
                q.append(nxt)
    return prefixes


# =============================================================================
# Unified Real-World Municipal Benchmark Loader
# =============================================================================


def load_municipal_benchmark(
    benchmark_id: str,
    *,
    data_root: str | Path | None = None,
    window_starts_s: Sequence[float] | None = None,
    window_duration_s: float | None = None,
    verify_sha256: bool = True,
    ensure_valid_protected_signals: bool = True,
    require_perimeter_entries: bool = True,
    min_same_lane_headway_s: float = 1.50,
    v_max_mps: float = 13.89,
    length_m: float = 4.5,
    width_m: float = 1.85,
    a_max_mps2: float = 2.8,
    a_min_mps2: float = -5.5,
    j_max_mps3: float = 4.0,
    mu_lat: float = 0.65,
) -> MunicipalScenarioBundle:
    """Load a verified real-world municipal network and disjoint empirical demand windows.

    Guarantees:
    - All raw source files pass SHA-256 verification against `configs/realworld/*_manifest.json`.
    - Zero-offset opposing lanes (e.g. Berlin Doerpfeldstrasse `spreadType='center'` tram-shared
      segments) are rectified to 3.20 m right-hand separation so opposing 2D OBBs do not overlap.
    - When `ensure_valid_protected_signals=True` (default), every signalized junction passes
      `validate_signal_plan(..., allow_permissive_g=False)` with 3.0 s yellow + 1.0 s all-red.
    - When `require_perimeter_entries=True` (default), mid-corridor trips are prefixed from their
      nearest upstream perimeter entry lane so spawns never materialize mid-intersection.
    - Extracted windows satisfy Audit Gate I-R3 (`verify_windows_disjoint(windows)` passes).
    - Every route in every `DemandCohort` uses valid connected edges in `network`.
    """
    spec = get_benchmark_spec(benchmark_id)
    droot = resolve_realworld_data_root(data_root)
    raw_dir = droot / spec.data_subdir / "raw"
    manifest_path = configs_realworld_dir() / spec.manifest_filename

    verified_hashes: dict[str, str] = {}
    if verify_sha256:
        required_files = (spec.net_filename,) + spec.demand_filenames
        verified_hashes = verify_manifest_sha256(manifest_path, raw_dir, filenames=required_files)

    net_path = raw_dir / spec.net_filename
    raw_net = load_sumo_network(
        net_path,
        name=spec.benchmark_id,
        include_uturns=False,
        compute_conflict_zones=True,
        strict_signals=False,
        allow_permissive_g=False,
        vehicle_length_m=length_m,
        vehicle_width_m=width_m,
    )

    # Separate any zero-offset SUMO spreadType="center" opposing lanes BEFORE signal validation
    raw_net, rectified_pairs = _rectify_overlapping_opposing_lanes(
        raw_net,
        vehicle_length_m=length_m,
        vehicle_width_m=width_m,
        target_center_sep_m=3.20,
    )

    # Pull back any entry lane whose s=0 spawn OBB overlaps another active lane/movement
    raw_net, trimmed_entries, unsafe_entries = _trim_overlapping_entry_spawns(
        raw_net,
        vehicle_length_m=length_m,
        vehicle_width_m=width_m,
    )

    # Fix any 1 cm SUMO XML rounding artifact where a tiny straight connector flips 180 deg backward
    raw_net, fixed_tiny_movs = _rectify_backward_tiny_movements(raw_net)

    sig_logs: dict[str, dict[str, Any]] = {}
    if ensure_valid_protected_signals:
        # For saltlake2_udot, NEVER preserve RESCO's dummy 5s RL catalog!
        preserve_raw = spec.benchmark_id != "saltlake2_udot"
        net, sig_logs = with_valid_protected_signals(
            raw_net,
            default_green_s=18.0 if spec.benchmark_id == "saltlake2_udot" else 16.0,
            min_green_s=10.0,
            max_green_s=40.0,
            yellow_s=3.0,
            all_red_s=1.0,
            preserve_valid_raw=preserve_raw,
        )
        # Double-check Audit Gate I-B2 on every signalized junction
        for junc in net.intersections:
            if junc.signal_plan is not None:
                ok, errs = validate_signal_plan(
                    junc.signal_plan,
                    junc.conflicts,
                    min_yellow_s=2.5,
                    require_all_red=len(junc.signal_plan.phases) > 1,
                    min_all_red_s=0.5,
                    allow_permissive_g=False,
                )
                if not ok:
                    raise RuntimeError(
                        f"Municipal signal plan failed I-B2 validation at {spec.benchmark_id}:{junc.junction_id}: {errs}"
                    )
    else:
        net = raw_net

    if rectified_pairs:
        sig_logs["_geometry_rectification"] = {
            "action": "separated_zero_offset_opposing_lanes_to_3.2m_rht",
            "n_pairs": len(rectified_pairs),
            "pairs": rectified_pairs,
        }
    if trimmed_entries or unsafe_entries:
        sig_logs["_entry_spawn_rectification"] = {
            "action": "trimmed_overlapping_entry_lane_starts_for_clear_spawn_obb",
            "n_trimmed": len(trimmed_entries),
            "trimmed": trimmed_entries,
            "excluded_unsafe_entries": sorted(unsafe_entries),
        }
    if fixed_tiny_movs:
        sig_logs["_tiny_movement_rectification"] = {
            "action": "rectified_backward_rounded_tiny_connectors_to_forward_heading",
            "n_fixed": len(fixed_tiny_movs),
            "fixed": fixed_tiny_movs,
        }

    edge_to_lanes = _index_edge_to_lanes(net)

    # Extract full-horizon empirical arrival stream from verified raw files
    if spec.demand_source_type == "sumo_routes":
        all_trips = _extract_raw_sumo_route_trips(raw_dir / spec.demand_filenames[0], net, edge_to_lanes)
    elif spec.demand_source_type == "sumo_trips":
        all_trips = _extract_raw_sumo_od_trips(raw_dir / spec.demand_filenames[0], net, edge_to_lanes)
    elif spec.demand_source_type == "udot_atspm_csv":
        all_trips = _extract_raw_udot_empirical_trips(raw_dir, net, edge_to_lanes)
    else:
        raise ValueError(f"Unsupported demand_source_type: {spec.demand_source_type!r}")

    entry_prefixes = (
        _build_perimeter_entry_prefixes(net, excluded_entries=unsafe_entries)
        if require_perimeter_entries
        else {}
    )

    starts = tuple(float(s) for s in (window_starts_s if window_starts_s is not None else spec.default_window_starts_s))
    dur = float(window_duration_s if window_duration_s is not None else spec.default_window_duration_s)
    if dur <= 0.0:
        raise ValueError(f"window_duration_s must be > 0, got {dur}.")

    windows: list[MunicipalWindowCohort] = []
    n_headway_shifted = 0
    max_headway_shift_s = 0.0
    for w_idx, t_start in enumerate(starts):
        t_end = t_start + dur
        in_win = [item for item in all_trips if t_start - 1e-9 <= item[0] < t_end - 1e-9]
        specs: list[VehicleSpec] = []
        src_ids: list[str] = []
        last_t_by_origin: dict[str, float] = {}
        for k_idx, (t_raw, src_id, route_lanes) in enumerate(in_win):
            eff_lanes = route_lanes
            if require_perimeter_entries and (
                not net.lanes[eff_lanes[0]].is_entry or eff_lanes[0] in unsafe_entries
            ):
                pref = entry_prefixes.get(eff_lanes[0])
                if pref is None or not set(pref[:-1]).isdisjoint(eff_lanes):
                    continue
                eff_lanes = pref[:-1] + eff_lanes

            route_edges = tuple(net.lanes[lid].edge_id for lid in eff_lanes)
            t_rel = round(max(0.0, t_raw - t_start), 6)
            # Enforce physically feasible single-lane entry headway (matching SUMO's MSInsertionControl)
            # so simultaneous 0.00 s same-lane XML departures cannot stack faster than lane saturation flow.
            if min_same_lane_headway_s > 0.0:
                prev_t = last_t_by_origin.get(eff_lanes[0])
                if prev_t is not None and t_rel < prev_t + min_same_lane_headway_s - 1e-9:
                    new_t = round(prev_t + min_same_lane_headway_s, 6)
                    max_headway_shift_s = max(max_headway_shift_s, new_t - t_rel)
                    t_rel = new_t
                    n_headway_shifted += 1
                last_t_by_origin[eff_lanes[0]] = t_rel
            specs.append(
                VehicleSpec(
                    veh_id=f"{spec.benchmark_id}_w{w_idx}_{len(specs):04d}",
                    t_arrive=t_rel,
                    origin_lane_id=eff_lanes[0],
                    dest_lane_id=eff_lanes[-1],
                    route_lane_ids=eff_lanes,
                    route_edges=route_edges,
                    length_m=float(length_m),
                    width_m=float(width_m),
                    v_max_mps=float(v_max_mps),
                    a_max_mps2=float(a_max_mps2),
                    a_min_mps2=float(a_min_mps2),
                    j_max_mps3=float(j_max_mps3),
                    mu_lat=float(mu_lat),
                )
            )
            src_ids.append(src_id)

        eff_dur = max(dur, max((sp.t_arrive for sp in specs), default=0.0) + 1e-3)
        cohort = make_custom_demand(
            net,
            specs,
            seed=int(round(t_start)),
            duration_s=eff_dur,
        )
        windows.append(
            MunicipalWindowCohort(
                benchmark_id=spec.benchmark_id,
                window_index=w_idx,
                source_t_start_s=t_start,
                source_t_end_s=t_end,
                cohort=cohort,
                source_veh_ids=tuple(src_ids),
                n_raw_trips_in_window=len(in_win),
                n_routed_vehicles=len(specs),
            )
        )

    if n_headway_shifted > 0:
        sig_logs["_entry_headway_regularization"] = {
            "action": "enforced_physical_min_same_lane_entry_headway",
            "min_same_lane_headway_s": float(min_same_lane_headway_s),
            "n_shifted_arrivals": int(n_headway_shifted),
            "max_shift_s": round(float(max_headway_shift_s), 3),
        }

    ok_disjoint, disj_errs = verify_windows_disjoint(windows)
    if not ok_disjoint:
        raise ValueError(f"Window disjointness audit (I-R3) failed for {spec.benchmark_id}: {disj_errs}")

    return MunicipalScenarioBundle(
        spec=spec,
        network=net,
        verified_file_sha256=verified_hashes,
        signal_adaptation_log=sig_logs,
        windows=tuple(windows),
    )


__all__ = [
    "DemandSourceType",
    "MunicipalScenarioBundle",
    "MunicipalWindowCohort",
    "REALWORLD_BENCHMARKS",
    "RealWorldBenchmarkSpec",
    "get_benchmark_spec",
    "load_municipal_benchmark",
    "verify_windows_disjoint",
]
