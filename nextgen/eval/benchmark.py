"""Pre-registered, zero-cherry-picking zero-shot evaluation benchmark suite (Suites A, B, C, and D).

Executes (v2.2 Pure Emergent DBN Evaluation — Zero Fallbacks, Primary = standalone `neural_dbn_pure`,
Secondary = pure-DBN `neural_dbn_meu` with `lambda_coll=2.0, gamma_dev=0.60`):
- **Suite A (Zero-Shot Unseen Multi-Intersection City Grids, strictly from `ZERO_SHOT_TEST`)**:
  1. `unseen_grid3x3_asym` (9 junctions, 110/155 m x 120/145 m, 10 seeds `5000..5009`, `0.80 veh/s`, all 10 arms)
  2. `unseen_grid3x3_asym_high_density` (stress sub-suite, 10 seeds `5010..5019`, `1.20 veh/s`, all 10 arms)
  3. `unseen_grid4x4_city` (16 junctions, 130 m blocks, 10 seeds `6000..6009`, `1.00 veh/s`, all 10 arms)
  Includes `neural_dbn_pure`, `neural_dbn_meu`, 4 baselines, and 4 causal DBN ablations
  (`ablation_empty_edges` [pure], `ablation_uniform_cpd` [pure], `ablation_shuffled_parents` [pure],
  and `ablation_uniform_cpd_meu` [meu]).
- **Suite B (Zero-Shot DBN Probabilistic Calibration Transfer Check, Gate I-D3, Per-Junction Cache Parity)**:
  Frozen `NeuralDBNUpdater` evaluated zero-shot with per-junction `DBNBeliefCache` on:
  (a) Behavioral rollouts (`unseen_grid3x3_asym`, seeds `5000..5002`, cars-only),
  (b) On-policy rollouts using standalone `neural_dbn_pure` (`unseen_grid3x3_asym`, seeds `5000..5002`),
  (c) Zero-shot pedestrian rollouts (`unseen_grid3x3_asym_pedestrians`, seeds `5000..5002`), verifying
      learned pedestrian root CPDs (`ped_action_nll`, `ped_time_bin_nll`, `omega_PED` separation).
- **Suite C (Real-World Municipal Flows & Human Driver Comparison, Gate I-R3)**:
  All 4 verified municipal benchmarks (`saltlake2_udot`, `berlin_doerpfeldstr`, `cologne8`, `ingolstadt7`)
  across ALL 5 truly disjoint windows (`W0..W4`) comparing `neural_dbn_pure`, `neural_dbn_meu`,
  `signal_matched_maxpressure`, `signal_matched_fixed`, and `signal_human_realistic`, with 100% honest
  collision reporting, programmatic root-cause diagnostics, `curve_auto_brake_steps`, and SHA-256 provenance.
- **Suite D (Zero-Shot Phase 2 Crosswalk Pedestrians)**:
  `unseen_grid3x3_asym_pedestrians` (10 seeds `5000..5009`, `max_time_s=420.0`) across all 8 arms
  (`neural_dbn_pure`, `neural_dbn_meu`, 3 signal baselines, `ablation_empty_edges` [pure],
  `ablation_uniform_cpd` [pure], `ablation_uniform_cpd_meu` [meu]).

Mac Resource Safety:
  Main process uses `torch.set_num_threads(4)` (`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`).
  Parallel pool uses `ProcessPoolExecutor(max_workers=4)` with `"spawn"` start method and
  `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)` inside each worker process.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch

from nextgen.baselines import (
    MatchedFixedSignalController,
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
    UnsignalizedYieldController,
)
from nextgen.data.dataset import (
    BehaviorPolicyName,
    EpisodeRecord,
    JunctionStepSample,
    _CausalRolloutPolicy,
    _interpolate_crossing_time,
    file_sha256,
    summarize_episodes,
)
from nextgen.data.splits import (
    ALL_TOPOLOGIES,
    TopologySpec,
    ZERO_SHOT_TEST_NAMES,
    ZERO_SHOT_TEST_SEEDS,
    assert_split_disjoint,
)
from nextgen.dbn.cpd import ACTION_ACCEL, ACTION_BRAKE, ACTION_CRUISE, ACTION_YIELD, DBNBeliefCache
from nextgen.dbn.graph import (
    CandidateGraph,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_EDGES_S,
    compute_movement_free_eta_to_s,
    extract_candidate_graph,
    get_extended_conflict_table,
    movement_conflict_ref_s,
    project_vehicle_to_junction,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env import (
    DemandCohort,
    RoadNetwork,
    TrafficSimulator,
    VehicleV2VState,
    generate_random_demand,
)
from nextgen.env.pedestrians import (
    PedMode,
    PedestrianV2XState,
    generate_pedestrian_demand,
    get_crosswalk_conflict_table,
)
from nextgen.eval.statistics import (
    aggregate_episode_metrics,
    assert_arm_cohort_parity,
    compare_reference_against_arms,
)
from nextgen.policy import (
    DBNWeavingPolicy,
    EmergentDBNCoordinator,
    MEUConfig,
    resolve_artifact_path,
)
from nextgen.realworld import (
    MunicipalScenarioBundle,
    load_municipal_benchmark,
    verify_windows_disjoint,
)
from nextgen.train.train_dbn import evaluate_dbn_model, load_trained_dbn
from nextgen.train.train_policy import load_trained_policy
from nextgen.viz.phase2_zeroshot import SignalPedestrianYieldWrapper

logger = logging.getLogger(__name__)
_REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def _primary_repo_root() -> Path | None:
    """Resolve primary repository root if executing inside a git worktree."""
    git_entry = _REPO_ROOT / ".git"
    if not git_entry.is_file():
        return None
    text = git_entry.read_text(encoding="utf-8").strip()
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    if not gitdir.is_absolute():
        gitdir = (_REPO_ROOT / gitdir).resolve()
    if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        return gitdir.parent.parent.parent.resolve()
    return None


def _to_portable_relpath(path: str | Path) -> str:
    """Convert any repo/worktree path into a strictly portable repo-relative POSIX string."""
    p = Path(path)
    if not p.is_absolute():
        rel = p.as_posix()
    else:
        resolved = p.resolve()
        roots = [_REPO_ROOT.resolve()]
        prim = _primary_repo_root()
        if prim is not None:
            roots.append(prim)
        rel = ""
        for root in roots:
            if resolved == root or root in resolved.parents:
                rel = resolved.relative_to(root).as_posix()
                break
        if not rel:
            raise ValueError(f"Non-portable path outside repository roots: {resolved}")
    low = rel.lower()
    if "/users/" in low or "worktrees" in low or rel.startswith("/"):
        raise ValueError(f"Path hygiene violation: expected portable repo-relative path, got {rel!r}.")
    return rel


def _assert_portable_text(text: str, label: str) -> None:
    """Fail loudly if any serialized JSON/Markdown artifact leaks local machine or worktree paths."""
    low = text.lower()
    for forbidden in ("/users/", "worktrees"):
        idx = low.find(forbidden)
        if idx >= 0:
            snippet = text[max(0, idx - 40): min(len(text), idx + 80)]
            raise ValueError(f"Path hygiene violation in {label}: found {forbidden!r} near {snippet!r}.")


# =============================================================================
# Pre-Registered Benchmark Definitions (Zero Cherry-Picking)
# =============================================================================

DBN_CKPT_REL = "outputs/nextgen/models/dbn_updater_stage3.pt"
DBN_META_REL = "outputs/nextgen/models/dbn_updater_stage3_meta.json"
POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_stage4.pt"
POL_META_REL = "outputs/nextgen/models/weaving_policy_stage4_meta.json"

V21_DBN_CKPT_REL = "outputs/nextgen/models/dbn_updater_v21.pt"
V21_DBN_META_REL = "outputs/nextgen/models/dbn_updater_v21_meta.json"
V21_POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_v21.pt"
V21_POL_META_REL = "outputs/nextgen/models/weaving_policy_v21_meta.json"

V22_DBN_CKPT_REL = "outputs/nextgen/models/dbn_updater_v22.pt"
V22_DBN_META_REL = "outputs/nextgen/models/dbn_updater_v22_meta.json"
V22_POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_v22.pt"
V22_POL_META_REL = "outputs/nextgen/models/weaving_policy_v22_meta.json"
V22_COMPARE_V21_JSON_REL = "outputs/nextgen/eval_v21/v21_benchmark_results.json"

ALL_9_ARMS: tuple[str, ...] = (
    "neural_dbn_meu",
    "neural_dbn_pure",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
    "unsignalized_yield",
    "ablation_empty_edges",
    "ablation_uniform_cpd",
    "ablation_shuffled_parents",
)

V22_SUITE_A_10_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
    "unsignalized_yield",
    "ablation_empty_edges",
    "ablation_uniform_cpd",
    "ablation_shuffled_parents",
    "ablation_uniform_cpd_meu",
)

MAIN_6_ARMS: tuple[str, ...] = (
    "neural_dbn_meu",
    "neural_dbn_pure",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
    "unsignalized_yield",
)

V22_MAIN_6_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
    "unsignalized_yield",
)

REALWORLD_4_ARMS: tuple[str, ...] = (
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
)

V22_REALWORLD_5_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
)

SUITE_D_6_ARMS: tuple[str, ...] = (
    "neural_dbn_meu",
    "neural_dbn_pure",
    "signal_matched_maxpressure_ped",
    "signal_matched_fixed_ped",
    "signal_human_realistic_ped",
    "ablation_empty_edges",
)

V22_SUITE_D_8_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure_ped",
    "signal_matched_fixed_ped",
    "signal_human_realistic_ped",
    "ablation_empty_edges",
    "ablation_uniform_cpd",
    "ablation_uniform_cpd_meu",
)

REALWORLD_BENCHMARK_IDS: tuple[str, ...] = (
    "saltlake2_udot",
    "berlin_doerpfeldstr",
    "cologne8",
    "ingolstadt7",
)

PREREGISTERED_TRACE_SCENARIO = "unseen_grid3x3_asym"
PREREGISTERED_TRACE_SEED = 5000
PREREGISTERED_TRACE_ARMS: tuple[str, ...] = (
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
)

V22_DBN_SNAPSHOT_ARMS: frozenset[str] = frozenset({"neural_dbn_pure", "neural_dbn_meu"})
V22_PREREGISTERED_SUITE_A_TRACES: dict[tuple[str, int], tuple[str, ...]] = {
    ("unseen_grid3x3_asym", 5000): (
        "neural_dbn_pure",
        "neural_dbn_meu",
        "signal_matched_maxpressure",
        "signal_matched_fixed",
        "signal_human_realistic",
    ),
    ("unseen_grid3x3_asym_high_density", 5010): (
        "neural_dbn_pure",
        "neural_dbn_meu",
        "signal_matched_maxpressure",
    ),
}
V22_PREREGISTERED_SUITE_D_TRACE_ARMS: tuple[str, ...] = ("neural_dbn_pure", "neural_dbn_meu")
V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK = "saltlake2_udot"
V22_PREREGISTERED_SUITE_C_TRACE_WINDOW = 4
V22_PREREGISTERED_SUITE_C_TRACE_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
)

SUITE_B_TOPOLOGY = "unseen_grid3x3_asym"
SUITE_B_SEEDS: tuple[int, ...] = (5000, 5001, 5002)

SUITE_D_TOPOLOGY = "unseen_grid3x3_asym"
SUITE_D_SEEDS: tuple[int, ...] = tuple(range(5000, 5010))
V21_REALWORLD_TRACE_DEFAULT = "berlin_doerpfeldstr:0"
V22_REALWORLD_TRACE_DEFAULT = "saltlake2_udot:4"


@dataclass(frozen=True)
class SuiteAScenarioSpec:
    scenario_id: str
    topology_name: str
    seeds: tuple[int, ...]
    duration_s: float
    arrival_rate_veh_per_s: float
    max_time_s: float
    arms: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class SuiteDScenarioSpec:
    scenario_id: str = "unseen_grid3x3_asym_pedestrians"
    topology_name: str = SUITE_D_TOPOLOGY
    seeds: tuple[int, ...] = SUITE_D_SEEDS
    duration_s: float = 75.0
    arrival_rate_veh_per_s: float = 0.75
    ped_rate_per_junction_s: float = 0.15
    max_time_s: float = 420.0
    arms: tuple[str, ...] = SUITE_D_6_ARMS
    trace_seed: int = PREREGISTERED_TRACE_SEED
    description: str = (
        "Unseen 3x3 asymmetric grid with crosswalk pedestrians "
        "(9 intersections, 0.75 veh/s, 0.15 ped/j/s, 10 seeds)"
    )


def build_suite_a_scenarios(
    *,
    n_seeds_3x3: int = 10,
    n_seeds_hd: int = 5,
    n_seeds_4x4: int = 6,
    max_time_s: float | None = None,
    arms_primary: tuple[str, ...] = ALL_9_ARMS,
    arms_hd: tuple[str, ...] = MAIN_6_ARMS,
) -> tuple[SuiteAScenarioSpec, ...]:
    """Construct Suite A pre-registered scenarios (Stage 5 10/5/6, V2.1 10/10/10, or V2.2 10/10/10)."""
    mt_3x3 = float(max_time_s) if max_time_s is not None else 420.0
    mt_hd = float(max_time_s) if max_time_s is not None else 450.0
    mt_4x4 = float(max_time_s) if max_time_s is not None else 450.0
    return (
        SuiteAScenarioSpec(
            scenario_id="unseen_grid3x3_asym",
            topology_name="unseen_grid3x3_asym",
            seeds=tuple(range(5000, 5000 + int(n_seeds_3x3))),
            duration_s=90.0,
            arrival_rate_veh_per_s=0.80,
            max_time_s=mt_3x3,
            arms=arms_primary,
            description=(
                f"Unseen 3x3 asymmetric city grid (9 intersections, 110/155m x 120/145m, "
                f"0.80 veh/s, {int(n_seeds_3x3)} seeds)"
            ),
        ),
        SuiteAScenarioSpec(
            scenario_id="unseen_grid3x3_asym_high_density",
            topology_name="unseen_grid3x3_asym",
            seeds=tuple(range(5010, 5010 + int(n_seeds_hd))),
            duration_s=90.0,
            arrival_rate_veh_per_s=1.20,
            max_time_s=mt_hd,
            arms=arms_hd,
            description=(
                f"Unseen 3x3 asymmetric high-density stress test (9 intersections, "
                f"1.20 veh/s, {int(n_seeds_hd)} seeds)"
            ),
        ),
        SuiteAScenarioSpec(
            scenario_id="unseen_grid4x4_city",
            topology_name="unseen_grid4x4_city",
            seeds=tuple(range(6000, 6000 + int(n_seeds_4x4))),
            duration_s=90.0,
            arrival_rate_veh_per_s=1.00,
            max_time_s=mt_4x4,
            arms=arms_primary,
            description=(
                f"Unseen 4x4 city grid (16 intersections, 130m blocks, "
                f"1.00 veh/s, {int(n_seeds_4x4)} seeds)"
            ),
        ),
    )


SUITE_A_SCENARIOS: tuple[SuiteAScenarioSpec, ...] = build_suite_a_scenarios(
    n_seeds_3x3=10,
    n_seeds_hd=5,
    n_seeds_4x4=6,
    max_time_s=None,
)

V21_SUITE_A_SCENARIOS: tuple[SuiteAScenarioSpec, ...] = build_suite_a_scenarios(
    n_seeds_3x3=10,
    n_seeds_hd=10,
    n_seeds_4x4=10,
    max_time_s=420.0,
)

V22_SUITE_A_SCENARIOS: tuple[SuiteAScenarioSpec, ...] = build_suite_a_scenarios(
    n_seeds_3x3=10,
    n_seeds_hd=10,
    n_seeds_4x4=10,
    max_time_s=420.0,
    arms_primary=V22_SUITE_A_10_ARMS,
    arms_hd=V22_SUITE_A_10_ARMS,
)

V21_SUITE_D_SPEC: SuiteDScenarioSpec = SuiteDScenarioSpec()
V22_SUITE_D_SPEC: SuiteDScenarioSpec = SuiteDScenarioSpec(arms=V22_SUITE_D_8_ARMS)

PAIRED_METRICS_SPEC: tuple[tuple[str, bool], ...] = (
    ("mean_delay_all_s", True),
    ("p95_delay_all_s", True),
    ("nonstop_rate", False),
    ("throughput_veh_per_hr", False),
    ("completion_rate", False),
    ("collision_pairs", True),
    ("curve_auto_brake_steps", True),
)

SUITE_D_PAIRED_METRICS_SPEC: tuple[tuple[str, bool], ...] = (
    ("mean_delay_all_s", True),
    ("p95_delay_all_s", True),
    ("nonstop_rate", False),
    ("throughput_veh_per_hr", False),
    ("completion_rate", False),
    ("collision_pairs", True),
    ("curve_auto_brake_steps", True),
    ("ped_mean_wait_s", True),
    ("ped_p95_wait_s", True),
    ("ped_completion_rate", False),
    ("ped_collision_pairs", True),
    ("total_collision_pairs", True),
)


# =============================================================================
# Strict Zero-Shot Test Split Guard (Reverse I-R2 Check)
# =============================================================================


def validate_zero_shot_test_spec(topology_name: str, seed: int) -> TopologySpec:
    """Strictly verify `(topology_name, seed)` belongs exclusively to `ZERO_SHOT_TEST`."""
    assert_split_disjoint()
    if topology_name not in ZERO_SHOT_TEST_NAMES:
        raise ValueError(
            f"Suite A/B zero-shot guard rejected topology {topology_name!r}; "
            f"allowed ZERO_SHOT_TEST topologies: {sorted(ZERO_SHOT_TEST_NAMES)}."
        )
    if int(seed) not in ZERO_SHOT_TEST_SEEDS:
        raise ValueError(
            f"Suite A/B zero-shot guard rejected seed {seed}; not in ZERO_SHOT_TEST_SEEDS."
        )
    spec = ALL_TOPOLOGIES[topology_name]
    if spec.split != "zero_shot_test":
        raise ValueError(f"Topology {topology_name!r} has split={spec.split!r}, expected 'zero_shot_test'.")
    if not (spec.seed_min <= int(seed) <= spec.seed_max):
        raise ValueError(
            f"Seed {seed} outside ZERO_SHOT_TEST range [{spec.seed_min}, {spec.seed_max}] for {topology_name!r}."
        )
    return spec


# =============================================================================
# Collision Root-Cause Diagnostics & Network Geometry Profiler
# =============================================================================


def _profile_network_geometry(network: RoadNetwork) -> dict[str, Any]:
    """Compute structural geometry metrics (multi-lane edges, stub lanes, non-intersection merges)."""
    edge_lanes: dict[str, list[str]] = {}
    for lid, lane in network.lanes.items():
        edge_lanes.setdefault(lane.edge_id, []).append(lid)

    n_multilane_edges = sum(1 for lids in edge_lanes.values() if len(lids) > 1)
    max_lanes_per_edge = max((len(lids) for lids in edge_lanes.values()), default=0)

    interior_lens = [
        float(lane.length_m)
        for lane in network.lanes.values()
        if not lane.is_entry and not lane.is_exit
    ]
    n_short_stubs = sum(1 for L in interior_lens if L < 15.0)
    n_tiny_stubs = sum(1 for L in interior_lens if L < 5.0)

    n_non_inter_conflicts = 0
    for junc in network.junctions.values():
        if not junc.is_intersection and any(
            cz.conflict_type in ("crossing", "merging") for cz in junc.conflicts
        ):
            n_non_inter_conflicts += 1

    return {
        "n_intersections": len(network.intersections),
        "n_all_junctions": len(network.junctions),
        "n_signalized_intersections": sum(1 for j in network.intersections if j.signal_plan is not None),
        "n_unsignalized_intersections": sum(1 for j in network.intersections if j.signal_plan is None),
        "n_non_intersection_conflict_nodes": n_non_inter_conflicts,
        "n_lanes": len(network.lanes),
        "n_edges": len(edge_lanes),
        "n_multilane_edges": n_multilane_edges,
        "max_lanes_per_edge": max_lanes_per_edge,
        "n_movements": len(network.movements),
        "min_interior_lane_len_m": round(min(interior_lens), 2) if interior_lens else None,
        "n_short_stub_lanes_lt_15m": n_short_stubs,
        "n_tiny_stub_lanes_lt_5m": n_tiny_stubs,
    }


def _diagnose_collisions(sim: TrafficSimulator) -> dict[str, Any]:
    """Factual, programmatic root-cause breakdown for every colliding pair in `sim`."""
    if not sim.colliding_pairs:
        return {
            "n_colliding_pairs": 0,
            "n_collision_events": 0,
            "in_junction_pairs": 0,
            "out_of_junction_pairs": 0,
            "category_counts": {},
            "junction_pair_counts": {},
            "sample_pairs": [],
        }

    spec_by_id = {v.veh_id: v for v in sim.demand.vehicles}
    net = sim.network

    # Group events by canonical colliding pair (veh_i, veh_j)
    pair_events: dict[tuple[str, str], list[Any]] = {}
    for evt in sim.collision_events:
        key = (evt.veh_i, evt.veh_j)
        pair_events.setdefault(key, []).append(evt)

    category_counts: Counter[str] = Counter()
    junc_pair_counts: Counter[str] = Counter()
    in_junc_pairs = 0
    out_junc_pairs = 0
    sample_pairs: list[dict[str, Any]] = []

    for pair in sorted(pair_events.keys(), key=lambda p: (pair_events[p][0].t, p)):
        evts = pair_events[pair]
        first = evts[0]
        min_sd = min(float(e.signed_dist_m) for e in evts)
        vi, vj = pair
        si = spec_by_id.get(vi)
        sj = spec_by_id.get(vj)

        if first.in_junction:
            in_junc_pairs += 1
        else:
            out_junc_pairs += 1
        if first.junction_id is not None:
            junc_pair_counts[str(first.junction_id)] += 1

        # Classify structural cause factually from network topology + routes
        category = "unknown"
        junc = net.junctions.get(first.junction_id) if first.junction_id is not None else None
        if si is not None and sj is not None:
            lanes_i = set(si.route_lane_ids)
            lanes_j = set(sj.route_lane_ids)
            edges_i = set(si.route_edges)
            edges_j = set(sj.route_edges)
            shared_lanes = lanes_i & lanes_j
            shared_edges = edges_i & edges_j

            if first.in_junction and junc is not None:
                # Find movements traversed by vi and vj at this junction
                movs_i = [
                    net.movement_between(si.route_lane_ids[k], si.route_lane_ids[k + 1])
                    for k in range(len(si.route_lane_ids) - 1)
                ]
                movs_j = [
                    net.movement_between(sj.route_lane_ids[k], sj.route_lane_ids[k + 1])
                    for k in range(len(sj.route_lane_ids) - 1)
                ]
                jmovs_i = [m for m in movs_i if m is not None and m.junction_id == junc.junction_id]
                jmovs_j = [m for m in movs_j if m is not None and m.junction_id == junc.junction_id]

                if not junc.is_intersection:
                    category = "non_intersection_merge_or_split_node"
                elif jmovs_i and jmovs_j:
                    cz_types: set[str] = set()
                    same_mov = False
                    for mi in jmovs_i:
                        for mj in jmovs_j:
                            if mi.movement_id == mj.movement_id:
                                same_mov = True
                            cz = net.conflict_between(mi.movement_id, mj.movement_id)
                            if cz is not None:
                                cz_types.add(str(cz.conflict_type))
                    if same_mov:
                        category = "in_junction_same_movement_follow"
                    elif "crossing" in cz_types:
                        category = "in_junction_crossing"
                    elif "merging" in cz_types:
                        category = "in_junction_merging"
                    elif "diverging" in cz_types:
                        category = "in_junction_diverging"
                    else:
                        category = "in_junction_unregistered_multilane_overlap"
                else:
                    # One vehicle inside junction while the other is on an adjacent short stub/approach lane
                    category = "inter_junction_short_stub_or_adjacent_approach"
            else:
                if shared_lanes:
                    category = "midblock_same_lane_follow"
                elif shared_edges:
                    category = "midblock_parallel_multilane_overlap"
                else:
                    category = "midblock_adjacent_osm_geometry_overlap"

        category_counts[category] += 1
        if len(sample_pairs) < 8:
            sample_pairs.append(
                {
                    "veh_i": vi,
                    "veh_j": vj,
                    "first_t_s": round(float(first.t), 3),
                    "min_signed_dist_m": round(min_sd, 4),
                    "n_events": len(evts),
                    "in_junction": bool(first.in_junction),
                    "junction_id": first.junction_id,
                    "junction_is_intersection": bool(junc.is_intersection) if junc is not None else None,
                    "category": category,
                }
            )

    return {
        "n_colliding_pairs": len(pair_events),
        "n_collision_events": len(sim.collision_events),
        "in_junction_pairs": in_junc_pairs,
        "out_of_junction_pairs": out_junc_pairs,
        "category_counts": dict(sorted(category_counts.items())),
        "junction_pair_counts": dict(sorted(junc_pair_counts.items())),
        "sample_pairs": sample_pairs,
    }


def _sanitize_episode_metrics(
    raw_metrics: Mapping[str, Any],
    *,
    scenario: str,
    episode_key: str,
    arm: str,
    wall_time_s: float,
    mean_upstream_mod_dist_m: float = 0.0,
    n_upstream_mod_events: int = 0,
    collision_diagnostics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert raw `TrafficSimulator.episode_metrics()` into RFC-8259-safe episode record."""
    min_clr = float(raw_metrics["min_obb_clearance_m"])
    out: dict[str, Any] = {
        "scenario": scenario,
        "episode_key": episode_key,
        "arm": arm,
        "network_name": str(raw_metrics["network_name"]),
        "cohort_sha256": str(raw_metrics["cohort_sha256"]),
        "seed": int(raw_metrics["seed"]),
        "signal_mode": str(raw_metrics["signal_mode"]),
        "sim_time_s": round(float(raw_metrics["sim_time_s"]), 4),
        "wall_time_s": round(float(wall_time_s), 3),
        "n_total": int(raw_metrics["n_total"]),
        "n_completed": int(raw_metrics["n_completed"]),
        "n_active_end": int(raw_metrics["n_active_end"]),
        "n_queued_end": int(raw_metrics["n_queued_end"]),
        "completion_rate": round(float(raw_metrics["completion_rate"]), 6),
        "throughput_veh_per_hr": round(float(raw_metrics["throughput_veh_per_hr"]), 3),
        "mean_delay_completed_s": round(float(raw_metrics["mean_delay_completed_s"]), 6),
        "p95_delay_completed_s": round(float(raw_metrics["p95_delay_completed_s"]), 6),
        "mean_delay_all_s": round(float(raw_metrics["mean_delay_all_s"]), 6),
        "p95_delay_all_s": round(float(raw_metrics["p95_delay_all_s"]), 6),
        "mean_depart_delay_s": round(float(raw_metrics["mean_depart_delay_s"]), 6),
        "max_depart_delay_s": round(float(raw_metrics["max_depart_delay_s"]), 6),
        "nonstop_rate": round(float(raw_metrics["nonstop_rate"]), 6),
        "nonstop_rate_completed": round(float(raw_metrics["nonstop_rate_completed"]), 6),
        "collision_pairs": int(raw_metrics["collision_pairs"]),
        "collision_events": int(raw_metrics["collision_events"]),
        "min_obb_clearance_m": round(min_clr, 6) if math.isfinite(min_clr) else None,
        "teleport_count": int(raw_metrics["teleport_count"]),
        "max_v_violation_mps": float(raw_metrics["max_v_violation_mps"]),
        "max_a_violation_mps2": float(raw_metrics["max_a_violation_mps2"]),
        "max_jerk_violation_mps3": float(raw_metrics["max_jerk_violation_mps3"]),
        "max_friction_violation_mps2": float(raw_metrics["max_friction_violation_mps2"]),
        "max_kinematic_violation": float(
            max(
                float(raw_metrics["max_v_violation_mps"]),
                float(raw_metrics["max_a_violation_mps2"]),
                float(raw_metrics["max_jerk_violation_mps3"]),
                float(raw_metrics["max_friction_violation_mps2"]),
            )
        ),
        "curve_auto_brake_steps": int(raw_metrics["curve_auto_brake_steps"]),
        "nan_detected": bool(raw_metrics["nan_detected"]),
        "mean_upstream_mod_dist_m": round(float(mean_upstream_mod_dist_m), 3),
        "n_upstream_mod_events": int(n_upstream_mod_events),
    }
    if collision_diagnostics is not None:
        out["collision_diagnostics"] = dict(collision_diagnostics)
    if extra:
        out.update(extra)
    return out


# =============================================================================
# Controller Factory & Worker Pool State (Mac Resource Safe: 1 Thread / Worker)
# =============================================================================

_WORKER_STATE: dict[str, Any] = {}


def _load_meu_config_from_meta(pol_meta: Mapping[str, Any]) -> MEUConfig:
    if "meu_config" not in pol_meta or not isinstance(pol_meta["meu_config"], Mapping):
        raise ValueError("Policy metadata missing required 'meu_config' mapping.")
    raw_cfg = pol_meta["meu_config"]
    kwargs: dict[str, Any] = {}
    for k in ("lambda_coll", "gamma_dev", "effort_weight", "j_max_mps3", "mu_lat"):
        if k in raw_cfg:
            val = float(raw_cfg[k])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite MEU config value for {k!r}: {raw_cfg[k]!r}.")
            kwargs[k] = val
    return MEUConfig(**kwargs)


def _assert_episode_metrics_finite(raw_metrics: Mapping[str, Any], ep_key: str, arm: str) -> None:
    """Fail loudly on any NaN or non-finite scalar metric emitted by simulation."""
    if bool(raw_metrics.get("nan_detected", False)):
        msg = f"NaN detected in simulator metrics for {ep_key} arm={arm!r}."
        logger.error(msg)
        raise RuntimeError(msg)
    for k in (
        "mean_delay_all_s",
        "p95_delay_all_s",
        "completion_rate",
        "throughput_veh_per_hr",
        "nonstop_rate",
        "max_v_violation_mps",
        "max_a_violation_mps2",
        "max_jerk_violation_mps3",
        "max_friction_violation_mps2",
    ):
        v = float(raw_metrics[k])
        if not math.isfinite(v):
            msg = f"Non-finite metric {k}={v!r} for {ep_key} arm={arm!r}."
            logger.error(msg)
            raise RuntimeError(msg)


def _worker_init(
    dbn_ckpt_str: str,
    dbn_meta_str: str,
    pol_ckpt_str: str,
    pol_meta_str: str,
) -> None:
    """Initialize process-local models & caches strictly single-threaded per worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    dbn, dbn_meta = load_trained_dbn(dbn_ckpt_str, dbn_meta_str, verify_sha256=True, device="cpu")
    pol, pol_meta = load_trained_policy(pol_ckpt_str, pol_meta_str, verify_sha256=True, device="cpu")
    meu_cfg = _load_meu_config_from_meta(pol_meta)

    _WORKER_STATE.clear()
    _WORKER_STATE["dbn"] = dbn
    _WORKER_STATE["dbn_meta"] = dbn_meta
    _WORKER_STATE["pol"] = pol
    _WORKER_STATE["pol_meta"] = pol_meta
    _WORKER_STATE["meu_cfg"] = meu_cfg
    _WORKER_STATE["grid_nets"] = {}
    _WORKER_STATE["rw_bundles"] = {}


def _get_worker_grid_network(topology_name: str) -> RoadNetwork:
    cache: dict[str, RoadNetwork] = _WORKER_STATE["grid_nets"]
    net = cache.get(topology_name)
    if net is None:
        spec = ALL_TOPOLOGIES[topology_name]
        net = spec.build_network()
        cache[topology_name] = net
    return net


def _get_worker_rw_bundle(benchmark_id: str) -> MunicipalScenarioBundle:
    cache: dict[str, MunicipalScenarioBundle] = _WORKER_STATE["rw_bundles"]
    bundle = cache.get(benchmark_id)
    if bundle is None:
        bundle = load_municipal_benchmark(
            benchmark_id,
            verify_sha256=True,
            ensure_valid_protected_signals=True,
        )
        cache[benchmark_id] = bundle
    return bundle


def build_arm_controller(
    arm_name: str,
    dbn: NeuralDBNUpdater,
    pol: DBNWeavingPolicy,
    meu_cfg: MEUConfig,
    *,
    seed: int,
    record_snapshots: bool = False,
    ablation_default_mode: Literal["pure", "meu"] = "meu",
) -> tuple[Literal["none", "fixed", "external"], Any]:
    """Instantiate `(signal_mode, controller)` for one canonical benchmark arm."""
    if arm_name == "neural_dbn_meu":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="meu",
                ablation="none",
                meu_config=meu_cfg,
                deterministic=True,
                record_snapshots=record_snapshots,
            ),
        )
    if arm_name == "neural_dbn_pure":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="pure",
                ablation="none",
                meu_config=meu_cfg,
                deterministic=True,
                record_snapshots=record_snapshots,
            ),
        )
    if arm_name == "ablation_empty_edges":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode=ablation_default_mode,
                ablation="empty_edges",
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_uniform_cpd":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode=ablation_default_mode,
                ablation="uniform_cpd",
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_shuffled_parents":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode=ablation_default_mode,
                ablation="shuffled_parents",
                ablation_seed=42,
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_uniform_cpd_meu":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="meu",
                ablation="uniform_cpd",
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_empty_edges_meu":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="meu",
                ablation="empty_edges",
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_shuffled_parents_meu":
        return (
            "none",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="meu",
                ablation="shuffled_parents",
                ablation_seed=42,
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "signal_matched_maxpressure":
        return (
            "external",
            MatchedMaxPressureSignalController(
                min_green_s=8.0,
                max_green_s=45.0,
                yellow_s=3.0,
                all_red_s=1.0,
                seed=int(seed),
            ),
        )
    if arm_name == "signal_matched_fixed":
        return ("fixed", MatchedFixedSignalController(seed=int(seed)))
    if arm_name == "signal_human_realistic":
        return ("fixed", RealisticHumanSignalController(seed=int(seed)))
    if arm_name == "unsignalized_yield":
        return ("none", UnsignalizedYieldController(seed=int(seed)))
    raise ValueError(f"Unknown benchmark arm {arm_name!r}.")


def build_suite_d_controller(
    arm_name: str,
    dbn: NeuralDBNUpdater,
    pol: DBNWeavingPolicy,
    meu_cfg: MEUConfig,
    *,
    seed: int,
    record_snapshots: bool = False,
    ablation_default_mode: Literal["pure", "meu"] = "meu",
) -> tuple[
    Literal["none", "fixed", "external"],
    Literal["lightless_curb_assertive", "signalized_walk"],
    Any,
]:
    """Instantiate `(signal_mode, ped_mode, controller)` for one Suite D pedestrian benchmark arm."""
    if arm_name == "neural_dbn_meu":
        return (
            "none",
            "lightless_curb_assertive",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="meu",
                ablation="none",
                meu_config=meu_cfg,
                deterministic=True,
                record_snapshots=record_snapshots,
            ),
        )
    if arm_name == "neural_dbn_pure":
        return (
            "none",
            "lightless_curb_assertive",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="pure",
                ablation="none",
                meu_config=meu_cfg,
                deterministic=True,
                record_snapshots=record_snapshots,
            ),
        )
    if arm_name == "ablation_empty_edges":
        return (
            "none",
            "lightless_curb_assertive",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode=ablation_default_mode,
                ablation="empty_edges",
                ablation_seed=int(seed),
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_uniform_cpd":
        return (
            "none",
            "lightless_curb_assertive",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode=ablation_default_mode,
                ablation="uniform_cpd",
                ablation_seed=int(seed),
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "ablation_uniform_cpd_meu":
        return (
            "none",
            "lightless_curb_assertive",
            EmergentDBNCoordinator(
                dbn,
                pol,
                mode="meu",
                ablation="uniform_cpd",
                ablation_seed=int(seed),
                meu_config=meu_cfg,
                deterministic=True,
            ),
        )
    if arm_name == "signal_matched_maxpressure_ped":
        return (
            "external",
            "signalized_walk",
            SignalPedestrianYieldWrapper(
                MatchedMaxPressureSignalController(
                    min_green_s=8.0,
                    max_green_s=45.0,
                    yellow_s=3.0,
                    all_red_s=1.0,
                    seed=int(seed),
                )
            ),
        )
    if arm_name == "signal_matched_fixed_ped":
        return (
            "fixed",
            "signalized_walk",
            SignalPedestrianYieldWrapper(MatchedFixedSignalController(seed=int(seed))),
        )
    if arm_name == "signal_human_realistic_ped":
        return (
            "fixed",
            "signalized_walk",
            SignalPedestrianYieldWrapper(RealisticHumanSignalController(seed=int(seed))),
        )
    raise ValueError(f"Unknown Suite D benchmark arm {arm_name!r}.")


def _export_bound_trace(
    sim: TrafficSimulator,
    ctrl: Any,
    *,
    trace_out_str: str,
    snaps_out_str: str | None,
    record_snaps: bool,
    meta_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Write lossless `sim.export_trace()` JSON + optional DBN snapshots with portable paths & SHA-256s."""
    trace_obj = sim.export_trace()
    if not trace_obj.get("frames"):
        raise RuntimeError(f"Exported trace {trace_out_str!r} contains zero frames.")
    trace_path = Path(trace_out_str)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(
        json.dumps(trace_obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
        encoding="utf-8",
    )
    t_file_sha = file_sha256(trace_path)
    metrics = trace_obj["metrics"]
    min_obb = float(metrics["min_obb_clearance_m"])
    trace_meta: dict[str, Any] = {
        **dict(meta_fields),
        "cohort_sha256": str(trace_obj["cohort_sha256"]),
        "trace_sha256": str(trace_obj["trace_sha256"]),
        "frames_sha256": str(trace_obj["frames_sha256"]),
        "file_sha256": t_file_sha,
        "file_name": trace_path.name,
        "rel_path": _to_portable_relpath(trace_path),
        "n_frames": len(trace_obj["frames"]),
        "collision_pairs": int(metrics["collision_pairs"]),
        "min_obb_clearance_m": round(min_obb, 6) if math.isfinite(min_obb) else None,
        "mean_delay_all_s": round(float(metrics["mean_delay_all_s"]), 4),
        "nonstop_rate": round(float(metrics["nonstop_rate"]), 4),
        "completion_rate": round(float(metrics["completion_rate"]), 4),
        "curve_auto_brake_steps": int(metrics["curve_auto_brake_steps"]),
    }
    if "ped_cohort_sha256" in trace_obj:
        min_ped = float(metrics.get("min_ped_clearance_m", float("inf")))
        trace_meta["ped_cohort_sha256"] = str(trace_obj["ped_cohort_sha256"])
        trace_meta["ped_collision_pairs"] = int(metrics.get("ped_collision_pairs", 0))
        trace_meta["min_ped_clearance_m"] = round(min_ped, 6) if math.isfinite(min_ped) else None
        trace_meta["ped_mean_wait_s"] = round(float(metrics.get("ped_mean_wait_s", 0.0)), 4)
        trace_meta["ped_completion_rate"] = round(float(metrics.get("ped_completion_rate", 0.0)), 4)

    if record_snaps and snaps_out_str is not None and isinstance(ctrl, EmergentDBNCoordinator):
        if not ctrl.snapshots:
            raise RuntimeError(f"Expected recorded DBN snapshots for {trace_path.name}, got 0 snapshots.")
        snaps_path = Path(snaps_out_str)
        snaps_path.parent.mkdir(parents=True, exist_ok=True)
        snaps_payload = {
            **dict(meta_fields),
            "cohort_sha256": str(trace_obj["cohort_sha256"]),
            "trace_sha256": str(trace_obj["trace_sha256"]),
            "n_snapshots": len(ctrl.snapshots),
            "snapshots": ctrl.snapshots,
        }
        if "ped_cohort_sha256" in trace_obj:
            snaps_payload["ped_cohort_sha256"] = str(trace_obj["ped_cohort_sha256"])
        snaps_path.write_text(
            json.dumps(snaps_payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
            encoding="utf-8",
        )
        trace_meta["dbn_snapshots_file_name"] = snaps_path.name
        trace_meta["dbn_snapshots_rel_path"] = _to_portable_relpath(snaps_path)
        trace_meta["dbn_snapshots_sha256"] = file_sha256(snaps_path)
        trace_meta["dbn_n_snapshots"] = len(ctrl.snapshots)
    return trace_meta


def _run_suite_a_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Worker entrypoint for one `(scenario, seed, arm)` episode in Suite A."""
    scenario_id = str(task["scenario_id"])
    topology_name = str(task["topology_name"])
    seed = int(task["seed"])
    duration_s = float(task["duration_s"])
    rate = float(task["arrival_rate_veh_per_s"])
    max_time_s = float(task["max_time_s"])
    arm = str(task["arm"])
    ablation_default_mode: Literal["pure", "meu"] = task.get("ablation_default_mode", "meu")
    trace_out_str: str | None = task.get("trace_out_path")
    snaps_out_str: str | None = task.get("snapshots_out_path")
    trace_key: str | None = task.get("trace_key")

    validate_zero_shot_test_spec(topology_name, seed)
    network = _get_worker_grid_network(topology_name)
    demand = generate_random_demand(
        network,
        seed=seed,
        duration_s=duration_s,
        arrival_rate_veh_per_s=rate,
    )

    record_trace = trace_out_str is not None
    record_snaps = snaps_out_str is not None and arm in V22_DBN_SNAPSHOT_ARMS
    sig_mode, ctrl = build_arm_controller(
        arm,
        _WORKER_STATE["dbn"],
        _WORKER_STATE["pol"],
        _WORKER_STATE["meu_cfg"],
        seed=seed,
        record_snapshots=record_snaps,
        ablation_default_mode=ablation_default_mode,
    )

    t0 = time.perf_counter()
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=0.10,
        dt_phys=0.02,
        signal_mode=sig_mode,
        record_trace=record_trace,
        r_comm_m=R_COMM_DEFAULT_M,
    )
    ctrl.reset(network)
    raw_metrics = sim.run(ctrl, max_time_s=max_time_s)
    wall_s = time.perf_counter() - t0

    ep_key = f"{scenario_id}:seed={seed}"
    _assert_episode_metrics_finite(raw_metrics, ep_key, arm)

    mod_dist = float(ctrl.mean_upstream_mod_dist_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0.0
    mod_events = len(ctrl.upstream_mod_distances_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0
    diag = _diagnose_collisions(sim)

    ep_record = _sanitize_episode_metrics(
        raw_metrics,
        scenario=scenario_id,
        episode_key=ep_key,
        arm=arm,
        wall_time_s=wall_s,
        mean_upstream_mod_dist_m=mod_dist,
        n_upstream_mod_events=mod_events,
        collision_diagnostics=diag,
        extra={
            "topology_name": topology_name,
            "duration_s": duration_s,
            "arrival_rate_veh_per_s": rate,
            "max_time_s": max_time_s,
            "coordinator_mode": ctrl.mode if isinstance(ctrl, EmergentDBNCoordinator) else "baseline",
            "ablation_mode": ctrl.ablation if isinstance(ctrl, EmergentDBNCoordinator) else "none",
        },
    )

    trace_meta: dict[str, Any] | None = None
    if record_trace and trace_out_str is not None:
        tkey = trace_key if trace_key is not None else arm
        trace_meta = _export_bound_trace(
            sim,
            ctrl,
            trace_out_str=trace_out_str,
            snaps_out_str=snaps_out_str,
            record_snaps=record_snaps,
            meta_fields={
                "scenario_id": scenario_id,
                "topology_name": topology_name,
                "seed": seed,
                "arm": arm,
                "trace_kind": "phase1_grid",
                "trace_key": tkey,
            },
        )

    return ep_record, trace_meta


def _run_suite_c_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Worker entrypoint for one `(benchmark_id, window_index, arm)` episode in Suite C."""
    benchmark_id = str(task["benchmark_id"])
    window_index = int(task["window_index"])
    arm = str(task["arm"])
    ablation_default_mode: Literal["pure", "meu"] = task.get("ablation_default_mode", "meu")
    drain_buffer_s = float(task.get("drain_buffer_s", 200.0))
    trace_out_str: str | None = task.get("trace_out_path")
    snaps_out_str: str | None = task.get("snapshots_out_path")
    trace_key: str | None = task.get("trace_key")

    bundle = _get_worker_rw_bundle(benchmark_id)
    win = bundle.windows[window_index]
    network = bundle.network
    demand = win.cohort
    max_time_override = task.get("max_time_s")
    max_time_s = float(max_time_override) if max_time_override is not None else float(demand.duration_s) + drain_buffer_s
    ctrl_seed = 100 + window_index

    record_trace = trace_out_str is not None
    record_snaps = snaps_out_str is not None and arm in V22_DBN_SNAPSHOT_ARMS
    sig_mode, ctrl = build_arm_controller(
        arm,
        _WORKER_STATE["dbn"],
        _WORKER_STATE["pol"],
        _WORKER_STATE["meu_cfg"],
        seed=ctrl_seed,
        record_snapshots=record_snaps,
        ablation_default_mode=ablation_default_mode,
    )

    t0 = time.perf_counter()
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=0.10,
        dt_phys=0.02,
        signal_mode=sig_mode,
        record_trace=record_trace,
        r_comm_m=R_COMM_DEFAULT_M,
    )
    ctrl.reset(network)
    raw_metrics = sim.run(ctrl, max_time_s=max_time_s)
    wall_s = time.perf_counter() - t0

    ep_key = f"{benchmark_id}:W{window_index}"
    _assert_episode_metrics_finite(raw_metrics, ep_key, arm)

    mod_dist = float(ctrl.mean_upstream_mod_dist_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0.0
    mod_events = len(ctrl.upstream_mod_distances_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0
    diag = _diagnose_collisions(sim)

    ep_record = _sanitize_episode_metrics(
        raw_metrics,
        scenario=benchmark_id,
        episode_key=ep_key,
        arm=arm,
        wall_time_s=wall_s,
        mean_upstream_mod_dist_m=mod_dist,
        n_upstream_mod_events=mod_events,
        collision_diagnostics=diag,
        extra={
            "window_index": window_index,
            "source_t_start_s": float(win.source_t_start_s),
            "source_t_end_s": float(win.source_t_end_s),
            "n_raw_trips_in_window": int(win.n_raw_trips_in_window),
            "n_routed_vehicles": int(win.n_routed_vehicles),
            "max_time_s": max_time_s,
            "coordinator_mode": ctrl.mode if isinstance(ctrl, EmergentDBNCoordinator) else "baseline",
            "ablation_mode": ctrl.ablation if isinstance(ctrl, EmergentDBNCoordinator) else "none",
        },
    )

    trace_meta: dict[str, Any] | None = None
    if record_trace and trace_out_str is not None:
        tkey = trace_key if trace_key is not None else f"realworld_{benchmark_id}_W{window_index}_{arm}"
        trace_meta = _export_bound_trace(
            sim,
            ctrl,
            trace_out_str=trace_out_str,
            snaps_out_str=snaps_out_str,
            record_snaps=record_snaps,
            meta_fields={
                "scenario_id": benchmark_id,
                "benchmark_id": benchmark_id,
                "window_index": window_index,
                "arm": arm,
                "trace_kind": "realworld_municipal",
                "trace_key": tkey,
            },
        )

    return ep_record, trace_meta


def _run_suite_d_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Worker entrypoint for one `(scenario, seed, arm)` Phase 2 pedestrian episode in Suite D."""
    scenario_id = str(task["scenario_id"])
    topology_name = str(task["topology_name"])
    seed = int(task["seed"])
    duration_s = float(task["duration_s"])
    veh_rate = float(task["arrival_rate_veh_per_s"])
    ped_rate = float(task["ped_rate_per_junction_s"])
    max_time_s = float(task["max_time_s"])
    arm = str(task["arm"])
    ablation_default_mode: Literal["pure", "meu"] = task.get("ablation_default_mode", "meu")
    trace_out_str: str | None = task.get("trace_out_path")
    snaps_out_str: str | None = task.get("snapshots_out_path")
    trace_key: str | None = task.get("trace_key")

    validate_zero_shot_test_spec(topology_name, seed)
    network = _get_worker_grid_network(topology_name)
    demand = generate_random_demand(
        network,
        seed=seed,
        duration_s=duration_s,
        arrival_rate_veh_per_s=veh_rate,
    )
    ped_cohort = generate_pedestrian_demand(
        network,
        seed=seed,
        duration_s=duration_s,
        arrival_rate_per_junction_s=ped_rate,
    )

    record_trace = trace_out_str is not None
    record_snaps = snaps_out_str is not None and arm in V22_DBN_SNAPSHOT_ARMS
    sig_mode, ped_mode, ctrl = build_suite_d_controller(
        arm,
        _WORKER_STATE["dbn"],
        _WORKER_STATE["pol"],
        _WORKER_STATE["meu_cfg"],
        seed=seed,
        record_snapshots=record_snaps,
        ablation_default_mode=ablation_default_mode,
    )

    t0 = time.perf_counter()
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=0.10,
        dt_phys=0.02,
        signal_mode=sig_mode,
        record_trace=record_trace,
        r_comm_m=R_COMM_DEFAULT_M,
        pedestrian_cohort=ped_cohort,
        ped_mode=ped_mode,
    )
    ctrl.reset(network)
    raw_metrics = sim.run(ctrl, max_time_s=max_time_s)
    wall_s = time.perf_counter() - t0

    ep_key = f"{scenario_id}:seed={seed}"
    _assert_episode_metrics_finite(raw_metrics, ep_key, arm)

    mod_dist = float(ctrl.mean_upstream_mod_dist_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0.0
    mod_events = len(ctrl.upstream_mod_distances_m) if isinstance(ctrl, EmergentDBNCoordinator) else 0
    diag = _diagnose_collisions(sim)

    min_ped_clr = float(raw_metrics.get("min_ped_clearance_m", float("inf")))
    veh_cols = int(raw_metrics["collision_pairs"])
    ped_cols = int(raw_metrics.get("ped_collision_pairs", 0))
    ep_record = _sanitize_episode_metrics(
        raw_metrics,
        scenario=scenario_id,
        episode_key=ep_key,
        arm=arm,
        wall_time_s=wall_s,
        mean_upstream_mod_dist_m=mod_dist,
        n_upstream_mod_events=mod_events,
        collision_diagnostics=diag,
        extra={
            "topology_name": topology_name,
            "duration_s": duration_s,
            "arrival_rate_veh_per_s": veh_rate,
            "ped_rate_per_junction_s": ped_rate,
            "max_time_s": max_time_s,
            "ped_mode": ped_mode,
            "coordinator_mode": ctrl.mode if isinstance(ctrl, EmergentDBNCoordinator) else "baseline",
            "ablation_mode": ctrl.ablation if isinstance(ctrl, EmergentDBNCoordinator) else "none",
            "ped_cohort_sha256": str(raw_metrics.get("ped_cohort_sha256", ped_cohort.ped_cohort_sha256)),
            "ped_total": int(raw_metrics.get("ped_total", len(ped_cohort.pedestrians))),
            "ped_completed": int(raw_metrics.get("ped_completed", 0)),
            "ped_completion_rate": round(float(raw_metrics.get("ped_completion_rate", 0.0)), 6),
            "ped_mean_wait_s": round(float(raw_metrics.get("ped_mean_wait_s", 0.0)), 6),
            "ped_p95_wait_s": round(float(raw_metrics.get("ped_p95_wait_s", 0.0)), 6),
            "ped_mean_crossing_delay_s": round(float(raw_metrics.get("ped_mean_crossing_delay_s", 0.0)), 6),
            "ped_collision_pairs": ped_cols,
            "ped_collision_events": int(raw_metrics.get("ped_collision_events", 0)),
            "min_ped_clearance_m": round(min_ped_clr, 6) if math.isfinite(min_ped_clr) else None,
            "total_collision_pairs": veh_cols + ped_cols,
        },
    )

    trace_meta: dict[str, Any] | None = None
    if record_trace and trace_out_str is not None:
        tkey = trace_key if trace_key is not None else f"phase2_{arm}"
        trace_meta = _export_bound_trace(
            sim,
            ctrl,
            trace_out_str=trace_out_str,
            snaps_out_str=snaps_out_str,
            record_snaps=record_snaps,
            meta_fields={
                "scenario_id": scenario_id,
                "topology_name": topology_name,
                "seed": seed,
                "arm": arm,
                "trace_kind": "phase2_pedestrians",
                "trace_key": tkey,
            },
        )

    return ep_record, trace_meta


def assert_ped_cohort_parity(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_keys: Sequence[str] | None = None,
) -> dict[str, str]:
    """Verify 100% `ped_cohort_sha256` and episode-key parity across all Suite D arms."""
    if not arm_episodes:
        raise ValueError("No arms provided for pedestrian cohort parity verification.")
    canonical: dict[str, str] = {}
    errors: list[str] = []
    arm_key_sets: dict[str, set[str]] = {}
    for arm in sorted(arm_episodes.keys()):
        seen: set[str] = set()
        for ep in arm_episodes[arm]:
            key = str(ep["episode_key"])
            if key in seen:
                errors.append(f"Duplicate Suite D key {key!r} in arm {arm!r}.")
            seen.add(key)
            psha = ep.get("ped_cohort_sha256")
            if not isinstance(psha, str) or len(psha) != 64:
                errors.append(f"Malformed ped_cohort_sha256 in arm {arm!r} for {key!r}: {psha!r}.")
                continue
            if key not in canonical:
                canonical[key] = psha
            elif canonical[key] != psha:
                errors.append(
                    f"Pedestrian cohort SHA-256 mismatch for {key!r}: arm {arm!r} has {psha[:12]}... "
                    f"vs canonical {canonical[key][:12]}..."
                )
        arm_key_sets[arm] = seen
    if expected_keys is not None:
        exp_set = set(expected_keys)
        for arm, seen in arm_key_sets.items():
            if seen != exp_set:
                errors.append(f"Arm {arm!r} key set mismatch vs pre-registered Suite D keys.")
    if errors:
        raise ValueError("Suite D pedestrian cohort parity check failed:\n  - " + "\n  - ".join(errors))
    return canonical


def aggregate_suite_d_metrics(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate both vehicle and pedestrian metrics for Suite D episodes."""
    agg = aggregate_episode_metrics(episodes)
    n_ep = len(episodes)
    ped_totals = [int(ep.get("ped_total", 0)) for ep in episodes]
    ped_comps = [int(ep.get("ped_completed", 0)) for ep in episodes]
    ped_comp_rates = [float(ep.get("ped_completion_rate", 0.0)) for ep in episodes]
    ped_waits = [float(ep.get("ped_mean_wait_s", 0.0)) for ep in episodes]
    ped_p95s = [float(ep.get("ped_p95_wait_s", 0.0)) for ep in episodes]
    ped_cdelays = [float(ep.get("ped_mean_crossing_delay_s", 0.0)) for ep in episodes]
    ped_cols = [int(ep.get("ped_collision_pairs", 0)) for ep in episodes]
    ped_col_evts = [int(ep.get("ped_collision_events", 0)) for ep in episodes]
    tot_cols = [int(ep.get("collision_pairs", 0)) + int(ep.get("ped_collision_pairs", 0)) for ep in episodes]
    finite_pclr = [
        float(ep["min_ped_clearance_m"])
        for ep in episodes
        if ep.get("min_ped_clearance_m") is not None and math.isfinite(float(ep["min_ped_clearance_m"]))
    ]
    agg.update(
        {
            "total_pedestrians": int(sum(ped_totals)),
            "total_ped_completed": int(sum(ped_comps)),
            "ped_completion_rate": round(float(np.mean(ped_comp_rates)), 4),
            "ped_mean_wait_s": round(float(np.mean(ped_waits)), 4),
            "ped_std_wait_s": round(float(np.std(ped_waits, ddof=1)) if n_ep > 1 else 0.0, 4),
            "ped_median_wait_s": round(float(np.median(ped_waits)), 4),
            "ped_p95_wait_s": round(float(np.mean(ped_p95s)), 4),
            "ped_mean_crossing_delay_s": round(float(np.mean(ped_cdelays)), 4),
            "total_ped_collision_pairs": int(sum(ped_cols)),
            "total_ped_collision_events": int(sum(ped_col_evts)),
            "mean_ped_collisions_per_ep": round(float(np.mean(ped_cols)), 4),
            "zero_ped_collision_episodes": int(sum(1 for c in ped_cols if c == 0)),
            "total_combined_collision_pairs": int(sum(tot_cols)),
            "zero_any_collision_episodes": int(sum(1 for c in tot_cols if c == 0)),
            "min_ped_clearance_m": round(float(min(finite_pclr)), 4) if finite_pclr else None,
            "mean_min_ped_clearance_m": round(float(np.mean(finite_pclr)), 4) if finite_pclr else None,
        }
    )
    return agg


def _mean_t_ci95(values: Sequence[float]) -> dict[str, float]:
    """Compute sample mean, std, 95% t-CI half-width, min, and max for Phase 2 JSON/plot parity."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0}
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}.get(
        n - 1, 1.96
    )
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = t_crit * (std_v / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "ci95": round(ci, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _export_phase2_n10_json_and_fig4(
    suite_d_data: Mapping[str, Any],
    models_meta: Mapping[str, Any],
    trace_metas: Mapping[str, Any] | None,
    out_root: Path,
    *,
    version_tag: str = "v22",
) -> dict[str, Any]:
    """Write standalone `phase2_<vtag>_n10_results.json` and `fig4_phase2_pedestrian_comparison_<vtag>.png`."""
    vtag = version_tag.strip().lower()
    is_v22 = vtag == "v22"
    primary_arm = "neural_dbn_pure" if is_v22 else "neural_dbn_meu"
    arms = list(suite_d_data["arms"])
    seeds = [int(s) for s in suite_d_data["seeds"]]
    eps_by_arm = suite_d_data["episodes_by_arm"]

    per_seed: dict[str, Any] = {}
    for idx, s in enumerate(seeds):
        ref_ep = eps_by_arm[arms[0]][idx]
        per_seed[str(s)] = {
            "seed": s,
            "cohort_sha256": str(ref_ep["cohort_sha256"]),
            "ped_cohort_sha256": str(ref_ep["ped_cohort_sha256"]),
            "n_vehicles": int(ref_ep["n_total"]),
            "n_pedestrians": int(ref_ep["ped_total"]),
            "policies": {arm: dict(eps_by_arm[arm][idx]) for arm in arms},
        }

    summary_by_policy: dict[str, Any] = {}
    for arm in arms:
        rows = eps_by_arm[arm]
        v_clrs = [r["min_obb_clearance_m"] for r in rows if r.get("min_obb_clearance_m") is not None]
        p_clrs = [r["min_ped_clearance_m"] for r in rows if r.get("min_ped_clearance_m") is not None]
        summary_by_policy[arm] = {
            "n_seeds": len(rows),
            "total_veh_collision_pairs": int(sum(int(r["collision_pairs"]) for r in rows)),
            "total_ped_collision_pairs": int(sum(int(r["ped_collision_pairs"]) for r in rows)),
            "total_curve_auto_brake_steps": int(sum(int(r.get("curve_auto_brake_steps", 0)) for r in rows)),
            "worst_min_obb_clearance_m": round(float(min(v_clrs)), 5) if v_clrs else None,
            "worst_min_ped_clearance_m": round(float(min(p_clrs)), 5) if p_clrs else None,
            "mean_delay_all_s": _mean_t_ci95([float(r["mean_delay_all_s"]) for r in rows]),
            "p95_delay_all_s": _mean_t_ci95([float(r["p95_delay_all_s"]) for r in rows]),
            "nonstop_rate": _mean_t_ci95([float(r["nonstop_rate"]) for r in rows]),
            "completion_rate": _mean_t_ci95([float(r["completion_rate"]) for r in rows]),
            "throughput_veh_per_hr": _mean_t_ci95([float(r["throughput_veh_per_hr"]) for r in rows]),
            "ped_mean_wait_s": _mean_t_ci95([float(r["ped_mean_wait_s"]) for r in rows]),
            "ped_p95_wait_s": _mean_t_ci95([float(r["ped_p95_wait_s"]) for r in rows]),
            "ped_completion_rate": _mean_t_ci95([float(r["ped_completion_rate"]) for r in rows]),
        }

    def _build_paired_summary(ref_arm: str) -> dict[str, Any]:
        out_p: dict[str, Any] = {}
        dbn_rows = eps_by_arm[ref_arm]
        for arm in arms:
            if arm == ref_arm:
                continue
            other_rows = eps_by_arm[arm]
            d_delay = [float(o["mean_delay_all_s"]) - float(d["mean_delay_all_s"]) for d, o in zip(dbn_rows, other_rows)]
            d_pwait = [float(o["ped_mean_wait_s"]) - float(d["ped_mean_wait_s"]) for d, o in zip(dbn_rows, other_rows)]
            delay_ratio = float(np.mean([float(o["mean_delay_all_s"]) for o in other_rows])) / max(
                1e-6, float(np.mean([float(d["mean_delay_all_s"]) for d in dbn_rows]))
            )
            pwait_ratio = float(np.mean([float(o["ped_mean_wait_s"]) for o in other_rows])) / max(
                1e-6, float(np.mean([float(d["ped_mean_wait_s"]) for d in dbn_rows]))
            )
            out_p[arm] = {
                "veh_delay_saved_s": _mean_t_ci95(d_delay),
                "veh_delay_reduction_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, delay_ratio)), 2),
                "ped_wait_saved_s": _mean_t_ci95(d_pwait),
                "ped_wait_reduction_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, pwait_ratio)), 2),
            }
        return out_p

    paired_vs_pure = _build_paired_summary("neural_dbn_pure") if "neural_dbn_pure" in eps_by_arm else {}
    paired_vs_meu = _build_paired_summary("neural_dbn_meu") if "neural_dbn_meu" in eps_by_arm else {}

    file_tag = "v22" if is_v22 else "v21"
    p2_payload: dict[str, Any] = {
        "benchmark": f"{file_tag}_suite_d_phase2_zeroshot_pedestrians_n{len(seeds)}",
        "primary_arm": primary_arm,
        "topology": str(suite_d_data["topology_name"]),
        "seeds": seeds,
        "duration_s": float(suite_d_data["duration_s"]),
        "max_time_s": float(suite_d_data["max_time_s"]),
        "veh_rate": float(suite_d_data["arrival_rate_veh_per_s"]),
        "ped_rate": float(suite_d_data["ped_rate_per_junction_s"]),
        "cohort_parity_verified": True,
        "ped_cohort_parity_verified": True,
        "checkpoints": {
            "dbn_path": _to_portable_relpath(models_meta["dbn_checkpoint_path"]),
            "dbn_sha256": str(models_meta["dbn_checkpoint_sha256"]),
            "policy_path": _to_portable_relpath(models_meta["policy_checkpoint_path"]),
            "policy_sha256": str(models_meta["policy_checkpoint_sha256"]),
        },
        "traces_seed5000": dict(trace_metas) if trace_metas else {},
        "summary_by_policy": summary_by_policy,
        "summary_by_arm": suite_d_data["summary_by_arm"],
        "paired_vs_neural_dbn_pure": paired_vs_pure,
        "paired_vs_neural_dbn_meu": paired_vs_meu,
        "paired_stats_vs_neural_dbn_pure": suite_d_data.get("paired_stats_vs_neural_dbn_pure", {}),
        "paired_stats_vs_neural_dbn_meu": suite_d_data.get("paired_stats_vs_neural_dbn_meu", {}),
        "per_seed": per_seed,
        "total_wall_s": float(suite_d_data["wall_time_s"]),
    }

    p2_json_path = out_root / f"phase2_{file_tag}_n{len(seeds)}_results.json"
    p2_json_text = json.dumps(p2_payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    _assert_portable_text(p2_json_text, p2_json_path.name)
    p2_json_path.write_text(p2_json_text, encoding="utf-8")
    p2_json_sha = file_sha256(p2_json_path)

    # Render publication-grade Fig 4 comparison chart
    fig4_path = out_root / f"fig4_phase2_pedestrian_comparison_{file_tag}.png"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
        }
    )

    order_full = (
        [
            ("neural_dbn_pure", "DBN-Pure\n(Primary)", "#0B84F3"),
            ("neural_dbn_meu", "DBN-MEU\n(Pure)", "#06B6D4"),
            ("signal_matched_maxpressure_ped", "Adaptive\nMax-Press.", "#D97706"),
            ("signal_matched_fixed_ped", "Matched\nFixed", "#6B7280"),
            ("signal_human_realistic_ped", "Municipal +\nHuman", "#DC2626"),
            ("ablation_empty_edges", "Abl: Empty\n(Pure)", "#7C3AED"),
            ("ablation_uniform_cpd", "Abl: Unif\n(Pure)", "#9333EA"),
            ("ablation_uniform_cpd_meu", "Abl: Unif\n(MEU)", "#BE185D"),
        ]
        if is_v22
        else [
            ("neural_dbn_meu", "Lightless\nDBN-MEU", "#0B84F3"),
            ("neural_dbn_pure", "Lightless\nDBN-Pure", "#06B6D4"),
            ("signal_matched_maxpressure_ped", "Adaptive\nMax-Pressure", "#D97706"),
            ("signal_matched_fixed_ped", "Matched\nFixed Signal", "#6B7280"),
            ("signal_human_realistic_ped", "Municipal +\nNGSIM Human", "#DC2626"),
            ("ablation_empty_edges", "Ablation:\nEmpty Edges", "#7C3AED"),
        ]
    )
    order = [item for item in order_full if item[0] in summary_by_policy]
    x = np.arange(len(order))
    labels = [o[1] for o in order]
    colors = [o[2] for o in order]
    n_s = len(seeds)
    seed_strs = [str(s) for s in seeds]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), dpi=300)
    ax_vd, ax_pw, ax_ns, ax_col = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Vehicle Mean Delay (s)
    v_means = [float(summary_by_policy[k]["mean_delay_all_s"]["mean"]) for k, _, _ in order]
    v_cis = [float(summary_by_policy[k]["mean_delay_all_s"]["ci95"]) for k, _, _ in order]
    ax_vd.bar(x, v_means, yerr=v_cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90)
    v_tops: list[float] = []
    for i, (k, _, _) in enumerate(order):
        pts = [float(per_seed[s]["policies"][k]["mean_delay_all_s"]) for s in seed_strs]
        jitter = np.linspace(-0.18, 0.18, len(pts))
        ax_vd.scatter(i + jitter, pts, color="#111827", s=12, zorder=5, alpha=0.72)
        v_tops.append(max(v_means[i] + v_cis[i], max(pts)))
    v_ymax = max(v_tops) * 1.15 + 4.0
    for i in range(len(order)):
        ax_vd.text(i, v_tops[i] + 0.025 * v_ymax, f"{v_means[i]:.1f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_vd.set_xticks(x)
    ax_vd.set_xticklabels(labels, fontsize=7.8)
    ax_vd.set_ylim(0.0, v_ymax)
    ax_vd.set_ylabel("Vehicle Mean Delay (s)")
    ax_vd.set_title(f"A. Vehicle Mean Delay (Mean ± 95% CI, n={n_s} Unseen Seeds)")
    ax_vd.grid(True, axis="y")

    # Panel B: Pedestrian Curb Wait (Mean & P95)
    p_means = [float(summary_by_policy[k]["ped_mean_wait_s"]["mean"]) for k, _, _ in order]
    p_cis = [float(summary_by_policy[k]["ped_mean_wait_s"]["ci95"]) for k, _, _ in order]
    p_p95s = [float(summary_by_policy[k]["ped_p95_wait_s"]["mean"]) for k, _, _ in order]
    ax_pw.bar(x, p_means, yerr=p_cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90, label="Mean Wait ± 95% CI")
    ax_pw.scatter(x, p_p95s, marker="D", s=36, color="#111827", edgecolor="white", linewidth=0.8, zorder=6, label="Mean P95 Wait")
    p_ymax = max(max(p_p95s), max(m + c for m, c in zip(p_means, p_cis))) * 1.18 + 3.0
    for i in range(len(order)):
        y_lbl = (
            max(p_means[i] + p_cis[i], p_p95s[i]) + 0.032 * p_ymax
            if abs(p_p95s[i] - p_means[i]) < 4.5
            else (p_means[i] + p_cis[i] + 0.022 * p_ymax)
        )
        ax_pw.text(i, y_lbl, f"{p_means[i]:.2f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_pw.set_xticks(x)
    ax_pw.set_xticklabels(labels, fontsize=7.8)
    ax_pw.set_ylim(0.0, p_ymax)
    ax_pw.set_ylabel("Pedestrian Curb Wait (s)")
    ax_pw.set_title(f"B. Crosswalk Pedestrian Curb Wait (Mean & P95, n={n_s})")
    ax_pw.grid(True, axis="y")
    ax_pw.legend(loc="upper left", fontsize=8.0)

    # Panel C: Vehicle Nonstop Rate (%)
    ns_means = [100.0 * float(summary_by_policy[k]["nonstop_rate"]["mean"]) for k, _, _ in order]
    ns_cis = [100.0 * float(summary_by_policy[k]["nonstop_rate"]["ci95"]) for k, _, _ in order]
    ax_ns.bar(x, ns_means, yerr=ns_cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90)
    for i, (k, _, _) in enumerate(order):
        pts = [100.0 * float(per_seed[s]["policies"][k]["nonstop_rate"]) for s in seed_strs]
        jitter = np.linspace(-0.18, 0.18, len(pts))
        ax_ns.scatter(i + jitter, pts, color="#111827", s=12, zorder=5, alpha=0.72)
        top_ns = max(ns_means[i] + ns_cis[i], max(pts))
        ax_ns.text(i, min(111.5, top_ns + 2.4), f"{ns_means[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_ns.set_xticks(x)
    ax_ns.set_xticklabels(labels, fontsize=7.8)
    ax_ns.set_ylim(0.0, 120.0)
    ax_ns.set_ylabel("Nonstop Vehicle Flow (%)")
    ax_ns.set_title("C. Continuous Nonstop Flow Rate (v ≥ 0.5 m/s Throughout Trip)")
    ax_ns.grid(True, axis="y")

    # Panel D: Total Safety Audit (Vehicle-Vehicle + Vehicle-Pedestrian Collisions)
    vc = [int(summary_by_policy[k]["total_veh_collision_pairs"]) for k, _, _ in order]
    pc = [int(summary_by_policy[k]["total_ped_collision_pairs"]) for k, _, _ in order]
    w_bar = 0.36
    ax_col.bar(x - 0.5 * w_bar, vc, width=w_bar, color="#DC2626", edgecolor="#1F2937", linewidth=0.8, label="Vehicle–Vehicle Collisions")
    ax_col.bar(x + 0.5 * w_bar, pc, width=w_bar, color="#7C3AED", edgecolor="#1F2937", linewidth=0.8, label="Vehicle–Pedestrian Collisions")
    y_max_c = max(max(vc), max(pc), 4)
    for i in range(len(order)):
        ax_col.text(i - 0.5 * w_bar, vc[i] + 0.03 * y_max_c, str(vc[i]), ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991B1B" if vc[i] > 0 else "#065F46")
        ax_col.text(i + 0.5 * w_bar, pc[i] + 0.03 * y_max_c, str(pc[i]), ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#5B21B6" if pc[i] > 0 else "#065F46")
    ax_col.set_xticks(x)
    ax_col.set_xticklabels(labels, fontsize=7.8)
    ax_col.set_ylim(0.0, y_max_c * 1.24 + 1.5)
    ax_col.set_ylabel(f"Total Colliding Pairs (Sum Across {n_s} Seeds)")
    ax_col.set_title("D. 50 Hz Unshrunk Safety & Causal DBN Ablation Audit (Gate I-D2)")
    ax_col.grid(True, axis="y")
    ax_col.legend(loc="upper left", fontsize=8.0)

    ver_lbl = "V2.2 Pure Emergent DBN" if is_v22 else "V2.1"
    fig.suptitle(
        f"{ver_lbl} Zero-Shot Phase 2 Crosswalk Pedestrian Benchmark on Unseen 3×3 Asymmetric Grid "
        f"(n={n_s} Seeds: {seeds[0]}–{seeds[-1]}, max_time={suite_d_data['max_time_s']:.0f}s)",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )
    paired_ref = paired_vs_pure if is_v22 else paired_vs_meu
    ref_lbl = "V2.2 DBN-Pure" if is_v22 else "V2.1 DBN-MEU"
    paired_mp = paired_ref.get("signal_matched_maxpressure_ped", {})
    paired_hm = paired_ref.get("signal_human_realistic_ped", {})
    footer = (
        f"{ver_lbl} Audit Stamp (I-R1/I-D2/I-V2) | topology={suite_d_data['topology_name']} | seeds={seeds[0]}..{seeds[-1]} (n={n_s}) | "
        f"veh={suite_d_data['arrival_rate_veh_per_s']}/s, ped={suite_d_data['ped_rate_per_junction_s']}/j/s | json_sha={p2_json_sha[:12]}\n"
        f"Paired vs {ref_lbl}: MaxP -{paired_mp.get('veh_delay_reduction_pct', 0):.1f}% veh delay / -{paired_mp.get('ped_wait_reduction_pct', 0):.1f}% ped wait | "
        f"Human -{paired_hm.get('veh_delay_reduction_pct', 0):.1f}% veh delay / -{paired_hm.get('ped_wait_reduction_pct', 0):.1f}% ped wait"
    )
    fig.text(0.5, 0.010, footer, ha="center", va="bottom", fontsize=7.2, color="#4B5563", family="monospace")
    fig.subplots_adjust(left=0.058, right=0.982, top=0.91, bottom=0.115, wspace=0.19, hspace=0.36)
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    return {
        "phase2_json_path": _to_portable_relpath(p2_json_path),
        "phase2_json_sha256": p2_json_sha,
        "fig4_path": _to_portable_relpath(fig4_path),
        "fig4_sha256": file_sha256(fig4_path),
    }


# =============================================================================
# Suite B: Zero-Shot DBN Calibration Retrospective Extractor (Gate I-D3)
# =============================================================================


def _record_zero_shot_dbn_episode(
    *,
    network: RoadNetwork,
    topology_name: str,
    seed: int,
    arrival_rate_veh_per_s: float,
    duration_s: float,
    max_time_s: float,
    controller: Callable[[TrafficSimulator], Mapping[str, float]],
    policy_label: str,
    dt_ctrl: float = 0.10,
    r_comm_m: float = R_COMM_DEFAULT_M,
    ped_rate_per_junction_s: float = 0.0,
    ped_mode: PedMode = "lightless_curb_assertive",
) -> EpisodeRecord:
    """Strictly mirror v2.2 `nextgen/data/dataset.py:generate_episode` Pass 1 + Pass 2 on `ZERO_SHOT_TEST`."""
    validate_zero_shot_test_spec(topology_name, seed)
    demand = generate_random_demand(
        network,
        seed=int(seed),
        duration_s=float(duration_s),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
    )
    ped_rate = max(0.0, float(ped_rate_per_junction_s))
    ped_cohort = (
        generate_pedestrian_demand(
            network,
            seed=int(seed),
            duration_s=float(duration_s),
            arrival_rate_per_junction_s=ped_rate,
        )
        if ped_rate > 0.0
        else None
    )
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=float(dt_ctrl),
        dt_phys=0.02,
        signal_mode="none",
        r_comm_m=float(r_comm_m),
        pedestrian_cohort=ped_cohort,
        ped_mode=ped_mode,
    )
    if hasattr(controller, "reset"):
        controller.reset(network)  # type: ignore[attr-defined]

    cw_table = get_crosswalk_conflict_table(network) if ped_cohort is not None else None
    ext_conflicts = get_extended_conflict_table(network)
    wait_cache = DBNBeliefCache()

    # Pass 1: Strictly causal rollout collecting ONLY causal CandidateGraphs + kinematics
    raw_steps: list[tuple[int, float, dict[str, CandidateGraph], dict[str, dict[str, VehicleV2VState]]]] = []
    veh_traj: dict[
        str,
        list[tuple[int, float, float, float, float, float, str | None, str | None, float, VehicleV2VState]],
    ] = {}
    mov_prog: dict[tuple[str, str], list[tuple[int, float, float]]] = {}

    ped_cw_id: dict[str, str] = {}
    ped_dir: dict[str, int] = {}
    ped_cw_len: dict[str, float] = {}
    ped_traj: dict[str, list[tuple[int, float, str, float, float, float, float]]] = {}
    ped_cross_prog: dict[str, list[tuple[int, float, float]]] = {}
    ped_first_cross_t: dict[str, float] = {}

    step_idx = 0
    while not sim.is_done and sim.t < max_time_s - 1e-9:
        t_cur = float(sim.t)
        v2v = sim.get_v2v_states()
        ped_v2x = sim.get_pedestrian_v2x_states() if ped_cohort is not None else {}

        if ped_v2x:
            for pid, ped in ped_v2x.items():
                ped_cw_id[pid] = ped.crosswalk_id
                ped_dir[pid] = int(ped.direction)
                ped_cw_len[pid] = float(ped.crosswalk_len)
                ped_traj.setdefault(pid, []).append(
                    (
                        step_idx,
                        t_cur,
                        str(ped.state),
                        float(ped.u_along_crosswalk),
                        float(ped.crosswalk_len),
                        float(ped.v_walk),
                        float(ped.est_time_to_step_off_s),
                    )
                )
                if ped.state == "crossing":
                    if pid not in ped_first_cross_t:
                        ped_first_cross_t[pid] = t_cur
                    ped_cross_prog.setdefault(pid, []).append((step_idx, t_cur, float(ped.u_along_crosswalk)))

        if v2v:
            wait_ages = wait_cache.update_waiting_ages(v2v, t_cur)
            hoods = sim.get_intersection_neighborhoods(r_comm_m=r_comm_m, include_exiting=False, v2v_states=v2v)
            ped_by_junc: dict[str, list[PedestrianV2XState]] = {}
            if ped_v2x:
                for ped in ped_v2x.values():
                    jid_p = ped.junction_id
                    if jid_p in hoods:
                        jxy = network.junctions[jid_p].xy
                        if math.hypot(float(ped.x) - jxy[0], float(ped.y) - jxy[1]) <= r_comm_m + 1e-9:
                            ped_by_junc.setdefault(jid_p, []).append(ped)

            step_cands: dict[str, CandidateGraph] = {}
            step_vmap: dict[str, dict[str, VehicleV2VState]] = {}
            for jid in sorted(hoods.keys()):
                vehs = hoods[jid]
                if not vehs:
                    continue
                j_peds = ped_by_junc.get(jid, ())
                step_cands[jid] = extract_candidate_graph(
                    jid,
                    vehs,
                    network,
                    pedestrians=j_peds,
                    r_comm_m=r_comm_m,
                    waiting_age_by_vid=wait_ages,
                )
                vmap_j: dict[str, VehicleV2VState] = {}
                for st in vehs:
                    proj = project_vehicle_to_junction(st, jid)
                    if proj is None:
                        raise RuntimeError(f"Vehicle {st.id!r} in neighborhood of {jid!r} failed projection.")
                    vmap_j[st.id] = proj
                step_vmap[jid] = vmap_j
            if step_cands:
                raw_steps.append((step_idx, t_cur, step_cands, step_vmap))

            for vid, st in v2v.items():
                av = sim._active[vid]
                v_free_cap = min(float(av.eval_v_cap(av.s)), float(st.v_max), float(st.speed_limit))
                s_la = min(av.route.total_length, av.s + 28.0)
                v_cap_ahead = min(
                    v_free_cap,
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 10.0))),
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 20.0))),
                    float(av.eval_v_cap(s_la)),
                )
                veh_traj.setdefault(vid, []).append(
                    (
                        step_idx,
                        t_cur,
                        float(st.v),
                        float(st.a),
                        v_free_cap,
                        v_cap_ahead,
                        st.current_junction,
                        st.upcoming_movement_id,
                        float(st.dist_to_junction),
                        st,
                    )
                )
                seen_movs: set[str] = set()
                if st.upcoming_movement_id is not None and math.isfinite(st.dist_to_junction):
                    seen_movs.add(st.upcoming_movement_id)
                    mov_prog.setdefault((vid, st.upcoming_movement_id), []).append(
                        (step_idx, t_cur, -float(st.dist_to_junction))
                    )
                for ref in st.upcoming_junctions:
                    if ref.movement_id not in seen_movs and math.isfinite(ref.dist_to_junction):
                        seen_movs.add(ref.movement_id)
                        mov_prog.setdefault((vid, ref.movement_id), []).append(
                            (step_idx, t_cur, -float(ref.dist_to_junction))
                        )
            wait_cache.prune(set(v2v.keys()))

        cmds = controller(sim)
        sim.step(cmds)
        step_idx += 1

    sim_metrics = sim.episode_metrics()
    _assert_episode_metrics_finite(sim_metrics, f"suite_b:{topology_name}:seed={seed}", policy_label)

    # Exact realized pedestrian finish & step-off times from completed trip records
    ped_trip_step_off: dict[str, float] = {}
    ped_trip_finish: dict[str, float] = {}
    if sim._ped_manager is not None:
        for rec in sim._ped_manager._completed:
            ped_trip_step_off[rec.ped_id] = float(rec.t_step_off)
            ped_trip_finish[rec.ped_id] = float(rec.t_finish)

    # Pass 2: Offline strictly retrospective target extraction (identical to v2.2 `dataset.py`)
    veh_step_pos: dict[tuple[str, int], int] = {}
    for vid, traj in veh_traj.items():
        for pos_i, row in enumerate(traj):
            veh_step_pos[(vid, row[0])] = pos_i

    ped_step_pos: dict[tuple[str, int], int] = {}
    for pid, ptraj in ped_traj.items():
        for pos_i, prow in enumerate(ptraj):
            ped_step_pos[(pid, prow[0])] = pos_i

    ped_mid_time: dict[str, float | None] = {}
    for pid, cw_len in ped_cw_len.items():
        if pid in ped_trip_step_off and pid in ped_trip_finish:
            ped_mid_time[pid] = 0.5 * (ped_trip_step_off[pid] + ped_trip_finish[pid])
        else:
            prog = ped_cross_prog.get(pid)
            ped_mid_time[pid] = _interpolate_crossing_time(prog, 0.5 * cw_len) if prog else None

    ref_s_cache: dict[str, float] = {}
    cross_time_cache: dict[tuple[str, str, float], float | None] = {}

    def _get_ref_s(mov_id: str) -> float:
        val = ref_s_cache.get(mov_id)
        if val is None:
            val = movement_conflict_ref_s(network, mov_id)
            ref_s_cache[mov_id] = val
        return val

    def _get_cross_time(vid: str, mov_id: str, s_target: float) -> float | None:
        key = (vid, mov_id, round(float(s_target), 3))
        if key in cross_time_cache:
            return cross_time_cache[key]
        recs = mov_prog.get((vid, mov_id))
        t_c = _interpolate_crossing_time(recs, float(s_target)) if recs else None
        cross_time_cache[key] = t_c
        return t_c

    action_horizon_steps = max(1, int(round(1.0 / dt_ctrl)))
    min_action_steps = max(1, int(round(0.3 / dt_ctrl)))
    episode_timesteps: list[tuple[JunctionStepSample, ...]] = []

    for s_idx, t_cur, step_cands, step_vmap in raw_steps:
        j_samples: list[JunctionStepSample] = []
        for jid in sorted(step_cands.keys()):
            cand = step_cands[jid]
            vmap = step_vmap[jid]
            n = cand.num_nodes
            p = cand.num_pairs

            y_action = np.full((n,), ACTION_CRUISE, dtype=np.int64)
            y_action_mask = np.zeros((n,), dtype=bool)
            y_time_bin = np.full((n,), 2, dtype=np.int64)
            y_time_mask = np.zeros((n,), dtype=bool)
            y_yield = np.zeros((n,), dtype=np.float32)
            y_yield_mask = np.zeros((n,), dtype=bool)

            for i, nid in enumerate(cand.node_ids):
                ntype = int(cand.node_types[i])
                if ntype == NODE_TYPE_PEDESTRIAN:
                    ptraj = ped_traj.get(nid)
                    ppos = ped_step_pos.get((nid, s_idx))
                    if ptraj is None or ppos is None:
                        raise RuntimeError(f"Pedestrian {nid!r} at step {s_idx} missing from ped_traj.")
                    _, _, p_state, u_along, cw_len, v_w, est_step_off = ptraj[ppos]
                    y_action[i] = ACTION_CRUISE if p_state == "crossing" else ACTION_YIELD
                    y_action_mask[i] = True

                    u_mid = 0.5 * cw_len
                    u_cur = max(0.0, u_along)
                    v_walk_safe = max(0.5, v_w)
                    t_mid = ped_mid_time.get(nid)
                    if t_mid is not None and u_cur < u_mid and t_mid >= t_cur - 0.05:
                        eta_nom = est_step_off + (u_mid - u_cur) / v_walk_safe
                        delta_t_ped = (t_mid - t_cur) - eta_nom
                        bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t_ped))
                        y_time_bin[i] = max(0, min(N_TIME_BINS - 1, bin_idx))
                        y_time_mask[i] = True
                    elif p_state == "crossing":
                        t_fin = ped_trip_finish.get(nid)
                        if t_fin is not None and t_fin >= t_cur - 0.05:
                            eta_nom_fin = max(0.0, cw_len - u_cur) / v_walk_safe
                            delta_t_ped = (t_fin - t_cur) - eta_nom_fin
                            bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t_ped))
                            y_time_bin[i] = max(0, min(N_TIME_BINS - 1, bin_idx))
                            y_time_mask[i] = True
                    continue

                if ntype != NODE_TYPE_VEHICLE:
                    raise ValueError(f"Unknown node_type={ntype!r} for node {nid!r}.")

                traj = veh_traj.get(nid)
                pos = veh_step_pos.get((nid, s_idx))
                st = vmap.get(nid)
                if traj is None or pos is None or st is None:
                    raise RuntimeError(f"Vehicle {nid!r} at step {s_idx} missing from veh_traj/vmap.")

                end_pos = min(len(traj) - 1, pos + action_horizon_steps)
                if end_pos - pos >= min_action_steps:
                    dt_win = traj[end_pos][1] - traj[pos][1]
                    if dt_win > 0.15:
                        dv_dt = (traj[end_pos][2] - traj[pos][2]) / dt_win
                        a_min_win = min(traj[k][3] for k in range(pos, end_pos + 1))
                        v_ratio_min = min(
                            traj[k][2] / max(traj[k][4], 1.0) for k in range(pos, end_pos + 1)
                        )
                        if dv_dt <= -1.4 or a_min_win <= -2.4:
                            y_action[i] = ACTION_BRAKE
                        elif dv_dt <= -0.30 or (v_ratio_min < 0.85 and dv_dt < 0.25):
                            y_action[i] = ACTION_YIELD
                        elif dv_dt >= 0.35:
                            y_action[i] = ACTION_ACCEL
                        else:
                            y_action[i] = ACTION_CRUISE
                        y_action_mask[i] = True

                mov_id = st.upcoming_movement_id
                if mov_id is not None and math.isfinite(st.dist_to_junction):
                    s_ref = _get_ref_s(mov_id)
                    s_in_mov_now = -float(st.dist_to_junction)
                    if s_in_mov_now < s_ref - 0.1:
                        t_real = _get_cross_time(nid, mov_id, s_ref)
                        if t_real is not None and t_real >= t_cur - 0.05:
                            primary_junc_now = traj[pos][6]
                            if primary_junc_now == jid:
                                pos_start = pos
                                t_start_j = t_cur
                                eta_free_j = float(cand.free_conflict_eta[i])
                            else:
                                pos_start = -1
                                for k_arr in range(pos + 1, len(traj)):
                                    if traj[k_arr][6] == jid:
                                        pos_start = k_arr
                                        break
                                if pos_start < 0:
                                    continue
                                t_start_j = float(traj[pos_start][1])
                                if t_real < t_start_j - 0.05:
                                    continue
                                st_arr = traj[pos_start][9]
                                mov_obj = network.movements[mov_id]
                                eta_free_j = compute_movement_free_eta_to_s(st_arr, mov_obj, s_ref)

                            delta_t = (t_real - t_start_j) - eta_free_j
                            bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t))
                            y_time_bin[i] = max(0, min(N_TIME_BINS - 1, bin_idx))
                            y_time_mask[i] = True

                            t_end_y = min(t_real, t_start_j + 8.0)
                            yielded = delta_t > 0.50
                            if not yielded:
                                for k in range(pos_start, len(traj)):
                                    _, tk, vk, ak, vf_k, v_ahead_k, pj_k, _, dj_k, _ = traj[k]
                                    if tk > t_end_y + 1e-6:
                                        break
                                    if pj_k != jid:
                                        continue
                                    if dj_k <= 0.5:
                                        if vk < 0.65 * max(vf_k, 1.0) and ak < 0.3:
                                            yielded = True
                                            break
                                        continue
                                    low_speed_yield = (vk < 0.85 * max(vf_k, 1.0)) and (ak < 0.45)
                                    non_curve_brake = (ak < -1.0) and (vk <= v_ahead_k + 0.35)
                                    if low_speed_yield or non_curve_brake:
                                        yielded = True
                                        break
                            y_yield[i] = 1.0 if yielded else 0.0
                            y_yield_mask[i] = True

            y_prec = np.zeros((p,), dtype=np.float32)
            y_prec_mask = np.zeros((p,), dtype=bool)
            y_inter = np.zeros((p,), dtype=np.float32)
            y_inter_mask = np.zeros((p,), dtype=bool)

            for e in range(p):
                u = int(cand.pair_u[e])
                v = int(cand.pair_v[e])
                etype = int(cand.pair_edge_type[e])
                uid = cand.node_ids[u]
                vid_v = cand.node_ids[v]
                stu = vmap.get(uid)
                stv = vmap.get(vid_v)

                if etype == EDGE_TYPE_PEDESTRIAN:
                    if stv is None or cw_table is None:
                        continue
                    mv = stv.upcoming_movement_id
                    cw_id = ped_cw_id.get(uid)
                    if mv is None or cw_id is None:
                        continue
                    cc = cw_table.conflict_between(mv, cw_id)
                    if cc is None:
                        continue
                    tv = _get_cross_time(vid_v, mv, float(cc.s_enter_veh))
                    p_prog = ped_cross_prog.get(uid)
                    if tv is None or not p_prog:
                        continue
                    direction_p = ped_dir[uid]
                    if direction_p == 1:
                        u_lo, u_hi = cc.u_enter_ped, cc.u_exit_ped
                    else:
                        u_lo = cc.crosswalk_len - cc.u_exit_ped
                        u_hi = cc.crosswalk_len - cc.u_enter_ped
                    t_p_in = _interpolate_crossing_time(p_prog, u_lo)
                    t_p_out = _interpolate_crossing_time(p_prog, u_hi)
                    if t_p_in is None:
                        t_p_in = p_prog[0][1]
                    if t_p_out is None:
                        t_p_out = ped_trip_finish.get(uid, p_prog[-1][1])
                    if max(tv, t_p_out) >= t_cur - 0.1:
                        ppos_e = ped_step_pos.get((uid, s_idx))
                        ped_state_now = ped_traj[uid][ppos_e][2] if (uid in ped_traj and ppos_e is not None) else "crossing"
                        t_step_off_p = ped_trip_step_off.get(uid, ped_first_cross_t.get(uid, t_p_in))
                        if ped_state_now != "crossing" and tv < t_step_off_p - 0.25:
                            y_inter[e] = 0.0
                        else:
                            gap_s = max(0.0, t_p_in - tv, tv - t_p_out)
                            y_inter[e] = 1.0 if gap_s <= 3.5 else 0.0
                        y_inter_mask[e] = True
                    continue

                if stu is None or stv is None:
                    continue
                if etype == EDGE_TYPE_CONFLICT:
                    mu = stu.upcoming_movement_id
                    mv = stv.upcoming_movement_id
                    if mu is None or mv is None:
                        continue
                    cz = ext_conflicts.get((mu, mv)) or network.conflict_between(mu, mv)
                    if cz is None:
                        continue
                    tu = _get_cross_time(uid, mu, cz.s_enter_a)
                    tv = _get_cross_time(vid_v, mv, cz.s_enter_b)
                    if tu is not None and tv is not None and max(tu, tv) >= t_cur - 0.1:
                        y_prec[e] = 1.0 if tu < tv else 0.0
                        y_prec_mask[e] = True
                        y_inter[e] = 1.0 if abs(tu - tv) <= 3.5 else 0.0
                        y_inter_mask[e] = True
                elif etype == EDGE_TYPE_FOLLOW:
                    gap_t = float(cand.tau_in_v[e] - cand.tau_out_u[e])
                    y_inter[e] = 1.0 if gap_t <= 2.5 else 0.0
                    y_inter_mask[e] = True
                else:
                    raise ValueError(f"Unknown candidate edge type {etype!r} in Suite B extraction.")

            j_samples.append(
                JunctionStepSample(
                    step_idx=s_idx,
                    timestamp=t_cur,
                    cand=cand,
                    y_action=y_action,
                    y_action_mask=y_action_mask,
                    y_time_bin=y_time_bin,
                    y_time_mask=y_time_mask,
                    y_yield=y_yield,
                    y_yield_mask=y_yield_mask,
                    y_prec_u_before_v=y_prec,
                    y_prec_mask=y_prec_mask,
                    y_edge_interact=y_inter,
                    y_edge_interact_mask=y_inter_mask,
                )
            )
        if j_samples:
            episode_timesteps.append(tuple(j_samples))

    return EpisodeRecord(
        split="zero_shot_test",  # type: ignore[arg-type]
        topology_name=topology_name,
        seed=int(seed),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
        policy_name=policy_label,  # type: ignore[arg-type]
        cohort_sha256=demand.cohort_sha256,
        dt_ctrl=float(dt_ctrl),
        sim_metrics=sim_metrics,
        timesteps=tuple(episode_timesteps),
        ped_rate_per_junction_s=ped_rate,
        ped_cohort_sha256=ped_cohort.ped_cohort_sha256 if ped_cohort is not None else "",
    )


def run_suite_b_zero_shot_calibration(
    dbn: NeuralDBNUpdater,
    pol: DBNWeavingPolicy,
    meu_cfg: MEUConfig,
    *,
    seeds: Sequence[int] = SUITE_B_SEEDS,
    duration_s: float = 45.0,
    arrival_rate_veh_per_s: float = 0.80,
    max_time_s: float = 70.0,
    on_policy_mode: Literal["pure", "meu"] = "pure",
    include_pedestrians: bool = True,
    ped_arrival_rate_veh_per_s: float = 0.75,
    ped_rate_per_junction_s: float = 0.15,
    ped_max_time_s: float = 75.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Suite B (Gate I-D3 zero-shot DBN calibration with per-junction `DBNBeliefCache` parity).

    Evaluates:
      (a) Behavioral rollouts (`unseen_grid3x3_asym`, cars-only),
      (b) On-policy rollouts (`neural_dbn_pure` in v2.2; `neural_dbn_meu` in legacy v2.1),
      (c) Zero-shot pedestrian rollouts (`unseen_grid3x3_asym_pedestrians`, `neural_dbn_pure`),
          verifying learned pedestrian roots (`ped_action_nll`, `ped_time_bin_nll`, `omega_PED` separation).
    """
    t0 = time.perf_counter()
    spec = ALL_TOPOLOGIES[SUITE_B_TOPOLOGY]
    network = spec.build_network()
    unlearned = UnlearnedPriorDBN()
    behav_policies: tuple[BehaviorPolicyName, ...] = ("gap_weave", "cautious_yield", "noisy_modulate")
    onpol_label = "neural_dbn_pure" if on_policy_mode == "pure" else "neural_dbn_meu"

    behav_episodes: list[EpisodeRecord] = []
    onpol_episodes: list[EpisodeRecord] = []
    ped_episodes: list[EpisodeRecord] = []

    for idx, seed in enumerate(seeds):
        validate_zero_shot_test_spec(SUITE_B_TOPOLOGY, int(seed))
        pol_name = behav_policies[idx % len(behav_policies)]
        behav_ctrl = _CausalRolloutPolicy(network, pol_name, seed=int(seed))
        behav_episodes.append(
            _record_zero_shot_dbn_episode(
                network=network,
                topology_name=SUITE_B_TOPOLOGY,
                seed=int(seed),
                arrival_rate_veh_per_s=arrival_rate_veh_per_s,
                duration_s=duration_s,
                max_time_s=max_time_s,
                controller=behav_ctrl,
                policy_label=pol_name,
            )
        )
        onpol_ctrl = EmergentDBNCoordinator(
            dbn,
            pol,
            mode=on_policy_mode,
            ablation="none",
            meu_config=meu_cfg,
            deterministic=True,
        )
        onpol_episodes.append(
            _record_zero_shot_dbn_episode(
                network=network,
                topology_name=SUITE_B_TOPOLOGY,
                seed=int(seed),
                arrival_rate_veh_per_s=arrival_rate_veh_per_s,
                duration_s=duration_s,
                max_time_s=max_time_s,
                controller=onpol_ctrl,
                policy_label=onpol_label,
            )
        )
        if include_pedestrians:
            ped_ctrl = EmergentDBNCoordinator(
                dbn,
                pol,
                mode=on_policy_mode,
                ablation="none",
                meu_config=meu_cfg,
                deterministic=True,
            )
            ped_episodes.append(
                _record_zero_shot_dbn_episode(
                    network=network,
                    topology_name=SUITE_B_TOPOLOGY,
                    seed=int(seed),
                    arrival_rate_veh_per_s=ped_arrival_rate_veh_per_s,
                    duration_s=duration_s,
                    max_time_s=ped_max_time_s,
                    controller=ped_ctrl,
                    policy_label=onpol_label,
                    ped_rate_per_junction_s=ped_rate_per_junction_s,
                    ped_mode="lightless_curb_assertive",
                )
            )

    def _eval_five_arms(eps: Sequence[EpisodeRecord]) -> dict[str, dict[str, float]]:
        return {
            "neural_dbn_full": evaluate_dbn_model(dbn, eps, ablation="none", verify_dag=True),
            "neural_dbn_empty_edges": evaluate_dbn_model(dbn, eps, ablation="empty_edges"),
            "neural_dbn_shuffled_parents": evaluate_dbn_model(
                dbn, eps, ablation="shuffled_parents", ablation_seed=42
            ),
            "unlearned_prior_dbn": evaluate_dbn_model(unlearned, eps, ablation="none"),
            "neural_dbn_uniform_cpd": evaluate_dbn_model(dbn, eps, ablation="uniform_cpd"),
        }

    behav_arms = _eval_five_arms(behav_episodes)
    onpol_arms = _eval_five_arms(onpol_episodes)
    ped_arms = _eval_five_arms(ped_episodes) if include_pedestrians else {}

    def _check_id3(arms_dict: Mapping[str, Mapping[str, float]]) -> dict[str, bool]:
        full = arms_dict["neural_dbn_full"]
        return {
            "beats_empty_edges_comb_nll": full["combined_nll"] < arms_dict["neural_dbn_empty_edges"]["combined_nll"],
            "beats_empty_edges_time_bin_nll": (
                full["time_bin_nll"] < arms_dict["neural_dbn_empty_edges"]["time_bin_nll"]
            ),
            "beats_shuffled_parents_comb_nll": (
                full["combined_nll"] < arms_dict["neural_dbn_shuffled_parents"]["combined_nll"]
            ),
            "beats_shuffled_parents_time_bin_nll": (
                full["time_bin_nll"] < arms_dict["neural_dbn_shuffled_parents"]["time_bin_nll"]
            ),
            "beats_unlearned_prior_comb_nll": (
                full["combined_nll"] < arms_dict["unlearned_prior_dbn"]["combined_nll"]
            ),
            "beats_uniform_cpd_comb_nll": (
                full["combined_nll"] < arms_dict["neural_dbn_uniform_cpd"]["combined_nll"]
            ),
            "beats_unlearned_prior_yield_brier": (
                full["yield_brier"] < arms_dict["unlearned_prior_dbn"]["yield_brier"]
            ),
            "beats_empty_edges_yield_brier": (
                full["yield_brier"] < arms_dict["neural_dbn_empty_edges"]["yield_brier"]
            ),
        }

    def _check_ped_root_gates(arms_dict: Mapping[str, Mapping[str, float]]) -> dict[str, bool]:
        full = arms_dict["neural_dbn_full"]
        empty = arms_dict["neural_dbn_empty_edges"]
        unif = arms_dict["neural_dbn_uniform_cpd"]
        return {
            "ped_samples_present": bool(
                full["n_ped_action_samples"] > 0
                and full["n_ped_time_samples"] > 0
                and full["n_ped_edge_samples"] > 0
            ),
            "ped_action_nll_below_uniform": full["ped_action_nll"] < unif["ped_action_nll"],
            "ped_time_bin_nll_below_uniform": full["ped_time_bin_nll"] < unif["ped_time_bin_nll"],
            "ped_edge_bce_beats_empty_edges": full["ped_edge_bce"] < empty["ped_edge_bce"],
            "ped_edge_bce_beats_uniform_cpd": full["ped_edge_bce"] < unif["ped_edge_bce"],
            "ped_omega_positive_separation": (
                full["ped_edge_mean_omega_pos"] > full["ped_edge_mean_omega_neg"] + 0.10
            ),
        }

    wall_s = time.perf_counter() - t0
    onpol_summary = summarize_episodes(onpol_episodes)
    onpol_gates = _check_id3(onpol_arms)
    out: dict[str, Any] = {
        "topology_name": SUITE_B_TOPOLOGY,
        "seeds": [int(s) for s in seeds],
        "duration_s": float(duration_s),
        "arrival_rate_veh_per_s": float(arrival_rate_veh_per_s),
        "max_time_s": float(max_time_s),
        "per_junction_cache": True,
        "on_policy_mode": on_policy_mode,
        "on_policy_controller": onpol_label,
        "wall_time_s": round(wall_s, 2),
        "cohort_sha256_by_seed": {str(ep.seed): ep.cohort_sha256 for ep in behav_episodes},
        "behavioral_rollout_summary": summarize_episodes(behav_episodes),
        "behavioral_rollout_arms": behav_arms,
        "behavioral_id3_gates": _check_id3(behav_arms),
        "on_policy_id3_gates": onpol_gates,
    }
    if on_policy_mode == "pure":
        out["on_policy_pure_summary"] = onpol_summary
        out["on_policy_pure_arms"] = onpol_arms
    else:
        out["on_policy_meu_summary"] = onpol_summary
        out["on_policy_meu_arms"] = onpol_arms

    if include_pedestrians:
        out["pedestrian_scenario_id"] = "unseen_grid3x3_asym_pedestrians"
        out["ped_arrival_rate_veh_per_s"] = float(ped_arrival_rate_veh_per_s)
        out["ped_rate_per_junction_s"] = float(ped_rate_per_junction_s)
        out["ped_cohort_sha256_by_seed"] = {str(ep.seed): ep.ped_cohort_sha256 for ep in ped_episodes}
        out["zero_shot_pedestrian_summary"] = summarize_episodes(ped_episodes)
        out["zero_shot_pedestrian_arms"] = ped_arms
        out["zero_shot_pedestrian_id3_gates"] = _check_id3(ped_arms)
        out["zero_shot_pedestrian_root_gates"] = _check_ped_root_gates(ped_arms)

    if verbose:
        print(
            f"\n=== Suite B: Zero-Shot DBN Calibration ({SUITE_B_TOPOLOGY}, per_junction_cache=True, "
            f"seeds={list(seeds)}, {wall_s:.1f}s) ===",
            flush=True,
        )
        regimes_log: list[tuple[str, Mapping[str, Mapping[str, float]]]] = [
            ("Behavioral (Cars-Only)", behav_arms),
            (f"On-Policy ({onpol_label})", onpol_arms),
        ]
        if include_pedestrians:
            regimes_log.append((f"Zero-Shot Pedestrians ({onpol_label})", ped_arms))
        for label, d in regimes_log:
            print(f"  [{label}]", flush=True)
            for arm_name, m in d.items():
                ped_s = (
                    f" | ped(A={m['ped_action_nll']:.3f}, T={m['ped_time_bin_nll']:.3f}, "
                    f"eBCE={m['ped_edge_bce']:.3f}, w+={m['ped_edge_mean_omega_pos']:.2f}/w-={m['ped_edge_mean_omega_neg']:.2f})"
                    if m.get("n_ped_edge_samples", 0) > 0
                    else ""
                )
                print(
                    f"    {arm_name:28s} | comb_NLL={m['combined_nll']:.4f} "
                    f"(A={m['action_nll']:.4f}, T={m['time_bin_nll']:.4f}, Y={m['yield_nll']:.4f}) | "
                    f"Brier={m['yield_brier']:.4f} ECE={m['yield_ece']:.4f} Prec={m['precedence_acc']:.4f}{ped_s}",
                    flush=True,
                )
    return out


# =============================================================================
# Paired Statistical Packaging Helper
# =============================================================================


def _compute_paired_stats_block(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    reference_arm: str = "neural_dbn_meu",
    metrics_spec: Sequence[tuple[str, bool]] = PAIRED_METRICS_SPEC,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute paired bootstrap CIs, Wilcoxon, Holm-Bonferroni & Cliff's delta across key metrics."""
    # Canonical ordering by episode_key so every arm vector is strictly aligned pair-by-pair
    ref_eps = sorted(arm_episodes[reference_arm], key=lambda ep: str(ep["episode_key"]))
    ordered_keys = [str(ep["episode_key"]) for ep in ref_eps]

    by_arm_and_key: dict[str, dict[str, Mapping[str, Any]]] = {
        arm: {str(ep["episode_key"]): ep for ep in eps}
        for arm, eps in arm_episodes.items()
    }

    stats_by_metric: dict[str, dict[str, Any]] = {}
    for metric_name, lower_is_better in metrics_spec:
        series = {
            arm: [float(by_arm_and_key[arm][k][metric_name]) for k in ordered_keys]
            for arm in arm_episodes.keys()
        }
        stats_by_metric[metric_name] = compare_reference_against_arms(
            reference_arm,
            series,
            lower_is_better=lower_is_better,
            n_boot=n_boot,
            seed=seed,
        )
    return stats_by_metric


def _infer_meta_path(
    ckpt_path: str | Path,
    explicit_meta: str | Path | None,
    default_ckpt: str,
    default_meta: str,
) -> str | Path:
    if explicit_meta is not None and str(explicit_meta).strip():
        return explicit_meta
    if str(ckpt_path) == default_ckpt:
        return default_meta
    p = Path(ckpt_path)
    return p.with_name(f"{p.stem}_meta.json")


def _parse_realworld_trace_spec(spec: str | None) -> tuple[str, int] | None:
    if not spec or not spec.strip():
        return None
    parts = spec.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid --realworld-trace {spec!r}; expected '<benchmark_id>:<window_index>'.")
    return parts[0].strip(), int(parts[1].strip())


# =============================================================================
# Full Benchmark Orchestrator (Suites A, B, C, and D)
# =============================================================================


def run_stage5_benchmark(
    *,
    output_dir: str | Path = "outputs/nextgen/eval",
    dbn_checkpoint: str | Path = DBN_CKPT_REL,
    dbn_meta: str | Path | None = None,
    policy_checkpoint: str | Path = POL_CKPT_REL,
    policy_meta: str | Path | None = None,
    suites: Sequence[str] = ("A", "B", "C"),
    n_seeds_3x3: int = 10,
    n_seeds_hd: int = 5,
    n_seeds_4x4: int = 6,
    n_seeds_ped: int = 10,
    max_time_s: float | None = None,
    version_tag: str = "stage5",
    realworld_trace: str | None = None,
    compare_v20_json: str | Path | None = None,
    compare_v20_phase2_json: str | Path | None = None,
    compare_v21_json: str | Path | None = None,
    max_workers: int = 4,
    n_boot: int = 5000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the pre-registered zero-shot, pedestrian, & real-world benchmark suite."""
    assert_split_disjoint()
    t_total0 = time.perf_counter()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    traces_dir = out_root / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    vtag = version_tag.strip().lower()
    if vtag not in ("stage5", "v21", "v22"):
        raise ValueError(f"Unsupported version_tag={version_tag!r}; expected 'stage5', 'v21', or 'v22'.")
    is_v21 = vtag == "v21"
    is_v22 = vtag == "v22"
    primary_arm = "neural_dbn_pure" if is_v22 else "neural_dbn_meu"
    ablation_default_mode: Literal["pure", "meu"] = "pure" if is_v22 else "meu"

    # Resolve & cryptographically verify frozen DBN + Policy checkpoints (fail loudly if missing)
    default_dbn_ckpt = V22_DBN_CKPT_REL if is_v22 else (V21_DBN_CKPT_REL if is_v21 else DBN_CKPT_REL)
    default_dbn_meta = V22_DBN_META_REL if is_v22 else (V21_DBN_META_REL if is_v21 else DBN_META_REL)
    default_pol_ckpt = V22_POL_CKPT_REL if is_v22 else (V21_POL_CKPT_REL if is_v21 else POL_CKPT_REL)
    default_pol_meta = V22_POL_META_REL if is_v22 else (V21_POL_META_REL if is_v21 else POL_META_REL)

    dbn_meta_arg = _infer_meta_path(dbn_checkpoint, dbn_meta, default_dbn_ckpt, default_dbn_meta)
    pol_meta_arg = _infer_meta_path(policy_checkpoint, policy_meta, default_pol_ckpt, default_pol_meta)
    dbn_ckpt_p = resolve_artifact_path(dbn_checkpoint, must_exist=True)
    dbn_meta_p = resolve_artifact_path(dbn_meta_arg, must_exist=True)
    pol_ckpt_p = resolve_artifact_path(policy_checkpoint, must_exist=True)
    pol_meta_p = resolve_artifact_path(pol_meta_arg, must_exist=True)

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    torch.set_num_threads(min(4, max(1, int(max_workers))))
    dbn_model, dbn_meta_dict = load_trained_dbn(dbn_ckpt_p, dbn_meta_p, verify_sha256=True, device="cpu")
    pol_model, pol_meta_dict = load_trained_policy(pol_ckpt_p, pol_meta_p, verify_sha256=True, device="cpu")
    meu_cfg = _load_meu_config_from_meta(pol_meta_dict)

    dbn_sha = file_sha256(dbn_ckpt_p)
    pol_sha = file_sha256(pol_ckpt_p)

    # Pre-validate comparison artifact upfront in v2.2 so we fail fast instead of after a long run
    v21_results: Mapping[str, Any] | None = None
    v21_json_rel: str | None = None
    if is_v22:
        v21_arg = compare_v21_json if compare_v21_json is not None else V22_COMPARE_V21_JSON_REL
        v21_p = resolve_artifact_path(v21_arg, must_exist=True)
        v21_results = json.loads(v21_p.read_text(encoding="utf-8"))
        v21_json_rel = _to_portable_relpath(v21_p)

    suite_set = {s.strip().upper() for s in suites}
    n_workers = max(1, min(4, int(max_workers)))
    suite_a_arms_primary = V22_SUITE_A_10_ARMS if is_v22 else ALL_9_ARMS
    suite_a_arms_hd = V22_SUITE_A_10_ARMS if is_v22 else MAIN_6_ARMS
    suite_a_main_arms = V22_MAIN_6_ARMS if is_v22 else MAIN_6_ARMS
    suite_c_arms = V22_REALWORLD_5_ARMS if is_v22 else REALWORLD_4_ARMS
    suite_d_arms = V22_SUITE_D_8_ARMS if is_v22 else SUITE_D_6_ARMS

    suite_a_scenarios = build_suite_a_scenarios(
        n_seeds_3x3=n_seeds_3x3,
        n_seeds_hd=n_seeds_hd,
        n_seeds_4x4=n_seeds_4x4,
        max_time_s=max_time_s,
        arms_primary=suite_a_arms_primary,
        arms_hd=suite_a_arms_hd,
    )
    rw_trace_spec = _parse_realworld_trace_spec(
        V22_REALWORLD_TRACE_DEFAULT
        if (realworld_trace is None and is_v22)
        else (V21_REALWORLD_TRACE_DEFAULT if (realworld_trace is None and is_v21) else realworld_trace)
    )

    benchmark_version = (
        "v22_zero_shot_v1" if is_v22 else ("v21_zero_shot_v1" if is_v21 else "stage5_zero_shot_v1")
    )
    results: dict[str, Any] = {
        "benchmark_version": benchmark_version,
        "primary_arm": primary_arm,
        "secondary_arm": "neural_dbn_meu" if is_v22 else "neural_dbn_pure",
        "splits_disjoint_verified": True,
        "models": {
            "dbn_checkpoint_path": _to_portable_relpath(dbn_ckpt_p),
            "dbn_meta_path": _to_portable_relpath(dbn_meta_p),
            "dbn_checkpoint_sha256": dbn_sha,
            "dbn_num_parameters": dbn_model.num_parameters,
            "policy_checkpoint_path": _to_portable_relpath(pol_ckpt_p),
            "policy_meta_path": _to_portable_relpath(pol_meta_p),
            "policy_checkpoint_sha256": pol_sha,
            "policy_num_parameters": pol_model.num_parameters,
            "meu_config": {
                "lambda_coll": meu_cfg.lambda_coll,
                "gamma_dev": meu_cfg.gamma_dev,
                "effort_weight": meu_cfg.effort_weight,
                "j_max_mps3": meu_cfg.j_max_mps3,
                "mu_lat": meu_cfg.mu_lat,
            },
        },
        "execution_config": {
            "version_tag": vtag,
            "ablation_default_mode": ablation_default_mode,
            "max_workers": n_workers,
            "worker_threads_per_process": 1,
            "main_process_torch_threads": min(4, max(1, int(max_workers))),
            "n_boot": int(n_boot),
            "n_seeds_3x3": int(n_seeds_3x3),
            "n_seeds_hd": int(n_seeds_hd),
            "n_seeds_4x4": int(n_seeds_4x4),
            "n_seeds_ped": int(n_seeds_ped),
            "unified_max_time_s": float(max_time_s) if max_time_s is not None else None,
            "suites_requested": sorted(suite_set),
            "compare_v21_json_path": v21_json_rel,
        },
        "suite_a": {},
        "suite_b": {},
        "suite_c": {},
        "suite_d": {},
        "traces": {},
    }

    mp_ctx = multiprocessing.get_context("spawn")
    init_args = (str(dbn_ckpt_p), str(dbn_meta_p), str(pol_ckpt_p), str(pol_meta_p))

    # -------------------------------------------------------------------------
    # SUITE B: Zero-Shot DBN Calibration (Per-Junction Cache Parity)
    # -------------------------------------------------------------------------
    if "B" in suite_set:
        results["suite_b"] = run_suite_b_zero_shot_calibration(
            dbn_model,
            pol_model,
            meu_cfg,
            seeds=SUITE_B_SEEDS,
            on_policy_mode="pure" if is_v22 else "meu",
            include_pedestrians=is_v22,
            verbose=verbose,
        )

    # -------------------------------------------------------------------------
    # SUITES A, C, & D: Parallel Closed-Loop Evaluation Pool (4 workers x 1 thread)
    # -------------------------------------------------------------------------
    if suite_set & {"A", "C", "D"}:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
            initializer=_worker_init,
            initargs=init_args,
        ) as pool:
            # --- SUITE A ---
            if "A" in suite_set:
                t_a0 = time.perf_counter()
                suite_a_scenarios_out: dict[str, Any] = {}
                all_primary_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in suite_a_arms_primary}
                all_suite_a_main_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in suite_a_main_arms}
                all_suite_a_full_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in suite_a_arms_primary}

                for sc in suite_a_scenarios:
                    t_sc0 = time.perf_counter()
                    topo_spec = ALL_TOPOLOGIES[sc.topology_name]
                    for s in sc.seeds:
                        validate_zero_shot_test_spec(sc.topology_name, s)

                    tasks: list[dict[str, Any]] = []
                    for seed in sc.seeds:
                        for arm in sc.arms:
                            trace_out_path: str | None = None
                            snaps_out_path: str | None = None
                            trace_key: str | None = None
                            if is_v22:
                                req_arms = V22_PREREGISTERED_SUITE_A_TRACES.get((sc.scenario_id, int(seed)), ())
                                if arm in req_arms:
                                    stem = f"{sc.scenario_id}_seed{seed}_{arm}"
                                    trace_out_path = str(traces_dir / f"{stem}.json")
                                    trace_key = stem
                                    if arm in V22_DBN_SNAPSHOT_ARMS:
                                        snaps_out_path = str(traces_dir / f"{stem}_dbn_snapshots.json")
                            elif (
                                sc.scenario_id == PREREGISTERED_TRACE_SCENARIO
                                and seed == PREREGISTERED_TRACE_SEED
                                and arm in PREREGISTERED_TRACE_ARMS
                            ):
                                trace_out_path = str(traces_dir / f"{sc.scenario_id}_seed{seed}_{arm}.json")
                                trace_key = arm
                                if arm == "neural_dbn_meu":
                                    snaps_out_path = str(
                                        traces_dir / f"{sc.scenario_id}_seed{seed}_{arm}_dbn_snapshots.json"
                                    )
                            tasks.append(
                                {
                                    "scenario_id": sc.scenario_id,
                                    "topology_name": sc.topology_name,
                                    "seed": int(seed),
                                    "duration_s": float(sc.duration_s),
                                    "arrival_rate_veh_per_s": float(sc.arrival_rate_veh_per_s),
                                    "max_time_s": float(sc.max_time_s),
                                    "arm": arm,
                                    "ablation_default_mode": ablation_default_mode,
                                    "trace_out_path": trace_out_path,
                                    "snapshots_out_path": snaps_out_path,
                                    "trace_key": trace_key,
                                }
                            )

                    if verbose:
                        print(
                            f"\n[Suite A] Launching {sc.scenario_id}: "
                            f"{len(sc.seeds)} seeds x {len(sc.arms)} arms = {len(tasks)} episodes "
                            f"(max_time_s={sc.max_time_s:.1f}s)...",
                            flush=True,
                        )

                    arm_episodes: dict[str, list[dict[str, Any]]] = {arm: [] for arm in sc.arms}
                    futures = [pool.submit(_run_suite_a_task, t) for t in tasks]
                    completed_cnt = 0
                    for fut in as_completed(futures):
                        ep_rec, trace_meta = fut.result()
                        arm_episodes[ep_rec["arm"]].append(ep_rec)
                        if trace_meta is not None:
                            tkey = str(trace_meta["trace_key"])
                            if tkey in results["traces"]:
                                raise RuntimeError(f"Duplicate trace_key collision: {tkey!r}")
                            results["traces"][tkey] = trace_meta
                        completed_cnt += 1
                        if verbose and (completed_cnt % 10 == 0 or completed_cnt == len(tasks)):
                            print(
                                f"  [{sc.scenario_id}] {completed_cnt}/{len(tasks)} completed "
                                f"({time.perf_counter() - t_sc0:.1f}s elapsed)",
                                flush=True,
                            )

                    for arm in sc.arms:
                        arm_episodes[arm].sort(key=lambda ep: int(ep["seed"]))

                    expected_keys = [f"{sc.scenario_id}:seed={s}" for s in sc.seeds]
                    cohort_sha_map = assert_arm_cohort_parity(arm_episodes, expected_keys=expected_keys)

                    agg_by_arm = {arm: aggregate_episode_metrics(arm_episodes[arm]) for arm in sc.arms}
                    paired_stats_meu = _compute_paired_stats_block(
                        arm_episodes,
                        reference_arm="neural_dbn_meu",
                        n_boot=n_boot,
                        seed=42,
                    )
                    paired_stats_pure = _compute_paired_stats_block(
                        arm_episodes,
                        reference_arm="neural_dbn_pure",
                        n_boot=n_boot,
                        seed=42,
                    )

                    # Aggregate collision root causes across all episodes for every arm
                    col_rc_a: dict[str, Any] = {}
                    for arm in sc.arms:
                        cat_tot: Counter[str] = Counter()
                        junc_tot: Counter[str] = Counter()
                        in_j = out_j = 0
                        for ep in arm_episodes[arm]:
                            d = ep.get("collision_diagnostics", {})
                            in_j += int(d.get("in_junction_pairs", 0))
                            out_j += int(d.get("out_of_junction_pairs", 0))
                            for kc, vc in d.get("category_counts", {}).items():
                                cat_tot[kc] += int(vc)
                            for kj, vj in d.get("junction_pair_counts", {}).items():
                                junc_tot[kj] += int(vj)
                        col_rc_a[arm] = {
                            "total_colliding_pairs": int(in_j + out_j),
                            "in_junction_pairs": in_j,
                            "out_of_junction_pairs": out_j,
                            "category_counts": dict(sorted(cat_tot.items(), key=lambda kv: (-kv[1], kv[0]))),
                            "top_colliding_junctions": dict(sorted(junc_tot.items(), key=lambda kv: (-kv[1], kv[0]))[:8]),
                        }

                    # Accumulate pooled multi-scenario cohorts
                    if sc.scenario_id in ("unseen_grid3x3_asym", "unseen_grid4x4_city"):
                        for arm in suite_a_arms_primary:
                            all_primary_by_arm[arm].extend(arm_episodes[arm])
                    if set(suite_a_arms_primary).issubset(arm_episodes.keys()):
                        for arm in suite_a_arms_primary:
                            all_suite_a_full_by_arm[arm].extend(arm_episodes[arm])
                    for arm in suite_a_main_arms:
                        all_suite_a_main_by_arm[arm].extend(arm_episodes[arm])

                    arm_modes = {
                        arm: {
                            "coordinator_mode": arm_episodes[arm][0]["coordinator_mode"],
                            "ablation_mode": arm_episodes[arm][0]["ablation_mode"],
                        }
                        for arm in sc.arms
                    }
                    suite_a_scenarios_out[sc.scenario_id] = {
                        "scenario_id": sc.scenario_id,
                        "description": sc.description,
                        "topology_name": sc.topology_name,
                        "split": topo_spec.split,
                        "rows": topo_spec.rows,
                        "cols": topo_spec.cols,
                        "num_junctions": topo_spec.num_junctions,
                        "block_lengths_x": list(topo_spec.block_lengths_x),
                        "block_lengths_y": list(topo_spec.block_lengths_y),
                        "fringe_length_m": float(topo_spec.fringe_length),
                        "speed_limit_mps": topo_spec.speed_limit,
                        "seeds": list(sc.seeds),
                        "duration_s": float(sc.duration_s),
                        "arrival_rate_veh_per_s": float(sc.arrival_rate_veh_per_s),
                        "max_time_s": float(sc.max_time_s),
                        "arms": list(sc.arms),
                        "arm_modes": arm_modes,
                        "cohort_parity_verified": True,
                        "cohort_sha256_by_episode": cohort_sha_map,
                        "wall_time_s": round(time.perf_counter() - t_sc0, 2),
                        "summary_by_arm": agg_by_arm,
                        "collision_root_cause_by_arm": col_rc_a,
                        "paired_stats_vs_neural_dbn_pure": paired_stats_pure,
                        "paired_stats_vs_neural_dbn_meu": paired_stats_meu,
                        "episodes_by_arm": arm_episodes,
                    }

                    if verbose:
                        print(f"\n=== Suite A Summary: {sc.scenario_id} ({time.perf_counter() - t_sc0:.1f}s) ===", flush=True)
                        for arm in sc.arms:
                            s_a = agg_by_arm[arm]
                            print(
                                f"  {arm:28s} | cols={s_a['total_collision_pairs']:3d} "
                                f"(0-col {s_a['zero_collision_episodes']:2d}/{s_a['n_episodes']:2d}) | "
                                f"clr={str(s_a['min_obb_clearance_m']):>7s}m | "
                                f"delay={s_a['mean_delay_s']:6.2f}s (med={s_a['median_delay_s']:6.2f}s, p95={s_a['p95_delay_s']:6.2f}s) | "
                                f"nonstop={s_a['nonstop_rate']:.3f} comp={s_a['completion_rate']:.3f} "
                                f"c_brk={s_a['total_curve_auto_brake_steps']:6d} mod={s_a['mean_upstream_mod_dist_m']:5.1f}m",
                                flush=True,
                            )

                assert_arm_cohort_parity(all_primary_by_arm)
                assert_arm_cohort_parity(all_suite_a_main_by_arm)
                n_primary = len(all_primary_by_arm[primary_arm])
                n_all = len(all_suite_a_main_by_arm[primary_arm])
                n_arms_p = len(suite_a_arms_primary)
                suite_a_dict: dict[str, Any] = {
                    "wall_time_s": round(time.perf_counter() - t_a0, 2),
                    "scenarios": suite_a_scenarios_out,
                    f"pooled_primary_{n_primary}_all_{n_arms_p}_arms": {
                        "n_episodes": n_primary,
                        "included_scenarios": ["unseen_grid3x3_asym", "unseen_grid4x4_city"],
                        "summary_by_arm": {
                            arm: aggregate_episode_metrics(all_primary_by_arm[arm]) for arm in suite_a_arms_primary
                        },
                        "paired_stats_vs_neural_dbn_pure": _compute_paired_stats_block(
                            all_primary_by_arm, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
                        ),
                        "paired_stats_vs_neural_dbn_meu": _compute_paired_stats_block(
                            all_primary_by_arm, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
                        ),
                    },
                    f"pooled_all_{n_all}_main_6_arms": {
                        "n_episodes": n_all,
                        "included_scenarios": [sc.scenario_id for sc in suite_a_scenarios],
                        "summary_by_arm": {
                            arm: aggregate_episode_metrics(all_suite_a_main_by_arm[arm]) for arm in suite_a_main_arms
                        },
                        "paired_stats_vs_neural_dbn_pure": _compute_paired_stats_block(
                            all_suite_a_main_by_arm, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
                        ),
                        "paired_stats_vs_neural_dbn_meu": _compute_paired_stats_block(
                            all_suite_a_main_by_arm, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
                        ),
                    },
                }
                if is_v22 and len(all_suite_a_full_by_arm[primary_arm]) == n_all:
                    assert_arm_cohort_parity(all_suite_a_full_by_arm)
                    suite_a_dict[f"pooled_all_{n_all}_all_{n_arms_p}_arms"] = {
                        "n_episodes": n_all,
                        "included_scenarios": [sc.scenario_id for sc in suite_a_scenarios],
                        "summary_by_arm": {
                            arm: aggregate_episode_metrics(all_suite_a_full_by_arm[arm]) for arm in suite_a_arms_primary
                        },
                        "paired_stats_vs_neural_dbn_pure": _compute_paired_stats_block(
                            all_suite_a_full_by_arm, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
                        ),
                        "paired_stats_vs_neural_dbn_meu": _compute_paired_stats_block(
                            all_suite_a_full_by_arm, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
                        ),
                    }
                results["suite_a"] = suite_a_dict

            # --- SUITE D (Phase 2 Zero-Shot Pedestrians) ---
            if "D" in suite_set:
                t_d0 = time.perf_counter()
                d_seeds = tuple(range(5000, 5000 + int(n_seeds_ped)))
                d_max_t = float(max_time_s) if max_time_s is not None else 420.0
                d_spec = SuiteDScenarioSpec(
                    seeds=d_seeds,
                    max_time_s=d_max_t,
                    arms=suite_d_arms,
                    description=(
                        f"Unseen 3x3 asymmetric grid with crosswalk pedestrians "
                        f"(9 intersections, 0.75 veh/s, 0.15 ped/j/s, {len(d_seeds)} seeds)"
                    ),
                )
                topo_spec_d = ALL_TOPOLOGIES[d_spec.topology_name]
                for s in d_spec.seeds:
                    validate_zero_shot_test_spec(d_spec.topology_name, s)

                tasks_d: list[dict[str, Any]] = []
                d_trace_arms = V22_PREREGISTERED_SUITE_D_TRACE_ARMS if is_v22 else ("neural_dbn_meu",)
                for seed in d_spec.seeds:
                    for arm in d_spec.arms:
                        trace_out_path = None
                        snaps_out_path = None
                        trace_key = None
                        if seed == d_spec.trace_seed and arm in d_trace_arms:
                            stem = f"phase2_{d_spec.topology_name}_seed{seed}_{arm}"
                            trace_out_path = str(traces_dir / f"{stem}.json")
                            trace_key = stem if is_v22 else f"phase2_{arm}"
                            if arm in V22_DBN_SNAPSHOT_ARMS:
                                snaps_out_path = str(traces_dir / f"{stem}_dbn_snapshots.json")
                        tasks_d.append(
                            {
                                "scenario_id": d_spec.scenario_id,
                                "topology_name": d_spec.topology_name,
                                "seed": int(seed),
                                "duration_s": float(d_spec.duration_s),
                                "arrival_rate_veh_per_s": float(d_spec.arrival_rate_veh_per_s),
                                "ped_rate_per_junction_s": float(d_spec.ped_rate_per_junction_s),
                                "max_time_s": float(d_spec.max_time_s),
                                "arm": arm,
                                "ablation_default_mode": ablation_default_mode,
                                "trace_out_path": trace_out_path,
                                "snapshots_out_path": snaps_out_path,
                                "trace_key": trace_key,
                            }
                        )

                if verbose:
                    print(
                        f"\n[Suite D] Launching {d_spec.scenario_id}: "
                        f"{len(d_spec.seeds)} seeds x {len(d_spec.arms)} arms = {len(tasks_d)} episodes "
                        f"(max_time_s={d_spec.max_time_s:.1f}s)...",
                        flush=True,
                    )

                arm_eps_d: dict[str, list[dict[str, Any]]] = {arm: [] for arm in d_spec.arms}
                futs_d = [pool.submit(_run_suite_d_task, t) for t in tasks_d]
                done_d = 0
                phase2_trace_metas: dict[str, Any] = {}
                for fut in as_completed(futs_d):
                    ep_rec, trace_meta = fut.result()
                    arm_eps_d[ep_rec["arm"]].append(ep_rec)
                    if trace_meta is not None:
                        tkey = str(trace_meta["trace_key"])
                        if tkey in results["traces"]:
                            raise RuntimeError(f"Duplicate trace_key collision: {tkey!r}")
                        results["traces"][tkey] = trace_meta
                        phase2_trace_metas[str(trace_meta["arm"])] = trace_meta
                    done_d += 1
                    if verbose and (done_d % 8 == 0 or done_d == len(tasks_d)):
                        print(
                            f"  [{d_spec.scenario_id}] {done_d}/{len(tasks_d)} completed "
                            f"({time.perf_counter() - t_d0:.1f}s elapsed)",
                            flush=True,
                        )

                for arm in d_spec.arms:
                    arm_eps_d[arm].sort(key=lambda ep: int(ep["seed"]))

                exp_keys_d = [f"{d_spec.scenario_id}:seed={s}" for s in d_spec.seeds]
                veh_sha_d = assert_arm_cohort_parity(arm_eps_d, expected_keys=exp_keys_d)
                ped_sha_d = assert_ped_cohort_parity(arm_eps_d, expected_keys=exp_keys_d)

                agg_d = {arm: aggregate_suite_d_metrics(arm_eps_d[arm]) for arm in d_spec.arms}
                paired_d_pure = _compute_paired_stats_block(
                    arm_eps_d,
                    reference_arm="neural_dbn_pure",
                    metrics_spec=SUITE_D_PAIRED_METRICS_SPEC,
                    n_boot=n_boot,
                    seed=42,
                )
                paired_d_meu = _compute_paired_stats_block(
                    arm_eps_d,
                    reference_arm="neural_dbn_meu",
                    metrics_spec=SUITE_D_PAIRED_METRICS_SPEC,
                    n_boot=n_boot,
                    seed=42,
                )
                arm_modes_d = {
                    arm: {
                        "coordinator_mode": arm_eps_d[arm][0]["coordinator_mode"],
                        "ablation_mode": arm_eps_d[arm][0]["ablation_mode"],
                    }
                    for arm in d_spec.arms
                }

                suite_d_out: dict[str, Any] = {
                    "scenario_id": d_spec.scenario_id,
                    "description": d_spec.description,
                    "topology_name": d_spec.topology_name,
                    "split": topo_spec_d.split,
                    "rows": topo_spec_d.rows,
                    "cols": topo_spec_d.cols,
                    "num_junctions": topo_spec_d.num_junctions,
                    "seeds": list(d_spec.seeds),
                    "duration_s": float(d_spec.duration_s),
                    "arrival_rate_veh_per_s": float(d_spec.arrival_rate_veh_per_s),
                    "ped_rate_per_junction_s": float(d_spec.ped_rate_per_junction_s),
                    "max_time_s": float(d_spec.max_time_s),
                    "arms": list(d_spec.arms),
                    "arm_modes": arm_modes_d,
                    "cohort_parity_verified": True,
                    "ped_cohort_parity_verified": True,
                    "cohort_sha256_by_episode": veh_sha_d,
                    "ped_cohort_sha256_by_episode": ped_sha_d,
                    "wall_time_s": round(time.perf_counter() - t_d0, 2),
                    "summary_by_arm": agg_d,
                    "paired_stats_vs_neural_dbn_pure": paired_d_pure,
                    "paired_stats_vs_neural_dbn_meu": paired_d_meu,
                    "episodes_by_arm": arm_eps_d,
                }
                p2_artifacts = _export_phase2_n10_json_and_fig4(
                    suite_d_out,
                    results["models"],
                    phase2_trace_metas,
                    out_root,
                    version_tag=vtag,
                )
                suite_d_out["artifacts"] = p2_artifacts
                results["suite_d"] = suite_d_out

                if verbose:
                    print(f"\n=== Suite D Summary: {d_spec.scenario_id} ({time.perf_counter() - t_d0:.1f}s) ===", flush=True)
                    for arm in d_spec.arms:
                        sd = agg_d[arm]
                        print(
                            f"  {arm:30s} | v_col={sd['total_collision_pairs']:3d} p_col={sd['total_ped_collision_pairs']:3d} "
                            f"(0-col {sd['zero_any_collision_episodes']:2d}/{sd['n_episodes']:2d}) | "
                            f"v_clr={str(sd['min_obb_clearance_m']):>7s}m p_clr={str(sd['min_ped_clearance_m']):>7s}m | "
                            f"v_del={sd['mean_delay_s']:6.2f}s p_wait={sd['ped_mean_wait_s']:5.2f}s (p95={sd['ped_p95_wait_s']:5.2f}s) | "
                            f"ns={sd['nonstop_rate']:.3f} comp={sd['completion_rate']:.3f}/{sd['ped_completion_rate']:.3f} "
                            f"c_brk={sd['total_curve_auto_brake_steps']:6d}",
                            flush=True,
                        )
                    print(f"  Phase 2 JSON: {p2_artifacts['phase2_json_path']} (SHA-256: {p2_artifacts['phase2_json_sha256']})", flush=True)
                    print(f"  Phase 2 Fig4: {p2_artifacts['fig4_path']} (SHA-256: {p2_artifacts['fig4_sha256']})", flush=True)

            # --- SUITE C ---
            if "C" in suite_set:
                t_c0 = time.perf_counter()
                cities_out: dict[str, Any] = {}
                pooled_rw_20_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in suite_c_arms}
                rw_trace_arms = V22_PREREGISTERED_SUITE_C_TRACE_ARMS if is_v22 else ("neural_dbn_meu",)

                for bid in REALWORLD_BENCHMARK_IDS:
                    t_b0 = time.perf_counter()
                    bundle = load_municipal_benchmark(
                        bid,
                        verify_sha256=True,
                        ensure_valid_protected_signals=True,
                    )
                    ok_disj, disj_errs = verify_windows_disjoint(bundle.windows)
                    if not ok_disj:
                        raise ValueError(f"Suite C I-R3 disjointness failed for {bid}: {disj_errs}")
                    if len(bundle.windows) != 5:
                        raise ValueError(f"Expected 5 disjoint windows for {bid}, got {len(bundle.windows)}.")

                    geom_profile = _profile_network_geometry(bundle.network)
                    tasks_c: list[dict[str, Any]] = []
                    for w in bundle.windows:
                        for arm in suite_c_arms:
                            trace_out_path = None
                            snaps_out_path = None
                            trace_key = None
                            if (
                                rw_trace_spec is not None
                                and bid == rw_trace_spec[0]
                                and w.window_index == rw_trace_spec[1]
                                and arm in rw_trace_arms
                            ):
                                stem = f"{bid}_W{w.window_index}_{arm}"
                                trace_out_path = str(traces_dir / f"{stem}.json")
                                trace_key = stem if is_v22 else f"realworld_{stem}"
                                if arm in V22_DBN_SNAPSHOT_ARMS:
                                    snaps_out_path = str(traces_dir / f"{stem}_dbn_snapshots.json")
                            tasks_c.append(
                                {
                                    "benchmark_id": bid,
                                    "window_index": w.window_index,
                                    "arm": arm,
                                    "ablation_default_mode": ablation_default_mode,
                                    "drain_buffer_s": 200.0,
                                    "max_time_s": float(max_time_s) if max_time_s is not None else None,
                                    "trace_out_path": trace_out_path,
                                    "snapshots_out_path": snaps_out_path,
                                    "trace_key": trace_key,
                                }
                            )
                    if verbose:
                        mt_lbl = f"{max_time_s:.1f}s" if max_time_s is not None else "380.0s"
                        print(
                            f"\n[Suite C] Launching {bid}: 5 disjoint windows x {len(suite_c_arms)} arms = {len(tasks_c)} episodes "
                            f"(max_time_s={mt_lbl})...",
                            flush=True,
                        )

                    arm_eps_c: dict[str, list[dict[str, Any]]] = {arm: [] for arm in suite_c_arms}
                    futs_c = [pool.submit(_run_suite_c_task, t) for t in tasks_c]
                    done_c = 0
                    for fut in as_completed(futs_c):
                        ep_rec, trace_meta = fut.result()
                        arm_eps_c[ep_rec["arm"]].append(ep_rec)
                        if trace_meta is not None:
                            tkey = str(trace_meta["trace_key"])
                            if tkey in results["traces"]:
                                raise RuntimeError(f"Duplicate trace_key collision: {tkey!r}")
                            results["traces"][tkey] = trace_meta
                        done_c += 1
                        if verbose and (done_c % 5 == 0 or done_c == len(tasks_c)):
                            print(
                                f"  [{bid}] {done_c}/{len(tasks_c)} completed ({time.perf_counter() - t_b0:.1f}s elapsed)",
                                flush=True,
                            )

                    for arm in suite_c_arms:
                        arm_eps_c[arm].sort(key=lambda ep: int(ep["window_index"]))
                        pooled_rw_20_by_arm[arm].extend(arm_eps_c[arm])

                    exp_keys_c = [f"{bid}:W{w.window_index}" for w in bundle.windows]
                    cohort_sha_c = assert_arm_cohort_parity(arm_eps_c, expected_keys=exp_keys_c)
                    if len(set(cohort_sha_c.values())) != 5:
                        raise ValueError(f"I-R3 violation: {bid} does not have 5 unique window cohort SHA-256s!")

                    agg_c = {arm: aggregate_episode_metrics(arm_eps_c[arm]) for arm in suite_c_arms}
                    paired_vs_pure_c = (
                        _compute_paired_stats_block(arm_eps_c, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42)
                        if "neural_dbn_pure" in arm_eps_c
                        else {}
                    )
                    paired_vs_meu = _compute_paired_stats_block(
                        arm_eps_c, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
                    )
                    paired_vs_mp = _compute_paired_stats_block(
                        arm_eps_c, reference_arm="signal_matched_maxpressure", n_boot=n_boot, seed=42
                    )

                    # Aggregate factual collision root-cause diagnostics across W0..W4 for EVERY arm
                    col_root_cause_by_arm: dict[str, Any] = {}
                    for arm in suite_c_arms:
                        cat_tot: Counter[str] = Counter()
                        junc_tot: Counter[str] = Counter()
                        in_j_tot = 0
                        out_j_tot = 0
                        for ep in arm_eps_c[arm]:
                            d = ep.get("collision_diagnostics", {})
                            in_j_tot += int(d.get("in_junction_pairs", 0))
                            out_j_tot += int(d.get("out_of_junction_pairs", 0))
                            for k_cat, v_cnt in d.get("category_counts", {}).items():
                                cat_tot[k_cat] += int(v_cnt)
                            for k_j, v_cnt in d.get("junction_pair_counts", {}).items():
                                junc_tot[k_j] += int(v_cnt)
                        col_root_cause_by_arm[arm] = {
                            "total_colliding_pairs": int(in_j_tot + out_j_tot),
                            "in_junction_pairs": in_j_tot,
                            "out_of_junction_pairs": out_j_tot,
                            "category_counts": dict(sorted(cat_tot.items(), key=lambda kv: (-kv[1], kv[0]))),
                            "top_colliding_junctions": dict(
                                sorted(junc_tot.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
                            ),
                        }

                    spec_rw = bundle.spec
                    cities_out[bid] = {
                        "benchmark_id": bid,
                        "arms": list(suite_c_arms),
                        "provenance": {
                            "display_name": spec_rw.display_name,
                            "city_name": spec_rw.city_name,
                            "country": spec_rw.country,
                            "citation": spec_rw.citation,
                            "license_name": spec_rw.license_name,
                            "demand_source_type": spec_rw.demand_source_type,
                            "source_time_bounds_s": list(spec_rw.source_time_bounds_s),
                            "real_components": list(spec_rw.real_components),
                            "derived_or_engineered_components": list(spec_rw.derived_or_engineered_components),
                            "provenance_summary": spec_rw.provenance_summary,
                            "verified_file_sha256": dict(bundle.verified_file_sha256),
                            "signal_adaptation_log": bundle.signal_adaptation_log,
                        },
                        "network_geometry_profile": geom_profile,
                        "windows_disjoint_verified": True,
                        "cohort_parity_verified": True,
                        "windows_metadata": [
                            {
                                "window_index": w.window_index,
                                "source_t_start_s": float(w.source_t_start_s),
                                "source_t_end_s": float(w.source_t_end_s),
                                "cohort_duration_s": float(w.cohort.duration_s),
                                "n_raw_trips_in_window": int(w.n_raw_trips_in_window),
                                "n_routed_vehicles": int(w.n_routed_vehicles),
                                "cohort_sha256": w.cohort.cohort_sha256,
                            }
                            for w in bundle.windows
                        ],
                        "cohort_sha256_by_episode": cohort_sha_c,
                        "wall_time_s": round(time.perf_counter() - t_b0, 2),
                        "summary_by_arm": agg_c,
                        "collision_root_cause_by_arm": col_root_cause_by_arm,
                        "paired_stats_vs_neural_dbn_pure": paired_vs_pure_c,
                        "paired_stats_vs_neural_dbn_meu": paired_vs_meu,
                        "paired_stats_vs_signal_matched_maxpressure": paired_vs_mp,
                        "episodes_by_arm": arm_eps_c,
                    }

                    if verbose:
                        print(f"\n=== Suite C Summary: {bid} (W0..W4, {time.perf_counter() - t_b0:.1f}s) ===", flush=True)
                        for arm in suite_c_arms:
                            s_c = agg_c[arm]
                            print(
                                f"  {arm:28s} | cols={s_c['total_collision_pairs']:3d} "
                                f"(0-col {s_c['zero_collision_episodes']}/5) | "
                                f"clr={str(s_c['min_obb_clearance_m']):>7s}m | "
                                f"delay={s_c['mean_delay_s']:6.2f}s (p95={s_c['p95_delay_s']:6.2f}s) | "
                                f"nonstop={s_c['nonstop_rate']:.3f} comp={s_c['completion_rate']:.3f} "
                                f"c_brk={s_c['total_curve_auto_brake_steps']:7d} kin={s_c['max_kinematic_violation']:.2e}",
                                flush=True,
                            )
                        for dbn_arm in ("neural_dbn_pure", "neural_dbn_meu"):
                            if dbn_arm in col_root_cause_by_arm and col_root_cause_by_arm[dbn_arm]["total_colliding_pairs"] > 0:
                                print(
                                    f"    [Honest {dbn_arm} collision causes]: {col_root_cause_by_arm[dbn_arm]['category_counts']}",
                                    flush=True,
                                )

                assert_arm_cohort_parity(pooled_rw_20_by_arm)
                pooled_c_block: dict[str, Any] = {
                    "n_episodes": 20,
                    "included_benchmarks": list(REALWORLD_BENCHMARK_IDS),
                    "arms": list(suite_c_arms),
                    "summary_by_arm": {
                        arm: aggregate_episode_metrics(pooled_rw_20_by_arm[arm]) for arm in suite_c_arms
                    },
                    "paired_stats_vs_neural_dbn_meu": _compute_paired_stats_block(
                        pooled_rw_20_by_arm, reference_arm="neural_dbn_meu", n_boot=n_boot, seed=42
                    ),
                    "paired_stats_vs_signal_matched_maxpressure": _compute_paired_stats_block(
                        pooled_rw_20_by_arm, reference_arm="signal_matched_maxpressure", n_boot=n_boot, seed=42
                    ),
                }
                if "neural_dbn_pure" in pooled_rw_20_by_arm:
                    pooled_c_block["paired_stats_vs_neural_dbn_pure"] = _compute_paired_stats_block(
                        pooled_rw_20_by_arm, reference_arm="neural_dbn_pure", n_boot=n_boot, seed=42
                    )
                results["suite_c"] = {
                    "wall_time_s": round(time.perf_counter() - t_c0, 2),
                    "arms": list(suite_c_arms),
                    "benchmarks": cities_out,
                    "pooled_all_20_windows": pooled_c_block,
                }

    results["total_wall_time_s"] = round(time.perf_counter() - t_total0, 2)

    # Save complete RFC 8259 JSON artifact + Markdown report (strictly portable paths)
    json_name = (
        "v22_benchmark_results.json"
        if is_v22
        else ("v21_benchmark_results.json" if is_v21 else "stage5_benchmark_results.json")
    )
    md_name = "V22_RESULTS.md" if is_v22 else ("V21_RESULTS.md" if is_v21 else "STAGE5_RESULTS.md")
    json_path = out_root / json_name
    json_text = json.dumps(results, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    _assert_portable_text(json_text, json_name)
    json_path.write_text(json_text, encoding="utf-8")
    json_sha = file_sha256(json_path)

    v20_results: Mapping[str, Any] | None = None
    v20_phase2: Mapping[str, Any] | None = None
    if is_v21:
        v20_p = resolve_artifact_path(compare_v20_json or "outputs/nextgen/eval/stage5_benchmark_results.json")
        if v20_p.exists():
            v20_results = json.loads(v20_p.read_text(encoding="utf-8"))
        v20_p2 = resolve_artifact_path(compare_v20_phase2_json or "outputs/nextgen/viz/phase2_zeroshot_results.json")
        if v20_p2.exists():
            v20_phase2 = json.loads(v20_p2.read_text(encoding="utf-8"))

    md_text = render_markdown_report(
        results,
        json_sha256=json_sha,
        v20_results=v20_results,
        v20_phase2_results=v20_phase2,
        v21_results=v21_results,
    )
    _assert_portable_text(md_text, md_name)
    md_path = out_root / md_name
    md_path.write_text(md_text, encoding="utf-8")
    md_sha = file_sha256(md_path)

    if verbose:
        hdr = "V2.2" if is_v22 else ("V2.1" if is_v21 else "Stage 5")
        print(f"\n=== {hdr} Benchmark Complete ({results['total_wall_time_s']:.1f}s) ===", flush=True)
        print(f"  JSON: {_to_portable_relpath(json_path)} (SHA-256: {json_sha})", flush=True)
        print(f"  MD  : {_to_portable_relpath(md_path)} (SHA-256: {md_sha})", flush=True)
        for arm_t, tmeta in sorted(results["traces"].items()):
            snap_s = (
                f", snaps={tmeta['dbn_snapshots_file_name']}({tmeta['dbn_snapshots_sha256'][:12]}...)"
                if "dbn_snapshots_file_name" in tmeta
                else ""
            )
            print(
                f"  Trace[{arm_t}]: {tmeta['rel_path']} "
                f"(trace_sha256={tmeta['trace_sha256'][:16]}..., file_sha256={tmeta['file_sha256'][:16]}...{snap_s})",
                flush=True,
            )

    return results


# =============================================================================
# Human-Readable Markdown Report Renderer (Single Source of Truth from JSON)
# =============================================================================


def _fmt_clr(v: float | None) -> str:
    return "N/A" if v is None else f"{v:+.3f}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _render_v20_vs_v21_comparison_section(
    results: Mapping[str, Any],
    v20_results: Mapping[str, Any] | None,
    v20_phase2: Mapping[str, Any] | None,
) -> list[str]:
    """Build explicit v2.0 vs v2.1 side-by-side comparison tables across Suites A, B, C, and D."""
    if v20_results is None and v20_phase2 is None:
        return []

    lines: list[str] = []
    lines.append("## v2.0 (Stage 3/4) vs v2.1 Side-by-Side Comparison")
    lines.append("")
    lines.append(
        "> [!NOTE]\n"
        "> All v2.0 metrics are loaded directly from audited `stage5_benchmark_results.json` (`n=10/5/6` Suite A, `n=20` Suite C) "
        "and `phase2_zeroshot_results.json` (`n=5`, `max_time=255s`). All v2.1 metrics come from the audited `v21_benchmark_results.json` "
        "(`n=10/10/10` Suite A, `n=20` Suite C, `n=10` Suite D, unified `max_time=420s`)."
    )
    lines.append("")

    # --- Suite A comparison ---
    sa_21 = results.get("suite_a", {}).get("scenarios", {})
    sa_20 = (v20_results or {}).get("suite_a", {}).get("scenarios", {})
    if sa_21 and sa_20:
        lines.append("### Suite A — Zero-Shot Unseen Grids (`neural_dbn_meu` & `neural_dbn_pure`)")
        lines.append("")
        lines.append("| Scenario / Arm | v2.0 Coll (0-col eps) | v2.1 Coll (0-col eps) | v2.0 Min Clr (m) | v2.1 Min Clr (m) | v2.0 Delay (s) | v2.1 Delay (s) | v2.0 Nonstop | v2.1 Nonstop |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sc_id in ("unseen_grid3x3_asym", "unseen_grid3x3_asym_high_density", "unseen_grid4x4_city"):
            if sc_id not in sa_21 or sc_id not in sa_20:
                continue
            for arm in ("neural_dbn_meu", "neural_dbn_pure"):
                s20 = sa_20[sc_id]["summary_by_arm"].get(arm)
                s21 = sa_21[sc_id]["summary_by_arm"].get(arm)
                if not s20 or not s21:
                    continue
                lines.append(
                    f"| `{sc_id}` / `{arm}` | "
                    f"{s20['total_collision_pairs']} ({s20['zero_collision_episodes']}/{s20['n_episodes']}) | "
                    f"{s21['total_collision_pairs']} ({s21['zero_collision_episodes']}/{s21['n_episodes']}) | "
                    f"{_fmt_clr(s20['min_obb_clearance_m'])} | {_fmt_clr(s21['min_obb_clearance_m'])} | "
                    f"{s20['mean_delay_s']:.2f} | {s21['mean_delay_s']:.2f} | "
                    f"{s20['nonstop_rate']:.3f} | {s21['nonstop_rate']:.3f} |"
                )
        lines.append("")

    # --- Suite B comparison ---
    sb_21 = results.get("suite_b", {})
    sb_20 = (v20_results or {}).get("suite_b", {})
    if sb_21 and sb_20:
        lines.append("### Suite B — Zero-Shot DBN Calibration (`unseen_grid3x3_asym`, seeds `5000..5002`)")
        lines.append("")
        lines.append("| Regime / Metric | v2.0 `full` | v2.0 `empty_edges` | v2.1 `full` | v2.1 `empty_edges` | v2.1 vs v2.0 `full` Δ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for lbl, key in (("Behavioral", "behavioral_rollout_arms"), ("On-Policy MEU", "on_policy_meu_arms")):
            if key not in sb_21 or key not in sb_20:
                continue
            f20, e20 = sb_20[key]["neural_dbn_full"], sb_20[key]["neural_dbn_empty_edges"]
            f21, e21 = sb_21[key]["neural_dbn_full"], sb_21[key]["neural_dbn_empty_edges"]
            for m_lbl, mk in (
                ("Combined NLL", "combined_nll"),
                ("Time-Bin NLL", "time_bin_nll"),
                ("Action NLL", "action_nll"),
                ("Yield Brier", "yield_brier"),
                ("Yield ECE", "yield_ece"),
            ):
                lines.append(
                    f"| {lbl} — {m_lbl} | {f20[mk]:.4f} | {e20[mk]:.4f} | "
                    f"{f21[mk]:.4f} | {e21[mk]:.4f} | {f21[mk] - f20[mk]:+.4f} |"
                )
        lines.append("")

    # --- Suite C comparison ---
    sc_21 = results.get("suite_c", {}).get("benchmarks", {})
    sc_20 = (v20_results or {}).get("suite_c", {}).get("benchmarks", {})
    if sc_21 and sc_20:
        lines.append("### Suite C — Real-World Municipal Flows (`neural_dbn_meu`, Disjoint Windows `W0..W4`)")
        lines.append("")
        lines.append("| City | v2.0 Coll (0-col win) | v2.1 Coll (0-col win) | Coll Δ | v2.0 Delay (s) | v2.1 Delay (s) | v2.0 Nonstop | v2.1 Nonstop | v2.0 Max Kin Viol | v2.1 Max Kin Viol |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bid in REALWORLD_BENCHMARK_IDS:
            if bid not in sc_21 or bid not in sc_20:
                continue
            s20 = sc_20[bid]["summary_by_arm"]["neural_dbn_meu"]
            s21 = sc_21[bid]["summary_by_arm"]["neural_dbn_meu"]
            c_delta = int(s21["total_collision_pairs"]) - int(s20["total_collision_pairs"])
            c_pct = 100.0 * c_delta / max(1, int(s20["total_collision_pairs"]))
            lines.append(
                f"| `{bid}` | {s20['total_collision_pairs']} ({s20['zero_collision_episodes']}/5) | "
                f"{s21['total_collision_pairs']} ({s21['zero_collision_episodes']}/5) | "
                f"{c_delta:+d} ({c_pct:+.1f}%) | {s20['mean_delay_s']:.2f} | {s21['mean_delay_s']:.2f} | "
                f"{s20['nonstop_rate']:.3f} | {s21['nonstop_rate']:.3f} | "
                f"{s20['max_kinematic_violation']:.2e} | {s21['max_kinematic_violation']:.2e} |"
            )
        p20 = (v20_results or {}).get("suite_c", {}).get("pooled_all_20_windows", {}).get("summary_by_arm", {}).get("neural_dbn_meu")
        p21 = results.get("suite_c", {}).get("pooled_all_20_windows", {}).get("summary_by_arm", {}).get("neural_dbn_meu")
        if p20 and p21:
            c_delta = int(p21["total_collision_pairs"]) - int(p20["total_collision_pairs"])
            c_pct = 100.0 * c_delta / max(1, int(p20["total_collision_pairs"]))
            lines.append(
                f"| **Pooled (`n=20`)** | **{p20['total_collision_pairs']} ({p20['zero_collision_episodes']}/20)** | "
                f"**{p21['total_collision_pairs']} ({p21['zero_collision_episodes']}/20)** | "
                f"**{c_delta:+d} ({c_pct:+.1f}%)** | **{p20['mean_delay_s']:.2f}** | **{p21['mean_delay_s']:.2f}** | "
                f"**{p20['nonstop_rate']:.3f}** | **{p21['nonstop_rate']:.3f}** | "
                f"**{p20['max_kinematic_violation']:.2e}** | **{p21['max_kinematic_violation']:.2e}** |"
            )
        lines.append("")

    # --- Suite D comparison ---
    sd_21 = results.get("suite_d", {})
    if sd_21 and v20_phase2:
        lines.append("### Suite D — Zero-Shot Crosswalk Pedestrians (`unseen_grid3x3_asym`, v2.0 `n=5, 255s` vs v2.1 `n=10, 420s`)")
        lines.append("")
        lines.append("| Arm | v2.0 Veh/Ped Coll | v2.1 Veh/Ped Coll | v2.0 Veh Delay (s) | v2.1 Veh Delay (s) | v2.0 Ped Wait (s) | v2.1 Ped Wait (s) | v2.0 Veh Comp | v2.1 Veh Comp |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        s20_map = v20_phase2.get("summary_by_policy", {})
        s21_map = sd_21.get("summary_by_arm", {})
        for arm in sd_21.get("arms", ()):
            s21 = s21_map.get(arm)
            if not s21:
                continue
            s20 = s20_map.get(arm)
            if s20:
                v20_col = f"{s20['total_veh_collision_pairs']} / {s20['total_ped_collision_pairs']}"
                v20_vd = f"{s20['mean_delay_all_s']['mean']:.2f}"
                v20_pw = f"{s20['ped_mean_wait_s']['mean']:.2f}"
                v20_cp = f"{s20['completion_rate']['mean']:.3f}"
            else:
                v20_col = "N/A (not run)"
                v20_vd = "N/A"
                v20_pw = "N/A"
                v20_cp = "N/A"
            lines.append(
                f"| `{arm}` | {v20_col} | {s21['total_collision_pairs']} / {s21['total_ped_collision_pairs']} | "
                f"{v20_vd} | {s21['mean_delay_s']:.2f} | {v20_pw} | {s21['ped_mean_wait_s']:.2f} | "
                f"{v20_cp} | {s21['completion_rate']:.3f} |"
            )
        lines.append("")

    return lines


def _sum_curve_auto_brake_steps(container: Mapping[str, Any], arm: str) -> int:
    """Extract total `curve_auto_brake_steps` from either summary dict or episode list."""
    summ = container.get("summary_by_arm", {}).get(arm, {})
    if "total_curve_auto_brake_steps" in summ and summ["total_curve_auto_brake_steps"] is not None:
        return int(summ["total_curve_auto_brake_steps"])
    eps = container.get("episodes_by_arm", {}).get(arm, ())
    return int(sum(int(ep.get("curve_auto_brake_steps", 0)) for ep in eps))


def _render_v21_vs_v22_comparison_section(
    results: Mapping[str, Any],
    v21_results: Mapping[str, Any],
) -> list[str]:
    """Build explicit v2.1 vs v2.2 side-by-side comparison tables across Suites A, B, C, and D."""
    lines: list[str] = []
    lines.append("## v2.1 vs v2.2 Side-by-Side Comparison (Pure Emergent DBN — Zero Shields, Zero Fallbacks)")
    lines.append("")
    lines.append(
        "> [!NOTE]\n"
        "> All v2.1 metrics are loaded directly from `outputs/nextgen/eval_v21/v21_benchmark_results.json` "
        "(analytical safety shields & runtime pedestrian overwrites present; shared DBN cache bug in Suite B). "
        "All v2.2 metrics come from `v22_benchmark_results.json` with ALL analytical safety shields & runtime pedestrian overwrites DELETED, "
        "per-junction DBN cache parity, standalone **`neural_dbn_pure`** as primary headline, and pure-DBN **`neural_dbn_meu`** (`lambda_coll=2.0, gamma_dev=0.60`) as secondary."
    )
    lines.append("")

    # --- Suite A comparison ---
    sa_22 = results.get("suite_a", {}).get("scenarios", {})
    sa_21 = v21_results.get("suite_a", {}).get("scenarios", {})
    if sa_22 and sa_21:
        lines.append("### Suite A — Zero-Shot Unseen Grids (`neural_dbn_pure` Primary & `neural_dbn_meu` Secondary)")
        lines.append("")
        lines.append(
            "| Scenario / Arm | v2.1 Coll (0-col) | v2.2 Coll (0-col) | v2.1 Clr (m) | v2.2 Clr (m) | "
            "v2.1 Delay (s) | v2.2 Delay (s) | v2.1 Nonstop | v2.2 Nonstop | v2.1 Curve Auto-Brk | v2.2 Curve Auto-Brk (Δ%) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sc_id in ("unseen_grid3x3_asym", "unseen_grid3x3_asym_high_density", "unseen_grid4x4_city"):
            if sc_id not in sa_22 or sc_id not in sa_21:
                continue
            for arm in ("neural_dbn_pure", "neural_dbn_meu"):
                s21 = sa_21[sc_id]["summary_by_arm"].get(arm)
                s22 = sa_22[sc_id]["summary_by_arm"].get(arm)
                if not s21 or not s22:
                    continue
                cb21 = _sum_curve_auto_brake_steps(sa_21[sc_id], arm)
                cb22 = _sum_curve_auto_brake_steps(sa_22[sc_id], arm)
                cb_pct = 100.0 * (cb22 - cb21) / max(1, cb21)
                lines.append(
                    f"| `{sc_id}` / `{arm}` | "
                    f"{s21['total_collision_pairs']} ({s21['zero_collision_episodes']}/{s21['n_episodes']}) | "
                    f"{s22['total_collision_pairs']} ({s22['zero_collision_episodes']}/{s22['n_episodes']}) | "
                    f"{_fmt_clr(s21['min_obb_clearance_m'])} | {_fmt_clr(s22['min_obb_clearance_m'])} | "
                    f"{s21['mean_delay_s']:.2f} | {s22['mean_delay_s']:.2f} | "
                    f"{s21['nonstop_rate']:.3f} | {s22['nonstop_rate']:.3f} | "
                    f"{cb21:,} | {cb22:,} ({cb_pct:+.1f}%) |"
                )
        lines.append("")

    # --- Suite B comparison ---
    sb_22 = results.get("suite_b", {})
    sb_21 = v21_results.get("suite_b", {})
    if sb_22 and sb_21:
        lines.append("### Suite B — Zero-Shot DBN Calibration (`unseen_grid3x3_asym`, Per-Junction Cache Parity)")
        lines.append("")
        lines.append("| Regime / Metric | v2.1 `full` (shared cache) | v2.1 `empty_edges` | v2.2 `full` (per-junction) | v2.2 `empty_edges` | v2.2 vs v2.1 `full` Δ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for lbl, k21, k22 in (
            ("Behavioral (cars-only)", "behavioral_rollout_arms", "behavioral_rollout_arms"),
            ("On-Policy (v2.1 MEU vs v2.2 Pure)", "on_policy_meu_arms", "on_policy_pure_arms"),
        ):
            if k21 not in sb_21 or k22 not in sb_22:
                continue
            f21, e21 = sb_21[k21]["neural_dbn_full"], sb_21[k21]["neural_dbn_empty_edges"]
            f22, e22 = sb_22[k22]["neural_dbn_full"], sb_22[k22]["neural_dbn_empty_edges"]
            for m_lbl, mk in (
                ("Combined NLL", "combined_nll"),
                ("Time-Bin NLL", "time_bin_nll"),
                ("Action NLL", "action_nll"),
                ("Yield Brier", "yield_brier"),
                ("Yield ECE", "yield_ece"),
                ("Precedence Acc", "precedence_acc"),
            ):
                lines.append(
                    f"| {lbl} — {m_lbl} | {f21[mk]:.4f} | {e21[mk]:.4f} | "
                    f"{f22[mk]:.4f} | {e22[mk]:.4f} | {f22[mk] - f21[mk]:+.4f} |"
                )
        if "zero_shot_pedestrian_arms" in sb_22:
            fp = sb_22["zero_shot_pedestrian_arms"]["neural_dbn_full"]
            ep = sb_22["zero_shot_pedestrian_arms"]["neural_dbn_empty_edges"]
            lines.append(
                f"| Zero-Shot Pedestrians (v2.2 NEW) — Combined NLL | N/A | N/A | {fp['combined_nll']:.4f} | {ep['combined_nll']:.4f} | — |"
            )
            lines.append(
                f"| Zero-Shot Pedestrians (v2.2 NEW) — `ped_action_nll` / `ped_time_bin_nll` | N/A (overwritten) | N/A | "
                f"{fp['ped_action_nll']:.4f} / {fp['ped_time_bin_nll']:.4f} | {ep['ped_action_nll']:.4f} / {ep['ped_time_bin_nll']:.4f} | — |"
            )
            lines.append(
                f"| Zero-Shot Pedestrians (v2.2 NEW) — `omega_PED` (pos / neg) | N/A (overwritten) | N/A | "
                f"{fp['ped_edge_mean_omega_pos']:.3f} / {fp['ped_edge_mean_omega_neg']:.3f} | "
                f"{ep['ped_edge_mean_omega_pos']:.3f} / {ep['ped_edge_mean_omega_neg']:.3f} | — |"
            )
        lines.append("")

    # --- Suite C comparison ---
    sc_22 = results.get("suite_c", {}).get("benchmarks", {})
    sc_21 = v21_results.get("suite_c", {}).get("benchmarks", {})
    if sc_22 and sc_21:
        lines.append("### Suite C — Real-World Municipal Flows (v2.1 `neural_dbn_meu` vs v2.2 `neural_dbn_pure` & `neural_dbn_meu`)")
        lines.append("")
        lines.append(
            "| City | v2.1 MEU Coll (0-col) | v2.2 Pure Coll (0-col) | v2.2 MEU Coll (0-col) | "
            "v2.1 MEU Delay (s) | v2.2 Pure Delay (s) | v2.2 MEU Delay (s) | "
            "v2.1 MEU Curve Auto-Brk | v2.2 Pure Curve Auto-Brk | v2.2 MEU Curve Auto-Brk |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        tot_cb21 = tot_cb22_p = tot_cb22_m = 0
        for bid in REALWORLD_BENCHMARK_IDS:
            if bid not in sc_22 or bid not in sc_21:
                continue
            s21_m = sc_21[bid]["summary_by_arm"]["neural_dbn_meu"]
            s22_p = sc_22[bid]["summary_by_arm"]["neural_dbn_pure"]
            s22_m = sc_22[bid]["summary_by_arm"]["neural_dbn_meu"]
            cb21 = _sum_curve_auto_brake_steps(sc_21[bid], "neural_dbn_meu")
            cb22_p = _sum_curve_auto_brake_steps(sc_22[bid], "neural_dbn_pure")
            cb22_m = _sum_curve_auto_brake_steps(sc_22[bid], "neural_dbn_meu")
            tot_cb21 += cb21
            tot_cb22_p += cb22_p
            tot_cb22_m += cb22_m
            lines.append(
                f"| `{bid}` | {s21_m['total_collision_pairs']} ({s21_m['zero_collision_episodes']}/5) | "
                f"{s22_p['total_collision_pairs']} ({s22_p['zero_collision_episodes']}/5) | "
                f"{s22_m['total_collision_pairs']} ({s22_m['zero_collision_episodes']}/5) | "
                f"{s21_m['mean_delay_s']:.2f} | {s22_p['mean_delay_s']:.2f} | {s22_m['mean_delay_s']:.2f} | "
                f"{cb21:,} | {cb22_p:,} | {cb22_m:,} |"
            )
        p21_m = v21_results.get("suite_c", {}).get("pooled_all_20_windows", {}).get("summary_by_arm", {}).get("neural_dbn_meu")
        p22 = results.get("suite_c", {}).get("pooled_all_20_windows", {}).get("summary_by_arm", {})
        if p21_m and "neural_dbn_pure" in p22 and "neural_dbn_meu" in p22:
            p22_p, p22_m = p22["neural_dbn_pure"], p22["neural_dbn_meu"]
            lines.append(
                f"| **Pooled (`n=20`)** | **{p21_m['total_collision_pairs']} ({p21_m['zero_collision_episodes']}/20)** | "
                f"**{p22_p['total_collision_pairs']} ({p22_p['zero_collision_episodes']}/20)** | "
                f"**{p22_m['total_collision_pairs']} ({p22_m['zero_collision_episodes']}/20)** | "
                f"**{p21_m['mean_delay_s']:.2f}** | **{p22_p['mean_delay_s']:.2f}** | **{p22_m['mean_delay_s']:.2f}** | "
                f"**{tot_cb21:,}** | **{tot_cb22_p:,}** | **{tot_cb22_m:,}** |"
            )
        lines.append("")

    # --- Suite D comparison ---
    sd_22 = results.get("suite_d", {})
    sd_21 = v21_results.get("suite_d", {})
    if sd_22 and sd_21 and sd_22.get("summary_by_arm") and sd_21.get("summary_by_arm"):
        lines.append("### Suite D — Zero-Shot Crosswalk Pedestrians (`unseen_grid3x3_asym_pedestrians`, `n=10`, `max_time=420s`)")
        lines.append("")
        lines.append(
            "| Arm | v2.1 Veh/Ped Coll | v2.2 Veh/Ped Coll | v2.1 Veh Delay (s) | v2.2 Veh Delay (s) | "
            "v2.1 Ped Wait (s) | v2.2 Ped Wait (s) | v2.1 Curve Auto-Brk | v2.2 Curve Auto-Brk |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in sd_22.get("arms", ()):
            s22 = sd_22["summary_by_arm"][arm]
            cb22 = _sum_curve_auto_brake_steps(sd_22, arm)
            s21 = sd_21["summary_by_arm"].get(arm)
            if s21:
                cb21 = _sum_curve_auto_brake_steps(sd_21, arm)
                c21_s = f"{s21['total_collision_pairs']} / {s21['total_ped_collision_pairs']}"
                vd21_s = f"{s21['mean_delay_s']:.2f}"
                pw21_s = f"{s21['ped_mean_wait_s']:.2f}"
                cb21_s = f"{cb21:,}"
            else:
                c21_s = "N/A (new in v2.2)"
                vd21_s = pw21_s = cb21_s = "N/A"
            lines.append(
                f"| `{arm}` | {c21_s} | {s22['total_collision_pairs']} / {s22['total_ped_collision_pairs']} | "
                f"{vd21_s} | {s22['mean_delay_s']:.2f} | {pw21_s} | {s22['ped_mean_wait_s']:.2f} | "
                f"{cb21_s} | {cb22:,} |"
            )
        lines.append("")

    return lines


def render_markdown_report(
    results: Mapping[str, Any],
    *,
    json_sha256: str = "",
    v20_results: Mapping[str, Any] | None = None,
    v20_phase2_results: Mapping[str, Any] | None = None,
    v21_results: Mapping[str, Any] | None = None,
) -> str:
    """Render complete, honest human-readable Markdown report directly from benchmark JSON."""
    lines: list[str] = []
    models = results["models"]
    bver = str(results.get("benchmark_version", ""))
    is_v22 = bver.startswith("v22")
    is_v21 = bver.startswith("v21")
    primary_arm = str(results.get("primary_arm", "neural_dbn_pure" if is_v22 else "neural_dbn_meu"))
    primary_stats_key = f"paired_stats_vs_{primary_arm}"

    if is_v22:
        title = "# V2.2 Pure Emergent DBN Zero-Shot Unseen City Grid, Pedestrians, & Real-World Municipal Evaluation Report"
    elif is_v21:
        title = "# V2.1 Zero-Shot Unseen City Grid, Pedestrians, & Real-World Municipal Evaluation Report"
    else:
        title = "# Stage 5 Zero-Shot Unseen City Grid & Real-World Municipal Evaluation Report"
    lines.append(title)
    lines.append("")
    lines.append("## Provenance & Protocol Integrity")
    dbn_lbl = "V2.2 Frozen DBN Checkpoint" if is_v22 else ("V2.1 Frozen DBN Checkpoint" if is_v21 else "Stage 3 Frozen DBN Checkpoint")
    pol_lbl = "V2.2 Frozen Policy Checkpoint" if is_v22 else ("V2.1 Frozen Policy Checkpoint" if is_v21 else "Stage 4 Frozen Policy Checkpoint")
    lines.append(f"- **{dbn_lbl}**: `{models['dbn_checkpoint_path']}` (`{models['dbn_num_parameters']:,}` params, SHA-256 `{models['dbn_checkpoint_sha256']}`)")
    lines.append(f"- **{pol_lbl}**: `{models['policy_checkpoint_path']}` (`{models['policy_num_parameters']:,}` params, SHA-256 `{models['policy_checkpoint_sha256']}`)")
    if is_v22:
        lines.append("- **Headline Policy Hierarchy**: Primary = standalone **`neural_dbn_pure`** (zero MEU shield, zero runtime pedestrian overwrites, zero analytical safety barriers); Secondary = pure-DBN **`neural_dbn_meu`** (exact CS 238 MEU strictly over learned DBN posteriors).")
    lines.append(
        f"- **MEU Config**: `lambda_coll={models['meu_config']['lambda_coll']}`, "
        f"`gamma_dev={models['meu_config']['gamma_dev']}`, "
        f"`effort_weight={models['meu_config']['effort_weight']}`, "
        f"`j_max={models['meu_config']['j_max_mps3']} m/s^3`"
    )
    if json_sha256:
        lines.append(f"- **Benchmark JSON SHA-256**: `{json_sha256}`")
    lines.append(f"- **Split Isolation (`I-R2`)**: `splits_disjoint_verified={results['splits_disjoint_verified']}` (strictly zero-shot on `ZERO_SHOT_TEST` topologies & seeds; zero retraining)")
    if results.get("execution_config", {}).get("unified_max_time_s") is not None:
        lines.append(f"- **Unified Episode Horizon**: `max_time_s={results['execution_config']['unified_max_time_s']:.1f} s` across closed-loop Suites A, C, and D (zero seed drops, zero cherry-picking).")
    lines.append(f"- **Paired Statistics**: Exact two-sided Wilcoxon signed-rank test, seeded paired bootstrap 95% CIs (`n_boot={results['execution_config']['n_boot']}`, `seed=42`), exact Holm-Bonferroni step-down family-wise error correction, and Cliff's delta.")
    lines.append(f"- **Total Wall Time**: `{results.get('total_wall_time_s', 0.0):.1f} s` (`max_workers={results['execution_config']['max_workers']}`, `1` thread/worker).")
    lines.append("")

    # Explicit side-by-side comparison near top for immediate audit visibility
    if is_v22 and v21_results is not None:
        lines.extend(_render_v21_vs_v22_comparison_section(results, v21_results))
    elif is_v21 and (v20_results is not None or v20_phase2_results is not None):
        lines.extend(_render_v20_vs_v21_comparison_section(results, v20_results, v20_phase2_results))

    def _append_paired_table(
        heading: str,
        ref_arm_name: str,
        arms_order: Sequence[str],
        paired_block: Mapping[str, Any],
    ) -> None:
        p_delay = paired_block["mean_delay_all_s"]
        p_col = paired_block["collision_pairs"]
        lines.append(heading)
        lines.append("")
        lines.append(f"| Comparator vs `{ref_arm_name}` | Delay Δ Mean (s) | Delay 95% Boot CI (s) | Delay Rel % | Delay p_raw | Delay p_Holm | Cliff's δ (Delay) | Coll Δ Mean | Coll p_Holm |")
        lines.append("|---|---:|---|---:|---:|---:|---|---:|---:|")
        for arm in arms_order:
            if arm == ref_arm_name or arm not in p_delay:
                continue
            pd = p_delay[arm]
            pc = p_col[arm]
            rel_s = f"{pd['rel_change_pct']:+.1f}%" if pd["rel_change_pct"] is not None else "N/A"
            ci_s = f"[{pd['ci95_mean_delta'][0]:+.2f}, {pd['ci95_mean_delta'][1]:+.2f}]"
            lines.append(
                f"| `{arm}` | {pd['mean_delta']:+.2f} | {ci_s} | {rel_s} | "
                f"{_fmt_p(pd['p_value_raw'])} | {_fmt_p(pd['p_value_holm'])} | "
                f"{pd['cliffs_delta']:+.3f} ({pd['cliffs_magnitude']}) | "
                f"{pc['mean_delta']:+.2f} | {_fmt_p(pc['p_value_holm'])} |"
            )
        lines.append("")

    # --- SUITE A ---
    suite_a = results.get("suite_a", {})
    if suite_a and suite_a.get("scenarios"):
        lines.append("## Suite A — Zero-Shot Unseen Multi-Intersection City Grids (`ZERO_SHOT_TEST`)")
        lines.append("")
        for sc_id, sc in suite_a["scenarios"].items():
            lines.append(f"### {sc_id} — {sc['description']}")
            lines.append(
                f"- Topology: `{sc['rows']}x{sc['cols']}` (`{sc['num_junctions']}` intersections), "
                f"blocks `{sc['block_lengths_x']}` m x `{sc['block_lengths_y']}` m, "
                f"fringe `{sc['fringe_length_m']}` m (from `nextgen/data/splits.py`), "
                f"seeds `{sc['seeds'][0]}..{sc['seeds'][-1]}` (`n={len(sc['seeds'])}`), "
                f"duration `{sc['duration_s']} s`, `max_time_s={sc['max_time_s']} s`, rate `{sc['arrival_rate_veh_per_s']} veh/s`, "
                f"`cohort_parity_verified={sc['cohort_parity_verified']}`."
            )
            lines.append("")
            lines.append("| Arm | Mode | Coll Pairs (0-col eps) | Min OBB Clr (m) | Mean Delay (s) | Med Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Curve Auto-Brk | Upst Mod (m) | Max Kin Viol |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            arm_modes = sc.get("arm_modes", {})
            for arm in sc["arms"]:
                s = sc["summary_by_arm"][arm]
                mode_lbl = arm_modes.get(arm, {}).get("coordinator_mode", "—")
                cb = _sum_curve_auto_brake_steps(sc, arm)
                lines.append(
                    f"| `{arm}` | `{mode_lbl}` | {s['total_collision_pairs']} ({s['zero_collision_episodes']}/{s['n_episodes']}) | "
                    f"{_fmt_clr(s['min_obb_clearance_m'])} | {s['mean_delay_s']:.2f} | {s['median_delay_s']:.2f} | "
                    f"{s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | {s['completion_rate']:.3f} | "
                    f"{s['throughput_veh_per_hr']:.1f} | {cb:,} | {s['mean_upstream_mod_dist_m']:.1f} | "
                    f"{s['max_kinematic_violation']:.2e} |"
                )
            lines.append("")

            # Honest collision root-cause diagnostics for pure/meu whenever collisions occur in Suite A
            rc_map = sc.get("collision_root_cause_by_arm", {})
            for dbn_arm in ("neural_dbn_pure", "neural_dbn_meu"):
                rc = rc_map.get(dbn_arm)
                if rc and rc.get("total_colliding_pairs", 0) > 0:
                    lines.append(
                        f"- **Honest Suite A Collision Breakdown (`{dbn_arm}`, {rc['total_colliding_pairs']} pairs)**: "
                        f"`in_junction={rc['in_junction_pairs']}`, `out_of_junction={rc['out_of_junction_pairs']}`, "
                        f"categories=`{rc['category_counts']}`, top junctions=`{rc['top_colliding_junctions']}`."
                    )
            if any(rc_map.get(a, {}).get("total_colliding_pairs", 0) > 0 for a in ("neural_dbn_pure", "neural_dbn_meu")):
                lines.append("")

            _append_paired_table(
                f"#### Paired Statistics (`{primary_arm}` minus comparator, `n={len(sc['seeds'])}`, Holm-Bonferroni adjusted)",
                primary_arm,
                sc["arms"],
                sc[primary_stats_key],
            )
            if is_v22 and "paired_stats_vs_neural_dbn_meu" in sc:
                _append_paired_table(
                    f"#### Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n={len(sc['seeds'])}`, incl. `ablation_uniform_cpd_meu` causal check)",
                    "neural_dbn_meu",
                    sc["arms"],
                    sc["paired_stats_vs_neural_dbn_meu"],
                )

        # Pooled Suite A blocks
        for pooled_key, pooled_title, arms_order in (
            (
                next((k for k in suite_a.keys() if k.startswith("pooled_primary_") and "_arms" in k), None),
                "Suite A Pooled Primary Cohort (`unseen_grid3x3_asym` + `unseen_grid4x4_city`)",
                V22_SUITE_A_10_ARMS if is_v22 else ALL_9_ARMS,
            ),
            (
                next((k for k in suite_a.keys() if k.startswith("pooled_all_") and k.endswith("_all_10_arms")), None),
                "Suite A Pooled Full Cohort (All 3 Scenarios, All 10 Arms)",
                V22_SUITE_A_10_ARMS,
            ),
            (
                next((k for k in suite_a.keys() if k.startswith("pooled_all_") and k.endswith("_main_6_arms")), None),
                "Suite A Pooled Full Cohort (All 3 Scenarios, 6 Main Arms)",
                V22_MAIN_6_ARMS if is_v22 else MAIN_6_ARMS,
            ),
        ):
            if not pooled_key or pooled_key not in suite_a:
                continue
            if pooled_key.endswith("_main_6_arms") and not (is_v21 or is_v22):
                continue
            pblk = suite_a[pooled_key]
            _append_paired_table(
                f"### {pooled_title} (`n={pblk['n_episodes']}` episodes, `{primary_arm}` reference)",
                primary_arm,
                arms_order,
                pblk[primary_stats_key],
            )
            if is_v22 and "paired_stats_vs_neural_dbn_meu" in pblk:
                _append_paired_table(
                    f"#### {pooled_title} (`n={pblk['n_episodes']}` episodes, secondary `neural_dbn_meu` reference)",
                    "neural_dbn_meu",
                    arms_order,
                    pblk["paired_stats_vs_neural_dbn_meu"],
                )

    # Pre-registered traces
    traces = results.get("traces", {})
    if traces:
        lines.append("### Pre-Registered Raw Unscripted Traces (Zero Cherry-Picking, Cryptographically Bound)")
        lines.append("")
        lines.append("| Trace Key | Scenario / Seed | Frames | Veh Coll | Ped Coll | Min Clr (m) | Delay (s) | Nonstop | Curve Auto-Brk | `trace_sha256` (prefix) | DBN Snapshots | File |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        ordered_trace_keys = sorted(traces.keys()) if is_v22 else (
            list(PREREGISTERED_TRACE_ARMS) + [k for k in sorted(traces.keys()) if k not in PREREGISTERED_TRACE_ARMS]
        )
        for tk in ordered_trace_keys:
            if tk not in traces:
                continue
            t = traces[tk]
            loc = (
                f"`{t['benchmark_id']}:W{t['window_index']}`"
                if "benchmark_id" in t
                else f"`{t['scenario_id']}:seed={t['seed']}`"
            )
            p_col_s = str(t["ped_collision_pairs"]) if "ped_collision_pairs" in t else "—"
            clr_s = _fmt_clr(t.get("min_obb_clearance_m"))
            cb_s = f"{int(t.get('curve_auto_brake_steps', 0)):,}"
            snap_s = (
                f"`{t['dbn_snapshots_file_name']}` (`{t['dbn_snapshots_sha256'][:10]}...`)"
                if "dbn_snapshots_file_name" in t
                else "—"
            )
            lines.append(
                f"| `{tk}` | {loc} | {t['n_frames']} | {t['collision_pairs']} | {p_col_s} | "
                f"{clr_s} | {t['mean_delay_all_s']:.2f} | {t['nonstop_rate']:.3f} | {cb_s} | "
                f"`{t['trace_sha256'][:16]}...` | {snap_s} | `{t['rel_path'] if 'rel_path' in t else t['file_name']}` |"
            )
        lines.append("")

    # --- SUITE B ---
    suite_b = results.get("suite_b", {})
    if suite_b:
        lines.append("## Suite B — Zero-Shot DBN Probabilistic Calibration Transfer Check (`I-D3`, Per-Junction Cache Parity)")
        lines.append(
            f"- Evaluated frozen `NeuralDBNUpdater` (zero retraining, `per_junction_cache={suite_b.get('per_junction_cache', True)}`) "
            f"on unseen `{suite_b['topology_name']}` (9 intersections), seeds `{suite_b['seeds']}`, "
            f"`duration_s={suite_b['duration_s']} s`, `rate={suite_b['arrival_rate_veh_per_s']} veh/s`."
        )
        lines.append("")
        b_sections: list[tuple[str, str, str, str | None]] = [
            (
                "Regime (a): Behavioral Rollout Protocol (`gap_weave`, `cautious_yield`, `noisy_modulate`, cars-only)",
                "behavioral_rollout_arms",
                "behavioral_id3_gates",
                None,
            ),
        ]
        if "on_policy_pure_arms" in suite_b:
            b_sections.append(
                (
                    "Regime (b): On-Policy Standalone `neural_dbn_pure` Trajectories (Primary v2.2 Headline)",
                    "on_policy_pure_arms",
                    "on_policy_id3_gates",
                    None,
                )
            )
        elif "on_policy_meu_arms" in suite_b:
            b_sections.append(
                (
                    "Regime (b): On-Policy Deployed `neural_dbn_meu` Trajectories",
                    "on_policy_meu_arms",
                    "on_policy_id3_gates",
                    None,
                )
            )
        if "zero_shot_pedestrian_arms" in suite_b:
            b_sections.append(
                (
                    "Regime (c): Zero-Shot Pedestrian Rollouts (`unseen_grid3x3_asym_pedestrians`, Learned Ped Roots — ZERO Overwrites)",
                    "zero_shot_pedestrian_arms",
                    "zero_shot_pedestrian_id3_gates",
                    "zero_shot_pedestrian_root_gates",
                )
            )

        for title_b, key_arms, key_gates, key_ped_gates in b_sections:
            lines.append(f"### {title_b}")
            lines.append("")
            is_ped_sec = key_ped_gates is not None
            if is_ped_sec:
                lines.append("| Arm | Comb NLL | Act NLL | Time NLL | Yield NLL | Brier | ECE | Prec Acc | Ped Act NLL | Ped Time NLL | Ped Edge BCE | `omega_PED` (+ / -) | Step (ms) |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
                for arm_name, m in suite_b[key_arms].items():
                    lines.append(
                        f"| `{arm_name}` | {m['combined_nll']:.4f} | {m['action_nll']:.4f} | {m['time_bin_nll']:.4f} | "
                        f"{m['yield_nll']:.4f} | {m['yield_brier']:.4f} | {m['yield_ece']:.4f} | {m['precedence_acc']:.4f} | "
                        f"{m['ped_action_nll']:.4f} | {m['ped_time_bin_nll']:.4f} | {m['ped_edge_bce']:.4f} | "
                        f"{m['ped_edge_mean_omega_pos']:.3f} / {m['ped_edge_mean_omega_neg']:.3f} | {m['mean_step_ms']:.3f} |"
                    )
            else:
                lines.append("| Arm | Combined NLL | Action NLL | Action Acc | Time-Bin NLL | Time Acc | Yield NLL | Yield Brier | Yield ECE | Precedence Acc | Step (ms) |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
                for arm_name, m in suite_b[key_arms].items():
                    lines.append(
                        f"| `{arm_name}` | {m['combined_nll']:.4f} | {m['action_nll']:.4f} | {m['action_acc']:.4f} | "
                        f"{m['time_bin_nll']:.4f} | {m['time_bin_acc']:.4f} | {m['yield_nll']:.4f} | "
                        f"{m['yield_brier']:.4f} | {m['yield_ece']:.4f} | {m['precedence_acc']:.4f} | "
                        f"{m['mean_step_ms']:.3f} |"
                    )
            gates_str = ", ".join(f"`{k}={v}`" for k, v in suite_b[key_gates].items())
            lines.append(f"- Gate I-D3 checks: {gates_str}")
            if key_ped_gates and key_ped_gates in suite_b:
                pg_str = ", ".join(f"`{k}={v}`" for k, v in suite_b[key_ped_gates].items())
                lines.append(f"- Learned Pedestrian Root checks: {pg_str}")
            lines.append("")

    # --- SUITE D (Phase 2 Pedestrians) ---
    suite_d = results.get("suite_d", {})
    if suite_d and suite_d.get("summary_by_arm"):
        lines.append("## Suite D — Zero-Shot Phase 2 Crosswalk Pedestrians (`ZERO_SHOT_TEST`)")
        lines.append("")
        lines.append(
            f"- Scenario: `{suite_d['scenario_id']}` on `{suite_d['topology_name']}` (`{suite_d['rows']}x{suite_d['cols']}`, "
            f"`{suite_d['num_junctions']}` intersections), seeds `{suite_d['seeds'][0]}..{suite_d['seeds'][-1]}` "
            f"(`n={len(suite_d['seeds'])}`), `duration_s={suite_d['duration_s']} s`, `veh_rate={suite_d['arrival_rate_veh_per_s']}/s`, "
            f"`ped_rate={suite_d['ped_rate_per_junction_s']}/j/s`, `max_time_s={suite_d['max_time_s']} s`, "
            f"`cohort_parity_verified={suite_d['cohort_parity_verified']}`, `ped_cohort_parity_verified={suite_d['ped_cohort_parity_verified']}`."
        )
        arts_d = suite_d.get("artifacts", {})
        if arts_d:
            lines.append(
                f"- Artifacts: `{arts_d.get('phase2_json_path', '')}` (SHA-256 `{arts_d.get('phase2_json_sha256', '')[:16]}...`), "
                f"`{arts_d.get('fig4_path', '')}` (SHA-256 `{arts_d.get('fig4_sha256', '')[:16]}...`)."
            )
        lines.append("")
        lines.append("| Arm | Mode | Veh Coll | Ped Coll | 0-Col Eps | Min Veh Clr (m) | Min Ped Clr (m) | Veh Delay (s) | Veh P95 (s) | Nonstop | Veh Comp | Ped Wait (s) | Ped P95 (s) | Ped Comp | Curve Auto-Brk |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        arm_modes_d = suite_d.get("arm_modes", {})
        for arm in suite_d["arms"]:
            s = suite_d["summary_by_arm"][arm]
            mode_lbl = arm_modes_d.get(arm, {}).get("coordinator_mode", "—")
            cb = _sum_curve_auto_brake_steps(suite_d, arm)
            lines.append(
                f"| `{arm}` | `{mode_lbl}` | {s['total_collision_pairs']} | {s['total_ped_collision_pairs']} | "
                f"{s['zero_any_collision_episodes']}/{s['n_episodes']} | "
                f"{_fmt_clr(s['min_obb_clearance_m'])} | {_fmt_clr(s['min_ped_clearance_m'])} | "
                f"{s['mean_delay_s']:.2f} | {s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | "
                f"{s['completion_rate']:.3f} | {s['ped_mean_wait_s']:.2f} | {s['ped_p95_wait_s']:.2f} | "
                f"{s['ped_completion_rate']:.3f} | {cb:,} |"
            )
        lines.append("")

        def _append_suite_d_paired(ref_arm_d: str, heading_d: str) -> None:
            pblk_d = suite_d.get(f"paired_stats_vs_{ref_arm_d}")
            if not pblk_d:
                return
            p_vd = pblk_d["mean_delay_all_s"]
            p_pw = pblk_d["ped_mean_wait_s"]
            p_vc = pblk_d["collision_pairs"]
            p_pc = pblk_d["ped_collision_pairs"]
            lines.append(heading_d)
            lines.append("")
            lines.append(f"| Comparator vs `{ref_arm_d}` | Veh Delay Δ (s) [95% CI] | Veh Rel % | Veh p_Holm | Ped Wait Δ (s) [95% CI] | Ped Rel % | Ped p_Holm | Veh Coll Δ (p_Holm) | Ped Coll Δ (p_Holm) |")
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
            for arm in suite_d["arms"]:
                if arm == ref_arm_d or arm not in p_vd:
                    continue
                vd, pw, vc, pc = p_vd[arm], p_pw[arm], p_vc[arm], p_pc[arm]
                v_rel = f"{vd['rel_change_pct']:+.1f}%" if vd["rel_change_pct"] is not None else "N/A"
                p_rel = f"{pw['rel_change_pct']:+.1f}%" if pw["rel_change_pct"] is not None else "N/A"
                v_ci = f"{vd['mean_delta']:+.2f} [{vd['ci95_mean_delta'][0]:+.2f}, {vd['ci95_mean_delta'][1]:+.2f}]"
                p_ci = f"{pw['mean_delta']:+.2f} [{pw['ci95_mean_delta'][0]:+.2f}, {pw['ci95_mean_delta'][1]:+.2f}]"
                lines.append(
                    f"| `{arm}` | {v_ci} | {v_rel} | {_fmt_p(vd['p_value_holm'])} | "
                    f"{p_ci} | {p_rel} | {_fmt_p(pw['p_value_holm'])} | "
                    f"{vc['mean_delta']:+.2f} ({_fmt_p(vc['p_value_holm'])}) | "
                    f"{pc['mean_delta']:+.2f} ({_fmt_p(pc['p_value_holm'])}) |"
                )
            lines.append("")

        _append_suite_d_paired(
            primary_arm,
            f"### Suite D Paired Statistics (`{primary_arm}` minus comparator, `n={len(suite_d['seeds'])}`, Holm-Bonferroni adjusted)",
        )
        if is_v22:
            _append_suite_d_paired(
                "neural_dbn_meu",
                f"#### Suite D Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n={len(suite_d['seeds'])}`, incl. `ablation_uniform_cpd_meu`)",
            )

    # --- SUITE C ---
    suite_c = results.get("suite_c", {})
    if suite_c and suite_c.get("benchmarks"):
        c_arms = tuple(suite_c.get("arms", V22_REALWORLD_5_ARMS if is_v22 else REALWORLD_4_ARMS))
        lines.append("## Suite C — Real-World Municipal Flows & Human Driver Comparison (`I-R3`, Disjoint Windows `W0..W4`)")
        lines.append("")
        if is_v22:
            domain_note = (
                "Both `neural_dbn_pure` and pure-DBN `neural_dbn_meu` were trained exclusively on procedural synthetic grids "
                "(`1x1`, `2x2`, `2x3`, 2-lane arterial, short-block `2x2`) with ZERO analytical safety shields and ZERO municipal fine-tuning."
            )
        elif is_v21:
            domain_note = (
                "`neural_dbn_meu` was trained exclusively on procedural synthetic grids (`1x1`, `2x2`, `2x3`, 2-lane arterial, short-block `2x2`) "
                "and transferred strictly zero-shot with ZERO municipal fine-tuning."
            )
        else:
            domain_note = (
                "`neural_dbn_meu` was trained exclusively on clean single-lane procedural grids (`1x1`, `2x2`, `2x3`) "
                "and transferred strictly zero-shot with ZERO municipal fine-tuning."
            )
        lines.append(
            f"> [!IMPORTANT]\n"
            f"> **Honest Domain-Gap Reporting**: {domain_note} All collisions, clearances, `curve_auto_brake_steps`, and structural failure modes on real-world multi-lane / irregular OSM SUMO networks are reported in full below without filtering or cherry-picking."
        )
        lines.append("")

        for bid in REALWORLD_BENCHMARK_IDS:
            if bid not in suite_c["benchmarks"]:
                continue
            c = suite_c["benchmarks"][bid]
            city_arms = tuple(c.get("arms", c_arms))
            prov = c["provenance"]
            gp = c["network_geometry_profile"]
            lines.append(f"### {bid} — {prov['display_name']}")
            lines.append(f"- **Provenance**: {prov['provenance_summary']}")
            lines.append(f"- **Citation**: {prov['citation']} (*License*: {prov['license_name']})")
            lines.append(
                f"- **Geometry Profile**: `{gp['n_intersections']}` intersections (`{gp['n_signalized_intersections']}` signalized, "
                f"`{gp['n_unsignalized_intersections']}` unsignalized), `{gp['n_non_intersection_conflict_nodes']}` non-intersection merge/split conflict nodes, "
                f"`{gp['n_lanes']}` lanes across `{gp['n_edges']}` edges (`{gp['n_multilane_edges']}` multi-lane edges, max `{gp['max_lanes_per_edge']}` lanes/edge), "
                f"`{gp['n_short_stub_lanes_lt_15m']}` short interior stub lanes `<15 m` (min `{gp['min_interior_lane_len_m']} m`)."
            )
            ref_tot_veh = c["summary_by_arm"][city_arms[0]]["total_vehicles"]
            lines.append(
                f"- **Disjoint Windows (`I-R3`)**: `5` non-overlapping windows (`windows_disjoint_verified={c['windows_disjoint_verified']}`, "
                f"`cohort_parity_verified={c['cohort_parity_verified']}`), total vehicles = `{ref_tot_veh}`."
            )
            lines.append("")
            lines.append("| Arm | Coll Pairs (0-col win) | Min OBB Clr (m) | Mean Delay (s) | Med Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Curve Auto-Brk | Max Kin Viol |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm in city_arms:
                s = c["summary_by_arm"][arm]
                cb = _sum_curve_auto_brake_steps(c, arm)
                lines.append(
                    f"| `{arm}` | {s['total_collision_pairs']} ({s['zero_collision_episodes']}/{s['n_episodes']}) | "
                    f"{_fmt_clr(s['min_obb_clearance_m'])} | {s['mean_delay_s']:.2f} | {s['median_delay_s']:.2f} | "
                    f"{s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | {s['completion_rate']:.3f} | "
                    f"{s['throughput_veh_per_hr']:.1f} | {cb:,} | {s['max_kinematic_violation']:.2e} |"
                )
            lines.append("")

            # Honest root-cause breakdown for EVERY colliding arm (both pure & meu explicitly)
            for arm in city_arms:
                rc = c["collision_root_cause_by_arm"][arm]
                if rc["total_colliding_pairs"] > 0:
                    lines.append(
                        f"- **Honest Collision Root-Cause Breakdown (`{arm}`, {rc['total_colliding_pairs']} pairs across W0..W4)**: "
                        f"`in_junction={rc['in_junction_pairs']}`, `out_of_junction={rc['out_of_junction_pairs']}`; "
                        f"categories=`{rc['category_counts']}`; top junctions=`{rc['top_colliding_junctions']}`."
                    )
            lines.append("")

            ref_c = primary_arm if primary_arm in city_arms else "neural_dbn_meu"
            _append_paired_table(
                f"#### Paired Statistics (`{ref_c}` minus comparator, `n=5` windows, Holm-Bonferroni adjusted)",
                ref_c,
                city_arms,
                c[f"paired_stats_vs_{ref_c}"],
            )
            if is_v22 and "paired_stats_vs_neural_dbn_meu" in c:
                _append_paired_table(
                    "#### Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n=5` windows)",
                    "neural_dbn_meu",
                    city_arms,
                    c["paired_stats_vs_neural_dbn_meu"],
                )

        pooled20 = suite_c.get("pooled_all_20_windows")
        if pooled20:
            p20_arms = tuple(pooled20.get("arms", c_arms))
            lines.append("### Suite C Pooled All 20 Disjoint Municipal Windows (4 Cities x 5 Windows)")
            lines.append("")
            lines.append("| Arm | Coll Pairs (0-col win) | Min OBB Clr (m) | Mean Delay (s) | Med Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Curve Auto-Brk | Max Kin Viol |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm in p20_arms:
                s = pooled20["summary_by_arm"][arm]
                cb = s.get("total_curve_auto_brake_steps", 0)
                lines.append(
                    f"| `{arm}` | {s['total_collision_pairs']} ({s['zero_collision_episodes']}/{s['n_episodes']}) | "
                    f"{_fmt_clr(s['min_obb_clearance_m'])} | {s['mean_delay_s']:.2f} | {s['median_delay_s']:.2f} | "
                    f"{s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | {s['completion_rate']:.3f} | "
                    f"{s['throughput_veh_per_hr']:.1f} | {int(cb):,} | {s['max_kinematic_violation']:.2e} |"
                )
            lines.append("")
            ref_p20 = primary_arm if f"paired_stats_vs_{primary_arm}" in pooled20 else "neural_dbn_meu"
            _append_paired_table(
                f"#### Pooled Paired Statistics (`{ref_p20}` minus comparator, `n=20`, Holm-Bonferroni adjusted)",
                ref_p20,
                p20_arms,
                pooled20[f"paired_stats_vs_{ref_p20}"],
            )
            if is_v22 and "paired_stats_vs_neural_dbn_meu" in pooled20:
                _append_paired_table(
                    "#### Pooled Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n=20`)",
                    "neural_dbn_meu",
                    p20_arms,
                    pooled20["paired_stats_vs_neural_dbn_meu"],
                )

        # 100% Data-driven honest synthesis across Suites A, D, and C (zero hardcoded numbers!)
        suite_a_scenarios = results.get("suite_a", {}).get("scenarios", {})
        lines.append("### Honest Synthesis of Zero-Shot Results, Caveats, & Remaining Failure Modes")
        lines.append("")
        for dbn_arm in (("neural_dbn_pure", "neural_dbn_meu") if is_v22 else ("neural_dbn_meu",)):
            sa_veh = sum(
                int(sc["summary_by_arm"][dbn_arm]["total_vehicles"])
                for sc in suite_a_scenarios.values()
                if dbn_arm in sc.get("summary_by_arm", {})
            )
            sa_zero = sum(
                int(sc["summary_by_arm"][dbn_arm]["zero_collision_episodes"])
                for sc in suite_a_scenarios.values()
                if dbn_arm in sc.get("summary_by_arm", {})
            )
            sa_neps = sum(
                int(sc["summary_by_arm"][dbn_arm]["n_episodes"])
                for sc in suite_a_scenarios.values()
                if dbn_arm in sc.get("summary_by_arm", {})
            )
            sa_col = sum(
                int(sc["summary_by_arm"][dbn_arm]["total_collision_pairs"])
                for sc in suite_a_scenarios.values()
                if dbn_arm in sc.get("summary_by_arm", {})
            )
            sa_cb = sum(
                _sum_curve_auto_brake_steps(sc, dbn_arm)
                for sc in suite_a_scenarios.values()
                if dbn_arm in sc.get("summary_by_arm", {})
            )
            if sa_neps > 0:
                lines.append(
                    f"- **Suite A (`{dbn_arm}`)**: **{sa_zero}/{sa_neps} zero-collision episodes** (`{sa_col}` colliding pairs "
                    f"across `{sa_veh:,}` vehicles, `curve_auto_brake_steps={sa_cb:,}`)."
                )
        if suite_d and suite_d.get("summary_by_arm"):
            for dbn_arm in (("neural_dbn_pure", "neural_dbn_meu") if is_v22 else ("neural_dbn_meu",)):
                if dbn_arm in suite_d["summary_by_arm"]:
                    sd_m = suite_d["summary_by_arm"][dbn_arm]
                    lines.append(
                        f"- **Suite D Pedestrians (`{dbn_arm}`)**: `{sd_m['total_collision_pairs']}` veh / "
                        f"`{sd_m['total_ped_collision_pairs']}` ped colliding pairs "
                        f"(`{sd_m['zero_any_collision_episodes']}/{sd_m['n_episodes']}` 0-collision episodes, "
                        f"min veh/ped clr `{_fmt_clr(sd_m['min_obb_clearance_m'])} / {_fmt_clr(sd_m['min_ped_clearance_m'])} m`, "
                        f"veh delay `{sd_m['mean_delay_s']:.2f} s`, ped wait `{sd_m['ped_mean_wait_s']:.2f} s`, "
                        f"`curve_auto_brake_steps={_sum_curve_auto_brake_steps(suite_d, dbn_arm):,}`)."
                    )
        for bid in REALWORLD_BENCHMARK_IDS:
            if bid not in suite_c["benchmarks"]:
                continue
            c = suite_c["benchmarks"][bid]
            gp = c["network_geometry_profile"]
            for dbn_arm in (("neural_dbn_pure", "neural_dbn_meu") if is_v22 else ("neural_dbn_meu",)):
                if dbn_arm not in c["summary_by_arm"]:
                    continue
                s_m = c["summary_by_arm"][dbn_arm]
                rc = c["collision_root_cause_by_arm"][dbn_arm]
                lines.append(
                    f"- **Suite C `{bid}` (`{dbn_arm}`)**: `{s_m['total_collision_pairs']}` colliding pairs "
                    f"(`{s_m['zero_collision_episodes']}/5` zero-collision windows, min OBB clr `{_fmt_clr(s_m['min_obb_clearance_m'])} m`, "
                    f"mean delay `{s_m['mean_delay_s']:.2f} s`, nonstop `{s_m['nonstop_rate']:.3f}`, "
                    f"completion `{s_m['completion_rate']:.3f}`, `curve_auto_brake_steps={_sum_curve_auto_brake_steps(c, dbn_arm):,}`, "
                    f"max kin viol `{s_m['max_kinematic_violation']:.2e}`); "
                    f"`{gp['n_intersections']}` intersections, max `{gp['max_lanes_per_edge']}` lanes/edge, "
                    f"`{gp['n_short_stub_lanes_lt_15m']}` stubs `<15 m`; root causes=`{rc['category_counts']}`."
                )
        if pooled20:
            sig_cols = {
                arm: pooled20["summary_by_arm"][arm]["total_collision_pairs"]
                for arm in ("signal_matched_maxpressure", "signal_matched_fixed", "signal_human_realistic")
                if arm in pooled20["summary_by_arm"]
            }
            dbn_pooled_bits = ", ".join(
                f"`{a}`: `{pooled20['summary_by_arm'][a]['total_collision_pairs']}` pairs "
                f"(`{pooled20['summary_by_arm'][a]['zero_collision_episodes']}/20` 0-col, "
                f"`c_brk={int(pooled20['summary_by_arm'][a].get('total_curve_auto_brake_steps', 0)):,}`)"
                for a in (("neural_dbn_pure", "neural_dbn_meu") if is_v22 else ("neural_dbn_meu",))
                if a in pooled20["summary_by_arm"]
            )
            lines.append(
                f"- **Signalized Municipal Baseline Parity (`n=20` windows)**: Signalized baselines recorded "
                f"`{sig_cols}` colliding pairs; DBN arms recorded {dbn_pooled_bits}."
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zero-Shot, Pedestrian, & Real-World Benchmark Suite.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dbn-checkpoint", type=str, default=None)
    parser.add_argument("--dbn-meta", type=str, default=None)
    parser.add_argument("--policy-checkpoint", type=str, default=None)
    parser.add_argument("--policy-meta", type=str, default=None)
    parser.add_argument("--suites", type=str, default=None, help="Comma-separated subset of A,B,C,D.")
    parser.add_argument("--n-seeds-3x3", type=int, default=10, help="Seeds for unseen_grid3x3_asym (5000..).")
    parser.add_argument("--n-seeds-hd", type=int, default=None, help="Seeds for unseen_grid3x3_asym_high_density (5010..).")
    parser.add_argument("--n-seeds-4x4", type=int, default=None, help="Seeds for unseen_grid4x4_city (6000..).")
    parser.add_argument("--n-seeds-ped", type=int, default=10, help="Seeds for Suite D pedestrians (5000..).")
    parser.add_argument("--max-time-s", type=float, default=None, help="Unified max_time_s override across Suites A, C, D.")
    parser.add_argument("--version-tag", type=str, default="v22", help="Output tag: 'v22', 'v21', or 'stage5'.")
    parser.add_argument("--realworld-trace", type=str, default=None, help="Optional '<benchmark_id>:<window_index>' trace export.")
    parser.add_argument("--compare-v20-json", type=str, default=None, help="Optional v2.0 stage5_benchmark_results.json for comparison.")
    parser.add_argument("--compare-v20-phase2-json", type=str, default=None, help="Optional v2.0 phase2_zeroshot_results.json for comparison.")
    parser.add_argument("--compare-v21-json", type=str, default=None, help="Optional v2.1 v21_benchmark_results.json for comparison.")
    parser.add_argument("--workers", type=int, default=4, help="Worker processes (capped at 4 for Mac safety).")
    parser.add_argument("--n-boot", type=int, default=5000, help="Bootstrap resamples for paired 95%% CIs.")
    args = parser.parse_args()

    vtag = args.version_tag.strip().lower()
    is_v22 = vtag == "v22"
    is_v21 = vtag == "v21"

    output_dir = args.output_dir or (
        "outputs/nextgen/eval_v22" if is_v22 else ("outputs/nextgen/eval_v21" if is_v21 else "outputs/nextgen/eval")
    )
    dbn_ckpt = args.dbn_checkpoint or (
        V22_DBN_CKPT_REL if is_v22 else (V21_DBN_CKPT_REL if is_v21 else DBN_CKPT_REL)
    )
    pol_ckpt = args.policy_checkpoint or (
        V22_POL_CKPT_REL if is_v22 else (V21_POL_CKPT_REL if is_v21 else POL_CKPT_REL)
    )
    suites_str = args.suites or ("A,B,C,D" if (is_v22 or is_v21) else "A,B,C")
    suites = [s.strip().upper() for s in suites_str.split(",") if s.strip()]
    n_seeds_hd = args.n_seeds_hd if args.n_seeds_hd is not None else (10 if (is_v22 or is_v21) else 5)
    n_seeds_4x4 = args.n_seeds_4x4 if args.n_seeds_4x4 is not None else (10 if (is_v22 or is_v21) else 6)
    max_time_s = args.max_time_s if args.max_time_s is not None else (420.0 if (is_v22 or is_v21) else None)

    run_stage5_benchmark(
        output_dir=output_dir,
        dbn_checkpoint=dbn_ckpt,
        dbn_meta=args.dbn_meta,
        policy_checkpoint=pol_ckpt,
        policy_meta=args.policy_meta,
        suites=suites,
        n_seeds_3x3=args.n_seeds_3x3,
        n_seeds_hd=n_seeds_hd,
        n_seeds_4x4=n_seeds_4x4,
        n_seeds_ped=args.n_seeds_ped,
        max_time_s=max_time_s,
        version_tag=vtag,
        realworld_trace=args.realworld_trace,
        compare_v20_json=args.compare_v20_json,
        compare_v20_phase2_json=args.compare_v20_phase2_json,
        compare_v21_json=args.compare_v21_json,
        max_workers=args.workers,
        n_boot=args.n_boot,
        verbose=True,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "ALL_9_ARMS",
    "DBN_CKPT_REL",
    "DBN_META_REL",
    "MAIN_6_ARMS",
    "POL_CKPT_REL",
    "POL_META_REL",
    "PREREGISTERED_TRACE_ARMS",
    "PREREGISTERED_TRACE_SCENARIO",
    "PREREGISTERED_TRACE_SEED",
    "REALWORLD_4_ARMS",
    "REALWORLD_BENCHMARK_IDS",
    "SUITE_A_SCENARIOS",
    "SUITE_B_SEEDS",
    "SUITE_B_TOPOLOGY",
    "SUITE_D_6_ARMS",
    "SUITE_D_PAIRED_METRICS_SPEC",
    "SUITE_D_SEEDS",
    "SUITE_D_TOPOLOGY",
    "SuiteAScenarioSpec",
    "SuiteDScenarioSpec",
    "V21_DBN_CKPT_REL",
    "V21_DBN_META_REL",
    "V21_POL_CKPT_REL",
    "V21_POL_META_REL",
    "V21_SUITE_A_SCENARIOS",
    "V21_SUITE_D_SPEC",
    "V22_COMPARE_V21_JSON_REL",
    "V22_DBN_CKPT_REL",
    "V22_DBN_META_REL",
    "V22_DBN_SNAPSHOT_ARMS",
    "V22_MAIN_6_ARMS",
    "V22_POL_CKPT_REL",
    "V22_POL_META_REL",
    "V22_PREREGISTERED_SUITE_A_TRACES",
    "V22_PREREGISTERED_SUITE_C_TRACE_ARMS",
    "V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK",
    "V22_PREREGISTERED_SUITE_C_TRACE_WINDOW",
    "V22_PREREGISTERED_SUITE_D_TRACE_ARMS",
    "V22_REALWORLD_5_ARMS",
    "V22_SUITE_A_10_ARMS",
    "V22_SUITE_A_SCENARIOS",
    "V22_SUITE_D_8_ARMS",
    "V22_SUITE_D_SPEC",
    "aggregate_suite_d_metrics",
    "assert_ped_cohort_parity",
    "build_arm_controller",
    "build_suite_a_scenarios",
    "build_suite_d_controller",
    "render_markdown_report",
    "run_stage5_benchmark",
    "run_suite_b_zero_shot_calibration",
    "validate_zero_shot_test_spec",
]
