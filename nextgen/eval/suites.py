"""Pre-registered benchmark suites, controller factories, split guards, and path hygiene."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from nextgen.baselines import (
    MatchedFixedSignalController,
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
    UnsignalizedYieldController,
)
from nextgen.data.splits import (
    ALL_TOPOLOGIES,
    TopologySpec,
    ZERO_SHOT_TEST_NAMES,
    ZERO_SHOT_TEST_SEEDS,
    assert_split_disjoint,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.policy import DBNWeavingPolicy, EmergentDBNCoordinator, MEUConfig
from nextgen.viz.phase2_zeroshot import SignalPedestrianYieldWrapper

_REPO_ROOT: Path = Path(__file__).resolve().parents[2]


# =============================================================================
# Portable Path Hygiene
# =============================================================================


def _primary_repo_root() -> Path | None:
    """Resolve the primary repo root when running inside a git worktree."""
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
    """Convert any repo or worktree path into a portable repo-relative POSIX string."""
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
        raise ValueError(
            f"Path hygiene violation: expected portable repo-relative path, got {rel!r}."
        )
    return rel


def _assert_portable_text(text: str, label: str) -> None:
    """Fail loudly if serialized JSON/Markdown leaks local machine or worktree paths."""
    low = text.lower()
    for forbidden in ("/users/", "worktrees"):
        idx = low.find(forbidden)
        if idx >= 0:
            snippet = text[max(0, idx - 40) : min(len(text), idx + 80)]
            raise ValueError(
                f"Path hygiene violation in {label}: found {forbidden!r} near {snippet!r}."
            )


# =============================================================================
# Pre-Registered Checkpoint Paths, Arm Rosters, & Suite Specs
# =============================================================================

DBN_CKPT_REL = "outputs/nextgen/models/dbn_updater_v22.pt"
DBN_META_REL = "outputs/nextgen/models/dbn_updater_v22_meta.json"
POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_v22.pt"
POL_META_REL = "outputs/nextgen/models/weaving_policy_v22_meta.json"

# Explicit release aliases preserved for scripts/tests referencing v2.2 checkpoints.
V22_DBN_CKPT_REL = DBN_CKPT_REL
V22_DBN_META_REL = DBN_META_REL
V22_POL_CKPT_REL = POL_CKPT_REL
V22_POL_META_REL = POL_META_REL

# Primary arm roster: standalone neural_dbn_pure leads, followed by pure-DBN MEU,
# four non-DBN baselines, and four causal DBN ablations.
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

V22_MAIN_6_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
    "unsignalized_yield",
)

V22_REALWORLD_5_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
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

# Back-compat subsets exported at package top level.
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
MAIN_6_ARMS: tuple[str, ...] = V22_MAIN_6_ARMS
REALWORLD_4_ARMS: tuple[str, ...] = (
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

REALWORLD_BENCHMARK_IDS: tuple[str, ...] = (
    "saltlake2_udot",
    "berlin_doerpfeldstr",
    "cologne8",
    "ingolstadt7",
)

# Pre-registered trace captures (locked before running so traces are never cherry-picked).
PREREGISTERED_TRACE_SCENARIO = "unseen_grid3x3_asym"
PREREGISTERED_TRACE_SEED = 5000
PREREGISTERED_TRACE_ARMS: tuple[str, ...] = (
    "neural_dbn_pure",
    "neural_dbn_meu",
    "signal_matched_maxpressure",
    "signal_matched_fixed",
    "signal_human_realistic",
)

V22_DBN_SNAPSHOT_ARMS: frozenset[str] = frozenset({"neural_dbn_pure", "neural_dbn_meu"})
V22_PREREGISTERED_SUITE_A_TRACES: dict[tuple[str, int], tuple[str, ...]] = {
    ("unseen_grid3x3_asym", 5000): PREREGISTERED_TRACE_ARMS,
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
REALWORLD_TRACE_DEFAULT = f"{V22_PREREGISTERED_SUITE_C_TRACE_BENCHMARK}:{V22_PREREGISTERED_SUITE_C_TRACE_WINDOW}"

SUITE_B_TOPOLOGY = "unseen_grid3x3_asym"
SUITE_B_SEEDS: tuple[int, ...] = (5000, 5001, 5002)

SUITE_D_TOPOLOGY = "unseen_grid3x3_asym"
SUITE_D_SEEDS: tuple[int, ...] = tuple(range(5000, 5010))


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
    arms: tuple[str, ...] = V22_SUITE_D_8_ARMS
    trace_seed: int = PREREGISTERED_TRACE_SEED
    description: str = (
        "Unseen 3x3 asymmetric grid with crosswalk pedestrians "
        "(9 intersections, 0.75 veh/s, 0.15 ped/j/s, 10 seeds)"
    )


def build_suite_a_scenarios(
    *,
    n_seeds_3x3: int = 10,
    n_seeds_hd: int = 10,
    n_seeds_4x4: int = 10,
    max_time_s: float | None = 420.0,
    arms_primary: tuple[str, ...] = V22_SUITE_A_10_ARMS,
    arms_hd: tuple[str, ...] = V22_SUITE_A_10_ARMS,
) -> tuple[SuiteAScenarioSpec, ...]:
    """Construct the three pre-registered zero-shot grid scenarios for Suite A."""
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


SUITE_A_SCENARIOS: tuple[SuiteAScenarioSpec, ...] = build_suite_a_scenarios()
V22_SUITE_A_SCENARIOS: tuple[SuiteAScenarioSpec, ...] = SUITE_A_SCENARIOS
V22_SUITE_D_SPEC: SuiteDScenarioSpec = SuiteDScenarioSpec()

# (metric_name, lower_is_better)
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
    *PAIRED_METRICS_SPEC,
    ("ped_mean_wait_s", True),
    ("ped_p95_wait_s", True),
    ("ped_completion_rate", False),
    ("ped_collision_pairs", True),
    ("total_collision_pairs", True),
)


# =============================================================================
# Strict Zero-Shot Test Split Guard
# =============================================================================


def validate_zero_shot_test_spec(topology_name: str, seed: int) -> TopologySpec:
    """Verify `(topology_name, seed)` belongs exclusively to `ZERO_SHOT_TEST`."""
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
        raise ValueError(
            f"Topology {topology_name!r} has split={spec.split!r}, expected 'zero_shot_test'."
        )
    if not (spec.seed_min <= int(seed) <= spec.seed_max):
        raise ValueError(
            f"Seed {seed} outside ZERO_SHOT_TEST range "
            f"[{spec.seed_min}, {spec.seed_max}] for {topology_name!r}."
        )
    return spec


# =============================================================================
# Controller Factories (DBN Arms, Causal Ablations, & Signal Baselines)
# =============================================================================

# Maps DBN arm name -> (explicit mode or None to use ablation_default_mode, ablation type).
# Keeping both pure and MEU ablations lets us prove that learned DBN posteriors—not
# the policy network or MEU wrapper alone—drive collision-free weaving.
_DBN_ARM_SPECS: dict[
    str,
    tuple[
        Literal["pure", "meu"] | None,
        Literal["none", "empty_edges", "uniform_cpd", "shuffled_parents"],
    ],
] = {
    "neural_dbn_pure": ("pure", "none"),
    "neural_dbn_meu": ("meu", "none"),
    "ablation_empty_edges": (None, "empty_edges"),
    "ablation_uniform_cpd": (None, "uniform_cpd"),
    "ablation_shuffled_parents": (None, "shuffled_parents"),
    "ablation_empty_edges_meu": ("meu", "empty_edges"),
    "ablation_uniform_cpd_meu": ("meu", "uniform_cpd"),
    "ablation_shuffled_parents_meu": ("meu", "shuffled_parents"),
}


def _make_maxpressure_controller(seed: int) -> MatchedMaxPressureSignalController:
    return MatchedMaxPressureSignalController(
        min_green_s=8.0,
        max_green_s=45.0,
        yellow_s=3.0,
        all_red_s=1.0,
        seed=int(seed),
    )


def build_arm_controller(
    arm_name: str,
    dbn: NeuralDBNUpdater,
    pol: DBNWeavingPolicy,
    meu_cfg: MEUConfig,
    *,
    seed: int,
    record_snapshots: bool = False,
    ablation_default_mode: Literal["pure", "meu"] = "pure",
) -> tuple[Literal["none", "fixed", "external"], Any]:
    """Instantiate `(signal_mode, controller)` for one Suite A or Suite C arm."""
    dbn_spec = _DBN_ARM_SPECS.get(arm_name)
    if dbn_spec is not None:
        explicit_mode, ablation = dbn_spec
        mode = explicit_mode if explicit_mode is not None else ablation_default_mode
        kwargs: dict[str, Any] = {
            "mode": mode,
            "ablation": ablation,
            "meu_config": meu_cfg,
            "deterministic": True,
        }
        if ablation == "none":
            kwargs["record_snapshots"] = record_snapshots
        elif ablation == "shuffled_parents":
            kwargs["ablation_seed"] = 42
        return ("none", EmergentDBNCoordinator(dbn, pol, **kwargs))

    if arm_name == "signal_matched_maxpressure":
        return ("external", _make_maxpressure_controller(seed))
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
    ablation_default_mode: Literal["pure", "meu"] = "pure",
) -> tuple[
    Literal["none", "fixed", "external"],
    Literal["lightless_curb_assertive", "signalized_walk"],
    Any,
]:
    """Instantiate `(signal_mode, ped_mode, controller)` for one Suite D pedestrian arm."""
    dbn_spec = _DBN_ARM_SPECS.get(arm_name)
    if dbn_spec is not None:
        explicit_mode, ablation = dbn_spec
        mode = explicit_mode if explicit_mode is not None else ablation_default_mode
        kwargs: dict[str, Any] = {
            "mode": mode,
            "ablation": ablation,
            "meu_config": meu_cfg,
            "deterministic": True,
        }
        if ablation == "none":
            kwargs["record_snapshots"] = record_snapshots
        else:
            kwargs["ablation_seed"] = int(seed)
        return ("none", "lightless_curb_assertive", EmergentDBNCoordinator(dbn, pol, **kwargs))

    if arm_name == "signal_matched_maxpressure_ped":
        return (
            "external",
            "signalized_walk",
            SignalPedestrianYieldWrapper(_make_maxpressure_controller(seed)),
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


__all__ = [
    "ALL_9_ARMS",
    "DBN_CKPT_REL",
    "DBN_META_REL",
    "MAIN_6_ARMS",
    "PAIRED_METRICS_SPEC",
    "POL_CKPT_REL",
    "POL_META_REL",
    "PREREGISTERED_TRACE_ARMS",
    "PREREGISTERED_TRACE_SCENARIO",
    "PREREGISTERED_TRACE_SEED",
    "REALWORLD_4_ARMS",
    "REALWORLD_BENCHMARK_IDS",
    "REALWORLD_TRACE_DEFAULT",
    "SUITE_A_SCENARIOS",
    "SUITE_B_SEEDS",
    "SUITE_B_TOPOLOGY",
    "SUITE_D_6_ARMS",
    "SUITE_D_PAIRED_METRICS_SPEC",
    "SUITE_D_SEEDS",
    "SUITE_D_TOPOLOGY",
    "SuiteAScenarioSpec",
    "SuiteDScenarioSpec",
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
    "_assert_portable_text",
    "_to_portable_relpath",
    "build_arm_controller",
    "build_suite_a_scenarios",
    "build_suite_d_controller",
    "validate_zero_shot_test_spec",
]
