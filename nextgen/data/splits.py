"""Strictly disjoint topology and seed registry for train / val / zero-shot test splits.

Zero topology overlap, zero geometry-signature overlap, and zero seed overlap are
enforced both at import time and on every dataset/training episode request.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Literal

from nextgen.env.network import RoadNetwork, build_grid_network

SplitName = Literal["train", "val", "zero_shot_test"]


@dataclass(frozen=True)
class TopologySpec:
    """Immutable specification of one procedural urban grid topology in a split."""

    name: str
    split: SplitName
    rows: int
    cols: int
    block_lengths_x: tuple[float, ...]
    block_lengths_y: tuple[float, ...]
    fringe_length: float
    speed_limit: float | tuple[float, float]
    seed_min: int
    seed_max: int  # inclusive
    lanes_per_direction: int = 1

    @property
    def num_junctions(self) -> int:
        return self.rows * self.cols

    @property
    def seed_range(self) -> range:
        return range(self.seed_min, self.seed_max + 1)

    @property
    def geometry_signature(self) -> tuple[object, ...]:
        return (
            self.rows,
            self.cols,
            self.block_lengths_x,
            self.block_lengths_y,
            self.fringe_length,
            self.speed_limit,
            self.lanes_per_direction,
        )

    def build_network(self) -> RoadNetwork:
        return build_grid_network(
            rows=self.rows,
            cols=self.cols,
            block_lengths_x=self.block_lengths_x if self.cols > 1 else 100.0,
            block_lengths_y=self.block_lengths_y if self.rows > 1 else 100.0,
            lanes_per_direction=self.lanes_per_direction,
            fringe_length=self.fringe_length,
            speed_limit=self.speed_limit,
            name=self.name,
        )


TRAIN_TOPOLOGIES: tuple[TopologySpec, ...] = (
    TopologySpec(
        name="train_grid1x1",
        split="train",
        rows=1,
        cols=1,
        block_lengths_x=(),
        block_lengths_y=(),
        fringe_length=110.0,
        speed_limit=13.89,
        seed_min=1000,
        seed_max=1999,
    ),
    TopologySpec(
        name="train_grid2x2",
        split="train",
        rows=2,
        cols=2,
        block_lengths_x=(100.0,),
        block_lengths_y=(100.0,),
        fringe_length=95.0,
        speed_limit=13.89,
        seed_min=1000,
        seed_max=1999,
    ),
    TopologySpec(
        name="train_grid2x3_asym",
        split="train",
        rows=2,
        cols=3,
        block_lengths_x=(95.0, 135.0),
        block_lengths_y=(110.0,),
        fringe_length=95.0,
        speed_limit=(13.89, 11.11),
        seed_min=1000,
        seed_max=1999,
    ),
    TopologySpec(
        name="train_arterial_2lane",
        split="train",
        rows=1,
        cols=2,
        block_lengths_x=(40.0,),
        block_lengths_y=(),
        fringe_length=90.0,
        speed_limit=13.89,
        seed_min=1000,
        seed_max=1999,
        lanes_per_direction=2,
    ),
    TopologySpec(
        name="train_grid2x2_short",
        split="train",
        rows=2,
        cols=2,
        block_lengths_x=(40.0,),
        block_lengths_y=(60.0,),
        fringe_length=90.0,
        speed_limit=(11.11, 13.89),
        seed_min=1000,
        seed_max=1999,
        lanes_per_direction=1,
    ),
)

VAL_TOPOLOGIES: tuple[TopologySpec, ...] = (
    TopologySpec(
        name="val_grid2x2_125",
        split="val",
        rows=2,
        cols=2,
        block_lengths_x=(125.0,),
        block_lengths_y=(125.0,),
        fringe_length=95.0,
        speed_limit=12.50,
        seed_min=2000,
        seed_max=2099,
    ),
    TopologySpec(
        name="val_grid2x3_115",
        split="val",
        rows=2,
        cols=3,
        block_lengths_x=(115.0, 115.0),
        block_lengths_y=(130.0,),
        fringe_length=95.0,
        speed_limit=13.89,
        seed_min=2000,
        seed_max=2099,
    ),
    TopologySpec(
        name="val_arterial_2lane_50",
        split="val",
        rows=1,
        cols=2,
        block_lengths_x=(50.0,),
        block_lengths_y=(),
        fringe_length=90.0,
        speed_limit=12.50,
        seed_min=2000,
        seed_max=2099,
        lanes_per_direction=2,
    ),
)

# Larger unseen grids reserved exclusively for zero-shot evaluation
UNSEEN_GRID3X3_ASYM = TopologySpec(
    name="unseen_grid3x3_asym",
    split="zero_shot_test",
    rows=3,
    cols=3,
    block_lengths_x=(110.0, 155.0),
    block_lengths_y=(120.0, 145.0),
    fringe_length=100.0,
    speed_limit=13.89,
    seed_min=5000,
    seed_max=5019,
)

UNSEEN_GRID3X3_SHORT_BLOCK = replace(
    UNSEEN_GRID3X3_ASYM,
    name="unseen_grid3x3_short_block",
    block_lengths_x=(40.0, *UNSEEN_GRID3X3_ASYM.block_lengths_x[1:]),
    seed_max=5009,
)

ZERO_SHOT_TEST_TOPOLOGIES: tuple[TopologySpec, ...] = (
    UNSEEN_GRID3X3_ASYM,
    TopologySpec(
        name="unseen_grid4x4_city",
        split="zero_shot_test",
        rows=4,
        cols=4,
        block_lengths_x=(130.0, 130.0, 130.0),
        block_lengths_y=(130.0, 130.0, 130.0),
        fringe_length=100.0,
        speed_limit=13.89,
        seed_min=6000,
        seed_max=6009,
    ),
    UNSEEN_GRID3X3_SHORT_BLOCK,
)

SPLIT_TOPOLOGIES: dict[SplitName, tuple[TopologySpec, ...]] = {
    "train": TRAIN_TOPOLOGIES,
    "val": VAL_TOPOLOGIES,
    "zero_shot_test": ZERO_SHOT_TEST_TOPOLOGIES,
}

ALL_TOPOLOGIES: dict[str, TopologySpec] = {
    spec.name: spec
    for specs in SPLIT_TOPOLOGIES.values()
    for spec in specs
}

ZERO_SHOT_TEST_NAMES: frozenset[str] = frozenset(
    spec.name for spec in ZERO_SHOT_TEST_TOPOLOGIES
)
ZERO_SHOT_TEST_SEEDS: frozenset[int] = frozenset(
    s for spec in ZERO_SHOT_TEST_TOPOLOGIES for s in spec.seed_range
)


def assert_split_disjoint() -> None:
    """Verify zero topology, geometry-signature, or seed overlap across splits."""
    names_by_split: dict[SplitName, set[str]] = {}
    sigs_by_split: dict[SplitName, set[tuple[object, ...]]] = {}
    seeds_by_split: dict[SplitName, set[int]] = {}

    for split_name, specs in SPLIT_TOPOLOGIES.items():
        if not specs:
            raise AssertionError(f"Split {split_name!r} has no topologies.")
        names: set[str] = set()
        sigs: set[tuple[object, ...]] = set()
        seeds: set[int] = set()
        for spec in specs:
            if spec.split != split_name:
                raise AssertionError(
                    f"Topology {spec.name!r} declares split={spec.split!r}, "
                    f"expected {split_name!r}."
                )
            if spec.name in names:
                raise AssertionError(
                    f"Duplicate topology name {spec.name!r} in split {split_name!r}."
                )
            if spec.seed_min > spec.seed_max:
                raise AssertionError(
                    f"Invalid seed range [{spec.seed_min}, {spec.seed_max}] for {spec.name!r}."
                )
            names.add(spec.name)
            sigs.add(spec.geometry_signature)
            seeds.update(spec.seed_range)
        names_by_split[split_name] = names
        sigs_by_split[split_name] = sigs
        seeds_by_split[split_name] = seeds

    for sa, sb in combinations(SPLIT_TOPOLOGIES.keys(), 2):
        name_ov = names_by_split[sa] & names_by_split[sb]
        if name_ov:
            raise AssertionError(
                f"Topology name overlap between {sa!r} and {sb!r}: {sorted(name_ov)}"
            )
        sig_ov = sigs_by_split[sa] & sigs_by_split[sb]
        if sig_ov:
            raise AssertionError(
                f"Topology geometry overlap between {sa!r} and {sb!r}: {sig_ov}"
            )
        seed_ov = seeds_by_split[sa] & seeds_by_split[sb]
        if seed_ov:
            raise AssertionError(
                f"Seed overlap between {sa!r} and {sb!r}: {len(seed_ov)} overlapping seeds "
                f"(e.g. {sorted(seed_ov)[:5]})."
            )


def validate_topology_and_seed_for_split(
    topology_name: str,
    seed: int,
    allowed_split: Literal["train", "val"],
) -> TopologySpec:
    """Guard against train/val leakage of zero-shot test topologies, seeds, or mismatched splits."""
    assert_split_disjoint()
    if allowed_split not in ("train", "val"):
        raise ValueError(
            f"Dataset generation only allows 'train' or 'val', got {allowed_split!r}."
        )
    if topology_name in ZERO_SHOT_TEST_NAMES:
        raise ValueError(
            f"I-R2 violation: zero-shot test topology {topology_name!r} "
            f"is strictly forbidden in {allowed_split!r}!"
        )
    if int(seed) in ZERO_SHOT_TEST_SEEDS:
        raise ValueError(
            f"I-R2 violation: zero-shot test seed {seed} "
            f"is strictly forbidden in {allowed_split!r}!"
        )
    spec = ALL_TOPOLOGIES.get(topology_name)
    if spec is None:
        raise ValueError(
            f"Unknown topology {topology_name!r}; "
            f"registered topologies: {sorted(ALL_TOPOLOGIES)}."
        )
    if spec.split != allowed_split:
        raise ValueError(
            f"I-R2 violation: topology {topology_name!r} belongs to split {spec.split!r}, "
            f"not {allowed_split!r}."
        )
    if not (spec.seed_min <= int(seed) <= spec.seed_max):
        raise ValueError(
            f"I-R2 violation: seed {seed} outside allowed range "
            f"[{spec.seed_min}, {spec.seed_max}] for {topology_name!r} ({allowed_split!r})."
        )
    return spec


# Fail fast at import time if anyone edits the registry into an overlapping state
assert_split_disjoint()

__all__ = [
    "ALL_TOPOLOGIES",
    "SPLIT_TOPOLOGIES",
    "SplitName",
    "TRAIN_TOPOLOGIES",
    "TopologySpec",
    "VAL_TOPOLOGIES",
    "ZERO_SHOT_TEST_NAMES",
    "ZERO_SHOT_TEST_SEEDS",
    "ZERO_SHOT_TEST_TOPOLOGIES",
    "assert_split_disjoint",
    "validate_topology_and_seed_for_split",
]
