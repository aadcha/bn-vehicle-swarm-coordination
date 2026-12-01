"""Run a paired, held-out test of shorter east-west spacing on the 3x3 grid."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
import math
import multiprocessing
from pathlib import Path
from typing import Any

from nextgen.data.dataset import file_sha256
from nextgen.data.splits import UNSEEN_GRID3X3_ASYM, UNSEEN_GRID3X3_SHORT_BLOCK
from nextgen.env import generate_random_demand
from nextgen.eval.runner import infer_meta_path
from nextgen.eval.statistics import aggregate_episode_metrics, assert_arm_cohort_parity
from nextgen.eval.suites import DBN_CKPT_REL, DBN_META_REL, POL_CKPT_REL, POL_META_REL
from nextgen.eval.worker import _get_worker_grid_network, run_suite_a_task, worker_init
from nextgen.policy import resolve_artifact_path


CONTROL = UNSEEN_GRID3X3_ASYM
SHORT_BLOCK = UNSEEN_GRID3X3_SHORT_BLOCK
SCENARIO = "grid3x3_short_block_comparison"
ARM = "neural_dbn_pure"
ARRIVAL_RATE = 0.80
METRICS = ("collision_pairs", "min_obb_clearance_m", "mean_delay_all_s")


def _run_paired_seed(
    seed: int, *, duration_s: float, max_time_s: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    control_network = _get_worker_grid_network(CONTROL.name)
    cohort = generate_random_demand(
        control_network, seed=seed, duration_s=duration_s, arrival_rate_veh_per_s=ARRIVAL_RATE
    )
    task = {
        "scenario_id": SCENARIO,
        "seed": seed,
        "duration_s": duration_s,
        "arrival_rate_veh_per_s": ARRIVAL_RATE,
        "max_time_s": max_time_s,
        "arm": ARM,
    }
    control, _ = run_suite_a_task({**task, "topology_name": CONTROL.name}, demand=cohort)
    short_block, _ = run_suite_a_task(
        {**task, "topology_name": SHORT_BLOCK.name},
        demand=replace(cohort, network_name=SHORT_BLOCK.name),
    )
    return control, short_block


def _short_minus_control(short: float | None, control: float | None) -> float | None:
    if short is None or control is None:
        return None
    return round(short - control, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SHORT_BLOCK.seed_range))
    parser.add_argument("--duration-s", type=float, default=90.0, help="Vehicle arrival window.")
    parser.add_argument("--max-time-s", type=float, default=420.0, help="Simulation time limit.")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--dbn-checkpoint", default=DBN_CKPT_REL)
    parser.add_argument("--dbn-meta")
    parser.add_argument("--policy-checkpoint", default=POL_CKPT_REL)
    parser.add_argument("--policy-meta")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/nextgen/short_block/results.json")
    )
    args = parser.parse_args()
    seeds = sorted(args.seeds)
    if len(set(seeds)) != len(seeds) or any(seed not in SHORT_BLOCK.seed_range for seed in seeds):
        parser.error(
            f"--seeds requires unique integers in [{SHORT_BLOCK.seed_min}, {SHORT_BLOCK.seed_max}]"
        )
    if not (0 < args.duration_s <= args.max_time_s and math.isfinite(args.max_time_s)):
        parser.error("require 0 < --duration-s <= --max-time-s < infinity")

    dbn_meta = infer_meta_path(args.dbn_checkpoint, args.dbn_meta, DBN_CKPT_REL, DBN_META_REL)
    policy_meta = infer_meta_path(args.policy_checkpoint, args.policy_meta, POL_CKPT_REL, POL_META_REL)
    checkpoint_paths = tuple(
        resolve_artifact_path(path, must_exist=True)
        for path in (args.dbn_checkpoint, dbn_meta, args.policy_checkpoint, policy_meta)
    )
    checkpoint_hashes = {
        "dbn_checkpoint_sha256": file_sha256(checkpoint_paths[0]),
        "policy_checkpoint_sha256": file_sha256(checkpoint_paths[2]),
    }
    run_seed = partial(_run_paired_seed, duration_s=args.duration_s, max_time_s=args.max_time_s)
    episodes: dict[str, list[dict[str, Any]]] = {"control": [], "short_block": []}
    paired_deltas = []
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(seeds)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=worker_init,
        initargs=tuple(str(path) for path in checkpoint_paths),
    ) as pool:
        for control, short_block in pool.map(run_seed, seeds):
            episodes["control"].append(control)
            episodes["short_block"].append(short_block)
            delta = {
                metric: _short_minus_control(short_block[metric], control[metric])
                for metric in METRICS
            }
            paired_deltas.append({"seed": control["seed"], **delta})
            print(f"Completed paired seed {control['seed']}", flush=True)

    cohort_hashes = assert_arm_cohort_parity(
        episodes, expected_keys=[f"{SCENARIO}:seed={seed}" for seed in seeds]
    )
    results = {
        "scenario": SCENARIO,
        "arm": ARM,
        "seeds": seeds,
        "duration_s": args.duration_s,
        "max_time_s": args.max_time_s,
        "arrival_rate_veh_per_s": ARRIVAL_RATE,
        "layouts": {
            label: {
                "topology_name": spec.name,
                "block_lengths_x_m": spec.block_lengths_x,
                "block_lengths_y_m": spec.block_lengths_y,
            }
            for label, spec in (("control", CONTROL), ("short_block", SHORT_BLOCK))
        },
        "models": checkpoint_hashes,
        "cohort_sha256_by_episode": cohort_hashes,
        "episodes": episodes,
        "summary": {label: aggregate_episode_metrics(rows) for label, rows in episodes.items()},
        "paired_deltas_short_minus_control": paired_deltas,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
