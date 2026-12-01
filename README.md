# Emergent Dynamic Bayesian Network Coordination for Signal-Free Autonomous Vehicle Swarms

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](pyproject.toml)
[![Release](https://img.shields.io/badge/release-v2.2.0-brightgreen.svg)](nextgen/__init__.py)

A research framework for **pure emergent, signal-free autonomous vehicle (AV) swarm coordination** across multi-intersection urban networks and crosswalk pedestrians—with **zero traffic lights, zero centralized slot reservations, zero analytical safety shields, and zero runtime belief overrides**.

At each `10 Hz` (`0.10 s`) control tick, a compact **Neural Dynamic Bayesian Network Updater (`NeuralDBNUpdater`, `155K` params)** infers directed causal conflict graphs, temporal Markov edge persistence, and factorized conditional probability distributions (CPDs) over discrete agent intent, arrival-time shifts, and Generalized Noisy-OR yield posteriors for both vehicles and crosswalk pedestrians. Exact topological belief propagation feeds a decentralized continuous weaving policy (**`DBNWeavingPolicy`, `109K` params**) trained strictly on small procedural grids via iterative DAgger + MAPPO—generalizing **zero-shot** to unseen 9- and 16-intersection city grids and lightless crosswalks inside a pure-NumPy **50 Hz unshrunk-OBB physics engine**.

![Split-Screen Adaptive Max-Pressure Signals vs Lightless Neural-DBN Pure Weaving](assets/hero_split_maxpressure_vs_dbn.png)

*Unscripted zero-shot comparison on an unseen 3×3 high-density asymmetric grid (`seed=5010`, `1.20 veh/s`, identical SHA-256 arrival cohort). **Left**: Kinematics-matched Adaptive Max-Pressure signals queue vehicles at red lights (`50.2 s` delay, `2.8%` nonstop, `0` collisions). **Right**: Standalone **`neural_dbn_pure`** weaves continuously across signal-free intersections using live DBN conflict arcs (`9.3 s` delay, `55.7%` nonstop, `0` collisions, `+1.068 m` min unshrunk OBB clearance).*

---

## Visual Highlights

| Multi-Intersection Corridor Weaving (Unseen 3×3 High-Density) | Lightless Crosswalk Pedestrians (Unseen 3×3, Learned Ped Roots) |
| :---: | :---: |
| ![Multi-Intersection Corridor Weaving](assets/hero_corridor_weave.png) | ![Lightless Crosswalk Pedestrians](assets/hero_pedestrian_crosswalk.png) |
| *Cyan arcs visualize live directed DBN conflict dependencies ($\omega_{j\to i}^t$) across adjacent intersections (`0` collisions, `0.00000000 m` spline knot error).* | *Orange arcs visualize learned pedestrian-to-vehicle DBN root edges (`EDGE_TYPE_PEDESTRIAN`) yielding seamlessly to crossing pedestrians with zero traffic lights.* |

---

## Architecture Overview

Full mathematical specifications, CPD factorizations, and training objectives are detailed in **[`docs/METHODS.md`](docs/METHODS.md)**.

```mermaid
flowchart LR
    subgraph ENV["50 Hz 2D Physics Engine (nextgen/env/)"]
        PHYS["Curvilinear-Bicycle Kinematics<br/>dt_phys = 0.02 s · Zero Hidden Overrides"]
        COLL["Zero-Shrinkage SAT OBB &<br/>Continuous Substep Collision Audit"]
        V2X["Causal V2V / Crosswalk V2X<br/>R_comm = 90 m Horizon"]
        PHYS --> COLL
        PHYS --> V2X
    end

    subgraph DBN["Explicit Intersection DBN (nextgen/dbn/)"]
        GRAPH["Unified Candidate Graph<br/>CONFLICT · FOLLOW · PEDESTRIAN"]
        UPD["NeuralDBNUpdater (155K params)<br/>Ego GRU + 2-Layer Edge-Aware GAT"]
        DAG["Priority-Oriented DAG G_t<br/>Markov Edge Persistence ω_t"]
        BP["Exact Topological Belief Propagation<br/>b(A_i^t), b(T_i^t), Noisy-OR P(Y_i^t)"]
        V2X --> GRAPH --> UPD --> DAG --> BP
    end

    subgraph POL["Decentralized Weaving Control (nextgen/policy/)"]
        PURE["DBNWeavingPolicy (109K params)<br/>Edge-Type-Separated Pooling<br/>Primary: neural_dbn_pure"]
        MEU["Optional Pure-DBN MEU<br/>Secondary: neural_dbn_meu"]
        BP --> PURE
        PURE -.->|"Optional"| MEU
    end

    PURE -->|"Continuous a_i ∈ [a_min, a_max]"| PHYS
    MEU -.->|"Refined a_i*"| PHYS
```

### Key Design Principles

- **Explicit, Inspectable Dynamic Bayesian Network (`nextgen/dbn/`)**: Every intersection maintains a guaranteed-acyclic priority DAG (`CONFLICT`, `FOLLOW`, and `PEDESTRIAN` root edges) with row-normalized stochastic CPDs over 4 intent modes, 7 arrival-time-shift bins (`[-1.2..+4.5] s`), and Generalized Noisy-OR yield posteriors—running in **`0.47–0.75 ms`/junction-step on CPU**.
- **Pure Emergent Control (`nextgen/policy/`)**: Standalone **`neural_dbn_pure`** consumes only ego kinematics, static route-curvature lookahead, and DBN parent posteriors via edge-type-separated pooling—with **zero analytical safety shields, zero heuristic stop rules, and zero runtime pedestrian belief overwrites**. Optional **`neural_dbn_meu`** (`lambda_coll=2.0`, `gamma_dev=0.60`) evaluates expected utility strictly over learned DBN posteriors.
- **Unforgiving 50 Hz Physics & Zero-Leakage Splits (`nextgen/env/`, `nextgen/data/`)**: Exact zero-shrinkage SAT OBB and OBB-circle collision checks with continuous substep refinement (`dt_phys = 0.02 s`), FIFO entry-queue delay accounting, and programmatically enforced topology/geometry/seed disjointness between `train`, `val`, and `zero_shot_test`.

---

## Headline Empirical Results

All metrics below are verified directly against the frozen v2.2 benchmark (`max_time_s = 420.0 s`, 100% SHA-256 arrival-cohort parity, zero dropped seeds, exact two-sided Wilcoxon + Holm-Bonferroni + 5,000-resample paired bootstrap 95% CIs). Complete per-scenario, per-city, and calibration tables appear in **[`docs/RESULTS.md`](docs/RESULTS.md)**.

### 1. Zero-Shot Unseen Multi-Intersection City Grids (`n = 30` Episodes, `2,715` Vehicles)

Models trained **exclusively** on synthetic 1–2 lane `1×1`, `2×2`, and `2×3` grids evaluated strictly zero-shot on unseen 9-intersection (`3×3`) and 16-intersection (`4×4`) cities:

| Scenario (`n = 10` Seeds Each) | Method | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Throughput (veh/h) | Delay vs Arm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unseen_grid3x3_asym`** *(9 junctions, `0.80 veh/s`)* | **`neural_dbn_pure`** *(Primary)* | **0 (10/10)** | **+0.483** | **5.45** | **12.42** | **81.4%** | **1,673.2** | Reference |
| | `neural_dbn_meu` *(Secondary)* | **0 (10/10)** | +0.118 | **3.47** | **9.36** | **85.3%** | **1,722.2** | `-36.3%` vs pure |
| | `signal_matched_maxpressure` | 0 (10/10) | +1.077 | 33.68 | 68.99 | 16.2% | 1,279.4 | **`-83.8%`** (`p=0.0176`) |
| | `unsignalized_yield` | 0 (10/10) | +1.363 | 51.74 | 89.15 | 0.0% | 1,117.5 | **`-89.5%`** (`p=0.0176`) |
| | `signal_matched_fixed` | 0 (10/10) | +0.692 | 86.33 | 162.25 | 4.0% | 841.3 | **`-93.7%`** (`p=0.0176`) |
| | `signal_human_realistic` | 0 (10/10) | +0.479 | 115.24 | 208.48 | 2.1% | 698.8 | **`-95.3%`** (`p=0.0176`) |
| **`unseen_grid3x3_asym_high_density`** *(Stress, `1.20 veh/s`)* | **`neural_dbn_pure`** *(Primary)* | **1 (9/10)** | -1.850 | **11.02** | **25.73** | **52.3%** | **2,481.2** | Reference |
| | `neural_dbn_meu` *(Secondary)* | 3 (8/10) | -0.078 | **6.66** | **16.26** | **66.8%** | **2,609.5** | `-39.5%` vs pure |
| | `signal_matched_maxpressure` | 0 (10/10) | +0.575 | 47.09 | 91.09 | 8.8% | 1,728.4 | **`-76.6%`** (`p=0.0176`) |
| | `signal_human_realistic` | 0 (10/10) | +0.431 | 145.80 | 263.56 | 1.5% | 939.1 | **`-92.4%`** (`p=0.0176`) |
| **`unseen_grid4x4_city`** *(16 junctions, `1.00 veh/s`)* | **`neural_dbn_pure`** *(Primary)* | **0 (10/10)** | **+0.947** | **6.79** | **14.78** | **76.9%** | **1,836.8** | Reference |
| | `neural_dbn_meu` *(Secondary)* | **0 (10/10)** | +0.334 | **4.10** | **9.85** | **85.8%** | **1,895.5** | `-39.7%` vs pure |
| | `signal_matched_maxpressure` | 0 (10/10) | +1.043 | 37.24 | 73.20 | 12.0% | 1,447.8 | **`-81.8%`** (`p=0.0176`) |
| | `signal_human_realistic` | 0 (10/10) | +0.467 | 140.26 | 251.04 | 1.9% | 755.4 | **`-95.2%`** (`p=0.0176`) |

- **Pooled across all 30 zero-shot grid episodes**: Standalone `neural_dbn_pure` achieves **29/30 zero-collision episodes** (`20/20` on nominal `3×3` and `4×4` cities, `100.0%` completion) while cutting mean delay by **`-80.3%`** vs Max-Pressure, **`-88.0%`** vs Unsignalized Yield, **`-92.1%`** vs Fixed Signals, and **`-94.2%`** vs NGSIM-calibrated Human Signals (all `p_Holm = 1.68e-08`, Cliff's $\delta = -1.000$).

![Upstream Weaving Spacetime Comparison](assets/fig1_upstream_weaving_spacetime.png)

### 2. Causal DBN Ablations (Pooled `n = 30` Unseen Grid Episodes)

Corrupting the DBN structure or learned CPDs at test time on the exact same frozen policy causes immediate safety collapse, proving the DBN causally governs coordination:

| Variant | Total Colliding Pairs (`30` Eps) | Zero-Collision Episodes | Mean Delay (s) |
| :--- | :---: | :---: | :---: |
| **`neural_dbn_pure`** *(Full DBN)* | **1** | **29 / 30** | **7.75** |
| `ablation_empty_edges` ($E_t = \emptyset$) | **1,131** | 0 / 30 | 2.37 |
| `ablation_shuffled_parents` *(Permuted Parents)* | **484** | 0 / 30 | 5.43 |
| `ablation_uniform_cpd` *(Uniform CPDs, Pure)* | **162** | 7 / 30 | 8.37 |
| `neural_dbn_meu` *(Full DBN + MEU)* | **3** | **28 / 30** | **4.74** |
| `ablation_uniform_cpd_meu` *(Uniform CPDs + MEU)* | **10** | 22 / 30 | 6.89 (`+45.2%`) |

![Explicit DBN Structure and Posteriors](assets/fig2_dbn_structure_and_posteriors.png)

### 3. Zero-Shot Lightless Crosswalk Pedestrians (`unseen_grid3x3_asym`, `n = 10` Seeds)

| Policy | Veh / Ped Coll (0-Col Eps) | Veh Delay (s) | Veh Nonstop | Ped Wait (s) | Ped P95 (s) | Veh / Ped Comp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`neural_dbn_pure`** *(Primary)* | **2 / 4 (5/10)** | **8.00** | **61.6%** | **0.72** | **1.80** | **100.0% / 100.0%** |
| `neural_dbn_meu` *(Secondary)* | 16 / **0** (4/10) | 57.56 | 54.3% | 9.29 | 1.04 | 85.2% / 97.7% |
| `signal_matched_maxpressure_ped` | **0 / 0 (10/10)** | 88.84 | 9.1% | 19.94 | 84.41 | 86.7% / 97.8% |
| `signal_matched_fixed_ped` | **0 / 0 (10/10)** | 97.75 | 2.8% | 15.20 | 70.21 | 97.6% / 99.2% |
| `signal_human_realistic_ped` | **0 / 0 (10/10)** | 114.82 | 1.9% | 12.59 | 38.04 | 100.0% / 100.0% |
| `ablation_empty_edges` *(Pure)* | **174 / 131 (0/10)** | 2.12 | 100.0% | 0.62 | 1.34 | 100.0% / 100.0% |
| `ablation_uniform_cpd` *(Pure)* | **19 / 27 (0/10)** | 8.54 | 74.8% | 0.63 | 1.15 | 100.0% / 100.0% |

![Zero-Shot Crosswalk Pedestrian Comparison](assets/fig4_phase2_pedestrian_comparison.png)

### 4. Real-World Municipal Domain Transfer & Honest Limitations

> [!IMPORTANT]
> **Honest Zero-Shot Domain-Gap Disclosure (Full Breakdown in [`docs/RESULTS.md`](docs/RESULTS.md#4-suite-c--real-world-municipal-corridors--ngsim-human-driver-comparison))**
> - **Four Municipal Corridors (`20` Disjoint Windows Total)**: Evaluated strictly zero-shot (trained only on 1–2 lane procedural grids, zero safety shields, zero municipal fine-tuning) across **Salt Lake City (`saltlake2_udot`, 5-lane UDOT ATSPM)**, **Berlin-Adlershof (`berlin_doerpfeldstr`, DLR)**, **Cologne (`cologne8`, TAPAS)**, and **Ingolstadt (`ingolstadt7`, InTAS)**. While protected signals achieve `0/20` collisions at `55.34–136.31 s` pooled mean delay, zero-shot `neural_dbn_pure` (`14.67 s` delay) incurs **`299` colliding pairs (`1/20` clean windows)** and `neural_dbn_meu` (`10.59 s` delay) incurs **`151` pairs (`2/20` clean windows)**—concentrated in 5-lane saturated arterials (`saltlake2_udot`) and `<15 m` compound OSM stub clusters (`ingolstadt7`, min stub `0.2 m`). On moderate 2-lane `cologne8`, collisions drop to `9` (`pure`) and `8` (`meu`, `2/5` clean).
> - **Pedestrian Tail Safety**: On unseen 9-intersection pedestrian grids, standalone `neural_dbn_pure` slashes vehicle delay (`-91%` to `-93%`) and pedestrian wait (`-94%` to `-96%`) vs signals, but still exhibits `2` vehicle and `4` pedestrian collisions across 10 seeds (`5/10` clean); pure-DBN `neural_dbn_meu` reaches `0` pedestrian collisions at the cost of congestion/gridlock on busy seeds (`57.56 s` delay, `16` vehicle collisions).

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

- Core dependencies (`numpy`, `torch`, `scipy`, `matplotlib`, `pillow`, `sumolib`) install via pure Python wheels with **zero Eclipse SUMO binary requirement**.
- **Optional 3D Blender Cycles rendering**: Requires [Blender 4.x](https://www.blender.org/) on `PATH` (or via `--blender-bin`) and `ffmpeg` for MP4 encoding.

---

## Quickstart

```bash
# 1. Run the full verification test suite (physics, pedestrians, DBN, policy, training, eval, viz)
pytest

# 2. Generate procedural TRAIN/VAL datasets and train NeuralDBNUpdater
python -m nextgen.train.train_dbn \
  --epochs 16 --tbptt-steps 24 --lr 0.002 --seed 42

# 3. Train DBNWeavingPolicy via iterative DAgger + closed-loop MAPPO
python -m nextgen.train.train_policy \
  --dbn-checkpoint outputs/nextgen/models/dbn_updater_v22.pt \
  --dagger-rounds 4 --mappo-iters 40 --seed 42

# 4. Run zero-shot unseen city grids, calibration, real-world municipal, & pedestrian benchmarks
python -m nextgen.eval.benchmark \
  --suites A,B,C,D --workers 4 --n-boot 5000

# 5. Generate 300-DPI diagnostic figures (and optional Blender Cycles 3D renders)
python -m nextgen.viz.pipeline --skip-blender
```

### Short-block comparison

Run the supplemental comparison with the frozen v2.2 checkpoints on `experimental`:

```bash
python -m nextgen.eval.short_block \
  --dbn-checkpoint checkpoints/v2.2/dbn_updater_v22.pt \
  --policy-checkpoint checkpoints/v2.2/weaving_policy_v22.pt
```

The experiment compares the asymmetric 3×3 control to a grid with 40 m between
the first two columns of junctions instead of 110 m. The gap changes across all
three rows. Both layouts replay the arrivals and routes generated on the control
grid. The standalone DBN policy runs on seeds 5000–5009 by default. Results go to
`outputs/nextgen/short_block/results.json` and include per-seed collision, minimum
clearance, and mean delay differences (short-block minus control). To run just one
pair and save it separately, append `--seeds 5000 --output outputs/nextgen/short_block/seed5000.json`.
For heavier traffic, append `--arrival-rate 1.20 --output outputs/nextgen/short_block/heavy_traffic.json`.
Use seeds 5020–5029 for a replication, `--arm signal_matched_maxpressure` to run
the signal baseline on the same routes, and `--trace-dir` to save replay traces
and DBN snapshots for selected seeds.

---

## Repository Layout

```text
├── assets/                       # Curated publication renders & 300-DPI diagnostic figures
├── configs/
│   ├── networks/                 # Minimal grid3x3 .net.xml fixtures for sumolib loader tests
│   └── realworld/                # Municipal corridor manifests & NGSIM-calibrated human IDM JSON
├── docs/
│   ├── METHODS.md                # Physics engine, explicit DBN, policy, MEU, & training specification
│   └── RESULTS.md                # Full empirical record, paired statistics, & failure-mode analysis
├── nextgen/
│   ├── env/                      # 50 Hz physics: simulator, kinematics, geometry, obb, network, grid_builder,
│   │                             #   sumo_loader, demand, pedestrians, crosswalk, ped_demand
│   ├── dbn/                      # Explicit DBN: graph, dag, features, kinematics, cpd, neural_updater
│   ├── policy/                   # Control: weaving_policy, meu, coordinator
│   ├── baselines/                # Baselines: idm, signals (Max-Pressure/Fixed), unsignalized
│   ├── realworld/                # Real-world loaders: municipal corridors & NGSIM calibration
│   ├── data/                     # Disjoint splits registry & episode dataset generator
│   ├── train/                    # Training: train_dbn, train_policy, teacher, rewards, common
│   ├── eval/                     # Benchmarks: benchmark, runner, suites, worker, metrics, calibration,
│   │                             #   reporting, statistics
│   └── viz/                      # Figures & 3D cinema: pipeline, diagnostics_2d, phase2_zeroshot,
│                                 #   blender_bridge, blender_render, city_scene, camera_solver,
│                                 #   clip_renderer, hud_compositor, manifest, track_resample,
│                                 #   render_realworld_cinema
└── tests/
    └── nextgen/                  # Unit, physics, pedestrians, graph, DBN, policy, training, eval, & viz tests
```

---

## Citation

If you use this codebase or benchmark in your research, please cite:

```bibtex
@misc{emergent_dbn_swarm_2026,
  title  = {Emergent Dynamic Bayesian Network Coordination for Signal-Free Autonomous Vehicle Swarms},
  author = {Stanford CS 238 Project Contributors},
  year   = {2026},
  note   = {Version 2.2.0}
}
```
