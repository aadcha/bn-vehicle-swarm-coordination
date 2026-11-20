# Next-Generation Emergent DBN Vehicle Swarm Coordination — Architecture & Execution Plan

> **Course:** Stanford CS 238 (Decision Making Under Uncertainty) — Final Project  
> **Branch Strategy:** Preserve `main` completely untouched at `ce82d45`; archive current dirty working tree on `archive/v04-wip`; build cleanly on new branch `next-gen` from `main` inside a lean, modular `nextgen/` package.

---

## 1. Diagnosis of Previous Iterations (From Stage 0 Recon & Pre-Mortem Audit)

Our read-only reconnaissance and empirical SUMO 1.28.0 tests identified the exact root causes of unnecessary braking, hidden simulator bias, and DBN suppression in v0.3 / uncommitted v0.4:

1. **Five Stacked Heuristic Braking Layers**: Discrete Max-Sum (`maxsum.py`) → 1,852-LOC Priority-DAG Scheduler (`scheduler.py`) → Eco-Glide (`ecoglide.py`) → 7-Stage Safety Filter (`safety.py`) + Bilateral CBF-QP (`cbf_qp.py`) → SUMO overrides (`sumo_adapter.py`). Buffers were double- and triple-counted, while DBN influence was capped to `<= +0.35 s` so `independent_belief` ($E_t = \emptyset$) actually outperformed `neural_dbn` in v0.3/v0.4 ablations.
2. **Event-Specific Bloat**: Hardcoded rules for hills, wet rain, sirens, curb vans, jaywalkers, occlusion caution, and micro-platoon hacks cluttered every layer.
3. **Empirically Verified SUMO 1.28.0 Simulator Traps**:
   - `setSpeedMode(vid, 31)` silently kept all 5 SUMO speed/ROW/car-following overrides active; `speedMode = 0` conversely permits unphysical `+100 m/s²` jumps.
   - SUMO's `--collision.check-junctions true` is **100% blind** inside `type="unregulated"` junctions (a dead-center 0.57 m T-bone reports `0` SUMO collisions).
   - At `dt = 0.5 s` (6.95 m/step at 13.89 m/s), T-bone collisions **quantum-tunnel** undetected; legacy OBB checks also shrank vehicle dimensions by `-0.36 m` length / `-0.28 m` width and skipped mid-block checks.
4. **Real-World Dataset Integrity Caveats (Verified SHA-256 on Disk)**:
   - `ngsim_lankershim` and `ngsim_peachtree` are genuine 10 Hz empirical camera trajectories (good for calibrating realistic human driver behavior).
   - `berlin_doerpfeldstr`, `ingolstadt7`, and `cologne8` have genuine municipal networks, traffic signals, and calibrated demand flows (we must fix vType/departure issues and use independent time windows — no pseudo-replicated 10x identical cohorts).
   - `saltlake2_400sX200w` has genuine UDOT 5-minute turn counts, **but** its raw `.net.xml` `<tlLogic>` is RESCO's dummy 5 s RL action catalog with zero yellow phases — we will **never** cite that dummy catalog as a real UDOT signal plan; instead we pair the genuine UDOT arrival flows with a properly engineered valid NEMA signal baseline (3 s yellow + 1 s all-red clearance, 0 collisions).

---

## 2. Clean First-Principles Architecture (`nextgen/`)

All new code lives in a lean, uncluttered package `nextgen/` with zero imports from legacy `swarm/control/`, `swarm/dbn/`, or `swarm/env/sumo_adapter.py`. We selectively reuse only the standalone photorealistic Blender 4.x renderer (`swarm/viz/blender_export.py`, `swarm/viz/blender_render.py`, `scripts/render_blender_showcase.py`), verified manifests (`configs/realworld/`), and reference 2D geometry (`swarm/hil/dynamics_2d.py`).

```
nextgen/
├── env/               # Pure 2D continuous physics (50 Hz), exact unshrunk SAT OBB collisions,
│                      # procedural & sumolib .net.xml road loader, unbiased SHA-256 O-D demand,
│                      # Phase 2 crosswalk pedestrians
├── baselines/         # Apples-to-apples baselines in the SAME 2D engine:
│                      # Matched-Kinematics Fixed & Max-Pressure Signals (3s yellow + 1s all-red),
│                      # NGSIM-calibrated Realistic Human IDM + Signals, Unsignalized Stop/Yield
├── realworld/         # Verified NGSIM driver calibration + Berlin/Ingolstadt/Cologne/UDOT flow loaders
├── dbn/               # EXPLICIT CS 238 Dynamic Bayesian Network:
│                      # DAG structure (priority + Markov edges), explicit stochastic CPDs,
│                      # exact topological belief propagation, compact Neural DBN Updater (~100K params)
├── policy/            # Minimal-objective DBN-conditioned emergent weaving controller
│                      # (neural_dbn_pure + exact DBN-posterior MEU refinement, zero heuristic bloat)
├── data/              # Unbiased multi-topology dataset generator & prefix-causal dataset loader
├── train/             # Neural DBN probabilistic trainer + closed-loop emergent policy optimizer
├── eval/              # Zero-shot unseen city grid & real-world benchmarks, ablations, paired statistics
└── viz/               # Unscripted trace exporter -> Blender 4.x photorealistic 3D + 2D DBN diagnostics
```

### 2.1 Pure 2D Continuous Physics Engine (`nextgen/env/`)
- **Zero Simulator Interference**: Vehicles obey continuous 2D longitudinal + kinematic bicycle / path-tracking physics at $\Delta t_{\text{ctrl}} = 0.10\,\text{s}$ (10 Hz V2V & control) with $\Delta t_{\text{phys}} = 0.02\,\text{s}$ (50 Hz sub-stepping, max displacement $\le 0.30\,\text{m/substep}$). Zero hidden ROW overrides, zero teleports, strict acceleration/jerk/curvature/friction bounds enforced for every policy equally.
- **Zero-Tolerance Unshrunk 2D OBB Collisions**: Exact Separating Axis Theorem (SAT) signed bumper-to-bumper clearance evaluated across **all active vehicle pairs everywhere on the map** at **every 50 Hz substep**, with `shrink = 0.0 m`.
- **Unbiased Random O-D Routes & Fair Accounting**: Randomized origin-to-destination paths assigned at initialization. SHA-256-verified arrival manifests guarantee 100% cohort parity across every arm. Any spawn queue waiting time (`depart_delay`) is counted in total delay.

### 2.2 Explicit CS 238 Core: Neural-Updated Intersection DBN (`nextgen/dbn/`)
For each signal-free intersection $J$ and approaching/traversing vehicles $\mathcal{V}_J(t)$ broadcasting V2V state $o_i^t = (\text{pos}_i, v_i, \psi_i, a_i, \text{turn/route intent } \tau_i, d_{i,J}, \hat{\eta}_i)$:

1. **Explicit Latent DBN Structure $\mathcal{G}_t = (\mathcal{V}_J(t), E_t)$**:
   - The compact Neural DBN Updater $f_\phi$ predicts continuous crossing priority $\pi_i^t \in \mathbb{R}$ and pairwise interaction probabilities $\omega_{j \to i}^t = P_\phi(E_{j \to i}^t = 1 \mid E_{j \to i}^{t-1}, o^t, g_{ij}^t)$ for all geometrically conflicting or same-lane pairs.
   - Directed edges are strictly oriented along $\pi_j^t > \pi_i^t$, **guaranteeing a strict DAG** with zero crossing deadlocks, with explicit temporal Markov persistence $E_{t-1} \to E_t$.
2. **Explicit Discrete DBN Latent Variables & Stochastic CPDs ($\Theta_t$)**:
   - **Action / Intent State** $A_i^t \in \{\text{ACCEL}, \text{CRUISE}, \text{YIELD}, \text{BRAKE}\}$ ($4$ states) with explicit neural $4\times 4$ temporal transition CPD $P_\phi(A_i^t \mid A_i^{t-1}, o_i^t)$ and pairwise parent-child CPD $P_\phi(A_i^t \mid A_j^t, E_{j\to i}^t=1, g_{ij}^t)$.
   - **Arrival-Time-Shift Distribution** $T_i^t \in \{0, \dots, K-1\}$ ($K=7$ discrete offset bins around free-flow conflict ETA, from $-1.0\,\text{s}$ to $+4.0\,\text{s}$) with explicit neural transition & observation likelihoods.
   - **Conflict-Yield Posterior** $Y_i^t \in \{0, 1\}$ computed via Generalized Noisy-OR over topological parents $\text{Pa}_{\mathcal{G}_t}(i)$ using exact analytical 2D conflict-zone overlap probabilities $\sum_{k_i, k_j} b(T_i^t=k_i)\,b(T_j^t=k_j)\,\mathbb{I}[\text{2D conflict}]$.
3. **Exact Topological DAG Belief Propagation**:
   - At every control step, exact forward filtering + topological parent-to-child message passing computes normalized posteriors $b(A_i^t), b(T_i^t), P(Y_i^t)$, and pairwise expected conflict risk. Every DBN graph, CPD table, and posterior is inspectable and serializable.

### 2.3 Minimal-Objective Emergent Coordination (`nextgen/policy/`)
- **Objective**: Pure minimal reward — minimize travel time delay + heavy collision penalty (zero heuristic cushions, zero speed clamps, zero special-case event rules):
  $$r_i^t = -\Delta t \left(1 - \frac{v_i^t}{v_{\max,i}}\right) - \lambda_{\text{coll}}\,\mathbb{I}(\text{collision}_i^t)$$
- **Causal Coupling to DBN**: Vehicle $i$'s policy consumes ONLY its own kinematics and the **inferred DBN posteriors of its topological parents** $j \in \text{Pa}_{\mathcal{G}_t}(i)$ (weighted by $\omega_{j\to i}^t$).
- **Two Evaluated Policies**:
  1. `neural_dbn_pure`: Raw closed-loop learned Neural-DBN + continuous policy (no runtime safety filter at all).
  2. `neural_dbn_meu`: Exact CS 238 Maximum Expected Utility refinement using the DBN's own predicted collision risk $P_{\text{DBN}}(\text{collision}_i \mid a, \text{Pa}_{\mathcal{G}_t}(i))$ to pick the minimum-delay safe acceleration — zero heuristic cushions, still 100% causally dependent on DBN posteriors.

### 2.4 Strict Train / Validation / Zero-Shot Test Split
| Split | Topologies | Seeds | Purpose |
|---|---|---|---|
| **Train** | Procedural `1x1` single junction, `2x2` grid (100 m blocks), `2x3` asymmetric grid (90/140 m blocks, varied speeds) | `1000..1999` | Dataset generation, Neural DBN fitting, closed-loop policy optimization |
| **Val** | Procedural `2x2` (125 m blocks) & `2x3` (115 m blocks) | `2000..2099` | Model selection & early stopping |
| **Zero-Shot Test (Unseen Grids)** | Novel `3x3` asymmetric urban grid (110/160 m blocks, 9 intersections) & novel `4x4` city grid (130 m blocks, 16 intersections) | `5000..5019`, `6000..6009` | Primary unbiased zero-shot generalization benchmark (never touched during training/tuning) |
| **Real-World Flow Test** | Verified `berlin_doerpfeldstr`, `ingolstadt7`, `cologne8`, `saltlake2` UDOT counts (with valid NEMA signal), NGSIM human driver calibration | Disjoint real time windows | Real-world municipal flow & human driver comparison |

---

## 3. Stage-by-Stage Execution & Mandatory Honesty Audit Gates

Every stage MUST pass an independent read-only audit by `auditor` before advancing:

1. **Stage 1 — Branch Setup & Pure 2D Physics Engine (`nextgen/env/`)**
   - Archive dirty WIP on `archive/v04-wip`; create `next-gen` from untouched `main`; build physics, exact unshrunk 50 Hz SAT OBB collisions, network loaders, unbiased SHA-256 demand.
   - *Audit Gates*: `I-P1` (0% tunneling on sub-step shifted T-bones), `I-P2` (0 silent overrides), `I-P3` (strict kinematic feasibility), `I-R1` (100% cohort parity + depart-delay accounting), `main` untouched.
2. **Stage 2 — Fair Baselines & Real-World Flow Loaders (`nextgen/baselines/`, `nextgen/realworld/`)**
   - Implement Matched-Kinematics Fixed & Max-Pressure Signals (3 s yellow + 1 s all-red), NGSIM-calibrated Realistic Human IDM + Signals, Unsignalized Stop/Yield, and verified real-world topology/flow loaders.
   - *Audit Gates*: `I-B1` (kinematics-matched arm), `I-B2` (0 baseline collisions, valid yellow/all-red phases, no dummy RESCO 5 s plans), `I-R3` (disjoint real windows, no pseudo-replication).
3. **Stage 3 — Explicit Neural-Updated DBN & Dataset Pipeline (`nextgen/dbn/`, `nextgen/data/`, `nextgen/train/`)**
   - Build inspectable Intersection DBN + compact Neural DBN Updater; generate unbiased multi-topology dataset; train DBN updater with proper scoring rules.
   - *Audit Gates*: `I-D1` (bit-for-bit prefix causality), `I-D3` (held-out NLL/Brier/ECE beats unlearned & independent priors), `I-R2` (strict topology & seed disjointness).
4. **Stage 4 — Emergent Weaving Policy Optimization (`nextgen/policy/`, `nextgen/train/`)**
   - Train DBN-conditioned continuous weaving policy end-to-end on minimal `(delay + collision)` objective on training grids; build `neural_dbn_pure` and `neural_dbn_meu`.
   - *Audit Gates*: `I-D2` (non-trivial causal ablations: empty edges, uniform CPDs, shuffled posteriors measurably degrade safety/delay — zero DBN window-dressing), verify genuine upstream speed modulation.
5. **Stage 5 — Zero-Shot Unseen City Grid & Real-World Flow Benchmarks (`nextgen/eval/`)**
   - Run full paired benchmarks across unseen `3x3`/`4x4` grids and real-world municipal flows with bootstrap 95% CIs, Wilcoxon + Holm-Bonferroni, and full ablations.
   - *Audit Gates*: Zero cherry-picking, 100% pre-registered seeds, full honesty report of all metrics & edge cases.
6. **Stage 6 — Phase 2: Lightless Crosswalk Pedestrians**
   - Add realistic crosswalk pedestrian arrival flows & 50 Hz vehicle-pedestrian collision physics; add pedestrians cleanly as high-priority root nodes in the exact same Intersection DBN; benchmark against pedestrian-protected municipal signals.
   - *Audit Gates*: 0 vehicle-pedestrian and 0 vehicle-vehicle collisions, fair pedestrian crossing timings, smooth yielding without gridlock.
7. **Stage 7 — Unscripted Visual Verification (Blender 3D + 2D Diagnostics) & Final Report**
   - Export pre-registered unscripted zero-shot trajectories (Phase 1 weaving, side-by-side Municipal Signal vs Lightless DBN split-screen, Phase 2 car+pedestrian weaving) into Blender 4.x + 2D DBN/clearance diagnostics; visually inspect rendered frames & worst-case clearance moments.
   - *Audit Gates*: `I-V1` (unscripted pre-registered seeds, no smoothing/filtering), `I-V2` (exact `trace_sha256` binding to evaluation tables), full `pytest` pass, Mac CPU/RAM safety respected throughout.
