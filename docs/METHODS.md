# Architecture & Methodology

This document specifies the physical environment, explicit Dynamic Bayesian Network (DBN), neural belief updater, continuous weaving policy, Maximum Expected Utility (MEU) decision layer, training protocol, and zero-shot evaluation methodology implemented in `nextgen/`.

---

## 1. System Overview

The framework coordinates autonomous vehicles across **signal-free multi-intersection urban networks** (with and without crosswalk pedestrians) without traffic lights, stop signs, centralized slot reservations, or hand-coded safety shields. Every `0.10 s` (`10 Hz`) control tick, each conflict junction runs a compact explicit DBN whose conditional probability distributions (CPDs) and directed edge weights are predicted online by a neural updater (`NeuralDBNUpdater`), followed by exact topological belief propagation and decentralized longitudinal control (`DBNWeavingPolicy`).

```mermaid
flowchart LR
    subgraph SIM["50 Hz 2D Physics Engine (nextgen/env/)"]
        PHYS["Curvilinear-Bicycle Kinematics<br/>dt_phys = 0.02 s, Zero Hidden Overrides"]
        COLL["Zero-Shrinkage SAT OBB &<br/>Continuous Substep Collision Audit"]
        V2X["Causal V2V / Crosswalk V2X<br/>(R_comm = 90 m Horizon)"]
        PHYS --> COLL
        PHYS --> V2X
    end

    subgraph DBN["Explicit Intersection DBN (nextgen/dbn/)"]
        GRAPH["Unified Candidate Graph<br/>CONFLICT · FOLLOW · PEDESTRIAN"]
        UPD["NeuralDBNUpdater (155K params)<br/>Ego GRU + 2-Layer Edge-Aware GAT"]
        DAG["Strict Priority-Oriented DAG G_t<br/>Markov Edge Persistence ω_t"]
        BP["Exact Topological Belief Propagation<br/>b(A_i^t), b(T_i^t), Noisy-OR P(Y_i^t)"]
        V2X --> GRAPH --> UPD --> DAG --> BP
    end

    subgraph CTRL["Decentralized Weaving Control (nextgen/policy/)"]
        POL["DBNWeavingPolicy (109K params)<br/>Edge-Type-Separated Pooling<br/>Standalone neural_dbn_pure"]
        MEU["Optional Pure-DBN MEU Refinement<br/>neural_dbn_meu (λ=2.0, γ=0.60)"]
        BP --> POL
        POL -.->|"Optional Secondary"| MEU
    end

    POL -->|"Continuous a_i ∈ [a_min, a_max]"| PHYS
    MEU -.->|"Refined a_i*"| PHYS
```

---

## 2. Continuous 50 Hz 2D Physics Simulator (`nextgen/env/`)

All learned policies, ablations, and traffic-signal baselines execute inside the exact same pure-NumPy 50 Hz physics engine (`dt_phys = 0.02 s`, `dt_ctrl = 0.10 s`, 5 physics substeps per control tick):

- **Curvilinear-Bicycle Kinematics (`geometry.py`, `kinematics.py`, `simulator.py`)**: Vehicles follow smooth arc-length-parameterized route polylines spanning lanes and intersection movements. Commands are strictly longitudinal accelerations $a_i \in [a_{\min}, a_{\max}]$ subject to exact jerk bounds ($|j| \le j_{\max} = 4.0\text{ m/s}^3$), speed limits, and combined lateral-longitudinal friction-circle limits ($\mu_{\text{lat}} = 0.65$).
- **Zero Hidden Simulator Overrides**: The physics engine contains no hidden right-of-way rules, no implicit IDM car-following overrides, and no collision-avoidance clamping for autonomous policies. If a controller commands an unsafe acceleration, the vehicles collide.
- **Zero-Shrinkage Continuous Collision Auditing (`obb.py`, `crosswalk.py`, `pedestrians.py`)**: Every physics substep evaluates exact unshrunk 2D Oriented Bounding Box (OBB) Separating Axis Theorem (SAT) signed distance (`shrink = 0.0 m`, vehicle footprint `4.5 m × 1.85 m`) plus continuous golden-section substep interpolation to prevent high-speed tunneling. Crosswalk pedestrians are modeled as unshrunk circles (`radius = 0.35 m`) audited via exact OBB-to-circle signed distance.
- **Exogenous Demand & FIFO Entry Accounting (`demand.py`, `ped_demand.py`)**: Vehicle cohorts and pedestrian arrivals are deterministically generated per `(network, seed)` and hashed (`cohort_sha256`, `ped_cohort_sha256`) so every policy and baseline faces the exact same arrival stream. Vehicles unable to enter a congested fringe lane wait in a FIFO queue whose wait time is counted directly into trip delay.
- **Road Networks (`network.py`, `grid_builder.py`, `sumo_loader.py`)**: Supports both procedural urban grids (single- and multi-lane, symmetric and asymmetric block lengths) and real-world OpenStreetMap / SUMO `.net.xml` corridors imported via `sumolib`. Every geometric conflict node (`is_intersection` or `len(conflicts) > 0`, including Y-merges and splits) participates in the DBN.

---

## 3. Explicit Intersection Dynamic Bayesian Network (`nextgen/dbn/`)

At each conflict junction $J$ and control step $t$, `extract_candidate_graph` collects all approaching or in-junction vehicles within communication radius $R_{\text{comm}} = 90\text{ m}$ along their routes, plus active crosswalk pedestrians at $J$.

![Live Intersection DBN Conflict Arcs](../assets/hero_intersection_approach.png)

*Live directed DBN conflict dependencies ($\omega_{j\to i}^t$, cyan arcs) coordinating approaching vehicles at an unseen signal-free intersection (`seed=5010`, `1.20 veh/s`, `0` collisions).*

### 3.1 Graph Structure & Strict DAG Orientation (`graph.py`, `dag.py`, `features.py`, `kinematics.py`)

Three edge types capture all physical interactions within a single unified schema:

| Edge Type | Description | Orientation Rule |
| :--- | :--- | :--- |
| `CONFLICT` | Crossing, merging, or diverging movements with overlapping $\pm L/2$ extended swept-OBB `ConflictZone` intervals | Oriented from higher-priority parent $j$ to lower-priority child $i$ |
| `FOLLOW` | Same-approach, cross-stub, or midblock longitudinal car-following leaders | Strictly leader-to-follower (lane-monotone) |
| `PEDESTRIAN` | Crosswalk pedestrian intersecting a vehicle's movement via exact `CrosswalkConflictTable` geometry | Pedestrian is strictly an in-degree-0 root node ($\pi_{\text{ped}} = +\infty$) |

Each vehicle receives a kinematic priority anchor incorporating free-flow conflict ETA, waiting bonus, and physical point-of-no-return tiers (vehicles already inside the conflict box or within jerk-bounded stopping distance $d_{\text{stop}}$ receive hard precedence). The neural updater predicts a bounded residual $\Delta\pi_i \in [-3, +3]$, and `_resolve_fixed_precedence_dag` projects pairwise constraints via Kahn topological sorting to guarantee a strict directed acyclic graph (`assert_is_dag()`).

### 3.2 Discrete Latent Variables & Factorized CPDs (`cpd.py`)

Each node $i \in \mathcal{V}_J(t)$ carries three explicit, JSON-inspectable discrete latent variables:

- **Intent / Action Mode** $A_i^t \in \{\text{ACCEL}, \text{CRUISE}, \text{YIELD}, \text{BRAKE}\}$ ($K_A = 4$).
- **Arrival-Time-Shift Bin** $T_i^t \in \{0, \dots, 6\}$ ($K_T = 7$), representing discrete offsets $\Delta t \in \{-1.2, -0.5, 0.0, +0.6, +1.4, +2.6, +4.5\}\text{ s}$ relative to free-flow conflict arrival time.
- **Conflict-Yield State** $Y_i^t \in \{0, 1\}$, modeled via a **Generalized Noisy-OR** over active directed parents:

$$P(Y_i^t = 1 \mid \text{Pa}(i)) = 1 - (1 - \lambda_{0,i}^t) \prod_{j \in \text{Pa}(i)} \bigl(1 - \omega_{j\to i}^t \, p_{\text{ov}}(j, i)\bigr)$$

where $\lambda_{0,i}^t \in (0, 1)$ is the ego leak probability, $\omega_{j\to i}^t \in [0, 1]$ is the temporal Markov edge persistence probability updated from $\omega_{j\to i}^{t-1}$ via transition probabilities $(p_{01}, p_{11})$:

$$\omega_{j\to i}^t = (1 - \omega_{j\to i}^{t-1})\,p_{01} + \omega_{j\to i}^{t-1}\,p_{11},$$

and $p_{\text{ov}}(j, i)$ is the analytical conflict-interval overlap probability marginalized over the inferred arrival-time-shift posteriors $b(T_j^t)$ and $b(T_i^t)$.

### 3.3 Exact Topological Belief Propagation

Because $\mathcal{G}_t$ is guaranteed acyclic, `infer_dbn_posteriors` performs exact, differentiable single-pass inference in topological order:
1. Propagate previous-step beliefs $(b(A_i^{t-1}), b(T_i^{t-1}))$ through ego-only temporal transition CPDs $P(A_i^t \mid A_i^{t-1}, o_i^t)$ and $P(T_i^t \mid T_i^{t-1}, o_i^t)$, multiplied by ego observation likelihoods.
2. For each active parent $j \in \text{Pa}(i)$, incorporate pairwise CPDs `pair_A_cpd` $[E, 4, 4]$ and `pair_T_shift_cpd` $[E, 7, 7]$ weighted by edge probability $\omega_{j\to i}^t$.
3. Normalize all posteriors and compute exact Generalized Noisy-OR yield posteriors $P(Y_i^t = 1 \mid \text{Pa}(i))$.

Per-junction temporal caches (`DBNBeliefCache`) are maintained identically across training, evaluation, and runtime so multi-junction trajectories never thrash hidden states across adjacent intersections.

### 3.4 Neural DBN Updater (`neural_updater.py`)

`NeuralDBNUpdater` (`155,057` parameters; `d_model=64`, `n_heads=4`, `pair_hidden=48`) predicts the explicit DBN parameters online while strictly preserving DBN factorization:

1. **Ego Temporal Encoder**: Projects 23-dimensional per-node features (`NODE_FEAT_DIM = 23`) through an MLP and causal 1-layer `GRUCell` keyed strictly by agent ID.
2. **Ego-Only Local CPD Heads**: Predicts `temporal_A_cpd`, `temporal_T_cpd`, `obs_A_lik`, `obs_T_lik`, and `leak_yield` strictly from ego hidden state $h_i^t$ (zero neighbor leakage).
3. **Edge-Aware Multi-Head GAT**: Two permutation-equivariant `EdgeAwareGATLayer` blocks attend over symmetric candidate pairs with 22-dimensional edge features (`EDGE_FEAT_DIM = 22`) plus previous-step $\omega^{t-1}$.
4. **Graph-Coupled Structure & Pairwise CPD Heads**: Predicts priority residuals, Markov edge transition parameters $(p_{01}, p_{11})$, and stochastic row-normalized `pair_A_cpd` and `pair_T_shift_cpd` tables for both vehicle-vehicle and pedestrian-vehicle edges. Pedestrian root nodes are inferred by the same learned model with zero runtime belief overwrites.

---

## 4. DBN-Conditioned Weaving Policy & Pure-DBN MEU (`nextgen/policy/`)

`EmergentDBNCoordinator` (`coordinator.py`) orchestrates per-junction DBN inference, optional causal ablations, policy evaluation, and optional MEU action selection at each `10 Hz` control step.

### 4.1 Standalone Weaving Policy (`weaving_policy.py`)

`DBNWeavingPolicy` (`108,545` parameters) maps an agent's ego state and its DBN parents' inferred posteriors directly to a continuous longitudinal acceleration $a_i \in [a_{\min}, a_{\max}]$:

- **Strictly Causal Ego Vector (`30D`)**: Contains only ego kinematics ($v, v_{\max}, |a_{\min}|, d_{\text{stop}}$), 45 m static route-curvature lookahead (`v_cap_now`, `v_cap_ahead`, `dist_to_sharpest_curve`), and ego DBN posteriors $(b(A_i^t), b(T_i^t), P(Y_i^t))$ — zero raw neighbor state.
- **Strictly DBN-Gated Parent Messages (`34D`)**: Constructed exclusively for directed DBN parents $j \in \text{Pa}_{\mathcal{G}_t}(i)$, carrying $\omega_{j\to i}^t$, parent posteriors $(b(A_j^t), b(T_j^t))$, overlap probability $p_{\text{ov}}$, conflict distances $(d_{\text{enter}}, d_{\text{exit}})$, stopping margin, conflict subtype, and longitudinal follow kinematics. When `ablation="empty_edges"` sets $\omega_{j\to i}^t = 0$, every cross-agent message is identically zero bit-for-bit.
- **Edge-Type-Separated Pooling**: Separate $\omega$-gated attention and max-pooling branches aggregate `CONFLICT`, `FOLLOW`, and `PEDESTRIAN` parent messages so high-urgency pedestrian or crossing risks are never diluted by benign following edges.
- **Decoupled Actor & Critic Trunks**: Completely independent feature encoders prevent critic value spikes during reinforcement learning from corrupting actor representations.

### 4.2 Optional Pure-DBN Maximum Expected Utility (`meu.py`)

As a secondary inference-time decision layer (`neural_dbn_meu`), `select_meu_action` evaluates a compact grid of candidate accelerations $a \in [a_{\min}, a_{\max}]$ anchored at the policy mean $\mu_\theta$:

$$U(a) = \text{progress}(a) - \lambda_{\text{coll}} \, P_{\text{DBN}}(\text{coll}_i \mid a) - \gamma_{\text{dev}} \left(\frac{a - \mu_\theta}{a_{\text{scale}}}\right)^2 - w_{\text{eff}} \, a^2$$

where $P_{\text{DBN}}(\text{coll}_i \mid a)$ is computed strictly from single-vehicle 1D curvilinear rollout and the learned DBN posteriors $(b(T_j^t), b(A_j^t), \omega_{j\to i}^t)$ via Noisy-OR independence (`lambda_coll=2.0`, `gamma_dev=0.60`, `effort_weight=0.002`). There are zero analytical safety barriers, zero heuristic braking pads, and zero hardcoded stop rules.

---

## 5. Training & Strict Zero-Shot Split Protocol (`nextgen/data/`, `nextgen/train/`)

### 5.1 Disjoint Procedural Splits & Dataset Generation (`splits.py`, `dataset.py`)

Split disjointness is enforced programmatically at import and runtime (`assert_split_disjoint()`): zero topology overlap, zero geometry-signature overlap, and zero seed overlap across splits.

| Split | Topologies | Seed Range | Purpose |
| :--- | :--- | :---: | :--- |
| **`train`** | `train_grid1x1`, `train_grid2x2`, `train_grid2x3_asym`, `train_arterial_2lane` (2-lane), `train_grid2x2_short` (40/60 m) | `1000..1999` | DBN dataset generation, DAgger, and MAPPO training |
| **`val`** | `val_grid2x2_125`, `val_grid2x3_115`, `val_arterial_2lane_50` (2-lane) | `2000..2099` | Checkpoint selection, calibration checks, and ablations |
| **`zero_shot_test`** | `unseen_grid3x3_asym` (9 junctions), `unseen_grid4x4_city` (16 junctions) | `5000..5019`, `6000..6009` | Strictly held-out zero-shot evaluation (Suites A, B, D) |
| **Real-World Municipal** | `saltlake2_udot`, `berlin_doerpfeldstr`, `cologne8`, `ingolstadt7` | 5 disjoint windows (`W0..W4`) each | Zero-shot real-world municipal domain transfer (Suite C) |

### 5.2 Two-Stage Training (`train_dbn.py`, `train_policy.py`, `teacher.py`, `rewards.py`, `common.py`)

1. **DBN Training (`train_dbn.py`)**: Trained via Truncated Backpropagation Through Time (`tbptt_steps = 24`) over mixed behavioral, on-policy, and pedestrian `train` episodes (`40` episodes) using proper scoring rules on both vehicles and pedestrian roots: action NLL, time-bin NLL, yield BCE, precedence BCE, edge-interaction BCE (including `EDGE_TYPE_PEDESTRIAN`), and mild smoothness regularization.
2. **Policy Training (`train_policy.py`)**: With the trained `NeuralDBNUpdater` frozen, `DBNWeavingPolicy` is trained first via 3 rounds of iterative on-policy DAgger (with 3× asymmetric penalty on under-braking against a training-time-only DBN-grounded teacher that is never deployed at runtime), followed by 36 iterations of closed-loop MAPPO (`216` procedural episodes) using:
   - Minimal emergent reward: delay, collision penalty (`140` veh / `160` ped), soft clearance shaping, curve overspeed, jerk, and control effort.
   - Once-per-pair DAG-causal collision credit assignment, separate Actor/Critic optimizers, Welford running value-target normalization, proper timeout bootstrapping $V(s_T)$, annealed `log_std`, and KL early stopping.
   - Model selection strictly on held-out `val` (`mappo_iter_24`).

---

## 6. Evaluation Protocol, Baselines, & Causal Ablations (`nextgen/baselines/`, `nextgen/eval/`)

### 6.1 Apples-to-Apples Baselines

Every baseline executes in the identical 50 Hz physics engine on identical hashed arrival cohorts:
- **`signal_matched_maxpressure`**: Adaptive Max-Pressure traffic signals with protected phases (`3.0 s` yellow + `1.0 s` all-red) and kinematics-matched IDM vehicles (zero reaction delay, same acceleration/hull bounds as AVs).
- **`signal_matched_fixed`**: Fixed-cycle protected NEMA signals with kinematics-matched IDM vehicles.
- **`signal_human_realistic`**: Protected signals paired with an empirically calibrated human IDM driver (`reaction_delay = 0.40 s`, `desired_headway = 1.26 s`, calibrated strictly on FHWA NGSIM Lankershim Blvd Period 1 and validated out-of-sample on Period 2 and cross-city Peachtree St).
- **`unsignalized_yield`**: All-way stop / priority yield control without traffic signals.

### 6.2 Causal DBN Ablations

To verify that the explicit DBN structure and learned CPDs causally drive coordination (rather than acting as unused auxiliary features), every primary benchmark evaluates four structural ablations on the exact same frozen checkpoints:
- **`ablation_empty_edges`**: Sets all edge weights $\omega_{j\to i}^t = 0$ ($E_t = \emptyset$), zeroing all cross-agent parent messages.
- **`ablation_shuffled_parents`**: Deterministically deranges parent posteriors across agents within each junction.
- **`ablation_uniform_cpd`**: Replaces learned pairwise and temporal CPDs with uniform distributions while keeping the graph topology intact.
- **`ablation_uniform_cpd_meu`**: Same uniform-CPD corruption evaluated under the secondary MEU decision layer.

### 6.3 Benchmark Orchestration & Non-Parametric Paired Statistics (`benchmark.py`, `runner.py`, `suites.py`, `worker.py`, `metrics.py`, `calibration.py`, `reporting.py`, `statistics.py`)

All cross-policy comparisons use paired per-seed / per-window differences with exact two-sided Wilcoxon signed-rank tests, step-down Holm-Bonferroni family-wise error correction, seeded paired bootstrap 95% confidence intervals (`n_boot = 5,000`, `seed = 42`), and Cliff's $\delta$ effect sizes.
