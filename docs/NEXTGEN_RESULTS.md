# Next-Generation Emergent DBN Vehicle Swarm Coordination — Complete Results & Integrity Report

> **Course:** Stanford CS 238 (Decision Making Under Uncertainty) — Final Project  
> **Branch:** `next-gen` (clean greenfield `nextgen/` package; `main` preserved completely untouched at `ce82d456d6d6e2dabaca75b9b28171ba1d62496f`; prior WIP safely archived on `archive/v04-wip` at `23a96e8e`)  
> **Audit Status:** All 7 v2.0 stages (Stage 0 through Stage 7) and all 4 V2.1 upgrade milestones (V2.1-A Graph/DAG, V2.1-B Training, V2.1-C `n=10` Eval, V2.1-D 24.0 s Cinema Renders) independently audited **PASS** against strict falsifiable integrity gates (`I-P1..I-P3`, `I-R1..I-R3`, `I-D1..I-D3`, `I-B1..I-B2`, `I-V1..I-V2`).

---

## 1. Architecture Overview (`nextgen/`)

Every module in `nextgen/` was written from first principles with **zero imports from legacy `swarm/control/`, `swarm/dbn/`, or `swarm/env/sumo_adapter.py`** (AST-verified across the entire package; `swarm/viz/blender_render.py` is invoked read-only via `importlib` solely for 3D Metal Cycles rendering):

| Package | Responsibility | Key Design Guarantees |
|---|---|---|
| `nextgen/env/` | Pure 50 Hz (`dt_phys = 0.02 s`) 2D curvilinear-bicycle physics, zero-shrinkage (`shrink = 0.0 m`) SAT OBB + continuous substep golden-section collision auditing, procedural & `sumolib` `.net.xml` road loaders, SHA-256 exogenous O-D demand, and Phase 2 crosswalk pedestrians (`pedestrians.py`) | Zero hidden ROW/IDM simulator overrides (`I-P2`); 0% tunneling on 1 cm grazing T-bones up to 30 m/s (`I-P1`); hard velocity/accel/jerk/friction-circle bounds (`I-P3`); FIFO depart-delay accounting (`I-R1`); strict signal-plan validator rejecting zero-yellow/starved/conflicting plans (`I-B2`). |
| `nextgen/baselines/` & `nextgen/realworld/` | Apples-to-apples baselines running in the **same 50 Hz 2D physics engine**: Kinematics-Matched Fixed NEMA & Adaptive Max-Pressure Signals (`3.0 s` yellow + `1.0 s` all-red), NGSIM-calibrated Realistic Human IDM + Signals, Unsignalized Stop/Yield, and verified municipal/NGSIM loaders | `I-B1` kinematics-matched parity; `60/60` zero-collision real-world municipal windows; NGSIM human IDM calibrated strictly on Lankershim Period 1 (`08:30–08:36`) and validated out-of-sample on Period 2 & cross-city Peachtree (`72.5–72.9%` speed RMSE improvement). |
| `nextgen/dbn/` & `nextgen/data/` | **Explicit CS 238 Intersection Dynamic Bayesian Network**: strict priority-oriented DAG $\mathcal{G}_t = (\mathcal{V}_J(t), E_t)$ with temporal Markov edge persistence $E_{t-1} \to E_t$, discrete latents ($A_i^t \in \{0..3\}$ intent, $T_i^t \in \{0..6\}$ ETA-shift bins, $Y_i^t \in \{0,1\}$ Generalized Noisy-OR yield posterior), exact topological belief propagation, and compact `NeuralDBNUpdater` (`154,289` params) | Strict ego factorization, exact DAG acyclicity (`0` cycles), normalized stochastic CPDs (`max |sum - 1| <= 2.4e-7`), bit-for-bit prefix causality (`0.00e+00`, `I-D1`), and disjoint `TRAIN` / `VAL` / `ZERO_SHOT_TEST` splits (`I-R2`). |
| `nextgen/policy/` & `nextgen/train/` | Minimal-objective (`delay + collision`) DBN-conditioned continuous weaving controller (`DBNWeavingPolicy`, `61,988` params) + exact CS 238 Maximum Expected Utility refinement (`neural_dbn_meu`, `lambda_coll=100.0`, `gamma_dev=0.08`, `effort_weight=0.002`) | Zero heuristic braking shields, zero stop-line hard-stop rules, zero event hacks. Consumes ONLY ego kinematics and inferred DBN posteriors of topological parents; extends seamlessly to Phase 2 crosswalk pedestrians as high-priority DBN root nodes (`EDGE_TYPE_PEDESTRIAN`) with zero retraining. |
| `nextgen/eval/` & `nextgen/viz/` | Zero-shot multi-seed evaluator with paired Wilcoxon + Holm-Bonferroni + seeded bootstrap 95% CIs (`n_boot=5000`) + Cliff's delta; unscripted Blender 4.x Apple Metal Cycles 3D exporter (`0.00000000 m` exact knot pass-through) & 300-DPI 2D diagnostic figures | Full-bundle `trace_sha256` commitment (`metrics + collisions + frames`, `I-V2`), unscripted pre-registered `seed=5000` exports (`I-V1`), and honest full reporting of all zero-shot real-world failure modes. |

---

## 2. Stage 3 & Stage 4: DBN Probabilistic Calibration (`I-D3`) & Causal Ablations (`I-D2`)

### 2.1 Explicit Neural-Updated DBN Calibration (`dbn_updater_stage3.pt`, `154,289` params)
Trained strictly on procedural `TRAIN` topologies (`train_grid1x1`, `train_grid2x2`, `train_grid2x3_asym`, 18 episodes, 11 epochs, `457.3 s` wall time). Evaluated on held-out `VAL` (`val_grid2x2_125`, `val_grid2x3_115`, `21,685` action / `16,242` yield samples) and **zero-shot** on strictly unseen `unseen_grid3x3_asym` (`seeds 5000..5002`, zero retraining):

| DBN Variant | Held-Out `VAL` Comb. NLL | `VAL` Action NLL / Acc | `VAL` Time-Bin NLL / Acc | `VAL` Yield Brier / ECE | `VAL` Prec. Acc | Zero-Shot `3x3` Behavioral Comb. NLL | Zero-Shot `3x3` Yield Brier / ECE | Zero-Shot On-Policy `3x3` Comb. NLL / Yield ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`neural_dbn_full`** | **1.2895** | **0.4401 / 85.1%** | **0.6339 / 77.6%** | **0.0612 / 0.0311** | **97.17%** | **0.9631** | **0.0613 / 0.0318** | **1.1057 / 0.0271** |
| `neural_dbn_shuffled_parents` | 1.6524 | 0.5299 / 81.3% | 0.8477 / 72.0% | 0.0793 / 0.0424 | 97.17% | 1.2957 | 0.0790 / 0.0426 | 1.2534 / 0.0423 |
| `neural_dbn_empty_edges` | 2.2106 | 0.6666 / 75.6% | 1.1351 / 68.7% | 0.1016 / 0.0969 | 97.28% | 1.6656 | 0.1008 / 0.0902 | 1.1825 / 0.0474 |
| `unlearned_prior_dbn` | 3.3929 | 0.9785 / 65.1% | 1.9459 / 2.8% | 0.1542 / 0.1889 | 96.99% | 3.3508 | 0.1336 / 0.1724 | 3.2511 / 0.1552 |
| `neural_dbn_uniform_cpd` | 3.9977 | 1.3863 / 19.8% | 1.9459 / 2.8% | 0.2367 / 0.3059 | 97.22% | 4.0082 | 0.2417 / 0.3436 | 4.0268 / 0.4134 |

- **Speed**: `0.45–0.49 ms` per intersection-step on CPU (real-time budget = `100 ms`).
- **Independent Audit Check**: Also beat a standalone calibrated Ego-Only MLP (`VAL` comb. NLL `1.4461`, Yield Brier `0.0867`, ECE `0.0597`) on every metric.

### 2.2 Stage 4 Closed-Loop Policy & Causal DBN Ablations (`weaving_policy_stage4.pt`, `61,988` params)
Selected at MAPPO iteration 4 (`mappo_iter_4`; joint DBN fine-tuning was tested and rejected because frozen Stage 3 DBN yielded higher `VAL` score `0.8646` vs `-5.3465`). On the 12-episode held-out `VAL` suite:

| Policy / Ablation Arm | Collisions | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Upst. Mod (m) | Action L1 Δ (All / Interacting) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`neural_dbn_meu` (Full DBN + MEU)** | **0** | **+0.778** | **1.324** | **3.439** | **100.0%** | **66.2** | `0.000 / 0.000` |
| `meu_empty_edges` ($E_t = \emptyset$) | **92** | -1.850 | 0.527 | 1.056 | 100.0% | 0.0 | `0.373 / 0.517` |
| `meu_shuffled_parents` | **37** | -1.850 | 2.392 | 6.278 | 95.2% | 71.3 | `0.346 / 0.473` |
| `meu_uniform_cpd` | 0 | +0.216 | 3.274 (+2.47×) | 7.203 | 98.7% | 72.2 | `0.512 / 0.696` |
| `neural_dbn_pure` (No MEU) | 5 | -0.931 | 1.198 | 2.978 | 100.0% | 64.2 | `0.000 / 0.000` |
| `pure_empty_edges` | **92** | -1.850 | 0.533 | 1.065 | 100.0% | 0.0 | `0.315 / 0.436` |
| `pure_shuffled_parents` | **49** | -1.850 | 1.761 | 4.422 | 100.0% | 72.3 | `0.241 / 0.331` |
| `pure_uniform_cpd` | **43** | -1.850 | 5.274 | 12.340 | 96.9% | 72.0 | `0.565 / 0.763` |

- **Anti-Window-Dressing Proof (`I-D2`)**: Removing DBN edges collapses control completely (`92` collisions, `0.0 m` upstream modulation); shuffling parent posteriors causes `37–49` collisions; replacing learned CPDs with uniform distributions inflates delay `2.47×–4.40×` (`+0.51` to `+0.76` action L1 delta). Median `|a_meu - a_pure| == 0.000 m/s²` (`mean 0.063 m/s²`), confirming the learned DBN policy drives smooth upstream weaving (`66.2 m` ahead of stop-lines; `74.4 m` on pure crossing conflicts) while MEU provides surgical collision elimination.

---

## 3. Stage 5: Zero-Shot Unseen City Grid Benchmarks (Suite A)

Strictly zero-shot evaluation on never-seen multi-intersection topologies from `ZERO_SHOT_TEST` (`100%` SHA-256 cohort parity across all arms, `0` dropped seeds, `max_kinematic_violation <= 1.78e-12` across all 174 episodes):

### 3.1 `unseen_grid3x3_asym` (9 Intersections, `110/155 m × 120/145 m`, `0.80 veh/s`, Seeds `5000..5009`, `n=10`)

| Arm | Coll Pairs (0-col eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs DBN-MEU (95% Boot CI) | Holm $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`neural_dbn_meu`** | **0 (10/10)** | **+0.612** | **1.60** | **4.17** | **100.0%** | **100.0%** | **1741.1** | Reference | — |
| `neural_dbn_pure` | 17 (1/10) | -1.850 | 1.38 | 3.29 | 100.0% | 100.0% | 1743.3 | `+0.22 s` (`[+0.18, +0.27]`, `-1.70` cols) | `0.0156` |
| `signal_matched_maxpressure` | 0 (10/10) | +1.051 | 33.57 | 68.64 | 16.0% | 100.0% | 1294.3 | **`-31.97 s` (`-95.2%`)** `[-33.14, -30.83]` | **`0.0156`** |
| `unsignalized_yield` | 0 (10/10) | +1.363 | 51.81 | 89.23 | 0.0% | 100.0% | 1117.8 | **`-50.21 s` (`-96.9%`)** `[-52.85, -47.91]` | **`0.0156`** |
| `signal_matched_fixed` | 0 (10/10) | +0.692 | 86.10 | 161.61 | 4.0% | 100.0% | 841.9 | **`-84.50 s` (`-98.1%`)** `[-87.99, -80.87]` | **`0.0156`** |
| `signal_human_realistic` | 0 (10/10) | +0.479 | 115.37 | 210.07 | 2.3% | 100.0% | 697.1 | **`-113.77 s` (`-98.6%`)** `[-116.61, -110.71]` | **`0.0156`** |
| `ablation_empty_edges` | **229 (0/10)** | -1.850 | 0.71 | 1.61 | 100.0% | 100.0% | 1747.3 | `-22.90` cols/ep (`p_Holm=0.0380`) | `0.0156` |
| `ablation_uniform_cpd` | 0 (10/10) | +0.115 | 4.02 | 9.40 | 99.1% | 100.0% | 1708.3 | **`-2.42 s` (`-60.2%`)** `[-2.75, -2.10]` | **`0.0156`** |
| `ablation_shuffled_parents` | **83 (0/10)** | -1.850 | 2.64 | 6.54 | 95.7% | 100.0% | 1734.6 | **`-1.04 s` (`-39.3%`)**, `-8.30` cols/ep | **`0.0156`** |

### 3.2 High-Density Stress (`3x3`, `1.20 veh/s`, `n=5`, Seeds `5010..5014`) & Unseen `4x4` City (`16` Intersections, `1.00 veh/s`, `n=6`, Seeds `6000..6005`)

| Scenario | Arm | Coll Pairs (0-col eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Reduction vs Arm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`3x3` High-Density** (`1.20 veh/s`, `n=5`) | **`neural_dbn_meu`** | **0 (5/5)** | **+0.775** | **2.54** | **5.95** | **100.0%** | **100.0%** | **2751.9** | — |
| | `signal_matched_maxpressure` | 0 (5/5) | +0.577 | 46.47 | 88.72 | 10.3% | 100.0% | 1748.6 | **-94.5%** (`-43.93 s`) |
| | `unsignalized_yield` | 0 (5/5) | +0.587 | 88.53 | 161.97 | 0.0% | 100.0% | 1324.2 | **-97.1%** (`-85.99 s`) |
| | `signal_matched_fixed` | 0 (5/5) | +0.504 | 98.39 | 182.59 | 3.6% | 100.0% | 1157.3 | **-97.4%** (`-95.85 s`) |
| | `signal_human_realistic` | 0 (5/5) | +0.431 | 146.07 | 264.18 | 1.3% | 99.6% | 910.7 | **-98.3%** (`-143.53 s`) |
| **`4x4` City Grid** (`16` inter., `n=6`) | **`neural_dbn_meu`** | **0 (6/6)** | **+0.552** | **1.85** | **4.60** | **100.0%** | **100.0%** | **1905.2** | — |
| | `signal_matched_maxpressure` | 0 (6/6) | +1.045 | 36.60 | 71.33 | 12.4% | 100.0% | 1434.4 | **-94.9%** (`-34.76 s`) |
| | `unsignalized_yield` | 0 (6/6) | +1.554 | 54.01 | 90.19 | 0.0% | 100.0% | 1296.2 | **-96.6%** (`-52.16 s`) |
| | `signal_matched_fixed` | 0 (6/6) | +0.552 | 108.51 | 204.67 | 3.4% | 100.0% | 854.8 | **-98.3%** (`-106.66 s`) |
| | `signal_human_realistic` | 0 (6/6) | +0.467 | 136.92 | 242.76 | 2.5% | 99.5% | 732.0 | **-98.6%** (`-135.07 s`) |
| | `ablation_empty_edges` / `uniform_cpd` / `shuffled` | **176** / 0 / **57** | -1.85 / +0.13 / -1.85 | 0.92 / 4.49 / 2.90 | 2.01 / 9.51 / 7.17 | 100 / 98.9 / 96.5% | 100% | 1908 / 1870 / 1895 | `-58.8%` vs uniform, `-36.3%` vs shuffled |

- **Pooled Primary Zero-Shot Significance (`unseen_grid3x3_asym` + `unseen_grid4x4_city`, `n=16` episodes)**: `neural_dbn_meu` achieves **21/21 zero-collision episodes across all Suite A sub-suites (`0` collisions across `1,797` vehicles, `100.0%` nonstop, `100.0%` completion)**, with pooled delay reductions of **`-95.1%`** vs `signal_matched_maxpressure` (`-33.02 s`, 95% CI `[-34.32, -31.78]`, `p_Holm = 0.0002`, Cliff's $\delta = -1.000$), **`-98.2%`** vs `signal_matched_fixed`, **`-98.6%`** vs `signal_human_realistic`, and **`-59.6%`** vs `ablation_uniform_cpd` (`p_Holm = 0.0002`).

---

## 4. Phase 2: Lightless Crosswalk Pedestrians (Zero-Shot `unseen_grid3x3_asym`)

Pedestrians are modeled directly as **high-priority root nodes** (`EDGE_TYPE_PEDESTRIAN`) in the exact same Intersection DBN with **zero policy or DBN retraining**, evaluated zero-shot across 5 pre-registered seeds (`5000..5004`, `duration_s = 75.0 s`, `veh_rate = 0.75 veh/s`, `ped_rate = 0.15 ped/junction/s`, verified paired `(cohort_sha256, ped_cohort_sha256)` parity):

| Policy | Veh Delay (s, mean ± CI95) | Veh Nonstop | Ped Wait (s, mean ± CI95) | Ped P95 Wait (s) | Veh / Ped Collisions | Worst Clr (OBB / Ped m) | Completion (Veh / Ped) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`neural_dbn_meu` (Lightless DBN)** | **4.41 ± 0.63** | **87.1 ± 4.9%** | **0.61 ± 0.12** | **1.18** | **0 / 0** | **+0.451 / +0.608** | **100.0% / 100.0%** |
| `signal_matched_maxpressure_ped` | 56.32 ± 29.86 (`-92.2%`) | 8.6 ± 1.9% | 11.45 ± 5.14 (`-94.7%`) | 46.82 | 0 / 0 | +1.047 / +0.082 | 95.6% / 99.7% |
| `signal_matched_fixed_ped` | 90.91 ± 10.36 (`-95.2%`) | 3.5 ± 2.5% | 12.85 ± 1.81 (`-95.2%`) | 38.55 | 0 / 0 | +0.536 / +0.608 | 89.9% / 100.0% |
| `signal_human_realistic_ped` | 112.29 ± 6.86 (`-96.1%`) | 2.1 ± 2.7% | 12.89 ± 1.79 (`-95.3%`) | 38.61 | 0 / 0 | +0.473 / +0.608 | 78.9% / 100.0% |
| `ablation_empty_edges` (`I-D2`) | 0.70 ± 0.07 | 100.0% | 0.64 ± 0.09 | 1.48 | **85 / 84** | -1.850 / -1.273 | 100.0% / 100.0% |

- **Takeaway**: Adding crosswalk pedestrians seamlessly into the DBN yields **0 vehicle-vehicle and 0 vehicle-pedestrian collisions** across all 5 unseen 9-intersection episodes while cutting **vehicle delay by 92.2–96.1%** AND **pedestrian wait time by 94.7–95.3%** (`0.61 s` vs `11.45–12.89 s`, `1.18 s` p95 vs `38.55–46.82 s`) compared to collision-free pedestrian-protected traffic signals. Removing DBN edges (`ablation_empty_edges`) causes **85 vehicle and 84 pedestrian collisions**, proving genuine causal pedestrian-yielding via DBN edges.

---

## 5. Suite C: Real-World Municipal Flows & NGSIM Human Driver Comparison (`I-R3`)

### 5.1 NGSIM Empirical Human Driver Calibration (`configs/realworld/ngsim_human_idm_calibrated.json`)
Calibrated strictly on FHWA NGSIM Lankershim Blvd Period 1 (`08:30–08:36`, `180` episodes) and verified out-of-sample on Lankershim Period 2 (`08:47–08:52`, 11 min gap) and cross-city Peachtree St (Atlanta, GA):
- Calibrated parameters: `desired_headway_s = 1.2618 s`, `min_gap_m = 2.2487 m`, `a_max = 1.1733 m/s²`, `b_comf = 1.6241 m/s²`, `reaction_delay_s = 0.40 s`, `v_cruise_ratio = 0.9079`, `speed_noise_std = 0.0611`, `accel_noise_std = 0.1379`.
- Held-out trajectory fit: Lankershim P2 speed RMSE `1.24 m/s` (`-72.9%` vs constant-speed baseline), gap RMSE `4.19 m` (`-35.6%`); cross-city Peachtree speed RMSE `1.32 m/s` (`-72.5%`), gap RMSE `3.69 m` (`-46.1%`).

### 5.2 Disjoint Municipal Windows (`4` Cities × `5` Non-Overlapping Windows `W0..W4`, `n=20`)

| Municipal Dataset (Total Veh) | Arm | Coll Pairs (0-col win) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`saltlake2_udot`** (`930` veh, 2 inter., max 5 lanes/edge, UDOT counts + valid NEMA) | `neural_dbn_meu` *(zero-shot)* | **89** (0/5) | -1.850 | 5.65 | 15.15 | 85.2% | 100.0% | 2819.4 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.786 | 38.99 | 107.15 | 18.7% | 100.0% | 1965.1 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.532 | 81.11 | 227.82 | 10.2% | 89.2% | 1570.7 |
| | `signal_human_realistic` | **0 (5/5)** | +0.439 | 109.63 | 260.06 | 9.1% | 80.3% | 1413.5 |
| **`berlin_doerpfeldstr`** (`499` veh, 86 inter., 39 `<15m` stubs) | `neural_dbn_meu` *(zero-shot)* | **52** (0/5) | -1.850 | 5.34 | 11.68 | 93.2% | 99.2% | 961.9 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.533 | 40.57 | 97.36 | 21.0% | 93.0% | 879.2 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.529 | 62.27 | 183.74 | 18.1% | 84.5% | 797.7 |
| | `signal_human_realistic` | **0 (5/5)** | +0.443 | 92.41 | 221.62 | 24.4% | 74.7% | 704.8 |
| **`cologne8`** (`462` veh, 41 inter., max 2 lanes/edge) | `neural_dbn_meu` *(zero-shot)* | **27** (0/5) | -1.850 | 4.50 | 11.60 | 91.1% | 99.5% | 894.6 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.425 | 37.21 | 87.03 | 21.2% | 94.6% | 826.4 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.425 | 120.47 | 233.93 | 6.1% | 61.7% | 511.6 |
| | `signal_human_realistic` | **0 (5/5)** | +0.426 | 135.04 | 243.18 | 8.2% | 57.9% | 471.8 |
| **`ingolstadt7`** (`514` veh, 23 inter., 36 `<15m` stubs) | `neural_dbn_meu` *(zero-shot)* | **263** (0/5) | -1.850 | 16.50 | 38.74 | 64.3% | 98.9% | 980.9 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.367 | 93.52 | 199.56 | 8.6% | 75.2% | 720.0 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.359 | 143.71 | 251.49 | 2.2% | 57.6% | 555.2 |
| | `signal_human_realistic` | **0 (5/5)** | +0.271 | 167.91 | 269.42 | 2.2% | 48.8% | 466.1 |
| **Pooled All 20 Municipal Windows** | `neural_dbn_meu` *(zero-shot)* | **431** (0/20) | -1.850 | 8.00 | 19.29 | 83.4% | 99.4% | 1414.2 |
| | `signal_matched_maxpressure` | **0 (20/20)** | +0.367 | 52.57 | 122.77 | 17.4% | 90.7% | 1097.7 |
| | `signal_matched_fixed` | **0 (20/20)** | +0.359 | 101.89 | 224.25 | 9.2% | 73.3% | 858.8 |
| | `signal_human_realistic` | **0 (20/20)** | +0.271 | 126.25 | 248.57 | 11.0% | 65.4% | 764.0 |

*(Full per-city provenance, root-cause breakdowns, and paired statistics are recorded in `outputs/nextgen/eval/STAGE5_RESULTS.md`.)*

---

## 6. Honest Limitations, Domain Gaps & Open Next Steps (v2.1 Roadmap)

In keeping with our adversarial integrity standards, we document every observed edge case transparently without filtering:

1. **Suite C Zero-Shot Multi-Lane / Irregular OSM Domain Gap (`431` collisions across `20` municipal windows)**:
   - Because `dbn_updater_stage3.pt` and `weaving_policy_stage4.pt` were trained strictly on clean single-lane procedural grids (`1x1`, `2x2`, `2x3`), zero-shot transfer onto multi-lane / compound-cluster OSM SUMO networks fails safety in four specific ways:
     - *(a) Multi-lane arterial saturation (`saltlake2_udot`)*: up to `5` lanes/edge (`37` movements/junction) concentrating `~5×` training per-junction density into `A3`/`B3` (`59` crossing + `24` merging pairs).
     - *(b) Compound OSM multi-node clusters & `<5 m` stub lanes (`ingolstadt7`, `berlin_doerpfeldstr`, `cologne8`)*: `ingolstadt7` has `36` interior lanes `<15 m` (`min 0.20 m`), causing rapid sub-junction handoffs (`195/263` same-movement follow collisions, `147` in one cluster; `cologne8` with `0` `<5 m` stubs drops to just `1` pair on `W0` and `W4`).
     - *(c) Non-intersection Y-merge/split nodes (`is_intersection=False`)*: `EmergentDBNCoordinator` scopes DBNs to `network.intersections`, missing `5` non-intersection merge nodes in `ingolstadt7` (`17` pairs).
     - *(d) Sharp OSM vertex friction-circle clamp (`ingolstadt7:W0`)*: one `0.02 s` substep triggered the post-step friction clamp (`max_jerk_violation = 7.16 m/s³`, while `max_v_viol = 0.0`, `max_a_viol = 1.6e-14`, `max_fric_viol = 0.0`).
   - **Clear v2.1 Fix**: Include multi-lane (`2–4` lanes/approach), Y-merge/split nodes (`is_intersection=False` with `len(conflicts) > 0`), and short-stub (`10–30 m`) training topologies in Stage 3/4 training, plus multi-hop corridor-cluster grouping across `<15 m` stubs.
2. **Phase 2 Extreme `2×` Double-Stress Priority-Flip Edge Case**:
   - While Phase 2 achieved **0/0 collisions across 100% (`5/5`) zero-shot `unseen_grid3x3_asym` seeds** and `17/17` standard & high-density validation runs, 1 of 4 brand-new extreme `2×` double-stress runs during Stage 6 auditing (`val_grid2x3_115`, `seed=2015`, `veh=1.00/s`, `ped=0.30/j/s`) incurred `0` ped collisions (`+0.653 m`) but `2` veh-veh collisions when pedestrian-induced slowdowns inside `J_0_1` triggered a priority flip in the frozen Stage 3 `NeuralDBNUpdater`.
   - **Clear v2.1 Fix**: Add pedestrian-aware joint Stage 3/4 fine-tuning with priority hysteresis once a vehicle has entered a junction box.
3. **Stage 5 vs Stage 7 `signal_human_realistic` Horizon Note (`unseen_grid3x3_asym`, `seed=5000`)**:
   - Both runs share the exact same `cohort_sha256` (`62386bee...`) and identical physics during the entire rendered `[86.5 s, 98.5 s]` split-screen window. Stage 5 used `max_time_s = 420 s` (`nextgen/eval/benchmark.py:180`; `3659` frames, `mean_delay = 118.29 s`, `trace_sha256 = ebbe7c72...`), whereas Stage 7 capped trace capture at `max_time_s = 270 s` (`nextgen/viz/run_stage7_viz.py:173`; `mean_delay = 114.62 s` lower bound, `trace_sha256 = ba03d4e1...`). `neural_dbn_meu` (`114fac81...`) and `signal_matched_maxpressure` (`eabcfa3a...`) finished well before `270 s` and match **bit-for-bit** across Stage 5 and Stage 7.

---

## 7. Unscripted Visual Artifacts & Cryptographic SHA-256 Registry (`I-V1`, `I-V2`)

All Blender 4.x Apple Metal Cycles renders (`1280×720`, `24 fps`, `288 frames`, `samples=24`, OIDN GPU denoised, `max_pos_err_m = 0.00000000 m`) and 300-DPI 2D diagnostic figures were generated directly from raw pre-registered `unseen_grid3x3_asym` `seed=5000` traces with zero smoothing or filtering:

| Artifact | Path | Verified SHA-256 | Bound Simulation Metrics |
|---|---|---|---|
| Stage 3 DBN Checkpoint | `outputs/nextgen/models/dbn_updater_stage3.pt` | `be89a364c53e6a0c661dd74c0c75c52cdf99898c2d109a11a0058867a051c87d` | `154,289` params; `VAL` comb NLL `1.2895`, Yield ECE `0.0311` |
| Stage 3 Dataset Manifest | `outputs/nextgen/datasets/manifest.json` | `4a5f939bc28ef979d0d9c530a25805c6627c3014618ca7aa9ebe2fb6f3eef8f0` | Disjoint `TRAIN`/`VAL`/`ZERO_SHOT_TEST` |
| Stage 4 Policy Checkpoint | `outputs/nextgen/models/weaving_policy_stage4.pt` | `6cee7a8cee1b4261a042555f69711a27fbcc950dd0043b50a0e858737f99bdc5` | `61,988` params; `VAL` `0` cols, `+0.778 m`, `1.324 s` delay |
| Stage 4 Policy Metadata | `outputs/nextgen/models/weaving_policy_stage4_meta.json` | `d06d655bf3f2e3220ff1c1e6ecce27f1f6a7f8c8b4a1febd81c7f9288096a0ba` | Full 8-arm causal ablation ledger |
| Stage 5 Benchmark JSON | `outputs/nextgen/eval/stage5_benchmark_results.json` | `20980a43f6912619090013c62bebc02a9b4e011c8616699398080cf6e8bb8095` | Suites A/B/C full raw & paired stats |
| Stage 5 Markdown Report | `outputs/nextgen/eval/STAGE5_RESULTS.md` | `26d82fb52e628c4bb4f7453007522203776c3ecf0e32496ae6a89543c02432dd` | Full Suite A/B/C tables |
| Phase 2 Zero-Shot JSON | `outputs/nextgen/viz/phase2_zeroshot_results.json` | `14452e4f7692dafeee4dd6e9bf3d8eda05a4b5420d3ca66c58183f5e679d0b61` | 5 seeds × 5 arms, `0/0` cols for DBN + all 3 signal baselines |
| Stage 7 Viz Manifest | `outputs/nextgen/viz/viz_manifest.json` | `0af08e28fe2a70a4a2f3fbb44bb653a02ded0aeb8c72dafce7ec9b309184cc43` | Complete trace-to-render hash bindings |
| Blender Clip 1 (Phase 1 Weave) | `outputs/nextgen/viz/blender/phase1_dbn_weave.mp4` | `ecc359fb34e20a86da7a7f1222a817dc4db87ff4598ed8079d56abec49ec0dc4` | `J_0_2` `[70.5, 82.5s]`, `trace=114fac81...`, `0` cols, `+0.799 m`, `1.65 s` |
| Blender Clip 2 (Split-Screen) | `outputs/nextgen/viz/blender/phase1_signal_vs_dbn_split.mp4` | `01f5741137123d73640887cf06c2bae5d9c396b4dea7bb11bd73b60e87a01660` | `J_2_0` `[86.5, 98.5s]`, `cohort=62386bee...`: Human `114.62 s` vs DBN `1.65 s` |
| Blender Clip 3 (Phase 2 Peds) | `outputs/nextgen/viz/blender/phase2_pedestrian_weave.mp4` | `b27f4cc94e0b255702b30fed8fd3dd6a8a6bf04d261422453670a510e39fba28` | `J_1_0` `[71.0, 83.0s]`, `trace=36fc0ba7...`, `0/0` cols, `4.02 s` veh / `0.55 s` ped |
| Figure 1 (Spacetime Weaving) | `outputs/nextgen/viz/figures/fig1_upstream_weaving_spacetime.png` | `8ceb1716c61751cbda0c34542627e1f0edcd8c279d6c675bd906bf68f4fa0a8a` | `J_0_2`, `[48.9, 84.9s]`, DBN vs Max-Pressure vs Human |
| Figure 2 (DBN DAG & Posteriors) | `outputs/nextgen/viz/figures/fig2_dbn_structure_and_posteriors.png` | `52f85e2c3cbfb361ad23e836571a41e4ca7fdf8e1b29f79c514989c937bad2cd` | Live DAG, $\omega \cdot p_{\text{ov}}$, $b(T_i)$, $P(Y_i)$ |
| Figure 3 (50 Hz Clearance Audit) | `outputs/nextgen/viz/figures/fig3_worst_case_clearance_audit.png` | `98ba2124c7a88a6c74dc97c3241e25b54fca28e981ff7f496ccadb7381716863` | Worst-case 50 Hz unshrunk clearance (`+0.799 m` P1, `+0.723 m` P2) |
| Figure 4 (Phase 2 Comparison) | `outputs/nextgen/viz/figures/fig4_phase2_pedestrian_comparison.png` | `dad564665a5407802b1176eed8d3fbabee6249a5bd26896fc7074cd21f749f3a` | 5-seed Phase 2 delay, ped wait, nonstop, & collisions |

---

## 8. Exact Reproducibility Commands

All commands run safely on Apple Silicon Macs with capped CPU threads (`<= 4` workers/threads):

```bash
# 1. Run full integrated test suite across all 7 nextgen modules
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/pytest tests/nextgen/ -v

# 2. Generate TRAIN/VAL DBN datasets & train Stage 3 NeuralDBNUpdater
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.train.train_dbn \
  --epochs 11 --tbptt-steps 24 --lr 0.0022 --seed 42

# 3. Train Stage 4 DBNWeavingPolicy via minimal-objective MAPPO
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.train.train_policy \
  --dbn-checkpoint outputs/nextgen/models/dbn_updater_stage3.pt \
  --warmstart-epochs 18 --mappo-iters 14 --seed 42

# 4. Run Stage 5 Zero-Shot Unseen City Grid & Real-World Municipal Benchmarks (Suites A, B, C)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.eval.benchmark \
  --suites A,B,C --workers 4 --n-boot 5000

# 5. Run Stage 7 Unscripted Blender 3D Renders (Apple Metal Cycles) + 2D Figures + Phase 2 Zero-Shot Suite
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.viz.run_stage7_viz \
  --samples 24 --fps 24 --clip-duration-s 12.0 --res-x 1280 --res-y 720
```

---

## 9. V2.1 Principled Upgrade Results (`v2.0 → v2.1`)

> **V2.1 Audit Status:** All four V2.1 milestones (V2.1-A Graph/DAG/Curvature, V2.1-B Procedural Multi-Lane/Pedestrian Training, V2.1-C Unified `n=10` Zero-Shot Evaluation, and V2.1-D 24.0 s Blender 4.5 Cinema Renders) independently audited **PASS** against `I-P1..I-P3`, `I-R1..I-R3`, `I-D1..I-D3`, `I-B1..I-B2`, and `I-V1..I-V2`. Every metric below is extracted programmatically from `outputs/nextgen/eval_v21/v21_benchmark_results.json`, `outputs/nextgen/models/{dbn_updater_v21,weaving_policy_v21}_meta.json`, and `outputs/nextgen/viz_v21/viz_v21_manifest.json`.

### 9.1 Five Principled V2.1 Upgrades (Zero City/Topology Hacks, Zero Architecture Bloat)

1. **All Geometric Conflict Nodes Join the Intersection DBN** (`nextgen/env/network.py`, `simulator.py`, `coordinator.py`): Added `RoadNetwork.conflict_junctions` (`is_intersection or len(conflicts) > 0`, keeping `network.intersections` backward-compatible) so non-intersection Y-merges and splits run inside the exact same DBN.
2. **Physical `R_comm = 90 m` Multi-Junction V2V Horizon & Cross-Stub Route Leaders** (`simulator.py`, `graph.py`, `coordinator.py`): Added causal `UpcomingJunctionRef` projection along each vehicle's route within `90 m`, per-junction `DBNBeliefCache` (eliminating multi-junction GRU/`b_T` cache thrashing), and forward multi-segment causal leader scanning across `lane -> movement -> <15 m stub -> next movement` (strictly DBN-gated, zero bypass under `empty_edges`).
3. **Kinematic Point-of-No-Return Priority DAG & Causal Curvilinear MEU** (`graph.py`, `meu.py`): Exact physical stopping-distance precedence (`d_enter <= 0` inside-box Tier 1, `d_enter <= d_stop` committed Tier 2) enforced via acyclic Kahn projection (`_resolve_fixed_precedence_dag`, `assert_is_dag()` guaranteed, pedestrian roots strictly in-degree 0), paired with cached per-knot movement speed ceilings `v_cap_mov(s)` and causal in-zone parent exit-delay bounds in MEU.
4. **Procedural Multi-Lane / Short-Block / Pedestrian Training + DAgger DBN Refit + Minimal-Objective MAPPO** (`network.py`, `splits.py`, `dataset.py`, `train_v21.py`): Extended `build_grid_network(..., lanes_per_direction=1|2)` (bit-for-bit identical at `1`), added purely procedural `train_arterial_2lane`, `train_grid2x2_short`, and `val_arterial_2lane_50` splits (zero contact with `ZERO_SHOT_TEST` or municipal cities, `I-R2`), refit the exact `154,289`-param `NeuralDBNUpdater` (`dbn_updater_v21.pt`, epoch `7`, `26` mixed offline+on-policy+pedestrian `TRAIN` episodes: held-out `VAL` on-policy comb NLL `2.1753 -> 1.3207`, `VAL` ped comb NLL `3.1206 -> 1.6202`), and fine-tuned the exact `61,988`-param `DBNWeavingPolicy` (`weaving_policy_v21.pt`, `mappo_iter_6`, strictly on `VAL`: 2-lane arterial `VAL` `neural_dbn_meu` delay `3.46 -> 2.79 s`, `0` cols; `pure` 2-lane cols `15 -> 6`; `pure` ped cols `29 -> 8`).
5. **5-Point OSM Curvature Hardening, Unified `420 s` `n=10` Evaluation & 24.0 s Cinema 4.5 Renders** (`network.py`, `simulator.py`, `benchmark.py`, `statistics.py`, `blender_bridge.py`, `blender_render.py`, `run_stage7_viz.py`): Widened `RouteGeometry.speed_limit_profile` curvature envelope to 5 knots (`±2`) + symmetric single-vehicle friction-jerk release check, upgraded closed-loop evaluation to unified `max_time_s = 420.0 s` and `n=10` across all Suite A & Suite D scenarios (`380` total episodes, full-precision exact Wilcoxon/Holm), and rendered 4 unscripted `24.0 s` (`576`-frame, `1280×720`, `24 fps`) Apple Metal Cycles videos with AgX cinema grading, multi-angle corridor overview, and live trace-grounded HUDs.

### 9.2 Suite A (`v2.0 → v2.1`): Zero-Shot Unseen Grids (`n=10` × 3 = 30 Episodes, `2,715` Vehicles)

| Scenario / Arm | v2.0 Coll (0-col eps) | v2.1 Coll (0-col eps) | v2.0 Min Clr (m) | v2.1 Min Clr (m) | v2.0 Delay (s) | v2.1 Delay (s) | v2.0 Nonstop | v2.1 Nonstop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unseen_grid3x3_asym` / **`neural_dbn_meu`** | 0 (10/10) | **0 (10/10)** | +0.612 | **+0.710** | 1.60 | **1.86** | 100.0% | **100.0%** |
| `unseen_grid3x3_asym` / `neural_dbn_pure` | 17 (1/10) | 2 (9/10) | -1.850 | -1.594 | 1.38 | 2.22 | 100.0% | 100.0% |
| `unseen_grid3x3_asym_high_density` / **`neural_dbn_meu`** | 0 (5/5) | **0 (10/10)** | +0.775 | **+0.281** | 2.54 | **2.95** | 100.0% | **99.9%** |
| `unseen_grid3x3_asym_high_density` / `neural_dbn_pure` | 28 (0/5) | 8 (6/10) | -1.850 | -1.850 | 1.91 | 3.47 | 100.0% | 99.5% |
| `unseen_grid4x4_city` / **`neural_dbn_meu`** | 0 (6/6) | **0 (10/10)** | +0.552 | **+0.724** | 1.85 | **2.17** | 100.0% | **100.0%** |
| `unseen_grid4x4_city` / `neural_dbn_pure` | 13 (1/6) | 2 (8/10) | -1.850 | -1.850 | 1.65 | 2.53 | 100.0% | 100.0% |

- **V2.1 Suite A Significance (`n=30` pooled across all 3 unseen grids, `2,715` vehicles, `100%` `cohort_sha256` parity)**: `neural_dbn_meu` achieves **30/30 zero-collision episodes (`0` pairs)**, `99.9–100.0%` nonstop, `100.0%` completion, and `max_kinematic_violation = 1.78e-12`, cutting delay by **`-94.1%`** vs `signal_matched_maxpressure` (`-37.01 s`, 95% CI `[-39.33, -34.96]`), **`-96.4%`** vs `unsignalized_yield` (`-62.54 s`), **`-97.6%`** vs `signal_matched_fixed` (`-95.92 s`), and **`-98.3%`** vs `signal_human_realistic` (`-131.44 s`), all with exact two-sided Wilcoxon `p_raw = 1.86e-09`, `p_Holm = 9.31e-09`, Cliff's $\delta = -1.000$.
- **Raw Policy (`neural_dbn_pure`) & Causal Ablations (`I-D2`, `n=20` pooled primary `3x3 + 4x4`)**: Raw `neural_dbn_pure` without MEU improved from `2/21` (`58` pairs) to **`23/30` zero-collision episodes (`12` pairs)** across all 3 unseen grids. Removing DBN edges (`ablation_empty_edges`) collapses to **`232` (`3x3`) + `312` (`4x4`) = `544` colliding pairs** (`p_Holm = 0.0007`); shuffling parents (`ablation_shuffled_parents`) causes **`80` + `102` = `182` colliding pairs** (`p_Holm = 0.0007`); uniform CPDs (`ablation_uniform_cpd`) inflate delay so `neural_dbn_meu` saves `-52.6%` (`-2.23 s`, `p_Holm = 1.53e-05`).

### 9.3 Suite B (`v2.0 → v2.1`): Zero-Shot DBN Calibration (`I-D3`, `unseen_grid3x3_asym`, Seeds `5000..5002`)

| Regime / Metric | v2.0 `full` | v2.0 `empty_edges` | v2.1 `full` | v2.1 `empty_edges` | v2.1 `shuffled` | v2.1 vs v2.0 `full` Δ |
|---|---:|---:|---:|---:|---:|---:|
| Behavioral — Combined NLL | 0.9631 | 1.6656 | 1.2679 | 1.5300 | 1.4189 | +0.3048 |
| Behavioral — Time-Bin NLL | 0.4396 | 0.8399 | 0.5207 | 0.7128 | 0.6233 | +0.0811 |
| Behavioral — Action NLL | 0.3199 | 0.4398 | 0.3356 | 0.3818 | 0.3632 | +0.0157 |
| Behavioral — Yield Brier | 0.0613 | 0.1008 | 0.1362 | 0.1450 | 0.1435 | +0.0748 |
| Behavioral — Yield ECE | 0.0318 | 0.0902 | 0.0298 | 0.0432 | 0.0455 | -0.0020 |
| On-Policy MEU — **Combined NLL** | 1.1057 | 1.1825 | **0.8105** | 0.8996 | 0.8912 | **-0.2952** |
| On-Policy MEU — **Time-Bin NLL** | 0.6367 | 0.6047 | **0.3344** | 0.3815 | 0.3861 | **-0.3023** |
| On-Policy MEU — Action NLL | 0.3140 | 0.3240 | 0.2032 | 0.2211 | 0.2153 | -0.1107 |
| On-Policy MEU — Yield Brier | 0.0430 | 0.0541 | 0.0812 | 0.0896 | 0.0877 | +0.0381 |
| On-Policy MEU — Yield ECE | 0.0271 | 0.0474 | 0.0369 | 0.0236 | 0.0345 | +0.0097 |

- **On-Policy Covariate-Shift Closure (`16/16` `I-D3` Gates PASS)**: In v2.0, on-policy `Time-Bin NLL` (`0.6367`) trailed `empty_edges` (`0.6047`) due to behavioral-only training. After V2.1-B DAgger refitting, zero-shot on-policy `Combined NLL` dropped from `1.1057` to **`0.8105`** (`-26.7%`) and `Time-Bin NLL` dropped from `0.6367` to **`0.3344`** (`-47.5%`), strictly beating both `empty_edges` (`0.3815`) and `shuffled_parents` (`0.3861`) at `0.473 ms`/step.

### 9.4 Suite C (`v2.0 → v2.1`): Zero-Shot Real-World Municipal Flows (All 4 Cities × 5 Disjoint Windows, `n=20`)

| Municipal Benchmark (`neural_dbn_meu`) | v2.0 Coll (0-col win) | v2.1 Coll (0-col win) | Coll Δ | v2.1 Min Clr (m) | v2.0 → v2.1 Delay (s) | v2.0 → v2.1 Nonstop | v2.1 Comp | v2.0 → v2.1 Max Kin Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`saltlake2_udot`** | 89 (0/5) | **1 (4/5)** | **-88 (-98.9%)** | -0.022 | 5.65 → 6.82 | 85.2% → 79.3% | 100.0% | `1.78e-12` → **`1.78e-12`** |
| **`berlin_doerpfeldstr`** | 52 (0/5) | **1 (4/5)** | **-51 (-98.1%)** | -0.667 | 5.34 → 5.93 | 93.2% → 95.2% | 100.0% | `1.86e-12` → **`1.86e-12`** |
| **`cologne8`** | 27 (0/5) | **0 (5/5)** | **-27 (-100.0%)** | +0.099 | 4.50 → 4.35 | 91.1% → 97.0% | 100.0% | `1.78e-12` → **`1.78e-12`** |
| **`ingolstadt7`** | 263 (0/5) | **13 (0/5)** | **-250 (-95.1%)** | -1.850 | 16.50 → 20.93 | 64.3% → 77.9% | 100.0% | `7.16e+00` → **`1.78e-12`** |
| **Pooled (`n=20` windows)** | **431 (0/20)** | **15 (13/20)** | **-416 (-96.5%)** | -1.850 | **8.00 → 9.51** | **83.4% → 87.4%** | **100.0%** | **`7.16e+00` → `1.86e-12`** |

- **Zero-Shot Real-World Breakthrough (`-96.5%` Collisions, `60/60` Signal Baseline Parity)**: Zero-shot real-world collisions dropped from **`431` (`0/20` clean windows)** to **`15` (`13/20` zero-collision windows)** with **`100.0%` vehicle completion** and **`max_kinematic_violation <= 1.86e-12`** across all 80 municipal runs (including `ingolstadt7`: `7.16e+00 -> 1.78e-12`). On **`cologne8`** (41 intersections, TAPAS real morning rush), `neural_dbn_meu` achieves **`0` collisions across all `5/5` disjoint windows** (`min_obb_clr = +0.099 m`, `100.0%` completion) while cutting mean delay from `37.33 s` (Max-Pressure, `-88.3%`) and `145.27 s` (Realistic Human, `-97.0%`) to **`4.35 s`**. Pooled across all 20 municipal windows (`60/60` zero-collision signal baselines), `neural_dbn_meu` reduces delay by `-82.8%` vs Max-Pressure (`-45.65 s`), `-91.3%` vs Fixed (`-99.66 s`), and `-93.0%` vs Human (`-126.66 s`, all `p_Holm = 5.72e-06`).

### 9.5 Suite D (`v2.0 → v2.1`): Zero-Shot Phase 2 Crosswalk Pedestrians (`unseen_grid3x3_asym`, `n=10`, `420 s`)

Pre-registered `unseen_grid3x3_asym` seeds `5000..5009` (`n=10`, `duration=75.0 s`, `max_time_s=420.0 s`, `veh_rate=0.75/s`, `ped_rate=0.15/j/s`, `561` vehicles + `987` pedestrians, `100%` `(cohort_sha256, ped_cohort_sha256)` parity):

| Arm | Veh / Ped Coll (0-col eps) | Min Veh / Ped Clr (m) | Veh Delay (s) | Veh Nonstop | Veh Comp | Ped Wait (s) | Ped P95 (s) | DBN-MEU vs Arm Veh / Ped Δ (`p_Holm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`neural_dbn_meu`** | **0 / 0 (10/10)** | **+0.107 / +0.373** | **4.59** | **87.6%** | **100.0%** | **0.63** | **0.98** | Reference |
| `neural_dbn_pure` | 5 / 29 (1/10) | -1.850 / -1.275 | 3.92 | 96.5% | 100.0% | 0.59 | 1.15 | `+17.0%` (`0.0098`) / `+5.5%` (`0.6445`) |
| `signal_matched_maxpressure_ped` | 0 / 0 (10/10) | +1.044 / +0.192 | 88.84 | 9.1% | 86.7% | 19.94 | 84.41 | `-94.8%` (`0.0098`) / `-96.9%` (`0.0098`) |
| `signal_matched_fixed_ped` | 0 / 0 (10/10) | +0.498 / +0.608 | 97.75 | 2.8% | 97.6% | 15.20 | 70.21 | `-95.3%` (`0.0098`) / `-95.9%` (`0.0098`) |
| `signal_human_realistic_ped` | 0 / 0 (10/10) | +0.458 / +0.395 | 114.82 | 1.9% | 100.0% | 12.59 | 38.04 | `-96.0%` (`0.0098`) / `-95.0%` (`0.0098`) |
| `ablation_empty_edges` | 159 / 138 (0/10) | -1.850 / -1.274 | 0.64 | 100.0% | 100.0% | 0.64 | 1.54 | `+613.6%` (`0.0098`) / `-1.9%` (`0.6445`) |

- **Phase 2 Scaling to `n=10` (`420 s`)**: `neural_dbn_meu` maintains **`10/10` zero-collision episodes (`0` vehicle & `0` pedestrian collisions across `561` vehicles and `987` pedestrians)** with `100.0%` vehicle & pedestrian completion, `4.59 s` mean vehicle delay (`-94.8%` to `-96.0%`, `p_Holm = 0.0098`) and `0.63 s` mean pedestrian wait (`-95.0%` to `-96.9%`, `p_Holm = 0.0098`) vs all three `10/10` collision-free pedestrian-signal baselines. Removing DBN edges (`ablation_empty_edges`) causes **`159` vehicle + `138` pedestrian collisions**.

### 9.6 Honest Disclosure of Remaining V2.1 Edge Cases

1. **Remaining 15 Zero-Shot Suite C Municipal Collisions (`13/20` clean windows, down from `431` / `0/20`)**:
   - `saltlake2_udot` (`1` pair, `4/5` clean windows): 1 `in_junction_crossing` graze of **`-0.022 m` (`2.2 cm`)** inside 5-lane arterial junction `A3`.
   - `berlin_doerpfeldstr` (`1` pair, `4/5` clean windows): 1 `in_junction_merging` pair (`-0.667 m`) at junction `1625633828` (4-lane complex corridor).
   - `ingolstadt7` (`13` pairs, `0/5` clean windows, down `-95.1%` from `263`): `10` `non_intersection_merge_or_split_node` + `3` `in_junction_crossing` pairs concentrated at compound multi-stub merge cluster `1526094877` (`8` pairs), `89129116` (`2`), `cluster_1526094852_194342371` (`2`), and one 14-node OSM mega-cluster (`1`) where `<1 m` interior stubs overlap geometrically.
2. **Single Corrupted-Ablation Friction-Clamp Jerk Spike (`379/380` Episodes `<= 1.86e-12`)**: Across all `380` evaluated episodes in Suites A, C, and D (`100%` of `neural_dbn_meu`, `neural_dbn_pure`, and all `180/180` signal/yield baseline episodes), `max_kinematic_violation <= 1.86e-12`. The sole exception is 1 deliberately corrupted ablation episode (`ablation_shuffled_parents` on `unseen_grid4x4_city`, `seed=6009`, `9` colliding pairs), where an abrupt adversarial command triggered the post-step friction-circle clamp (`max_jerk_violation = 2.33 m/s³`, while `max_v_viol = 0.0`, `max_a_viol = 1.60e-14`, `max_friction_viol = 0.0`).

### 9.7 V2.1 Artifact, 300-DPI Figure, & 24.0 s Blender 4.5 Cinema SHA-256 Registry (`I-V1`, `I-V2`)

All 4 full-length `24.0 s` Blender 4.5 Apple Metal Cycles videos (`1280×720`, `24 fps`, `576 frames`, `samples=24`, AgX color management, MetalRT + GPU OIDN, live trace-grounded HUD, `max_pos_err_m = max_ped_pos_err_m = max_dim_err_m = 0.00000000 m`) and 300-DPI figures are cryptographically bound to unscripted `unseen_grid3x3_asym` `seed=5000` (`max_time_s=420.0 s`) traces matching `eval_v21/traces/` bit-for-bit:

| V2.1 Artifact | Path | Verified SHA-256 | Key Binding / Verified Metrics |
|---|---|---|---|
| V2.1 Dataset Manifest | `outputs/nextgen/datasets_v21/manifest.json` | `1c4f43250daee4b49eeff36da13529625a83a47f3da2a5bab026b8050ae6af75` | 36 strictly procedural episodes (`26` TRAIN, `10` VAL); `I-R2` disjoint |
| V2.1 DBN Checkpoint | `outputs/nextgen/models/dbn_updater_v21.pt` | `0b76ee07e3291790bc644504780c0cb2344a209603e3ee17a1d266286d5dcfb0` | `154,289` params; epoch 7; `VAL` on-policy comb NLL `1.3207`, `3x3` on-policy `0.8105` |
| V2.1 DBN Metadata | `outputs/nextgen/models/dbn_updater_v21_meta.json` | `a45e3998e7b726536ccd908448321893482b017bf5aefea962ad6fd50ffb487e` | Full 3-regime `VAL` calibration & `I-D3` ledger |
| V2.1 Policy Checkpoint | `outputs/nextgen/models/weaving_policy_v21.pt` | `eb4599b837d38480d05b05eab13dbd76cdb9e9556671feea414d6c85abc9b09b` | `61,988` params; `mappo_iter_6`; `30/30` Suite A + `10/10` Suite D 0-col |
| V2.1 Policy Metadata | `outputs/nextgen/models/weaving_policy_v21_meta.json` | `4e8eabf45144e29812c5e653af8202af8b2c5bc458b2a73af9696b9d7a52ee40` | Strict `VAL` multi-lane/car/ped comparison & `I-D2` ablation ledger |
| V2.1 Benchmark JSON | `outputs/nextgen/eval_v21/v21_benchmark_results.json` | `51d3e92baef39b082d9d074c0e27f3f836fcc580969eea489b3708ed8152fffb` | `380` episodes across Suites A/B/C/D, full-precision exact Wilcoxon/Holm |
| V2.1 Markdown Report | `outputs/nextgen/eval_v21/V21_RESULTS.md` | `3ef680c127b269fde9baca12446712190488e0266e544136e1a34bc53857a063` | Auto-rendered byte-for-byte from `v21_benchmark_results.json` |
| V2.1 Phase 2 `n=10` JSON | `outputs/nextgen/eval_v21/phase2_v21_n10_results.json` | `968b940f32cd2fedb5296a777e388dacf87305b3cf2d013535ffa170bb9c3278` | `n=10` seeds `5000..5009`, `420 s`, `0/0` cols DBN + all 3 signal baselines |
| V2.1 Viz Manifest | `outputs/nextgen/viz_v21/viz_v21_manifest.json` | `9fb00268699824fa0220769aca05fb2cdbdfb0c8c034a0b0db48f7b2ae8b767e` | Complete trace-to-package-to-MP4 hash bindings (`0.0 m` knot error) |
| Blender V2.1 Clip 1 (Approach Weave, 24 s) | `outputs/nextgen/viz_v21/blender/v21_phase1_approach_weave_24s.mp4` | `523d4f005c5bf56c32f47a1d04e74866819a52733e24364e93df742b04d05c83` | `J_0_2` `[63.0, 87.0s]`, `1,466` knots, `trace=0d620825...`, `0` cols, `+1.143 m`, `2.03 s` |
| Blender V2.1 Clip 2 (3-Junction Corridor, 24 s) | `outputs/nextgen/viz_v21/blender/v21_phase1_city_corridor_24s.mp4` | `616935c91e0925c63ca0eccc69ded46adaeb1783b2baeefec753526b690565df` | `J_0_2→J_1_2→J_2_2` `[61.7, 85.7s]`, `1,479` knots, `trace=0d620825...`, `100%` nonstop |
| Blender V2.1 Clip 3 (Split-Screen vs Human, 24 s) | `outputs/nextgen/viz_v21/blender/v21_phase1_signal_vs_dbn_split_24s.mp4` | `6568fdc414868d258562e8b7bedd9c51cdec69544a0e9008ea649c23ab1c2cca` | `J_2_0` `[75.3, 99.3s]`, `cohort=62386bee...`: Human `118.20 s` vs DBN `2.03 s` |
| Blender V2.1 Clip 4 (Phase 2 Pedestrians, 24 s) | `outputs/nextgen/viz_v21/blender/v21_phase2_pedestrians_24s.mp4` | `3d2332d8cc415cb2a7298ea7bfbec8c49d47272e3e27dc43cabaa89246a6a53d` | `J_1_0` `[37.8, 61.8s]`, `1,302` veh + `448` ped knots, `trace=d66e03ad...`, `0/0` cols, `4.58 s`/`0.55 s` |
| Figure 1 V2.1 (Spacetime Weaving) | `outputs/nextgen/viz_v21/figures/fig1_upstream_weaving_spacetime.png` | `d69c8be352e0fa3d2a5b85b08ea3aedb430a6b14fd5597d6bc7e5fb71061a838` | `unseen_grid3x3_asym:5000`, `420 s`, DBN vs Max-Pressure vs Human |
| Figure 2 V2.1 (DBN DAG & Posteriors) | `outputs/nextgen/viz_v21/figures/fig2_dbn_structure_and_posteriors.png` | `302c1cab68b0a7a9e5ea6577ea2db16fe030928603c859e861db408a3ad527c5` | Live DAG with non-overlapping radial callouts, $\omega \cdot p_{\text{ov}}$, $b(T_i)$, $P(Y_i)$ |
| Figure 3 V2.1 (50 Hz Clearance Audit) | `outputs/nextgen/viz_v21/figures/fig3_worst_case_clearance_audit.png` | `3c69c5072f2c2fb5c58969de3f3f500a0ee7cd4294b171e98fed1bfdc3b0b693` | 50 Hz unshrunk clearance (`+1.143 m` Phase 1, `+0.177 m` veh / `+0.723 m` ped Phase 2) |
| Figure 4 V2.1 (`n=10` Phase 2 Comparison) | `outputs/nextgen/viz_v21/figures/fig4_phase2_pedestrian_comparison_v21.png` | `bdc76e94cf591224456f0b9627560e4c7f9557b9e9ce79754cc53fd90dfd7ec5` | `n=10` Phase 2 delay, ped wait, nonstop, & collisions (`json_sha=968b940f32cd`) |

### 9.8 V2.1 Reproducibility Commands

```bash
# 1. Generate V2.1 procedural multi-lane/pedestrian datasets, refit DBN (DAgger), & MAPPO fine-tune
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.train.train_v21 --seed 42

# 2. Run full V2.1 zero-shot benchmark (Suites A/B/C/D, n=10 unseen grids & pedestrians, unified 420 s)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.eval.benchmark \
  --version-tag v21 --output-dir outputs/nextgen/eval_v21 \
  --dbn-checkpoint outputs/nextgen/models/dbn_updater_v21.pt \
  --policy-checkpoint outputs/nextgen/models/weaving_policy_v21.pt \
  --suites A,B,C,D --n-seeds-3x3 10 --n-seeds-hd 10 --n-seeds-4x4 10 --n-seeds-ped 10 \
  --max-time-s 420.0 --workers 4 --n-boot 5000

# 3. Render all 4 full-length 24.0 s Blender 4.5 Cinema MP4s (Metal Cycles + Live HUD) & V2.1 Figures 1–3
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m nextgen.viz.run_stage7_viz \
  --output-dir outputs/nextgen/viz_v21 --v21-naming --skip-phase2-benchmark \
  --dbn-checkpoint outputs/nextgen/models/dbn_updater_v21.pt \
  --policy-checkpoint outputs/nextgen/models/weaving_policy_v21.pt \
  --max-time-s 420.0 --clip-duration-s 24.0 --samples 24 --fps 24 --res-x 1280 --res-y 720
```
