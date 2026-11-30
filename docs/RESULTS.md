# Empirical Results & Honest Limitations

All numbers in this document are verified directly against the frozen v2.2 evaluation benchmark (`v22_benchmark_results.json`, SHA-256 `e7acdaf51ec3270a...`) using standalone **`neural_dbn_pure`** (`108,545` params, zero analytical shields, zero runtime belief overwrites) as the primary method and pure-DBN **`neural_dbn_meu`** (`lambda_coll=2.0`, `gamma_dev=0.60`) as the secondary inference-time refinement, paired with the frozen **`NeuralDBNUpdater`** (`155,057` params).

All closed-loop evaluations share an identical `max_time_s = 420.0 s` horizon, 100% verified SHA-256 arrival-cohort parity across all arms, zero dropped seeds, and exact 50 Hz unshrunk OBB / OBB-circle collision auditing.

---

## 1. Suite A — Zero-Shot Unseen Multi-Intersection City Grids

Evaluated strictly zero-shot on never-seen multi-intersection topologies (`unseen_grid3x3_asym` with 9 intersections, `unseen_grid3x3_asym_high_density` stress test at `1.20 veh/s`, and `unseen_grid4x4_city` with 16 intersections; `n = 10` pre-registered seeds each, `30` episodes total across `2,715` vehicles).

### 1.1 Unseen 3×3 Asymmetric Grid (`0.80 veh/s`, Seeds `5000..5009`, `n = 10`)

| Arm | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs `neural_dbn_pure` (95% Boot CI) | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`neural_dbn_pure`** *(Primary)* | **0 (10/10)** | **+0.483** | **5.45** | **12.42** | **81.4%** | **100.0%** | **1,673.2** | Reference | — |
| `neural_dbn_meu` *(Secondary)* | **0 (10/10)** | +0.118 | **3.47** | **9.36** | **85.3%** | 100.0% | **1,722.2** | `+1.98 s` (`[+1.84, +2.11]`, pure vs MEU) | `0.0176` |
| `signal_matched_maxpressure` | 0 (10/10) | +1.077 | 33.68 | 68.99 | 16.2% | 100.0% | 1,279.4 | **`-28.23 s` (`-83.8%`)** `[-28.97, -27.50]` | **`0.0176`** |
| `unsignalized_yield` | 0 (10/10) | +1.363 | 51.74 | 89.15 | 0.0% | 100.0% | 1,117.5 | **`-46.30 s` (`-89.5%`)** `[-48.62, -44.18]` | **`0.0176`** |
| `signal_matched_fixed` | 0 (10/10) | +0.692 | 86.33 | 162.25 | 4.0% | 100.0% | 841.3 | **`-80.89 s` (`-93.7%`)** `[-84.41, -77.19]` | **`0.0176`** |
| `signal_human_realistic` | 0 (10/10) | +0.479 | 115.24 | 208.48 | 2.1% | 100.0% | 698.8 | **`-109.79 s` (`-95.3%`)** `[-112.77, -106.55]` | **`0.0176`** |
| `ablation_empty_edges` *(Pure)* | **237 (0/10)** | -1.850 | 2.15 | 4.45 | 100.0% | 100.0% | 1,711.7 | `-23.70` cols/ep (`p_Holm = 0.0443`) | `0.0176` |
| `ablation_shuffled_parents` *(Pure)* | **87 (0/10)** | -1.850 | 4.49 | 9.23 | 93.2% | 100.0% | 1,683.5 | `-8.70` cols/ep (`p_Holm = 0.0443`) | `0.0176` |
| `ablation_uniform_cpd` *(Pure)* | **10 (5/10)** | -1.850 | 5.83 | 13.55 | 87.8% | 100.0% | 1,681.4 | `-0.38 s` (`-6.6%`), `-1.00` cols/ep | `0.0195` |
| `ablation_uniform_cpd_meu` *(MEU)* | 1 (9/10) | -0.201 | 4.87 | 11.76 | 89.8% | 100.0% | 1,693.8 | vs MEU: `-1.40 s` (`-28.8%`, `p_Holm = 0.0176`) | `0.0645` |

### 1.2 Unseen 3×3 High-Density Stress (`1.20 veh/s`, Seeds `5010..5019`, `n = 10`)

| Arm | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs `neural_dbn_pure` (95% Boot CI) | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`neural_dbn_pure`** *(Primary)* | **1 (9/10)** | -1.850 | **11.02** | **25.73** | **52.3%** | **100.0%** | **2,481.2** | Reference (`1` crossing pair at `J_2_1`) | — |
| `neural_dbn_meu` *(Secondary)* | 3 (8/10) | -0.078 | **6.66** | **16.26** | **66.8%** | 100.0% | **2,609.5** | `+4.36 s` (`[+3.40, +5.38]`, pure vs MEU) | `0.0176` |
| `signal_matched_maxpressure` | 0 (10/10) | +0.575 | 47.09 | 91.09 | 8.8% | 100.0% | 1,728.4 | **`-36.07 s` (`-76.6%`)** `[-38.03, -34.28]` | **`0.0176`** |
| `unsignalized_yield` | 0 (10/10) | +0.549 | 87.08 | 155.59 | 0.0% | 100.0% | 1,328.2 | **`-76.06 s` (`-87.3%`)** `[-80.78, -70.66]` | **`0.0176`** |
| `signal_matched_fixed` | 0 (10/10) | +0.504 | 98.26 | 183.21 | 3.4% | 100.0% | 1,166.0 | **`-87.24 s` (`-88.8%`)** `[-91.44, -83.27]` | **`0.0176`** |
| `signal_human_realistic` | 0 (10/10) | +0.431 | 145.80 | 263.56 | 1.5% | 98.2% | 939.1 | **`-134.78 s` (`-92.4%`)** `[-141.86, -127.73]` | **`0.0176`** |
| `ablation_empty_edges` *(Pure)* | **542 (0/10)** | -1.850 | 2.16 | 4.51 | 100.0% | 100.0% | 2,692.7 | `-54.10` cols/ep (`p_Holm = 0.0398`) | `0.0176` |
| `ablation_shuffled_parents` *(Pure)* | **281 (0/10)** | -1.850 | 6.35 | 12.97 | 86.2% | 100.0% | 2,606.9 | `-28.00` cols/ep (`p_Holm = 0.0176`) | `0.0176` |
| `ablation_uniform_cpd` *(Pure)* | **134 (0/10)** | -1.850 | 12.59 | 28.69 | 59.6% | 100.0% | 2,442.7 | `-13.30` cols/ep (`p_Holm = 0.0398`) | `0.0742` |
| `ablation_uniform_cpd_meu` *(MEU)* | **8 (4/10)** | -1.850 | 10.17 | 22.86 | 70.6% | 100.0% | 2,538.6 | vs MEU: `-3.50 s` (`-34.5%`, `p_Holm = 0.0176`) | `0.1309` |

### 1.3 Unseen 4×4 City Grid (16 Intersections, `1.00 veh/s`, Seeds `6000..6009`, `n = 10`)

| Arm | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs `neural_dbn_pure` (95% Boot CI) | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`neural_dbn_pure`** *(Primary)* | **0 (10/10)** | **+0.947** | **6.79** | **14.78** | **76.9%** | **100.0%** | **1,836.8** | Reference | — |
| `neural_dbn_meu` *(Secondary)* | **0 (10/10)** | +0.334 | **4.10** | **9.85** | **85.8%** | 100.0% | **1,895.5** | `+2.70 s` (`[+2.34, +3.12]`, pure vs MEU) | `0.0176` |
| `signal_matched_maxpressure` | 0 (10/10) | +1.043 | 37.24 | 73.20 | 12.0% | 100.0% | 1,447.8 | **`-30.44 s` (`-81.8%`)** `[-32.06, -28.94]` | **`0.0176`** |
| `unsignalized_yield` | 0 (10/10) | +1.554 | 55.78 | 94.29 | 0.0% | 100.0% | 1,278.8 | **`-48.98 s` (`-87.8%`)** `[-52.28, -45.72]` | **`0.0176`** |
| `signal_matched_fixed` | 0 (10/10) | +0.552 | 110.15 | 207.33 | 3.2% | 99.8% | 843.3 | **`-103.36 s` (`-93.8%`)** `[-107.78, -98.75]` | **`0.0176`** |
| `signal_human_realistic` | 0 (10/10) | +0.467 | 140.26 | 251.04 | 1.9% | 98.0% | 755.4 | **`-133.47 s` (`-95.2%`)** `[-139.66, -127.67]` | **`0.0176`** |
| `ablation_empty_edges` *(Pure)* | **352 (0/10)** | -1.850 | 2.80 | 5.72 | 100.0% | 100.0% | 1,886.9 | `-35.20` cols/ep (`p_Holm = 0.0448`) | `0.0176` |
| `ablation_shuffled_parents` *(Pure)* | **116 (0/10)** | -1.850 | 5.45 | 11.00 | 91.9% | 100.0% | 1,866.9 | `-11.60` cols/ep (`p_Holm = 0.0448`) | `0.0176` |
| `ablation_uniform_cpd` *(Pure)* | **18 (2/10)** | -1.850 | 6.68 | 14.66 | 86.4% | 100.0% | 1,853.3 | `-1.80` cols/ep (`p_Holm = 0.0778`) | `0.3750` |
| `ablation_uniform_cpd_meu` *(MEU)* | 1 (9/10) | -1.850 | 5.61 | 12.56 | 89.1% | 100.0% | 1,880.1 | vs MEU: `-1.52 s` (`-27.1%`, `p_Holm = 0.0176`) | `0.0176` |

### 1.4 Pooled Suite A Summary (`n = 30` Episodes, `2,715` Vehicles)

- **Standalone `neural_dbn_pure`**: **29/30 zero-collision episodes** (`1` total colliding pair across `2,715` vehicles; **20/20 zero-collision** across nominal `3×3` and `4×4` city grids with worst-case unshrunk clearances of `+0.483 m` and `+0.947 m`), `100.0%` trip completion, and `max_kinematic_violation = 1.78e-12`. Cuts mean delay by **`-80.3%`** vs Max-Pressure (`-31.58 s`), **`-88.0%`** vs Unsignalized Yield (`-57.11 s`), **`-92.1%`** vs Fixed Signals (`-90.50 s`), and **`-94.2%`** vs Realistic Human Signals (`-126.01 s`) — all with exact two-sided Wilcoxon `p_Holm = 1.68e-08` and Cliff's $\delta = -1.000$.
- **Secondary `neural_dbn_meu`**: **28/30 zero-collision episodes** (`3` pairs, all in high-density stress), reducing delay further by `-38.8%` vs `neural_dbn_pure` (`-87.9%` vs Max-Pressure, `-96.5%` vs Realistic Human).
- **Causal Proof**: Removing DBN edges causes **`1,131`** colliding pairs (`0/30` clean); shuffling parents causes **`484`** pairs (`0/30` clean); replacing learned CPDs with uniform distributions causes **`162`** pairs under pure control (`7/30` clean, `p_Holm = 0.0002`) and increases delay by `+45.2%` (`+2.14 s`, `p_Holm = 1.68e-08`) under MEU.

![Upstream Weaving Spacetime Comparison](../assets/fig1_upstream_weaving_spacetime.png)

*Figure 1: Unscripted zero-shot upstream weaving dynamics on `unseen_grid3x3_asym` (`seed=5000`, `0.80 veh/s`). Standalone `neural_dbn_pure` begins anticipatory speed modulation 40–75 m upstream of the stop-line (`5.56 s` delay, `82.4%` nonstop, `0` collisions) compared to stop-and-go signal queues (`35.89 s` Max-Pressure, `118.20 s` Realistic Human).*

---

## 2. Suite B — Zero-Shot DBN Probabilistic Calibration

Frozen `NeuralDBNUpdater` evaluated zero-shot with per-junction belief caches on `unseen_grid3x3_asym` (`seeds 5000..5002`, zero retraining) across three regimes: (a) behavioral rollouts, (b) on-policy standalone `neural_dbn_pure` rollouts, and (c) zero-shot crosswalk pedestrian rollouts with learned pedestrian root CPDs.

| Regime | Variant | Combined NLL | Action NLL / Acc | Time-Bin NLL / Acc | Yield Brier / ECE | Precedence Acc | Step (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Behavioral** *(cars-only)* | **`neural_dbn_full`** | **1.1724** | **0.3364 / 87.5%** | **0.4085 / 83.6%** | **0.1419 / 0.0742** | **99.54%** | `0.470` |
| | `neural_dbn_shuffled_parents` | 1.3502 | 0.3779 / 86.0% | 0.5210 / 80.8% | 0.1490 / 0.0805 | 99.54% | `0.451` |
| | `neural_dbn_empty_edges` | 1.3964 | 0.4123 / 84.8% | 0.5378 / 81.0% | 0.1470 / 0.0680 | 99.52% | `0.445` |
| | `unlearned_prior_dbn` | 3.5103 | 0.9913 / 66.2% | 1.9459 / 0.0% | 0.1962 / 0.1197 | 96.94% | `0.099` |
| | `neural_dbn_uniform_cpd` | 4.0030 | 1.3863 / 22.0% | 1.9459 / 0.0% | 0.2391 / 0.2579 | 99.53% | `0.447` |
| **On-Policy** *(`neural_dbn_pure`)* | **`neural_dbn_full`** | **1.8007** | **0.5229 / 80.9%** | **0.9419 / 56.5%** | **0.1169 / 0.1375** | **95.86%** | `0.466` |
| | `neural_dbn_shuffled_parents` | 1.8736 | 0.5470 / 80.0% | 1.0007 / 54.5% | 0.1126 / 0.1292 | 95.86% | `0.477` |
| | `neural_dbn_empty_edges` | 2.1512 | 0.5668 / 80.1% | 1.2329 / 49.6% | 0.1227 / 0.1482 | 96.03% | `0.467` |
| | `unlearned_prior_dbn` | 3.9832 | 0.8791 / 67.0% | 1.9459 / 0.1% | 0.4378 / 0.5070 | 92.19% | `0.104` |
| **Zero-Shot Pedestrians** *(learned roots)* | **`neural_dbn_full`** | **1.4961** | **0.3854** | **0.8306** | **0.0966 / 0.1112** | **95.21%** | `0.753` |
| | `neural_dbn_shuffled_parents` | 1.6482 | 0.4088 | 0.9572 | 0.0949 / 0.0978 | 95.21% | `0.584` |
| | `neural_dbn_empty_edges` | 2.0135 | 0.4570 | 1.2564 | 0.1033 / 0.1266 | 95.18% | `0.575` |

- **Learned Pedestrian Root Metrics**: Zero-shot pedestrian root CPDs achieve `ped_action_nll = 0.0502`, `ped_time_bin_nll = 0.3551`, `ped_edge_bce = 0.6314` (vs `6.9911` for `empty_edges` and `0.6932` for `uniform_cpd`), and clear edge-weight separation (`omega_PED = 0.790` on interacting pairs vs `0.391` on non-interacting pairs).
- **Real-Time Inference**: `0.47–0.75 ms` per junction-step on CPU (more than 100× faster than the `100 ms` `10 Hz` budget).

![Explicit DBN DAG Structure & Posteriors](../assets/fig2_dbn_structure_and_posteriors.png)

*Figure 2: Live inspectable DBN structure (`J_1_2`, `t = 68.5 s`, 5 nodes, 8 directed edges), learned $4 \times 4$ `pair_A_cpd`, 7-bin arrival-time-shift posteriors $b(T_i^t)$, and Generalized Noisy-OR yield posteriors $P(Y_i^t = 1 \mid \text{Pa}(i))$.*

---

## 3. Suite D — Zero-Shot Lightless Crosswalk Pedestrians

Evaluated zero-shot on `unseen_grid3x3_asym_pedestrians` (`9` intersections, `seeds 5000..5009`, `n = 10`, `veh_rate = 0.75 veh/s`, `ped_rate = 0.15 ped/junction/s`, `max_time_s = 420.0 s`, verified vehicle and pedestrian cohort parity).

| Arm | Veh / Ped Coll (0-Col Eps) | Min Veh / Ped Clr (m) | Veh Delay (s) | Veh Nonstop | Veh Comp | Ped Wait (s) | Ped P95 (s) | Ped Comp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`neural_dbn_pure`** *(Primary)* | **2 / 4 (5/10)** | -0.602 / -1.029 | **8.00** | **61.6%** | **100.0%** | **0.72** | **1.80** | **100.0%** |
| `neural_dbn_meu` *(Secondary)* | 16 / **0** (4/10) | -1.850 / **+0.058** | 57.56 | 54.3% | 85.2% | 9.29 | 1.04 | 97.7% |
| `signal_matched_maxpressure_ped` | **0 / 0 (10/10)** | +1.044 / +0.192 | 88.84 | 9.1% | 86.7% | 19.94 | 84.41 | 97.8% |
| `signal_matched_fixed_ped` | **0 / 0 (10/10)** | +0.498 / +0.608 | 97.75 | 2.8% | 97.6% | 15.20 | 70.21 | 99.2% |
| `signal_human_realistic_ped` | **0 / 0 (10/10)** | +0.458 / +0.395 | 114.82 | 1.9% | 100.0% | 12.59 | 38.04 | 100.0% |
| `ablation_empty_edges` *(Pure)* | **174 / 131 (0/10)** | -1.850 / -1.275 | 2.12 | 100.0% | 100.0% | 0.62 | 1.34 | 100.0% |
| `ablation_uniform_cpd` *(Pure)* | **19 / 27 (0/10)** | -1.850 / -1.271 | 8.54 | 74.8% | 100.0% | 0.63 | 1.15 | 100.0% |
| `ablation_uniform_cpd_meu` *(MEU)* | **30 / 5 (0/10)** | -1.850 / -0.150 | 108.21 | 52.5% | 71.1% | 24.67 | 191.30 | 93.4% |

- **Paired Efficiency Gains (`neural_dbn_pure`)**: Cuts vehicle delay by **`-91.0%`** vs Max-Pressure (`-80.84 s`), **`-91.8%`** vs Fixed (`-89.75 s`), and **`-93.0%`** vs Realistic Human (`-106.83 s`, all `p_Holm = 0.0137`), while simultaneously cutting pedestrian curb wait by **`-96.4%`** vs Max-Pressure (`0.72 s` vs `19.94 s`), **`-95.2%`** vs Fixed (`15.20 s`), and **`-94.3%`** vs Human (`12.59 s`, all `p_Holm = 0.0137`).
- **Causal Pedestrian Safety & Honest Remaining Gap**: Removing DBN edges causes `174` vehicle and `131` pedestrian collisions (`p_Holm = 0.0331 / 0.0350`); uniform CPDs cause `19` vehicle and `27` pedestrian collisions (`p_Holm = 0.0436` for ped collisions). However, without analytical braking shields, `neural_dbn_pure` still incurs `2` vehicle and `4` pedestrian collisions across 10 unseen seeds (`5/10` clean episodes), whereas `neural_dbn_meu` eliminates pedestrian collisions completely (`0` ped collisions, min ped clearance `+0.058 m`) at the cost of congestion/gridlock on several seeds (`57.56 s` delay, `16` vehicle collisions).

![Phase 2 Crosswalk Pedestrian Comparison](../assets/fig4_phase2_pedestrian_comparison.png)

*Figure 3: Zero-shot crosswalk pedestrian benchmark across 10 unseen `3×3` seeds comparing vehicle delay, pedestrian curb wait, nonstop flow rate, and 50 Hz unshrunk collisions across baselines and causal DBN ablations.*

![50 Hz Worst-Case Clearance Audit](../assets/fig3_worst_case_clearance_audit.png)

*Figure 4: Exact 50 Hz unshrunk clearance timelines and single tightest physical encounters on pre-registered `unseen_grid3x3_asym` `seed=5000` (`+1.102 m` tightest vehicle-vehicle OBB clearance for `neural_dbn_pure`; `+0.160 m` tightest vehicle-pedestrian clearance for `neural_dbn_meu`).*

---

## 4. Suite C — Real-World Municipal Corridors & NGSIM Human Driver Comparison

### 4.1 NGSIM Human Driver Calibration (`configs/realworld/ngsim_human_idm_calibrated.json`)

Calibrated strictly on FHWA NGSIM Lankershim Blvd Period 1 (`08:30–08:36 AM`, `180` episodes) and validated out-of-sample on Lankershim Period 2 (`08:47–08:52 AM`) and cross-city Peachtree St (Atlanta, GA):
- Calibrated parameters: `desired_headway_s = 1.2618 s`, `min_gap_m = 2.2487 m`, `a_max = 1.1733 m/s²`, `b_comf = 1.6241 m/s²`, `reaction_delay_s = 0.40 s`, `v_cruise_ratio = 0.9079`, `speed_noise_std = 0.0611`, `accel_noise_std = 0.1379`.
- Held-out trajectory fit: Lankershim P2 speed RMSE `1.24 m/s` (`-72.9%` vs constant-speed baseline), gap RMSE `4.19 m` (`-35.6%`); cross-city Peachtree speed RMSE `1.32 m/s` (`-72.5%`), gap RMSE `3.69 m` (`-46.1%`).

### 4.2 Four Municipal Benchmarks × 5 Disjoint Windows (`n = 20` Windows Total)

Both `neural_dbn_pure` and `neural_dbn_meu` were trained **exclusively on procedural synthetic grids** with zero real-world fine-tuning and zero analytical safety shields. All collision counts and failure modes are reported transparently below alongside the three protected-signal baselines (which achieve `0` collisions across all `60/60` municipal windows).

| Municipal Corridor (Total Veh, Geometry) | Arm | Coll Pairs (0-Col Win) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`saltlake2_udot`** (`930` veh, 2 inter., max 5 lanes/edge, UDOT ATSPM counts) | `neural_dbn_pure` | **102 (0/5)** | -1.850 | 10.44 | 36.94 | 61.0% | 100.0% | 2,584.7 |
| | `neural_dbn_meu` | **71 (0/5)** | -1.850 | 6.39 | 18.82 | 72.1% | 100.0% | 2,772.0 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.784 | 39.99 | 109.30 | 18.3% | 100.0% | 1,960.8 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.532 | 85.12 | 254.67 | 10.0% | 89.4% | 1,424.6 |
| | `signal_human_realistic` | **0 (5/5)** | +0.439 | 117.08 | 285.86 | 9.3% | 81.6% | 1,299.4 |
| **`berlin_doerpfeldstr`** (`499` veh, 86 inter., max 4 lanes/edge, 39 `<15 m` stubs, DLR) | `neural_dbn_pure` | **19 (0/5)** | -1.850 | 12.02 | 25.31 | 76.4% | 99.6% | 914.6 |
| | `neural_dbn_meu` | **9 (0/5)** | -1.850 | 8.15 | 18.23 | 78.1% | 99.6% | 923.0 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.533 | 43.40 | 104.68 | 19.2% | 98.0% | 838.3 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.529 | 65.52 | 209.42 | 18.9% | 88.6% | 757.7 |
| | `signal_human_realistic` | **0 (5/5)** | +0.443 | 98.89 | 260.45 | 25.0% | 80.7% | 689.1 |
| **`cologne8`** (`462` veh, 41 inter., max 2 lanes/edge, 2 `<15 m` stubs, TAPAS) | `neural_dbn_pure` | **9 (1/5)** | -1.850 | 9.06 | 20.08 | 78.4% | 99.8% | 867.9 |
| | `neural_dbn_meu` | **8 (2/5)** | -1.804 | 5.88 | 13.98 | 83.7% | 99.8% | 875.7 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.425 | 37.33 | 90.04 | 22.0% | 97.1% | 788.6 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.424 | 131.79 | 262.31 | 6.3% | 67.9% | 510.9 |
| | `signal_human_realistic` | **0 (5/5)** | +0.425 | 145.27 | 258.48 | 9.1% | 64.9% | 481.7 |
| **`ingolstadt7`** (`514` veh, 23 inter., max 4 lanes/edge, 36 `<15 m` stubs, InTAS) | `neural_dbn_pure` | **169 (0/5)** | -1.850 | 27.15 | 59.56 | 63.0% | 99.5% | 920.4 |
| | `neural_dbn_meu` | **63 (0/5)** | -1.850 | 21.95 | 46.80 | 61.4% | 99.8% | 936.5 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.367 | 100.66 | 222.73 | 7.6% | 81.4% | 708.0 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.359 | 155.43 | 286.75 | 1.5% | 61.8% | 541.7 |
| | `signal_human_realistic` | **0 (5/5)** | +0.272 | 184.01 | 302.72 | 2.4% | 50.0% | 432.0 |
| **Pooled All 20 Municipal Windows** | `neural_dbn_pure` | **299 (1/20)** | -1.850 | 14.67 | 35.47 | 69.7% | 99.7% | 1,321.9 |
| | `neural_dbn_meu` | **151 (2/20)** | -1.850 | 10.59 | 24.46 | 73.8% | 99.8% | 1,376.8 |
| | `signal_matched_maxpressure` | **0 (20/20)** | +0.367 | 55.34 | 131.69 | 16.8% | 94.1% | 1,073.9 |
| | `signal_matched_fixed` | **0 (20/20)** | +0.359 | 109.47 | 253.29 | 9.2% | 77.0% | 808.7 |
| | `signal_human_realistic` | **0 (20/20)** | +0.272 | 136.31 | 276.88 | 11.4% | 69.3% | 725.6 |

---

## 5. Honest Limitations & Open Failure Modes

1. **Zero-Shot Real-World Multi-Lane & Compound-OSM Domain Gap**: Without analytical safety shields or municipal training data, zero-shot transfer from 1–2 lane procedural grids onto 4–5 lane real-world corridors incurs significant collisions (`299` pairs for `neural_dbn_pure`, `151` for `neural_dbn_meu` across 20 windows):
   - *High-density 5-lane arterials (`saltlake2_udot`)*: `93/102` (`pure`) and `70/71` (`meu`) collisions are in-junction crossing conflicts at the heavily saturated `A3` and `B3` 5-lane junctions, where simultaneous conflicting density far exceeds synthetic training grids.
   - *Short `<15 m` interior OSM stubs & mega-clusters (`ingolstadt7`, `berlin_doerpfeldstr`)*: `ingolstadt7` contains `36` interior stubs `<15 m` (minimum `0.2 m`) and 14-node compound clusters; `neural_dbn_pure` suffers `102` midblock same-lane follow collisions and `26` non-intersection merge/split collisions (`neural_dbn_meu` cuts midblock follow collisions from `102` to `1`, leaving `62` compound-junction/merge collisions).
   - *Moderate 2-lane urban networks (`cologne8`)*: Transfer is substantially closer to safe operation (`9` pairs / `1/5` clean for `pure`; `8` pairs / `2/5` clean for `meu`).
2. **Pedestrian Safety–Flow Trade-off Under Pure Learning**: On unseen 9-intersection pedestrian grids (`Suite D`), standalone `neural_dbn_pure` achieves dramatic delay and pedestrian-wait reductions (`-91%` to `-96%`) with `100%` completion, but incurs `2` vehicle and `4` pedestrian collisions across `10` episodes (`5/10` clean). Pure-DBN `neural_dbn_meu` eliminates pedestrian collisions (`0/10`) but triggers conservative multi-junction gridlock on busy seeds (`57.56 s` delay, `16` vehicle collisions). Closing the final pedestrian safety margin strictly inside the learned policy (e.g., via higher-diversity pedestrian curriculum and multi-lane joint training) remains open work.
3. **Full-Autonomy Assumption**: The learned weaving protocol assumes 100% connected autonomous vehicles broadcasting causal kinematic V2V state within `R_comm = 90 m` and crosswalk V2X pedestrian detection. Mixed human-AV unregulated intersections without signals are not evaluated in this release.
