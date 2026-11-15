# City-Scale Neurally Updated Dynamic Bayesian Networks for Regulated & Signal-Free Autonomous Vehicle Swarm Coordination (`v0.3.0`)

[![Tests](https://img.shields.io/badge/pytest-v0.3%20verified-success)](tests/)
[![Simulator](https://img.shields.io/badge/SUMO-libsumo%20%2F%20traci-blue)](swarm/env/sumo_adapter.py)
[![Schema](https://img.shields.io/badge/Schema-v3%20%7C%20v0.3.0-purple)](swarm/contracts.py)

A research-grade framework for **multi-city, multi-regime autonomous vehicle (AV) swarm coordination under partial observability** in [Eclipse SUMO](https://eclipse.dev/sumo/)—spanning **regulated traffic signals** and **100% signal-free (`unregulated`) continuous intersection weaving**. At every $0.5\text{ s}$ decision tick, a **Heterogeneous Spatio-Temporal Graph Transformer (`STGraphTransformerDBN`, `SCHEMA_VERSION = 3`)** amortizes directed causal structure updates, Generalized Causal Noisy-OR conditional probability distributions (CPDs), and continuous 2D conflict-cell weaving offsets over filtered kinematic, turn-intent, and pedestrian crosswalk beliefs—generalizing zero-shot across **four real-world OpenStreetMap urban districts** (**Downtown Palo Alto**, **SF Financial District / Market St**, **Cambridge Harvard Square**, and **Manhattan Greenwich Village**) across **three traffic regimes** (`pure_av_no_peds`, `pure_av_with_peds`, `mixed_human_av_peds`) without simulator ground-truth access.

![Synchronized Split-Screen WebGL2 3D City & Causal DBN Viewer — Downtown Palo Alto](examples/validation/city_3d_preview.png)

*Synchronized split-screen offline WebGL2 3D replay on Zero-Shot Real-World OpenStreetMap **Downtown Palo Alto / University Avenue** (`osm_palo_alto_rush`, `seed=3000`): **Neural DBN** (left: `125.08 s` mean delay, `4,650 veh/h` throughput, `1,751.0 corridor·s` spillback) vs. **Gap-Actuated Traffic Signals** (right: `138.63 s` mean delay, `3,960 veh/h` throughput, `2,521.5 corridor·s` spillback), rendering 989 extruded OSM 3D buildings, live TLS heads, corridor spillback heatmaps, and glowing parabolic causal DBN arcs.*

---

## Documentation & Release Artifacts

- **[Mathematical & Algorithmic Specification (`docs/METHODS.md`)](docs/METHODS.md)**: POMDP Boundary Locks A/B/C, Joseph-form OOSM Kalman + $\mathrm{Cat}(K_c)$ turn + crosswalk pedestrian belief filtering, heterogeneous `STGraphTransformerDBN` (`28D/16D/24D/8D`), Generalized Causal Noisy-OR CPDs, continuous weaving offset/clearance heads, division-free prefix-suffix LBP, 2D `ConflictCellSpec` weaving + CBF safety shield, and non-parametric statistical protocol.
- **[Empirical Grounding & Physical Constants (`docs/EMPIRICAL_GROUNDING.md`)](docs/EMPIRICAL_GROUNDING.md)**: Literature-grounded kinematics, vehicle hulls/wheelbases, NGSIM/HighD/inD human Krauss distributions, HCM 7th Ed / MUTCD pedestrian crosswalk speeds & gap acceptance, AASHTO wet/snow `grip_mu` friction scaling, curb delivery durations, and Gilbert-Elliott urban-canyon V2X dropout bursts.
- **[Complete Empirical Record & Honest Limitations (`docs/RESULTS.md`)](docs/RESULTS.md)**: Full scenario-by-scenario tables across all **915 held-out closed-loop v0.2.0 SUMO episodes** (`525` main + `300` ablations + `90` XL scaling), **55 validation + held-out test rollout shards** for predictive calibration, CPU latency scaling (`N = 16..256`), and transparent collision/stop/covariate-shift failure-mode analysis.
- **[Deferred Roadmap (`docs/FUTURE_ITERATIONS.md`)](docs/FUTURE_ITERATIONS.md)**: Architectural specification for deferred Continual Learning & Online Self-Play.

---

## Real-Time Interactive "God-Mode" 3D Sandbox, Offline WebGL2 Replays, & Photorealistic Blender Cycles

v0.3.0 provides three complementary 3D visualization engines strictly driven by real closed-loop SUMO + DBN physics:

1. **Live Interactive 3D "God-Mode" Web Sandbox (`python -m swarm live`, [`swarm/viz/live_server.py`](swarm/viz/live_server.py))**:
   - Pure-stdlib `asyncio` HTTP + RFC-6455 WebSocket server streaming live $0.5\text{ s}$ SUMO + Neural DBN steps to a `60–120 Hz` cubic-Hermite interpolated WebGL2 city engine (`0` external CDN dependencies).
   - Mutate the live city on the fly: toggle **Regulated Signals vs. Signal-Free Pure Weaving**, switch **Traffic Regimes** (`pure_av_no_peds`, `pure_av_with_peds`, `mixed_human_av_peds`) & live AV/Pedestrian/Jaywalk sliders, click any 3D street lane to place/clear **Roadblocks**, park **Curb Delivery Vans**, or dispatch **Emergency Vehicles**, toggle **Wet Rain (`grip_mu`)** & **V2X Dropout**, trigger **Rush Waves**, and hot-swap across **12 policies** and **4 real OSM cities + 2 grids**.
2. **Photorealistic Headless Blender 4.x/5.x Cycles Renderer (`python -m swarm render-blender`, [`swarm/viz/blender_render.py`](swarm/viz/blender_render.py))**:
   - Resamples recorded SUMO trajectories to `60 fps` $C^2$-continuous splines with 1:1 collider dimensions (`length_m`, `width_m`, `wheelbase_m`), Ackermann front-wheel steering, wheel spin, damped suspension pitch/roll, walking pedestrian stride animation, Nishita physical sky, procedural PBR asphalt/curbs/sidewalks/zebra crosswalks/extruded OSM buildings, and renders 1080p MP4 + hero stills on Apple Silicon Metal GPU.
3. **Self-Contained Offline WebGL2 Split-Screen HTML Replays (`python -m swarm demo` / `render-3d`, [`swarm/viz/viewer_3d.py`](swarm/viz/viewer_3d.py))**:
   - Compiles single or synchronized dual-policy trajectories into standalone Gzip+Base64 `soa_v2` HTML files (`~4–8 MiB`, `<400 ms` native browser `DecompressionStream` boot).

### Pre-Built Split-Screen Replays & Regeneration Commands

| Replay Artifact | Urban Topology & Regime | File Size | Boot Load | Paired `seed=3000` Outcome (`Neural DBN` vs. `Actuated Signals`) |
| :--- | :--- | :---: | :---: | :--- |
| `outputs/replays/palo_alto_3d_comparison.html` | **Zero-Shot OOD Downtown Palo Alto** (`361` edges, `26` TLS, `989` OSM 3D buildings) | `7.91 MiB` | `396.2 ms` | **`125.08 s`** vs `138.63 s` delay; **`4,650`** vs `3,960 veh/h`; **`1,751.0`** vs `2,521.5 corr·s` spillback |
| `outputs/replays/grid4x4_incident_3d_comparison.html` | **Zero-Shot OOD `4×4` Arterial Incident** (`144` edges, `16` TLS, `100` 3D buildings, mid-run lane closure) | `7.39 MiB` | `202.1 ms` | **`102.31 s`** vs `112.33 s` delay; **`691/691`** vs `686/691` completed; **`4.0`** vs `1,896.0 corr·s` spillback |
| `outputs/replays/grid3x3_rush_3d_comparison.html` | **In-Distribution `3×3` Asymmetric Rush** (`84` edges, `9` TLS, `64` 3D buildings) | `4.44 MiB` | `156.0 ms` | **`82.46 s`** vs `101.76 s` delay; **`2.0`** vs `1,116.0 corr·s` spillback; **`225.99`** vs `253.23 g/veh` CO₂ |

```bash
# Open any pre-built offline 3D split-screen replay directly in a browser (macOS: open; Linux: xdg-open)
open outputs/replays/palo_alto_3d_comparison.html
open outputs/replays/grid4x4_incident_3d_comparison.html
open outputs/replays/grid3x3_rush_3d_comparison.html

# Or regenerate a synchronized split-screen 3D replay end-to-end from SUMO (libsumo) + calibrated checkpoint
.venv/bin/python -m swarm demo \
  --scenario configs/scenarios/osm_palo_alto_rush.json \
  --policy neural_dbn \
  --compare-policy actuated_signal \
  --seed 3000 \
  --checkpoint models/sota_local_gpu/neural_dbn.pt \
  --output-html outputs/replays/palo_alto_3d_comparison.html
```

---

## System Architecture

The runtime pipeline enforces a static AST-verified **POMDP Observation Firewall (Boundary Lock C)**: no perception, DBN, or control module imports `libsumo`, `traci`, `sumolib`, or simulator ground-truth telemetry (`VehicleRawTelemetry`, `GroundTruthStepRecord`, `EpisodeMetrics`).

```mermaid
flowchart LR
    subgraph SIM["Eclipse SUMO Microscopic Physics (Δt = 0.5 s)"]
        SUMO["IDM + LC2013 Traffic + TLS Foe Guard"]
        OBS["ObservationChannel: 95 m Noisy Radar + Delayed/Lossy V2X"]
        SUMO --> OBS
    end

    subgraph BEL["POMDP Belief Filtering (Boundary Lock C)"]
        KF["CityBeliefTracker: 2D Joseph-Form OOSM Kalman + Cat(K_c) Turn Filter"]
        OBS -->|"ObservationBatch"| KF
    end

    subgraph DBN["Heterogeneous Spatio-Temporal Graph Transformer DBN"]
        CAND["O(N_t) Topological CandidateGraph (K_cand = 20, 4 Relations)"]
        GT["STGraphTransformerDBN: RBF+Fourier + Decay-GRU + Edge-Biased Attention"]
        PGM["Markov Edge Prior + Causal Noisy-OR CPDs + Precedence DAG (K_max = 6)"]
        LBP["3-Sweep Division-Free Multiplicative Sum-Product LBP + L-BFGS T_cal"]
        KF -->|"SwarmBeliefState"| CAND --> GT --> PGM --> LBP
    end

    subgraph CTRL["Factored Multi-Intersection Swarm Coordinator"]
        MS["5-Iter Damped Max-Sum + 2-Hop Cascade Relief"]
        DAG["PriorityDAGScheduler: Spillback Gate + Conflict-Free TLS Green Sets"]
        ACT["Eco-Glide Pacing + Public DBN Route Costs + VoI V2X + Safety Shield"]
        LBP -->|"DBNStateSnapshot"| MS --> DAG --> ACT
    end

    ACT -->|"SwarmControlAction (TLS, Speeds, Edge Costs, V2X Polls)"| SUMO
```

1. **Filtered City Belief (`CityBeliefTracker`)**: Tracks per-vehicle corridor arc-length position and speed $\mathbf{x}_i^t = [s_i^t, v_i^t]^\top$ via a 2D Joseph-form Kalman filter with out-of-sequence measurement (OOSM) lag extrapolation and covariance inflation, paired with a forgetting-smoothed $\mathrm{Cat}(K_c)$ Bayesian turn-intent posterior over arbitrary-degree intersection branches (**Boundary Lock A**).
2. **Amortized Neural DBN (`STGraphTransformerDBN`)**: Prunes candidate causal pairs in $O(N_t)$ (`max_candidates_per_veh = 20`), encodes `21-D` vehicle, `12-D` corridor, `18-D` directed pair (with `16` Gaussian RBF + `6` Fourier frequencies), and `6-D` corridor-turn features through continuous-decay GRUs and $L$ 4-stage heterogeneous Graph Transformer blocks, fuses a first-order Markov survival-persistence edge prior ($p_{\text{stay}} = 0.80$), enforces topological acyclicity ($r_i^t > r_j^t$, top-$K_{\max} = 6$ parents), and executes 3-sweep division-free prefix-suffix sum-product loopy belief propagation calibrated via **Boundary Lock B** L-BFGS-B temperature scaling.
3. **Factored Multi-Intersection Coordinator (`FactoredSwarmCoordinator`)**: Runs 5-iteration Damped Max-Sum over longitudinal modes (`GO_WAVE`, `CRUISE`, `ECO_GLIDE`, `YIELD`), decodes guaranteed conflict-free TLS green link sets (`verify_conflict_free_greens`) with upstream spillback backpressure gating ($\bar{q}_{\text{out}} > 0.55$), broadcasts public DBN corridor travel-time costs ($\Delta t_{\text{reroute}} = 6\text{ s}$, $15.0\text{ s}$ hysteresis), allocates $B_{\text{comm}} = 8$ V2X polls/step by Value-of-Information, and enforces an uncertainty-inflated observable IDM + stop-line safety envelope.

---

## Headline Empirical Results (Verified `v0.2.0` Baseline Record)

All closed-loop claims are evaluated strictly on pre-registered held-out **`TEST_SEEDS = 3000..3014`** ($n = 15$ paired seeds per cell; **zero** overlap with `TRAIN_SEEDS = 1000..1039` or `VAL_SEEDS = 2000..2009`), with `10,000`-resample paired bootstrap 95% CIs, exact two-sided Wilcoxon signed-rank tests, and step-down Holm-Bonferroni family-wise error correction. Note that `STGraphTransformerDBN` was trained **exclusively on `grid3x3_*` non-neural rollouts**; `grid4x4_incident` and `osm_palo_alto_rush` are evaluated **100% Zero-Shot OOD**.

### 1. Main Closed-Loop Benchmark (`525` Episodes: `5 Scenarios × 7 Policies × 15 Paired Seeds`, `sota_local` `3.55M`)

| Scenario (Regime) | `neural_dbn` Delay (s) | `actuated_signal` Delay (s) | `fixed_signal` Delay (s) | `fcfs_reservation` Delay (s) | `online_bic_dbn` Delay (s) | `neural_dbn` vs. `actuated_signal` ($\Delta$, $p_{\text{holm}}$, W/T/L) | Spillback (`neural` vs. `actuated`, corr·s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grid3x3_nominal`** *(ID)* | **`43.71 ± 2.62`** | `61.96 ± 2.60` | `64.36 ± 2.78` | `57.73 ± 5.34` | `78.62 ± 16.44` | **`-18.25 s` (`-29.5%`)**, `3.7e-4` (`***`), `15/0/0` | **`0.8`** vs `456.9` (`-99.8%`) |
| **`grid3x3_rush_asymmetric`** *(ID)* | **`92.21 ± 8.59`** | `107.70 ± 10.00` | `111.99 ± 9.91` | `125.16 ± 11.71` | `224.41 ± 21.61` | **`-15.49 s` (`-14.4%`)**, `3.7e-4` (`***`), `15/0/0` | **`5.2`** vs `1,259.9` (`-99.6%`) |
| **`grid3x3_noisy_dropout`** *(ID, 35% radar / 40% V2X drop)* | **`86.06 ± 7.86`** | `98.33 ± 8.84` | `101.55 ± 10.21` | `117.25 ± 9.51` | `214.01 ± 14.18` | **`-12.27 s` (`-12.5%`)**, `3.7e-4` (`***`), `15/0/0` | **`4.4`** vs `1,099.5` (`-99.6%`) |
| **`grid4x4_incident`** *(Zero-Shot OOD scale + lane closure)* | **`101.99 ± 6.18`** | `108.30 ± 5.42` | `113.36 ± 4.96` | `132.93 ± 9.56` | `244.06 ± 15.38` | **`-6.31 s` (`-5.8%`)**, `3.7e-4` (`***`), `15/0/0` | **`13.6`** vs `1,889.2` (`-99.3%`) |
| **`osm_palo_alto_rush`** *(Zero-Shot OOD real OSM city)* | **`131.15 ± 11.60`** | `141.93 ± 16.75` | `156.52 ± 12.16` | `162.82 ± 14.39` | `137.37 ± 15.21` | **`-10.79 s` (`-7.6%`)**, `0.0167` (`*`), `12/0/3` | **`1,508.0`** vs `2,700.7` (`-44.2%`) |

*(Remaining main baselines `independent_belief` and `heuristic_radius_dbn`, plus P95 delay, throughput, completion rate, CO₂, and stop metrics across all 35 scenario-policy cells are reported in full in [`docs/RESULTS.md` §2](docs/RESULTS.md#2-main-closed-loop-evaluation-525-episodes). On `osm_palo_alto_rush`, `neural_dbn` boosts throughput by **`+16.9%`** over `actuated_signal` (`4,432.0` vs. `3,791.0 veh/h`, $p_{\text{holm}} = 0.0033$) and **`+25.6%`** over `fixed_signal` (`3,529.0 veh/h`), while `heuristic_radius_dbn` ties closely on delay (`129.27 ± 11.69 s`, $p_{\text{holm}} = 0.169$, `ns`) at the cost of `2` junction collisions vs. `0` for `neural_dbn`.)*

![Scenario Comparison Across All 5 Urban Regimes](examples/validation/scenario_comparison.png)

![Paired Effect-Size Forest Plot with 95% Bootstrap CIs and Holm-Bonferroni Significance](examples/validation/paired_forest.png)

### 2. Surgical Component Ablations (`300` Episodes: `4 Scenarios × 5 Variants × 15 Paired Seeds`)

| Scenario | Full `neural_dbn` | `independent_belief` ($\mathcal{E}_t = \emptyset$) | `fixed_route` (No DBN Rerouting) | `static_cpd` (Hand-Crafted CPDs) | `no_temporal_prior` ($p_{\text{stay}} = 0$) | Key Mechanistic Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`grid3x3_rush_asymmetric`** | **`92.21 s`** | `222.19 s` (`-58.5%***`) | `95.70 s` (`-3.6%**`) | `90.29 s` (`ns`, 2 coll) | `91.36 s` (`ns`, 2 coll) | Relational graph prevents gridlock; temporal prior cuts edge churn (`0.365 → 0.310`) & eliminates collisions (`0` vs `2`). |
| **`grid3x3_noisy_dropout`** | **`86.06 s`** | `214.34 s` (`-59.9%***`) | `88.01 s` (`-2.2%`, `ns`) | `85.72 s` (`ns`) | `86.86 s` (`ns`) | Relational message passing halves delay (`15/0/0`) under 35% radar / 40% V2X packet loss; churn drops `0.380 → 0.320`. |
| **`grid4x4_incident`** | `101.99 s` | `242.46 s` (`-57.9%***`) | **`93.41 s`** (`+9.2%***` slower w/ reroute) | `102.61 s` (`ns`) | `103.95 s` (`ns`) | Upstream signal gating already eliminates spillback (`13.6 corr·s`); public detours on a symmetric grid add path length (`+11.86 g/veh` CO₂). |
| **`osm_palo_alto_rush`** | **`131.15 s`** | `138.41 s` (`-5.2%**`) | `142.83 s` (`-8.2%***`) | `130.42 s` (`ns`) | `129.38 s` (`ns`) | On irregular real-world arterial streets, DBN dynamic routing cuts delay `-11.69 s` (`14/0/1`) and boosts throughput **`+12.7%`** (`4,432` vs `3,933 veh/h`). |

![Surgical Component Ablation Breakdown](examples/validation/ablation_breakdown.png)

### 3. Architecture Scaling (`3.55M` vs. `26.41M`), Predictive Calibration, & CPU Runtime Scaling

Scaling `STGraphTransformerDBN` by `7.4×` from `sota_local` (`3,553,746` params, `d_model=128, L=4, T_seq=8`) to `sota_cloud_xl` (`26,405,714` params, `d_model=256, L=8, T_seq=16`) improves held-out causal edge discrimination across every split while remaining well inside the `500 ms` (`2 Hz`) real-time urban control budget on CPU up to `N = 256` simultaneous vehicles:

| Preset (Params) | `val` Edge ROC-AUC | `test_id_grid3x3` Edge ROC / PR-AUC | `test_ood_grid4x4` Edge ROC / PR-AUC | `test_ood_palo_alto` Edge ROC / PR-AUC | `grid3x3_rush` Closed-Loop Delay | `osm_palo_alto` Closed-Loop Delay | CPU Median / P95 @ `N = 256` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sota_local` (`3,553,746`)** | `0.9699` | `0.9464` / `0.8800` | `0.9535` / `0.8863` | `0.9164` / `0.8019` | `92.21 ± 8.59 s` (`0` coll) | **`131.15 ± 11.60 s`** (`0` coll) | **`20.59 ms`** / `21.24 ms` (`~O(N^0.56)`) |
| **`sota_cloud_xl` (`26,405,714`)** | **`0.9816`** | **`0.9654`** / **`0.9182`** | **`0.9713`** / **`0.9253`** | **`0.9362`** / **`0.8350`** | **`91.70 ± 9.28 s`** (`24` coll on `3009`) | `134.72 ± 11.27 s` (`0` coll) | **`53.94 ms`** / `55.36 ms` (`~O(N^0.56)`) |

By contrast, sliding-window `online_bic_dbn` requires **`60.96 ms`** median (`64.11 ms` P95, empirical `~O(N^1.66)`) at `N = 256` and `unconstrained_bic` degrades to **`161.96 ms`** median (`163.97 ms` P95, `~O(N^1.81)`).

![Held-Out Predictive ROC, PR, and Reliability Curves (sota_local)](examples/validation/calibration_roc_pr.png)

![CPU Runtime Latency Scaling Across Swarm Sizes N = 16..256](examples/validation/latency_scaling.png)

> [!IMPORTANT]
> **Empirical Honesty & Safety Accounting (`915` Total Closed-Loop Episodes; Full Details in [`docs/RESULTS.md` §6](docs/RESULTS.md#6-radical-empirical-honesty-failure-modes-and-limitations))**
> - **Exact Collision Record (`0` Teleports Across All `915` Episodes)**: `sota_local` `neural_dbn` achieves **`0` collisions across all `60` held-out episodes** of `grid3x3_nominal`, `grid3x3_rush_asymmetric`, `grid3x3_noisy_dropout`, and real-world `osm_palo_alto_rush`—completely eliminating the **`11` collisions of `actuated_signal`** and **`14` collisions of `fixed_signal`** at Downtown Palo Alto's unsignalized intersections—while incurring **`2` junction collisions** on `grid4x4_incident` (`seed=3008`). `sota_cloud_xl` achieves `0` collisions on `osm_palo_alto_rush` (`15/15` seeds) and `14/15` seeds of `grid3x3_rush_asymmetric`, but incurs `24` collisions on a single congested outlier episode (`seed=3009`).
> - **Active Upstream Pacing Stop Trade-Off**: Upstream spillback backpressure holding and unsignalized AIM slot pacing increase SUMO `waitingCount` stops/veh on congested grids (`5.72` vs. `4.08` on `grid3x3_rush_asymmetric`; `9.43` vs. `5.03` on `osm_palo_alto_rush`, while lowering stops `3.74` vs. `4.55` on `grid3x3_nominal`) because vehicles execute brief controlled pocket holds rather than entering gridlocked downstream intersections—trading brief upstream holds for `-5.8%` to `-29.5%` lower delay, `-44.2%` to `-99.8%` lower corridor spillback, and lower CO₂ on every grid scenario.
> - **Edge Temperature Covariate Shift**: Post-hoc L-BFGS temperature scaling (`t_edge = 0.4414` for `sota_local`, `0.4322` for `sota_cloud_xl`) slashes validation `edge` ECE by **`-53.7%`** (`0.1326 → 0.0614`) and **`-70.3%`** (`0.1075 → 0.0319`) on `VAL_SEEDS`, but slightly over-sharpens full-episode `test_*` rollout mixtures (`ece_pre = 0.0517 → ece_post = 0.1121` on Palo Alto `sota_local`) due to behavioral-mixture/base-rate shift without affecting rank-order `ROC-AUC` / `PR-AUC`, while node delay (`t_delay = 1.0059`) and corridor spillback (`t_link = 1.1560`, Palo Alto ECE `0.0054`) remain tightly calibrated.

---

## Quickstart & CLI Reference

### 1. Environment Installation & Test Verification

Requires **Python `>= 3.11`** and **Eclipse SUMO `>= 1.20`** (`eclipse-sumo` wheel provides bundled headless binaries + C++ `libsumo`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# Run the full 52-test verification suite (AST firewall, Kalman PSD, DAG acyclicity, LBP, Max-Sum, 3D SoA codec)
pytest
```

### 2. Fetch Pretrained Checkpoints (`v0.2.0-models`) & Rollout Data (`v0.2.0-data`)

If `models/` or `outputs/rollouts/` are not already populated locally, download the verified release archives from GitHub Releases:

- **Models (`v0.2.0-models`)**: <https://github.com/zubadestroyer1/bn-vehicle-swarm-coordination/releases/tag/v0.2.0-models>
- **Rollout Shards (`v0.2.0-data`)**: <https://github.com/zubadestroyer1/bn-vehicle-swarm-coordination/releases/tag/v0.2.0-data>

```bash
# Example using GitHub CLI (`gh`) from repository root:
gh release download v0.2.0-models --repo zubadestroyer1/bn-vehicle-swarm-coordination --dir .
gh release download v0.2.0-data   --repo zubadestroyer1/bn-vehicle-swarm-coordination --dir .
```

### 3. Verified `python -m swarm` CLI Workflows ([`swarm/cli.py`](swarm/cli.py))

```bash
# 1. Launch real-time interactive 3D WebGL2 God-Mode sandbox connected live to SUMO + Neural DBN
python -m swarm live \
  --scenario palo_alto_mixed_events \
  --policy online_bic_dbn \
  --port 8765 \
  --open-browser

# 2. Export 60 fps C^2 trajectories & render photorealistic Cycles urban weaving stills + MP4 on Metal
python -m swarm render-blender \
  --scenario palo_alto_unregulated_weave \
  --policy online_bic_dbn \
  --seed 3002 \
  --camera intersection_weave_corner \
  --output-dir outputs/blender/palo_alto_weave

# 3. End-to-end split-screen showcase demo (runs paired policies & compiles standalone 3D HTML)
python -m swarm demo \
  --scenario palo_alto_unregulated_weave \
  --policy neural_dbn \
  --compare-policy fcfs_reservation \
  --seed 3000 \
  --checkpoint models/sota_local_gpu/neural_dbn.pt \
  --output-html outputs/replays/palo_alto_weave_3d_comparison.html

# 4. Single-episode SUMO simulation with EpisodeMetrics JSON + recorded trace export
python -m swarm simulate \
  --scenario configs/scenarios/grid3x3_unregulated_weave.json \
  --policy neural_dbn \
  --seed 3000 \
  --checkpoint models/sota_local_gpu/neural_dbn.pt \
  --output-metrics outputs/sim_run/neural_metrics.json \
  --trace-out outputs/sim_run/neural_trace.json \
  --html-out outputs/sim_run/neural_single_3d.html

# 5. Compile a synchronized split-screen WebGL2 3D replay directly from recorded trace JSONs
python -m swarm render-3d \
  --trace outputs/sim_run/neural_trace.json \
  --compare-trace outputs/sim_run/actuated_trace.json \
  --scenario grid3x3_rush_asymmetric \
  --output-html outputs/replays/grid3x3_rush_3d_comparison.html

# 6. Reproduce multi-process pre-registered TEST_SEEDS (3000..3014) closed-loop suite & 300-DPI plots
python -m swarm evaluate \
  --checkpoint models/sota_local_gpu/neural_dbn.pt \
  --workers 4 \
  --output-dir outputs/evaluation/main \
  --plots-dir outputs/plots

# 7. Held-out predictive ROC-AUC / PR-AUC / Brier / ECE / Weave MAE across ID + Zero-Shot Multi-City OOD
python -m swarm eval-predictive \
  --checkpoint models/sota_local_gpu/neural_dbn.pt \
  --named-split \
    test_id_multicity=outputs/rollouts/test_id_multicity \
    test_ood_grid4x4_incident=outputs/rollouts/test_ood_grid4x4_incident \
    test_ood_palo_alto=outputs/rollouts/test_ood_palo_alto \
    test_ood_sf_fidi=outputs/rollouts/test_ood_sf_fidi \
  --device cpu \
  --output outputs/evaluation/predictive_sota_local.json \
  --plot-output outputs/plots/calibration_roc_pr.png

# 8. CPU runtime latency scaling benchmark across N = 16, 32, 64, 128, 256 vehicles
python -m swarm benchmark \
  --checkpoint models/sota_local_gpu/neural_dbn.pt \
  --sizes 16 32 64 128 256 \
  --repeats 20 \
  --output outputs/benchmark/scaling_report.json \
  --plot-output outputs/plots/latency_scaling.png

# 9. Rebuild multi-city regulated/unregulated networks, collect v0.3 multi-city rollouts, and train + calibrate
python -m swarm build-nets --repo-root . --no-osm-download
python -m swarm collect \
  --scenario grid3x3_nominal grid3x3_rush_asymmetric grid3x3_noisy_dropout grid3x3_unregulated_weave grid3x3_unregulated_peds grid3x3_mixed_events cambridge_harvard_unregulated_peds cambridge_harvard_mixed_rain manhattan_village_unregulated_weave manhattan_village_mixed_rush \
  --split train --workers 8 --max-windows-per-episode 3 --window-len-steps 24 --output-dir outputs/rollouts/train
python -m swarm collect \
  --scenario grid3x3_nominal grid3x3_rush_asymmetric grid3x3_noisy_dropout grid3x3_unregulated_weave grid3x3_unregulated_peds grid3x3_mixed_events cambridge_harvard_unregulated_peds cambridge_harvard_mixed_rain manhattan_village_unregulated_weave manhattan_village_mixed_rush \
  --split val --workers 8 --max-windows-per-episode 3 --window-len-steps 24 --output-dir outputs/rollouts/val
python -m swarm train \
  --train-dir outputs/rollouts/train \
  --val-dir outputs/rollouts/val \
  --output-checkpoint models/sota_local_gpu/neural_dbn.pt \
  --report-path models/sota_local_gpu/training_report.json \
  --preset sota_local \
  --device cuda \
  --precision bf16
```

---

## Repository Code Map

```text
├── configs/
│   ├── networks/                 # 12 compiled SUMO .net.xml (grid3x3, grid4x4, palo_alto, sf_fidi, cambridge, manhattan + *_unregulated) & OSM 3D footprints
│   └── scenarios/                # Multi-city, 3-regime, regulated & signal-free weaving JSON scenario configs
├── docs/
│   ├── EMPIRICAL_GROUNDING.md    # Literature-backed kinematics, human Krauss, pedestrian HCM/MUTCD, weather, & V2X tables
│   ├── METHODS.md                # Full mathematical & algorithmic specification matching the v0.3 codebase
│   ├── RESULTS.md                # Empirical record across closed-loop episodes, calibration shards, & limitations
│   └── FUTURE_ITERATIONS.md      # Deferred Continual Learning & Online Self-Play architectural design note
├── examples/validation/          # Version-controlled <100 KB ground-truth JSON summaries & 300-DPI PNG figures
├── notebooks/
│   └── train_colab_gpu.ipynb     # Turn-key Google Colab GPU training, 4-head L-BFGS-B calibration, & multi-city OOD eval
├── scripts/
│   ├── build_networks.py         # Multi-city regulated & unregulated SUMO network compiler wrapper
│   └── render_blender_showcase.py# End-to-end 60 fps Cycles Metal signal-free weaving showcase generator
├── swarm/
│   ├── cli.py                    # 11-subcommand CLI (build-nets, collect, train, eval-predictive, simulate, evaluate, benchmark, render-3d, demo, live, render-blender)
│   ├── config.py                 # Frozen v0.3 configs, 3-regime fleets, MODEL_PRESETS, & disjoint seed locks
│   ├── contracts.py              # SCHEMA_VERSION = 3 cross-slice schemas, 28D/16D/24D/8D registries, & POMDP firewall
│   ├── logging_utils.py          # Typed SwarmError hierarchy, numerical/PSD/simplex/DAG invariant guards
│   ├── env/                      # SUMO libsumo/traci adapter (+ LiveGodModeAdapterProtocol), 2D ConflictCellSpec/CrosswalkSpec, ObservationChannel, CityBeliefTracker
│   ├── dbn/                      # CandidateGraph, 28D/16D/24D/8D features, STGraphTransformerDBN, Causal Noisy-OR CPDs, weaving heads, LBP, 4-head L-BFGS-B calibration
│   ├── control/                  # FactoredSwarmCoordinator, Damped Max-Sum, PriorityDAGScheduler, 2D signal-free weaving, CBF shield, emergency preemption, baselines
│   ├── pipelines/                # Multi-regime rollout collector, causal/weaving labeler, TBPTT trainer, multi-process evaluator, Wilcoxon/Holm statistics
│   └── viz/                      # Live God-Mode WebSocket/WebGL2 sandbox, offline SoA+Gzip 3D HTML viewer, 60 fps C^2 Blender Cycles Metal renderer, & 2D plots
└── tests/                        # Unit & integration suites enforcing AST firewall, POMDP honesty, mathematical, WebGL2, & Blender invariants
```
