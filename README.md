# City-Scale Neurally Updated Dynamic Bayesian Networks for Regulated & Signal-Free Autonomous Vehicle Swarm Coordination (`v0.3.0`)

[![Tests](https://img.shields.io/badge/pytest-v0.3.0%20verified-success)](tests/)
[![Simulator](https://img.shields.io/badge/SUMO-libsumo%20%2F%20traci-blue)](swarm/env/sumo_adapter.py)
[![Schema](https://img.shields.io/badge/Schema-v3%20%7C%20v0.3.0-purple)](swarm/contracts.py)

A research-grade framework for **multi-city, multi-regime autonomous vehicle (AV) swarm coordination under partial observability** in [Eclipse SUMO](https://eclipse.dev/sumo/)—spanning **regulated traffic signals** and **100% signal-free (`unregulated`) continuous 2D intersection weaving**. At every $0.5\text{ s}$ decision tick (`2 Hz`), a **Heterogeneous Spatio-Temporal Graph Transformer (`STGraphTransformerDBN`, `SCHEMA_VERSION = 3`)** amortizes directed causal structure updates, Generalized Causal Noisy-OR conditional probability distributions (CPDs), and continuous 2D conflict-cell weaving offsets over filtered kinematic, turn-intent, and pedestrian crosswalk beliefs—generalizing zero-shot across **four real-world OpenStreetMap urban districts** (**Downtown Palo Alto**, **SF Financial District / Market St**, **Cambridge Harvard Square**, and **Manhattan Greenwich Village**) across **three empirically grounded traffic regimes** (`pure_av_no_peds`, `pure_av_with_peds`, `mixed_human_av_peds`) without simulator ground-truth leakage.

![Blender 4.5 LTS Apple M5 Max Metal Cycles — SF Financial District Signal-Free Weaving](examples/validation/blender_sf_fidi_chase_weave.png)

*Headless Blender 4.5 LTS Cycles Metal GPU showcase (`1920×1080`, `60 fps` $C^2$-continuous trajectory spline export with exact `0.00000000 m` knot error) on Zero-Shot OpenStreetMap **San Francisco Financial District** (`sf_fidi_unregulated_weave`, `seed=3000`): `STGraphTransformerDBN` negotiates 100% signal-free (`0` traffic lights, `0` stop signs) 2D swept-polygon `ConflictCellSpec` weaving across angled downtown intersections.*

![Blender 4.5 LTS Apple M5 Max Metal Cycles — Cambridge Harvard Square Wet-Rain Pedestrian Yielding](examples/validation/blender_cambridge_wet_rain_peds.png)

*Wet-rain (`grip_mu = 0.62`) mixed human+AV+jaywalker coordination in **Cambridge Harvard Square** (`cambridge_harvard_mixed_rain`, `seed=3000`), showing active crosswalk pedestrian yielding, specular wet-asphalt reflections, and extruded OpenStreetMap 3D buildings.*

---

## Documentation & Release Artifacts

- **[Mathematical & Algorithmic Specification (`docs/METHODS.md`)](docs/METHODS.md)**: POMDP Boundary Locks A/B/C, Joseph-form OOSM Kalman + $\mathrm{Cat}(K_c)$ turn + crosswalk pedestrian belief filtering, heterogeneous `STGraphTransformerDBN` (`28D/16D/24D/8D`), Generalized Causal Noisy-OR CPDs, continuous weaving offset/clearance heads, division-free prefix-suffix LBP, 2D `ConflictCellSpec` weaving + friction-scaled CBF safety shield, and non-parametric statistical protocol.
- **[Empirical Grounding & Physical Constants (`docs/EMPIRICAL_GROUNDING.md`)](docs/EMPIRICAL_GROUNDING.md)**: Literature-grounded kinematics, vehicle hulls/wheelbases, NGSIM/HighD/inD human `Krauss` distributions, HCM 7th Ed / MUTCD pedestrian crosswalk speeds & gap acceptance, AASHTO wet/snow `grip_mu` friction scaling, curb delivery durations, and Gilbert-Elliott urban-canyon V2X dropout bursts.
- **[Complete Empirical Record & Honest Limitations (`docs/RESULTS.md`)](docs/RESULTS.md)**: Full un-cherry-picked tables across **2,400 closed-loop v0.3.0 episode records** on `TEST_SEEDS = 3000..3014` (`1,410` main + `420` cross-mode weaving vs. signals + `450` ablations + `120` XL scaling, **`0` teleports**), **4 held-out multi-city & Zero-Shot OOD predictive splits**, CPU latency scaling (`N = 16..256`), and transparent safety–throughput Pareto / failure-mode analysis.
- **[Deferred Roadmap (`docs/FUTURE_ITERATIONS.md`)](docs/FUTURE_ITERATIONS.md)**: Architectural specification for deferred Continual Learning, Online Self-Play, and steep-grade `10 Hz` `CBF-QP` longitudinal tracking.

---

## Three Complementary 3D Engines (`swarm/viz/`)

1. **Live Interactive 3D "God-Mode" Web Sandbox (`python -m swarm live`, [`swarm/viz/live_server.py`](swarm/viz/live_server.py))**:
   - Pure-stdlib `asyncio` HTTP + RFC-6455 WebSocket server streaming live $0.5\text{ s}$ SUMO + Neural DBN steps to a `60–120 Hz` cubic-Hermite interpolated WebGL2 city engine (`0` external CDN requests).
   - Mutate the live city on the fly: toggle **Regulated Signals vs. Signal-Free Pure Weaving**, switch **Traffic Regimes** (`pure_av_no_peds`, `pure_av_with_peds`, `mixed_human_av_peds`) & live AV/Pedestrian/Jaywalk sliders, click any 3D street lane to place/clear **Roadblocks**, park **Curb Delivery Vans**, or dispatch **Emergency Vehicles**, toggle **Wet Rain (`grip_mu`)** & **V2X Dropout**, trigger **Rush Waves**, and hot-swap across **12 policies** and **6 urban networks**.
2. **Photorealistic Headless Blender Cycles Metal Renderer (`python -m swarm render-blender`, [`swarm/viz/blender_render.py`](swarm/viz/blender_render.py))**:
   - Resamples recorded SUMO trajectories to `60 fps` $C^2$-continuous splines (`max_pos_err = 0.00000000 m`) with 1:1 collider dimensions (`length_m`, `width_m`, `wheelbase_m`), Ackermann front-wheel steering, wheel spin, damped suspension pitch/roll, walking pedestrian stride animation, Nishita physical sky, procedural PBR asphalt/wet-rain puddles/zebra crosswalks/extruded OSM buildings, and renders 1080p MP4s + hero stills on Apple Silicon Metal GPU.
3. **Self-Contained Offline WebGL2 Split-Screen HTML Replays (`python -m swarm demo` / `render-3d`, [`swarm/viz/viewer_3d.py`](swarm/viz/viewer_3d.py))**:
   - Compiles single or synchronized dual-policy trajectories into standalone Gzip+Base64 `soa_v2` HTML files (`5.5–7.3 MB`, `0` external URLs, `1,080` frames each):
     - `outputs/replays/palo_alto_unregulated_weave_neural_vs_fcfs_seed3000.html` (`6.70 MB`)
     - `outputs/replays/sf_fidi_unregulated_weave_neural_vs_unsignalized_seed3000.html` (`5.52 MB`)
     - `outputs/replays/sf_fidi_mixed_canyon_events_neural_vs_maxpressure_seed3000.html` (`7.22 MB`)
     - `outputs/replays/cambridge_harvard_mixed_rain_neural_vs_maxpressure_seed3000.html` (`7.28 MB`)

---

## System Architecture

The runtime pipeline enforces three test-locked invariants: **Boundary Lock A** (degree-agnostic corridors & turn simplices), **Boundary Lock B** (`model.eval()` hard-DAG validation + 4-head L-BFGS-B temperature calibration on disjoint `VAL_SEEDS`), and **Boundary Lock C** (static AST POMDP observation firewall + zero `setSpeed`/reroute/V2X overrides on human vehicles).

```mermaid
flowchart LR
    subgraph SIM["Eclipse SUMO Multi-Regime Physics (Δt = 0.5 s)"]
        SUMO["6 AV IDM + 3 Human Krauss + Pedestrians + Grip μ_t"]
        OBS["ObservationChannel: Noisy Radar + Crosswalk Sensors + Lossy V2X"]
        SUMO --> OBS
    end

    subgraph BEL["POMDP Belief Filtering (Boundary Lock C)"]
        KF["CityBeliefTracker: Joseph-Form OOSM Kalman + Cat(K_c) Turn + CrosswalkBelief"]
        OBS -->|"ObservationBatch"| KF
    end

    subgraph DBN["Heterogeneous Spatio-Temporal Graph Transformer DBN (v3)"]
        CAND["O(N_t) CandidateGraph (K_cand = 20, 2D ConflictCell Features)"]
        GT["STGraphTransformerDBN: 28D/16D/24D/8D + Decay-GRU + Weaving/Clearance Heads"]
        PGM["Markov Edge Prior + Causal Noisy-OR CPDs + Precedence DAG (K_max = 6)"]
        LBP["3-Sweep Division-Free Multiplicative LBP + 4-Head L-BFGS-B T_cal"]
        KF -->|"SwarmBeliefState"| CAND --> GT --> PGM --> LBP
    end

    subgraph CTRL["Factored Regulated & Signal-Free Swarm Coordinator"]
        MS["5-Iter Damped Max-Sum + Continuous Weaving Offset Negotiation"]
        DAG["PriorityDAGScheduler: Conflict-Free TLS or 2D ConflictCell Reservations"]
        ACT["Eco-Glide + Emergency Preemption + Public Route Costs + VoI V2X + 2D CBF"]
        LBP -->|"DBNStateSnapshot"| MS --> DAG --> ACT
    end

    ACT -->|"SwarmControlAction (AV-only Speeds, TLS, Public Costs, V2X)"| SUMO
```

---

## Headline Empirical Summary (`v0.3.0`, `TEST_SEEDS = 3000..3014`, `0` Teleports)

Trained strictly on In-Distribution (`grid3x3_*`, `cambridge_harvard_*`, `manhattan_village_*`) non-neural rollouts (`TRAIN_SEEDS = 1000..1039`, calibrated on `VAL_SEEDS = 2000..2009`), with `grid4x4_incident`, Downtown `palo_alto_*`, and angled `sf_fidi_*` evaluated **100% Zero-Shot OOD** on `TEST_SEEDS = 3000..3014` (`10,000` paired bootstrap resamples + two-sided Wilcoxon + step-down Holm-Bonferroni; full tables in [`docs/RESULTS.md`](docs/RESULTS.md)):

### 1. Pure-AV Regulated & Signal-Free Weaving Highlights (`sota_local`, `3.60M` Params)

| Scenario *(Mode & Distribution)* | `neural_dbn` *(Ours)* | `online_bic_dbn` | `fcfs_reservation` | `actuated_signal` / `unsignalized` | `max_pressure_signal` | Key Paired Outcome (`n = 15` Seeds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`grid3x3_nominal`** *(Regulated, ID)* | **`42.43 s`** (`13.6 cs`) | `66.30 s` | `53.17 s` | `65.86 s` (`543.5 cs`) | `41.23 s` (`ns`) | **`-36.0%` vs BIC, `-35.6%` vs Actuated (`-97.5%` spillback), `-20.2%` vs FCFS (`***`, `15/0/0`)**; ties Max-Pressure (`ns`). |
| **`grid3x3_noisy_dropout`** *(Regulated, ID Stress)* | **`91.47 s`** (`67.2 cs`) | `228.15 s` | `123.31 s` | `114.01 s` (`1,348.3 cs`) | **`78.01 s`** | **`-59.9%` vs BIC, `-25.8%` vs FCFS, `-19.8%` vs Actuated (`-95.0%` spillback, `***`, `15/0/0`)**; trails passive Max-Pressure (`+13.5 s`). |
| **`grid4x4_incident`** *(Regulated, Zero-Shot OOD)* | **`95.25 s`** (`89.1 cs`) | `230.38 s` | `121.39 s` | `126.53 s` (`2,153.2 cs`) | **`83.56 s`** | **`-58.7%` vs BIC, `-24.7%` vs Actuated (`-95.9%` spillback), `-21.5%` vs FCFS (`***`, `15/0/0`)**; trails passive Max-Pressure (`+11.7 s`). |
| **`sf_fidi_unregulated_weave`** *(Signal-Free, Zero-Shot OOD)* | **`130.91 s`** (`47.0` coll) | `139.24 s` | `129.24 s` (`ns`, `67.5` coll) | `18.13 s` (**`314.1` coll**) | — | **`-6.0%` vs BIC (`*`), `-8.2%` vs Indep (`***`, `15/0/0`), `-27.6%` spillback & `-30.3%` collisions vs FCFS, `-85.0%` collisions vs Unsignalized**. |
| **`cambridge_harvard_unregulated_peds`** *(Signal-Free + Jaywalk)* | **`221.83 s`** (**`69.8` coll**) | `228.07 s` (`216.1` coll) | `218.14 s` (`257.3` coll) | `11.97 s` (`217.5` coll) | — | **`-2.7%` to `-4.2%` delay vs DBNs (`***`)** while slashing collisions **`-67.7%` vs BIC** and **`-72.9%` vs FCFS**. |

![Multi-City & 3-Regime Swarm Coordination Overview](examples/validation/fig1_scenario_delay_spillback.png)

### 2. Matched-City-Seed Cross-Mode Weaving vs. Signals (`420` Episodes, `cohort_parity_verified = True`)

- **Irregular Historic Cambridge (`crossmode_cambridge_harvard`)**: 100% signal-free `neural_dbn_unregulated` (`237.99 s`) **significantly beats** `neural_dbn_regulated` (`249.93 s`) by **`-11.94 s` (`-4.78%`, $p_{\text{Holm}} = 0.00171$ `**`, `13/0/2`)** and cuts spillback by **`-18.5%`**.
- **Zero-Shot OOD Palo Alto (`crossmode_palo_alto`) & SF FiDi (`crossmode_sf_fidi`)**: Signal-free weaving boosts non-stop junction traversal (`63.5% → 68.0%` on Palo Alto, statistical delay tie `-0.82 s ns`, `-99.3%` collisions vs unsignalized `2.53` vs `347.0`; `65.4% → 73.4%` on SF FiDi, `-82.5%` collisions vs regulated DBN `11.60` vs `66.20`), whereas on high-volume orthogonal **`crossmode_grid3x3`**, regulated phase-platooning (`69.97 s`) beats single-slot 2D weaving (`220.81 s`).

![Matched-City-Seed Cross-Mode Weaving vs Signals](examples/validation/fig6_crossmode_weaving_vs_signals.png)

### 3. Predictive Calibration, Compute Scaling (`N = 16..256`), & Honest Safety–Throughput Frontier

- **GPU Checkpoints & Predictive Generalization**: `sota_local` (`3.60M` params, `NVIDIA L4`, `mean_roc_auc = 0.9697`) and `sota_cloud_xl` (`26.51M` params, `NVIDIA A100-80GB`, `mean_roc_auc = 0.9714`) achieve **`0.920–0.965` causal edge ROC-AUC**, **`0.958–0.991` posterior delay ROC-AUC**, and **`0.36–0.58 s` continuous weaving arrival-offset MAE** across ID and Zero-Shot OOD cities.
- **Sublinear Real-Time CPU Scaling**: `neural_dbn` (`sota_local`) scales sublinearly at **`~O(N^0.61)`**, executing in **`24.58 ms` median (`26.83 ms` P95) at `N = 256` vehicles** on a single CPU thread (well inside the `50 ms` `2 Hz` real-time budget), whereas `online_bic_dbn` (`81.07 ms`, `~O(N^1.44)`) and `unconstrained_bic` (`174.33 ms`, `~O(N^1.81)`) violate real-time constraints.

![CPU Runtime Latency Scaling](examples/validation/fig5_latency_scaling_loglog.png)

> [!IMPORTANT]
> **Radical Empirical Honesty & The Safety–Throughput Pareto Frontier (Full Details in [`docs/RESULTS.md` §6](docs/RESULTS.md#6-radical-empirical-honesty-the-safetythroughput-pareto-frontier--physical-failure-modes))**
> - **Pedestrian & Signal-Free Safety vs. Raw Delay**: Passive controllers (`max_pressure_signal`, `actuated_signal`, `fixed_signal`, `unregulated_unsignalized`) issue **zero longitudinal `setSpeed` overrides and zero active crosswalk/conflict-cell CBF holds**, posting lower raw travel delay on pedestrian/mixed/unregulated cities at the expense of **`53.5–162.9` pedestrian collisions/episode** and **`214.8–347.0` signal-free crashes/episode**. By contrast, `neural_dbn` cuts **pedestrian collisions by `-24.4%` to `-94.2%` across every single pedestrian scenario** (e.g., `9.47` vs `162.87` on Manhattan `-94.2%`; `15.67` vs `158.80` on SF FiDi `-90.1%`; `7.13` vs `53.47` on Palo Alto `-86.7%`).
> - **Baseline Wins & Steep-Grade Limitation**: We report every baseline win unedited—including `max_pressure_signal` on pure-AV `grid3x3_noisy_dropout`/`grid4x4_incident`, `fixed_route` on symmetric `grid4x4_incident` (`85.07 s` vs `95.25 s`), and elevated low-speed SUMO rear-end step contacts (`4,213.9` vs passive TLS `125–174`) induced by $2\text{ Hz}$ `setSpeed` clamping behind human drivers on hilly `sf_fidi_mixed_canyon_events`.

---

## Quickstart & Verified CLI Workflows ([`swarm/cli.py`](swarm/cli.py))

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev]"

# 1. Run full verification test suite (AST POMDP firewall, Kalman PSD, DAG acyclicity, LBP, Max-Sum, CBF, 3D & Blender)
pytest -v

# 2. Launch real-time interactive 3D WebGL2 God-Mode sandbox connected live to SUMO + Neural DBN
python -m swarm live \
  --scenario palo_alto_mixed_events \
  --policy neural_dbn \
  --checkpoint models/neural_dbn.pt \
  --port 8765 \
  --open-browser

# 3. Open any pre-built offline 3D split-screen WebGL2 replay directly in a browser
open outputs/replays/palo_alto_unregulated_weave_neural_vs_fcfs_seed3000.html
open outputs/replays/sf_fidi_unregulated_weave_neural_vs_unsignalized_seed3000.html

# 4. Reproduce the complete 6-stage v0.3 evaluation suite (main, crossmode, ablations, scaling, plots, replays)
python scripts/run_v03_evaluation_suite.py \
  --checkpoint models/neural_dbn.pt \
  --workers 8

# 5. Export 60 fps C^2 trajectories & render photorealistic Cycles urban weaving stills + MP4 on Apple Metal
python -m swarm render-blender \
  --scenario sf_fidi_unregulated_weave \
  --policy neural_dbn \
  --checkpoint models/neural_dbn.pt \
  --seed 3000 \
  --camera street_chase_weave \
  --output-dir outputs/blender/sf_fidi_neural_dbn
```

---

## Repository Code Map

```text
├── configs/
│   ├── networks/                 # 12 compiled SUMO .net.xml (grid3x3, grid4x4, palo_alto, sf_fidi, cambridge, manhattan + *_unregulated) & OSM 3D footprints
│   └── scenarios/                # 17 multi-city, 3-regime, regulated & signal-free weaving JSON scenario configs + 4 crossmode cohorts
├── docs/
│   ├── EMPIRICAL_GROUNDING.md    # Literature-backed kinematics, human Krauss, pedestrian HCM/MUTCD, weather, & V2X tables
│   ├── METHODS.md                # Full mathematical & algorithmic specification matching the v0.3.0 codebase
│   ├── RESULTS.md                # Complete un-cherry-picked record across 2,400 episode records, 4 OOD splits, & limitations
│   └── FUTURE_ITERATIONS.md      # Deferred Continual Learning, Online Self-Play, & 10 Hz CBF-QP roadmap
├── examples/validation/          # Version-controlled <100 KB v0.3 JSON summaries, 300-DPI PNGs, & 1080p Metal Cycles stills
├── notebooks/
│   └── train_colab_gpu.ipynb     # Turn-key Google Colab GPU training, 4-head L-BFGS-B calibration, & multi-city OOD eval
├── scripts/
│   ├── build_networks.py         # Multi-city regulated & unregulated SUMO network compiler wrapper
│   ├── render_blender_showcase.py# End-to-end 60 fps Cycles Metal signal-free weaving showcase generator
│   └── run_v03_evaluation_suite.py # 6-stage deterministic v0.3 evaluation, cross-mode, ablation, scaling, plot, & replay orchestrator
├── swarm/
│   ├── cli.py                    # 11-subcommand CLI (build-nets, collect, train, eval-predictive, simulate, evaluate, benchmark, render-3d, demo, live, render-blender)
│   ├── config.py                 # Frozen v0.3 configs, 3-regime fleets, MODEL_PRESETS, & disjoint seed locks
│   ├── contracts.py              # SCHEMA_VERSION = 3 cross-slice schemas, 28D/16D/24D/8D registries, & POMDP firewall
│   ├── logging_utils.py          # Typed SwarmError hierarchy, numerical/PSD/simplex/DAG invariant guards
│   ├── env/                      # SUMO libsumo/traci adapter (+ LiveGodModeAdapterProtocol), 2D ConflictCellSpec/CrosswalkSpec, ObservationChannel, CityBeliefTracker
│   ├── dbn/                      # CandidateGraph, 28D/16D/24D/8D features, STGraphTransformerDBN, Causal Noisy-OR CPDs, weaving heads, LBP, 4-head L-BFGS-B calibration
│   ├── control/                  # Damped Max-Sum, PriorityDAGScheduler, MaxPressureController, EcoGlide, Public Routing, VoI V2X, & 2D CBF Safety Shield
│   ├── pipelines/                # Multi-city rollout collector, offline causal labeler, TBPTT trainer, evaluator, non-parametric stats, & CPU benchmark
│   └── viz/                      # Live WebGL2 God-Mode server, offline split-screen 3D SoA viewer, 300-DPI journal plots, & 60 fps Blender Cycles Metal pipeline
└── tests/                        # Comprehensive unit, integration, AST firewall, live server, & Blender showcase test suite
```
