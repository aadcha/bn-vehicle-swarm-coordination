# Future Iterations Roadmap & Deferred Research Pillars (`v0.3.0+`)

## Roadmap Status in `v0.3.0`

Two pillars originally drafted in the `v0.2.0` roadmap have been **promoted and implemented in `v0.3.0`**:

1. **Signal-Free Continuous Intersection Weaving & Multi-City / Multi-Regime Realism (`swarm/env/`, `swarm/dbn/`, `swarm/control/`)**:
   - Real-world multi-city OpenStreetMap networks (Downtown Palo Alto, San Francisco Financial District angled diagonal junctions, Cambridge / Manhattan irregular blocks) alongside procedural grids, exported in both `regulated` (TLS/crosswalk) and 100% signal-free `unregulated` (zero traffic lights, zero stop signs) variants.
   - Exact 2D swept-polygon internal connection conflict cells (`ConflictCellSpec`) and crosswalk conflict links (`CrosswalkSpec`), paired with a continuous arrival-offset / clearance head on `STGraphTransformerDBN`, Damped Max-Sum micro-slot negotiation, Varaiya (2013) `max_pressure_signal` baseline, and a 2D Control Barrier Function (`ObservableSafetyFilter`) respecting tire-road friction (`grip_mu`), emergency vehicles, crosswalk pedestrians/jaywalkers, and uncommandable human drivers across three explicit regimes (`pure_av_no_peds`, `pure_av_with_peds`, `mixed_human_av_peds`).
2. **Photorealistic Headless Blender Cycles (`bpy` + Metal) & Real-Time Interactive "God-Mode" WebGL2 Sandbox (`swarm/viz/`)**:
   - Sub-tick $C^2$-continuous 60 fps trajectory exporter (`swarm/viz/blender_export.py`) and headless Apple Silicon Metal Cycles renderer (`swarm/viz/blender_render.py`) with 1:1 collider dimensions (`length_m`, `width_m`, `wheelbase_m`), multi-class PBR vehicles, rotating/steering wheels, extruded OSM 3D buildings, and intersection-weaving camera rigs (inspired by [*CINEMATIC CITY Blender 4.4*](https://www.youtube.com/watch?v=4nPSwmwsa7g)).
   - Zero-dependency HTTP + RFC-6455 WebSocket live God-Mode 3D sandbox (`swarm live`, `swarm/viz/live_server.py`) mutating the live closed-loop SUMO + DBN simulation in real time.

---

## Deferred Beyond `v0.3.0`: Continual Learning, Online Structure Adaptation, & Multi-Agent Self-Play

Per `v0.3.0` architectural scope, **online continual learning and closed-loop multi-agent self-play are explicitly deferred to future iterations (`v0.4.0+`)**, keeping offline-calibrated Dynamic Bayesian Networks (`STGraphTransformerDBN` + Generalized Causal Noisy-OR CPDs + Division-Free LBP) as the fixed runtime inference core.

### 1. Why Continual Learning & Self-Play Are Deferred in `v0.3.0`
- **Causal Label Delay & Horizon Non-Stationarity**: Supervision targets $(y_{\text{delay}}, \tau_{\text{delay}}, y_{\text{spill}}, y_{\text{edge}}, \Delta t_{\text{weave}})$ depend on future causal windows $[t, t + H_p]$ ($H_p = 6.0\text{ s}$). Updating neural edge/CPD parameters online before the horizon resolves introduces censored-window bias and policy-induced covariate shift.
- **Boundary Lock B Calibration Guarantees**: Our uncertainty-aware coordination relies on post-hoc `model.eval()` hard-DAG L-BFGS-B temperature scaling (`calibration.py`) over held-out validation trajectories (`VAL_SEEDS = 2000..2009`). Unconstrained online gradient updates can silently degrade Expected Calibration Error (ECE) on edge probabilities $\omega_{j\to i}$, destabilizing downstream Noisy-OR LBP beliefs and VoI V2X polling.
- **Mixed-Traffic Safety & Real-Time Determinism**: In `mixed_human_av_peds` with uncommandable human drivers and jaywalking pedestrians, sub-50 ms deterministic CPU/GPU inference latency without background backward-pass jitter is prioritized.

### 2. Target Architecture for `v0.4.0+` Continual DBN Learning
1. **Delayed-Horizon Experience Replay & Conjugate / LoRA CPD Adaptation**:
   - Maintain a FIFO ring buffer sealing observation windows at $t - H_p$ once observable realized travel-time residuals $\hat{\tau}_i - \mathbb{E}[\tau_i \mid b_{t-H_p}]$ mature (strictly from observable corridor exit detectors, preserving Boundary Lock C).
   - Freeze the core `STGraphTransformerDBN` trunk and adapt only (a) rank-4 LoRA adapters on edge/offset heads and (b) Bayesian Dirichlet/Beta sufficient statistics on corridor-specific Noisy-OR leak probabilities under a KL trust-region constraint $D_{\text{KL}}(p_\theta \,\|\, p_{\theta_{\text{anchor}}}) \le \delta_{\text{KL}}$.
2. **Safety-Shielded Closed-Loop Self-Play & Adversarial Stress Curricula**:
   - Train residual arrival-offset policies via counterfactual closed-loop rollouts (DAgger / Group-Relative PPO over continuous weaving advisories $\Delta t_i$) against a population of calibrated human behavioral clones and adversarial jaywalking/curb-blockage generators.
   - Enforce a **Simplex Safety Architecture**: every learned self-play advisory passes through the deterministic 2D Conflict-Cell Control Barrier Function (`ObservableSafetyFilter`), ensuring zero swept-polygon overlap even under exploratory or drifting neural proposals.
3. **Online Calibration Drift Guard**:
   - Continuously track sliding-window Brier score and 10-bin ECE on realized corridor delays; automatically anneal toward `online_bic_dbn` + conservative CBF headways whenever OOD calibration drift exceeds a pre-registered threshold.
4. **Steep-Grade Mixed-Traffic Longitudinal Control & Jerk-Continuous Actuation (`sf_fidi_mixed_canyon_events` Lesson)**:
   - Closed-loop v0.3 evaluation on hilly, acute-angled San Francisco Financial District corridors (`sf_fidi_mixed_canyon_events`) revealed that while active crosswalk/conflict-cell yielding slashes pedestrian collisions by **-90.1%** (`15.67` vs `158.80` on `max_pressure_signal`), discrete $2\text{ Hz}$ longitudinal `setSpeed` overrides behind stochastic human `Krauss` drivers on steep grades induce elevated low-speed SUMO rear-end step contacts (`4,213.9` vs passive TLS `125–174`).
   - In `v0.4.0+`, replace step-wise `setSpeed` overrides with continuous QP-solved Control Barrier Function (`CBF-QP`) acceleration trajectories coupled to road-grade pitch compensation (`g \sin\theta_{\text{grade}}`) and higher-frequency ($10\text{ Hz}$) low-level onboard MPC tracking.
