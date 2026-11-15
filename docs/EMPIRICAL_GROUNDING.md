# Empirical Grounding & Transport Engineering Calibration (`EMPIRICAL_GROUNDING`)

This document establishes the peer-reviewed empirical foundation, statistical distributions, physical vehicle kinematics, pedestrian behavioral dynamics, origin-destination (OD) demand models, and environmental hazard parameters governing **v0.3.0** of `bn-vehicle-swarm-coordination`. Every parameter tabulated below maps directly to executable configuration contracts in [`swarm/config.py`](../swarm/config.py), microscopic SUMO generation and sensor channels in [`swarm/env/`](../swarm/env/), and the observable 2D conflict-spline / longitudinal safety shield in [`swarm/control/safety.py`](../swarm/control/safety.py).

---

## 0. Scientific Integrity & POMDP Firewall Invariants

All empirical parameters are subject to four hard simulation and observability invariants enforced across [`swarm/`](../swarm/) and [`tests/`](../tests/):

1. **Honest Closed-Loop Microscopic Physics**: Every episode runs inside headless Eclipse SUMO (`libsumo` / `traci`) at $\Delta t = 0.5\text{ s}$ (`2 Hz`) with mandatory internal-junction collision checking (`--collision.check-junctions true`) and disabled teleportation (`--time-to-teleport -1`). No vehicle trajectory, weaving clearance, or God-Mode mutation is ever scripted or kinematically faked outside SUMO physics.
2. **Uncontrollable Human Drivers in Mixed Autonomy**: In `mixed_human_av_peds`, human-driven classes (`is_autonomous = False`) evolve purely under endogenous SUMO car-following (`Krauss` stochastic dawdling + perception-reaction step lag) and `LC2013` lane-changing. `SumoSimulationAdapter` enforces a hard runtime guard forbidding `setSpeed` overrides or V2X queries on any human-driven vehicle.
3. **Boundary Lock C (POMDP Observation Firewall)**: Runtime perception ([`swarm/env/observations.py`](../swarm/env/observations.py), [`swarm/env/belief.py`](../swarm/env/belief.py)), neural DBN inference ([`swarm/dbn/`](../swarm/dbn/)), and control ([`swarm/control/`](../swarm/control/)) observe **only** noisy radar states, physical blinker states, crosswalk occupancy detectors, ambient surface grip $\mu$, and observable V2X / emergency siren beacons (`is_v2x_av`, `is_emergency`). Hidden vehicle destinations, routes, and internal human driver aggressiveness labels are strictly unobservable.
4. **SUMO Sub-Second Action-Step Divisibility**: SUMO requires every `<vType>` perception-reaction interval `actionStepLength` ($\tau_{\text{act}}$) to be an exact positive integer multiple of `--step-length` ($\Delta t = 0.5\text{ s}$). Accordingly, autonomous, emergency, and hyper-alert aggressive classes operate at $\tau_{\text{act}} = 0.5\text{ s}$ ($1\Delta t$), while nominal and cautious human drivers operate at $\tau_{\text{act}} = 1.0\text{ s}$ ($2\Delta t$).

---

## 1. Microscopic Human Driver & Multi-Class Autonomous Vehicle Profiles

### 1.1 Mathematical Formulations: IDM, Krauss Dawdling, Wiedemann Mapping, & `LC2013`

#### Autonomous Longitudinal Dynamics (`carFollowModel="IDM"`)
Autonomous vehicles (`is_autonomous = True`) execute deterministic, smooth time-continuous Intelligent Driver Model (IDM) longitudinal control (Treiber, Hennecke, & Helbing, 2000; Treiber & Kesting, 2013, Ch. 11), augmented in coordinated mode by `Eco-Glide` / continuous conflict-slot target speeds filtered through [`ObservableSafetyFilter`](../swarm/control/safety.py):

$$
\dot{v}_i = a_k \left[ 1 - \left(\frac{v_i}{v_{0,i}}\right)^\delta - \left(\frac{s^*(v_i, \Delta v_i)}{s_i}\right)^2 \right], \qquad s^*(v_i, \Delta v_i) = s_{0,k} + \max\!\left(0,\; v_i T_k + \frac{v_i \Delta v_i}{2\sqrt{a_k b_k}}\right),
$$

where $\delta = 4$ is the free-flow acceleration exponent, $s_i = s_{\text{lead}} - s_i - L_{\text{lead}}$ is net bumper-to-bumper gap, $\Delta v_i = v_i - v_{\text{lead}}$ is closing rate, $s_{0,k}$ (`min_gap_m`) is standstill jam clearance, $T_k$ (`tau_s`) is desired time gap, $a_k$ (`accel_mps2`) is maximum comfort acceleration, and $b_k$ (`decel_mps2`) is comfortable braking deceleration. Consistent with field-tested Cooperative Adaptive Cruise Control (CACC) systems (Kesting, Treiber, & Helbing, 2010; Milanés & Shladover, 2014), V2X-enabled passenger AVs sustain shorter, zero-dawdling time headways ($T_k \in [0.85, 1.00]\text{ s}$, $\sigma_k = 0.0$) than unassisted human drivers while respecting strict passenger jerk and lateral acceleration envelopes.

#### Human Driver Dynamics (`carFollowModel="Krauss"` + Reaction Step Lag)
In SUMO, pure `IDM` is deterministic and ignores the `<vType>` `sigma` dawdling attribute. To capture genuine human throttle imperfection, perception-reaction latency, and queue discharge variance without custom C++ plugins, human classes (`is_autonomous = False`) use SUMO's calibrated stochastic safety car-following model (`Krauss`; Krauss, Wagner, & Gawron, 1997) coupled with `actionStepLength` $\tau_{\text{act}} \in \{0.5\text{ s}, 1.0\text{ s}\}$:

$$
v_{\text{safe}, i} = v_{\text{lead}} + \frac{s_i - v_{\text{lead}}\, T_k}{\dfrac{v_i + v_{\text{lead}}}{2 b_k} + T_k}, \qquad v_{\text{des}, i} = \min\!\bigl(v_{0,i},\; v_i + a_k \tau_{\text{act}},\; v_{\text{safe}, i}\bigr), \qquad v_i(t + \tau_{\text{act}}) = \max\!\bigl(0,\; v_{\text{des}, i} - \epsilon_t \, \sigma_k \, a_k \, \tau_{\text{act}}\bigr),
$$

where $\epsilon_t \sim \mathrm{Uniform}(0, 1)$ injects stochastic throttle dawdling proportional to `imperfection_sigma` ($\sigma_k \in [0, 1]$), and individual desired free-flow speed scales road speed limit $v_{\max, e}$ by a truncated Gaussian factor $\eta_i \sim \mathcal{TN}(\mu_{\text{spd}, k},\, \sigma_{\text{spd}, k}^2;\, [0.75, 1.35])$ (`speedFactor`, `speedDev`).

These parameters map directly onto Wiedemann (1974; PTV Wiedemann 99) psycho-physical car-following thresholds:
- Standstill threshold `AX` ($= L_{\text{veh}} + \text{CC0}$) $\leftrightarrow L_k + s_{0,k}$ (`min_gap_m` $\in [1.4, 2.8]\text{ m}$),
- Following time headway `CC1` $\leftrightarrow T_k$ (`tau_s` $\in [0.85, 1.75]\text{ s}$),
- Unconscious following oscillation `CC2` / `SDV` $\leftrightarrow \sigma_k a_k \tau_{\text{act}}$ (`imperfection_sigma` $\in [0.30, 0.50]$),
- Free-flow speed dispersion $\leftrightarrow$ `speed_dev` ($\sigma_{\text{spd}, k} \in [0.06, 0.11]$).

#### Cooperative Lane Changing (`LC2013`)
All classes execute SUMO's four-motivation `LC2013` lane-change controller (Erdmann, 2015: strategic routing, cooperative merging, tactical speed gain, and regulatory keep-right). Willingness to decelerate to create a merge gap for an adjacent blinking vehicle is governed by `lcCooperative` $\in [0, 1]$: `1.00` for coordinated V2X AVs, `0.85` for cautious humans, `0.65` for nominal humans, and `0.20` for aggressive humans.

---

### 1.2 Empirical Calibration of Human Driver Clusters

Trajectory-level maximum-likelihood calibrations on **NGSIM** (US-101 & I-80; Kesting & Treiber, 2008; Punzo, Borzacchiello, & Ciuffo, 2011), **highD** (60,000+ German highway vehicles; Krajewski et al., 2018), and **inD** (11,500+ urban intersection road users; Bock et al., 2020), combined with **SHRP2 Naturalistic Driving Study** brake-reaction distributions (Green, 2000; Markkula et al., 2016), partition urban human drivers into three canonical behavioral archetypes over the human sub-simplex $\mathbf{w}_{\text{Hum}} = (0.25, 0.55, 0.20)$:

1. **Cautious / Timid (`human_cautious`, 25% of human fleet)**: Represents conservative, older, or unfamiliar urban drivers. Unalerted brake perception-reaction time averages $1.0\text{–}1.3\text{ s}$ ($\tau_{\text{act}} = 1.0\text{ s}$), desired time gap lies in the 75th–90th NGSIM/inD percentile ($T = 1.75\text{ s}$, $s_0 = 2.80\text{ m}$), acceleration and braking remain gentle ($a = 1.40\text{ m/s}^2$, $b = 2.20\text{ m/s}^2$), desired speed tracks $6\%$ below posted arterial limits (`speedFactor = 0.94`, `speedDev = 0.06`), dawdling is pronounced ($\sigma = 0.45$), and merge cooperation is high (`lcCooperative = 0.85`).
2. **Nominal / Median Commuter (`human_nominal`, 55% of human fleet)**: Matches median urban arterial commuter trajectories in `inD` and NGSIM (`actionStepLength = 1.0 s`, $T = 1.30\text{ s}$, $s_0 = 2.10\text{ m}$, $a = 1.90\text{ m/s}^2$, $b = 2.80\text{ m/s}^2$, `speedFactor = 1.00`, `speedDev = 0.09`, canonical Krauss dawdling $\sigma = 0.50$, `lcCooperative = 0.65`).
3. **Aggressive / Assertive (`human_aggressive`, 20% of human fleet)**: Matches the 10th–15th percentile short-headway tailgating cluster in NGSIM/highD (`actionStepLength = 0.5 s` reflecting alerted assertive tracking $\tau_r \approx 0.5\text{–}0.7\text{ s}$, $T = 0.85\text{ s}$, $s_0 = 1.40\text{ m}$, brisk throttle/braking $a = 2.75\text{ m/s}^2$, $b = 3.60\text{ m/s}^2$, speeding tendency `speedFactor = 1.10` with wide dispersion `speedDev = 0.11`, lower throttle hesitation $\sigma = 0.30$, and low merge yielding `lcCooperative = 0.20`).

---

### 1.3 Physical Vehicle Dimensions, Fleet Shares, & Occupant Comfort Bounds

#### Real-World Hull Dimensions & Fleet Shares
Urban vehicle class proportions are grounded in the **U.S. EPA *Automotive Trends Report* (2023)** light-duty production breakdown (~50% SUVs, ~32% sedans/compact cars, ~18% pickups/vans) combined with **FHWA *Highway Statistics* Table VM-1** urban arterial VMT shares (light-duty passenger ~87%, urban commercial delivery trucks/vans ~10%, municipal transit buses ~2%, active emergency response ~1%) and metropolitan Bay Area / Northeast EV adoption:

- **`av_compact_ev` (15% of AV fleet)**: Modeled on compact battery-electric hatchbacks (Chevrolet Bolt EV / Volkswagen ID.3): $L = 4.26\text{ m}$, $W = 1.81\text{ m}$, wheelbase $L_{\text{wb}} = 2.77\text{ m}$, curb+occupant mass $m = 1,720\text{ kg}$.
- **`av_sedan` (28% of AV fleet)**: Modeled on midsize electric/hybrid sedans (Tesla Model 3 / Toyota Camry): $L = 4.72\text{ m}$, $W = 1.85\text{ m}$, $L_{\text{wb}} = 2.87\text{ m}$, $m = 1,760\text{ kg}$.
- **`av_suv` (44% of AV fleet)**: Dominant U.S. urban light-duty footprint, modeled on autonomous crossover SUVs (Waymo Jaguar I-PACE / Tesla Model Y / Toyota RAV4): $L = 4.75\text{ m}$, $W = 1.92\text{ m}$, $L_{\text{wb}} = 2.89\text{ m}$, $m = 2,040\text{ kg}$.
- **`av_delivery_van` (10% of AV fleet)**: FHWA Class 2b/3 urban parcel delivery van (Rivian EDV 700 / Mercedes-Benz Sprinter 144" WB / Ford E-Transit, half-laden): $L = 6.30\text{ m}$, $W = 2.13\text{ m}$, $L_{\text{wb}} = 3.66\text{ m}$, $m = 3,150\text{ kg}$.
- **`av_transit_bus` (2% of AV fleet)**: Standard North American 40-ft low-floor municipal transit bus (Gillig Low Floor 40' / New Flyer Xcelsior XE40; APTA Bus Procurement Guidelines): $L = 12.20\text{ m}$ (`40.0 ft`), $W = 2.59\text{ m}$ (`102 in`), $L_{\text{wb}} = 7.21\text{ m}$ (`284 in`), $m = 14,800\text{ kg}$ (curb ~12.9 t plus ~25 passengers).
- **`av_emergency` (1% of AV fleet)**: **NFPA 1917 / NFPA 1900** Type I/III modular automotive ambulance on heavy-duty cutaway chassis (Ford F-450 / E-450 EMS): $L = 6.70\text{ m}$, $W = 2.40\text{ m}$, $L_{\text{wb}} = 4.01\text{ m}$ (`158 in`), $m = 5,600\text{ kg}$, urban Code-3 siren response cap $v_{\max} = 20.10\text{ m/s}$ (`45 mph`, `speedFactor = 1.25`).

#### Biomechanical Comfort & Ackermann Steering Envelope
Passive AV occupants experience significantly greater motion sickness and postural instability than active drivers who brace visually (Hoberock, 1977; Bae et al., 2020). Per **ISO 15622:2018** (Adaptive Cruise Control) and biomechanical occupant preference bounds (Hoberock, 1977; Powell & Palacín, 2015; Bae, Moon, Jhung, Suk, Kim, & Shi, 2020):
- **Seated AV Lateral Acceleration**: $|a_{\text{lat}}| \le a_{\text{lat,max}, k} \le 2.50\text{ m/s}^2$ (`2.15–2.40 m/s²` for passenger EVs/sedans/SUVs; `1.80 m/s²` for high-roof parcel vans; `2.50 m/s²` for ambulance stretcher/rollover safety).
- **Seated AV Longitudinal & Lateral Jerk**: $|\dot{a}| \le j_{\max, k} \le 2.00\text{ m/s}^3$ (`1.65–1.80 m/s³` for passenger AVs; `2.00 m/s³` for ambulance cabin patient care).
- **Standing Transit Bus Passengers**: Unbraced standees lose balance above $0.15g$ longitudinal or lateral acceleration and $1.0\text{ m/s}^3$ jerk (Hoberock, 1977; Powell & Palacín, 2015); `av_transit_bus` is strictly bounded by $a = 1.20\text{ m/s}^2$, $b = 1.50\text{ m/s}^2$, $a_{\text{lat,max}} = 1.40\text{ m/s}^2$, and $j_{\max} = 1.00\text{ m/s}^3$.
- **Ackermann Kinematic Wheelbase Coupling**: For sub-tick 60 fps Blender 4.x (`bpy`) and WebGL2 rendering ([`swarm/viz/`](../swarm/viz/)), front-wheel steering angle $\delta_{\text{steer}}$ along a path of signed curvature $\kappa(s) = 1 / R_{\text{turn}}(s)$ and wheel spin rate $\dot{\phi}_{\text{wheel}}$ satisfy exact kinematic rolling without slip:

$$
\delta_{\text{steer}}(t) = \arctan\!\bigl(L_{\text{wb}, k} \cdot \kappa(s_t)\bigr), \qquad a_{\text{lat}}(t) = v(t)^2 \cdot \kappa(s_t), \qquad \dot{\phi}_{\text{wheel}}(t) = \frac{v(t)}{r_{\text{wheel}, k}}.
$$

---

### 1.4 Master `VehicleTypeSpec` Parameter Table (All 9 Classes)

| `vtype_id` | `is_av` | `is_emerg` | CF Model | $L$ (m) | $W$ (m) | $L_{\text{wb}}$ (m) | Mass (kg) | $s_0$ (m) | $T$ (s) | $\tau_{\text{act}}$ (s) | $a$ ($\text{m/s}^2$) | $b$ ($\text{m/s}^2$) | $b_{\text{emerg}}$ ($\text{m/s}^2$) | $v_{\max}$ (m/s) | `speedFactor` | `speedDev` | $\sigma$ | `lcCoop` | $a_{\text{lat,max}}$ ($\text{m/s}^2$) | $j_{\max}$ ($\text{m/s}^3$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`av_compact_ev`** | `True` | `False` | `IDM` | `4.26` | `1.81` | `2.77` | `1720` | `1.60` | `0.85` | `0.5` | `2.20` | `2.40` | `8.30` | `15.60` | `1.00` | `0.02` | `0.00` | `1.00` | `2.40` | `1.80` |
| **`av_sedan`** | `True` | `False` | `IDM` | `4.72` | `1.85` | `2.87` | `1760` | `1.80` | `0.90` | `0.5` | `2.00` | `2.30` | `8.30` | `15.60` | `1.00` | `0.02` | `0.00` | `1.00` | `2.30` | `1.75` |
| **`av_suv`** | `True` | `False` | `IDM` | `4.75` | `1.92` | `2.89` | `2040` | `2.00` | `1.00` | `0.5` | `1.90` | `2.20` | `8.00` | `15.60` | `1.00` | `0.02` | `0.00` | `1.00` | `2.15` | `1.65` |
| **`av_delivery_van`** | `True` | `False` | `IDM` | `6.30` | `2.13` | `3.66` | `3150` | `2.40` | `1.25` | `0.5` | `1.45` | `2.00` | `7.00` | `13.90` | `0.96` | `0.03` | `0.00` | `1.00` | `1.80` | `1.40` |
| **`av_transit_bus`** | `True` | `False` | `IDM` | `12.20` | `2.59` | `7.21` | `14800` | `3.00` | `1.50` | `0.5` | `1.20` | `1.50` | `6.00` | `13.40` | `0.92` | `0.03` | `0.00` | `1.00` | `1.40` | `1.00` |
| **`av_emergency`** | `True` | `True` | `IDM` | `6.70` | `2.40` | `4.01` | `5600` | `2.20` | `0.95` | `0.5` | `2.60` | `2.80` | `7.80` | `20.10` | `1.25` | `0.04` | `0.00` | `1.00` | `2.50` | `2.00` |
| **`human_cautious`** | `False` | `False` | `Krauss` | `4.70` | `1.88` | `2.82` | `1850` | `2.80` | `1.75` | `1.0` | `1.40` | `2.20` | `7.80` | `14.30` | `0.94` | `0.06` | `0.45` | `0.85` | `2.00` | `1.60` |
| **`human_nominal`** | `False` | `False` | `Krauss` | `4.65` | `1.86` | `2.84` | `1820` | `2.10` | `1.30` | `1.0` | `1.90` | `2.80` | `8.00` | `15.60` | `1.00` | `0.09` | `0.50` | `0.65` | `2.40` | `2.00` |
| **`human_aggressive`** | `False` | `False` | `Krauss` | `4.72` | `1.89` | `2.87` | `1900` | `1.40` | `0.85` | `0.5` | `2.75` | `3.60` | `8.50` | `17.90` | `1.10` | `0.11` | `0.30` | `0.20` | `3.20` | `2.80` |

> [!NOTE]
> **SUMO `<vType>` Serialization**: Each `VehicleTypeSpec` serializes cleanly to `<vType id="..." carFollowModel="..." laneChangeModel="LC2013" length="..." width="..." mass="..." minGap="..." tau="..." actionStepLength="..." accel="..." decel="..." emergencyDecel="..." maxSpeed="..." speedFactor="..." speedDev="..." sigma="..." lcCooperative="..."/>`, with `vClass="emergency"` and `guiShape="emergency"` attached when `is_emergency=True`, and `vClass="bus"` when `vtype_id="av_transit_bus"` (preserving passenger-lane compatibility across urban networks).

---

## 2. Three Explicit Traffic Regimes & Parametric Fleet Simplex

Let $\mathbf{w}_{\text{AV}} \in \Delta^5$ and $\mathbf{w}_{\text{Hum}} \in \Delta^2$ denote the empirical within-group fleet share vectors:

$$
\mathbf{w}_{\text{AV}} = \bigl(\underbrace{0.15}_{\text{compact\_ev}},\, \underbrace{0.28}_{\text{sedan}},\, \underbrace{0.44}_{\text{suv}},\, \underbrace{0.10}_{\text{delivery\_van}},\, \underbrace{0.02}_{\text{transit\_bus}},\, \underbrace{0.01}_{\text{emergency}}\bigr), \qquad \sum_{k=1}^{6} w_{\text{AV}, k} = 1.0000,
$$

$$
\mathbf{w}_{\text{Hum}} = \bigl(\underbrace{0.25}_{\text{cautious}},\, \underbrace{0.55}_{\text{nominal}},\, \underbrace{0.20}_{\text{aggressive}}\bigr), \qquad \sum_{m=1}^{3} w_{\text{Hum}, m} = 1.0000.
$$

For any configurable autonomous penetration rate $\alpha_{\text{AV}} \in [0, 1]$ (`ScenarioConfig.av_share`), class probabilities are formed by the exact convex combination:

$$
s_k(\alpha_{\text{AV}}) = \alpha_{\text{AV}} \, w_{\text{AV}, k} \quad (k \in \mathcal{K}_{\text{AV}}), \qquad s_m(\alpha_{\text{AV}}) = (1 - \alpha_{\text{AV}}) \, w_{\text{Hum}, m} \quad (m \in \mathcal{K}_{\text{Hum}}),
$$

guaranteeing $\sum_{c} s_c(\alpha_{\text{AV}}) \equiv 1.0000$ across both static scenario JSON validation (`|sum - 1.0| <= 1e-4`) and live God-Mode slider mutations.

| Explicit `TrafficRegime` | `av_share` ($\alpha_{\text{AV}}$) | Active Fleet Mix (`share` per `vtype_id`) | Pedestrian Rate (`ped/min/junc`) | Jaywalk Fraction (`jaywalk_prob`) | Allowed Control & V2X Channel |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`pure_av_no_peds`** | `1.00` | `av_compact_ev: 0.150`, `av_sedan: 0.280`, `av_suv: 0.440`, `av_delivery_van: 0.100`, `av_transit_bus: 0.020`, `av_emergency: 0.010` | `0.0` | `0.00` | 100% V2X-capable AVs; full signal-free continuous 2D micro-slot weaving without pedestrian phase locks. |
| **`pure_av_with_peds`** | `1.00` | `av_compact_ev: 0.150`, `av_sedan: 0.280`, `av_suv: 0.440`, `av_delivery_van: 0.100`, `av_transit_bus: 0.020`, `av_emergency: 0.010` | `9.0` *(downtown; `4.0` grid, `18.0` CBD)* | `0.08` *(`0.05` grid, `0.14` CBD)* | 100% V2X-capable AVs yielding dynamically to observable crosswalk occupancy & mid-block/red-phase jaywalkers. |
| **`mixed_human_av_peds`** | `0.50` *(default; configurable $\in (0,1)$)* | **AV (`0.500`)**: `0.075, 0.140, 0.220, 0.050, 0.010, 0.005`<br>**Human (`0.500`)**: `human_cautious: 0.125`, `human_nominal: 0.275`, `human_aggressive: 0.100` | `9.0` *(downtown; `4.0` grid, `18.0` CBD)* | `0.08` *(`0.05` grid, `0.14` CBD)* | **AVs only** receive `setSpeed` / V2X polls; uncoordinated humans drive endogenously (`Krauss` + `LC2013`); AVs weave/yield conservatively around uncertain human & pedestrian trajectories. |

---

## 3. Pedestrian Crosswalk, Gap Acceptance, & Jaywalking Dynamics

### 3.1 Empirical Walking Speed Distribution
Field observations of 2,400+ urban pedestrians across North American cities in **TCRP Report 112 / NCHRP Report 562** (Fitzpatrick, Brewer, & Turner, 2006) and the **Highway Capacity Manual (HCM) 7th Edition** (TRB, 2022, Ch. 19–20) show free-flow adult walking speeds centered near $1.34\text{ m/s}$ (`4.40 ft/s`) with population standard deviation $\approx 0.26\text{ m/s}$, spanning older/mobility-impaired walkers ($0.80\text{–}1.05\text{ m/s}$) to brisk commuters ($1.60\text{–}2.10\text{ m/s}$). We model compliant pedestrian free-flow walking speed via the truncated normal law:

$$
v_{\text{ped}} \sim \mathcal{TN}\!\bigl(\mu_{\text{ped}} = 1.34\text{ m/s},\; \sigma_{\text{ped}} = 0.26\text{ m/s};\; v_{\min} = 0.80\text{ m/s},\; v_{\max} = 2.10\text{ m/s}\bigr).
$$

Evaluating the 15th-percentile design walker under $\mathcal{TN}(1.34, 0.26^2; [0.80, 2.10])$ yields:

$$
v_{\text{ped}, 15\%} \approx \mu_{\text{ped}} - 1.036\,\sigma_{\text{ped}} = 1.34 - 1.036(0.26) = 1.071\text{ m/s} \equiv 3.51\text{ ft/s},
$$

matching the **FHWA MUTCD 11th Edition (2023, Sec. 4I.05)** and Fitzpatrick et al. (2006) national pedestrian clearance design standard of **`3.5 ft/s (1.07 m/s)`** to within $0.004\text{ m/s}$.

Consistent with Montreal video-tracking measurements by Brosseau, Zangenehpour, Saunier, & Miranda-Moreno (2013), non-compliant pedestrians crossing during red phases or mid-block exhibit an urgency speed escalation factor $\kappa_{\text{jay}} = 1.18$:

$$
v_{\text{jay}} = \mathrm{clip}\!\bigl(1.18 \, v_{\text{ped}},\; 0.95\text{ m/s},\; 2.35\text{ m/s}\bigr) \qquad (\text{mean } \approx 1.58\text{ m/s}).
$$

Physical SUMO `<vType vClass="pedestrian">` dimensions follow HCM Ch. 19 body-ellipse standards: `length = 0.35 m` (chest depth), `width = 0.55 m` (shoulder breadth), and `minGap = 0.50 m`.

### 3.2 Crosswalk Arrival Rates, Gap Acceptance, & Non-Compliance Tiers

1. **Crosswalk Gap Acceptance (HCM 7th Ed., Eq. 20-34 & Schroeder & Rouphail, 2011)**: At `unregulated` (signal-free) crossings—or when evaluating opportunistic red-phase crossings—a pedestrian crossing width $L_{\text{xw}}$ requires critical vehicular time gap:

   $$
   t_{c,\text{ped}}(L_{\text{xw}}, v_{\text{ped}}) = \frac{L_{\text{xw}}}{v_{\text{ped}}} + t_s,
   $$

   with HCM start-up and end-clearance buffer $t_s = 3.0\text{ s}$ for compliant pedestrians ($t_c \approx 8.2\text{ s}$ across a two-lane $7.0\text{ m}$ street) and $t_s = 1.8\text{ s}$ for assertive jaywalkers, or per-lane rolling gap $t_{c,\text{lane}} \in [3.8, 4.5]\text{ s}$ (Schroeder & Rouphail, 2011).
2. **Signal Non-Compliance & Mid-Block Jaywalking (`jaywalk_prob`)**: Naturalistic urban studies (Brosseau et al., 2013: `13.7%` dangerous steady-red violations with $+7.9\%$ violation elasticity per $+10\%$ wait-time increase; Zhuang & Wu, 2011; Ren et al., 2011; Bock et al., 2020 `inD`) place hazardous red-phase / mid-block jaywalking between `5%` on low-delay suburban streets and `12%–18%` in dense CBDs with long cycle waits.

| Urban Density Tier | Representative Networks (`configs/networks/`) | Junction Pedestrian Rate (`ped/min/junc`) | Hourly Crosswalk Flow (`ped/h/junc`) | Hazardous Jaywalk Fraction (`jaywalk_prob`) | HCM Ch. 19 Sidewalk / Corner Regime |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Tier 1 — Low / Arterial Grid** | `grid3x3`, `grid4x4` | `4.0` | `240` (~`60`/leg) | `0.05` | HCM LOS A–B (moderate suburban / collector) |
| **Tier 2 — Medium Downtown** | `palo_alto` (University Ave), `cambridge` (Harvard/Kendall Sq) | `9.0` | `540` (~`135`/leg) | `0.08` | HCM LOS B–C (active retail / university town center) |
| **Tier 3 — High Dense CBD** | `sf_fidi` (Market / Montgomery), `manhattan` (Greenwich Village) | `18.0` | `1,080` (~`270`/leg) | `0.14` | HCM LOS C–D (high-density multimodal downtown core) |

### 3.3 Mapping to SUMO `<person>` Flows & `ObservableSafetyFilter`
- **SUMO Generation**: Compliant pedestrians spawn as `<person>` agents executing `<walk edges="..." speed="..."/>` across designated `.net.xml` `:J_c...` crosswalks (`striping` pedestrian model). With probability `jaywalk_prob`, a pedestrian executes either an unscheduled mid-block edge-to-edge crossing or ignores a red pedestrian link state (`jmIgnoreFoeProb` / unguarded crossing injection) when local vehicle gap exceeds $t_{c,\text{jay}}$.
- **Observable Crosswalk Sensing & Safety Shield**: Roadside crosswalk sensors emit noisy pedestrian count $\hat{n}_{\text{xw}}$, occupancy belief $p_{\text{occ,xw}} \in [0, 1]$, and curb-waiting arrival pressure into `ObservationBatch` $\to$ `SwarmBeliefState` (zero ground-truth route leakage). Whenever $p_{\text{occ,xw}}(x) \ge \tau_{\text{ped}} = 0.20$ on any crosswalk conflicting with vehicle $i$'s active turn spline (or within stop-bar horizon), `ObservableSafetyFilter` enforces a hard virtual stop-bar $d_{\text{xw}, i} = \max(0, s_{\text{xw}} - \hat{s}_i - 1.0 - \beta_{\text{unc}}\sigma_{s,i})$ with $v_{\text{xw,max}, i} = \sqrt{2 b_{\text{comf,eff}}(\mu)\, d_{\text{xw}, i}}$.

---

## 4. Urban Origin-Destination (OD) Gravity Model & Rush Peaking

### 4.1 NHTS Urban Trip Lengths & Sub-Network Gravity Weighting
In the **FHWA National Household Travel Survey (NHTS 2017 & 2022)**, metropolitan light-duty vehicle trips follow a right-skewed lognormal distance distribution with median $5.1\text{ km}$ (`3.2 mi`) and mean $9.8\text{ km}$ (`6.1 mi`; $\ln d_{\text{km}} \sim \mathcal{N}(1.63, 1.14^2)$). Because microscopic urban testbeds (`0.6 km × 0.6 km` to `1.8 km × 1.8 km`) represent cropped sub-networks of larger metropolitan regions, raw uniform random pairing over-weights short U-turns or minor side-streets rather than arterial through-corridors.

Following doubly/singly constrained urban sub-area trip distribution theory (Ortúzar & Willumsen, 2011, Ch. 5), origin selection weights entry/arterial edges by functional capacity $P_i = \ell_{\text{open}}(i) \cdot v_{\max}(i)$, and conditional destination choice follows the **capacity-weighted exponential gravity law**:

$$
P(j \mid i) = \frac{A_j \, \mathbf{1}\!\bigl[d_{\text{euclid}}(i, j) \ge d_{\min}\bigr] \, \exp\!\bigl(-\beta_{\text{grav}} \, c_{ij}^0\bigr)}{\sum_{k \in \mathcal{D}(i)} A_k \, \mathbf{1}\!\bigl[d_{\text{euclid}}(i, k) \ge d_{\min}\bigr] \, \exp\!\bigl(-\beta_{\text{grav}} \, c_{ik}^0\bigr)}, \qquad A_j = \ell_{\text{open}}(j) \cdot v_{\max}(j),
$$

where:
- $c_{ij}^0 = d_{ij} / \bar{v}_{\text{art}}$ is free-flow travel-time impedance [s] ($\bar{v}_{\text{art}} = 13.9\text{ m/s}$),
- $\beta_{\text{grav}} = 0.012\text{ s}^{-1}$ ($0.72\text{ min}^{-1} \equiv 0.86\text{ km}^{-1}$ spatial impedance decay, calibrated to NHTS intra-urban short/medium arterial trip decay), and
- $d_{\min} \in [220\text{ m}, 280\text{ m}]$ (`ScenarioConfig.min_od_euclidean_dist_m`) eliminates trivial single-block turnarounds.

### 4.2 Peak Hour Factor (PHF) & Directional Commuter Waves
Per **HCM 7th Edition (Ch. 30, Urban Street Segments)**, urban peak hours exhibit a **Peak Hour Factor** $\mathrm{PHF} = V_{60} / (4 V_{15}) \in [0.85, 0.92]$ with canonical urban arterial default $\mathrm{PHF} = 0.88$ (meaning the peak 15-minute surge runs $1 / 0.88 = 1.136\times$ the hourly mean rate) and directional split $D \in [0.55, 0.65]$ (`asymmetric_wave_fraction = 0.55–0.60` toward CBD / northeast sinks during `asymmetric_rush_wave = True`).

---

## 5. Road Events, Weather Surface Friction ($\mu$), & Urban Canyon V2X Impairments

### 5.1 Tire-Road Friction Coefficient (`grip_mu`) & Friction-Ellipse Safety Shielding
Peak rolling/ABS and locked-wheel tire-road friction coefficients on urban asphalt are grounded in the **AASHTO *Policy on Geometric Design of Highways and Streets* ("Green Book", 7th Ed., 2018)**, Gillespie (*Fundamentals of Vehicle Dynamics*, 1992), and **VTI Road Friction Reviews** (Wallman & Åström, 2001):

| Weather / Pavement Regime (`WeatherSpec`) | Surface Grip `grip_mu` ($\mu$) | Empirical Peak $\mu$ Range | Locked-Wheel $\mu$ Range | Relative Grip Ratio $\rho_\mu = \mu / 0.85$ | Physical Mechanism & Sight/Sensor Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dry Clean Asphalt (`dry`)** | **`0.85`** | `0.80 – 0.95` | `0.65 – 0.75` | `1.000` | Dry rubber-aggregate adhesion + hysteresis baseline ($\mu_0 = 0.85$). |
| **Wet / Light Rain (`wet`)** | **`0.55`** | `0.50 – 0.62` | `0.32 – 0.42` | `0.647` | Thin water film ($0.05\text{–}0.2\text{ mm}$) lubricates micro-texture; $+55\%$ emergency stopping distance. |
| **Heavy Rain / Standing Water (`heavy_rain`)** | **`0.38`** | `0.30 – 0.45` | `0.18 – 0.28` | `0.447` | Thick water film ($> 1.0\text{ mm}$) saturates tread drainage; partial viscous hydroplaning; radar clutter $\sigma_s \times 1.35$. |
| **Snow / Slush OOD Stress (`snow_slush`)** | **`0.25`** | `0.20 – 0.30` | `0.12 – 0.20` | `0.294` | Packed slush/wet snow shear boundary; $> 3\times$ dry stopping distance. |

#### Exact Mathematical Coupling to SUMO & `ObservableSafetyFilter`
With dry reference friction $\mu_0 = 0.85$, gravitational acceleration $g = 9.80665\text{ m/s}^2$, ABS brake utilization efficiency $\eta_{\text{ABS}} = 0.92$, and normalized grip ratio $\rho_\mu = \mathrm{clip}(\mu / \mu_0,\; 0.20,\; 1.00)$:

1. **Physical Emergency Braking Ceiling** (applied in both SUMO runtime deceleration clamps and `ObservableSafetyFilter`):

   $$
   b_{\max,\text{eff}, k}(\mu) = \min\!\bigl(b_{\text{emerg}, k},\; \eta_{\text{ABS}}\,\mu\,g,\; \rho_\mu \, b_{\text{emerg}, k}\bigr).
   $$

2. **Weather-Scaled Comfortable Braking** (used in longitudinal gap $v_{\text{kin,lead}}$, stop-line envelope $v_{\text{stop,max}}$, and 2D conflict-cell braking margins so vehicles initiate smooth early deceleration in rain rather than saturating ABS):

   $$
   b_{\text{comf,eff}, k}(\mu) = \min\!\Bigl(0.75\, b_{\max,\text{eff}, k}(\mu),\; b_{\text{comf}, k} \cdot \min\!\bigl(1.0,\; 0.35 + 0.65\,\rho_\mu\bigr)\Bigr).
   $$

3. **Kamm Friction-Circle Turn & Conflict-Spline Speed Limit**: On any intersection internal connection `:J` spline or curved approach of radius $R_{\text{turn}}$ (reserving $\ge 80\%$ of total tire force $\mu g$ for simultaneous longitudinal braking via $\sqrt{1 - 0.60^2} = 0.80$):

   $$
   a_{\text{lat,eff}, k}(\mu) = \min\!\bigl(a_{\text{lat,max}, k},\; 0.60\,\mu\,g\bigr), \qquad v_{\text{turn,max}, k}(R_{\text{turn}}, \mu) = \sqrt{a_{\text{lat,eff}, k}(\mu) \cdot R_{\text{turn}}}.
   $$

4. **2D Conflict-Cell Reservation Dilation**: For a conflict cell $(c_a, c_b, s_{a,\text{in}}, s_{a,\text{out}}, s_{b,\text{in}}, s_{b,\text{out}})$ with crossing angle $\theta_{ab}$, vehicle $i$'s occupied arc-length interval is dilated by physical hull overhang plus $k_\sigma = \beta_{\text{unc}}$ positional standard deviations:

   $$
   \tilde{s}_{i,\text{in}} = s_{a,\text{in}} - \frac{L_i}{2} - \frac{W_j}{2\,|\sin\theta_{ab}|_{\ge 0.25}} - \beta_{\text{unc}}\sqrt{\Sigma_{i,00}}, \qquad \tilde{s}_{i,\text{out}} = s_{a,\text{out}} + \frac{L_i}{2} + \frac{W_j}{2\,|\sin\theta_{ab}|_{\ge 0.25}} + \beta_{\text{unc}}\sqrt{\Sigma_{i,00}}.
   $$

---

### 5.2 Curbside Commercial Delivery Dwell Distributions (`CurbDeliverySpec`)
Empirical observations of 1,700+ commercial vehicle stops in downtown Seattle by the **University of Washington Urban Freight Lab** (Girón-Valderrama, Machado-León, & Goodchild, 2019; Kim, Goodchild, & Boyle, 2021) establish that commercial curb dwell times follow right-skewed lognormal distributions (`53.8%` $\le 15\text{ min}$, `18.4%` $15\text{–}30\text{ min}$, `27.8%` $> 30\text{ min}$, with unauthorized lane-blocking parcel drops ~`40%` of stops exhibiting much shorter 30 s–3 min durations):

- **Authorized Loading-Bay / Multi-Floor Building Stop**: $T_{\text{bay}} \sim \mathrm{LogNormal}(\mu_{\ln} = 6.30,\; \sigma_{\ln} = 0.78)\text{ s}$ (median $545\text{ s} = 9.1\text{ min}$, mean $738\text{ s} = 12.3\text{ min}$, $P(T_{\text{bay}} \le 900\text{ s}) = 0.74$ for pure parcel vans; blended with service vans matches the `53.8% <= 15 min` downtown composite).
- **Active Curb-Lane / Double-Parking Bottleneck (`CurbDeliverySpec` inside `300–540 s` episodes)**:

  $$
  T_{\text{curb}} \sim \mathrm{ClippedLogNormal}\!\bigl(\mu_{\ln} = 3.95,\; \sigma_{\ln} = 0.65;\; T_{\min} = 20.0\text{ s},\; T_{\max} = 180.0\text{ s}\bigr),
  $$

  yielding median $51.9\text{ s}$ and mean $64.2\text{ s}$. During $[t_{\text{start}}, t_{\text{start}} + T_{\text{curb}}]$, a stationary `av_delivery_van` / curb obstruction occupies outer lane `0` (with hazard blinkers observable on radar/camera), dynamically reducing `open_lanes_by_edge[e]` and triggering upstream `LC2013` merges and DBN spillback propagation.

---

### 5.3 Arterial Work-Zone Lane Closures (`IncidentSpec`) & Emergency Preemption (`EmergencyVehicleSpec`)
- **Arterial Lane Closures (`IncidentSpec`)**: Per **HCM 7th Edition (Ch. 30, Urban Street Work Zones)**, closing one curb/thru lane on a multi-lane urban arterial reduces per-open-lane saturation flow near the taper by $15\%\text{–}25\%$ and constrains adjacent passing speed past cones/barriers to $v_{\text{wz}} \in [4.5, 6.7]\text{ m/s}$ (`10–15 mph`) over $120\text{–}180\text{ s}$ incident windows.
- **Emergency Vehicle Preemption (`EmergencyVehicleSpec`)**: Dispatches an NFPA 1917/1900 `av_emergency` unit (`is_emergency = True`, active siren/lightbar observable within $R_{\text{siren}} = 140.0\text{ m}$ and via broadcast V2X emergency beacon). In `PriorityDAGScheduler` and `ObservableSafetyFilter`, `is_emergency` elevates topological priority anchor ($+25.0$) so downstream signals grant immediate green waves (after mandatory `3.0 s` yellow clearance) and signal-free conflict cells clear ahead of the emergency trajectory.

---

### 5.4 Urban Canyon NLOS V2X Packet Dropout Bursts (Gilbert-Elliott Markov Channel)
Vehicle-to-Everything (5.9 GHz IEEE 802.11p DSRC / 3GPP Release 14–16 C-V2X PC5) measurements in metropolitan street canyons (Boban, Vinhoza, Ferreira, Barros, & Tonguz, 2011; Boban, Barros, & Tonguz, 2014; 3GPP TR 37.885) demonstrate that packet losses are **temporally correlated in bursts** when tall corner buildings or transit buses occlude Line-of-Sight (NLOS), violating memoryless i.i.d. Bernoulli assumptions.

At simulation step $\Delta t = 0.5\text{ s}$, per-corridor / per-link wireless state $S_t \in \{\text{GOOD (LOS)}, \text{BAD (NLOS)}\}$ evolves via a two-state **Gilbert-Elliott Markov chain** (Gilbert, 1960; Elliott, 1963):

$$
\mathbf{P}_{\text{GE}} = \begin{pmatrix} 1 - p_{G \to B} & p_{G \to B} \\ p_{B \to G} & 1 - p_{B \to G} \end{pmatrix}, \qquad \pi_B = \frac{p_{G \to B}}{p_{G \to B} + p_{B \to G}}, \qquad \bar{p}_{\text{drop}} = (1 - \pi_B) p_{\text{drop}, G} + \pi_B p_{\text{drop}, B},
$$

with state-conditional packet loss probabilities $p_{\text{drop}, G} = 0.04$ (open LOS) and $p_{\text{drop}, B} = 0.65$ (deep NLOS building/bus shadow):

| Wireless Environment Tier | $p_{G \to B}$ (per $0.5\text{ s}$) | $p_{B \to G}$ (per $0.5\text{ s}$) | Mean NLOS Burst $\mathbb{E}[T_B] = \frac{\Delta t}{p_{B \to G}}$ | Steady-State Bad Share $\pi_B$ | Effective Mean Drop $\bar{p}_{\text{drop}}$ | Radar $\sigma_s$ / $\sigma_v$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal Urban (`grid3x3`, `palo_alto`)** | `0.05` | `0.35` | `1.43 s` (`2.9` ticks) | `0.125` | `0.116` *(or `0.08` i.i.d. baseline)* | `1.20 m` / `0.45 m/s` |
| **High-Rise Urban Canyon (`sf_fidi`, `manhattan`, `noisy_dropout`)** | `0.18` | `0.25` | `2.00 s` (`4.0` ticks) | `0.419` | `0.295` *(up to `0.40` severe burst)* | `2.60–3.00 m` / `1.00–1.125 m/s` |

During multi-tick NLOS dropout bursts, `CityBeliefTracker` propagates vehicle states open-loop via $\mathbf{F}_{\Delta t}$ while growing $\boldsymbol{\Sigma}_i^-$ by $\mathbf{Q}_{\Delta t}$, automatically widening `ObservableSafetyFilter`'s uncertainty margin $\beta_{\text{unc}}\sqrt{\Sigma_{i,00} + \Sigma_{\text{lead},00}}$ (`uncertainty_safety_beta = 1.5`) and `ContinuousDecayGRU`'s exponential decay gate $\boldsymbol{\gamma}_i^t$ without privileged state access.

---

## 6. Consolidated Scenario & City Calibration Summary

| City / Network ID | Geometry & Junction Archetype | Default `pedestrian_rate_per_min` | Default `jaywalk_prob` | Default `min_od_euclidean_dist_m` | Default Wireless & Surface Regime |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`grid3x3`** / **`grid4x4`** | Orthogonal multi-lane arterial blocks + turn pockets | `4.0` | `0.05` | `220.0` / `280.0` | Nominal urban (`grip_mu = 0.85`) |
| **`palo_alto`** | Downtown University Ave grid + irregular collector T-junctions | `9.0` | `0.08` | `280.0` | Nominal downtown (`grip_mu = 0.85`) |
| **`sf_fidi`** | Market St diagonal 5/6-way acute intersections + high-rise canyon | `18.0` | `0.14` | `300.0` | Urban canyon NLOS bursts; dry `0.85` / wet `0.55` |
| **`cambridge`** / **`manhattan`** | Irregular asymmetric historic blocks & high pedestrian density | `12.0` / `18.0` | `0.10` / `0.14` | `260.0` / `300.0` | Dense multimodal downtown (`grip_mu = 0.85` / `0.55`) |

---

## 7. References

1. **AASHTO** (2018). *A Policy on Geometric Design of Highways and Streets* ("The Green Book"), 7th Edition. American Association of State Highway and Transportation Officials, Washington, DC.
2. **APTA** (2021). *Standard Bus Procurement Guidelines: 40-Foot Low-Floor Transit Bus Specifications*. American Public Transportation Association, Washington, DC.
3. **Bae, I., Moon, J., Jhung, J., Suk, H., Kim, T., & Shi, J.** (2020). Self-driving like a human driver instead of a robocar: Personalized comfortable driving experience for autonomous vehicles. *arXiv:2001.03908 / NeurIPS Workshop on Machine Learning for Autonomous Driving*.
4. **Boban, M., Vinhoza, T. T. V., Ferreira, M., Barros, J., & Tonguz, O. K.** (2011). Impact of vehicles as obstacles in vehicular ad hoc networks. *IEEE Journal on Selected Areas in Communications*, 29(1), 15–28.
5. **Boban, M., Barros, J., & Tonguz, O. K.** (2014). Geometry-based vehicle-to-vehicle channel modeling for large-scale simulation. *IEEE Transactions on Vehicular Technology*, 63(9), 4146–4164.
6. **Bock, J., Krajewski, R., Moers, T., Runde, S., Vater, L., & Eckstein, L.** (2020). The inD dataset: A drone dataset of naturalistic road user trajectories at German intersections. In *Proceedings of the 2020 IEEE Intelligent Vehicles Symposium (IV)*, pp. 1929–1934.
7. **Brosseau, M., Zangenehpour, S., Saunier, N., & Miranda-Moreno, L. F.** (2013). The impact of waiting time and other factors on dangerous pedestrian crossings and violations at signalized intersections: A case study in Montreal. *Transportation Research Part F: Traffic Psychology and Behaviour*, 21, 159–172.
8. **Elliott, E. O.** (1963). Estimates of error rates for codes on burst-noise channels. *Bell System Technical Journal*, 42(5), 1977–1997.
9. **Erdmann, J.** (2015). SUMO's lane-changing model. In *Modeling Mobility with Open Data (SUMO Conference Proceedings)*, Lecture Notes in Mobility, pp. 105–123. Springer.
10. **FHWA** (2022). *2022 National Household Travel Survey (NHTS) Summary of Travel Trends & Highway Statistics Series (Table VM-1)*. Federal Highway Administration, U.S. Department of Transportation.
11. **FHWA** (2023). *Manual on Uniform Traffic Control Devices for Streets and Highways (MUTCD)*, 11th Edition (Section 4I.05: Pedestrian Clearance Intervals). U.S. Department of Transportation.
12. **Fitzpatrick, K., Brewer, M. A., & Turner, S.** (2006). Another look at pedestrian walking speed. *Transportation Research Record*, 1982(1), 21–29; and *TCRP Report 112 / NCHRP Report 562: Improving Pedestrian Safety at Unsignalized Crossings*, Transportation Research Board.
13. **Gilbert, E. N.** (1960). Capacity of a burst-noise channel. *Bell System Technical Journal*, 39(5), 1253–1265.
14. **Gillespie, T. D.** (1992). *Fundamentals of Vehicle Dynamics*. SAE International, Warrendale, PA.
15. **Girón-Valderrama, G. d. C., Machado-León, J. L., & Goodchild, A.** (2019). Commercial vehicle parking in downtown Seattle: Insights on the battle for the curb. *Transportation Research Record*, 2673(10), 770–780.
16. **Green, M.** (2000). "How long does it take to stop?" Methodological analysis of driver perception-brake times. *Transportation Human Factors*, 2(3), 195–216.
17. **Hoberock, L. L.** (1977). A survey of longitudinal acceleration comfort studies in ground transportation vehicles. *ASME Journal of Dynamic Systems, Measurement, and Control*, 99(2), 76–84.
18. **ISO 15622:2018** (2018). *Intelligent Transport Systems — Adaptive Cruise Control Systems — Performance Requirements and Test Procedures*. International Organization for Standardization, Geneva.
19. **Kesting, A., & Treiber, M.** (2008). Calibrating car-following models by using trajectory data: Methodological study. *Transportation Research Record*, 2088(1), 148–156.
20. **Kesting, A., Treiber, M., & Helbing, D.** (2010). Enhanced intelligent driver model to access the impact of driving strategies on traffic capacity. *Philosophical Transactions of the Royal Society A*, 368(1928), 4585–4605.
21. **Kim, H., Goodchild, A., & Boyle, L. N.** (2021). Empirical analysis of commercial vehicle dwell times around urban delivery bays. *Transportation Research Part A: Policy and Practice*, 147, 320–334.
22. **Krajewski, R., Bock, J., Kloeker, L., & Eckstein, L.** (2018). The highD dataset: A drone dataset of naturalistic vehicle trajectories on German highways for validation of highly automated driving systems. In *21st IEEE International Conference on Intelligent Transportation Systems (ITSC)*, pp. 2118–2125.
23. **Krauss, S., Wagner, P., & Gawron, C.** (1997). Metastable states in a microscopic model of traffic flow. *Physical Review E*, 55(5), 5597–5602.
24. **Markkula, G., Engström, J., Lodin, J., Bärgman, J., & Victor, T.** (2016). A farewell to brake reaction times? Kinematics-dependent brake response in naturalistic rear-end emergencies (SHRP2 NDS). *Accident Analysis & Prevention*, 95, 209–226.
25. **Milanés, V., & Shladover, S. E.** (2014). Modeling cooperative and autonomous adaptive cruise control dynamic responses using experimental data. *Transportation Research Part C: Emerging Technologies*, 48, 285–300.
26. **NFPA 1917 / NFPA 1900** (2024). *Standard for Automotive Ambulances and Emergency Vehicles*. National Fire Protection Association, Quincy, MA.
27. **Ortúzar, J. de D., & Willumsen, L. G.** (2011). *Modelling Transport*, 4th Edition. John Wiley & Sons.
28. **Powell, J. P., & Palacín, R.** (2015). Passenger stability within moving railway vehicles: Limits on maximum longitudinal acceleration. *Urban Rail Transit*, 1(2), 95–103.
29. **Punzo, V., Borzacchiello, M. T., & Ciuffo, B.** (2011). On the assessment of vehicle trajectory data accuracy and application to the Next Generation SIMulation (NGSIM) program data. *Transportation Research Part C: Emerging Technologies*, 19(6), 1243–1262.
30. **Ren, G., Zhou, Z., Wang, W., Zhang, Y., & Wang, W.** (2011). Crossing behaviors of pedestrians at signalized intersections: Observational study and survey in China. *Transportation Research Record*, 2264(1), 65–73.
31. **Schroeder, B. J., & Rouphail, N. M.** (2011). Event-based modeling of driver yielding behavior at unsignalized crosswalks. *Journal of Transportation Engineering*, 137(7), 455–465.
32. **TRB** (2022). *Highway Capacity Manual: A Guide for Multimodal Mobility Analysis (HCM)*, 7th Edition. Transportation Research Board, National Academies of Sciences, Engineering, and Medicine, Washington, DC.
33. **Treiber, M., Hennecke, A., & Helbing, D.** (2000). Congested traffic states in empirical observations and microscopic simulations. *Physical Review E*, 62(2), 1805–1824.
34. **Treiber, M., & Kesting, A.** (2013). *Traffic Flow Dynamics: Data, Models and Simulation*. Springer-Verlag, Berlin Heidelberg.
35. **U.S. EPA** (2023). *The 2023 EPA Automotive Trends Report: Greenhouse Gas Emissions, Fuel Economy, and Technology since 1975* (EPA-420-R-23-033). U.S. Environmental Protection Agency.
36. **Wallman, C.-G., & Åström, H.** (2001). *Friction Measurement Methods and the Correlation between Road Friction and Traffic Safety: A Literature Review*. VTI Meddelande 911A, Swedish National Road and Transport Research Institute.
37. **Wiedemann, R.** (1974). *Simulation des Straßenverkehrsflusses*. Schriftenreihe des Instituts für Verkehrswesen der Universität Karlsruhe, Heft 8.
38. **Zhuang, X., & Wu, C.** (2011). Pedestrians' crossing behaviors and safety at unmarked roadway in China. *Accident Analysis & Prevention*, 43(6), 1927–1936.
