# Future Iterations Roadmap: Signal-Free Swarm Weaving & Photorealistic Blender 4.x Cities

## Vision Summary
Build photorealistic **Blender 4.x (Cycles)** city animations—visually on par with [*CINEMATIC CITY Blender 4.4*](https://www.youtube.com/watch?v=4nPSwmwsa7g)—driven by **real-world urban geometry and physical vehicle parameters**, where autonomous vehicles coordinate continuously through intersections **with zero traffic lights and zero stop signs** (high-speed, collision-free, non-stop weaving).

- **Visual Target Reference**: `https://www.youtube.com/watch?v=4nPSwmwsa7g` (*CINEMATIC CITY Blender 4.4*, 4K Cycles PBR urban streetscapes, detailed building facades, realistic lighting/atmosphere, and grounded camera work).
- **Control & Physics Target**: 100% signal-free (`unregulated`) urban intersections operating under real physical vehicle dynamics (mass, wheelbase, Ackermann steering geometry, tire-road friction $\mu g$, bounded longitudinal/lateral acceleration and jerk) where crossing streams interleave seamlessly without stopping.

---

## Pillar 1: Signal-Free Continuous Weaving Control (`swarm/control/` & `swarm/env/`)
Our current `FactoredSwarmCoordinator` combines vehicle-level speeds (`Eco-Glide` + `ObservableSafetyFilter`) with signal-phase arbitration (`PriorityDAGScheduler` over SUMO TLS link indices). Transitioning to pure signal-free coordination requires:

1. **Removing All Traffic Signals & Stop Signs in Network Compilation**:
   - Export signal-free variants of real OpenStreetMap cities (e.g., Downtown Palo Alto, SF Financial District, Manhattan Midtown) with all `traffic_light` and `allway_stop` nodes converted to `unregulated` / conflict-matrix-free continuous junctions while preserving exact OSM lane geometry, lane widths, and turn radii.
2. **Space-Time Conflict-Point Micro-Slot Scheduling (Replacing Phase Groups)**:
   - Decompose each intersection's internal connection splines (`via` lanes) into exact 2D swept-polygon conflict cells $(c_1, c_2, s_{\text{in}}, s_{\text{out}})$ dilated by true vehicle length, width, and localization uncertainty ($3\sigma_s$).
   - Upgrade `STGraphTransformerDBN` + Damped Max-Sum from binary `GO / YIELD` corridor actions to **continuous arrival-time offset / speed-profile negotiation** $(\Delta t_i, v_{\text{target}, i})$, allowing orthogonal and turning vehicles to slip through 0.8–1.5 s inter-vehicle gaps at cruise speed instead of queuing behind phase holds.
3. **Real Vehicle Dynamics & Control Barrier Function (CBF) Safety**:
   - Parameterize heterogeneous real-world vehicle classes (compact EV, sedan, SUV, delivery van, transit bus) with true dimensions, wheelbase $L_{\text{wb}}$, max powertrain acceleration $a_{\max}(v)$, comfortable/emergency braking, lateral comfort bounds ($|a_{\text{lat}}| \le 2.5\text{ m/s}^2$ on turns), and jerk limits ($|j| \le 2.0\text{ m/s}^3$).
   - Replace 1D IDM clamping at junctions with a 2D conflict-spline QP / Control Barrier Function (CBF) filter that guarantees zero swept-hull overlap under realistic actuation limits.

---

## Pillar 2: Photorealistic Blender 4.x (`bpy` + Cycles) Rendering Pipeline
Our current `swarm/viz/` WebGL2 engine (`city_engine_webgl2.js`) provides instant `< 8 MiB` interactive 60–120 Hz browser inspection, while offline cinematic renders will use headless **Blender 4.4+ (`bpy`) + Cycles**:

1. **Sub-Tick Physically Smooth Trajectory Exporter (`swarm/viz/blender_export.py`)**:
   - Export `C^2`-continuous 60 fps vehicle state tracks from `EpisodeTraceRecorder` (`x, y, z, yaw, pitch, roll, speed_mps, accel_mps2, steer_angle_rad, wheel_spin_rad, brake_light, turn_indicator`) plus optional toggleable 3D Bezier curves for active Neural DBN causal edges ($\omega_{ij}$).
   - Ensure vehicle dimensions in Blender match the exact physics collider dimensions (`length_m`, `width_m`, `wheelbase_m`) 1:1 so close-pass intersection weaving has zero visual clipping and exact sub-meter clearances.
2. **Real-World City Geometry & PBR Environment Assembly**:
   - Combine exact SUMO `.net.xml` lane/curb/crosswalk splines (minus traffic light gantries and stop bars!) with real OSM/3D-Tiles building footprints, terrain elevation, street trees, sidewalks, streetlights, and PBR wet/dry asphalt shaders.
   - Rig multi-class 3D car assets with rotating wheels (`\Delta s / r_{\text{wheel}}`), Ackermann front-wheel steering, subtle pitch/roll body-transfer springs proportional to $(a_{\text{lon}}, a_{\text{lat}})$, and physically emissive headlights/taillights.
3. **Cinematic Camera & Compositing Presets**:
   - Script automated `bpy` camera rigs: street-level tracking/chase shots weaving directly through 4-way cross-traffic, low-angle intersection corner lenses, and slow descending aerial hero shots rendered in 4K Cycles with motion blur, depth of field, and ACES/AgX color management.
