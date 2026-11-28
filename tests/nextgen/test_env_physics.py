"""Milestone 1 verification tests for `nextgen/env/` covering all audit invariants:
I-P1 (0% tunneling unshrunk 50 Hz OBB), I-P2 (zero silent overrides),
I-P3 (hard kinematic feasibility), I-R1 (SHA-256 demand parity & depart-delay),
I-B2 (strict signal-plan validation), and `load_sumo_network` smoke checks.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from nextgen.env import (
    PolylinePath,
    SignalPlan,
    TrafficSimulator,
    VehicleSpec,
    build_grid_network,
    check_all_pairs_obb,
    compute_cohort_sha256,
    cubic_bezier_polyline,
    generate_random_demand,
    load_sumo_network,
    make_custom_demand,
    obb_signed_distance,
    validate_signal_plan,
    verify_cohort_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# 0. Clean Isolation: Zero Legacy `swarm/` Imports
# =============================================================================


def test_nextgen_env_has_zero_legacy_swarm_imports() -> None:
    env_dir = REPO_ROOT / "nextgen" / "env"
    py_files = sorted(env_dir.glob("*.py"))
    assert len(py_files) >= 5
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("swarm"), f"{py_file.name} imports legacy {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("swarm"), f"{py_file.name} imports from legacy {mod}"


# =============================================================================
# 1. Geometry Primitives & Zero-Shrinkage SAT OBB
# =============================================================================


def test_polyline_eval_and_projection() -> None:
    pts = cubic_bezier_polyline((0.0, -10.0), (0.0, 1.0), (10.0, 0.0), (1.0, 0.0), n_samples=41)
    path = PolylinePath.from_points(pts, resample_ds=0.2)
    # Quarter-circle of radius 10 has arc length ~ 5*pi = 15.708
    assert abs(path.total_length - 5.0 * math.pi) < 0.05

    s_vec = np.linspace(0.0, path.total_length, 17)
    xv, yv, yawv, kv = path.eval(s_vec)
    assert isinstance(xv, np.ndarray)
    for k, sq in enumerate(s_vec):
        xs, ys, yaws, ks = path.eval(float(sq))
        assert abs(xs - float(xv[k])) < 1e-12
        assert abs(ys - float(yv[k])) < 1e-12
        assert abs(yaws - float(yawv[k])) < 1e-12
        assert abs(ks - float(kv[k])) < 1e-12

    # Project point 1.2m to the left of midpoint
    s_mid = 0.5 * path.total_length
    xm, ym, yawm, _ = path.eval_scalar(s_mid)
    qx = xm + 1.2 * (-math.sin(yawm))
    qy = ym + 1.2 * math.cos(yawm)
    s_proj, lat_err, _, _ = path.project(qx, qy, s_hint=s_mid)
    assert abs(s_proj - s_mid) < 0.05
    assert abs(lat_err - 1.2) < 0.05


def test_zero_shrinkage_obb_exact_boundaries_and_vectorized_parity() -> None:
    L, W = 4.5, 1.85

    # Exact bumper contact (0.0 m gap) -> colliding (zero shrinkage!)
    coll, sd = obb_signed_distance((0.0, 0.0), 0.0, L, W, (L, 0.0), 0.0, L, W)
    assert coll is True
    assert abs(sd) < 1e-12

    # Separated by 1 mm -> NOT colliding, exact Euclidean distance 0.001 m
    coll, sd = obb_signed_distance((0.0, 0.0), 0.0, L, W, (L + 0.001, 0.0), 0.0, L, W)
    assert coll is False
    assert abs(sd - 0.001) < 1e-9

    # Overlapping by 1 cm -> colliding, penetration -0.01 m
    coll, sd = obb_signed_distance((0.0, 0.0), 0.0, L, W, (L - 0.01, 0.0), 0.0, L, W)
    assert coll is True
    assert abs(sd - (-0.01)) < 1e-9

    # Lateral edge separated by 5 mm -> exact distance 0.005 m
    coll, sd = obb_signed_distance((0.0, 0.0), 0.0, L, W, (0.0, W + 0.005), 0.0, L, W)
    assert coll is False
    assert abs(sd - 0.005) < 1e-9

    # Vectorized check_all_pairs_obb must match scalar obb_signed_distance identically
    rng = np.random.default_rng(42)
    n = 28
    centers = rng.uniform(-18.0, 18.0, size=(n, 2))
    yaws = rng.uniform(-math.pi, math.pi, size=(n,))
    lengths = rng.uniform(4.2, 5.0, size=(n,))
    widths = rng.uniform(1.8, 2.0, size=(n,))

    vec_min, vec_cols = check_all_pairs_obb(centers, yaws, lengths, widths)
    scalar_min = float("inf")
    scalar_cols: dict[tuple[int, int], float] = {}
    for i in range(n - 1):
        for j in range(i + 1, n):
            c, d = obb_signed_distance(
                (float(centers[i, 0]), float(centers[i, 1])),
                float(yaws[i]),
                float(lengths[i]),
                float(widths[i]),
                (float(centers[j, 0]), float(centers[j, 1])),
                float(yaws[j]),
                float(lengths[j]),
                float(widths[j]),
            )
            scalar_min = min(scalar_min, d)
            if c:
                scalar_cols[(i, j)] = d

    assert abs(vec_min - scalar_min) < 1e-9
    assert {(i, j) for i, j, _ in vec_cols} == set(scalar_cols.keys())
    for i, j, d in vec_cols:
        assert abs(d - scalar_cols[(i, j)]) < 1e-9


def test_grid_1x1_right_hand_geometry_and_swept_obb_conflict_zones() -> None:
    net = build_grid_network(1, 1, lane_width=3.5, name="grid1x1")
    j = net.junctions["J_0_0"]
    assert len(j.movement_ids) == 12

    # Opposing straight movements MUST NOT conflict (3.5m lane sep > 1.85m vehicle width)
    eb_s = "W_0_to_J_0_0_0->J_0_0_to_E_0_0"
    wb_s = "E_0_to_J_0_0_0->J_0_0_to_W_0_0"
    nb_s = "S_0_to_J_0_0_0->J_0_0_to_N_0_0"
    sb_s = "N_0_to_J_0_0_0->J_0_0_to_S_0_0"
    assert net.conflict_between(eb_s, wb_s) is None
    assert net.conflict_between(nb_s, sb_s) is None

    # Opposing left turns pass nose-to-nose without overlapping
    eb_l = "W_0_to_J_0_0_0->J_0_0_to_N_0_0"
    wb_l = "E_0_to_J_0_0_0->J_0_0_to_S_0_0"
    assert net.conflict_between(eb_l, wb_l) is None

    # Perpendicular straight & left-vs-oncoming-straight MUST have exact swept-OBB overlap
    cz_ss = net.conflict_between(eb_s, nb_s)
    assert cz_ss is not None and cz_ss.conflict_type == "crossing"
    assert 0.0 <= cz_ss.s_enter_a < cz_ss.s_exit_a <= net.movements[eb_s].length_m
    assert 0.0 <= cz_ss.s_enter_b < cz_ss.s_exit_b <= net.movements[nb_s].length_m

    # Midpoint of conflict zone must genuinely overlap with exact unshrunk OBB
    ma, mb = net.movements[eb_s], net.movements[nb_s]
    xa, ya, yawa, _ = ma.path.eval_scalar(0.5 * (cz_ss.s_enter_a + cz_ss.s_exit_a))
    xb, yb, yawb, _ = mb.path.eval_scalar(0.5 * (cz_ss.s_enter_b + cz_ss.s_exit_b))
    coll, sd = obb_signed_distance((xa, ya), yawa, 4.5, 1.85, (xb, yb), yawb, 4.5, 1.85)
    assert coll is True and sd < 0.0

    cz_ls = net.conflict_between(eb_l, wb_s)
    assert cz_ls is not None and cz_ls.conflict_type == "crossing"


# =============================================================================
# 2. I-P1: Sub-step Phase-Shifted Dead-Center & Grazing T-Bone (0% Tunneling)
#          + Mid-Block Rear-End Detection
# =============================================================================


@pytest.mark.parametrize("mode", ["dead_center", "grazing_12cm", "grazing_2cm", "near_miss_5cm"])
def test_ip1_substep_phase_shifted_tbone_zero_tunneling(mode: str) -> None:
    """Test 20 sub-step phases in [0, dt_ctrl): 100% detection on dead-center & 2cm grazing, 0% false positives on 5cm miss."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=13.89, fringe_length=90.0, name="ip1_1x1")
    v_cruise = 13.89
    L, W = 4.5, 1.85
    dt_ctrl = 0.10

    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    nb_route = ("S_0_to_J_0_0_0", "J_0_0_to_N_0_0")
    # EB centerline y = 90 - 1.75 = 88.25, starts at x = 0 -> crosses NB centerline (x = 91.75) at s_eb = 91.75 m.
    # NB centerline x = 90 + 1.75 = 91.75, starts at y = 0 -> crosses EB centerline (y = 88.25) at s_nb = 88.25 m.
    s_cross_eb = 91.75
    s_cross_nb = 88.25
    # Exact simultaneous dead-center arrival offset: t_nb_0 = (s_cross_eb - s_cross_nb) / v_cruise
    dt_dead_center = (s_cross_eb - s_cross_nb) / v_cruise

    if mode == "dead_center":
        extra_offset_s = 0.0
    elif mode == "grazing_12cm":
        # Exact overlap boundary for equal-speed perpendicular crossing is v * dt_offset == L + W = 6.35 m!
        extra_offset_s = ((L + W) - 0.12) / v_cruise
    elif mode == "grazing_2cm":
        # True 2 cm corner-to-corner grazing clip at v = 13.89 m/s (overlap duration only ~1.4 ms!)
        extra_offset_s = ((L + W) - 0.02) / v_cruise
    else:
        # Clean near-miss: NB arrives (L + W + 0.08)/v_cruise after dead-center (min corner gap = 0.08/sqrt(2) ~ 5.66 cm)
        extra_offset_s = ((L + W) + 0.08) / v_cruise

    n_phases = 20
    detected = 0
    for k in range(n_phases):
        phase = k * (dt_ctrl / n_phases)  # 0.000, 0.005, ..., 0.095 s
        specs = [
            VehicleSpec(
                veh_id="eb_car",
                t_arrive=round(phase, 6),
                origin_lane_id=eb_route[0],
                dest_lane_id=eb_route[1],
                route_lane_ids=eb_route,
                route_edges=tuple(net.lanes[lid].edge_id for lid in eb_route),
                length_m=L,
                width_m=W,
                v_max_mps=v_cruise,
            ),
            VehicleSpec(
                veh_id="nb_car",
                t_arrive=round(phase + dt_dead_center + extra_offset_s, 6),
                origin_lane_id=nb_route[0],
                dest_lane_id=nb_route[1],
                route_lane_ids=nb_route,
                route_edges=tuple(net.lanes[lid].edge_id for lid in nb_route),
                length_m=L,
                width_m=W,
                v_max_mps=v_cruise,
            ),
        ]
        demand = make_custom_demand(net, specs, seed=k)
        sim = TrafficSimulator(net, demand, dt_ctrl=dt_ctrl, dt_phys=0.02, signal_mode="none")
        metrics = sim.run(lambda s: {vid: 0.0 for vid in s.active_vehicle_ids}, max_time_s=16.0)
        if metrics["collision_pairs"] >= 1 and metrics["min_obb_clearance_m"] <= 0.0:
            detected += 1

    if mode == "near_miss_5cm":
        assert detected == 0, f"False positive collision on clean near-miss: {detected}/{n_phases}!"
    else:
        assert detected == n_phases, f"Tunneling detected in {mode}: only {detected}/{n_phases} phases caught!"


def test_ip1_midblock_rear_end_collision_outside_junctions() -> None:
    """OBB collision checker must detect mid-block rear-end collisions far from any junction."""
    net = build_grid_network(1, 2, block_lengths_x=180.0, fringe_length=90.0, name="ip1_midblock")
    route = ("W_0_to_J_0_0_0", "J_0_0_to_J_0_1_0", "J_0_1_to_E_0_0")
    edges = tuple(net.lanes[lid].edge_id for lid in route)
    specs = [
        VehicleSpec("lead", 0.0, route[0], route[-1], route, edges, v_max_mps=13.89),
        VehicleSpec("foll", 1.2, route[0], route[-1], route, edges, v_max_mps=13.89),
    ]
    demand = make_custom_demand(net, specs)
    sim = TrafficSimulator(net, demand, signal_mode="none", enforce_jerk=False)

    def ctrl(s: TrafficSimulator) -> dict[str, float]:
        st = s.get_v2v_states()
        cmds: dict[str, float] = {}
        if "lead" in st:
            # Brake to a full stop mid-block on the 180m interior segment J_0_0 -> J_0_1 (s ~ 160m)
            cmds["lead"] = -5.5 if st["lead"].s_route > 140.0 else 0.0
        if "foll" in st:
            cmds["foll"] = 0.0
        return cmds

    metrics = sim.run(ctrl, max_time_s=25.0)
    assert metrics["collision_pairs"] == 1
    assert metrics["min_obb_clearance_m"] <= 0.0
    midblock_evts = [e for e in sim.collision_events if not e.in_junction]
    assert len(midblock_evts) >= 1
    assert midblock_evts[0].junction_id is None


# =============================================================================
# 3. I-P2: Zero Silent Simulator Overrides & Zero Teleports
# =============================================================================


def test_ip2_zero_hidden_row_or_car_following_overrides() -> None:
    """Two vehicles on unregulated collision course at v_max stay constant to 1e-4 until collision."""
    net = build_grid_network(1, 1, speed_limit=13.89, fringe_length=90.0, name="ip2_1x1")
    v_max = 13.89
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    nb_route = ("S_0_to_J_0_0_0", "J_0_0_to_N_0_0")
    dt_dead = (91.75 - 88.25) / v_max

    specs = [
        VehicleSpec("v_eb", 0.0, eb_route[0], eb_route[1], eb_route, tuple(net.lanes[l].edge_id for l in eb_route), v_max_mps=v_max),
        VehicleSpec("v_nb", round(dt_dead, 6), nb_route[0], nb_route[1], nb_route, tuple(net.lanes[l].edge_id for l in nb_route), v_max_mps=v_max),
    ]
    sim = TrafficSimulator(net, make_custom_demand(net, specs), signal_mode="none")

    seen_collision = False
    while not sim.is_done and sim.t < 15.0:
        states = sim.get_v2v_states()
        for vid, st in states.items():
            assert abs(st.v - v_max) < 1e-4, f"Silent override! {vid} slowed to {st.v} != {v_max} at t={sim.t}"
        res = sim.step({vid: 0.0 for vid in states})
        if res.step_collisions:
            seen_collision = True

    metrics = sim.episode_metrics()
    assert seen_collision is True
    assert metrics["collision_pairs"] == 1
    assert metrics["teleport_count"] == 0
    assert metrics["completion_rate"] == 1.0

    # Also verify ZERO hidden car-following / IDM braking on a same-lane rear-end collision course
    same_specs = [
        VehicleSpec("lead", 0.0, eb_route[0], eb_route[1], eb_route, tuple(net.lanes[l].edge_id for l in eb_route), v_max_mps=v_max),
        VehicleSpec("foll", 1.5, eb_route[0], eb_route[1], eb_route, tuple(net.lanes[l].edge_id for l in eb_route), v_max_mps=v_max),
    ]
    sim_rear = TrafficSimulator(net, make_custom_demand(net, same_specs), signal_mode="none", enforce_jerk=False)
    rear_coll = False
    while not sim_rear.is_done and sim_rear.t < 18.0:
        st = sim_rear.get_v2v_states()
        if "foll" in st:
            assert abs(st["foll"].v - v_max) < 1e-4, f"Silent IDM override on follower: {st['foll'].v}"
        cmds = {}
        if "lead" in st:
            cmds["lead"] = -5.5 if st["lead"].s_route > 50.0 else 0.0
        if "foll" in st:
            cmds["foll"] = 0.0
        res = sim_rear.step(cmds)
        if res.step_collisions:
            rear_coll = True
    assert rear_coll is True
    assert sim_rear.teleport_count == 0


# =============================================================================
# 4. I-P3: Hard Kinematic Feasibility Under Adversarial Commands
# =============================================================================


def test_ip3_hard_kinematic_feasibility_under_adversarial_commands() -> None:
    """Even extreme +/-100 m/s^2 commands on turning/mixed-speed routes never violate physics bounds."""
    net = build_grid_network(
        2,
        3,
        block_lengths_x=[90.0, 140.0],
        block_lengths_y=[110.0],
        speed_limit=(13.89, 11.11),
        name="ip3_2x3_asym",
    )
    demand = generate_random_demand(net, seed=1001, duration_s=45.0, arrival_rate_veh_per_s=0.6)
    sim = TrafficSimulator(net, demand, signal_mode="none", enforce_jerk=True)

    step_idx = 0
    while not sim.is_done and sim.t < 80.0:
        states = sim.get_v2v_states()
        # Adversarially slam throttle/brakes beyond physical limits every alternating step
        cmd_val = 100.0 if (step_idx % 4) < 2 else -100.0
        sim.step({vid: cmd_val for vid in states})
        for st in sim.get_v2v_states().values():
            assert 0.0 - 1e-9 <= st.v <= st.v_max + 1e-4
            assert st.a_min - 1e-4 <= st.a <= st.a_max + 1e-4
            assert math.isfinite(st.x) and math.isfinite(st.y) and math.isfinite(st.yaw)
        step_idx += 1

    metrics = sim.episode_metrics()
    assert metrics["nan_detected"] is False
    assert metrics["max_v_violation_mps"] <= 1e-6
    assert metrics["max_a_violation_mps2"] <= 1e-6
    assert metrics["max_friction_violation_mps2"] <= 1e-5
    assert metrics["teleport_count"] == 0

    # Non-finite command must fail fast
    sim2 = TrafficSimulator(net, demand, signal_mode="none")
    sim2.step({})
    if sim2.active_vehicle_ids:
        with pytest.raises(ValueError, match="Non-finite"):
            sim2.step({sim2.active_vehicle_ids[0]: float("nan")})


# =============================================================================
# 5. I-R1: Deterministic SHA-256 Demand Parity, FIFO Depart-Delay, Zero Drops
# =============================================================================


def test_ir1_demand_sha256_parity_and_tamper_detection() -> None:
    net = build_grid_network(2, 2, name="ir1_2x2")
    c1 = generate_random_demand(net, seed=2026, duration_s=60.0, arrival_rate_veh_per_s=0.5)
    c2 = generate_random_demand(net, seed=2026, duration_s=60.0, arrival_rate_veh_per_s=0.5)
    c3 = generate_random_demand(net, seed=2027, duration_s=60.0, arrival_rate_veh_per_s=0.5)

    assert len(c1.vehicles) > 10
    assert c1.cohort_sha256 == c2.cohort_sha256
    assert verify_cohort_parity(c1, c2) is True
    assert verify_cohort_parity(c1, c3) is False
    assert c1.cohort_sha256 == compute_cohort_sha256(c1.vehicles)

    # Tampered hash must be rejected by TrafficSimulator
    bad_cohort = type(c1)(
        network_name=c1.network_name,
        seed=c1.seed,
        duration_s=c1.duration_s,
        arrival_rate_veh_per_s=c1.arrival_rate_veh_per_s,
        vehicles=c1.vehicles,
        cohort_sha256="0" * 64,
    )
    assert bad_cohort.verify_integrity() is False
    with pytest.raises(ValueError, match="SHA-256"):
        TrafficSimulator(net, bad_cohort)


def test_ir1_fifo_depart_delay_accounting_and_zero_drops() -> None:
    """Simultaneous arrivals on one entry lane queue in FIFO order with exact depart-delay accounting."""
    net = build_grid_network(1, 1, speed_limit=13.89, name="ir1_fifo")
    route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    edges = tuple(net.lanes[lid].edge_id for lid in route)
    specs = [
        VehicleSpec(f"v{i}", 0.0, route[0], route[1], route, edges, v_max_mps=13.89)
        for i in range(4)
    ]
    demand = make_custom_demand(net, specs)
    sim = TrafficSimulator(net, demand, signal_mode="none")
    metrics = sim.run(lambda s: {vid: 2.8 for vid in s.active_vehicle_ids}, max_time_s=40.0)

    assert metrics["n_total"] == 4
    assert metrics["n_completed"] == 4
    assert metrics["n_active_end"] == 0
    assert metrics["n_queued_end"] == 0
    assert metrics["completion_rate"] == 1.0
    assert metrics["collision_pairs"] == 0
    assert metrics["teleport_count"] == 0

    recs = {r.veh_id: r for r in sim._completed}
    assert recs["v0"].depart_delay_s == 0.0
    # Vehicles v1..v3 had to wait in FIFO queue -> strictly positive increasing depart delays
    assert 0.0 < recs["v1"].depart_delay_s < recs["v2"].depart_delay_s < recs["v3"].depart_delay_s
    # Depart delay MUST be strictly included inside total_delay_s
    for vid in ("v1", "v2", "v3"):
        assert recs[vid].total_delay_s >= recs[vid].depart_delay_s - 0.05
    assert metrics["mean_depart_delay_s"] > 0.0
    assert metrics["mean_delay_completed_s"] >= metrics["mean_depart_delay_s"] - 0.05


# =============================================================================
# 6. Procedural Grids, Signal Plan Validation (I-B2), & V2V/Trace Integrity
# =============================================================================


def test_procedural_grid_topologies_and_signal_validation() -> None:
    for rows, cols, bx, by, style in [
        (1, 1, 100.0, 100.0, "split"),
        (1, 1, 100.0, 100.0, "nema_protected"),
        (2, 2, 100.0, 100.0, "split"),
        (2, 3, [90.0, 140.0], [115.0], "nema_protected"),
        (3, 3, [110.0, 160.0], [110.0, 160.0], "split"),
        (4, 4, 130.0, 130.0, "split"),
    ]:
        net = build_grid_network(rows, cols, bx, by, signal_style=style)
        assert len(net.intersections) == rows * cols
        for junc in net.intersections:
            assert junc.signal_plan is not None
            assert junc.signal_plan.is_valid is True, f"{junc.junction_id}: {junc.signal_plan.validation_errors}"
            assert len(junc.crosswalks) == 4

    # Verify validate_signal_plan explicitly rejects broken zero-yellow and conflicting plans
    g1 = build_grid_network(1, 1)
    j0 = g1.junctions["J_0_0"]
    mids = j0.movement_ids
    n = len(mids)
    # Broken plan 1: direct G -> r with zero yellow
    bad_no_yellow = SignalPlan(
        junction_id="J_0_0",
        program_id="bad_no_yellow",
        movement_ids=mids,
        phases=((10.0, "G" * (n // 2) + "r" * (n - n // 2)), (10.0, "r" * (n // 2) + "G" * (n - n // 2))),
    )
    ok, errs = validate_signal_plan(bad_no_yellow, j0.conflicts, min_yellow_s=2.5)
    assert ok is False and len(errs) > 0

    # Broken plan 2: simultaneous protected green on ALL movements (crossing conflict)
    bad_all_green = SignalPlan(
        junction_id="J_0_0",
        program_id="bad_all_green",
        movement_ids=mids,
        phases=((20.0, "G" * n), (3.0, "y" * n), (1.0, "r" * n)),
    )
    ok, errs = validate_signal_plan(bad_all_green, j0.conflicts, min_yellow_s=2.5)
    assert ok is False and any("simultaneous green" in e for e in errs)


def test_v2v_neighborhoods_and_lossless_trace_sha256() -> None:
    net = build_grid_network(2, 2, name="trace_2x2")
    demand = generate_random_demand(net, seed=77, duration_s=20.0, arrival_rate_veh_per_s=0.4)

    sim_a = TrafficSimulator(net, demand, signal_mode="fixed", record_trace=True, r_comm_m=90.0)
    sim_b = TrafficSimulator(net, demand, signal_mode="fixed", record_trace=True, r_comm_m=90.0)

    saw_hood_vehicle = False
    while not sim_a.is_done and sim_a.t < 25.0:
        v2v = sim_a.get_v2v_states()
        hoods = sim_a.get_intersection_neighborhoods(v2v_states=v2v)
        for jid, members in hoods.items():
            jx, jy = net.junctions[jid].xy
            for st in members:
                saw_hood_vehicle = True
                assert math.hypot(st.x - jx, st.y - jy) <= 90.0 + 1e-6
                assert st.signal_state in ("G", "g", "y", "r", "NONE")
        sim_a.step({vid: 0.0 for vid in v2v})

    sim_b.run(lambda s: {vid: 0.0 for vid in s.active_vehicle_ids}, max_time_s=25.0)
    assert saw_hood_vehicle is True

    tr_a = sim_a.export_trace()
    tr_b = sim_b.export_trace()
    assert tr_a["trace_sha256"] == tr_b["trace_sha256"]
    assert tr_a["cohort_sha256"] == demand.cohort_sha256
    assert len(tr_a["frames"]) > 10


# =============================================================================
# 7. SUMO `.net.xml` Importer & Broken `<tlLogic>` Rejection (I-B2)
# =============================================================================


def test_load_sumo_network_grid3x3_and_berlin_and_saltlake_rejection() -> None:
    # 1. grid3x3_unregulated.net.xml
    unreg_path = REPO_ROOT / "configs" / "networks" / "grid3x3_unregulated.net.xml"
    assert unreg_path.exists()
    net_u = load_sumo_network(unreg_path)
    assert len(net_u.intersections) == 9
    assert len(net_u.entry_lane_ids) > 0 and len(net_u.exit_lane_ids) > 0
    dem_u = generate_random_demand(net_u, seed=42, duration_s=25.0, arrival_rate_veh_per_s=0.4)
    sim_u = TrafficSimulator(net_u, dem_u, signal_mode="none")
    m_u = sim_u.run(lambda s: {vid: 0.0 for vid in s.active_vehicle_ids}, max_time_s=40.0)
    assert m_u["nan_detected"] is False and m_u["teleport_count"] == 0

    # 2. grid3x3.net.xml (uses SUMO lowercase permissive 'g' on turns alongside opposing 'G'/'y')
    reg_path = REPO_ROOT / "configs" / "networks" / "grid3x3.net.xml"
    assert reg_path.exists()
    # Default allow_permissive_g=False strictly rejects crossing permissive 'g' phases
    net_r_strict = load_sumo_network(reg_path, strict_signals=False, allow_permissive_g=False)
    sig_juncs_strict = [j for j in net_r_strict.intersections if j.signal_plan is not None]
    assert len(sig_juncs_strict) == 9
    assert all(not j.signal_plan.is_valid for j in sig_juncs_strict if j.signal_plan is not None)
    # Explicit opt-in allow_permissive_g=True accepts valid permissive 'g' plans
    net_r_perm = load_sumo_network(reg_path, strict_signals=True, allow_permissive_g=True)
    sig_juncs_perm = [j for j in net_r_perm.intersections if j.signal_plan is not None]
    assert len(sig_juncs_perm) == 9
    assert all(j.signal_plan.is_valid for j in sig_juncs_perm if j.signal_plan is not None)

    # 3. berlin_doerpfeldstr real-world SUMO network (if present on disk)
    berlin_path = REPO_ROOT / "data" / "realworld" / "berlin_doerpfeldstr" / "raw" / "net.net.xml.gz"
    if berlin_path.exists():
        net_b = load_sumo_network(berlin_path)
        assert len(net_b.lanes) > 100
        assert len(net_b.movements) > 100
        assert sum(len(j.crosswalks) for j in net_b.junctions.values()) > 50

    # 4. saltlake2 broken dummy 5s zero-yellow <tlLogic> MUST be rejected (I-B2)
    sl_path = REPO_ROOT / "data" / "realworld" / "saltlake2_400sX200w" / "raw" / "saltlake2_400sX200w.net.xml"
    if sl_path.exists():
        net_sl = load_sumo_network(sl_path, strict_signals=False)
        sl_tls = [j for j in net_sl.intersections if j.signal_plan is not None]
        assert len(sl_tls) == 2
        for j in sl_tls:
            assert j.signal_plan is not None
            assert j.signal_plan.is_valid is False
            assert any("yellow" in err.lower() for err in j.signal_plan.validation_errors)

        with pytest.raises(ValueError, match="Invalid SignalPlan"):
            load_sumo_network(sl_path, strict_signals=True)

        dem_sl = generate_random_demand(net_sl, seed=1, duration_s=10.0, arrival_rate_veh_per_s=0.3)
        with pytest.raises(ValueError, match="invalid SignalPlan"):
            TrafficSimulator(net_sl, dem_sl, signal_mode="fixed")


# =============================================================================
# 8. Regression Tests for Milestone 1 Audit Findings (M1-1 .. M1-5)
# =============================================================================


def test_m1_1_validate_signal_plan_closes_all_loopholes() -> None:
    """M1-1: Reject starved all-red, y+G crossing overlap, G->y->G missing red, and crossing g+g."""
    g1 = build_grid_network(1, 1)
    j0 = g1.junctions["J_0_0"]
    mids = j0.movement_ids
    n = len(mids)
    idx_eb_s = mids.index("W_0_to_J_0_0_0->J_0_0_to_E_0_0")
    idx_nb_s = mids.index("S_0_to_J_0_0_0->J_0_0_to_N_0_0")

    # 1. All-red starved signal must be rejected
    starved = SignalPlan("J_0_0", "starved", mids, ((60.0, "r" * n),))
    ok, errs = validate_signal_plan(starved, j0.conflicts)
    assert ok is False and any("starved" in e for e in errs)

    # 2. Crossing 'G' opened during opposing movement's 'y' clearance must be rejected
    def _mk(ch_map: dict[int, str], default: str = "r") -> str:
        arr = [default] * n
        for k, v in ch_map.items():
            arr[k] = v
        return "".join(arr)

    # Build a full-coverage plan where NS opens 'G' while EW is still 'y'
    ew_idxs = [i for i, m in enumerate(mids) if m.startswith(("W_0", "E_0"))]
    ns_idxs = [i for i, m in enumerate(mids) if m.startswith(("S_0", "N_0"))]
    y_overlap = SignalPlan(
        "J_0_0",
        "y_overlap",
        mids,
        (
            (12.0, _mk({i: "G" for i in ew_idxs})),
            (3.0, _mk({**{i: "y" for i in ew_idxs}, **{i: "G" for i in ns_idxs}})),
            (12.0, _mk({i: "G" for i in ns_idxs})),
            (3.0, _mk({i: "y" for i in ns_idxs})),
            (1.0, "r" * n),
        ),
    )
    ok, errs = validate_signal_plan(y_overlap, j0.conflicts)
    assert ok is False and any("clearance overlap" in e for e in errs)

    # 3. Direct G -> y -> G (missing red after yellow) must be rejected
    gyg = SignalPlan(
        "J_0_0",
        "gyg",
        mids,
        (
            (10.0, _mk({idx_eb_s: "G"})),
            (3.0, _mk({idx_eb_s: "y"})),
        ),
    )
    ok, errs = validate_signal_plan(gyg, j0.conflicts)
    assert ok is False and any("without red clearance" in e or "does not terminate in red" in e for e in errs)

    # 4. Simultaneous lowercase 'g'+'g' on crossing conflict rejected by default (allow_permissive_g=False)
    gg_cross = SignalPlan(
        "J_0_0",
        "gg_cross",
        (mids[idx_eb_s], mids[idx_nb_s]),
        ((15.0, "gg"), (3.0, "yy"), (1.0, "rr")),
    )
    ok_def, errs_def = validate_signal_plan(gg_cross, j0.conflicts, allow_permissive_g=False)
    assert ok_def is False and len(errs_def) > 0
    # Even with allow_permissive_g=True, simultaneous crossing 'yy' is still rejected
    ok_yy, _ = validate_signal_plan(gg_cross, j0.conflicts, allow_permissive_g=True)
    assert ok_yy is False

    # Pure 'g' + 'g' with staggered yellow (never overlapping 'y'+'y') passes ONLY when allow_permissive_g=True
    gg_stagger = SignalPlan(
        "J_0_0",
        "gg_stagger",
        (mids[idx_eb_s], mids[idx_nb_s]),
        ((15.0, "Gg"), (3.0, "yg"), (10.0, "rg"), (3.0, "ry"), (1.0, "rr")),
    )
    ok_strict, _ = validate_signal_plan(gg_stagger, j0.conflicts, allow_permissive_g=False)
    ok_optin, errs_optin = validate_signal_plan(gg_stagger, j0.conflicts, allow_permissive_g=True)
    assert ok_strict is False
    assert ok_optin is True and errs_optin == []


def test_m1_2_cohort_sha256_covers_lanes_and_all_kinematic_params() -> None:
    """M1-2: Different physical lanes or j_max/mu_lat/wheelbase/vtype must change cohort_sha256."""
    net = load_sumo_network(REPO_ROOT / "configs" / "networks" / "grid3x3.net.xml", allow_permissive_g=True)
    base = VehicleSpec(
        "v0",
        0.0,
        "A0A1_1",
        "A0A1.105.00_1",
        ("A0A1_1", "A0A1.105.00_1"),
        ("A0A1", "A0A1.105.00"),
        j_max_mps3=4.0,
        mu_lat=0.65,
        wheelbase_m=2.75,
        vtype="passenger",
    )
    diff_lane = VehicleSpec(
        "v0",
        0.0,
        "A0A1_2",
        "A0A1.105.00_3",
        ("A0A1_2", "A0A1.105.00_3"),
        ("A0A1", "A0A1.105.00"),
        j_max_mps3=4.0,
        mu_lat=0.65,
        wheelbase_m=2.75,
        vtype="passenger",
    )
    diff_jerk_mu = VehicleSpec(
        "v0",
        0.0,
        "A0A1_1",
        "A0A1.105.00_1",
        ("A0A1_1", "A0A1.105.00_1"),
        ("A0A1", "A0A1.105.00"),
        j_max_mps3=99.0,
        mu_lat=1.50,
        wheelbase_m=2.75,
        vtype="passenger",
    )
    diff_wb = VehicleSpec(
        "v0",
        0.0,
        "A0A1_1",
        "A0A1.105.00_1",
        ("A0A1_1", "A0A1.105.00_1"),
        ("A0A1", "A0A1.105.00"),
        wheelbase_m=3.20,
    )
    diff_vtype = VehicleSpec(
        "v0",
        0.0,
        "A0A1_1",
        "A0A1.105.00_1",
        ("A0A1_1", "A0A1.105.00_1"),
        ("A0A1", "A0A1.105.00"),
        vtype="delivery",
    )

    c_base = make_custom_demand(net, [base])
    for variant in (diff_lane, diff_jerk_mu, diff_wb, diff_vtype):
        c_var = make_custom_demand(net, [variant])
        assert verify_cohort_parity(c_base, c_var) is False
        assert c_base.cohort_sha256 != c_var.cohort_sha256


def test_m1_3_nonstop_rate_ungamable_and_trace_sha256_commits_full_bundle() -> None:
    """M1-3: Freezing 9/10 cars yields nonstop_rate=0.10 (not 1.0); trace_sha256 commits metrics & collisions."""
    net = build_grid_network(1, 1, speed_limit=13.89, name="m1_3_test")
    route_eb = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    route_wb = ("E_0_to_J_0_0_0", "J_0_0_to_W_0_0")
    edges_eb = tuple(net.lanes[l].edge_id for l in route_eb)
    edges_wb = tuple(net.lanes[l].edge_id for l in route_wb)

    specs = [VehicleSpec("free_0", 0.0, route_eb[0], route_eb[1], route_eb, edges_eb)] + [
        VehicleSpec(f"frozen_{i}", round(0.5 * i, 4), route_wb[0], route_wb[1], route_wb, edges_wb)
        for i in range(9)
    ]
    sim = TrafficSimulator(net, make_custom_demand(net, specs), signal_mode="none", record_trace=True)

    def freeze_ctrl(s: TrafficSimulator) -> dict[str, float]:
        return {vid: (0.0 if vid == "free_0" else -5.5) for vid in s.active_vehicle_ids}

    m = sim.run(freeze_ctrl, max_time_s=25.0)
    assert m["n_total"] == 10
    assert m["n_completed"] == 1
    assert abs(m["completion_rate"] - 0.10) < 1e-9
    assert abs(m["nonstop_rate"] - 0.10) < 1e-9
    assert abs(m["nonstop_rate_completed"] - 1.0) < 1e-9

    # Verify trace_sha256 commits collisions and metrics (not just 10 Hz frames!)
    tr1 = sim.export_trace()
    assert "frames_sha256" in tr1 and "trace_sha256" in tr1
    assert tr1["trace_sha256"] != tr1["frames_sha256"]
    # Inject a synthetic sub-step collision without touching _trace_frames -> trace_sha256 MUST change!
    from nextgen.env.simulator import CollisionEvent
    sim.collision_events.append(CollisionEvent(1.01, "free_0", "frozen_0", -0.05, 90.0, 90.0, True, "J_0_0"))
    sim.colliding_pairs.add(("free_0", "frozen_0"))
    tr2 = sim.export_trace()
    assert tr2["frames_sha256"] == tr1["frames_sha256"]
    assert tr2["trace_sha256"] != tr1["trace_sha256"]


def test_m1_4_high_speed_oblique_grazing_and_spawn_substep_time_sync() -> None:
    """M1-4: High-speed 30 m/s grazing at dt_phys=0.05 s caught 100%, and mid-substep spawn stays synchronized."""
    net = build_grid_network(1, 1, speed_limit=30.0, fringe_length=90.0, name="m1_4_30mps")
    v_fast = 30.0
    L, W = 4.5, 1.85
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    nb_route = ("S_0_to_J_0_0_0", "J_0_0_to_N_0_0")
    dt_dead = (91.75 - 88.25) / v_fast
    extra_1cm = ((L + W) - 0.01) / v_fast

    for k in range(10):
        phase = round(k * 0.01, 6)
        specs = [
            VehicleSpec("eb", phase, eb_route[0], eb_route[1], eb_route, tuple(net.lanes[l].edge_id for l in eb_route), v_max_mps=v_fast),
            VehicleSpec("nb", round(phase + dt_dead + extra_1cm, 6), nb_route[0], nb_route[1], nb_route, tuple(net.lanes[l].edge_id for l in nb_route), v_max_mps=v_fast),
        ]
        sim = TrafficSimulator(net, make_custom_demand(net, specs, seed=k), dt_ctrl=0.10, dt_phys=0.05, signal_mode="none")
        m = sim.run(lambda s: {vid: 0.0 for vid in s.active_vehicle_ids}, max_time_s=8.0)
        assert m["collision_pairs"] == 1 and m["min_obb_clearance_m"] <= 0.0

    # Mid-substep spawn timing synchronization check (prev_t matches exact t_spawn)
    specs_sync = [
        VehicleSpec("a", 0.0, eb_route[0], eb_route[1], eb_route, tuple(net.lanes[l].edge_id for l in eb_route), v_max_mps=13.89),
        VehicleSpec("b", 0.007, nb_route[0], nb_route[1], nb_route, tuple(net.lanes[l].edge_id for l in nb_route), v_max_mps=13.89),
    ]
    sim_sync = TrafficSimulator(net, make_custom_demand(net, specs_sync), dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")
    sim_sync.step({"a": 0.0, "b": 0.0})
    assert abs(sim_sync._active["b"].t_spawn - 0.007) < 1e-9
    assert abs(sim_sync._active["b"].s - 13.89 * (0.10 - 0.007)) < 1e-6


def test_m1_5_jerk_feasible_curve_braking_and_non_negative_raw_delay() -> None:
    """M1-5: Curve-cap auto-braking obeys j_max strictly (0 jerk violation), and raw delay >= 0 even at a_max."""
    net = build_grid_network(1, 1, speed_limit=13.89, name="m1_5_turn")
    for route, a_cmd in [
        (("W_0_to_J_0_0_0", "J_0_0_to_N_0_0"), 0.0),
        (("W_0_to_J_0_0_0", "J_0_0_to_N_0_0"), 2.8),
        (("W_0_to_J_0_0_0", "J_0_0_to_S_0_0"), 0.0),
        (("W_0_to_J_0_0_0", "J_0_0_to_S_0_0"), 2.8),
        (("W_0_to_J_0_0_0", "J_0_0_to_E_0_0"), 2.8),
    ]:
        spec = VehicleSpec("v0", 0.0, route[0], route[1], route, tuple(net.lanes[l].edge_id for l in route))
        for enforce_jerk in (True, False):
            sim = TrafficSimulator(net, make_custom_demand(net, [spec]), signal_mode="none", enforce_jerk=enforce_jerk)
            m = sim.run(lambda s, ac=a_cmd: {vid: ac for vid in s.active_vehicle_ids}, max_time_s=30.0)
            rec = sim._completed[0]
            raw_delay = (rec.t_finish - rec.t_arrive) - rec.free_flow_time_s
            assert raw_delay >= -1e-6, f"Negative raw delay {raw_delay} for {route}, a={a_cmd}, ej={enforce_jerk}"
            assert m["max_jerk_violation_mps3"] <= 1e-5
            assert m["max_friction_violation_mps2"] <= 1e-5
            assert m["max_a_violation_mps2"] <= 1e-6
            assert m["max_v_violation_mps"] <= 1e-6
        # On straight route, zero curve auto-braking should ever fire
        if route[1].endswith("E_0_0"):
            assert m["curve_auto_brake_steps"] == 0


def test_m1_5_sumo_maps_zero_friction_and_jerk_violations() -> None:
    """M1-5 SUMO regression: dense knot rollout keeps friction & jerk violations == 0 on real SUMO maps."""
    candidates = [
        REPO_ROOT / "configs" / "networks" / "grid3x3.net.xml",
        REPO_ROOT / "data" / "realworld" / "ingolstadt7" / "raw" / "ingolstadt7.net.xml",
        REPO_ROOT / "data" / "realworld" / "cologne8" / "raw" / "cologne8.net.xml",
    ]
    tested = 0
    for net_path in candidates:
        if not net_path.exists():
            continue
        tested += 1
        net = load_sumo_network(net_path, allow_permissive_g=True)
        dem = generate_random_demand(net, seed=99, duration_s=20.0, arrival_rate_veh_per_s=0.5)
        sim = TrafficSimulator(net, dem, signal_mode="none", enforce_jerk=True)
        m = sim.run(lambda s: {vid: 2.8 for vid in s.active_vehicle_ids}, max_time_s=60.0)
        assert m["nan_detected"] is False
        assert m["max_friction_violation_mps2"] <= 1e-5, f"{net.name}: fric_v={m['max_friction_violation_mps2']}"
        assert m["max_jerk_violation_mps3"] <= 1e-4, f"{net.name}: jerk_v={m['max_jerk_violation_mps3']}"
        assert m["max_a_violation_mps2"] <= 1e-6
        assert m["max_v_violation_mps"] <= 1e-6
    assert tested >= 1


# =============================================================================
# 9. v2.2 Canonical Physics Helpers & Extended Swept-OBB Conflict Zones
# =============================================================================


def test_v22_canonical_jerk_stopping_distance_and_vcap_profile() -> None:
    """Verify canonical jerk_stopping_distance (scalar/array parity + fail-loud) & polyline vcap cache."""
    from nextgen.env.geometry import (
        compute_movement_conflict_zone,
        compute_polyline_vcap_profile,
        jerk_stopping_distance,
    )

    # 1. Exact scalar/vector parity across diverse initial states
    vs = np.array([0.0, 4.0, 10.0, 13.89, 13.89, 8.5], dtype=np.float64)
    a0s = np.array([0.0, 2.5, 0.0, 2.8, -5.5, -2.0], dtype=np.float64)
    vec_d = jerk_stopping_distance(vs, a0s, -5.5, 4.0)
    assert isinstance(vec_d, np.ndarray) and vec_d.shape == vs.shape
    for k in range(vs.size):
        sc_d = jerk_stopping_distance(float(vs[k]), float(a0s[k]), -5.5, 4.0)
        assert isinstance(sc_d, float)
        assert abs(sc_d - float(vec_d[k])) < 1e-12

    # Zero speed -> 0 stopping distance; braking already (a0 = a_min) stops shorter than accelerating (a0 > 0)
    assert jerk_stopping_distance(0.0, 0.0, -5.5, 4.0) == 0.0
    d_already_braking = jerk_stopping_distance(12.0, -5.5, -5.5, 4.0)
    d_accelerating = jerk_stopping_distance(12.0, 2.5, -5.5, 4.0)
    assert d_already_braking < d_accelerating
    assert abs(d_already_braking - (12.0 ** 2) / (2.0 * 5.5)) < 1e-9

    # Fail-loud on invalid kinematics
    with pytest.raises(ValueError):
        jerk_stopping_distance(10.0, 0.0, 0.0, 4.0)
    with pytest.raises(ValueError):
        jerk_stopping_distance(-1.0, 0.0, -5.5, 4.0)

    # 2. Polyline vcap profile: respects speed limit, drops on tight curve, isolates cache keys
    straight = PolylinePath.from_points([(0.0, 0.0), (40.0, 0.0)], resample_ds=0.5, smooth=False)
    curved = PolylinePath.from_points(
        cubic_bezier_polyline((0.0, 0.0), (1.0, 0.0), (8.0, 8.0), (0.0, 1.0), n_samples=41),
        resample_ds=0.25,
        smooth=False,
    )
    vc_str = compute_polyline_vcap_profile(straight, v_limit_mps=11.0, a_curve_brk_mps2=3.0, mu_lat=0.65)
    assert float(vc_str.max()) <= 11.0 + 1e-9
    assert float(vc_str.min()) >= 11.0 - 1e-6

    vc_curv = compute_polyline_vcap_profile(curved, v_limit_mps=13.89, a_curve_brk_mps2=3.0, mu_lat=0.65)
    vc_curv_tight = compute_polyline_vcap_profile(
        curved, v_limit_mps=13.89, a_curve_brk_mps2=3.0, mu_lat=0.65, lat_mu_fraction=0.40
    )
    assert float(vc_curv.min()) < 10.0
    assert float(vc_curv_tight.min()) < float(vc_curv.min()) - 1.0

    # 3. Extended ±L/2 swept-OBB conflict zone captures 0.2 m OSM short-stub overlaps & avoids parallel false positives
    stub_from = PolylinePath.from_points([(-30.0, 0.0), (0.0, 0.0)], resample_ds=0.5, smooth=False)
    stub_to_a = PolylinePath.from_points([(0.2, 0.0), (30.0, 0.0)], resample_ds=0.5, smooth=False)
    stub_to_b = PolylinePath.from_points([(0.2, 0.1), (20.0, 8.0)], resample_ds=0.5, smooth=False)
    stub_mov_a = PolylinePath.from_points([(0.0, 0.0), (0.2, 0.0)], resample_ds=0.1, smooth=False)
    stub_mov_b = PolylinePath.from_points([(0.0, 0.0), (0.2, 0.1)], resample_ds=0.1, smooth=False)
    cz_stub = compute_movement_conflict_zone(
        "stub_a",
        stub_mov_a,
        "stub_b",
        stub_mov_b,
        conflict_type="diverging",
        from_path_a=stub_from,
        to_path_a=stub_to_a,
        from_path_b=stub_from,
        to_path_b=stub_to_b,
    )
    assert cz_stub is not None
    assert cz_stub.s_enter_a < 0.0 and cz_stub.s_exit_a > stub_mov_a.total_length
    assert cz_stub.s_enter_b < 0.0 and cz_stub.s_exit_b > stub_mov_b.total_length

    # Parallel lanes separated by 3.5 m (> vehicle width 1.85 m) MUST produce zero false-positive conflict
    par_from_a = PolylinePath.from_points([(-30.0, 0.0), (0.0, 0.0)], resample_ds=0.5, smooth=False)
    par_to_a = PolylinePath.from_points([(12.0, 0.0), (40.0, 0.0)], resample_ds=0.5, smooth=False)
    par_mov_a = PolylinePath.from_points([(0.0, 0.0), (12.0, 0.0)], resample_ds=0.25, smooth=False)
    par_from_b = PolylinePath.from_points([(-30.0, 3.5), (0.0, 3.5)], resample_ds=0.5, smooth=False)
    par_to_b = PolylinePath.from_points([(12.0, 3.5), (40.0, 3.5)], resample_ds=0.5, smooth=False)
    par_mov_b = PolylinePath.from_points([(0.0, 3.5), (12.0, 3.5)], resample_ds=0.25, smooth=False)
    cz_par = compute_movement_conflict_zone(
        "par_a",
        par_mov_a,
        "par_b",
        par_mov_b,
        conflict_type="crossing",
        from_path_a=par_from_a,
        to_path_a=par_to_a,
        from_path_b=par_from_b,
        to_path_b=par_to_b,
    )
    assert cz_par is None



