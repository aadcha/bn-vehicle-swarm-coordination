"""Comprehensive verification suite for Stage 6 / Phase 2 Crosswalk Pedestrians under the
Lightless Emergent DBN Paradigm (I-P1, I-P3, I-D1, I-D2, I-R1, Phase 1 backward parity,
Phase 2 VAL benchmark, and zero-shot real crosswalk smoke check).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nextgen.data import ALL_TOPOLOGIES
from nextgen.dbn import EDGE_TYPE_PEDESTRIAN, NODE_TYPE_PEDESTRIAN
from nextgen.env import (
    DEFAULT_PED_RADIUS_M,
    PedestrianCollisionEvent,
    PedestrianSpec,
    TrafficSimulator,
    VehicleSpec,
    build_crosswalk_conflict_table,
    build_grid_network,
    check_all_veh_ped_obb_circle,
    generate_pedestrian_demand,
    generate_random_demand,
    load_sumo_network,
    make_custom_demand,
    make_custom_pedestrian_demand,
    obb_circle_signed_distance,
    verify_ped_cohort_parity,
)
from nextgen.policy import EmergentDBNCoordinator, MEUConfig, resolve_artifact_path
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import load_trained_policy

REPO_ROOT = Path(__file__).resolve().parents[2]
DBN_CKPT_REL = "outputs/nextgen/models/dbn_updater_stage3.pt"
DBN_META_REL = "outputs/nextgen/models/dbn_updater_stage3_meta.json"
POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_stage4.pt"
POL_META_REL = "outputs/nextgen/models/weaving_policy_stage4_meta.json"


def _load_stage3_4_models():
    torch.set_num_threads(4)
    dbn, _ = load_trained_dbn(
        resolve_artifact_path(DBN_CKPT_REL),
        resolve_artifact_path(DBN_META_REL),
        verify_sha256=True,
        device="cpu",
    )
    pol, _ = load_trained_policy(
        resolve_artifact_path(POL_CKPT_REL),
        resolve_artifact_path(POL_META_REL),
        verify_sha256=True,
        device="cpu",
    )
    return dbn, pol


# =============================================================================
# 0. Clean Isolation: Zero Legacy `swarm/` Imports
# =============================================================================


def test_pedestrians_module_has_zero_legacy_swarm_imports() -> None:
    ped_file = REPO_ROOT / "nextgen" / "env" / "pedestrians.py"
    tree = ast.parse(ped_file.read_text(encoding="utf-8"), filename=str(ped_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("swarm"), f"pedestrians.py imports legacy {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("swarm"), f"pedestrians.py imports from legacy {mod}"


# =============================================================================
# 1. I-P1: Exact Zero-Shrinkage OBB-to-Circle Signed Distance & 0% Tunneling
# =============================================================================


def test_obb_circle_signed_distance_analytical_and_vectorized_parity() -> None:
    """Analytically verify zero-shrinkage R_ped=0.35 m OBB-circle SDF & vectorized exactness."""
    L, W, R = 4.5, 1.85, DEFAULT_PED_RADIUS_M
    assert abs(R - 0.35) < 1e-12

    # 1. Exact front bumper tangent -> 0.0 (touching = collision)
    sd = obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.5 * L + R, 0.0, R)
    assert abs(sd) < 1e-12

    # 2. Front bumper separated by 1 mm -> +0.001 m
    sd = obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.5 * L + R + 0.001, 0.0, R)
    assert abs(sd - 0.001) < 1e-12

    # 3. Side edge overlapping by 1 cm -> -0.01 m
    sd = obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.0, -(0.5 * W + R - 0.01), R)
    assert abs(sd - (-0.01)) < 1e-12

    # 4. Rounded corner at exact 45 deg radial distance R + 0.25 m
    d_diag = (R + 0.25) / math.sqrt(2.0)
    sd = obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.5 * L + d_diag, 0.5 * W + d_diag, R)
    assert abs(sd - 0.25) < 1e-9

    # 5. Pedestrian center strictly inside OBB center -> -(min(L/2, W/2) + R)
    sd = obb_circle_signed_distance(10.0, -5.0, 0.7, L, W, 10.0, -5.0, R)
    assert abs(sd - (-(0.5 * W + R))) < 1e-9

    # 6. Rotated 90 deg vehicle: front bumper is along +y
    sd = obb_circle_signed_distance(2.0, 3.0, math.pi * 0.5, L, W, 2.0, 3.0 + 0.5 * L + R + 0.12, R)
    assert abs(sd - 0.12) < 1e-9

    # 7. Vectorized check_all_veh_ped_obb_circle matches scalar identically across 20x20 random pairs
    rng = np.random.default_rng(123)
    n_v, n_p = 20, 20
    veh_xy = rng.uniform(-12.0, 12.0, size=(n_v, 2))
    veh_yaws = rng.uniform(-math.pi, math.pi, size=(n_v,))
    veh_L = rng.uniform(4.2, 5.2, size=(n_v,))
    veh_W = rng.uniform(1.8, 2.1, size=(n_v,))
    ped_xy = rng.uniform(-12.0, 12.0, size=(n_p, 2))
    ped_r = np.full((n_p,), R, dtype=np.float64)

    vec_min, vec_cols = check_all_veh_ped_obb_circle(veh_xy, veh_yaws, veh_L, veh_W, ped_xy, ped_r)
    scalar_min = float("inf")
    scalar_cols: dict[tuple[int, int], float] = {}
    for i in range(n_v):
        for j in range(n_p):
            d = obb_circle_signed_distance(
                float(veh_xy[i, 0]),
                float(veh_xy[i, 1]),
                float(veh_yaws[i]),
                float(veh_L[i]),
                float(veh_W[i]),
                float(ped_xy[j, 0]),
                float(ped_xy[j, 1]),
                float(ped_r[j]),
            )
            scalar_min = min(scalar_min, d)
            if d <= 0.0:
                scalar_cols[(i, j)] = d

    assert abs(vec_min - scalar_min) < 1e-9
    assert {(i, j) for i, j, _ in vec_cols} == set(scalar_cols.keys())
    for i, j, d in vec_cols:
        assert abs(d - scalar_cols[(i, j)]) < 1e-9


@pytest.mark.parametrize("mode", ["dead_center", "grazing_5cm", "grazing_1cm", "near_miss_5cm"])
def test_ip1_substep_phase_shifted_veh_ped_zero_tunneling(mode: str) -> None:
    """I-P1: 20 sub-step phases in [0, dt_ctrl) catch 20/20 car-ped hits (0% tunneling) & 0/20 false positives."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=13.89, fringe_length=90.0, name="ip1_ped_1x1")
    v_car = 13.89
    v_ped = 1.40
    L, W, R = 4.5, 1.85, DEFAULT_PED_RADIUS_M
    dt_ctrl = 0.10

    # Eastbound vehicle on W_0 -> J_0_0 -> E_0: centerline y = 90 - 1.75 = 88.25, starts at x = 0.0.
    # Crosswalk J_0_0_cw_W is at x = 90 - 7.5 = 82.5, y from 86.0 to 94.0 (len=8.0m).
    # Spawn pedestrian at North curb (y=94.0, direction=-1 walking South) so u_eb = 94.0 - 88.25 = 5.75 m.
    # At t_ped_spawn (~4.11 s before crossing EB), vehicle is > 55 m upstream (>> d_emerg ~ 26.7 m),
    # so the pedestrian steps off immediately at t_ped_spawn and meets the non-yielding vehicle cleanly.
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    eb_edges = tuple(net.lanes[l].edge_id for l in eb_route)
    x_cw = 82.5
    u_eb = 5.75  # distance from North curb (y=94.0) south to EB lane center (y=88.25)

    dt_veh_to_cw = x_cw / v_car  # ~5.9395 s
    dt_ped_to_eb = u_eb / v_ped  # ~4.1071 s

    if mode == "dead_center":
        delta_t_ped = dt_veh_to_cw - dt_ped_to_eb
        expect_collision = True
    else:
        # Pedestrian walking South reaches y = 88.25 + (0.5*W + R) - overlap_m right as rear bumper clears x_cw
        overlap_m = {"grazing_5cm": 0.05, "grazing_1cm": 0.01, "near_miss_5cm": -0.05}[mode]
        u_at_rear = u_eb - (0.5 * W + R) + overlap_m
        t_rear = dt_veh_to_cw + (0.5 * L) / v_car
        delta_t_ped = t_rear - (u_at_rear / v_ped)
        expect_collision = overlap_m > 0.0

    caught = 0
    for phase_k in range(20):
        phase_shift = (phase_k / 20.0) * dt_ctrl
        t_v0 = round(phase_shift, 6)
        t_p0 = round(t_v0 + delta_t_ped, 6)
        assert t_p0 > 0.0

        dem = make_custom_demand(
            net,
            [
                VehicleSpec(
                    veh_id="car_0",
                    t_arrive=t_v0,
                    origin_lane_id=eb_route[0],
                    dest_lane_id=eb_route[1],
                    route_lane_ids=eb_route,
                    route_edges=eb_edges,
                    length_m=L,
                    width_m=W,
                    v_max_mps=v_car,
                )
            ],
            duration_s=10.0,
        )
        ped = make_custom_pedestrian_demand(
            net,
            [
                PedestrianSpec(
                    ped_id="ped_0",
                    t_arrive=t_p0,
                    junction_id="J_0_0",
                    crosswalk_id="J_0_0_cw_W",
                    direction=-1,
                    v_walk_mps=v_ped,
                    radius_m=R,
                    curb_approach_s=0.0,
                    curb_wait_s=0.0,
                    lat_offset_m=0.0,
                )
            ],
            duration_s=10.0,
        )
        sim = TrafficSimulator(
            net,
            dem,
            dt_ctrl=dt_ctrl,
            dt_phys=0.02,
            signal_mode="none",
            pedestrian_cohort=ped,
            ped_mode="lightless_curb_assertive",
        )
        m = sim.run(lambda s: {vid: 0.0 for vid in s.active_vehicle_ids}, max_time_s=15.0)
        if m["ped_collision_pairs"] > 0:
            caught += 1

    if expect_collision:
        assert caught == 20, f"I-P1 tunneling on mode={mode}: caught only {caught}/20 sub-step phases!"
    else:
        assert caught == 0, f"I-P1 false positive on mode={mode}: flagged {caught}/20 near-misses!"


# =============================================================================
# 2. Crosswalk-Movement Conflict Precomputation (Approach & Exit Crosswalks)
# =============================================================================


def test_crosswalk_movement_conflict_precomputation_approach_and_exit() -> None:
    """Every movement on a 4-way grid intersects exactly 1 approach crosswalk & 1 exit crosswalk."""
    net = build_grid_network(1, 1, lane_width=3.5, name="cw_geom_1x1")
    table = build_crosswalk_conflict_table(net)

    j0 = net.junctions["J_0_0"]
    assert len(table.crosswalks) == 4
    for mid in j0.movement_ids:
        confs = table.conflicts_for_movement(mid)
        assert len(confs) == 2, f"Movement {mid} expected 2 crosswalk conflicts, got {len(confs)}"
        approach_cs = [c for c in confs if not c.is_exit_crosswalk]
        exit_cs = [c for c in confs if c.is_exit_crosswalk]
        assert len(approach_cs) == 1 and len(exit_cs) == 1

        mov = net.movements[mid]
        c_app = approach_cs[0]
        c_ext = exit_cs[0]
        # Front bumper reaches approach crosswalk BEFORE stop-line (s_enter_veh < 0)
        assert c_app.s_enter_veh < 0.0 < c_app.s_exit_veh
        # Rear bumper clears exit crosswalk AFTER movement exit (s_exit_veh > mov.length_m)
        assert c_ext.s_enter_veh < mov.length_m < c_ext.s_exit_veh
        assert 0.0 <= c_app.u_enter_ped < c_app.u_exit_ped <= c_app.crosswalk_len
        assert 0.0 <= c_ext.u_enter_ped < c_ext.u_exit_ped <= c_ext.crosswalk_len


# =============================================================================
# 3. Phase 1 Bit-for-Bit Backward Compatibility (`pedestrian_cohort=None`)
# =============================================================================


def test_backward_compatibility_phase1_bit_for_bit() -> None:
    """pedestrian_cohort=None preserves exact Phase 1 metrics, schema, and trace_sha256."""
    dbn, pol = _load_stage3_4_models()
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()
    dem = generate_random_demand(net, seed=2000, duration_s=20.0, arrival_rate_veh_per_s=0.55)

    sim_default = TrafficSimulator(net, dem, signal_mode="none", record_trace=True)
    sim_none = TrafficSimulator(net, dem, signal_mode="none", record_trace=True, pedestrian_cohort=None)

    assert sim_default.get_pedestrian_v2x_states() == {}
    assert sim_none.get_pedestrian_v2x_states() == {}

    coord_a = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord_b = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord_a.reset(net)
    coord_b.reset(net)

    m_a = sim_default.run(coord_a, max_time_s=70.0)
    m_b = sim_none.run(coord_b, max_time_s=70.0)
    assert m_a == m_b
    assert not any(k.startswith("ped_") for k in m_a)

    tr_a = sim_default.export_trace()
    tr_b = sim_none.export_trace()
    assert tr_a["trace_sha256"] == tr_b["trace_sha256"]
    assert tr_a["frames_sha256"] == tr_b["frames_sha256"]
    assert "ped_collisions" not in tr_a
    assert all("pedestrians" not in fr for fr in tr_a["frames"])


# =============================================================================
# 4. Pedestrian Cohort SHA-256 Parity & Signalized vs Lightless Wait Comparison
# =============================================================================


def test_pedestrian_cohort_parity_and_signalized_vs_lightless() -> None:
    """Verify SHA-256 parity, realistic empirical specs, and dramatic lightless wait reduction."""
    dbn, pol = _load_stage3_4_models()
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()

    ped_a = generate_pedestrian_demand(net, seed=2000, duration_s=65.0, arrival_rate_per_junction_s=0.15)
    ped_b = generate_pedestrian_demand(net, seed=2000, duration_s=65.0, arrival_rate_per_junction_s=0.15)
    ped_c = generate_pedestrian_demand(net, seed=2001, duration_s=65.0, arrival_rate_per_junction_s=0.15)
    assert verify_ped_cohort_parity(ped_a, ped_b) is True
    assert verify_ped_cohort_parity(ped_a, ped_c) is False
    assert len(ped_a.pedestrians) >= 25
    for p in ped_a.pedestrians:
        assert 1.2 <= p.v_walk_mps <= 1.6
        assert abs(p.radius_m - DEFAULT_PED_RADIUS_M) < 1e-9

    # Signalized municipal Walk/Don't-Walk mode (FDW clearance >= cw_len / 1.2)
    dem_empty = generate_random_demand(net, seed=2000, duration_s=65.0, arrival_rate_veh_per_s=0.0)
    sim_sig = TrafficSimulator(net, dem_empty, signal_mode="fixed", pedestrian_cohort=ped_a, ped_mode="signalized_walk")
    m_sig = sim_sig.run(lambda s: {}, max_time_s=240.0)
    assert m_sig["ped_completion_rate"] == 1.0
    assert m_sig["ped_mean_wait_s"] > 5.0
    assert m_sig["ped_p95_wait_s"] > 20.0

    # Lightless DBN + MEU mode on the EXACT SAME pedestrian cohort + full vehicle traffic
    dem_veh = generate_random_demand(net, seed=2000, duration_s=65.0, arrival_rate_veh_per_s=0.55)
    sim_light = TrafficSimulator(net, dem_veh, signal_mode="none", pedestrian_cohort=ped_a, ped_mode="lightless_curb_assertive")
    coord = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord.reset(net)
    m_light = sim_light.run(coord, max_time_s=180.0)

    assert m_light["ped_cohort_sha256"] == m_sig["ped_cohort_sha256"]
    assert m_light["ped_collision_pairs"] == 0
    assert m_light["collision_pairs"] == 0
    assert m_light["ped_completion_rate"] == 1.0
    assert m_light["ped_mean_wait_s"] < 2.0
    assert m_light["ped_mean_wait_s"] < 0.25 * m_sig["ped_mean_wait_s"]


# =============================================================================
# 5. Exit-Crosswalk Upstream Anticipation & DBN Root Node Invariants
# =============================================================================


def test_exit_crosswalk_upstream_anticipation_no_junction_trapping() -> None:
    """Left-turning vehicle anticipates exit crosswalk pedestrian upstream via DBN without stalling mid-box."""
    dbn, pol = _load_stage3_4_models()
    net = build_grid_network(1, 1, fringe_length=100.0, speed_limit=12.5, name="exit_cw_1x1")
    left_route = ("W_0_to_J_0_0_0", "J_0_0_to_N_0_0")
    left_edges = tuple(net.lanes[l].edge_id for l in left_route)

    dem = make_custom_demand(
        net,
        [VehicleSpec("turn_0", 0.0, left_route[0], left_route[1], left_route, left_edges, v_max_mps=12.5)],
        duration_s=15.0,
    )
    # Pedestrian on EXIT crosswalk J_0_0_cw_N arriving so crossing overlaps the car's free-flow turn exit (~9.5 s)
    ped = make_custom_pedestrian_demand(
        net,
        [
            PedestrianSpec(
                ped_id="ped_exit_0",
                t_arrive=4.5,
                junction_id="J_0_0",
                crosswalk_id="J_0_0_cw_N",
                direction=1,
                v_walk_mps=1.35,
                radius_m=DEFAULT_PED_RADIUS_M,
                curb_approach_s=1.5,
                curb_wait_s=0.5,
            )
        ],
        duration_s=15.0,
    )

    sim = TrafficSimulator(net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive")
    coord = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord.reset(net)

    saw_ped_root_edge_upstream = False
    min_v_in_junction = float("inf")
    while not sim.is_done and sim.t < 40.0:
        v2v = sim.get_v2v_states()
        p2x = sim.get_pedestrian_v2x_states()
        st_v = v2v.get("turn_0")
        if st_v is not None and st_v.in_junction:
            min_v_in_junction = min(min_v_in_junction, st_v.v)
        if st_v is not None and p2x and st_v.dist_to_junction > 10.0 and not saw_ped_root_edge_upstream:
            # Verify DBN graph structure has NODE_TYPE_PEDESTRIAN root (+inf priority) & EDGE_TYPE_PEDESTRIAN
            bundle = coord.infer_contexts(net, v2v, float(sim.t), pedestrian_v2x_states=p2x)
            st_j, po_j = bundle.junction_results["J_0_0"]
            g = st_j.graph
            g.assert_is_dag()
            ped_nodes = [i for i in range(g.num_nodes) if int(g.node_types[i]) == NODE_TYPE_PEDESTRIAN]
            ped_edges = [e for e in range(g.num_edges) if int(g.edge_types[e]) == EDGE_TYPE_PEDESTRIAN]
            if ped_nodes and ped_edges:
                assert math.isinf(float(g.priority[ped_nodes[0]])) and float(g.priority[ped_nodes[0]]) > 0.0
                assert float(po_j.edge_probs_used[ped_edges[0]].item()) > 0.85
                saw_ped_root_edge_upstream = True
            # Reset cache to avoid double-step distortion, or simply continue cleanly via act()
            coord.reset(net)
        cmds = coord.act(sim)
        sim.step(cmds)

    m = sim.episode_metrics()
    assert saw_ped_root_edge_upstream, "Expected EDGE_TYPE_PEDESTRIAN for exit crosswalk while car was > 10m upstream!"
    assert m["ped_collision_pairs"] == 0
    assert m["min_ped_clearance_m"] > 0.35
    assert m["completion_rate"] == 1.0
    assert m["ped_completion_rate"] == 1.0
    assert min_v_in_junction > 1.0, f"Turning car stalled inside junction box (min_v={min_v_in_junction:.2f} m/s)!"


# =============================================================================
# 6. Phase 2 Lightless Weaving on VAL (`val_grid2x2_125` + `val_grid2x3_115`, 2000..2003)
# =============================================================================


def test_phase2_lightless_weaving_val_benchmark() -> None:
    """Phase 2 VAL suite (8 eps, ~37-69 peds/ep): 0 veh/ped cols, safe clearances, low ped wait, strict I-P3."""
    dbn, pol = _load_stage3_4_models()
    val_specs = [
        ("val_grid2x2_125", 2000, 0.55),
        ("val_grid2x2_125", 2001, 0.55),
        ("val_grid2x2_125", 2002, 0.55),
        ("val_grid2x2_125", 2003, 0.85),
        ("val_grid2x3_115", 2000, 0.60),
        ("val_grid2x3_115", 2001, 0.60),
        ("val_grid2x3_115", 2002, 0.60),
        ("val_grid2x3_115", 2003, 0.90),
    ]
    nets = {name: ALL_TOPOLOGIES[name].build_network() for name in ("val_grid2x2_125", "val_grid2x3_115")}

    obb_clears: list[float] = []
    ped_clears: list[float] = []
    ped_waits: list[float] = []
    total_peds = 0

    for topo, seed, vrate in val_specs:
        net = nets[topo]
        dem = generate_random_demand(net, seed=seed, duration_s=75.0, arrival_rate_veh_per_s=vrate)
        ped = generate_pedestrian_demand(net, seed=seed, duration_s=75.0, arrival_rate_per_junction_s=0.15)
        sim = TrafficSimulator(
            net,
            dem,
            signal_mode="none",
            pedestrian_cohort=ped,
            ped_mode="lightless_curb_assertive",
        )
        coord = EmergentDBNCoordinator(
            dbn, pol, mode="meu", ablation="none", meu_config=MEUConfig(lambda_coll=100.0, gamma_dev=0.08)
        )
        coord.reset(net)
        m = sim.run(coord, max_time_s=190.0)

        assert m["ped_collision_events"] == 0, f"Ped collision on {topo} s={seed}: {sim.ped_collision_events[:2]}"
        assert m["ped_collision_pairs"] == 0
        assert m["collision_events"] == 0, f"Veh collision on {topo} s={seed}: {sim.collision_events[:2]}"
        assert m["collision_pairs"] == 0
        assert m["min_ped_clearance_m"] > 0.30, f"Low ped clearance {m['min_ped_clearance_m']:.3f}m on {topo} s={seed}"
        assert m["min_obb_clearance_m"] > 0.05, f"Low OBB clearance {m['min_obb_clearance_m']:.3f}m on {topo} s={seed}"
        assert m["completion_rate"] == 1.0, f"Incomplete vehicles {m['completion_rate']} on {topo} s={seed}"
        assert m["ped_completion_rate"] >= 0.95, f"Incomplete peds {m['ped_completion_rate']} on {topo} s={seed}"
        assert m["ped_mean_wait_s"] < 2.0, f"High ped wait {m['ped_mean_wait_s']:.2f}s on {topo} s={seed}"
        # Strict I-P3 kinematic feasibility
        assert not m["nan_detected"]
        assert m["max_v_violation_mps"] <= 1e-5
        assert m["max_a_violation_mps2"] <= 1e-5
        assert m["max_jerk_violation_mps3"] <= 1e-4
        assert m["max_friction_violation_mps2"] <= 1e-4

        obb_clears.append(float(m["min_obb_clearance_m"]))
        ped_clears.append(float(m["min_ped_clearance_m"]))
        ped_waits.append(float(m["ped_mean_wait_s"]))
        total_peds += int(m["ped_total"])

    assert total_peds >= 350
    assert float(np.mean(obb_clears)) > 0.25
    assert float(np.min(ped_clears)) > 0.30
    assert float(np.mean(ped_waits)) < 2.0


# =============================================================================
# 7. Causal DBN Ablation (`I-D2`): `empty_edges` Removes EDGE_TYPE_PEDESTRIAN
# =============================================================================


def test_causal_dbn_ablation_empty_edges_causes_ped_and_veh_collisions() -> None:
    """I-D2: Ablating empty_edges sets PEDESTRIAN omega=0 and causes BOTH veh-ped and veh-veh collisions."""
    dbn, pol = _load_stage3_4_models()
    net = ALL_TOPOLOGIES["val_grid2x3_115"].build_network()
    dem = generate_random_demand(net, seed=2000, duration_s=65.0, arrival_rate_veh_per_s=0.60)
    ped = generate_pedestrian_demand(net, seed=2000, duration_s=65.0, arrival_rate_per_junction_s=0.15)

    # 1. Verify omega == 0.0 structurally on every EDGE_TYPE_PEDESTRIAN edge under empty_edges
    sim_chk = TrafficSimulator(net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive")
    coord_empty_chk = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_empty_chk.reset(net)
    checked_ped_edges = 0
    for _ in range(150):
        v2v = sim_chk.get_v2v_states()
        p2x = sim_chk.get_pedestrian_v2x_states()
        if v2v and p2x:
            bundle = coord_empty_chk.infer_contexts(net, v2v, float(sim_chk.t), pedestrian_v2x_states=p2x)
            for ctx in bundle.contexts.values():
                for pm in ctx.parents:
                    if pm.edge_type == EDGE_TYPE_PEDESTRIAN:
                        assert pm.omega == 0.0, f"Hidden pedestrian bypass! omega={pm.omega} under empty_edges"
                        checked_ped_edges += 1
        sim_chk.step({})
        if checked_ped_edges >= 10:
            break
    assert checked_ped_edges >= 10

    # 2. Full closed-loop comparison: full DBN (0/0 cols) vs empty_edges (>0 veh-ped AND >0 veh-veh cols)
    sim_empty = TrafficSimulator(net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive")
    coord_empty = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_empty.reset(net)
    m_empty = sim_empty.run(coord_empty, max_time_s=180.0)

    assert m_empty["ped_collision_pairs"] > 0, "I-D2 violation: empty_edges caused 0 vehicle-pedestrian collisions!"
    assert m_empty["collision_pairs"] > 0, "I-D2 violation: empty_edges caused 0 vehicle-vehicle collisions!"
    assert m_empty["min_ped_clearance_m"] <= 0.0


# =============================================================================
# 8. Prefix Causality (`I-D1`): Mutating Future Pedestrians (t > T) -> 0.0 Diff
# =============================================================================


def test_prefix_causality_future_pedestrians_bit_for_bit() -> None:
    """I-D1: Wildly mutating all pedestrian arrivals at t > T causes bit-for-bit 0.0 diff for all t <= T."""
    dbn, pol = _load_stage3_4_models()
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()
    t_cut = 12.0

    dem = generate_random_demand(net, seed=2000, duration_s=25.0, arrival_rate_veh_per_s=0.65)
    ped_base = generate_pedestrian_demand(net, seed=2000, duration_s=25.0, arrival_rate_per_junction_s=0.18)

    # Keep all pedestrians with t_arrive <= t_cut identical; wildly mutate all t_arrive > t_cut + add 25 extra!
    prefix_peds = [p for p in ped_base.pedestrians if p.t_arrive <= t_cut]
    extra_future = generate_pedestrian_demand(net, seed=9999, duration_s=12.0, arrival_rate_per_junction_s=0.50)
    mut_future_peds = [
        PedestrianSpec(
            ped_id=f"mut_{idx:05d}",
            t_arrive=round(t_cut + 0.25 + p.t_arrive, 6),
            junction_id=p.junction_id,
            crosswalk_id=p.crosswalk_id,
            direction=-1 if p.direction == 1 else 1,
            v_walk_mps=1.55,
            radius_m=DEFAULT_PED_RADIUS_M,
            curb_approach_s=p.curb_approach_s,
            curb_wait_s=p.curb_wait_s,
            lat_offset_m=p.lat_offset_m,
            platoon_id=10_000 + idx,
        )
        for idx, p in enumerate(extra_future.pedestrians)
    ]
    ped_mut = make_custom_pedestrian_demand(net, prefix_peds + mut_future_peds, seed=2000, duration_s=25.0)
    assert len(prefix_peds) >= 3 and len(mut_future_peds) >= 10

    def _rollout(ped_cohort):
        sim = TrafficSimulator(net, dem, signal_mode="none", pedestrian_cohort=ped_cohort, ped_mode="lightless_curb_assertive")
        coord = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
        coord.reset(net)
        log = []
        for _ in range(220):  # t = 0.0 .. 22.0 s
            v2v = sim.get_v2v_states()
            p2x = sim.get_pedestrian_v2x_states()
            cmds = coord.act(sim)
            log.append((round(sim.t, 4), cmds, v2v, p2x))
            sim.step(cmds)
        return log

    log_a = _rollout(ped_base)
    log_b = _rollout(ped_mut)

    checked_actions = 0
    checked_peds = 0
    for t_val, cmds_a, v2v_a, p2x_a in log_a:
        idx = int(round(t_val * 10))
        _, cmds_b, v2v_b, p2x_b = log_b[idx]
        if t_val <= t_cut + 1e-9:
            assert set(cmds_a.keys()) == set(cmds_b.keys())
            assert set(p2x_a.keys()) == set(p2x_b.keys())
            for vid in cmds_a:
                checked_actions += 1
                assert abs(cmds_a[vid] - cmds_b[vid]) == 0.0, f"I-D1 action diff at t={t_val} {vid}"
                assert abs(v2v_a[vid].x - v2v_b[vid].x) == 0.0
                assert abs(v2v_a[vid].v - v2v_b[vid].v) == 0.0
            for pid in p2x_a:
                checked_peds += 1
                assert p2x_a[pid] == p2x_b[pid]
    assert checked_actions > 100 and checked_peds > 20

    # Confirm future mutation actually altered trajectories for t > t_cut
    any_future_diff = any(
        set(log_a[k][3].keys()) != set(log_b[k][3].keys())
        for k in range(int(t_cut * 10) + 5, len(log_a))
    )
    assert any_future_diff


# =============================================================================
# 9. Trace Export, Blender Compatibility & SHA-256 Commitment
# =============================================================================


def test_trace_export_pedestrians_blender_schema_and_sha256() -> None:
    """export_trace() records Blender-compatible pedestrian frames & binds ped_collisions into trace_sha256."""
    net = build_grid_network(1, 1, name="trace_ped_1x1")
    dem = generate_random_demand(net, seed=42, duration_s=10.0, arrival_rate_veh_per_s=0.3)
    ped = generate_pedestrian_demand(net, seed=42, duration_s=10.0, arrival_rate_per_junction_s=0.3)
    sim = TrafficSimulator(
        net,
        dem,
        signal_mode="none",
        record_trace=True,
        pedestrian_cohort=ped,
        ped_mode="lightless_curb_assertive",
    )
    sim.run(lambda s: {vid: 0.0 for vid in s.active_vehicle_ids}, max_time_s=12.0)

    tr1 = sim.export_trace()
    assert tr1["ped_cohort_sha256"] == ped.ped_cohort_sha256
    assert "ped_collisions" in tr1
    ped_frames = [fr for fr in tr1["frames"] if fr.get("pedestrians")]
    assert len(ped_frames) > 10
    sample_p = ped_frames[0]["pedestrians"][0]
    for req_key in ("id", "x", "y", "yaw", "v", "L", "W", "radius_m", "state", "crosswalk_id", "junction_id", "u_along_crosswalk", "is_jaywalking"):
        assert req_key in sample_p, f"Missing trace pedestrian key {req_key!r}"

    # Inject a synthetic sub-step pedestrian collision -> trace_sha256 MUST change while frames_sha256 stays unchanged
    sim.ped_collision_events.append(
        PedestrianCollisionEvent(1.01, "veh_00000", "ped_00000", -0.05, 90.0, 90.0, "J_0_0_cw_W", "J_0_0", "crossing")
    )
    sim.ped_colliding_pairs.add(("veh_00000", "ped_00000"))
    tr2 = sim.export_trace()
    assert tr2["frames_sha256"] == tr1["frames_sha256"]
    assert tr2["trace_sha256"] != tr1["trace_sha256"]


# =============================================================================
# 10. Zero-Shot Real Crosswalk Smoke Check (`grid3x3` & `berlin_doerpfeldstr`)
# =============================================================================


def test_zero_shot_real_crosswalk_smoke_grid3x3_and_berlin() -> None:
    """Zero-tuning smoke check: demand generation, conflict table & stepping on grid3x3 and Berlin SUMO."""
    # 1. Procedural 3x3 crosswalks
    net3 = build_grid_network(3, 3, name="smoke_grid3x3")
    tab3 = build_crosswalk_conflict_table(net3)
    assert len(tab3.crosswalks) == 36
    assert len(tab3.by_pair) == 216
    ped3 = generate_pedestrian_demand(net3, seed=7001, duration_s=30.0, arrival_rate_per_junction_s=0.12)
    assert ped3.verify_integrity() and len(ped3.pedestrians) >= 15

    # 2. Real-world Berlin-Adlershof Doerpfeldstrasse SUMO crosswalk geometries
    berlin_path = resolve_artifact_path("data/realworld/berlin_doerpfeldstr/raw/net.net.xml.gz")
    if not berlin_path.exists():
        pytest.skip(f"Berlin SUMO network not present at {berlin_path}")
    net_b = load_sumo_network(berlin_path, compute_conflict_zones=False)
    tab_b = build_crosswalk_conflict_table(net_b)
    assert len(tab_b.crosswalks) > 100
    assert len(tab_b.by_pair) > 200
    ped_b = generate_pedestrian_demand(net_b, seed=7002, duration_s=25.0, arrival_rate_per_junction_s=0.12)
    assert ped_b.verify_integrity() and len(ped_b.pedestrians) >= 50

    dem_b = generate_random_demand(net_b, seed=7002, duration_s=15.0, arrival_rate_veh_per_s=0.5)
    sim_b = TrafficSimulator(
        net_b,
        dem_b,
        signal_mode="none",
        pedestrian_cohort=ped_b,
        ped_mode="lightless_curb_assertive",
    )
    for _ in range(50):
        sim_b.step({})
    p2x_b = sim_b.get_pedestrian_v2x_states()
    assert len(p2x_b) > 0
    for st_p in p2x_b.values():
        assert math.isfinite(st_p.x) and math.isfinite(st_p.y) and math.isfinite(st_p.yaw)
        assert st_p.state in ("approaching_curb", "waiting_curb", "crossing")


# =============================================================================
# 11. Milestone 6 Audit Regressions (`M6-1` Stopped-Car Deadlock & `M6-2` External Signals)
# =============================================================================


def test_m6_1_stopped_car_outside_crosswalk_does_not_deadlock_curb_pedestrian() -> None:
    """M6-1: A vehicle parked politely at d_in = +0.28 m outside a crosswalk must NOT lock curb pedestrians."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=12.5, fringe_length=90.0, name="m6_1_unit")
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    eb_edges = tuple(net.lanes[l].edge_id for l in eb_route)
    cw_tab = build_crosswalk_conflict_table(net)
    cc_app = cw_tab.conflict_between(f"{eb_route[0]}->{eb_route[1]}", "J_0_0_cw_W")
    assert cc_app is not None

    # Target stop position: d_in = (90.0 - s_stop) + cc_app.s_enter_veh == +0.28 m
    s_stop_target = 90.0 + cc_app.s_enter_veh - 0.28
    dem = make_custom_demand(
        net,
        [VehicleSpec("parked_0", 0.0, eb_route[0], eb_route[1], eb_route, eb_edges, v_max_mps=12.5)],
        duration_s=15.0,
    )
    # Pedestrian arrives at curb after vehicle has already parked cleanly at d_in = +0.28 m
    ped = make_custom_pedestrian_demand(
        net,
        [
            PedestrianSpec(
                ped_id="ped_curb_0",
                t_arrive=8.0,
                junction_id="J_0_0",
                crosswalk_id="J_0_0_cw_W",
                direction=1,
                v_walk_mps=1.40,
                radius_m=DEFAULT_PED_RADIUS_M,
                curb_approach_s=1.0,
                curb_wait_s=0.5,
            )
        ],
        duration_s=15.0,
    )
    sim = TrafficSimulator(
        net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
    )

    # Park car cleanly at s_stop_target (d_in ~ +0.28 m) and hold v=0, a=0 while pedestrian crosses
    car_parked = False
    while not sim.is_done and sim.t < 25.0:
        v2v = sim.get_v2v_states()
        cmds: dict[str, float] = {}
        if "parked_0" in v2v:
            st = v2v["parked_0"]
            d_rem = s_stop_target - st.s_route
            if sim.t < 17.0:
                if d_rem <= 0.02 and st.v <= 0.05:
                    car_parked = True
                    cmds["parked_0"] = -5.5
                elif d_rem > 0.0:
                    v_des = min(st.v_max, math.sqrt(max(0.0, 2.0 * 3.0 * d_rem)))
                    cmds["parked_0"] = max(st.a_min, min(st.a_max, (v_des - st.v) / 0.2))
                else:
                    cmds["parked_0"] = -5.5
            else:
                cmds["parked_0"] = 2.8
        sim.step(cmds)

    m = sim.episode_metrics()
    assert car_parked is True
    assert m["ped_completion_rate"] == 1.0
    assert m["ped_collision_pairs"] == 0
    assert m["min_ped_clearance_m"] > 0.20
    assert m["ped_mean_wait_s"] <= 0.65, f"M6-1 regression: curb ped stalled {m['ped_mean_wait_s']:.2f}s for parked car!"


def test_m6_1_high_density_val_stress_zero_deadlocks_and_zero_collisions() -> None:
    """M6-1: All 3 auditor high-density VAL stress repros achieve 100% completion, 0 cols & low ped wait."""
    dbn, pol = _load_stage3_4_models()
    stress_repros = [
        ("val_grid2x3_115", 2001, 90.0, 0.75, 0.20, 220.0),
        ("val_grid2x3_115", 2012, 80.0, 1.15, 0.25, 210.0),
        ("val_grid2x2_125", 2014, 80.0, 1.20, 0.25, 210.0),
    ]
    nets = {name: ALL_TOPOLOGIES[name].build_network() for name in ("val_grid2x2_125", "val_grid2x3_115")}

    for topo, seed, dur, v_rate, p_rate, max_t in stress_repros:
        net = nets[topo]
        dem = generate_random_demand(net, seed=seed, duration_s=dur, arrival_rate_veh_per_s=v_rate)
        ped = generate_pedestrian_demand(net, seed=seed, duration_s=dur, arrival_rate_per_junction_s=p_rate)
        sim = TrafficSimulator(
            net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
        )
        coord = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
        coord.reset(net)
        m = sim.run(coord, max_time_s=max_t)

        assert m["completion_rate"] == 1.0, f"M6-1 deadlock on {topo} s={seed}: v_comp={m['completion_rate']}"
        assert m["ped_completion_rate"] == 1.0, f"M6-1 deadlock on {topo} s={seed}: p_comp={m['ped_completion_rate']}"
        assert m["collision_pairs"] == 0, f"Veh collision on {topo} s={seed}: {sim.collision_events[:2]}"
        assert m["ped_collision_pairs"] == 0, f"Ped collision on {topo} s={seed}: {sim.ped_collision_events[:2]}"
        assert m["ped_mean_wait_s"] < 1.5, f"High ped wait {m['ped_mean_wait_s']:.2f}s on {topo} s={seed}"
        assert m["ped_p95_wait_s"] < 5.0, f"High ped p95 wait {m['ped_p95_wait_s']:.2f}s on {topo} s={seed}"


def test_m6_2_external_signal_blocks_walk_on_straight_through_exit_green() -> None:
    """M6-2: Under signal_mode='external' + ped_mode='signalized_walk', straight-through exit green blocks WALK."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=13.89, name="m6_2_ext_sig")
    dem = generate_random_demand(net, seed=1, duration_s=5.0, arrival_rate_veh_per_s=0.0)
    # Pedestrian on J_0_0_cw_E: Eastbound straight W->E exits across J_0_0_cw_E!
    ped = make_custom_pedestrian_demand(
        net,
        [
            PedestrianSpec(
                ped_id="ped_ext_0",
                t_arrive=0.0,
                junction_id="J_0_0",
                crosswalk_id="J_0_0_cw_E",
                direction=1,
                v_walk_mps=1.40,
                radius_m=DEFAULT_PED_RADIUS_M,
                curb_approach_s=0.0,
                curb_wait_s=0.5,
            )
        ],
        duration_s=5.0,
    )
    sim = TrafficSimulator(net, dem, signal_mode="external", pedestrian_cohort=ped, ped_mode="signalized_walk")
    j0 = net.junctions["J_0_0"]
    eb_straight = "W_0_to_J_0_0_0->J_0_0_to_E_0_0"
    assert eb_straight in j0.movement_ids

    # Phase A (0..8 s): All E-approach movements RED, ONLY straight-through exit W->E is GREEN -> MUST BLOCK WALK!
    sig_exit_green = {mid: ("G" if mid == eb_straight else "r") for mid in j0.movement_ids}
    for _ in range(80):  # 8.0 s
        sim.step({}, external_signals={"J_0_0": sig_exit_green})
        p_st = sim.get_pedestrian_v2x_states().get("ped_ext_0")
        assert p_st is not None, "M6-2 regression: pedestrian crossed into green straight-through exit traffic!"
        assert p_st.state == "waiting_curb" and p_st.u_along_crosswalk == 0.0

    # Phase B (8..20 s): W->E turns RED, N/S straight movements GREEN -> non-conflicting WALK MUST release pedestrian!
    sig_ns_green = {
        mid: ("G" if mid.startswith(("N_0_to_J_0_0", "S_0_to_J_0_0")) else "r")
        for mid in j0.movement_ids
    }
    for _ in range(120):
        if sim.is_done:
            break
        sim.step({}, external_signals={"J_0_0": sig_ns_green})

    m = sim.episode_metrics()
    assert m["ped_completion_rate"] == 1.0
    assert m["ped_mean_wait_s"] >= 7.9, f"Expected ped to wait full 8s green exit phase, got {m['ped_mean_wait_s']:.2f}s"

