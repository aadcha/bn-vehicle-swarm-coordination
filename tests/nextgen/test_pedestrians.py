"""Verification suite for crosswalk pedestrians: OBB-circle collisions, causality, and DBN coupling."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nextgen.data import ALL_TOPOLOGIES
from nextgen.dbn import (
    EDGE_TYPE_PEDESTRIAN,
    N_ACTION,
    N_TIME_BINS,
    NODE_TYPE_PEDESTRIAN,
    NeuralDBNUpdater,
    extract_candidate_graph,
)
from nextgen.dbn.cpd import (
    AblationMode,
    DBNBeliefCache,
    IntersectionDBNPosteriors,
    IntersectionDBNState,
    infer_dbn_posteriors,
)
from nextgen.dbn.graph import CandidateGraph, orient_candidate_graph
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
from nextgen.policy import DBNWeavingPolicy, EmergentDBNCoordinator, resolve_artifact_path
import nextgen.policy.coordinator as coordinator_mod

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_models() -> tuple[NeuralDBNUpdater, DBNWeavingPolicy]:
    torch.set_num_threads(4)
    torch.manual_seed(17)
    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()
    return dbn, pol


class _CalibratedPedStubDBN:
    """Minimal calibrated DBN stub for exit-crosswalk MEU safety checks."""

    def forward_junction(
        self,
        cand: CandidateGraph,
        cache: DBNBeliefCache,
        *,
        timestamp: float = 0.0,
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        update_cache: bool = True,
        verify_dag: bool = False,
    ) -> tuple[IntersectionDBNState, IntersectionDBNPosteriors]:
        n = cand.num_nodes
        raw_pi = torch.as_tensor(cand.priority_anchor, dtype=torch.float32)
        graph, eff_fin, eff_inf = orient_candidate_graph(cand, raw_pi, verify_dag=verify_dag)
        e = graph.num_edges
        obs_a = torch.full((n, N_ACTION), 0.01, dtype=torch.float32)
        obs_t = torch.full((n, N_TIME_BINS), 0.005, dtype=torch.float32)
        if n > 0:
            obs_a[:, 0] = 0.97
            obs_t[:, 2] = 0.97
        edge_probs = torch.full((e,), 0.95, dtype=torch.float32)
        for ei in range(e):
            if int(graph.edge_types[ei]) == EDGE_TYPE_PEDESTRIAN:
                ped_is_crossing = float(cand.node_feats[int(graph.src[ei]), 20]) > 0.5
                if (not ped_is_crossing) and float(graph.d_enter_dst[ei]) <= 0.5:
                    edge_probs[ei] = 0.0
        state = IntersectionDBNState(
            junction_id=cand.junction_id,
            timestamp=float(timestamp),
            graph=graph,
            priority=eff_inf,
            priority_finite=eff_fin,
            priority_residual=torch.zeros((n,), dtype=torch.float32),
            edge_probs=edge_probs,
            prev_edge_probs=edge_probs.clone(),
            temporal_A_cpd=torch.eye(N_ACTION, dtype=torch.float32)
            .unsqueeze(0)
            .expand(n, -1, -1)
            .clone(),
            temporal_T_cpd=torch.eye(N_TIME_BINS, dtype=torch.float32)
            .unsqueeze(0)
            .expand(n, -1, -1)
            .clone(),
            obs_A_lik=obs_a,
            obs_T_lik=obs_t,
            pair_A_cpd=torch.full((e, N_ACTION, N_ACTION), 1.0 / N_ACTION, dtype=torch.float32),
            pair_T_shift_cpd=torch.full(
                (e, N_TIME_BINS, N_TIME_BINS), 1.0 / N_TIME_BINS, dtype=torch.float32
            ),
            leak_yield=torch.full((n,), 0.02, dtype=torch.float32),
        )
        return state, infer_dbn_posteriors(
            state, obs_a.clone(), obs_t.clone(), ablation=ablation, ablation_seed=ablation_seed
        )


def test_pedestrians_modules_have_zero_legacy_swarm_imports() -> None:
    env_dir = REPO_ROOT / "nextgen" / "env"
    for fname in ("crosswalk.py", "ped_demand.py", "pedestrians.py"):
        fpath = env_dir / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("swarm"), (
                        f"{fname} imports legacy {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("swarm"), f"{fname} imports from legacy {mod}"


def test_no_runtime_pedestrian_calibration_overwrites_or_curb_deletion() -> None:
    """Runtime pedestrian CPD overwrites are absent and waiting_curb peds emit real DBN edges."""
    assert not hasattr(coordinator_mod, "_calibrate_pedestrian_dbn_state")
    assert not hasattr(coordinator_mod, "build_pedestrian_time_belief")

    net = build_grid_network(1, 1, fringe_length=90.0, name="curb_edge_1x1")
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    eb_edges = tuple(net.lanes[lid].edge_id for lid in eb_route)
    dem = make_custom_demand(
        net,
        [VehicleSpec("v_eb", 0.0, eb_route[0], eb_route[1], eb_route, eb_edges, v_max_mps=13.89)],
        duration_s=10.0,
    )
    ped = make_custom_pedestrian_demand(
        net,
        [
            PedestrianSpec(
                ped_id="ped_wait_0",
                t_arrive=0.0,
                junction_id="J_0_0",
                crosswalk_id="J_0_0_cw_W",
                direction=1,
                v_walk_mps=1.40,
                radius_m=DEFAULT_PED_RADIUS_M,
                curb_approach_s=0.0,
                curb_wait_s=4.0,
            )
        ],
        duration_s=10.0,
    )
    sim = TrafficSimulator(
        net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
    )
    sim.step({})
    v2v = sim.get_v2v_states()
    p2x = sim.get_pedestrian_v2x_states()
    assert "ped_wait_0" in p2x and p2x["ped_wait_0"].state == "waiting_curb"

    cand = extract_candidate_graph("J_0_0", list(v2v.values()), net, pedestrians=list(p2x.values()))
    assert NODE_TYPE_PEDESTRIAN in cand.node_types
    assert EDGE_TYPE_PEDESTRIAN in cand.pair_edge_type
    ped_i = cand.node_ids.index("ped_wait_0")
    assert float(cand.node_feats[ped_i, 20]) == 0.0  # is_crossing
    assert float(cand.node_feats[ped_i, 21]) == 1.0  # is_waiting_curb
    assert float(cand.node_feats[ped_i, 22]) > 0.0   # est_time_to_step_off
    assert bool(np.isfinite(cand.node_feats).all())
    assert bool(np.isfinite(cand.edge_feats_uv).all())


def test_obb_circle_signed_distance_analytical_and_vectorized_parity() -> None:
    """Analytically verify zero-shrinkage R_ped=0.35 m OBB-circle SDF and vectorized parity."""
    L, W, R = 4.5, 1.85, DEFAULT_PED_RADIUS_M
    assert abs(R - 0.35) < 1e-12

    assert abs(obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.5 * L + R, 0.0, R)) < 1e-12
    assert (
        abs(obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.5 * L + R + 0.001, 0.0, R) - 0.001)
        < 1e-12
    )
    assert (
        abs(
            obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.0, -(0.5 * W + R - 0.01), R)
            - (-0.01)
        )
        < 1e-12
    )

    d_diag = (R + 0.25) / math.sqrt(2.0)
    assert (
        abs(
            obb_circle_signed_distance(0.0, 0.0, 0.0, L, W, 0.5 * L + d_diag, 0.5 * W + d_diag, R)
            - 0.25
        )
        < 1e-9
    )
    assert (
        abs(obb_circle_signed_distance(10.0, -5.0, 0.7, L, W, 10.0, -5.0, R) - (-(0.5 * W + R)))
        < 1e-9
    )
    assert (
        abs(
            obb_circle_signed_distance(2.0, 3.0, math.pi * 0.5, L, W, 2.0, 3.0 + 0.5 * L + R + 0.12, R)
            - 0.12
        )
        < 1e-9
    )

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
def test_substep_phase_shifted_veh_ped_zero_tunneling(mode: str) -> None:
    """Across 20 sub-step phases: 20/20 car-ped hits caught and 0/20 false positives."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=13.89, fringe_length=90.0, name="ped_tbone")
    v_car = 13.89
    v_ped = 1.40
    L, W, R = 4.5, 1.85, DEFAULT_PED_RADIUS_M
    dt_ctrl = 0.10

    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    eb_edges = tuple(net.lanes[lid].edge_id for lid in eb_route)
    x_cw = 82.5
    u_eb = 5.75
    dt_veh_to_cw = x_cw / v_car
    dt_ped_to_eb = u_eb / v_ped

    if mode == "dead_center":
        delta_t_ped = dt_veh_to_cw - dt_ped_to_eb
        expect_collision = True
    else:
        overlap_m = {"grazing_5cm": 0.05, "grazing_1cm": 0.01, "near_miss_5cm": -0.05}[mode]
        u_at_rear = u_eb - (0.5 * W + R) + overlap_m
        t_rear = dt_veh_to_cw + (0.5 * L) / v_car
        delta_t_ped = t_rear - (u_at_rear / v_ped)
        expect_collision = overlap_m > 0.0

    caught = 0
    for phase_k in range(20):
        t_v0 = round((phase_k / 20.0) * dt_ctrl, 6)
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
        assert caught == 20, f"Tunneling on mode={mode}: caught {caught}/20"
    else:
        assert caught == 0, f"False positive on mode={mode}: flagged {caught}/20"


def test_crosswalk_movement_conflict_precomputation_approach_and_exit() -> None:
    """Every movement on a 4-way grid intersects 1 approach crosswalk and 1 exit crosswalk."""
    net = build_grid_network(1, 1, lane_width=3.5, name="cw_geom_1x1")
    table = build_crosswalk_conflict_table(net)

    j0 = net.junctions["J_0_0"]
    assert len(table.crosswalks) == 4
    for mid in j0.movement_ids:
        confs = table.conflicts_for_movement(mid)
        assert len(confs) == 2
        approach_cs = [c for c in confs if not c.is_exit_crosswalk]
        exit_cs = [c for c in confs if c.is_exit_crosswalk]
        assert len(approach_cs) == 1 and len(exit_cs) == 1

        mov = net.movements[mid]
        c_app, c_ext = approach_cs[0], exit_cs[0]
        assert c_app.s_enter_veh < 0.0 < c_app.s_exit_veh
        assert c_ext.s_enter_veh < mov.length_m < c_ext.s_exit_veh
        assert 0.0 <= c_app.u_enter_ped < c_app.u_exit_ped <= c_app.crosswalk_len
        assert 0.0 <= c_ext.u_enter_ped < c_ext.u_exit_ped <= c_ext.crosswalk_len


def test_backward_compatibility_without_pedestrians_bit_for_bit() -> None:
    """pedestrian_cohort=None preserves exact metrics, schema, and trace_sha256."""
    dbn, pol = _make_models()
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()
    dem = generate_random_demand(net, seed=2000, duration_s=15.0, arrival_rate_veh_per_s=0.55)

    sim_default = TrafficSimulator(net, dem, signal_mode="none", record_trace=True)
    sim_none = TrafficSimulator(
        net, dem, signal_mode="none", record_trace=True, pedestrian_cohort=None
    )

    assert sim_default.get_pedestrian_v2x_states() == {}
    assert sim_none.get_pedestrian_v2x_states() == {}

    coord_a = EmergentDBNCoordinator(dbn, pol, mode="pure", ablation="none")
    coord_b = EmergentDBNCoordinator(dbn, pol, mode="pure", ablation="none")
    coord_a.reset(net)
    coord_b.reset(net)

    m_a = sim_default.run(coord_a, max_time_s=30.0)
    m_b = sim_none.run(coord_b, max_time_s=30.0)
    assert m_a == m_b
    assert not any(k.startswith("ped_") for k in m_a)

    tr_a = sim_default.export_trace()
    tr_b = sim_none.export_trace()
    assert tr_a["trace_sha256"] == tr_b["trace_sha256"]
    assert tr_a["frames_sha256"] == tr_b["frames_sha256"]
    assert "ped_collisions" not in tr_a
    assert all("pedestrians" not in fr for fr in tr_a["frames"])


def test_pedestrian_cohort_parity_and_signalized_vs_lightless() -> None:
    """Verify SHA-256 parity, realistic speeds, and signalized vs lightless wait reduction."""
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

    dem_empty = generate_random_demand(net, seed=2000, duration_s=65.0, arrival_rate_veh_per_s=0.0)
    sim_sig = TrafficSimulator(
        net, dem_empty, signal_mode="fixed", pedestrian_cohort=ped_a, ped_mode="signalized_walk"
    )
    m_sig = sim_sig.run(lambda s: {}, max_time_s=240.0)
    assert m_sig["ped_completion_rate"] == 1.0
    assert m_sig["ped_mean_wait_s"] > 5.0
    assert m_sig["ped_p95_wait_s"] > 20.0

    class _CruisePol(DBNWeavingPolicy):
        def sample_action(self, batch, *, deterministic: bool = True):
            b = int(batch.ego_feats.shape[0])
            return torch.full((b,), 0.4), torch.zeros((b,)), torch.zeros((b,)), torch.zeros((b,))

    dem_veh = generate_random_demand(net, seed=2000, duration_s=30.0, arrival_rate_veh_per_s=0.45)
    sim_light = TrafficSimulator(
        net, dem_veh, signal_mode="none", pedestrian_cohort=ped_a, ped_mode="lightless_curb_assertive"
    )
    coord = EmergentDBNCoordinator(
        _CalibratedPedStubDBN(), _CruisePol(), mode="meu", ablation="none"  # type: ignore[arg-type]
    )
    coord.reset(net)
    m_light = sim_light.run(coord, max_time_s=150.0)

    assert m_light["ped_cohort_sha256"] == m_sig["ped_cohort_sha256"]
    assert m_light["ped_completion_rate"] == 1.0
    assert not m_light["nan_detected"]
    assert m_light["ped_mean_wait_s"] < 0.25 * m_sig["ped_mean_wait_s"]


def test_exit_crosswalk_upstream_anticipation_no_junction_trapping() -> None:
    """Left-turning vehicle sees exit crosswalk ped upstream via DBN root (+inf) and yields."""
    _, pol = _make_models()
    net = build_grid_network(1, 1, fringe_length=100.0, speed_limit=12.5, name="exit_cw_1x1")
    left_route = ("W_0_to_J_0_0_0", "J_0_0_to_N_0_0")
    left_edges = tuple(net.lanes[lid].edge_id for lid in left_route)

    dem = make_custom_demand(
        net,
        [VehicleSpec("turn_0", 0.0, left_route[0], left_route[1], left_route, left_edges, v_max_mps=12.5)],
        duration_s=15.0,
    )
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

    sim = TrafficSimulator(
        net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
    )
    coord = EmergentDBNCoordinator(
        _CalibratedPedStubDBN(), pol, mode="meu", ablation="none"  # type: ignore[arg-type]
    )
    coord.reset(net)

    saw_ped_root_edge_upstream = False
    while not sim.is_done and sim.t < 40.0:
        v2v = sim.get_v2v_states()
        p2x = sim.get_pedestrian_v2x_states()
        st_v = v2v.get("turn_0")
        if st_v is not None and p2x and st_v.dist_to_junction > 10.0 and not saw_ped_root_edge_upstream:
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
            coord.reset(net)
        sim.step(coord.act(sim))

    m = sim.episode_metrics()
    assert saw_ped_root_edge_upstream
    assert m["ped_collision_pairs"] == 0
    assert m["min_ped_clearance_m"] > 0.20
    assert m["completion_rate"] == 1.0
    assert m["ped_completion_rate"] == 1.0


def test_causal_dbn_ablation_empty_edges_causes_ped_and_veh_collisions() -> None:
    """Ablating empty_edges sets PEDESTRIAN omega=0 and causes real veh-ped and veh-veh hits."""
    dbn, pol = _make_models()
    net = ALL_TOPOLOGIES["val_grid2x3_115"].build_network()
    dem = generate_random_demand(net, seed=2000, duration_s=50.0, arrival_rate_veh_per_s=0.65)
    ped = generate_pedestrian_demand(net, seed=2000, duration_s=50.0, arrival_rate_per_junction_s=0.18)

    sim_chk = TrafficSimulator(
        net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
    )
    coord_chk = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_chk.reset(net)
    checked_ped_edges = 0
    for _ in range(150):
        v2v = sim_chk.get_v2v_states()
        p2x = sim_chk.get_pedestrian_v2x_states()
        if v2v and p2x:
            bundle = coord_chk.infer_contexts(net, v2v, float(sim_chk.t), pedestrian_v2x_states=p2x)
            for ctx in bundle.contexts.values():
                for pm in ctx.parents:
                    if pm.edge_type == EDGE_TYPE_PEDESTRIAN:
                        assert pm.omega == 0.0
                        checked_ped_edges += 1
        sim_chk.step({})
        if checked_ped_edges >= 10:
            break
    assert checked_ped_edges >= 10

    sim_empty = TrafficSimulator(
        net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
    )
    coord_empty = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_empty.reset(net)
    m_empty = sim_empty.run(coord_empty, max_time_s=120.0)

    assert m_empty["ped_collision_pairs"] > 0
    assert m_empty["collision_pairs"] > 0
    assert m_empty["min_ped_clearance_m"] <= 0.0


@pytest.mark.parametrize("mode", ["pure", "meu"])
def test_prefix_causality_future_pedestrians_bit_for_bit(mode: str) -> None:
    """Mutating all pedestrian arrivals at t > T produces bit-for-bit zero diff for t <= T."""
    dbn, pol = _make_models()
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()
    t_cut = 12.0

    dem = generate_random_demand(net, seed=2000, duration_s=25.0, arrival_rate_veh_per_s=0.65)
    ped_base = generate_pedestrian_demand(net, seed=2000, duration_s=25.0, arrival_rate_per_junction_s=0.18)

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
        sim = TrafficSimulator(
            net, dem, signal_mode="none", pedestrian_cohort=ped_cohort, ped_mode="lightless_curb_assertive"
        )
        coord = EmergentDBNCoordinator(dbn, pol, mode=mode, ablation="none")  # type: ignore[arg-type]
        coord.reset(net)
        log = []
        for _ in range(200):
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
                assert abs(cmds_a[vid] - cmds_b[vid]) == 0.0
                assert abs(v2v_a[vid].x - v2v_b[vid].x) == 0.0
                assert abs(v2v_a[vid].v - v2v_b[vid].v) == 0.0
            for pid in p2x_a:
                checked_peds += 1
                assert p2x_a[pid] == p2x_b[pid]
    assert checked_actions > 100 and checked_peds > 20

    assert any(
        set(log_a[k][3].keys()) != set(log_b[k][3].keys())
        for k in range(int(t_cut * 10) + 5, len(log_a))
    )


def test_trace_export_pedestrians_blender_schema_and_sha256() -> None:
    """export_trace records Blender-compatible ped frames and binds ped_collisions into trace_sha256."""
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
    for req_key in (
        "id",
        "x",
        "y",
        "yaw",
        "v",
        "L",
        "W",
        "radius_m",
        "state",
        "crosswalk_id",
        "junction_id",
        "u_along_crosswalk",
        "is_jaywalking",
    ):
        assert req_key in sample_p

    sim.ped_collision_events.append(
        PedestrianCollisionEvent(
            1.01, "veh_00000", "ped_00000", -0.05, 90.0, 90.0, "J_0_0_cw_W", "J_0_0", "crossing"
        )
    )
    sim.ped_colliding_pairs.add(("veh_00000", "ped_00000"))
    tr2 = sim.export_trace()
    assert tr2["frames_sha256"] == tr1["frames_sha256"]
    assert tr2["trace_sha256"] != tr1["trace_sha256"]


def test_zero_shot_real_crosswalk_smoke_grid3x3_and_berlin() -> None:
    """Smoke check demand generation, conflict tables, and stepping on grid3x3 and Berlin SUMO."""
    net3 = build_grid_network(3, 3, name="smoke_grid3x3")
    tab3 = build_crosswalk_conflict_table(net3)
    assert len(tab3.crosswalks) == 36
    assert len(tab3.by_pair) == 216
    ped3 = generate_pedestrian_demand(net3, seed=7001, duration_s=30.0, arrival_rate_per_junction_s=0.12)
    assert ped3.verify_integrity() and len(ped3.pedestrians) >= 15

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
        net_b, dem_b, signal_mode="none", pedestrian_cohort=ped_b, ped_mode="lightless_curb_assertive"
    )
    for _ in range(50):
        sim_b.step({})
    p2x_b = sim_b.get_pedestrian_v2x_states()
    assert len(p2x_b) > 0
    for st_p in p2x_b.values():
        assert math.isfinite(st_p.x) and math.isfinite(st_p.y) and math.isfinite(st_p.yaw)
        assert st_p.state in ("approaching_curb", "waiting_curb", "crossing")


def test_stopped_car_outside_crosswalk_does_not_deadlock_curb_pedestrian() -> None:
    """A vehicle stopped politely 0.28 m outside a crosswalk must not hold curb pedestrians."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=12.5, fringe_length=90.0, name="curb_yield")
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    eb_edges = tuple(net.lanes[lid].edge_id for lid in eb_route)
    cw_tab = build_crosswalk_conflict_table(net)
    cc_app = cw_tab.conflict_between(f"{eb_route[0]}->{eb_route[1]}", "J_0_0_cw_W")
    assert cc_app is not None

    s_stop_target = 90.0 + cc_app.s_enter_veh - 0.28
    dem = make_custom_demand(
        net,
        [VehicleSpec("parked_0", 0.0, eb_route[0], eb_route[1], eb_route, eb_edges, v_max_mps=12.5)],
        duration_s=15.0,
    )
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
    assert m["ped_mean_wait_s"] <= 0.65


def test_external_signal_blocks_walk_on_straight_through_exit_green() -> None:
    """Under signal_mode='external' + signalized_walk, straight-through exit green blocks WALK."""
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=13.89, name="ext_sig")
    dem = generate_random_demand(net, seed=1, duration_s=5.0, arrival_rate_veh_per_s=0.0)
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
    sim = TrafficSimulator(
        net, dem, signal_mode="external", pedestrian_cohort=ped, ped_mode="signalized_walk"
    )
    j0 = net.junctions["J_0_0"]
    eb_straight = "W_0_to_J_0_0_0->J_0_0_to_E_0_0"
    assert eb_straight in j0.movement_ids

    sig_exit_green = {mid: ("G" if mid == eb_straight else "r") for mid in j0.movement_ids}
    for _ in range(80):
        sim.step({}, external_signals={"J_0_0": sig_exit_green})
        p_st = sim.get_pedestrian_v2x_states().get("ped_ext_0")
        assert p_st is not None
        assert p_st.state == "waiting_curb" and p_st.u_along_crosswalk == 0.0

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
    assert m["ped_mean_wait_s"] >= 7.9
