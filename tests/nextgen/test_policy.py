"""Comprehensive verification & honesty-audit tests for v2.2 Policy & Pure MEU (I-D1, I-D2, I-P3, I-R2)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nextgen.data import (
    ALL_TOPOLOGIES,
    ZERO_SHOT_TEST_NAMES,
    file_sha256,
)
from nextgen.dbn import (
    CONFLICT_SUBTYPE_DIVERGING,
    CONFLICT_SUBTYPE_MERGING,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    N_ACTION,
    N_TIME_BINS,
    NeuralDBNUpdater,
    PedestrianV2VState,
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
    ApproachLane,
    Junction,
    Movement,
    PolylinePath,
    RoadNetwork,
    TrafficSimulator,
    VehicleSpec,
    build_grid_network,
    cubic_bezier_polyline,
    generate_pedestrian_demand,
    generate_random_demand,
    make_custom_demand,
)
from nextgen.policy import (
    DBNWeavingPolicy,
    EGO_FEAT_DIM,
    EmergentDBNCoordinator,
    MEUConfig,
    PARENT_FEAT_DIM,
    POLICY_SCHEMA_VERSION,
    ParentBeliefMessage,
    VehicleDBNContext,
    build_ego_feature_vector,
    build_parent_feature_vector,
    resolve_artifact_path,
    select_meu_action,
)
from nextgen.train.train_policy import load_trained_policy, make_split_episode

LEGACY_POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_stage4.pt"
LEGACY_POL_META_REL = "outputs/nextgen/models/weaving_policy_stage4_meta.json"


# =============================================================================
# Helper: Calibrated Synthetic DBN Stub (for Pure-MEU Ablation Verification)
# =============================================================================


class _CalibratedOracleBeliefDBN:
    """Minimal deterministic DBN stub emitting peaked true beliefs (`none`) vs destroyed CPDs (`uniform_cpd`)."""

    def __init__(self, *, omega_active: float = 0.95) -> None:
        self.omega_active = float(omega_active)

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

        eye_a = torch.eye(N_ACTION, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone()
        eye_t = torch.eye(N_TIME_BINS, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone()

        # Peaked belief on CRUISE (action 0) and on-time bin 2 (delta_t = 0.0 s in [-0.25, +0.30])
        obs_a = torch.full((n, N_ACTION), 0.01, dtype=torch.float32)
        if n > 0:
            obs_a[:, 0] = 0.97
        obs_t = torch.full((n, N_TIME_BINS), 0.005, dtype=torch.float32)
        if n > 0:
            obs_t[:, 2] = 0.97

        prev_b_a = obs_a.clone()
        prev_b_t = obs_t.clone()
        edge_probs = torch.full((e,), self.omega_active, dtype=torch.float32)
        pair_a = torch.full((e, N_ACTION, N_ACTION), 1.0 / N_ACTION, dtype=torch.float32)
        pair_t = torch.full((e, N_TIME_BINS, N_TIME_BINS), 1.0 / N_TIME_BINS, dtype=torch.float32)

        state = IntersectionDBNState(
            junction_id=cand.junction_id,
            timestamp=float(timestamp),
            graph=graph,
            priority=eff_inf,
            priority_finite=eff_fin,
            priority_residual=torch.zeros((n,), dtype=torch.float32),
            edge_probs=edge_probs,
            prev_edge_probs=edge_probs.clone(),
            temporal_A_cpd=eye_a,
            temporal_T_cpd=eye_t,
            obs_A_lik=obs_a,
            obs_T_lik=obs_t,
            pair_A_cpd=pair_a,
            pair_T_shift_cpd=pair_t,
            leak_yield=torch.full((n,), 0.02, dtype=torch.float32),
        )
        post = infer_dbn_posteriors(state, prev_b_a, prev_b_t, ablation=ablation, ablation_seed=ablation_seed)
        return state, post


# =============================================================================
# 1. I-D1: Bit-for-Bit Prefix Causality of Full Coordinator (pure & meu)
# =============================================================================


@pytest.mark.parametrize("mode", ["pure", "meu"])
def test_coordinator_prefix_causality_bit_for_bit(mode: str) -> None:
    """I-D1: Wildly mutating all observations at t > 20 must cause 0.0 diff for all t <= 20."""
    torch.set_num_threads(4)
    torch.manual_seed(11)

    net = build_grid_network(1, 1, fringe_length=110.0, name="policy_causality_1x1")
    dem = generate_random_demand(net, seed=1012, duration_s=18.0, arrival_rate_veh_per_s=0.65)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    seq_orig: list[tuple[float, dict]] = []
    for _ in range(40):
        seq_orig.append((float(sim.t), sim.get_v2v_states()))
        sim.step({})

    seq_mut: list[tuple[float, dict]] = []
    for t_idx, (t_val, vmap) in enumerate(seq_orig):
        if t_idx <= 20:
            seq_mut.append((t_val, dict(vmap)))
        else:
            wild = {}
            for k, (vid, st) in enumerate(sorted(vmap.items())):
                wild[vid] = replace(
                    st,
                    x=st.x + 14.0 * ((-1) ** k),
                    y=st.y - 16.0 * ((-1) ** k),
                    yaw=st.yaw + 1.5,
                    v=max(0.2, 13.0 - st.v),
                    a=-4.5 if k % 2 == 0 else 2.5,
                    dist_to_junction=max(-4.0, st.dist_to_junction * 0.4 + 6.0)
                    if math.isfinite(st.dist_to_junction)
                    else st.dist_to_junction,
                    free_eta=0.5 + 2.5 * (k % 3) if math.isfinite(st.free_eta) else st.free_eta,
                )
            seq_mut.append((t_val, wild))

    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()

    def _run(seq: list[tuple[float, dict]]) -> list[dict[str, float]]:
        coord = EmergentDBNCoordinator(dbn, pol, mode=mode, deterministic=True)  # type: ignore[arg-type]
        coord.reset(net)
        return [coord.act_from_states(net, vmap, t_val) for t_val, vmap in seq]

    out_a = _run(seq_orig)
    out_b = _run(seq_mut)

    checked = 0
    for t_idx in range(21):
        ca, cb = out_a[t_idx], out_b[t_idx]
        assert set(ca.keys()) == set(cb.keys())
        for vid in ca:
            checked += 1
            diff = abs(ca[vid] - cb[vid])
            assert diff == 0.0, f"I-D1 prefix causality violation ({mode}) at t={t_idx} {vid}: diff={diff}"
    assert checked > 0

    any_future_diff = any(
        abs(out_a[t_idx][vid] - out_b[t_idx][vid]) > 1e-4
        for t_idx in range(21, 40)
        for vid in out_a[t_idx]
        if vid in out_b[t_idx]
    )
    assert any_future_diff, f"Expected future mutation at t > 20 to alter actions in mode={mode}."


# =============================================================================
# 2. Structural Causal Coupling: Zero Bypass, Disjoint Actor/Critic & Edge Pooling
# =============================================================================


def test_policy_zero_bypass_disjoint_actor_critic_edge_pooling_and_budget() -> None:
    """Verify v2.2 policy param budget [80K, 130K], 0 shared Actor/Critic weights, edge-type pooling, & 0 bypass."""
    torch.set_num_threads(4)
    torch.manual_seed(3)

    assert EGO_FEAT_DIM == 30
    assert PARENT_FEAT_DIM == 34

    pol = DBNWeavingPolicy()
    pol.eval()
    assert 80_000 <= pol.num_parameters <= 130_000, f"Policy params {pol.num_parameters} outside [80K, 130K]."

    # 1. Zero shared weights AND zero cross-gradient leakage between Actor and Critic trunks
    actor_ids = {id(p) for p in pol.actor_branch.parameters()}
    critic_ids = {id(p) for p in pol.critic_branch.parameters()}
    assert len(actor_ids & critic_ids) == 0

    ego = torch.randn((3, EGO_FEAT_DIM), dtype=torch.float32)
    p_a = torch.randn((5, PARENT_FEAT_DIM), dtype=torch.float32)
    # Set valid edge-type one-hots on columns 20:23
    p_a[:, 20:23] = 0.0
    p_a[0, 20] = 1.0  # CONFLICT
    p_a[1, 21] = 1.0  # FOLLOW
    p_a[2, 22] = 1.0  # PEDESTRIAN
    p_a[3, 20] = 1.0  # CONFLICT
    p_a[4, 21] = 1.0  # FOLLOW
    dst = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    omegas = torch.tensor([0.92, 0.35, 0.88, 0.61, 0.14], dtype=torch.float32)

    pol.zero_grad()
    _, _, val = pol(ego, p_a, omegas, dst)
    (val ** 2).mean().backward()
    for p in pol.actor_branch.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in pol.critic_branch.parameters())

    pol.zero_grad()
    mu_g, _, _ = pol(ego, p_a, omegas, dst)
    (mu_g ** 2).mean().backward()
    for p in pol.critic_branch.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in pol.actor_branch.parameters())

    # 2. Exact bit-for-bit invariance to arbitrary parent features when omega == 0 (empty_edges)
    p_b = torch.randn((5, PARENT_FEAT_DIM), dtype=torch.float32) * 100.0
    zeros_w = torch.zeros((5,), dtype=torch.float32)
    with torch.no_grad():
        mu_0a, _, v_0a = pol(ego, p_a, zeros_w, dst)
        mu_0b, _, v_0b = pol(ego, p_b, zeros_w, dst)
        mu_empty, _, v_empty = pol(
            ego,
            torch.zeros((0, PARENT_FEAT_DIM)),
            torch.zeros((0,)),
            torch.zeros((0,), dtype=torch.long),
        )

    assert float((mu_0a - mu_0b).abs().max().item()) == 0.0
    assert float((v_0a - v_0b).abs().max().item()) == 0.0
    assert float((mu_0a - mu_empty).abs().max().item()) == 0.0
    assert float((v_0a - v_empty).abs().max().item()) == 0.0

    # 3. Strict permutation invariance across parent ordering
    perm = torch.tensor([4, 1, 3, 0, 2], dtype=torch.long)
    with torch.no_grad():
        mu_1, _, v_1 = pol(ego, p_a, omegas, dst)
        mu_2, _, v_2 = pol(ego, p_a[perm], omegas[perm], dst[perm])
    assert float((mu_1 - mu_2).abs().max().item()) < 1e-5
    assert float((v_1 - v_2).abs().max().item()) < 1e-5

    # 4. Edge-type-separated pooling produces distinct outputs for CONFLICT vs FOLLOW vs PEDESTRIAN
    ego1 = ego[:1]
    base_p = torch.randn((1, PARENT_FEAT_DIM), dtype=torch.float32)
    base_p[:, 20:23] = 0.0
    w1 = torch.tensor([0.9], dtype=torch.float32)
    d1 = torch.tensor([0], dtype=torch.long)
    outs = []
    with torch.no_grad():
        for col in (20, 21, 22):
            p_type = base_p.clone()
            p_type[:, col] = 1.0
            mu_t, _, _ = pol(ego1, p_type, w1, d1)
            outs.append(float(mu_t.item()))
    assert abs(outs[0] - outs[1]) > 1e-5
    assert abs(outs[0] - outs[2]) > 1e-5
    assert abs(outs[1] - outs[2]) > 1e-5


def test_v22_ego_and_parent_features_route_curve_lookahead_and_geometry() -> None:
    """Verify enriched ego_feat (45m actual-route curve lookahead + abs kinematics) & parent_feat geometry."""
    # Construct curved Berlin-style approach lane with tight bend ~25 m ahead + straight exit
    pts_curve = (
        [(float(x), 0.0) for x in range(0, 22)]
        + list(cubic_bezier_polyline((22.0, 0.0), (1.0, 0.0), (30.0, 8.0), (0.0, 1.0), n_samples=25))[1:]
        + [(30.0, 16.0)]
    )
    in_lane = ApproachLane(
        "l_curv", "e_curv", "A", "J", 0, 3.5, 13.89, PolylinePath.from_points(pts_curve, resample_ds=0.25), is_entry=True
    )
    out_lane = ApproachLane(
        "l_out", "e_out", "J", "B", 0, 3.5, 13.89, PolylinePath.from_points([(30.0, 22.0), (30.0, 60.0)], resample_ds=0.5), is_exit=True
    )
    mov = Movement(
        "l_curv->l_out",
        "J",
        "l_curv",
        "l_out",
        "e_curv",
        "e_out",
        "S",
        13.89,
        PolylinePath.from_points([(30.0, 16.0), (30.0, 22.0)], resample_ds=0.25),
    )
    net = RoadNetwork(
        name="curved_lane_lookahead",
        junctions={
            "J": Junction("J", (30.0, 19.0), 3.0, ("l_curv",), ("l_out",), ("l_curv->l_out",), (), is_intersection=True),
            "A": Junction("A", (0.0, 0.0), 0.0, (), ("l_curv",), (), (), is_intersection=False),
            "B": Junction("B", (30.0, 60.0), 0.0, ("l_out",), (), (), (), is_intersection=False),
        },
        lanes={"l_curv": in_lane, "l_out": out_lane},
        movements={"l_curv->l_out": mov},
        entry_lane_ids=("l_curv",),
        exit_lane_ids=("l_out",),
    )
    spec = VehicleSpec("v0", 0.0, "l_curv", "l_out", ("l_curv", "l_out"), ("e_curv", "e_out"), v_max_mps=13.89)
    sim = TrafficSimulator(net, make_custom_demand(net, [spec]), signal_mode="none")
    st = sim.get_v2v_states()["v0"]

    b_a = np.full((N_ACTION,), 0.25, dtype=np.float32)
    b_t = np.full((N_TIME_BINS,), 1.0 / N_TIME_BINS, dtype=np.float32)
    ef = build_ego_feature_vector(st, mov, b_a, b_t, 0.1, network=net)
    assert ef.shape == (EGO_FEAT_DIM,)
    assert bool(np.isfinite(ef).all())
    # v_cap_ahead / v_max (index 23) MUST detect the tight curve 25 m ahead on the current lane!
    assert float(ef[23]) < 0.75, f"Expected curve lookahead to detect sharp curve ahead; got ef[23]={ef[23]:.3f}"
    # dist_sharp / 45 (index 24) should lie in (0.2, 0.95)
    assert 0.2 < float(ef[24]) < 0.95
    # Absolute kinematics (indices 26..29): v/15, v_max/15, |a_min|/6, d_stop/30
    assert abs(float(ef[27]) - st.v_max / 15.0) < 1e-5
    assert abs(float(ef[28]) - abs(st.a_min) / 6.0) < 1e-5
    assert float(ef[29]) > 0.3

    # Enriched parent_feat geometry on CONFLICT (merging/diverging) & FOLLOW
    pf_conf = build_parent_feature_vector(
        omega=0.9, b_A_j=b_a, b_T_j=b_t, p_overlap=0.8,
        tau_in_j=1.2, tau_out_j=2.2, tau_in_i=1.4, tau_out_i=2.3,
        edge_type=EDGE_TYPE_CONFLICT, conflict_subtype=CONFLICT_SUBTYPE_DIVERGING,
        d_enter_i=15.0, d_exit_i=24.0, d_stop_ego=10.0, v_j_exit=9.0,
    )
    assert pf_conf.shape == (PARENT_FEAT_DIM,)
    assert abs(float(pf_conf[26]) - 15.0 / 30.0) < 1e-5
    assert abs(float(pf_conf[27]) - 1.0 / (1.0 + 15.0 / 5.0)) < 1e-5
    assert abs(float(pf_conf[28]) - 24.0 / 30.0) < 1e-5
    assert abs(float(pf_conf[29]) - (15.0 - 10.0) / 15.0) < 1e-5
    assert float(pf_conf[30]) == 0.0 and float(pf_conf[31]) == 1.0
    assert abs(float(pf_conf[32]) - 9.0 / 15.0) < 1e-5

    pf_foll = build_parent_feature_vector(
        omega=0.85, b_A_j=b_a, b_T_j=b_t, p_overlap=0.5,
        tau_in_j=1.0, tau_out_j=2.0, tau_in_i=1.5, tau_out_i=2.5,
        edge_type=EDGE_TYPE_FOLLOW,
        d_stop_ego=12.0, follow_gap_m=18.0, follow_rel_v=-3.0, follow_a_j=-2.5,
    )
    assert abs(float(pf_foll[29]) - (18.0 - 12.0) / 15.0) < 1e-5
    assert abs(float(pf_foll[33]) - (-2.5 / 5.0)) < 1e-5


def test_meu_zero_risk_under_empty_edges() -> None:
    """Under ablation='empty_edges', MEU P_DBN(coll | a) must collapse identically to 0.0."""
    torch.set_num_threads(4)
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()
    dem = generate_random_demand(net, seed=2000, duration_s=20.0, arrival_rate_veh_per_s=0.75)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()

    coord_empty = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_empty.reset(net)

    checked_with_parents = 0
    for _ in range(120):
        v2v = sim.get_v2v_states()
        bundle = coord_empty.infer_contexts(net, v2v, float(sim.t))
        for ctx in bundle.contexts.values():
            if len(ctx.parents) > 0:
                checked_with_parents += 1
                assert float(ctx.parent_omegas.max()) == 0.0
                res = select_meu_action(ctx, net, 0.5, config=MEUConfig())
                assert res.p_coll_star == 0.0
                assert res.p_coll_mu == 0.0
        sim.step({})
        if checked_with_parents >= 20:
            break
    assert checked_with_parents >= 10


# =============================================================================
# 3. CRITICAL v2.2 Pure CS 238 MEU Verification: uniform_cpd Genuinely Breaks Safety!
# =============================================================================


def test_v22_pure_meu_calibrated_safety_mu_guidance_and_uniform_cpd_breaks_safety() -> None:
    """Verify stripped pure MEU: safe under calibrated DBN, mu_theta guides free motion, uniform_cpd breaks safety!"""
    torch.set_num_threads(4)
    net = build_grid_network(1, 1, lane_width=3.5, speed_limit=13.89, fringe_length=90.0, name="pure_meu_1x1")
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    nb_route = ("S_0_to_J_0_0_0", "J_0_0_to_N_0_0")
    v_cruise = 13.89
    # Exact simultaneous dead-center crossing timing: EB crosses x=91.75, NB crosses y=88.25
    # Delay NB by 0.25s + 0.08s so EB strictly has higher priority anchor and NB must yield!
    dt_dead = (91.75 - 88.25) / v_cruise
    specs = [
        VehicleSpec("v_eb", 0.0, eb_route[0], eb_route[1], eb_route, tuple(net.lanes[l].edge_id for l in eb_route), v_max_mps=v_cruise),
        VehicleSpec("v_nb", round(dt_dead + 0.08, 6), nb_route[0], nb_route[1], nb_route, tuple(net.lanes[l].edge_id for l in nb_route), v_max_mps=v_cruise),
    ]
    dem = make_custom_demand(net, specs, duration_s=10.0)

    # Constant-cruise dummy policy (outputs u=+0.5 -> positive cruise throttle) so MEU relies purely on DBN beliefs
    class _CruisePolicy(DBNWeavingPolicy):
        def sample_action(self, batch, *, deterministic: bool = True):
            b = int(batch.ego_feats.shape[0])
            u = torch.full((b,), 0.4, dtype=torch.float32)
            z = torch.zeros((b,), dtype=torch.float32)
            return u, z, z, z

    oracle_dbn = _CalibratedOracleBeliefDBN(omega_active=0.95)
    cruise_pol = _CruisePolicy()
    cfg = MEUConfig()  # Default balanced v2.2 weights: lambda_coll=2.0, gamma_dev=0.60

    # A. Under calibrated DBN beliefs (ablation="none"), pure MEU yields smoothly with 0 collisions!
    sim_cal = TrafficSimulator(net, dem, signal_mode="none")
    coord_cal = EmergentDBNCoordinator(oracle_dbn, cruise_pol, mode="meu", ablation="none", meu_config=cfg)  # type: ignore[arg-type]
    coord_cal.reset(net)
    m_cal = sim_cal.run(coord_cal, max_time_s=25.0)
    assert m_cal["collision_pairs"] == 0, f"Calibrated pure MEU collided: {sim_cal.collision_events[:2]}"
    assert m_cal["min_obb_clearance_m"] > 0.0
    assert m_cal["completion_rate"] == 1.0

    # B. Under destroyed CPDs (ablation="uniform_cpd"), pure MEU MUST genuinely break safety (no 7s blanket shield!)
    sim_unif = TrafficSimulator(net, dem, signal_mode="none")
    coord_unif = EmergentDBNCoordinator(oracle_dbn, cruise_pol, mode="meu", ablation="uniform_cpd", meu_config=cfg)  # type: ignore[arg-type]
    coord_unif.reset(net)
    m_unif = sim_unif.run(coord_unif, max_time_s=25.0)
    assert m_unif["collision_pairs"] > 0, (
        "v2.2 honesty violation: ablation='uniform_cpd' still achieved 0 collisions! "
        "MEU must rely on learned DBN CPDs, not a blanket exclusion shield."
    )

    # C. Under empty_edges, MEU ignores neighbor completely and collides
    sim_empty = TrafficSimulator(net, dem, signal_mode="none")
    coord_empty = EmergentDBNCoordinator(oracle_dbn, cruise_pol, mode="meu", ablation="empty_edges", meu_config=cfg)  # type: ignore[arg-type]
    coord_empty.reset(net)
    m_empty = sim_empty.run(coord_empty, max_time_s=25.0)
    assert m_empty["collision_pairs"] > 0

    # D. mu_theta genuinely guides a_star in non-conflicting states (not overridden by a heuristic)
    sim_solo = TrafficSimulator(net, make_custom_demand(net, [specs[0]]), signal_mode="none")
    for _ in range(10):
        sim_solo.step({"v_eb": -1.5})  # slow down slightly so both positive and negative mu are feasible
    v2v_solo = sim_solo.get_v2v_states()
    coord_solo = EmergentDBNCoordinator(oracle_dbn, cruise_pol, mode="meu", ablation="none", meu_config=cfg)  # type: ignore[arg-type]
    coord_solo.reset(net)
    bundle = coord_solo.infer_contexts(net, v2v_solo, float(sim_solo.t))
    ctx_solo = bundle.contexts["v_eb"]
    r_neg = select_meu_action(ctx_solo, net, -2.5, config=cfg)
    r_zero = select_meu_action(ctx_solo, net, 0.0, config=cfg)
    r_pos = select_meu_action(ctx_solo, net, +2.0, config=cfg)
    assert r_neg.a_star < r_zero.a_star < r_pos.a_star
    assert abs(r_neg.a_star - (-2.5)) < 1.2
    assert abs(r_pos.a_star - 2.0) < 1.0


# =============================================================================
# 4. I-R2: Strict Split Isolation in train_policy.py
# =============================================================================


def test_train_policy_strictly_rejects_zero_shot_test_splits() -> None:
    """I-R2: make_split_episode must reject every ZERO_SHOT_TEST topology/seed & split mismatch."""
    for test_topo in sorted(ZERO_SHOT_TEST_NAMES):
        spec = ALL_TOPOLOGIES[test_topo]
        with pytest.raises(ValueError, match="I-R2"):
            make_split_episode(test_topo, spec.seed_min, "train", duration_s=5.0)
        with pytest.raises(ValueError, match="I-R2"):
            make_split_episode(test_topo, spec.seed_min, "val", duration_s=5.0)

    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("train_grid1x1", 5000, "train", duration_s=5.0)
    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("val_grid2x2_125", 6005, "val", duration_s=5.0)

    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("val_grid2x2_125", 2000, "train", duration_s=5.0)
    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("train_grid2x2", 1000, "val", duration_s=5.0)


# =============================================================================
# 5. v2.2 Policy Checkpoint Fail-Loud Versioning, Round-Trip & Ablations
# =============================================================================


def test_v22_policy_checkpoint_fail_loud_on_legacy_and_roundtrip_sha256(tmp_path: Path) -> None:
    """Verify v2.2 policy fails loudly on legacy v2.0/v2.1 checkpoints & strict=False, round-trips + JSON snapshots."""
    torch.set_num_threads(4)
    torch.manual_seed(7)

    pol = DBNWeavingPolicy()
    cfg = pol.config_dict()
    assert cfg["schema_version"] == POLICY_SCHEMA_VERSION == "v2.2"
    assert cfg["separate_actor_critic"] is True
    assert cfg["edge_type_separated_pooling"] is True

    # 1. Fail loudly on strict=False
    with pytest.raises(ValueError, match="strict=False"):
        pol.load_state_dict(pol.state_dict(), strict=False)

    # 2. Fail loudly on legacy single-trunk / wrong-dim state_dict
    with pytest.raises(ValueError, match="Incompatible DBNWeavingPolicy checkpoint"):
        pol.load_state_dict({"ego_encoder.0.weight": torch.zeros((64, 22))}, strict=True)

    # 3. Legacy Stage 4 checkpoint on disk MUST fail loudly (both with and without meta!)
    leg_ckpt = resolve_artifact_path(LEGACY_POL_CKPT_REL)
    leg_meta = resolve_artifact_path(LEGACY_POL_META_REL)
    if leg_ckpt.exists():
        with pytest.raises(ValueError):
            load_trained_policy(leg_ckpt, leg_meta if leg_meta.exists() else None, verify_sha256=False, device="cpu")
        with pytest.raises(ValueError):
            load_trained_policy(leg_ckpt, None, verify_sha256=False, device="cpu")

    # 4. Valid v2.2 save + SHA-256 reload + tamper rejection
    ckpt_p = tmp_path / "policy_v22.pt"
    meta_p = tmp_path / "policy_v22_meta.json"
    torch.save({k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}, ckpt_p)
    sha = file_sha256(ckpt_p)
    meta_p.write_text(
        json.dumps({"checkpoint_sha256": sha, "policy_config": cfg}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    reloaded, meta = load_trained_policy(ckpt_p, meta_p, verify_sha256=True, device="cpu")
    assert meta["checkpoint_sha256"] == sha
    for k, v in pol.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k])

    tampered = tmp_path / "tampered_policy.pt"
    tampered.write_bytes(ckpt_p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_policy(tampered, meta_p, verify_sha256=True)

    # 5. Strict RFC 8259 JSON snapshots + I-P3 kinematic feasibility across all modes & ablations (incl. pedestrians!)
    net = build_grid_network(1, 1, fringe_length=90.0, name="coord_smoke_1x1")
    dem = generate_random_demand(net, seed=2000, duration_s=12.0, arrival_rate_veh_per_s=0.65)
    ped = generate_pedestrian_demand(net, seed=2000, duration_s=12.0, arrival_rate_per_junction_s=0.25)
    dbn = NeuralDBNUpdater()
    dbn.eval()

    for mode in ("pure", "meu"):
        for abl in ("none", "empty_edges", "uniform_cpd", "shuffled_parents"):
            sim = TrafficSimulator(
                net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
            )
            coord = EmergentDBNCoordinator(
                dbn,
                reloaded,
                mode=mode,  # type: ignore[arg-type]
                ablation=abl,  # type: ignore[arg-type]
                ablation_seed=42,
                record_snapshots=(abl == "none"),
            )
            coord.reset(net)
            m = sim.run(coord, max_time_s=18.0)
            assert not m["nan_detected"]
            assert m["max_v_violation_mps"] <= 1e-5
            assert m["max_a_violation_mps2"] <= 1e-5
            assert m["max_jerk_violation_mps3"] <= 1e-4
            assert m["max_friction_violation_mps2"] <= 1e-4
            if abl == "none":
                assert len(coord.snapshots) > 0
                raw_json = json.dumps(coord.snapshots[:20], allow_nan=False)
                assert len(raw_json) > 100


# =============================================================================
# 6. Phase-2-Ready Pedestrian Root Integration (Zero Runtime Calibration!)
# =============================================================================


def test_pedestrian_root_integration_in_coordinator() -> None:
    """Verify crosswalk pedestrian root node yields cleanly via pure DBN MEU & vanishes under empty_edges."""
    torch.set_num_threads(4)
    net = build_grid_network(1, 1, fringe_length=110.0, name="ped_test_1x1")
    eb_route = ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0")
    eb_edges = tuple(net.lanes[l].edge_id for l in eb_route)
    dem = make_custom_demand(
        net,
        [VehicleSpec("v_eb", 0.0, eb_route[0], eb_route[1], eb_route, eb_edges, v_max_mps=13.89)],
        duration_s=10.0,
    )
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    target_v2v = None
    target_t = 0.0
    for _ in range(120):
        v2v = sim.get_v2v_states()
        st = v2v.get("v_eb")
        if st is not None and st.current_junction == "J_0_0" and 20.0 <= st.dist_to_junction <= 38.0:
            target_v2v = v2v
            target_t = float(sim.t)
            break
        sim.step({})
    assert target_v2v is not None

    st_v = target_v2v["v_eb"]
    cw = next(c for c in net.junctions["J_0_0"].crosswalks if c.crosswalk_id == "J_0_0_cw_W")
    # Pedestrian stepping off curb from South -> North timed to occupy EB lane right when v_eb arrives (~2.6 s)
    ped = PedestrianV2VState(
        id="ped_cross_0",
        x=0.5 * (cw.start_xy[0] + cw.end_xy[0]),
        y=float(cw.start_xy[1]),
        yaw=math.pi * 0.5,
        v=1.35,
        junction_id="J_0_0",
        crosswalk_id="J_0_0_cw_W",
        dist_to_conflict=0.5,
        free_eta=max(0.2, float(st_v.free_eta) - 1.0),
        conflict_duration_s=2.5,
    )

    oracle_dbn = _CalibratedOracleBeliefDBN(omega_active=0.95)
    pol = DBNWeavingPolicy()
    pol.eval()

    coord_full = EmergentDBNCoordinator(oracle_dbn, pol, mode="meu", ablation="none")  # type: ignore[arg-type]
    coord_empty = EmergentDBNCoordinator(oracle_dbn, pol, mode="meu", ablation="empty_edges")  # type: ignore[arg-type]
    coord_full.reset(net)
    coord_empty.reset(net)

    b_full = coord_full.infer_contexts(net, target_v2v, target_t, pedestrians_by_junction={"J_0_0": [ped]})
    assert any(p.edge_type == EDGE_TYPE_PEDESTRIAN and p.omega > 0.8 for p in b_full.contexts["v_eb"].parents)

    cmds_full = coord_full.act_from_states(net, target_v2v, target_t, pedestrians_by_junction={"J_0_0": [ped]})
    cmds_empty = coord_empty.act_from_states(net, target_v2v, target_t, pedestrians_by_junction={"J_0_0": [ped]})
    assert cmds_full["v_eb"] < cmds_empty["v_eb"] - 0.5, (
        f"Expected DBN pedestrian edge to induce braking: full={cmds_full['v_eb']:.3f} vs empty={cmds_empty['v_eb']:.3f}"
    )
