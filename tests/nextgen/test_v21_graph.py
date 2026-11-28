"""Targeted regression, physics, causality, and honesty-audit tests for v2.1 + v2.2 DBN Graph.

Covers:
1. Multi-junction `R_comm = 90 m` V2V broadcast across `<15 m` stub lanes & cross-stub route leaders
2. Non-intersection geometric conflict nodes (`is_intersection=False`, Y-merges & 1-to-3 diverging fans)
3. Ingolstadt 1-to-3 diverging fan (`1526094877`, `89129116`) + `±L/2` extended conflict coverage
4. Salt Lake W4 non-starving monotonic priority anchor (yielding car NEVER loses priority to fast fresh car)
5. 200-trial adversarial DAG acyclicity + hard FOLLOW monotonicity stress
6. Exact bit-for-bit prefix causality (`I-D1`, `0.00e+00`) on multi-junction short-stub networks
7. Strict causal DBN ablation (`I-D2`): `empty_edges` zeroes ALL multi-junction/corridor/Y-merge parents
8. MEU curvilinear rollout physical deceleration fidelity & causal in-zone delay monotonicity
9. `ingolstadt7:W0` & Phase 2 kinematic feasibility (`max_jerk_violation_mps3 <= 1e-10`)
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from nextgen.data import ALL_TOPOLOGIES
from nextgen.dbn.cpd import (
    AblationMode,
    DBNBeliefCache,
    IntersectionDBNPosteriors,
    IntersectionDBNState,
    N_ACTION,
    infer_dbn_posteriors,
)
from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_CROSSING,
    CONFLICT_SUBTYPE_DIVERGING,
    CONFLICT_SUBTYPE_MERGING,
    CONFLICT_SUBTYPE_NONE,
    CandidateGraph,
    EDGE_FEAT_DIM,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    extract_candidate_graph,
    get_extended_conflict_table,
    orient_candidate_graph,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.demand import VehicleSpec, generate_random_demand, make_custom_demand
from nextgen.env.geometry import PolylinePath, cubic_bezier_polyline
from nextgen.env.network import (
    ApproachLane,
    Junction,
    Movement,
    RoadNetwork,
    _compute_junction_conflicts,
    build_grid_network,
)
from nextgen.env.pedestrians import generate_pedestrian_demand
from nextgen.env.simulator import TrafficSimulator
from nextgen.policy.coordinator import EmergentDBNCoordinator, resolve_artifact_path
from nextgen.policy.meu import MEUConfig, _rollout_ego_candidates, select_meu_action
from nextgen.policy.weaving_policy import (
    DBNWeavingPolicy,
    EGO_FEAT_DIM,
    PARENT_FEAT_DIM,
    ParentBeliefMessage,
    VehicleDBNContext,
)
from nextgen.realworld import load_municipal_benchmark


class _CalibratedStubDBN:
    """Minimal calibrated DBN stub for deterministic closed-loop pure-MEU geometry tests."""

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
        state = IntersectionDBNState(
            junction_id=cand.junction_id,
            timestamp=float(timestamp),
            graph=graph,
            priority=eff_inf,
            priority_finite=eff_fin,
            priority_residual=torch.zeros((n,), dtype=torch.float32),
            edge_probs=torch.full((e,), 0.95, dtype=torch.float32),
            prev_edge_probs=torch.full((e,), 0.95, dtype=torch.float32),
            temporal_A_cpd=torch.eye(N_ACTION, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone(),
            temporal_T_cpd=torch.eye(N_TIME_BINS, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone(),
            obs_A_lik=obs_a,
            obs_T_lik=obs_t,
            pair_A_cpd=torch.full((e, N_ACTION, N_ACTION), 1.0 / N_ACTION, dtype=torch.float32),
            pair_T_shift_cpd=torch.full((e, N_TIME_BINS, N_TIME_BINS), 1.0 / N_TIME_BINS, dtype=torch.float32),
            leak_yield=torch.full((n,), 0.02, dtype=torch.float32),
        )
        return state, infer_dbn_posteriors(
            state, obs_a.clone(), obs_t.clone(), ablation=ablation, ablation_seed=ablation_seed
        )


def _build_short_stub_two_junction_network(stub_len_m: float = 8.0) -> RoadNetwork:
    """Build a minimal 2-junction corridor separated by a short `<15 m` interior stub lane."""
    x_b = 12.0 + float(stub_len_m)
    lanes_spec = [
        ("in_W", "W", "J_A", (-60.0, 0.0), (-6.0, 0.0), True, False),
        ("in_SA", "SA", "J_A", (0.0, -60.0), (0.0, -6.0), True, False),
        ("stub", "J_A", "J_B", (6.0, 0.0), (6.0 + float(stub_len_m), 0.0), False, False),
        ("out_NA", "J_A", "NA", (0.0, 6.0), (0.0, 60.0), False, True),
        ("in_SB", "SB", "J_B", (x_b, -60.0), (x_b, -6.0), True, False),
        ("out_E", "J_B", "E", (x_b + 6.0, 0.0), (x_b + 66.0, 0.0), False, True),
        ("out_NB", "J_B", "NB", (x_b, 6.0), (x_b, 60.0), False, True),
    ]
    lanes: dict[str, ApproachLane] = {}
    for lid, fj, tj, p0, p1, is_ent, is_ext in lanes_spec:
        lanes[lid] = ApproachLane(
            lane_id=lid,
            edge_id=f"e_{lid}",
            from_junction=fj,
            to_junction=tj,
            lane_index=0,
            width_m=3.5,
            speed_limit_mps=13.89,
            path=PolylinePath.from_points([p0, p1], resample_ds=0.5, smooth=False),
            is_entry=is_ent,
            is_exit=is_ext,
        )

    def _make_mov(fl: str, tl: str, jid: str, turn: str) -> Movement:
        la, lb = lanes[fl], lanes[tl]
        p0 = (float(la.path.xy[-1, 0]), float(la.path.xy[-1, 1]))
        y0 = float(la.path.yaw[-1])
        p1 = (float(lb.path.xy[0, 0]), float(lb.path.xy[0, 1]))
        y1 = float(lb.path.yaw[0])
        pts = cubic_bezier_polyline(p0, (math.cos(y0), math.sin(y0)), p1, (math.cos(y1), math.sin(y1)), n_samples=31)
        return Movement(
            movement_id=f"{fl}->{tl}",
            junction_id=jid,
            from_lane_id=fl,
            to_lane_id=tl,
            from_edge_id=la.edge_id,
            to_edge_id=lb.edge_id,
            turn=turn,  # type: ignore[arg-type]
            speed_limit_mps=13.89,
            path=PolylinePath.from_points(pts, resample_ds=0.25, smooth=False),
        )

    movs_a = [
        _make_mov("in_W", "stub", "J_A", "S"),
        _make_mov("in_SA", "out_NA", "J_A", "S"),
        _make_mov("in_SA", "stub", "J_A", "R"),
    ]
    movs_b = [
        _make_mov("stub", "out_E", "J_B", "S"),
        _make_mov("in_SB", "out_NB", "J_B", "S"),
    ]
    movements = {m.movement_id: m for m in movs_a + movs_b}

    junctions: dict[str, Junction] = {
        "J_A": Junction(
            junction_id="J_A",
            xy=(0.0, 0.0),
            radius_m=6.0,
            incoming_lane_ids=("in_W", "in_SA"),
            outgoing_lane_ids=("stub", "out_NA"),
            movement_ids=tuple(m.movement_id for m in movs_a),
            conflicts=_compute_junction_conflicts(movs_a),
            is_intersection=True,
        ),
        "J_B": Junction(
            junction_id="J_B",
            xy=(x_b, 0.0),
            radius_m=6.0,
            incoming_lane_ids=("stub", "in_SB"),
            outgoing_lane_ids=("out_E", "out_NB"),
            movement_ids=tuple(m.movement_id for m in movs_b),
            conflicts=_compute_junction_conflicts(movs_b),
            is_intersection=True,
        ),
    }
    for nid, xy in (
        ("W", (-60.0, 0.0)),
        ("SA", (0.0, -60.0)),
        ("NA", (0.0, 60.0)),
        ("SB", (x_b, -60.0)),
        ("E", (x_b + 66.0, 0.0)),
        ("NB", (x_b, 60.0)),
    ):
        junctions[nid] = Junction(
            junction_id=nid,
            xy=xy,
            radius_m=0.0,
            incoming_lane_ids=(),
            outgoing_lane_ids=(),
            movement_ids=(),
            conflicts=(),
            is_intersection=False,
        )

    return RoadNetwork(
        name=f"short_stub_{int(stub_len_m)}m",
        junctions=junctions,
        lanes=lanes,
        movements=movements,
        entry_lane_ids=("in_W", "in_SA", "in_SB"),
        exit_lane_ids=("out_NA", "out_E", "out_NB"),
    )


def _build_y_merge_non_intersection_network() -> RoadNetwork:
    """Build a Y-merge (`is_intersection=False` with 2 incoming edges -> 1 outgoing edge & merging conflict)."""
    lanes_spec = [
        ("in_main", "W", "Y_M", (-60.0, 0.0), (-8.0, 0.0), True, False),
        ("in_ramp", "SW", "Y_M", (-50.0, -30.0), (-6.0, -6.0), True, False),
        ("out_merged", "Y_M", "E", (8.0, 0.0), (70.0, 0.0), False, True),
    ]
    lanes = {
        lid: ApproachLane(
            lane_id=lid,
            edge_id=f"e_{lid}",
            from_junction=fj,
            to_junction=tj,
            lane_index=0,
            width_m=3.5,
            speed_limit_mps=13.89,
            path=PolylinePath.from_points([p0, p1], resample_ds=0.5, smooth=False),
            is_entry=is_ent,
            is_exit=is_ext,
        )
        for lid, fj, tj, p0, p1, is_ent, is_ext in lanes_spec
    }
    movs = []
    for fl, turn in (("in_main", "S"), ("in_ramp", "R")):
        la, lb = lanes[fl], lanes["out_merged"]
        p0 = (float(la.path.xy[-1, 0]), float(la.path.xy[-1, 1]))
        y0 = float(la.path.yaw[-1])
        p1 = (float(lb.path.xy[0, 0]), float(lb.path.xy[0, 1]))
        y1 = float(lb.path.yaw[0])
        pts = cubic_bezier_polyline(p0, (math.cos(y0), math.sin(y0)), p1, (math.cos(y1), math.sin(y1)), n_samples=31)
        movs.append(
            Movement(
                movement_id=f"{fl}->out_merged",
                junction_id="Y_M",
                from_lane_id=fl,
                to_lane_id="out_merged",
                from_edge_id=la.edge_id,
                to_edge_id=lb.edge_id,
                turn=turn,  # type: ignore[arg-type]
                speed_limit_mps=13.89,
                path=PolylinePath.from_points(pts, resample_ds=0.25, smooth=False),
            )
        )
    confs = _compute_junction_conflicts(movs)
    assert len(confs) >= 1 and confs[0].conflict_type == "merging"

    junctions = {
        "Y_M": Junction(
            junction_id="Y_M",
            xy=(0.0, 0.0),
            radius_m=8.0,
            incoming_lane_ids=("in_main", "in_ramp"),
            outgoing_lane_ids=("out_merged",),
            movement_ids=tuple(m.movement_id for m in movs),
            conflicts=confs,
            is_intersection=False,
        ),
        "W": Junction("W", (-60.0, 0.0), 0.0, (), ("in_main",), (), (), is_intersection=False),
        "SW": Junction("SW", (-50.0, -30.0), 0.0, (), ("in_ramp",), (), (), is_intersection=False),
        "E": Junction("E", (70.0, 0.0), 0.0, ("out_merged",), (), (), (), is_intersection=False),
    }
    return RoadNetwork(
        name="y_merge_non_inter",
        junctions=junctions,
        lanes=lanes,
        movements={m.movement_id: m for m in movs},
        entry_lane_ids=("in_main", "in_ramp"),
        exit_lane_ids=("out_merged",),
    )


def _build_diverging_1to3_fan_network(stub_len_m: float = 0.5) -> RoadNetwork:
    """Build a non-intersection 1-to-3 diverging fan (like Ingolstadt `1526094877` / `89129116`)."""
    lanes_spec = [
        ("in_fan", "W", "FAN", (-60.0, 0.0), (0.0, 0.0), True, False),
        ("out_L", "FAN", "EL", (stub_len_m, 0.2), (60.0, 14.0), False, True),
        ("out_S", "FAN", "ES", (stub_len_m, 0.0), (60.0, 0.0), False, True),
        ("out_R", "FAN", "ER", (stub_len_m, -0.2), (60.0, -14.0), False, True),
    ]
    lanes = {
        lid: ApproachLane(
            lane_id=lid,
            edge_id=f"e_{lid}",
            from_junction=fj,
            to_junction=tj,
            lane_index=0,
            width_m=3.5,
            speed_limit_mps=13.89,
            path=PolylinePath.from_points([p0, p1], resample_ds=0.5, smooth=False),
            is_entry=is_ent,
            is_exit=is_ext,
        )
        for lid, fj, tj, p0, p1, is_ent, is_ext in lanes_spec
    }
    movs = []
    for tl, turn in (("out_L", "L"), ("out_S", "S"), ("out_R", "R")):
        la, lb = lanes["in_fan"], lanes[tl]
        p0 = (float(la.path.xy[-1, 0]), float(la.path.xy[-1, 1]))
        p1 = (float(lb.path.xy[0, 0]), float(lb.path.xy[0, 1]))
        movs.append(
            Movement(
                movement_id=f"in_fan->{tl}",
                junction_id="FAN",
                from_lane_id="in_fan",
                to_lane_id=tl,
                from_edge_id=la.edge_id,
                to_edge_id=lb.edge_id,
                turn=turn,  # type: ignore[arg-type]
                speed_limit_mps=13.89,
                path=PolylinePath.from_points([p0, p1], resample_ds=0.1, smooth=False),
            )
        )
    confs = _compute_junction_conflicts(movs)
    junctions = {
        "FAN": Junction(
            junction_id="FAN",
            xy=(0.25, 0.0),
            radius_m=4.0,
            incoming_lane_ids=("in_fan",),
            outgoing_lane_ids=("out_L", "out_S", "out_R"),
            movement_ids=tuple(m.movement_id for m in movs),
            conflicts=confs,
            is_intersection=False,
        ),
        "W": Junction("W", (-60.0, 0.0), 0.0, (), ("in_fan",), (), (), is_intersection=False),
        "EL": Junction("EL", (60.0, 14.0), 0.0, ("out_L",), (), (), (), is_intersection=False),
        "ES": Junction("ES", (60.0, 0.0), 0.0, ("out_S",), (), (), (), is_intersection=False),
        "ER": Junction("ER", (60.0, -14.0), 0.0, ("out_R",), (), (), (), is_intersection=False),
    }
    return RoadNetwork(
        name="diverging_1to3_fan",
        junctions=junctions,
        lanes=lanes,
        movements={m.movement_id: m for m in movs},
        entry_lane_ids=("in_fan",),
        exit_lane_ids=("out_L", "out_S", "out_R"),
    )


# =============================================================================
# 1. Multi-Junction R_comm, Cross-Stub Leaders, Y-Merge & Diverging 1-to-3 Fan
# =============================================================================


def test_step1a_non_intersection_y_merge_covered_by_dbn_and_avoids_collision() -> None:
    """Step 1A: Non-intersection Y-merge (`is_intersection=False`) joins DBN and yields cleanly via pure MEU."""
    torch.set_num_threads(4)
    net = _build_y_merge_non_intersection_network()
    assert len(net.intersections) == 0
    assert [j.junction_id for j in net.conflict_junctions] == ["Y_M"]

    specs = [
        VehicleSpec("v_main", 0.0, "in_main", "out_merged", ("in_main", "out_merged"), ("e_in_main", "e_out_merged")),
        VehicleSpec("v_ramp", 0.0, "in_ramp", "out_merged", ("in_ramp", "out_merged"), ("e_in_ramp", "e_out_merged")),
    ]
    dem = make_custom_demand(net, specs, duration_s=10.0)
    sim = TrafficSimulator(net, dem, signal_mode="none")

    v2v = sim.get_v2v_states()
    assert len(v2v["v_main"].upcoming_junctions) == 1
    assert v2v["v_main"].upcoming_junctions[0].junction_id == "Y_M"
    hoods = sim.get_intersection_neighborhoods(v2v_states=v2v)
    assert "Y_M" in hoods and len(hoods["Y_M"]) == 2
    cand = extract_candidate_graph("Y_M", hoods["Y_M"], net)
    assert cand.num_pairs == 1
    assert int(cand.pair_edge_type[0]) == EDGE_TYPE_CONFLICT
    assert int(cand.pair_conflict_subtype[0]) == CONFLICT_SUBTYPE_MERGING

    pol = DBNWeavingPolicy()
    pol.eval()
    coord = EmergentDBNCoordinator(_CalibratedStubDBN(), pol, mode="meu", ablation="none")  # type: ignore[arg-type]
    coord.reset(net)
    m = sim.run(coord, max_time_s=30.0)
    assert m["collision_pairs"] == 0, f"Y-merge collision: {sim.collision_events[:2]}"
    assert m["completion_rate"] == 1.0


def test_v22_diverging_1to3_fan_and_ingolstadt_short_stub_conflict_coverage() -> None:
    """v2.2 Root Cause 1: Diverging 1-to-3 fan (same from_lane, diff movement) gets CONFLICT (DIVERGING) edge."""
    net = _build_diverging_1to3_fan_network(stub_len_m=0.4)
    ext = get_extended_conflict_table(net)
    cz = ext.get(("in_fan->out_L", "in_fan->out_R"))
    assert cz is not None and cz.conflict_type == "diverging"
    assert cz.s_enter_a < 0.0 and cz.s_exit_a > net.movements["in_fan->out_L"].length_m

    # Two cars entering a 1-to-3 diverging fan on different branches:
    # While upstream on in_fan -> FOLLOW edge; once v_L enters FAN (in_junction) -> CONFLICT (DIVERGING) edge!
    net_fan = _build_diverging_1to3_fan_network(stub_len_m=4.0)
    specs = [
        VehicleSpec("v_L", 0.0, "in_fan", "out_L", ("in_fan", "out_L"), ("e_in_fan", "e_out_L")),
        VehicleSpec("v_R", 0.6, "in_fan", "out_R", ("in_fan", "out_R"), ("e_in_fan", "e_out_R")),
    ]
    sim = TrafficSimulator(net_fan, make_custom_demand(net_fan, specs, duration_s=5.0), signal_mode="none")
    saw_follow_upstream = False
    saw_diverging_conflict = False
    for _ in range(70):
        v2v = sim.get_v2v_states()
        if "v_L" in v2v and "v_R" in v2v:
            cand = extract_candidate_graph("FAN", [v2v["v_L"], v2v["v_R"]], net_fan)
            for e in range(cand.num_pairs):
                et = int(cand.pair_edge_type[e])
                cs = int(cand.pair_conflict_subtype[e])
                if et == EDGE_TYPE_FOLLOW:
                    saw_follow_upstream = True
                if et == EDGE_TYPE_CONFLICT and cs == CONFLICT_SUBTYPE_DIVERGING:
                    saw_diverging_conflict = True
        sim.step({})
    assert saw_follow_upstream, "Expected FOLLOW edge while both vehicles queue on in_fan!"
    assert saw_diverging_conflict, "Expected CONFLICT (DIVERGING) edge once leader entered diverging fan!"

    # Also test real-world Ingolstadt7 junctions 1526094877 & 89129116 when present on disk
    data_root = resolve_artifact_path("data/realworld")
    if (data_root / "ingolstadt7").exists():
        bundle = load_municipal_benchmark(
            "ingolstadt7",
            data_root=data_root,
            verify_sha256=True,
            ensure_valid_protected_signals=True,
        )
        inet = bundle.network
        iext = get_extended_conflict_table(inet)
        for jid in ("1526094877", "89129116"):
            if jid in inet.junctions:
                mids = inet.junctions[jid].movement_ids
                div_hits = [
                    iext[(a, b)]
                    for a in mids
                    for b in mids
                    if a != b and (a, b) in iext and iext[(a, b)].conflict_type == "diverging"
                ]
                assert len(div_hits) >= 2, f"Expected extended diverging conflicts at Ingolstadt {jid}!"


def test_step1b_multi_junction_short_stub_v2v_and_cross_stub_leader_lookup() -> None:
    """Step 1B: Vehicles see BOTH junctions & cross-stub leaders across an 8m stub lane within R_comm=90m."""
    torch.set_num_threads(4)
    net = _build_short_stub_two_junction_network(stub_len_m=8.0)
    specs = [
        VehicleSpec("v_lead", 0.0, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
        VehicleSpec("v_foll", 2.2, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
        VehicleSpec("v_crossB", 2.8, "in_SB", "out_NB", ("in_SB", "out_NB"), ("e_in_SB", "e_out_NB")),
    ]
    dem = make_custom_demand(net, specs, duration_s=10.0)
    sim = TrafficSimulator(net, dem, signal_mode="none")

    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()
    coord = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord.reset(net)

    saw_multi_junc = False
    saw_cross_stub_leader = False
    saw_downstream_conflict_parent = False

    for _ in range(90):
        v2v = sim.get_v2v_states()
        hoods = sim.get_intersection_neighborhoods(v2v_states=v2v)
        bundle = coord.infer_contexts(net, v2v, float(sim.t))

        sf = v2v.get("v_foll")
        sl = v2v.get("v_lead")
        if sf is not None and sf.current_junction == "J_A":
            jids = [r.junction_id for r in sf.upcoming_junctions]
            if jids == ["J_A", "J_B"]:
                saw_multi_junc = True
                r0 = sf.upcoming_junctions[0]
                assert r0.junction_id == sf.current_junction
                assert r0.movement_id == sf.upcoming_movement_id
                assert abs(r0.dist_to_junction - sf.dist_to_junction) <= 1e-9
                assert r0.in_junction == sf.in_junction
                assert any(v.id == "v_foll" for v in hoods["J_A"])
                assert any(v.id == "v_foll" for v in hoods["J_B"])
            if sl is not None and sl.current_junction == "J_B" and sf.leader_id == "v_lead":
                saw_cross_stub_leader = True
                assert math.isfinite(sf.leader_gap_m) and 0.0 <= sf.leader_gap_m <= 90.0
            ctx_f = bundle.contexts.get("v_foll")
            if ctx_f is not None and any(
                p.parent_id == "v_crossB" and p.edge_type == EDGE_TYPE_CONFLICT and p.d_exit_i > 0.0
                for p in ctx_f.parents
            ):
                saw_downstream_conflict_parent = True

        cmds = {vid: (-1.0 if vid == "v_lead" and sim.t > 3.5 else 0.0) for vid in v2v}
        sim.step(cmds)

    assert saw_multi_junc
    assert saw_cross_stub_leader
    assert saw_downstream_conflict_parent

    grid = build_grid_network(1, 2, block_lengths_x=(120.0,), fringe_length=90.0, name="clean_120m")
    gdem = generate_random_demand(grid, seed=101, duration_s=15.0, arrival_rate_veh_per_s=0.5)
    gsim = TrafficSimulator(grid, gdem, signal_mode="none")
    for _ in range(100):
        for st in gsim.get_v2v_states().values():
            assert len(st.upcoming_junctions) <= 1
        gsim.step({})


def test_step1b_no_bogus_follow_edge_for_perpendicular_merging_approaches() -> None:
    """Two vehicles on perpendicular approaches to J_A merging onto stub must NOT get a bogus FOLLOW edge at J_B."""
    net = _build_short_stub_two_junction_network(stub_len_m=8.0)
    specs = [
        VehicleSpec("v_w", 0.0, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
        VehicleSpec("v_s", 0.0, "in_SA", "out_E", ("in_SA", "stub", "out_E"), ("e_in_SA", "e_stub", "e_out_E")),
    ]
    dem = make_custom_demand(net, specs, duration_s=5.0)
    sim = TrafficSimulator(net, dem, signal_mode="none")
    for _ in range(15):
        v2v = sim.get_v2v_states()
        cand_b = extract_candidate_graph("J_B", list(v2v.values()), net)
        assert cand_b.num_nodes == 2
        assert len(cand_b.follow_pairs_ordered) == 0
        assert not any(int(et) == EDGE_TYPE_FOLLOW for et in cand_b.pair_edge_type)
        sim.step({})


# =============================================================================
# 2. v2.2 Root Cause 2: Non-Starving Monotonic Priority Anchor & 200-Trial DAG
# =============================================================================


def test_v22_monotonic_non_starving_priority_saltlake_w4_regression() -> None:
    """v2.2 Root Cause 2: Yielding/stopped car at stop-line MUST outrank fast fresh car (zero ETA flip starvation!)."""
    net = build_grid_network(1, 1, fringe_length=90.0, name="saltlake_starvation_1x1")
    specs = [
        # v_yielded approaches first, then slows to crawl near stop-line (Salt Lake W4 A3 scenario!)
        VehicleSpec("v_yielded", 0.0, "W_0_to_J_0_0_0", "J_0_0_to_E_0_0", ("W_0_to_J_0_0_0", "J_0_0_to_E_0_0"), ("W_0_to_J_0_0", "J_0_0_to_E_0")),
        # v_fresh enters later at full 13.89 m/s speed (~35 m upstream)
        VehicleSpec("v_fresh", 4.0, "S_0_to_J_0_0_0", "J_0_0_to_N_0_0", ("S_0_to_J_0_0_0", "J_0_0_to_N_0_0"), ("S_0_to_J_0_0", "J_0_0_to_N_0")),
    ]
    sim = TrafficSimulator(net, make_custom_demand(net, specs, duration_s=10.0), signal_mode="none")

    checked = False
    for _ in range(120):
        v2v = sim.get_v2v_states()
        cmds: dict[str, float] = {}
        if "v_yielded" in v2v:
            sy = v2v["v_yielded"]
            # Bring v_yielded smoothly down to crawl (~0.8 m/s) right near the stop-line (dist ~ 2..4 m)
            if sy.dist_to_junction < 35.0:
                cmds["v_yielded"] = -3.8 if sy.v > 0.8 else (0.0 if sy.dist_to_junction > 1.8 else -3.0)
            else:
                cmds["v_yielded"] = 0.0
        if "v_fresh" in v2v:
            cmds["v_fresh"] = 0.0
        if "v_yielded" in v2v and "v_fresh" in v2v:
            sy, sf = v2v["v_yielded"], v2v["v_fresh"]
            if 0.5 <= sy.dist_to_junction <= 5.0 and sy.v <= 1.4 and sf.dist_to_junction >= 25.0 and sf.v >= 12.0:
                # Test BOTH with waiting_age = 0s AND waiting_age = 5s!
                for w_age in (0.0, 5.0):
                    cand = extract_candidate_graph(
                        "J_0_0", [sy, sf], net, waiting_age_by_vid={"v_yielded": w_age, "v_fresh": 0.0}
                    )
                    iy = cand.node_ids.index("v_yielded")
                    if_ = cand.node_ids.index("v_fresh")
                    assert cand.num_pairs == 1
                    assert int(cand.pair_edge_type[0]) == EDGE_TYPE_CONFLICT
                    # No ad-hoc Tier-2 conflict hard-lock (NeuralDBNUpdater owns learned conflict orientation!)
                    assert bool(cand.pair_fixed_dir[0]) is False
                    # Monotonic priority anchor MUST strictly favor v_yielded over v_fresh!
                    assert float(cand.priority_anchor[iy]) > float(cand.priority_anchor[if_]) + 1.5, (
                        f"Starvation flip! yielded={cand.priority_anchor[iy]:.3f} vs fresh={cand.priority_anchor[if_]:.3f}"
                    )
                    # UnlearnedPriorDBN & orient_candidate_graph orient v_yielded -> v_fresh
                    st_u, _ = UnlearnedPriorDBN().forward_junction(cand, DBNBeliefCache(), verify_dag=True)
                    assert st_u.graph.edge_keys == (("v_yielded", "v_fresh"),)

                    # Differentiability check on orient_candidate_graph
                    raw_pi = torch.tensor(cand.priority_anchor, dtype=torch.float32, requires_grad=True)
                    g, eff_fin, _ = orient_candidate_graph(cand, raw_pi, verify_dag=True)
                    g.assert_is_dag()
                    assert g.edge_keys == (("v_yielded", "v_fresh"),)
                    eff_fin.sum().backward()
                    assert raw_pi.grad is not None and bool(torch.isfinite(raw_pi.grad).all())
                checked = True
                break
        sim.step(cmds)
    assert checked, "Failed to reach Salt Lake W4 yielded-vs-fresh scenario."


def test_step2_adversarial_committed_cycle_dag_acyclicity_200_trials() -> None:
    """200 adversarial random trials with 3-way fixed cycles + FOLLOW + PEDESTRIAN always produce valid DAG."""
    rng = np.random.default_rng(2026)

    for trial in range(200):
        n_veh = int(rng.integers(4, 10))
        n_ped = int(rng.integers(0, 3))
        n_tot = n_veh + n_ped
        node_ids = tuple([f"v{i:02d}" for i in range(n_veh)] + [f"p{k:02d}" for k in range(n_ped)])
        node_types = np.array([NODE_TYPE_VEHICLE] * n_veh + [NODE_TYPE_PEDESTRIAN] * n_ped, dtype=np.int64)
        node_feats = rng.normal(size=(n_tot, NODE_FEAT_DIM)).astype(np.float32)
        free_etas = rng.uniform(-1.0, 8.0, size=(n_tot,)).astype(np.float32)
        prio_anchor = -free_etas.copy()

        p_u, p_v, p_et, p_ct, p_fix = [], [], [], [], []
        tin_u, tout_u, tin_v, tout_v = [], [], [], []
        follow_ordered: list[tuple[int, int]] = []

        perm_v = rng.permutation(n_veh).tolist()
        for k in range(0, min(3, n_veh - 1)):
            u, v = perm_v[k], perm_v[k + 1]
            follow_ordered.append((u, v))
            p_u.append(u); p_v.append(v); p_et.append(EDGE_TYPE_FOLLOW); p_ct.append(CONFLICT_SUBTYPE_NONE); p_fix.append(True)
            tin_u.append(float(k)); tout_u.append(float(k + 1.0)); tin_v.append(float(k + 0.5)); tout_v.append(float(k + 1.5))

        cycle_nodes = perm_v[-3:] if n_veh >= 3 else [0, 1]
        for idx_c in range(len(cycle_nodes)):
            u = cycle_nodes[idx_c]
            v = cycle_nodes[(idx_c + 1) % len(cycle_nodes)]
            if (u, v) in follow_ordered or (v, u) in follow_ordered:
                continue
            p_u.append(u); p_v.append(v); p_et.append(EDGE_TYPE_CONFLICT); p_ct.append(CONFLICT_SUBTYPE_CROSSING); p_fix.append(True)
            tu = float(rng.uniform(-1.0, 2.0))
            tv = float(rng.uniform(0.0, 4.0))
            tin_u.append(tu); tout_u.append(tu + 1.0); tin_v.append(tv); tout_v.append(tv + 1.0)

        existing_pairs = {(min(a, b), max(a, b)) for a, b in zip(p_u, p_v)}
        for a in range(n_veh):
            for b in range(a + 1, n_veh):
                if (a, b) in existing_pairs:
                    continue
                if rng.random() < 0.45:
                    fixed = bool(rng.random() < 0.5)
                    u, v = (a, b) if rng.random() < 0.5 else (b, a)
                    p_u.append(u); p_v.append(v); p_et.append(EDGE_TYPE_CONFLICT); p_ct.append(CONFLICT_SUBTYPE_CROSSING); p_fix.append(fixed)
                    tu, tv = float(rng.uniform(-1.0, 5.0)), float(rng.uniform(-1.0, 5.0))
                    tin_u.append(tu); tout_u.append(tu + 1.0); tin_v.append(tv); tout_v.append(tv + 1.0)

        for k in range(n_ped):
            p_idx = n_veh + k
            for v in range(n_veh):
                if rng.random() < 0.5:
                    p_u.append(p_idx); p_v.append(v); p_et.append(EDGE_TYPE_PEDESTRIAN); p_ct.append(CONFLICT_SUBTYPE_CROSSING); p_fix.append(True)
                    tin_u.append(0.5); tout_u.append(2.5); tin_v.append(1.0); tout_v.append(2.0)

        p_cnt = len(p_u)
        cand = CandidateGraph(
            junction_id=f"adv_{trial}",
            node_ids=node_ids,
            node_types=node_types,
            node_feats=node_feats,
            free_conflict_eta=free_etas,
            priority_anchor=prio_anchor,
            pair_u=np.asarray(p_u, dtype=np.int64),
            pair_v=np.asarray(p_v, dtype=np.int64),
            pair_edge_type=np.asarray(p_et, dtype=np.int64),
            pair_conflict_subtype=np.asarray(p_ct, dtype=np.int64),
            pair_fixed_dir=np.asarray(p_fix, dtype=bool),
            edge_feats_uv=np.zeros((p_cnt, EDGE_FEAT_DIM), dtype=np.float32),
            edge_feats_vu=np.zeros((p_cnt, EDGE_FEAT_DIM), dtype=np.float32),
            tau_in_u=np.asarray(tin_u, dtype=np.float32),
            tau_out_u=np.asarray(tout_u, dtype=np.float32),
            tau_in_v=np.asarray(tin_v, dtype=np.float32),
            tau_out_v=np.asarray(tout_v, dtype=np.float32),
            d_enter_u=np.zeros((p_cnt,), dtype=np.float32),
            d_exit_u=np.ones((p_cnt,), dtype=np.float32),
            d_enter_v=np.zeros((p_cnt,), dtype=np.float32),
            d_exit_v=np.ones((p_cnt,), dtype=np.float32),
            follow_gap_m=np.full((p_cnt,), 10.0, dtype=np.float32),
            overlap_uv=np.zeros((p_cnt, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            overlap_vu=np.zeros((p_cnt, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            follow_pairs_ordered=tuple(follow_ordered),
        )
        raw_pi = torch.as_tensor(rng.uniform(-20.0, 20.0, size=(n_tot,)), dtype=torch.float32)
        graph, eff_fin, _ = orient_candidate_graph(cand, raw_pi, verify_dag=True)
        graph.assert_is_dag()
        order = graph.topological_order()
        assert len(order) == n_tot
        pos = {node: idx for idx, node in enumerate(order)}
        for lu, fv in follow_ordered:
            assert pos[lu] < pos[fv]
            assert float(eff_fin[lu].item()) > float(eff_fin[fv].item())


# =============================================================================
# 3. I-D1 Bit-for-Bit Prefix Causality & I-D2 Zero DBN Bypass on Short-Stub
# =============================================================================


@pytest.mark.parametrize("mode", ["pure", "meu"])
def test_id1_prefix_causality_bit_for_bit_on_multi_junction_short_stub(mode: str) -> None:
    """I-D1: Mutating ALL future observations at t > 20 causes 0.00e+00 diff for t <= 20 on short-stub map."""
    torch.set_num_threads(4)
    torch.manual_seed(17)
    net = _build_short_stub_two_junction_network(stub_len_m=8.0)
    specs = [
        VehicleSpec("v0", 0.0, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
        VehicleSpec("v1", 1.2, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
        VehicleSpec("v2", 1.5, "in_SA", "out_NA", ("in_SA", "out_NA"), ("e_in_SA", "e_out_NA")),
        VehicleSpec("v3", 1.8, "in_SB", "out_NB", ("in_SB", "out_NB"), ("e_in_SB", "e_out_NB")),
    ]
    sim = TrafficSimulator(net, make_custom_demand(net, specs, duration_s=10.0), signal_mode="none")

    seq_orig: list[tuple[float, dict]] = []
    for _ in range(45):
        seq_orig.append((float(sim.t), sim.get_v2v_states()))
        sim.step({})

    seq_mut: list[tuple[float, dict]] = []
    for t_idx, (t_val, vmap) in enumerate(seq_orig):
        if t_idx <= 20:
            seq_mut.append((t_val, dict(vmap)))
        else:
            wild = {}
            for k, (vid, st) in enumerate(sorted(vmap.items())):
                wild_up = tuple(
                    replace(
                        r,
                        dist_to_junction=max(-2.0, r.dist_to_junction * 0.5 + 3.0),
                        free_eta=0.5 + 2.0 * (k % 3),
                    )
                    for r in st.upcoming_junctions
                )
                wild[vid] = replace(
                    st,
                    x=st.x + 9.0 * ((-1) ** k),
                    y=st.y - 8.0 * ((-1) ** k),
                    v=max(0.2, 13.0 - st.v),
                    a=-4.0 if k % 2 == 0 else 2.2,
                    upcoming_junctions=wild_up,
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
            assert abs(ca[vid] - cb[vid]) == 0.0, f"I-D1 violation ({mode}) t={t_idx} {vid}"
    assert checked > 0
    assert any(
        abs(out_a[t][vid] - out_b[t][vid]) > 1e-4
        for t in range(21, 45)
        for vid in out_a[t]
        if vid in out_b[t]
    )


def test_id2_empty_edges_zeroes_all_multi_junction_and_y_merge_parents() -> None:
    """I-D2: Under ablation='empty_edges', ALL multi-junction, Y-merge & corridor messages have omega==0."""
    torch.set_num_threads(4)
    torch.manual_seed(19)
    dbn = _CalibratedStubDBN()
    neural_dbn = NeuralDBNUpdater()
    neural_dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()

    for net, specs in (
        (
            _build_short_stub_two_junction_network(stub_len_m=8.0),
            [
                VehicleSpec("v0", 0.0, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
                VehicleSpec("v1", 1.5, "in_W", "out_E", ("in_W", "stub", "out_E"), ("e_in_W", "e_stub", "e_out_E")),
                VehicleSpec("v2", 1.8, "in_SB", "out_NB", ("in_SB", "out_NB"), ("e_in_SB", "e_out_NB")),
            ],
        ),
        (
            _build_y_merge_non_intersection_network(),
            [
                VehicleSpec("v_main", 0.0, "in_main", "out_merged", ("in_main", "out_merged"), ("e_in_main", "e_out_merged")),
                VehicleSpec("v_ramp", 0.0, "in_ramp", "out_merged", ("in_ramp", "out_merged"), ("e_in_ramp", "e_out_merged")),
            ],
        ),
    ):
        sim = TrafficSimulator(net, make_custom_demand(net, specs, duration_s=8.0), signal_mode="none")
        coord_empty = EmergentDBNCoordinator(neural_dbn, pol, mode="meu", ablation="empty_edges")
        coord_cal_empty = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")  # type: ignore[arg-type]
        coord_full = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")  # type: ignore[arg-type]
        coord_empty.reset(net)
        coord_cal_empty.reset(net)
        coord_full.reset(net)

        checked_parents = 0
        action_deltas: list[float] = []
        for _ in range(55):
            v2v = sim.get_v2v_states()
            b_empty = coord_empty.infer_contexts(net, v2v, float(sim.t))
            for ctx in b_empty.contexts.values():
                if len(ctx.parents) > 0:
                    checked_parents += 1
                    assert float(ctx.parent_omegas.max()) == 0.0
                    res = select_meu_action(ctx, net, 0.8, config=MEUConfig())
                    assert res.p_coll_star == 0.0
                    assert res.p_coll_mu == 0.0
            c_empty = coord_cal_empty.act_from_states(net, v2v, float(sim.t))
            c_full = coord_full.act_from_states(net, v2v, float(sim.t))
            for vid in c_empty:
                action_deltas.append(abs(c_full[vid] - c_empty[vid]))
            sim.step(c_full)

        assert checked_parents >= 5
        assert max(action_deltas) > 0.10, f"Expected full DBN to differ from empty_edges on {net.name}!"


def test_meu_rollout_respects_physical_deceleration_on_late_curve_kink() -> None:
    """MEU ego rollout must NEVER teleport speed down to a late movement kink faster than a_min/j_max."""
    pts = [(float(x), 0.0) for x in range(0, 19)] + [(19.5, 1.0), (20.0, 3.0), (20.5, 6.0)]
    mov_path = PolylinePath.from_points(pts, resample_ds=0.25, smooth=False)
    in_lane = ApproachLane("l_in", "e_in", "A", "J", 0, 3.5, 13.89, PolylinePath.from_points([(-30.0, 0.0), (0.0, 0.0)], resample_ds=0.5), is_entry=True)
    out_lane = ApproachLane("l_out", "e_out", "J", "B", 0, 3.5, 13.89, PolylinePath.from_points([(20.5, 6.0), (20.5, 40.0)], resample_ds=0.5), is_exit=True)
    mov = Movement("l_in->l_out", "J", "l_in", "l_out", "e_in", "e_out", "L", 13.89, mov_path)
    net = RoadNetwork(
        name="kink_test",
        junctions={
            "J": Junction("J", (10.0, 1.0), 10.0, ("l_in",), ("l_out",), ("l_in->l_out",), (), is_intersection=True),
            "A": Junction("A", (-30.0, 0.0), 0.0, (), ("l_in",), (), (), is_intersection=False),
            "B": Junction("B", (20.5, 40.0), 0.0, ("l_out",), (), (), (), is_intersection=False),
        },
        lanes={"l_in": in_lane, "l_out": out_lane},
        movements={"l_in->l_out": mov},
        entry_lane_ids=("l_in",),
        exit_lane_ids=("l_out",),
    )
    spec = VehicleSpec("v0", 0.0, "l_in", "l_out", ("l_in", "l_out"), ("e_in", "e_out"))
    sim = TrafficSimulator(net, make_custom_demand(net, [spec]), signal_mode="none")
    for _ in range(30):
        st = sim.get_v2v_states().get("v0")
        if st is not None and st.in_junction and st.v > 6.0:
            ctx = VehicleDBNContext(
                veh_id="v0",
                state=st,
                junction_id="J",
                upcoming_movement=mov,
                ego_feat=np.zeros((EGO_FEAT_DIM,), dtype=np.float32),
                b_A_i=np.full((4,), 0.25, dtype=np.float32),
                b_T_i=np.full((7,), 1.0 / 7.0, dtype=np.float32),
                p_yield_i=0.0,
                parents=(),
                parent_feats=np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32),
                parent_omegas=np.zeros((0,), dtype=np.float32),
            )
            a_cands = np.array([-5.5, -2.0, 0.0, 2.8], dtype=np.float64)
            s_grid, v_grid, _ = _rollout_ego_candidates(ctx, net, a_cands, MEUConfig())
            dv_step0 = (v_grid[1] - v_grid[0]) / 0.10
            assert float(dv_step0.min()) >= st.a_min - 1e-6
            assert float(s_grid[5, -1] - s_grid[5, 0]) > 0.15
            assert float(s_grid[10, -1] - s_grid[10, 0]) > 0.80
            return
        sim.step({"v0": 2.0})
    pytest.fail("Vehicle never entered kink movement at speed > 6.0 m/s.")


def test_meu_causal_in_zone_parent_delay_cannot_unenter_conflict() -> None:
    """When parent is already inside conflict (tau_in_j <= 0), +4.5 s delay must NOT vanish overlap risk."""
    from nextgen.policy.meu import _conflict_parent_risk

    b_t_late = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.95], dtype=np.float32)
    parent = ParentBeliefMessage(
        parent_id="p_in_zone",
        edge_type=EDGE_TYPE_CONFLICT,
        conflict_subtype=CONFLICT_SUBTYPE_CROSSING,
        omega=0.99,
        b_A_j=np.array([0.0, 0.1, 0.4, 0.5], dtype=np.float32),
        b_T_j=b_t_late,
        p_overlap=0.9,
        tau_in_j=-0.4,
        tau_out_j=1.8,
        tau_in_i=0.6,
        tau_out_i=1.9,
        d_enter_i=3.0,
        d_exit_i=10.0,
        v_j_exit=6.0,
        follow_gap_m=0.0,
        follow_v_j=0.0,
        follow_a_j=0.0,
        follow_a_min_j=-5.5,
        follow_v_max_j=13.89,
        feature_vec=np.zeros((PARENT_FEAT_DIM,), dtype=np.float32),
    )
    t_grid = np.concatenate([[0.0], np.cumsum(np.concatenate([np.full(30, 0.10), np.full(25, 0.20)]))])
    s_grid = np.stack([np.minimum(2.0, 2.0 * t_grid), 5.0 * t_grid], axis=1)
    v_grid = np.stack([np.where(2.0 * t_grid < 2.0, 2.0, 0.0), np.full_like(t_grid, 5.0)], axis=1)
    p_risk = _conflict_parent_risk(parent, s_grid, v_grid, v0=5.0, a_min_i=-5.5)
    assert float(p_risk[0]) == 0.0
    assert float(p_risk[1]) > 0.90, f"In-zone delayed parent risk collapsed to {p_risk[1]:.3f}!"


def test_meu_vcap_cache_key_isolated_across_speed_limits_and_geometry() -> None:
    """G1 regression: _movement_static_vcap_profile must never return stale ceilings across speed_limit/lat_mu/geometry."""
    from nextgen.policy.meu import _movement_static_vcap_profile

    net_fast = build_grid_network(1, 1, speed_limit=13.89, name="cache_fast")
    mov_fast = next(m for m in net_fast.movements.values() if m.turn == "L")
    _, vc_fast = _movement_static_vcap_profile(mov_fast, v_max=13.89, a_curve_brk=3.0, mu_lat=0.65)
    assert float(vc_fast.max()) > 6.0

    mov_slow = replace(mov_fast, speed_limit_mps=5.0)
    _, vc_slow = _movement_static_vcap_profile(mov_slow, v_max=13.89, a_curve_brk=3.0, mu_lat=0.65)
    assert float(vc_slow.max()) <= 5.0 + 1e-9

    _, vc_tight = _movement_static_vcap_profile(
        mov_fast, v_max=13.89, a_curve_brk=3.0, mu_lat=0.65, lat_mu_fraction=0.40
    )
    assert float(vc_tight.min()) < float(vc_fast.min()) - 1.0

    net_tight = build_grid_network(1, 1, speed_limit=13.89, junction_half_size=6.0, name="cache_tight")
    mov_tight = net_tight.movements[mov_fast.movement_id]
    _, vc_geom = _movement_static_vcap_profile(mov_tight, v_max=13.89, a_curve_brk=3.0, mu_lat=0.65)
    assert float(vc_geom.min()) < float(vc_fast.min()) - 0.5


# =============================================================================
# 4. End-to-End Kinematic Feasibility Regressions (Phase 2 & ingolstadt7:W0)
# =============================================================================


def test_v22_phase2_val_grid2x3_115_pure_and_meu_kinematic_feasibility() -> None:
    """Verify v2.2 pure & MEU coordinators run cleanly on dense Phase 2 VAL map with strict I-P3 & zero NaNs."""
    torch.set_num_threads(4)
    torch.manual_seed(33)
    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()

    net = ALL_TOPOLOGIES["val_grid2x3_115"].build_network()
    dem = generate_random_demand(net, seed=2015, duration_s=20.0, arrival_rate_veh_per_s=0.80)
    ped = generate_pedestrian_demand(net, seed=2015, duration_s=20.0, arrival_rate_per_junction_s=0.25)

    for mode in ("pure", "meu"):
        sim = TrafficSimulator(
            net, dem, signal_mode="none", pedestrian_cohort=ped, ped_mode="lightless_curb_assertive"
        )
        coord = EmergentDBNCoordinator(dbn, pol, mode=mode, ablation="none")  # type: ignore[arg-type]
        coord.reset(net)
        m = sim.run(coord, max_time_s=30.0)
        assert not m["nan_detected"]
        assert m["teleport_count"] == 0
        assert m["max_v_violation_mps"] <= 1e-6
        assert m["max_a_violation_mps2"] <= 1e-6
        assert m["max_jerk_violation_mps3"] <= 1e-6
        assert m["max_friction_violation_mps2"] <= 1e-6


def test_step5a_ingolstadt7_w0_strict_kinematic_feasibility() -> None:
    """Step 5a: `ingolstadt7:W0` must achieve `max_jerk_violation_mps3 <= 1e-10` and strict I-P3 with v2.2."""
    torch.set_num_threads(4)
    data_root = resolve_artifact_path("data/realworld")
    if not (data_root / "ingolstadt7").exists():
        pytest.skip(f"ingolstadt7 real-world data not found at {data_root}")

    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()
    bundle = load_municipal_benchmark(
        "ingolstadt7",
        data_root=data_root,
        verify_sha256=True,
        ensure_valid_protected_signals=True,
    )
    dem = bundle.windows[0].cohort
    sim = TrafficSimulator(bundle.network, dem, signal_mode="none")
    coord = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord.reset(bundle.network)
    m = sim.run(coord, max_time_s=min(45.0, float(dem.duration_s)))

    assert not m["nan_detected"]
    assert m["max_v_violation_mps"] <= 1e-10
    assert m["max_a_violation_mps2"] <= 1e-10
    assert m["max_jerk_violation_mps3"] <= 1e-10, f"Jerk violation {m['max_jerk_violation_mps3']}"
    assert m["max_friction_violation_mps2"] <= 1e-10
