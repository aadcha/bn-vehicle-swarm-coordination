"""Comprehensive unit & integration tests for ``swarm.env`` (Slice 1: SUMO, Corridors, Sensing, Belief)."""

from __future__ import annotations

import ast
from dataclasses import replace
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from swarm.config import (
    CurbDeliverySpec,
    EmergencyVehicleSpec,
    IncidentSpec,
    ObservationConfig,
    ScenarioConfig,
    WeatherSpec,
    WirelessDropoutBurstSpec,
    load_scenario_config,
)
from swarm.contracts import (
    BeliefTrackerProtocol,
    CorridorSpec,
    DepartedVehicleEvent,
    LiveGodModeAdapterProtocol,
    NoisyVehicleObservation,
    ObservationBatch,
    SimulationAdapterProtocol,
    SwarmControlAction,
    V2XPacket,
)
from swarm.env import (
    CityBeliefTracker,
    OSM_CITY_SPECS,
    SumoSimulationAdapter,
    generate_episode_routes,
    load_or_build_topology,
)
from swarm.env.sumo_adapter import _obb_overlap_2d
from swarm.logging_utils import (
    CausalityFirewallError,
    ConfigValidationError,
    RoutingIntegrityError,
    SimulationLifecycleError,
    TopologyIntegrityError,
    require_psd_covariance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _passive_action(
    sim_time: float,
    *,
    tls_desired_greens: dict[str, set[int]] | None = None,
    broadcast_edge_costs: dict[str, float] | None = None,
    v2x_polls: tuple[str, ...] = (),
) -> SwarmControlAction:
    return SwarmControlAction(
        sim_time=sim_time,
        target_speeds={},
        post_safety_accels={},
        modes={},
        tls_desired_greens=tls_desired_greens,
        broadcast_edge_costs=broadcast_edge_costs,
        reroute_hysteresis_s=1.0,
        v2x_polls=v2x_polls,
    )


def test_all_five_scenario_jsons_and_topologies() -> None:
    expected = {
        "grid3x3_nominal": ("grid3x3", 48, 9, False),
        "grid3x3_rush_asymmetric": ("grid3x3", 48, 9, False),
        "grid3x3_noisy_dropout": ("grid3x3", 48, 9, False),
        "grid4x4_incident": ("grid4x4", 80, 16, True),
        "osm_palo_alto_rush": ("palo_alto_clean", 355, 26, True),
    }

    for scen_name, (net_id, exp_corrs, exp_tls, exp_ood) in expected.items():
        scen_path = REPO_ROOT / "configs" / "scenarios" / f"{scen_name}.json"
        cfg = load_scenario_config(scen_path, repo_root=REPO_ROOT)
        assert cfg.scenario_id == scen_name
        assert cfg.network_id == net_id
        assert cfg.warmup_duration_s == 60.0
        assert cfg.cohort_end_s == 300.0
        assert 180.0 <= cfg.drain_duration_s <= 240.0
        assert cfg.is_ood_regime is exp_ood

        topo = load_or_build_topology(cfg, repo_root=REPO_ROOT)
        assert len(topo.corridors) == exp_corrs
        tls_juncs = [j for j in topo.junctions.values() if j.tls_id is not None]
        assert len(tls_juncs) == exp_tls

        if scen_name == "grid4x4_incident":
            assert len(cfg.incidents) >= 1
            for eid in cfg.incidents[0].edge_ids:
                assert eid in topo.edge_to_corridor
        if scen_name == "osm_palo_alto_rush":
            assert topo.poly_xml_path is not None
            assert Path(topo.poly_xml_path).is_file()


def test_corridor_trunk_pocket_merging_and_turn_sorting() -> None:
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)
    topo = load_or_build_topology(cfg, repo_root=REPO_ROOT)

    # Interior block A0 -> A1 (150m center-to-center minus 2x16m intersection footprints = 118m)
    spec = topo.corridors["A0A1"]
    assert spec.edges == ("A0A1", "A0A1.105.00")
    assert len(spec.edge_offsets_m) == 2
    assert spec.edge_offsets_m[0] == pytest.approx(0.0)
    assert spec.edge_offsets_m[1] == pytest.approx(89.0, abs=5.0)
    assert spec.length_m == pytest.approx(118.0, abs=5.0)
    assert topo.edge_to_corridor["A0A1"] == "A0A1"
    assert topo.edge_to_corridor["A0A1.105.00"] == "A0A1"

    for c_spec in topo.corridors.values():
        angles = [t.angle_rad for t in c_spec.turn_options]
        assert angles == sorted(angles), f"Unsorted turn_options on {c_spec.corridor_id}: {angles}"
        if not c_spec.is_exit_fringe:
            assert len(c_spec.turn_options) >= 1


def test_junction_foe_matrices_grid3x3_and_palo_alto() -> None:
    for scen_file in ("grid3x3_nominal.json", "osm_palo_alto_rush.json"):
        cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / scen_file, repo_root=REPO_ROOT)
        topo = load_or_build_topology(cfg, repo_root=REPO_ROOT)

        signalized = [j for j in topo.junctions.values() if j.tls_id is not None]
        assert len(signalized) >= 9
        has_nontrivial_conflict = False
        for junc in signalized:
            fmat = junc.tls_link_foe_matrix
            rmat = junc.req_foe_matrix
            assert fmat.shape == (junc.num_tls_links, junc.num_tls_links)
            assert np.array_equal(fmat, fmat.T)
            assert not np.any(np.diag(fmat))
            assert np.array_equal(rmat, rmat.T)
            assert not np.any(np.diag(rmat))
            if bool(fmat.any()):
                has_nontrivial_conflict = True
        assert has_nontrivial_conflict

    # Verify crossing straight corridors conflict at central intersection B1 on grid3x3
    grid_cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)
    grid_topo = load_or_build_topology(grid_cfg, repo_root=REPO_ROOT)
    # B0B1 goes South->North through B1 to B1B2; A1B1 goes West->East through B1 to B1C1
    sn_thru = next(t for t in grid_topo.corridors["B0B1"].turn_options if t.to_corridor == "B1B2")
    we_thru = next(t for t in grid_topo.corridors["A1B1"].turn_options if t.to_corridor == "B1C1")
    assert grid_topo.turn_conflict("B1", sn_thru, we_thru) is True
    assert grid_topo.turn_conflict("B1", sn_thru, sn_thru) is False


def test_boundary_lock_a_fail_loud_topology_integrity(tmp_path: Path) -> None:
    # 1. Direct CorridorSpec Boundary Lock A violation
    with pytest.raises(TopologyIntegrityError):
        CorridorSpec(
            corridor_id="broken_interior",
            edges=("e0",),
            edge_offsets_m=(0.0,),
            from_junction="J0",
            to_junction="J1",
            length_m=100.0,
            base_lanes=2,
            speed_limit_mps=13.89,
            turn_options=(),
            is_entry_fringe=False,
            is_exit_fringe=False,
        )

    # 2. Missing <request> foe entries on multi-approach junction in XML must fail loudly
    src_net = REPO_ROOT / "configs" / "networks" / "grid3x3.net.xml"
    broken_net = tmp_path / "broken_no_requests.net.xml"
    tree = ET.parse(src_net)
    root = tree.getroot()
    for j_elem in root.findall("junction"):
        if j_elem.attrib.get("id") == "B1":
            for req in list(j_elem.findall("request")):
                j_elem.remove(req)
    tree.write(broken_net, encoding="utf-8", xml_declaration=True)

    with pytest.raises(TopologyIntegrityError):
        load_or_build_topology(broken_net, network_id="broken_grid")


def test_deterministic_seeded_route_generation(tmp_path: Path) -> None:
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)
    topo = load_or_build_topology(cfg, repo_root=REPO_ROOT)

    rou_a, sched_a = generate_episode_routes(cfg, 1000, tmp_path / "a", topology=topo, repo_root=REPO_ROOT)
    rou_b, sched_b = generate_episode_routes(cfg, 1000, tmp_path / "b", topology=topo, repo_root=REPO_ROOT)
    rou_c, sched_c = generate_episode_routes(cfg, 1001, tmp_path / "c", topology=topo, repo_root=REPO_ROOT)

    assert sched_a == sched_b
    assert sched_a != sched_c
    # Compare parsed vehicle route chains ignoring timestamp header comments written by duarouter
    vehs_a = [(el.attrib["id"], el.attrib["depart"], el.find("route").attrib["edges"]) for el in ET.parse(rou_a).getroot().findall("vehicle")]  # type: ignore[union-attr]
    vehs_b = [(el.attrib["id"], el.attrib["depart"], el.find("route").attrib["edges"]) for el in ET.parse(rou_b).getroot().findall("vehicle")]  # type: ignore[union-attr]
    vehs_c = [(el.attrib["id"], el.attrib["depart"], el.find("route").attrib["edges"]) for el in ET.parse(rou_c).getroot().findall("vehicle")]  # type: ignore[union-attr]
    assert vehs_a == vehs_b
    assert vehs_a != vehs_c


def test_belief_tracker_protocol_oosm_lag_and_stopped_deadzone() -> None:
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)
    topo = load_or_build_topology(cfg, repo_root=REPO_ROOT)
    obs_cfg = ObservationConfig()

    tracker_fresh = CityBeliefTracker(topo, obs_cfg)
    tracker_lagged = CityBeliefTracker(topo, obs_cfg)
    assert isinstance(tracker_fresh, BeliefTrackerProtocol)

    cid = "A0A1"
    entry_edge = topo.corridors[cid].edges[0]
    k_turns = len(topo.corridors[cid].turn_options)
    uniform_like = tuple(1.0 / k_turns for _ in range(k_turns))
    open_lanes = {e: 2 for c in topo.corridors.values() for e in c.edges}

    # Initialize both trackers identically at t = 8.5s with a radar sighting
    init_batch = ObservationBatch(
        sim_time=8.5,
        dt=0.5,
        active_veh_ids=("veh_0",),
        departed=(
            DepartedVehicleEvent(
                veh_id="veh_0",
                entry_sim_time=8.5,
                entry_edge_id=entry_edge,
                entry_lane_index=0,
                length_m=4.5,
                width_m=1.85,
            ),
        ),
        arrived_veh_ids=(),
        radar_obs=(
            NoisyVehicleObservation(
                veh_id="veh_0",
                obs_time=8.5,
                edge_id=entry_edge,
                corridor_id=cid,
                in_junction_id=None,
                lane_index=0,
                noisy_corridor_pos_m=40.0,
                noisy_speed_mps=10.0,
                pos_noise_std=1.2,
                speed_noise_std=0.45,
                turn_likelihood=uniform_like,
                noisy_leader_gap_m=None,
                noisy_leader_speed_mps=None,
                leader_id=None,
            ),
        ),
        v2x_packets=(),
        open_lanes_by_edge=open_lanes,
        tls_states={},
    )
    tracker_fresh.observe(init_batch)
    tracker_lagged.observe(init_batch)

    for _ in range(3):
        tracker_fresh.predict(0.5, {"veh_0": 0.0})
        tracker_lagged.predict(0.5, {"veh_0": 0.0})

    # At t = 10.0s: tracker_fresh receives zero-lag V2X (sent=10.0), tracker_lagged receives OOSM V2X (sent=8.5, lag=1.5s)
    pkt_zero_lag = V2XPacket(
        veh_id="veh_0",
        sent_time=10.0,
        received_time=10.0,
        edge_id=entry_edge,
        corridor_id=cid,
        lane_index=0,
        noisy_corridor_pos_m=55.0,
        noisy_speed_mps=10.0,
        pos_noise_std=0.30,
        speed_noise_std=0.12,
        turn_likelihood=uniform_like,
    )
    pkt_oosm_lag = replace(pkt_zero_lag, sent_time=8.5, noisy_corridor_pos_m=40.0)

    state_zero = tracker_fresh.observe(
        ObservationBatch(
            sim_time=10.0,
            dt=0.5,
            active_veh_ids=("veh_0",),
            departed=(),
            arrived_veh_ids=(),
            radar_obs=(),
            v2x_packets=(pkt_zero_lag,),
            open_lanes_by_edge=open_lanes,
            tls_states={},
        )
    )
    state_lag = tracker_lagged.observe(
        ObservationBatch(
            sim_time=10.0,
            dt=0.5,
            active_veh_ids=("veh_0",),
            departed=(),
            arrived_veh_ids=(),
            radar_obs=(),
            v2x_packets=(pkt_oosm_lag,),
            open_lanes_by_edge=open_lanes,
            tls_states={},
        )
    )

    cov_zero = state_zero.vehicles["veh_0"].cov_2x2
    cov_lag = state_lag.vehicles["veh_0"].cov_2x2
    require_psd_covariance(cov_zero, "cov_zero")
    require_psd_covariance(cov_lag, "cov_lag")
    assert float(np.trace(cov_lag)) > float(np.trace(cov_zero))
    assert float(cov_lag[0, 0]) > float(cov_zero[0, 0])
    assert state_lag.vehicles["veh_0"].obs_age_s == pytest.approx(1.5)

    # Stopped-queue deadzone check: v = 0.0 < 0.15 and accel <= 0 => zero forward creep across 20 dropout steps
    stopped_tracker = CityBeliefTracker(topo, obs_cfg)
    stopped_obs = ObservationBatch(
        sim_time=1.0,
        dt=0.5,
        active_veh_ids=("veh_stop",),
        departed=(
            DepartedVehicleEvent(
                veh_id="veh_stop",
                entry_sim_time=1.0,
                entry_edge_id=entry_edge,
                entry_lane_index=0,
                length_m=4.5,
                width_m=1.85,
            ),
        ),
        arrived_veh_ids=(),
        radar_obs=(
            NoisyVehicleObservation(
                veh_id="veh_stop",
                obs_time=1.0,
                edge_id=entry_edge,
                corridor_id=cid,
                in_junction_id=None,
                lane_index=0,
                noisy_corridor_pos_m=80.0,
                noisy_speed_mps=0.0,
                pos_noise_std=0.05,
                speed_noise_std=0.05,
                turn_likelihood=uniform_like,
                noisy_leader_gap_m=None,
                noisy_leader_speed_mps=None,
                leader_id=None,
            ),
        ),
        v2x_packets=(),
        open_lanes_by_edge=open_lanes,
        tls_states={},
    )
    b0 = stopped_tracker.observe(stopped_obs)
    pos_init = b0.vehicles["veh_stop"].mean_s_m
    prev_trace = float(np.trace(b0.vehicles["veh_stop"].cov_2x2))

    t_cur = 1.0
    for _ in range(20):
        stopped_tracker.predict(0.5, {"veh_stop": 0.0})
        t_cur += 0.5
        b_next = stopped_tracker.observe(
            ObservationBatch(
                sim_time=t_cur,
                dt=0.5,
                active_veh_ids=("veh_stop",),
                departed=(),
                arrived_veh_ids=(),
                radar_obs=(),
                v2x_packets=(),
                open_lanes_by_edge=open_lanes,
                tls_states={},
            )
        )
        vb = b_next.vehicles["veh_stop"]
        assert vb.mean_v_mps == pytest.approx(0.0)
        assert vb.mean_s_m == pytest.approx(pos_init, abs=1e-9)
        cur_trace = float(np.trace(vb.cov_2x2))
        assert cur_trace > prev_trace
        prev_trace = cur_trace

    # CausalityFirewallError when DepartedVehicleEvent leaks non-current entry_sim_time
    with pytest.raises(CausalityFirewallError):
        stopped_tracker.observe(
            ObservationBatch(
                sim_time=25.0,
                dt=0.5,
                active_veh_ids=("veh_leak",),
                departed=(
                    DepartedVehicleEvent(
                        veh_id="veh_leak",
                        entry_sim_time=21.5,  # != 25.0
                        entry_edge_id=entry_edge,
                        entry_lane_index=0,
                        length_m=4.5,
                        width_m=1.85,
                    ),
                ),
                arrived_veh_ids=(),
                radar_obs=(),
                v2x_packets=(),
                open_lanes_by_edge=open_lanes,
                tls_states={},
            )
        )


def test_libsumo_bit_identical_determinism_and_protocol(tmp_path: Path) -> None:
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)

    def _run_trace(seed: int, sub: str) -> tuple[list[tuple[str, ...]], list[tuple[float, ...]], object]:
        active_seq: list[tuple[str, ...]] = []
        radar_seq: list[tuple[float, ...]] = []
        with SumoSimulationAdapter(cfg, seed=seed, work_dir=tmp_path / sub, repo_root=REPO_ROOT) as adapter:
            assert isinstance(adapter, SimulationAdapterProtocol)
            obs, gt = adapter.reset(seed=seed)
            for _ in range(45):
                polls = obs.active_veh_ids[:2]
                obs, gt = adapter.step(_passive_action(obs.sim_time, v2x_polls=polls))
                active_seq.append(obs.active_veh_ids)
                radar_seq.append(tuple(round(r.noisy_corridor_pos_m, 8) for r in obs.radar_obs))
                assert gt.collisions == 0
                assert gt.teleports == 0
            metrics = adapter.compute_episode_metrics()
        return active_seq, radar_seq, metrics

    act_1, rad_1, m_1 = _run_trace(1005, "det_1")
    act_2, rad_2, m_2 = _run_trace(1005, "det_2")
    act_3, rad_3, _ = _run_trace(1006, "det_3")

    assert act_1 == act_2
    assert rad_1 == rad_2
    assert (act_1, rad_1) != (act_3, rad_3)
    assert m_1.cohort_size > 0  # type: ignore[attr-defined]
    assert (
        m_1.cohort_completed_count + m_1.cohort_unfinished_count + m_1.cohort_undeparted_count  # type: ignore[attr-defined]
        == m_1.cohort_size  # type: ignore[attr-defined]
    )
    assert m_1.config_sha256 == m_2.config_sha256  # type: ignore[attr-defined]
    assert m_1.net_xml_sha256 == m_2.net_xml_sha256  # type: ignore[attr-defined]


def test_yellow_clearance_guard_zero_emergency_stops_and_conflict_rejection(tmp_path: Path) -> None:
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)

    with SumoSimulationAdapter(cfg, seed=1010, work_dir=tmp_path / "yguard", repo_root=REPO_ROOT) as adapter:
        obs, _ = adapter.reset(seed=1010)
        topo = adapter.topology

        # Precompute two mutually conflicting singleton link sets per TLS junction
        phase_a: dict[str, set[int]] = {}
        phase_b: dict[str, set[int]] = {}
        conflicting_pair_sample: tuple[str, set[int]] | None = None

        for junc in topo.junctions.values():
            if junc.tls_id is None:
                continue
            fmat = junc.tls_link_foe_matrix
            found = False
            for l1 in range(junc.num_tls_links):
                for l2 in range(l1 + 1, junc.num_tls_links):
                    if bool(fmat[l1, l2]):
                        phase_a[junc.tls_id] = {l1}
                        phase_b[junc.tls_id] = {l2}
                        if conflicting_pair_sample is None:
                            conflicting_pair_sample = (junc.tls_id, {l1, l2})
                        found = True
                        break
                if found:
                    break

        assert conflicting_pair_sample is not None

        # Verify simultaneous conflicting green request raises TopologyIntegrityError immediately
        bad_tls, bad_pair = conflicting_pair_sample
        with pytest.raises(TopologyIntegrityError):
            adapter.step(_passive_action(obs.sim_time, tls_desired_greens={bad_tls: bad_pair}))

        # Adversarially flip desired conflicting phases every 0.5s across 70 steps
        prev_states = dict(obs.tls_states)
        yellow_run_len: dict[tuple[str, int], int] = {}

        for step_i in range(70):
            desired = phase_a if (step_i % 2 == 0) else phase_b
            obs, gt = adapter.step(_passive_action(obs.sim_time, tls_desired_greens=desired))
            assert gt.collisions == 0
            assert gt.teleports == 0
            assert gt.emergency_stops == 0

            for tls_id, cur_ryg in obs.tls_states.items():
                prev_ryg = prev_states[tls_id]
                junc = next(j for j in topo.junctions.values() if j.tls_id == tls_id)
                fmat = junc.tls_link_foe_matrix

                for idx, (p_ch, c_ch) in enumerate(zip(prev_ryg, cur_ryg, strict=True)):
                    # Never jump directly from Green ('G'/'g') to Red ('r') without Yellow ('y')!
                    assert not (p_ch in ("G", "g") and c_ch == "r"), (
                        f"Illegal direct G->r jump at {tls_id}[{idx}] on step {step_i}"
                    )
                    if c_ch in ("y", "Y"):
                        yellow_run_len[(tls_id, idx)] = yellow_run_len.get((tls_id, idx), 0) + 1
                    elif p_ch in ("y", "Y") and c_ch == "r":
                        # Completed yellow clearance must have lasted >= 6 steps (3.0s at dt=0.5s)
                        assert yellow_run_len.get((tls_id, idx), 0) >= 6
                        yellow_run_len[(tls_id, idx)] = 0

                # Verify no two conflicting links are simultaneously green
                green_indices = [i for i, ch in enumerate(cur_ryg) if ch in ("G", "g")]
                for i_pos, g1 in enumerate(green_indices):
                    for g2 in green_indices[i_pos + 1 :]:
                        assert not bool(fmat[g1, g2]), (
                            f"Simultaneous conflicting greens ({g1}, {g2}) at {tls_id}"
                        )
            prev_states = dict(obs.tls_states)


def test_mid_episode_incident_and_onboard_rerouter_and_route_guard(tmp_path: Path) -> None:
    base_cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid4x4_incident.json", repo_root=REPO_ROOT
    )
    short_inc_cfg = replace(
        base_cfg,
        demand_rate_veh_per_s=2.4,
        incidents=(
            IncidentSpec(
                edge_ids=("B1C1", "B2C2"),
                start_time_s=2.0,
                end_time_s=5.0,
                closed_lane_indices=(0,),
                reduced_speed_mps=4.5,
            ),
        ),
    )

    with SumoSimulationAdapter(short_inc_cfg, seed=1012, work_dir=tmp_path / "inc", repo_root=REPO_ROOT) as adapter:
        obs, _ = adapter.reset(seed=1012)
        # At t = 0.5s (< 2.0s), both lanes are open
        assert obs.open_lanes_by_edge["B1C1"] == 2

        saw_closed = False
        saw_reopened = False
        total_reroutes = 0

        for _ in range(35):
            # Broadcast heavy congestion cost on central edges to trigger onboard Dijkstra detours
            costs: dict[str, float] | None = None
            if obs.sim_time >= 6.0:
                costs = {"B1C1": 600.0, "B2C2": 600.0, "B1B2": 600.0, "C1C2": 600.0}
                # Also penalize each active vehicle's immediate next corridor edge to ensure a detour exists
                for vid in obs.active_veh_ids[:6]:
                    for robs in obs.radar_obs:
                        if robs.veh_id == vid:
                            for opt in adapter.topology.corridors[robs.corridor_id].turn_options:
                                costs[opt.to_edge] = 800.0
                                break

            obs, gt = adapter.step(_passive_action(obs.sim_time, broadcast_edge_costs=costs))
            total_reroutes += gt.reroutes_applied
            if 2.0 <= obs.sim_time < 5.0:
                assert obs.open_lanes_by_edge["B1C1"] == 1
                assert obs.open_lanes_by_edge["B2C2"] == 1
                saw_closed = True
            elif obs.sim_time >= 5.0:
                assert obs.open_lanes_by_edge["B1C1"] == 2
                assert obs.open_lanes_by_edge["B2C2"] == 2
                saw_reopened = True

        assert saw_closed and saw_reopened
        assert total_reroutes >= 1

        # Direct disconnected route validation guard must raise RoutingIntegrityError (never pass silently!)
        normal_veh = next(
            rv for rv in gt.raw_vehicles if not rv.road_id.startswith(":") and len(rv.route_edges) >= 2
        )
        with pytest.raises(RoutingIntegrityError):
            adapter.validate_and_apply_route(
                normal_veh.veh_id,
                [normal_veh.road_id, "NON_EXISTENT_EDGE", normal_veh.route_goal],
            )


def test_grid4x4_incident_onset_active_window_and_clearance_regression(tmp_path: Path) -> None:
    """Verify grid4x4_incident preserves turn-pocket connectivity across t=120s onset -> t=260s clearance."""
    base_cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid4x4_incident.json", repo_root=REPO_ROOT
    )
    # Run through t = 268.0s covering pre-incident (<120s), onset (120s), active window, and clearance (260s+)
    inc_cfg = replace(base_cfg, cohort_duration_s=198.0, drain_duration_s=10.0)

    with SumoSimulationAdapter(inc_cfg, seed=3000, work_dir=tmp_path / "inc_full", repo_root=REPO_ROOT) as adapter:
        obs, gt = adapter.reset(seed=3000)
        curb_b1c1 = f"B1C1_{adapter._resolve_passenger_lane_index('B1C1', 0)}"
        curb_b2c2 = f"B2C2_{adapter._resolve_passenger_lane_index('B2C2', 0)}"
        base_b1c1_spd = adapter._base_lane_max_speed[curb_b1c1]
        base_b2c2_spd = adapter._base_lane_max_speed[curb_b2c2]
        assert base_b1c1_spd > 13.0

        saw_pre_incident = False
        saw_incident_onset = False
        saw_active_mid = False
        saw_cleared = False

        while obs.sim_time < 268.0:
            # Broadcast elevated congestion costs on incident edges during active window to exercise live rerouting
            b_costs = {"B1C1": 180.0, "B2C2": 180.0} if 120.0 <= obs.sim_time < 260.0 else None
            obs, gt = adapter.step(_passive_action(obs.sim_time, broadcast_edge_costs=b_costs))
            assert gt.collisions == 0
            assert gt.teleports == 0

            if obs.sim_time < 120.0:
                assert obs.open_lanes_by_edge["B1C1"] == 2
                assert obs.open_lanes_by_edge["B2C2"] == 2
                assert float(adapter._conn.lane.getMaxSpeed(curb_b1c1)) == pytest.approx(base_b1c1_spd)
                saw_pre_incident = True
            elif 120.0 <= obs.sim_time < 260.0:
                if math.isclose(obs.sim_time, 120.0, abs_tol=1e-6):
                    saw_incident_onset = True
                if obs.sim_time >= 180.0:
                    saw_active_mid = True
                assert obs.open_lanes_by_edge["B1C1"] == 1
                assert obs.open_lanes_by_edge["B2C2"] == 1
                # Sidewalk stays pedestrian-only; exclusive right-turn pockets (B0B1.105.00 -> curb_b1c1) stay connected
                assert "passenger" in adapter._conn.lane.getDisallowed("B1C1_0")
                assert "passenger" not in adapter._conn.lane.getDisallowed(curb_b1c1)
                assert "passenger" not in adapter._conn.lane.getDisallowed(curb_b2c2)
                assert float(adapter._conn.lane.getMaxSpeed(curb_b1c1)) == pytest.approx(4.5)
                assert float(adapter._conn.lane.getMaxSpeed(curb_b2c2)) == pytest.approx(4.5)
            else:
                assert obs.open_lanes_by_edge["B1C1"] == 2
                assert obs.open_lanes_by_edge["B2C2"] == 2
                assert float(adapter._conn.lane.getMaxSpeed(curb_b1c1)) == pytest.approx(base_b1c1_spd)
                assert float(adapter._conn.lane.getMaxSpeed(curb_b2c2)) == pytest.approx(base_b2c2_spd)
                saw_cleared = True

        assert saw_pre_incident and saw_incident_onset and saw_active_mid and saw_cleared


def test_fail_loud_lifecycle_backend_and_ast_firewall(tmp_path: Path) -> None:
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)

    # 1. Invalid backend rejected immediately
    with pytest.raises(ConfigValidationError):
        ScenarioConfig(
            scenario_id="bad_backend",
            network_id="grid3x3",
            net_xml_path=cfg.net_xml_path,
            sumo_backend="invalid_sim",  # type: ignore[arg-type]
        )

    adapter1 = SumoSimulationAdapter(cfg, seed=1000, work_dir=tmp_path / "lc1", repo_root=REPO_ROOT)
    # 2. step() before reset() fails loudly
    with pytest.raises(SimulationLifecycleError):
        adapter1.step(_passive_action(0.5))

    adapter1.start(seed=1000)
    try:
        # 3. Double start() on active instance fails loudly
        with pytest.raises(SimulationLifecycleError):
            adapter1.start(seed=1000)

        # 4. Concurrent second libsumo instance fails loudly
        adapter2 = SumoSimulationAdapter(cfg, seed=1001, work_dir=tmp_path / "lc2", repo_root=REPO_ROOT)
        with pytest.raises(SimulationLifecycleError):
            adapter2.reset(seed=1001)
    finally:
        adapter1.close()

    # 5. Static AST check across all swarm/env/*.py files enforcing Boundary Lock C
    env_dir = REPO_ROOT / "swarm" / "env"
    forbidden_outside_adapter = {
        "libsumo",
        "traci",
        "VehicleRawTelemetry",
        "PedestrianRawTelemetry",
        "GroundTruthStepRecord",
        "EpisodeMetrics",
    }
    strict_belief_obs_files = {"observations.py", "belief.py"}

    for py_file in sorted(env_dir.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        for node in ast.walk(tree):
            # Zero nan_to_num or weights_only=False anywhere
            if isinstance(node, ast.Attribute) and node.attr == "nan_to_num":
                pytest.fail(f"Forbidden nan_to_num in {py_file}")
            if isinstance(node, ast.Name) and node.id == "nan_to_num":
                pytest.fail(f"Forbidden nan_to_num in {py_file}")
            if isinstance(node, ast.keyword) and node.arg == "weights_only":
                if isinstance(node.value, ast.Constant) and node.value.value is False:
                    pytest.fail(f"Forbidden weights_only=False in {py_file}")

            # Zero bare except or silent except: pass / continue
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except prohibited in {py_file}:{node.lineno}"
                for stmt in node.body:
                    assert not isinstance(stmt, (ast.Pass, ast.Continue)), (
                        f"Silent except pass/continue prohibited in {py_file}:{node.lineno}"
                    )

            # Firewall check on non-adapter modules
            if py_file.name != "sumo_adapter.py":
                extra_forbidden = {"sumolib"} if py_file.name in strict_belief_obs_files else set()
                disallowed_set = forbidden_outside_adapter | extra_forbidden
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        assert root_mod not in disallowed_set, (
                            f"Forbidden import {alias.name!r} in {py_file}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        root_mod = node.module.split(".")[0]
                        assert root_mod not in ({"libsumo", "traci"} | extra_forbidden), (
                            f"Forbidden from-import {node.module!r} in {py_file}"
                        )
                    for alias in node.names:
                        assert alias.name not in disallowed_set, (
                            f"Forbidden symbol {alias.name!r} imported in {py_file}"
                        )


def test_palo_alto_osm_rollout_and_fixed_vs_actuated_tls(tmp_path: Path) -> None:
    # 1. Real-world Downtown Palo Alto OSM end-to-end adapter -> CityBeliefTracker loop
    pa_cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "osm_palo_alto_rush.json", repo_root=REPO_ROOT
    )
    with SumoSimulationAdapter(pa_cfg, seed=1015, work_dir=tmp_path / "pa", repo_root=REPO_ROOT) as adapter:
        tracker = CityBeliefTracker(adapter.topology, pa_cfg.observation)
        obs, gt = adapter.reset(seed=1015)
        belief = tracker.observe(obs)
        for _ in range(90):
            tracker.predict(obs.dt, {}, v2x_polled_ids=(), sim_time=obs.sim_time)
            obs, gt = adapter.step(_passive_action(obs.sim_time, v2x_polls=obs.active_veh_ids[:3]))
            belief = tracker.observe(obs)
            assert gt.collisions == 0
            assert gt.teleports == 0
        assert len(belief.vehicles) == len(obs.active_veh_ids)
        assert len(belief.corridors) == 355
        pa_metrics = adapter.compute_episode_metrics()
        assert pa_metrics.cohort_size > 0
        assert math.isfinite(pa_metrics.cohort_mean_total_delay_s)

    # 2. Verify fixed_signal ('fixed' static program) and actuated_signal ('0' gap-actuated program)
    # diverge under asymmetric rush demand when tls_desired_greens=None
    rush_cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid3x3_rush_asymmetric.json", repo_root=REPO_ROOT
    )
    tls_trace_fixed: list[dict[str, str]] = []
    tls_trace_actuated: list[dict[str, str]] = []

    with SumoSimulationAdapter(
        rush_cfg, policy_name="fixed_signal", seed=1020, work_dir=tmp_path / "fix", repo_root=REPO_ROOT
    ) as ad_fix:
        obs_f, _ = ad_fix.reset(seed=1020)
        for _ in range(90):
            obs_f, _ = ad_fix.step(_passive_action(obs_f.sim_time))
            tls_trace_fixed.append(obs_f.tls_states)

    with SumoSimulationAdapter(
        rush_cfg, policy_name="actuated_signal", seed=1020, work_dir=tmp_path / "act", repo_root=REPO_ROOT
    ) as ad_act:
        obs_a, _ = ad_act.reset(seed=1020)
        for _ in range(90):
            obs_a, _ = ad_act.step(_passive_action(obs_a.sim_time))
            tls_trace_actuated.append(obs_a.tls_states)

    assert tls_trace_fixed != tls_trace_actuated



def _all_conflict_cells(topo: object) -> list[object]:
    return [cell for j in topo.junctions.values() for cell in j.conflict_cells]  # type: ignore[attr-defined]


def test_multi_city_osm_and_unregulated_topologies_and_scenario_suite() -> None:
    """Verify all 17 scenario JSONs, multi-city ID vs Zero-Shot OOD split, 4 OSM cities, and 6 unregulated nets."""
    scen_files = sorted((REPO_ROOT / "configs" / "scenarios").glob("*.json"))
    assert len(scen_files) >= 17

    seen_regimes: set[str] = set()
    seen_cities: set[str] = set()
    id_prefixes = ("grid3x3_", "cambridge_harvard_", "manhattan_village_")
    ood_prefixes = ("grid4x4_", "osm_palo_alto_", "palo_alto_", "sf_fidi_")
    for scen_path in scen_files:
        cfg = load_scenario_config(scen_path, repo_root=REPO_ROOT)
        seen_regimes.add(cfg.traffic_regime)
        seen_cities.add(cfg.network_id)
        if cfg.scenario_id.startswith(id_prefixes):
            assert cfg.is_ood_regime is False, f"Expected ID scenario {cfg.scenario_id!r} to have is_ood_regime=False"
        elif cfg.scenario_id.startswith(ood_prefixes):
            assert cfg.is_ood_regime is True, f"Expected Zero-Shot OOD scenario {cfg.scenario_id!r} to have is_ood_regime=True"
        topo = load_or_build_topology(cfg, repo_root=REPO_ROOT)
        assert len(topo.corridors) >= 40
        assert len(_all_conflict_cells(topo)) >= 100

    assert seen_regimes == {"pure_av_no_peds", "pure_av_with_peds", "mixed_human_av_peds"}

    # Verify all 4 real OpenStreetMap cities have 3D building footprints, sidewalks, and crosswalks
    assert set(OSM_CITY_SPECS) >= {"palo_alto", "sf_fidi", "cambridge_harvard", "manhattan_village"}
    for city_spec in OSM_CITY_SPECS.values():
        reg_path = REPO_ROOT / "configs" / "networks" / f"{city_spec.net_stem}.net.xml"
        unreg_path = REPO_ROOT / "configs" / "networks" / f"{city_spec.unregulated_net_stem}.net.xml"
        poly_path = REPO_ROOT / "configs" / "networks" / f"{city_spec.poly_stem}.poly.xml"
        assert reg_path.is_file()
        assert unreg_path.is_file()
        assert poly_path.is_file()

        poly_root = ET.parse(poly_path).getroot()
        assert len(poly_root.findall("poly")) >= 50

        topo_reg = load_or_build_topology(reg_path, network_id=city_spec.net_stem, poly_xml_path=poly_path)
        assert any(c.has_sidewalk for c in topo_reg.corridors.values())
        assert len(topo_reg.crosswalks) >= 100
        assert len([j for j in topo_reg.junctions.values() if j.tls_id is not None]) >= 10

    # Acute diagonal / irregular crossing geometry on SF Market St and Cambridge Harvard Sq
    for skewed_net_id, skewed_file in (
        ("sf_fidi_unregulated", "sf_fidi_unregulated.net.xml"),
        ("cambridge_harvard_unregulated", "cambridge_harvard_unregulated.net.xml"),
    ):
        topo_skew = load_or_build_topology(
            REPO_ROOT / "configs" / "networks" / skewed_file,
            network_id=skewed_net_id,
        )
        non_ortho = [
            cell
            for j in topo_skew.junctions.values()
            for cell in j.conflict_cells
            if not cell.is_merge and 0.25 < abs(cell.crossing_angle_rad) < 1.30
        ]
        assert len(non_ortho) >= 5, f"Expected acute diagonal crossing cells in {skewed_net_id}"

    # Verify all 6 unregulated .net.xml variants contain ZERO traffic lights and ZERO stop signs
    unreg_nets = (
        ("grid3x3_unregulated", "grid3x3_unregulated.net.xml"),
        ("grid4x4_unregulated", "grid4x4_unregulated.net.xml"),
        ("palo_alto_unregulated", "palo_alto_unregulated.net.xml"),
        ("sf_fidi_unregulated", "sf_fidi_unregulated.net.xml"),
        ("cambridge_harvard_unregulated", "cambridge_harvard_unregulated.net.xml"),
        ("manhattan_village_unregulated", "manhattan_village_unregulated.net.xml"),
    )
    forbidden_junc_types = {"traffic_light", "traffic_light_unregulated", "traffic_light_right_on_red", "allway_stop", "priority_stop"}
    for net_id, fname in unreg_nets:
        net_path = REPO_ROOT / "configs" / "networks" / fname
        root = ET.parse(net_path).getroot()
        assert len(root.findall("tlLogic")) == 0, f"Found tlLogic in {fname}"
        for j_el in root.findall("junction"):
            jtype = j_el.attrib.get("type", "")
            assert jtype not in forbidden_junc_types, f"Forbidden regulated junction type {jtype!r} in {fname}"

        topo_u = load_or_build_topology(net_path, network_id=net_id)
        assert all(j.tls_id is None for j in topo_u.junctions.values())
        assert all(j.control_mode == "unregulated" for j in topo_u.junctions.values())
        assert len(_all_conflict_cells(topo_u)) >= 150
        assert len(topo_u.crosswalks) >= 30


def test_exact_2d_conflict_cells_and_crosswalk_geometry() -> None:
    """Verify sub-meter 2D swept-polygon ConflictCellSpec symmetry and CrosswalkSpec arc-length windows."""
    for net_id, fname in (
        ("grid3x3_unregulated", "grid3x3_unregulated.net.xml"),
        ("sf_fidi_unregulated", "sf_fidi_unregulated.net.xml"),
    ):
        topo = load_or_build_topology(REPO_ROOT / "configs" / "networks" / fname, network_id=net_id)
        total_cells = 0

        for jid, junc in topo.junctions.items():
            for cell in junc.conflict_cells:
                total_cells += 1
                assert 0.0 <= cell.s_a_in_m <= cell.s_a_out_m <= cell.via_a_length_m + 1e-6
                assert 0.0 <= cell.s_b_in_m <= cell.s_b_out_m <= cell.via_b_length_m + 1e-6
                assert math.isfinite(cell.conflict_xy[0]) and math.isfinite(cell.conflict_xy[1])

                # Lookup reciprocity & self-exclusion
                ab = topo.find_conflict_cell(jid, cell.turn_a, cell.turn_b)
                ba = topo.find_conflict_cell(jid, cell.turn_b, cell.turn_a)
                assert ab is not None and ba is not None
                assert ab.s_a_in_m == pytest.approx(ba.s_b_in_m)
                assert ab.s_a_out_m == pytest.approx(ba.s_b_out_m)
                assert ab.flipped().turn_a == ba.turn_a
                assert topo.find_conflict_cell(jid, cell.turn_a, cell.turn_a) is None

        assert total_cells > 0

        saw_turn_xwalk_conflict = False
        for cw in topo.crosswalks.values():
            assert cw.length_m > 0.0 and cw.width_m > 0.0
            assert len(cw.shape_xy) >= 2
            assert len(cw.conflicting_turns) == len(cw.s_conflict_in_m) == len(cw.s_conflict_out_m)
            for turn_pair, s_in, s_out in zip(
                cw.conflicting_turns, cw.s_conflict_in_m, cw.s_conflict_out_m, strict=True
            ):
                assert 0.0 <= s_in <= s_out
                matches = topo.conflicting_crosswalks(cw.junction_id, turn_pair)
                assert any(m_cw.crosswalk_id == cw.crosswalk_id for m_cw in matches)
                saw_turn_xwalk_conflict = True
        assert saw_turn_xwalk_conflict


def test_three_regimes_pedestrians_and_crosswalk_belief_filtering(tmp_path: Path) -> None:
    """Verify pure_av_no_peds, pure_av_with_peds, and mixed_human_av_peds in live libsumo + belief filtering."""
    # 1. pure_av_no_peds on unregulated grid3x3
    c1 = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid3x3_unregulated_weave.json", repo_root=REPO_ROOT
    )
    with SumoSimulationAdapter(c1, seed=2101, work_dir=tmp_path / "r1", repo_root=REPO_ROOT) as ad1:
        tr1 = CityBeliefTracker(ad1.topology, c1.observation)
        obs1, gt1 = ad1.reset(seed=2101)
        b1 = tr1.observe(obs1)
        for _ in range(25):
            tr1.predict(obs1.dt, {}, sim_time=obs1.sim_time)
            obs1, gt1 = ad1.step(_passive_action(obs1.sim_time))
            b1 = tr1.observe(obs1)
            assert len(gt1.raw_pedestrians) == 0
            assert all(rv.is_autonomous for rv in gt1.raw_vehicles)
        assert len(gt1.raw_vehicles) > 0
        assert all(cs.av_fraction == pytest.approx(1.0) for cs in b1.corridors.values())

    # 2. pure_av_with_peds on Cambridge Harvard Square unregulated
    c2 = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "cambridge_harvard_unregulated_peds.json", repo_root=REPO_ROOT
    )
    with SumoSimulationAdapter(c2, seed=2102, work_dir=tmp_path / "r2", repo_root=REPO_ROOT) as ad2:
        tr2 = CityBeliefTracker(ad2.topology, c2.observation)
        obs2, gt2 = ad2.reset(seed=2102)
        b2 = tr2.observe(obs2)
        ped_speeds: list[float] = []
        max_cw_occ = 0.0
        max_ped_conf = 0.0
        for _ in range(55):
            tr2.predict(obs2.dt, {}, sim_time=obs2.sim_time)
            obs2, gt2 = ad2.step(_passive_action(obs2.sim_time))
            b2 = tr2.observe(obs2)
            assert all(rv.is_autonomous for rv in gt2.raw_vehicles)
            for p in gt2.raw_pedestrians:
                if p.speed_mps > 0.05:
                    ped_speeds.append(p.speed_mps)
            for cwb in b2.crosswalks.values():
                max_cw_occ = max(max_cw_occ, cwb.occupancy_prob)
            for cs in b2.corridors.values():
                max_ped_conf = max(max_ped_conf, cs.ped_conflict_prob)
        assert len(ped_speeds) >= 10
        # Grounded walking speeds (~0.7 - 2.6 m/s; never ungrounded 8-10 m/s teleportation!)
        assert max(ped_speeds) <= 3.0
        assert 0.8 <= float(np.mean(ped_speeds)) <= 2.2
        assert max_cw_occ > 0.25
        assert max_ped_conf > 0.10

    # 3. mixed_human_av_peds on Cambridge Harvard Square
    c3 = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "cambridge_harvard_mixed_rain.json", repo_root=REPO_ROOT
    )
    with SumoSimulationAdapter(c3, seed=2103, work_dir=tmp_path / "r3", repo_root=REPO_ROOT) as ad3:
        tr3 = CityBeliefTracker(ad3.topology, c3.observation)
        obs3, gt3 = ad3.reset(seed=2103)
        b3 = tr3.observe(obs3)
        saw_human = False
        saw_av = False
        saw_ped = False
        saw_fractional_av_corridor = False
        for _ in range(55):
            tr3.predict(obs3.dt, {}, sim_time=obs3.sim_time)
            obs3, gt3 = ad3.step(_passive_action(obs3.sim_time))
            b3 = tr3.observe(obs3)
            for rv in gt3.raw_vehicles:
                if rv.is_autonomous:
                    saw_av = True
                else:
                    saw_human = True
            if gt3.raw_pedestrians:
                saw_ped = True
            for cs in b3.corridors.values():
                if cs.active_count >= 2 and 0.0 < cs.av_fraction < 1.0:
                    saw_fractional_av_corridor = True
        assert saw_human and saw_av and saw_ped
        assert saw_fractional_av_corridor or any(not vb.is_v2x_av for vb in b3.vehicles.values())


def test_hard_human_driver_honesty_guard_no_setspeed_no_v2x_no_reroute(tmp_path: Path) -> None:
    """Verify human drivers NEVER obey setSpeed/reroute/V2X AND never leak aggressiveness or hidden routes."""
    base_cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT
    )
    mixed_cfg = replace(
        base_cfg,
        traffic_regime="mixed_human_av_peds",
        av_share=0.50,
        demand_rate_veh_per_s=1.8,
        pedestrian_rate_per_min=30.0,
    )

    with SumoSimulationAdapter(mixed_cfg, seed=2200, work_dir=tmp_path / "hguard", repo_root=REPO_ROOT) as adapter:
        tracker = CityBeliefTracker(adapter.topology, mixed_cfg.observation)
        obs, gt = adapter.reset(seed=2200)
        belief = tracker.observe(obs)

        human_ids_seen: set[str] = set()
        raw_human_vtypes: set[str] = set()
        av_ids_seen: set[str] = set()
        v2x_received_from: set[str] = set()
        human_speeds_while_commanded_zero: list[float] = []
        av_speeds_while_commanded_zero: list[float] = []
        upstream_unsignaled_human_likes: list[tuple[float, ...]] = []
        upstream_unsignaled_human_max_post: list[float] = []
        checked_direct_human_reroute_firewall = False

        for _ in range(40):
            raw_by_id = {rv.veh_id: rv for rv in gt.raw_vehicles}
            for rv in gt.raw_vehicles:
                if rv.is_autonomous:
                    av_ids_seen.add(rv.veh_id)
                else:
                    human_ids_seen.add(rv.veh_id)
                    raw_human_vtypes.add(rv.vtype.split("@")[0])

            # Check DepartedVehicleEvent POMDP firewall: zero human aggressiveness or private decel/accel leak
            for dep in obs.departed:
                if not dep.is_v2x_av:
                    assert dep.vtype_id == "human_passenger"
                    assert dep.wheelbase_m == pytest.approx(2.75)
                    assert dep.max_accel_mps2 == pytest.approx(1.90)
                    assert dep.comfort_decel_mps2 == pytest.approx(2.80)
                    assert dep.max_decel_mps2 == pytest.approx(7.50)
                    assert dep.max_lat_accel_mps2 == pytest.approx(2.60)
                    assert dep.max_jerk_mps3 == pytest.approx(2.40)

            # Check upstream unsignaled human radar observations carry strictly uniform turn_likelihood
            for robs in obs.radar_obs:
                rv_match = raw_by_id.get(robs.veh_id)
                if rv_match is None or rv_match.is_autonomous:
                    continue
                c_spec = adapter.topology.corridors[robs.corridor_id]
                k_t = len(c_spec.turn_options)
                true_c_pos = adapter._last_source_by_id[robs.veh_id].corridor_pos_m
                if (
                    k_t >= 2
                    and rv_match.turn_signal == 0
                    and robs.in_junction_id is None
                    and (c_spec.length_m - true_c_pos > 35.0)
                ):
                    exp_u = tuple(1.0 / float(k_t) for _ in range(k_t))
                    assert robs.turn_likelihood == pytest.approx(exp_u)
                    upstream_unsignaled_human_likes.append(robs.turn_likelihood)
                    if robs.veh_id in belief.vehicles:
                        vb_h = belief.vehicles[robs.veh_id]
                        upstream_unsignaled_human_max_post.append(float(max(vb_h.turn_probs)))

            # Direct validate_and_apply_route guard on human vehicle must raise CausalityFirewallError
            if not checked_direct_human_reroute_firewall:
                cand_h = next(
                    (
                        rv
                        for rv in gt.raw_vehicles
                        if not rv.is_autonomous
                        and not rv.road_id.startswith(":")
                        and rv.route_index < len(rv.route_edges) - 1
                        and rv.route_edges[rv.route_index] == rv.road_id
                    ),
                    None,
                )
                if cand_h is not None:
                    with pytest.raises(CausalityFirewallError):
                        adapter.validate_and_apply_route(
                            cand_h.veh_id,
                            list(cand_h.route_edges[cand_h.route_index :]),
                        )
                    checked_direct_human_reroute_firewall = True

            # Adversarially command 0.0 m/s and poll V2X on EVERY active vehicle (both human and AV!)
            cmd_speeds = {vid: 0.0 for vid in obs.active_veh_ids}
            all_polls = tuple(obs.active_veh_ids)
            edge_costs = {"B0B1": 900.0, "A1B1": 900.0, "B1B2": 900.0}

            tracker.predict(obs.dt, {}, v2x_polled_ids=all_polls, sim_time=obs.sim_time)
            obs, gt = adapter.step(
                SwarmControlAction(
                    sim_time=obs.sim_time,
                    target_speeds=cmd_speeds,
                    post_safety_accels={},
                    modes={},
                    tls_desired_greens=None,
                    broadcast_edge_costs=edge_costs,
                    reroute_hysteresis_s=0.5,
                    v2x_polls=all_polls,
                )
            )
            belief = tracker.observe(obs)

            for pkt in obs.v2x_packets:
                v2x_received_from.add(pkt.veh_id)
            for rv in gt.raw_vehicles:
                if not rv.is_autonomous and not rv.road_id.startswith(":"):
                    human_speeds_while_commanded_zero.append(rv.speed)
                elif rv.is_autonomous and obs.sim_time >= 4.0:
                    av_speeds_while_commanded_zero.append(rv.speed)

        assert len(human_ids_seen) >= 4
        assert len(av_ids_seen) >= 4
        # Ground-truth has multiple hidden human psychological types while observations/belief mask them all!
        assert len(raw_human_vtypes) >= 2
        assert adapter._blocked_human_speed_cmds >= 10
        assert max(human_speeds_while_commanded_zero) > 7.5
        assert min(av_speeds_while_commanded_zero) == pytest.approx(0.0, abs=0.25)
        assert v2x_received_from.isdisjoint(human_ids_seen)
        assert len(v2x_received_from & av_ids_seen) >= 1
        assert len(upstream_unsignaled_human_likes) >= 5
        # Unsignaled upstream human turn_probs never spike to hidden ground-truth route certainty (>0.99)
        assert max(upstream_unsignaled_human_max_post) < 0.90
        assert checked_direct_human_reroute_firewall

        for hid in human_ids_seen:
            if hid in belief.vehicles:
                vb = belief.vehicles[hid]
                assert vb.is_v2x_av is False
                assert vb.vtype_id == "human_passenger"
                assert vb.comfort_decel_mps2 == pytest.approx(2.80)
                assert vb.max_accel_mps2 == pytest.approx(1.90)

        # Defense-in-depth check directly on CityBeliefTracker against synthetic leaked DepartedVehicleEvent
        synth_tracker = CityBeliefTracker(adapter.topology, mixed_cfg.observation)
        entry_edge = adapter.topology.corridors["A0A1"].edges[0]
        synth_belief = synth_tracker.observe(
            ObservationBatch(
                sim_time=50.0,
                dt=0.5,
                active_veh_ids=("synth_human",),
                departed=(
                    DepartedVehicleEvent(
                        veh_id="synth_human",
                        entry_sim_time=50.0,
                        entry_edge_id=entry_edge,
                        entry_lane_index=0,
                        length_m=4.5,
                        width_m=1.85,
                        vtype_id="human_aggressive",
                        wheelbase_m=2.99,
                        is_v2x_av=False,
                        is_emergency=False,
                        max_accel_mps2=2.75,
                        comfort_decel_mps2=3.60,
                        max_decel_mps2=8.50,
                        max_lat_accel_mps2=3.10,
                        max_jerk_mps3=3.20,
                    ),
                ),
                arrived_veh_ids=(),
                radar_obs=(),
                v2x_packets=(),
                open_lanes_by_edge={"A0A1": 2},
                tls_states={},
            )
        )
        svb = synth_belief.vehicles["synth_human"]
        assert svb.vtype_id == "human_passenger"
        assert svb.comfort_decel_mps2 == pytest.approx(2.80)
        assert svb.max_accel_mps2 == pytest.approx(1.90)


def test_unregulated_exact_2d_obb_collision_honesty_detector(tmp_path: Path) -> None:
    """Verify exact 2D SAT OBB detector catches junction overlaps in unregulated mode."""
    # Direct geometric SAT OBB checks (cx1, cy1, yaw1, hl1, hw1, cx2, cy2, yaw2, hl2, hw2)
    assert _obb_overlap_2d(100.0, 100.0, 0.0, 2.25, 0.925, 100.5, 100.2, 1.57, 2.25, 0.925) is True
    assert _obb_overlap_2d(100.0, 100.0, 0.0, 2.25, 0.925, 106.0, 100.0, 0.0, 2.25, 0.925) is False
    assert _obb_overlap_2d(100.0, 100.0, 0.78, 2.25, 0.925, 100.0, 104.0, 0.78, 2.25, 0.925) is False

    # Verify adapter's exact OBB detector increments collision counters on overlapping junction poses
    cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid3x3_unregulated_weave.json", repo_root=REPO_ROOT
    )
    with SumoSimulationAdapter(cfg, seed=2300, work_dir=tmp_path / "obb", repo_root=REPO_ROOT) as adapter:
        obs, gt = adapter.reset(seed=2300)
        for _ in range(15):
            obs, gt = adapter.step(_passive_action(obs.sim_time))
        assert len(gt.raw_vehicles) >= 2
        v0, v1 = gt.raw_vehicles[0], gt.raw_vehicles[1]
        synthetic_overlap = [
            replace(v0, road_id=":B1_0", center_xy=(150.0, 150.0), yaw_ccw_rad=0.0),
            replace(v1, road_id=":B1_4", center_xy=(150.3, 150.1), yaw_ccw_rad=1.57),
        ]
        synth_coords = {
            v0.veh_id: ("B0B1", "B0B1", 118.0, "B1"),
            v1.veh_id: ("A1B1", "A1B1", 118.0, "B1"),
        }
        obb_cols, ped_cols, _ = adapter._detect_exact_obb_collisions_and_ped_hazards(
            synthetic_overlap, synth_coords, []
        )
        assert obb_cols == 1
        assert ped_cols == 0


def test_diverse_road_events_weather_curb_emergency_and_wireless_burst(tmp_path: Path) -> None:
    """Verify WeatherSpec grip_mu physics, CurbDeliverySpec, EmergencyVehicleSpec, and WirelessDropoutBurstSpec."""
    base_cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT
    )
    evt_cfg = replace(
        base_cfg,
        demand_rate_veh_per_s=1.8,
        weather=WeatherSpec(condition="snow_slush", grip_mu=0.38, start_time_s=0.0, sensor_range_scale=0.80),
        curb_deliveries=(
            CurbDeliverySpec(
                edge_id="A1B1",
                start_time_s=2.0,
                duration_s=12.0,
                lane_index=0,
                stop_pos_fraction=0.55,
                passable_speed_mps=4.0,
            ),
        ),
        emergency_vehicles=(
            EmergencyVehicleSpec(
                depart_time_s=1.0,
                from_edge_id="bottom1B0",
                to_edge_id="B2top1",
            ),
        ),
        wireless_bursts=(
            WirelessDropoutBurstSpec(
                start_time_s=3.0,
                end_time_s=9.0,
                v2x_dropout_prob=0.92,
                sensor_dropout_prob=0.45,
            ),
        ),
    )

    with SumoSimulationAdapter(evt_cfg, seed=2400, work_dir=tmp_path / "evts", repo_root=REPO_ROOT) as adapter:
        tracker = CityBeliefTracker(adapter.topology, evt_cfg.observation)
        obs, gt = adapter.reset(seed=2400)
        belief = tracker.observe(obs)

        # Weather grip_mu physically reduces SUMO vehicleType decel below dry 2.5 m/s^2 baseline
        assert obs.grip_mu == pytest.approx(0.38)
        assert belief.grip_mu == pytest.approx(0.38)
        scaled_decel = float(adapter._conn.vehicletype.getDecel("av_sedan"))
        assert scaled_decel < 1.50

        saw_curb = False
        saw_emerg = False
        for _ in range(24):
            tracker.predict(obs.dt, {}, v2x_polled_ids=obs.active_veh_ids[:3], sim_time=obs.sim_time)
            obs, gt = adapter.step(_passive_action(obs.sim_time, v2x_polls=obs.active_veh_ids[:3]))
            belief = tracker.observe(obs)
            if "A1B1" in obs.curb_blockages_by_edge:
                assert obs.open_lanes_by_edge["A1B1"] == 1
                assert "A1B1" in belief.curb_blockages_by_edge
                saw_curb = True
            for rv in gt.raw_vehicles:
                if rv.is_emergency:
                    saw_emerg = True
                    assert belief.vehicles[rv.veh_id].is_emergency is True

        assert saw_curb
        assert saw_emerg


def test_live_god_mode_adapter_protocol_all_eight_mutations(tmp_path: Path) -> None:
    """Exercise all 8 LiveGodModeAdapterProtocol runtime mutations honestly in a live libsumo session."""
    cfg = load_scenario_config(REPO_ROOT / "configs" / "scenarios" / "grid3x3_nominal.json", repo_root=REPO_ROOT)

    with SumoSimulationAdapter(cfg, seed=2500, work_dir=tmp_path / "godmode", repo_root=REPO_ROOT) as adapter:
        assert isinstance(adapter, LiveGodModeAdapterProtocol)
        obs, gt = adapter.reset(seed=2500)

        # 1. Toggle regulated -> unregulated -> regulated live
        adapter.set_junction_control_mode("unregulated")
        obs, _ = adapter.step(_passive_action(obs.sim_time))
        assert all(m == "unregulated" for m in obs.junction_control_modes.values())
        assert all(set(ryg) == {"O"} for ryg in obs.tls_states.values())

        adapter.set_junction_control_mode("regulated")
        obs, _ = adapter.step(_passive_action(obs.sim_time))
        assert all(m == "regulated" for m in obs.junction_control_modes.values())
        assert all("O" not in ryg for ryg in obs.tls_states.values())

        # 2 & 8. Mutate live traffic mix to mixed_human_av_peds + trigger rush wave
        adapter.set_traffic_mix(
            regime="mixed_human_av_peds",
            av_share=0.45,
            pedestrian_rate_per_min=240.0,
            jaywalk_prob=0.25,
        )
        spawned_rush = adapter.trigger_rush_wave(count=8)
        assert spawned_rush >= 4

        # 3. Live lane roadblock set & clear
        assert obs.open_lanes_by_edge["B1C1"] == 2
        adapter.set_lane_roadblock("B1C1", lane_index=0, blocked=True)
        obs, _ = adapter.step(_passive_action(obs.sim_time))
        assert obs.open_lanes_by_edge["B1C1"] == 1
        adapter.set_lane_roadblock("B1C1", lane_index=0, blocked=False)
        obs, _ = adapter.step(_passive_action(obs.sim_time))
        assert obs.open_lanes_by_edge["B1C1"] == 2

        # 4. Live curb delivery
        deliv_id = adapter.spawn_curb_delivery("A1B1", lane_index=0, duration_s=12.0)
        assert deliv_id.startswith("live_curb_")
        obs, _ = adapter.step(_passive_action(obs.sim_time))
        assert "A1B1" in obs.curb_blockages_by_edge

        # 5. Live emergency vehicle dispatch
        emerg_id = adapter.dispatch_emergency_vehicle()
        assert emerg_id.startswith("emerg_live_")

        # 6. Live weather grip mutation
        adapter.set_weather_grip(0.32)
        obs, _ = adapter.step(_passive_action(obs.sim_time))
        assert obs.grip_mu == pytest.approx(0.32)

        # 7. Live wireless dropout mutation
        adapter.set_wireless_dropout(v2x_dropout_prob=0.85, sensor_dropout_prob=0.35, burst_active=True)

        saw_live_emerg = False
        saw_live_ped = False
        for _ in range(18):
            obs, gt = adapter.step(_passive_action(obs.sim_time))
            if any(rv.veh_id == emerg_id and rv.is_emergency for rv in gt.raw_vehicles):
                saw_live_emerg = True
            if gt.raw_pedestrians:
                saw_live_ped = True
        assert saw_live_emerg
        assert saw_live_ped


def test_sf_fidi_restricted_connections_joined_tls_and_curb_delivery(tmp_path: Path) -> None:
    """Verify SF FiDi Market St transit-only turns, joinedS_* TLS foe unification, and sidewalk-offset curb van."""
    from swarm.control.baselines import MaxPressureSignalController

    cfg = load_scenario_config(
        REPO_ROOT / "configs" / "scenarios" / "sf_fidi_mixed_canyon_events.json", repo_root=REPO_ROOT
    )
    evt_cfg = replace(
        cfg,
        curb_deliveries=(
            CurbDeliverySpec(
                edge_id="224316520#0",
                start_time_s=1.0,
                duration_s=15.0,
                lane_index=0,
                stop_pos_fraction=0.55,
                passable_speed_mps=4.5,
            ),
        ),
    )

    with SumoSimulationAdapter(
        evt_cfg, policy_name="max_pressure_signal", seed=3003, work_dir=tmp_path / "sffidi", repo_root=REPO_ROOT
    ) as adapter:
        topo = adapter.topology
        # 1. Restricted Market St bus/truck-only connections must never appear in passenger edge adjacency
        assert "417101702#0" not in adapter._edge_adj.get("88597577#1", ())
        assert "-682814468#1" not in adapter._edge_adj.get("417101701#0", ())

        # 2. Joined TLS sub-junctions share identical unified tls_link_foe_matrix
        j_a = topo.junctions["1580501214"]
        j_b = topo.junctions["1723738833"]
        assert j_a.tls_id == j_b.tls_id == "joinedS_1580501214_1723738833"
        assert np.array_equal(j_a.tls_link_foe_matrix, j_b.tls_link_foe_matrix)
        assert bool(j_a.tls_link_foe_matrix[3, 6]) is True

        # 3. MaxPressureSignalController + sidewalk-offset curb delivery execute cleanly in SUMO
        mp_ctrl = MaxPressureSignalController(topo, observation_config=evt_cfg.observation)
        obs, _ = adapter.reset(seed=3003)
        saw_curb = False
        for _ in range(8):
            act = mp_ctrl.act(obs)
            obs, _ = adapter.step(act)
            if "224316520#0" in obs.curb_blockages_by_edge:
                saw_curb = True
        assert saw_curb

