"""Signal-free all-way-stop / FIFO stop-line yield baseline (no V2V anticipation or weaving)."""

from __future__ import annotations

from nextgen.baselines.idm import (
    IDMDriverEngine,
    IDMParams,
    MATCHED_AV_IDM,
    StepSpatialIndex,
    _BaseIDMController,
    build_conflict_adjacency,
)
from nextgen.env.network import RoadNetwork, RouteSegment
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState


class UnsignalizedFIFOManager:
    """Per-junction all-way-stop / FIFO stop-line yield arbiter.

    Used by `UnsignalizedYieldController` (managing all conflicting intersections under
    `signal_mode="none"`) and by signal controllers for unsignalized side-street junctions
    on real-world SUMO maps.
    """

    def __init__(
        self,
        *,
        manage_signalized: bool = True,
        strict_single_vehicle: bool = False,
        free_flow_when_clear: bool = False,
        stop_dwell_s: float = 0.50,
        clear_headway_s: float = 0.0,
        stop_zone_m: float = 4.5,
        yield_check_speed_mps: float = 1.2,
        spillback_margin_m: float = 2.2,
    ) -> None:
        self.manage_signalized = bool(manage_signalized)
        self.strict_single_vehicle = bool(strict_single_vehicle)
        self.free_flow_when_clear = bool(free_flow_when_clear)
        self.stop_dwell_s = float(stop_dwell_s)
        self.clear_headway_s = float(clear_headway_s)
        self.stop_zone_m = float(stop_zone_m)
        self.yield_check_speed_mps = float(yield_check_speed_mps)
        self.spillback_margin_m = float(spillback_margin_m)

        self._network: RoadNetwork | None = None
        self._managed_juncs: set[str] = set()
        self._cross_merge_adj: dict[str, set[str]] = {}
        # Per-junction FIFO queue: (veh_id, mov_id, t_arrived)
        self._waiting: dict[str, list[tuple[str, str, float]]] = {}
        self._granted: dict[str, dict[str, str]] = {}
        self._last_busy_t: dict[str, float] = {}

    def reset(self, network: RoadNetwork) -> None:
        """Initialize managed junction conflict graphs and clear FIFO queues."""
        self._network = network
        self._managed_juncs.clear()
        self._cross_merge_adj.clear()
        self._waiting.clear()
        self._granted.clear()
        self._last_busy_t.clear()

        # Include all junctions (even 2-into-1 Y-merge nodes where is_intersection=False)
        for junc in network.junctions.values():
            if not self.manage_signalized and junc.signal_plan is not None:
                continue
            adj = build_conflict_adjacency(junc, include_merging=True)
            has_cm = False
            for mid, neighbors in adj.items():
                if neighbors:
                    has_cm = True
                    self._cross_merge_adj.setdefault(mid, set()).update(neighbors)
            if has_cm:
                self._managed_juncs.add(junc.junction_id)
                self._waiting[junc.junction_id] = []
                self._granted[junc.junction_id] = {}
                self._last_busy_t[junc.junction_id] = -1e9

    def is_managed_movement(self, junc_id: str, mov_id: str) -> bool:
        return junc_id in self._managed_juncs and bool(self._cross_merge_adj.get(mov_id))

    def _conflicts_with_any(self, mov_id: str, mov_set: set[str]) -> bool:
        adj = self._cross_merge_adj.get(mov_id)
        return bool(adj) and not adj.isdisjoint(mov_set)

    @staticmethod
    def _vehicle_still_before_or_on_movement(
        vid: str,
        mov_id: str,
        sidx: StepSpatialIndex,
    ) -> bool:
        route = sidx.routes[vid]
        seg_idx = sidx.seg_indices[vid]
        return any(
            seg.kind == "movement" and seg.seg_id == mov_id
            for seg in route.segments[seg_idx:]
        )

    @staticmethod
    def _has_exit_room(
        vid: str,
        mov_id: str,
        st: VehicleV2VState,
        sidx: StepSpatialIndex,
        margin_m: float,
    ) -> bool:
        route = sidx.routes[vid]
        seg_idx = sidx.seg_indices[vid]
        mov_k: int | None = None
        for k in range(seg_idx, len(route.segments)):
            if route.segments[k].kind == "movement" and route.segments[k].seg_id == mov_id:
                mov_k = k
                break
        if mov_k is None:
            return True
        mov_end = route.segments[mov_k].s_end
        req = st.L + margin_m
        for k in range(mov_k + 1, len(route.segments)):
            seg_k = route.segments[k]
            dist_base = seg_k.s_start - mov_end
            if dist_base >= req:
                return True
            for s_loc_o, st_o in sidx.seg_occ.get(seg_k.seg_id, ()):
                if st_o.id == vid:
                    continue
                rear_pos = dist_base + s_loc_o - 0.5 * st_o.L
                if rear_pos < req and (st_o.v < 3.0 or rear_pos < st.L + 1.0):
                    return False
                return True
        return True

    def _prune_stale_entries(self, sidx: StepSpatialIndex) -> None:
        states = sidx.states
        for jid in self._managed_juncs:
            gmap = self._granted[jid]
            for vid in list(gmap.keys()):
                if vid not in states or not self._vehicle_still_before_or_on_movement(
                    vid, gmap[vid], sidx
                ):
                    del gmap[vid]

            self._waiting[jid] = [
                (vid, mid, t_arr)
                for (vid, mid, t_arr) in self._waiting[jid]
                if (
                    vid in states
                    and vid not in gmap
                    and self._vehicle_still_before_or_on_movement(vid, mid, sidx)
                )
            ]

    def _enroll_approaching(
        self,
        now_t: float,
        sidx: StepSpatialIndex,
    ) -> tuple[dict[str, set[str]], dict[str, list[tuple[float, str, str]]]]:
        waiting_sets = {
            jid: {vid for vid, _, _ in self._waiting[jid]} for jid in self._managed_juncs
        }
        approaching_movs: dict[str, set[str]] = {jid: set() for jid in self._managed_juncs}
        ff_candidates: dict[str, list[tuple[float, str, str]]] = {
            jid: [] for jid in self._managed_juncs
        }

        for vid, st in sidx.states.items():
            route = sidx.routes[vid]
            seg_idx = sidx.seg_indices[vid]
            for seg_k in route.segments[seg_idx:]:
                if seg_k.kind != "movement":
                    continue
                dist_to_mov = seg_k.s_start - st.s_route
                if dist_to_mov <= 1e-6:
                    continue
                jid = seg_k.junction_id
                if jid is not None and self.is_managed_movement(jid, seg_k.seg_id):
                    setback = sidx.stop_setbacks.get(seg_k.seg_id, 0.0)
                    d_line = dist_to_mov - setback - 0.5 * st.L
                    if d_line <= 35.0:
                        approaching_movs[jid].add(seg_k.seg_id)
                    if vid not in self._granted[jid] and vid not in waiting_sets[jid]:
                        if d_line <= self.stop_zone_m and st.v <= self.yield_check_speed_mps:
                            self._waiting[jid].append((vid, seg_k.seg_id, now_t))
                            waiting_sets[jid].add(vid)
                        elif (
                            self.free_flow_when_clear
                            and not self.strict_single_vehicle
                            and d_line <= 16.0
                        ):
                            ff_candidates[jid].append((d_line, vid, seg_k.seg_id))
                break  # only enroll for the immediate next movement

        return approaching_movs, ff_candidates

    def update(self, sim: TrafficSimulator, sidx: StepSpatialIndex) -> None:
        """Update stop-line FIFO queues and grant collision-free entry slots."""
        if self._network is not sim.network:
            self.reset(sim.network)
        if not self._managed_juncs:
            return

        states = sidx.states
        now_t = sim.t
        occupied_by_junc: dict[str, set[str]] = {jid: set() for jid in self._managed_juncs}
        for st in states.values():
            if st.current_movement_id is not None and st.current_junction in occupied_by_junc:
                occupied_by_junc[st.current_junction].add(st.current_movement_id)

        self._prune_stale_entries(sidx)
        approaching_movs, ff_candidates = self._enroll_approaching(now_t, sidx)

        for jid in self._managed_juncs:
            gmap = self._granted[jid]
            active_movs = set(occupied_by_junc[jid]) | set(gmap.values())
            if active_movs:
                self._last_busy_t[jid] = now_t
            clear_ready = (now_t - self._last_busy_t[jid]) >= self.clear_headway_s - 1e-9
            granted_from_lanes = {
                sim.network.movements[mid].from_lane_id for mid in gmap.values()
            }
            priority_blocked_movs: set[str] = set()
            remaining: list[tuple[str, str, float]] = []

            for vid, mid, t_arr in self._waiting[jid]:
                st = states[vid]
                from_lane = sim.network.movements[mid].from_lane_id
                dwelled = (now_t - t_arr) >= self.stop_dwell_s - 1e-9
                exit_ok = self._has_exit_room(vid, mid, st, sidx, self.spillback_margin_m)
                if self.strict_single_vehicle:
                    # HCM Ch. 21 all-way-stop turn-taking: 1 vehicle clears + perception headway
                    box_busy = bool(active_movs) or bool(priority_blocked_movs)
                    can_go = dwelled and clear_ready and exit_ok and not box_busy
                else:
                    conflict_active = self._conflicts_with_any(mid, active_movs)
                    conflict_prio = self._conflicts_with_any(mid, priority_blocked_movs)
                    same_lane_blocked = (from_lane in granted_from_lanes) and (
                        not self.free_flow_when_clear
                    )
                    can_go = (
                        dwelled
                        and exit_ok
                        and not conflict_active
                        and not conflict_prio
                        and not same_lane_blocked
                    )

                if can_go:
                    gmap[vid] = mid
                    active_movs.add(mid)
                    granted_from_lanes.add(from_lane)
                    self._last_busy_t[jid] = now_t
                else:
                    remaining.append((vid, mid, t_arr))
                    # Hold FIFO priority for unblocked earlier waiters so cross-traffic can't starve them
                    if exit_ok:
                        priority_blocked_movs.add(mid)

            self._waiting[jid] = remaining

            # For minor side-street junctions in signalized cities, let mainline cars glide through
            # when no conflicting vehicle is in the box, waiting, or approaching within 35 m
            if (
                self.free_flow_when_clear
                and not self.strict_single_vehicle
                and ff_candidates[jid]
            ):
                waiting_movs_rem = {mid for _, mid, _ in self._waiting[jid]}
                ff_candidates[jid].sort(key=lambda tup: tup[0])
                for _, vid, mid in ff_candidates[jid]:
                    if vid in gmap:
                        continue
                    if (
                        self._conflicts_with_any(mid, active_movs)
                        or self._conflicts_with_any(mid, waiting_movs_rem)
                        or self._conflicts_with_any(mid, approaching_movs[jid])
                    ):
                        continue
                    if self._has_exit_room(vid, mid, states[vid], sidx, self.spillback_margin_m):
                        gmap[vid] = mid
                        active_movs.add(mid)
                        self._last_busy_t[jid] = now_t

    def should_stop(
        self,
        vid: str,
        junc_id: str,
        mov_seg: RouteSegment,
        st: VehicleV2VState,
        sidx: StepSpatialIndex,
    ) -> bool:
        """True if `vid` must stop behind `mov_seg` awaiting FIFO clearance."""
        del st, sidx
        if not self.is_managed_movement(junc_id, mov_seg.seg_id):
            return False
        return self._granted.get(junc_id, {}).get(vid) != mov_seg.seg_id


class UnsignalizedYieldController(_BaseIDMController):
    """Signal-free all-way-stop / FIFO stop-line yield baseline (`signal_mode="none"`).

    Uses matched AV kinematics (`MATCHED_AV_IDM`) with no upstream V2V speed anticipation.
    """

    def __init__(
        self,
        *,
        params: IDMParams = MATCHED_AV_IDM,
        stop_dwell_s: float = 0.80,
        clear_headway_s: float = 0.80,
        yield_check_speed_mps: float = 0.35,
        strict_single_vehicle: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.params = params
        self.engine = IDMDriverEngine(params=params, seed=seed)
        self.fifo = UnsignalizedFIFOManager(
            manage_signalized=True,
            strict_single_vehicle=strict_single_vehicle,
            stop_dwell_s=stop_dwell_s,
            clear_headway_s=clear_headway_s,
            yield_check_speed_mps=yield_check_speed_mps,
            spillback_margin_m=params.spillback_margin_m,
        )

    def reset(self, network: RoadNetwork) -> None:
        """Reset controller state for a fresh episode on `network`."""
        self.engine.reset(network)
        self.fifo.reset(network)
        super().reset(network)

    def act(self, sim: TrafficSimulator) -> dict[str, float]:
        """Compute acceleration commands `a_cmd` for all active vehicles in `sim`."""
        self._sync_episode(sim)
        states = sim.get_v2v_states()
        if not states:
            return {}
        sidx = self.engine.build_spatial_index(sim, states)
        self.fifo.update(sim, sidx)
        return self.engine.compute_accelerations(
            sim,
            states=states,
            junction_stop_hook=self.fifo.should_stop,
            idx=sidx,
        )


__all__ = [
    "UnsignalizedFIFOManager",
    "UnsignalizedYieldController",
]
