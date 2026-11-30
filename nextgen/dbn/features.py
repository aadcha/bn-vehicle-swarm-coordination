"""Schema constants and SE(2)-invariant feature encoders for the intersection DBN."""

from __future__ import annotations

import math

import numpy as np

from nextgen.env.geometry import jerk_stopping_distance
from nextgen.env.pedestrians import PedestrianV2XState
from nextgen.env.simulator import VehicleV2VState

DBN_GRAPH_SCHEMA_VERSION: str = "v2.2"
R_COMM_DEFAULT_M: float = 90.0

NODE_TYPE_VEHICLE: int = 0
NODE_TYPE_PEDESTRIAN: int = 1

EDGE_TYPE_CONFLICT: int = 0
EDGE_TYPE_FOLLOW: int = 1
EDGE_TYPE_PEDESTRIAN: int = 2
EDGE_TYPE_NAMES: tuple[str, ...] = ("CONFLICT", "FOLLOW", "PEDESTRIAN")

CONFLICT_SUBTYPE_NONE: int = 0
CONFLICT_SUBTYPE_CROSSING: int = 1
CONFLICT_SUBTYPE_MERGING: int = 2
CONFLICT_SUBTYPE_DIVERGING: int = 3

N_TIME_BINS: int = 7
TIME_BIN_OFFSETS_S: tuple[float, ...] = (-1.2, -0.5, 0.0, 0.6, 1.4, 2.6, 4.5)
TIME_BIN_EDGES_S: tuple[float, ...] = (-0.85, -0.25, 0.30, 1.00, 2.00, 3.55)
_TIME_BIN_OFFSETS_NP: np.ndarray = np.asarray(TIME_BIN_OFFSETS_S, dtype=np.float32)

NODE_FEAT_DIM: int = 23
EDGE_FEAT_DIM: int = 22


def _encode_vehicle_node(
    st: VehicleV2VState,
    junc_xy: tuple[float, float],
    free_conflict_eta: float,
    r_comm_m: float,
    *,
    d_ref_enter_m: float | None = None,
    waiting_age_s: float = 0.0,
) -> np.ndarray:
    """Encode one vehicle into a 23-dim SE(2)-invariant node feature vector in ego heading frame."""
    jdx = junc_xy[0] - float(st.x)
    jdy = junc_xy[1] - float(st.y)
    cy = math.cos(float(st.yaw))
    sy = math.sin(float(st.yaw))

    v_max = max(1.0, float(st.v_max))
    d_junc_m = float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else r_comm_m
    d_stop = jerk_stopping_distance(float(st.v), float(st.a), float(st.a_min), 4.0, dt_ctrl=0.10)
    d_enter_ref = (
        float(d_ref_enter_m)
        if (d_ref_enter_m is not None and math.isfinite(d_ref_enter_m))
        else d_junc_m
    )
    turn = st.turn_intent

    # Layout: [0:3] ego-frame junction offset & dist, [3:6] speed/accel, [6:9] approach progress,
    # [9:12] turn one-hot, [12:16] hull & speed limits, [16] is_ped, [17:20] stop margin & wait,
    # [20:23] pedestrian-only state slots (zero for vehicles).
    return np.array(
        [
            (jdx * cy + jdy * sy) / r_comm_m,
            (-jdx * sy + jdy * cy) / r_comm_m,
            math.hypot(jdx, jdy) / r_comm_m,
            float(st.v) / v_max,
            float(st.v) / 15.0,
            max(-6.0, min(4.0, float(st.a))) / 5.0,
            max(-20.0, min(r_comm_m, d_junc_m)) / r_comm_m,
            max(-2.0, min(15.0, float(free_conflict_eta))) / 10.0,
            1.0 if st.in_junction else 0.0,
            1.0 if turn == "L" else 0.0,
            1.0 if turn == "S" else 0.0,
            1.0 if turn == "R" else 0.0,
            float(st.L) / 5.0,
            float(st.W) / 2.5,
            v_max / 15.0,
            float(st.speed_limit) / 15.0,
            0.0,
            max(0.0, min(60.0, d_stop)) / 30.0,
            max(-30.0, min(60.0, d_enter_ref - d_stop)) / 30.0,
            max(0.0, min(30.0, float(waiting_age_s))) / 15.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )


def _encode_pedestrian_node(
    ped: PedestrianV2XState,
    junc_xy: tuple[float, float],
    r_comm_m: float,
) -> np.ndarray:
    """Encode one crosswalk pedestrian into the shared 23-dim SE(2)-invariant node feature layout."""
    jdx = junc_xy[0] - float(ped.x)
    jdy = junc_xy[1] - float(ped.y)
    cy = math.cos(float(ped.yaw))
    sy = math.sin(float(ped.yaw))

    v_walk = max(0.5, float(ped.v_walk))
    is_cross = 1.0 if ped.state == "crossing" else 0.0
    is_wait = 1.0 if ped.state == "waiting_curb" else 0.0
    step_off_s = max(0.0, float(ped.est_time_to_step_off_s))
    diam = 2.0 * float(ped.radius_m)

    return np.array(
        [
            (jdx * cy + jdy * sy) / r_comm_m,
            (-jdx * sy + jdy * cy) / r_comm_m,
            math.hypot(jdx, jdy) / r_comm_m,
            float(ped.v) / v_walk,
            float(ped.v) / 15.0,
            0.0,
            max(-10.0, min(r_comm_m, max(0.0, -float(ped.u_along_crosswalk)))) / r_comm_m,
            max(-2.0, min(15.0, step_off_s)) / 10.0,
            is_cross,
            0.0,
            1.0,
            0.0,
            diam / 5.0,
            diam / 2.5,
            v_walk / 15.0,
            v_walk / 15.0,
            1.0,
            0.0,
            0.0,
            max(0.0, min(30.0, float(ped.wait_elapsed_s))) / 15.0,
            is_cross,
            is_wait,
            min(10.0, step_off_s) / 5.0,
        ],
        dtype=np.float32,
    )


def _encode_directed_edge(
    x_src: float,
    y_src: float,
    yaw_src: float,
    v_src: float,
    x_dst: float,
    y_dst: float,
    yaw_dst: float,
    v_dst: float,
    edge_type: int,
    conflict_subtype: int,
    tau_in_src: float,
    tau_out_src: float,
    tau_in_dst: float,
    tau_out_dst: float,
    r_comm_m: float,
    *,
    d_enter_dst: float = 0.0,
    d_stop_dst: float = 0.0,
    is_exit_crosswalk: bool = False,
    ped_src_is_crossing: bool = False,
) -> np.ndarray:
    """Encode a directed edge `src -> dst` in child `dst`'s heading frame (22 dims, SE(2)-invariant)."""
    dx = float(x_src) - float(x_dst)
    dy = float(y_src) - float(y_dst)
    cd = math.cos(float(yaw_dst))
    sd = math.sin(float(yaw_dst))
    dyaw = float(yaw_src) - float(yaw_dst)

    t_in_s = max(-2.0, min(15.0, float(tau_in_src)))
    t_out_s = max(t_in_s, min(20.0, float(tau_out_src)))
    t_in_d = max(-2.0, min(15.0, float(tau_in_dst)))
    t_out_d = max(t_in_d, min(20.0, float(tau_out_dst)))

    if edge_type == EDGE_TYPE_FOLLOW:
        ov_free = t_out_s - t_in_d
    else:
        ov_free = min(t_out_s, t_out_d) - max(t_in_s, t_in_d)

    d_ent = float(d_enter_dst) if math.isfinite(d_enter_dst) else 0.0
    d_stp = max(0.0, float(d_stop_dst)) if math.isfinite(d_stop_dst) else 0.0

    # Layout: [0:4] edge type & merge flag, [4:10] relative pose & speed, [10:16] ETA windows,
    # [16] diverging flag, [17:20] child stopping margin, [20:22] crosswalk context.
    return np.array(
        [
            1.0 if edge_type == EDGE_TYPE_CONFLICT else 0.0,
            1.0 if edge_type == EDGE_TYPE_FOLLOW else 0.0,
            1.0 if edge_type == EDGE_TYPE_PEDESTRIAN else 0.0,
            1.0 if conflict_subtype == CONFLICT_SUBTYPE_MERGING else 0.0,
            (dx * cd + dy * sd) / r_comm_m,
            (-dx * sd + dy * cd) / r_comm_m,
            math.hypot(dx, dy) / r_comm_m,
            math.cos(dyaw),
            math.sin(dyaw),
            (float(v_src) - float(v_dst)) / 15.0,
            t_in_s / 10.0,
            t_in_d / 10.0,
            max(-10.0, min(10.0, t_in_d - t_in_s)) / 5.0,
            max(-5.0, min(5.0, ov_free)) / 2.0,
            max(0.0, min(5.0, t_out_s - t_in_s)) / 2.0,
            max(0.0, min(5.0, t_out_d - t_in_d)) / 2.0,
            1.0 if conflict_subtype == CONFLICT_SUBTYPE_DIVERGING else 0.0,
            max(-15.0, min(90.0, d_ent)) / 30.0,
            min(60.0, d_stp) / 30.0,
            max(-30.0, min(60.0, d_ent - d_stp)) / 15.0,
            1.0 if is_exit_crosswalk else 0.0,
            1.0 if ped_src_is_crossing else 0.0,
        ],
        dtype=np.float32,
    )


__all__ = [
    "CONFLICT_SUBTYPE_CROSSING",
    "CONFLICT_SUBTYPE_DIVERGING",
    "CONFLICT_SUBTYPE_MERGING",
    "CONFLICT_SUBTYPE_NONE",
    "DBN_GRAPH_SCHEMA_VERSION",
    "EDGE_FEAT_DIM",
    "EDGE_TYPE_CONFLICT",
    "EDGE_TYPE_FOLLOW",
    "EDGE_TYPE_NAMES",
    "EDGE_TYPE_PEDESTRIAN",
    "NODE_FEAT_DIM",
    "NODE_TYPE_PEDESTRIAN",
    "NODE_TYPE_VEHICLE",
    "N_TIME_BINS",
    "R_COMM_DEFAULT_M",
    "TIME_BIN_EDGES_S",
    "TIME_BIN_OFFSETS_S",
    "_TIME_BIN_OFFSETS_NP",
    "_encode_directed_edge",
    "_encode_pedestrian_node",
    "_encode_vehicle_node",
]
