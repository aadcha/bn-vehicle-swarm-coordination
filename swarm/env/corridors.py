"""Unified corridor aggregation, 2D swept-polygon conflict cells, crosswalks, and foe extraction.

Implements:
- Merging of consecutive split trunk + turn-pocket SUMO edges between junctions into a single
  :class:`~swarm.contracts.CorridorSpec` (``#13`` §2), including sidewalk detection.
- Degree-agnostic :class:`~swarm.contracts.TurnOption` extraction ordered by signed CCW turn angle
  ``angle_rad`` in ``[-pi, pi]`` with chained internal ``:J`` ``via``-lane spline lengths and
  minimum turn radii.
- Sub-meter 2D swept-polygon :class:`~swarm.contracts.ConflictCellSpec` extraction from internal
  connection splines for both regulated and 100% signal-free ``unregulated`` junctions, plus
  :class:`~swarm.contracts.CrosswalkSpec` crossing geometry and vehicle-turn conflict intervals.
- Exact ``<junction><request index=k foes=.../>`` bitmask parsing and TLS link conflict matrix
  construction on :class:`~swarm.contracts.JunctionSpec` when regulated.
- Strict Boundary Lock A enforcement (:class:`~swarm.logging_utils.TopologyIntegrityError` on any
  broken interior corridor, missing regulated foe table, or unmapped edge — zero synthetic fallbacks).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

from ..config import ScenarioConfig
from ..contracts import (
    ConflictCellSpec,
    CorridorSpec,
    CrosswalkSpec,
    JUNCTION_CONTROL_MODES,
    JunctionControlMode,
    JunctionSpec,
    RoadTopology,
    TurnOption,
)
from ..logging_utils import ConfigValidationError, TopologyIntegrityError


@dataclass(frozen=True)
class InternalEdgeMapping:
    """O(1) resolution of SUMO ``':'`` internal edges to unified corridor & junction coordinates."""

    corridor_id: str
    anchor_edge_id: str
    corridor_pos_m: float
    in_junction_id: str | None


@dataclass(frozen=True)
class _ResampledSpline:
    """Arc-length resampled 2D polyline ``(s, xy, unit_tangent)`` for fast swept-cell geometry."""

    s_m: np.ndarray
    xy: np.ndarray
    tangents: np.ndarray
    total_length_m: float
    width_m: float
    to_lane_id: str


_TOPOLOGY_CACHE: dict[tuple[str, int, str | None, str, str | None], RoadTopology] = {}
_INTERNAL_MAP_CACHE: dict[tuple[str, int], dict[str, InternalEdgeMapping]] = {}


def _parse_shape_attr(shape_str: str) -> tuple[tuple[float, float], ...]:
    pts: list[tuple[float, float]] = []
    for tok in shape_str.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return tuple(pts)


def _edge_unit_tangent(edge: sumolib.net.edge.Edge, *, at_end: bool) -> tuple[float, float]:
    shape = edge.getShape()
    if len(shape) < 2:
        raise TopologyIntegrityError(
            f"Edge {edge.getID()!r} has degenerate shape with fewer than 2 points.",
            context={"edge_id": edge.getID(), "num_points": len(shape)},
        )
    if at_end:
        x0, y0 = shape[-2]
        x1, y1 = shape[-1]
    else:
        x0, y0 = shape[0]
        x1, y1 = shape[1]
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        dx = float(shape[-1][0] - shape[0][0])
        dy = float(shape[-1][1] - shape[0][1])
        norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        raise TopologyIntegrityError(
            f"Edge {edge.getID()!r} has zero geometric length in shape coordinates.",
            context={"edge_id": edge.getID()},
        )
    return dx / norm, dy / norm


def compute_turn_angle_rad(
    from_edge: sumolib.net.edge.Edge,
    to_edge: sumolib.net.edge.Edge,
) -> float:
    """Compute signed CCW turn angle in ``[-pi, pi]`` (positive = left, negative = right)."""
    ux_in, uy_in = _edge_unit_tangent(from_edge, at_end=True)
    ux_out, uy_out = _edge_unit_tangent(to_edge, at_end=False)
    cross = ux_in * uy_out - uy_in * ux_out
    dot = ux_in * ux_out + uy_in * uy_out
    return float(math.atan2(cross, dot))


def _passenger_lane_count(edge: sumolib.net.edge.Edge) -> int:
    return sum(1 for lane in edge.getLanes() if lane.allows("passenger"))


def _edge_has_sidewalk(edge: sumolib.net.edge.Edge) -> bool:
    return any(lane.allows("pedestrian") for lane in edge.getLanes())


def connection_allows_passenger(conn: sumolib.net.connection.Connection) -> bool:
    """Return ``True`` iff ``fromLane``, ``toLane``, and connection-level permissions allow ``'passenger'``."""
    from_lane = conn.getFromLane()
    to_lane = conn.getToLane()
    if not (from_lane.allows("passenger") and to_lane.allows("passenger")):
        return False
    allowed = getattr(conn, "_allowed", None)
    if allowed is not None and "passenger" not in allowed:
        return False
    disallowed = getattr(conn, "_disallowed", None)
    if disallowed is not None and ("passenger" in disallowed or "all" in disallowed):
        return False
    return True


def _non_turnaround_passenger_connections(
    edge: sumolib.net.edge.Edge,
    valid_edge_ids: set[str],
) -> list[sumolib.net.connection.Connection]:
    out: list[sumolib.net.connection.Connection] = []
    for target_edge, conn_list in edge.getOutgoing().items():
        if target_edge.isSpecial() or target_edge.getID() not in valid_edge_ids:
            continue
        for conn in conn_list:
            if conn.getDirection() in ("t", "T"):
                continue
            if connection_allows_passenger(conn):
                out.append(conn)
    return out


def _polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    for idx in range(len(pts) - 1):
        total += math.hypot(pts[idx + 1][0] - pts[idx][0], pts[idx + 1][1] - pts[idx][1])
    return float(total)


def _append_dedup_points(
    acc: list[tuple[float, float]],
    new_pts: Sequence[tuple[float, float]],
) -> None:
    for pt in new_pts:
        xy = (float(pt[0]), float(pt[1]))
        if not acc or math.hypot(xy[0] - acc[-1][0], xy[1] - acc[-1][1]) > 1e-4:
            acc.append(xy)


def _try_get_sumolib_lane(
    net: sumolib.net.Net,
    lane_id: str,
) -> sumolib.net.lane.Lane | None:
    """Resolve ``lane_id`` via explicit edge/index bounds checks without exception suppression."""
    if "_" not in lane_id:
        return None
    edge_id, idx_str = lane_id.rsplit("_", 1)
    if not idx_str.isdigit() or not net.hasEdge(edge_id):
        return None
    edge_obj = net.getEdge(edge_id)
    l_idx = int(idx_str)
    lanes = edge_obj.getLanes()
    return lanes[l_idx] if 0 <= l_idx < len(lanes) else None


def _trace_connection_via_polyline(
    conn: sumolib.net.connection.Connection,
    net: sumolib.net.Net,
) -> tuple[str | None, list[tuple[float, float]], float, float]:
    """Trace complete chained internal ``:J`` ``via``-lane spline for ``conn``."""
    from_lane = conn.getFromLane()
    to_lane = conn.getToLane()
    target_lane_id = to_lane.getID()
    lane_width = float(from_lane.getWidth()) if from_lane.getWidth() > 0 else 3.2

    first_via_id = conn.getViaLaneID() or ""
    pts: list[tuple[float, float]] = []
    sum_len = 0.0

    if first_via_id:
        cur_id: str | None = first_via_id
        visited: set[str] = set()
        while cur_id and cur_id not in visited:
            visited.add(cur_id)
            v_lane = _try_get_sumolib_lane(net, cur_id)
            if v_lane is None:
                break
            _append_dedup_points(pts, v_lane.getShape())
            sum_len += float(v_lane.getLength())

            nxt_via: str | None = None
            for out_c in v_lane.getOutgoing():
                if out_c.getToLane().getID() == target_lane_id:
                    nxt_via = out_c.getViaLaneID() or None
                    break
            if nxt_via is None:
                for out_c in v_lane.getOutgoing():
                    cand_to = out_c.getToLane()
                    if cand_to.getEdge().isSpecial() and cand_to.getID() not in visited:
                        nxt_via = cand_to.getID()
                        break
            cur_id = nxt_via

    if len(pts) < 2:
        p0 = from_lane.getShape()[-1]
        p1 = to_lane.getShape()[0]
        pts = [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]
        sum_len = max(0.5, _polyline_length(pts))
    else:
        geom_len = _polyline_length(pts)
        sum_len = max(0.5, geom_len if geom_len > 0.25 else sum_len)

    return (first_via_id if first_via_id else None), pts, float(sum_len), float(lane_width)


def _resample_polyline(
    pts: Sequence[tuple[float, float]],
    *,
    ds: float = 0.25,
    width_m: float = 3.2,
    to_lane_id: str = "",
) -> _ResampledSpline:
    """Resample a 2D polyline at uniform arc-length spacing ``ds``."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] < 2:
        arr = np.repeat(arr[:1], 2, axis=0)
    diffs = arr[1:] - arr[:-1]
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])

    if total_len <= 1e-6:
        s_grid = np.array([0.0, 0.5], dtype=np.float64)
        xy = np.repeat(arr[:1], 2, axis=0)
        tang = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        return _ResampledSpline(
            s_m=s_grid,
            xy=xy,
            tangents=tang,
            total_length_m=0.5,
            width_m=width_m,
            to_lane_id=to_lane_id,
        )

    n_samples = max(2, int(math.ceil(total_len / ds)) + 1)
    s_grid = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
    xs = np.interp(s_grid, cum, arr[:, 0])
    ys = np.interp(s_grid, cum, arr[:, 1])
    xy = np.column_stack((xs, ys))

    grad_x = np.gradient(xs, s_grid)
    grad_y = np.gradient(ys, s_grid)
    norms = np.hypot(grad_x, grad_y)
    norms = np.where(norms > 1e-9, norms, 1.0)
    tang = np.column_stack((grad_x / norms, grad_y / norms))

    return _ResampledSpline(
        s_m=s_grid,
        xy=xy,
        tangents=tang,
        total_length_m=total_len,
        width_m=width_m,
        to_lane_id=to_lane_id,
    )


def _estimate_turn_radius_m(
    pts: Sequence[tuple[float, float]],
    angle_rad: float,
    via_len_m: float,
) -> float:
    """Estimate physical minimum radius of curvature ``[4.0, 250.0] m`` along ``via`` spline."""
    abs_ang = abs(float(angle_rad))
    arc_radius = via_len_m / max(abs_ang, 0.04) if abs_ang >= 0.08 else 250.0

    # Sample coarse 1.5m spacing to measure discrete Menger curvature without vertex jitter
    spline = _resample_polyline(pts, ds=max(1.2, via_len_m / 12.0))
    xy = spline.xy
    min_curv_radius = 250.0
    if xy.shape[0] >= 3:
        for i in range(1, xy.shape[0] - 1):
            ax, ay = float(xy[i, 0] - xy[i - 1, 0]), float(xy[i, 1] - xy[i - 1, 1])
            bx, by = float(xy[i + 1, 0] - xy[i, 0]), float(xy[i + 1, 1] - xy[i, 1])
            cx, cy = float(xy[i + 1, 0] - xy[i - 1, 0]), float(xy[i + 1, 1] - xy[i - 1, 1])
            la = math.hypot(ax, ay)
            lb = math.hypot(bx, by)
            lc = math.hypot(cx, cy)
            denom = la * lb * lc
            if denom > 1e-6:
                twice_area = abs(ax * by - ay * bx)
                kappa = (2.0 * twice_area) / denom
                if kappa > 1e-4:
                    min_curv_radius = min(min_curv_radius, 1.0 / kappa)

    est = min(arc_radius, max(min_curv_radius, 0.55 * arc_radius))
    return float(np.clip(est, 4.0, 250.0))


def _parse_junction_foe_tables_and_shapes(
    xml_root: ET.Element,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, int],
    dict[str, tuple[tuple[float, float], ...]],
    dict[str, tuple[str, ...]],
    dict[str, int],
]:
    """Parse ``<junction>`` foe bitmasks/polygons, ``<tlLogic>`` counts, and crossing metadata."""
    req_matrices: dict[str, np.ndarray] = {}
    junc_polygons: dict[str, tuple[tuple[float, float], ...]] = {}

    for j_elem in xml_root.findall("junction"):
        jid = j_elem.attrib.get("id", "")
        jtype = j_elem.attrib.get("type", "")
        if jtype == "internal":
            continue
        shape_str = j_elem.attrib.get("shape", "")
        if shape_str:
            junc_polygons[jid] = _parse_shape_attr(shape_str)

        reqs = j_elem.findall("request")
        if not reqs:
            req_matrices[jid] = np.zeros((0, 0), dtype=bool)
            continue
        n_req = len(reqs)
        mat = np.zeros((n_req, n_req), dtype=bool)
        seen_indices: set[int] = set()
        for r_elem in reqs:
            idx = int(r_elem.attrib["index"])
            foes_bits_str = r_elem.attrib.get("foes", "")
            if idx < 0 or idx >= n_req or len(foes_bits_str) != n_req:
                raise TopologyIntegrityError(
                    f"Malformed <request> entry at junction {jid!r}: index={idx}, "
                    f"len(foes)={len(foes_bits_str)}, n_req={n_req}.",
                    context={"junction_id": jid, "index": idx, "foes": foes_bits_str, "n_req": n_req},
                )
            seen_indices.add(idx)
            mask = int(foes_bits_str, 2)
            for k2 in range(n_req):
                if k2 != idx and ((mask >> k2) & 1):
                    mat[idx, k2] = True
                    mat[k2, idx] = True
        if len(seen_indices) != n_req:
            raise TopologyIntegrityError(
                f"Incomplete <request> indices at junction {jid!r}: got {sorted(seen_indices)}.",
                context={"junction_id": jid},
            )
        req_matrices[jid] = mat

    tls_link_counts: dict[str, int] = {}
    for tl_elem in xml_root.findall("tlLogic"):
        tls_id = tl_elem.attrib.get("id", "")
        prog_id = tl_elem.attrib.get("programID", "0")
        phases = tl_elem.findall("phase")
        if not phases:
            raise TopologyIntegrityError(
                f"<tlLogic id={tls_id!r}> has zero <phase> definitions.",
                context={"tls_id": tls_id, "program_id": prog_id},
            )
        state_len = len(phases[0].attrib.get("state", ""))
        if state_len == 0:
            raise TopologyIntegrityError(
                f"<tlLogic id={tls_id!r}> has empty phase state string.",
                context={"tls_id": tls_id},
            )
        for ph in phases:
            if len(ph.attrib.get("state", "")) != state_len:
                raise TopologyIntegrityError(
                    f"Inconsistent phase state lengths inside <tlLogic id={tls_id!r}>.",
                    context={"tls_id": tls_id},
                )
        if tls_id in tls_link_counts and tls_link_counts[tls_id] != state_len:
            raise TopologyIntegrityError(
                f"Conflicting link counts across programs of TLS {tls_id!r}.",
                context={"tls_id": tls_id, "a": tls_link_counts[tls_id], "b": state_len},
            )
        tls_link_counts[tls_id] = state_len

    crossing_edges_by_id: dict[str, tuple[str, ...]] = {}
    for e_elem in xml_root.findall("edge"):
        if e_elem.attrib.get("function") == "crossing":
            ce_id = e_elem.attrib.get("id", "")
            crossed = tuple(e_elem.attrib.get("crossingEdges", "").split())
            if ce_id:
                crossing_edges_by_id[ce_id] = crossed

    crossing_tls_link_by_id: dict[str, int] = {}
    for c_elem in xml_root.findall("connection"):
        to_id = c_elem.attrib.get("to", "")
        if to_id in crossing_edges_by_id and "linkIndex" in c_elem.attrib:
            l_idx = int(c_elem.attrib["linkIndex"])
            if l_idx >= 0:
                crossing_tls_link_by_id[to_id] = l_idx

    return req_matrices, tls_link_counts, junc_polygons, crossing_edges_by_id, crossing_tls_link_by_id


def _compute_pair_conflict_cell(
    turn_a_key: tuple[str, int],
    opt_a: TurnOption,
    splines_a: Sequence[_ResampledSpline],
    turn_b_key: tuple[str, int],
    opt_b: TurnOption,
    splines_b: Sequence[_ResampledSpline],
    req_mat: np.ndarray,
) -> ConflictCellSpec | None:
    """Compute exact 2D swept-polygon conflict cell between two turn movements at a junction."""
    if turn_a_key == turn_b_key or not splines_a or not splines_b:
        return None

    has_req_mat = req_mat.size > 0
    req_foe = False
    if has_req_mat and opt_a.junction_req_indices and opt_b.junction_req_indices:
        n_req = req_mat.shape[0]
        for r1 in opt_a.junction_req_indices:
            for r2 in opt_b.junction_req_indices:
                if 0 <= r1 < n_req and 0 <= r2 < n_req and (bool(req_mat[r1, r2]) or bool(req_mat[r2, r1])):
                    req_foe = True
                    break
            if req_foe:
                break

    # Diverging turns from the exact same corridor only conflict if SUMO explicitly flags a crossing lane pair
    if turn_a_key[0] == turn_b_key[0] and not req_foe:
        return None

    is_merge = opt_a.to_corridor == opt_b.to_corridor and turn_a_key[0] != turn_b_key[0]

    best_min_dist = math.inf
    best_pair: tuple[_ResampledSpline, _ResampledSpline, np.ndarray, int, int] | None = None
    same_target_lane = False

    s_a_in_list: list[float] = []
    s_a_out_list: list[float] = []
    s_b_in_list: list[float] = []
    s_b_out_list: list[float] = []

    for sp_a in splines_a:
        for sp_b in splines_b:
            if sp_a.to_lane_id and sp_a.to_lane_id == sp_b.to_lane_id and turn_a_key[0] != turn_b_key[0]:
                same_target_lane = True

            diff = sp_a.xy[:, None, :] - sp_b.xy[None, :, :]
            dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
            flat_idx = int(np.argmin(dist_mat))
            ia, ib = divmod(flat_idx, dist_mat.shape[1])
            min_d = float(dist_mat[ia, ib])

            # Swept body width envelope (~1.9m vehicle width + 0.35m clearance => ~2.25m, strictly < 3.2m lane spacing)
            swept_thresh = min(2.30, 0.5 * (min(sp_a.width_m, 3.4) + min(sp_b.width_m, 3.4)) * 0.70)
            mask = dist_mat <= swept_thresh
            if bool(mask.any()):
                a_indices = np.flatnonzero(mask.any(axis=1))
                b_indices = np.flatnonzero(mask.any(axis=0))
                s_a_in_list.append(float(sp_a.s_m[int(a_indices[0])]))
                s_a_out_list.append(float(sp_a.s_m[int(a_indices[-1])]))
                s_b_in_list.append(float(sp_b.s_m[int(b_indices[0])]))
                s_b_out_list.append(float(sp_b.s_m[int(b_indices[-1])]))

            if min_d < best_min_dist:
                best_min_dist = min_d
                best_pair = (sp_a, sp_b, dist_mat, ia, ib)

    if best_pair is None:
        return None

    # If regulated foe table says NOT foes and centerlines stay > 1.95m apart, do not create false conflict
    if has_req_mat and not req_foe and best_min_dist > 1.95:
        return None

    # On unregulated junctions, require physical swept-hull overlap or shared target lane merge
    if not has_req_mat and not s_a_in_list and not same_target_lane:
        return None

    # On regulated junctions where req_foe is True (e.g. downstream merge just past via spline end)
    sp_a, sp_b, _, ia, ib = best_pair
    via_a_len = max(0.5, float(opt_a.via_length_m))
    via_b_len = max(0.5, float(opt_b.via_length_m))

    if s_a_in_list:
        sa_in = float(np.clip(min(s_a_in_list), 0.0, via_a_len))
        sa_out = float(np.clip(max(s_a_out_list), sa_in, via_a_len))
        sb_in = float(np.clip(min(s_b_in_list), 0.0, via_b_len))
        sb_out = float(np.clip(max(s_b_out_list), sb_in, via_b_len))
    elif req_foe or same_target_lane:
        sa_star = float(sp_a.s_m[ia])
        sb_star = float(sp_b.s_m[ib])
        half_win = 2.25
        sa_in = float(np.clip(sa_star - half_win, 0.0, via_a_len))
        sa_out = float(np.clip(sa_star + half_win, sa_in, via_a_len))
        sb_in = float(np.clip(sb_star - half_win, 0.0, via_b_len))
        sb_out = float(np.clip(sb_star + half_win, sb_in, via_b_len))
    else:
        return None

    c_xy = (
        0.5 * float(sp_a.xy[ia, 0] + sp_b.xy[ib, 0]),
        0.5 * float(sp_a.xy[ia, 1] + sp_b.xy[ib, 1]),
    )
    tx_a, ty_a = float(sp_a.tangents[ia, 0]), float(sp_a.tangents[ia, 1])
    tx_b, ty_b = float(sp_b.tangents[ib, 0]), float(sp_b.tangents[ib, 1])
    cross = tx_a * ty_b - ty_a * tx_b
    dot = tx_a * tx_b + ty_a * ty_b
    cross_angle = float(math.atan2(cross, dot))

    return ConflictCellSpec(
        turn_a=turn_a_key,
        turn_b=turn_b_key,
        s_a_in_m=sa_in,
        s_a_out_m=sa_out,
        s_b_in_m=sb_in,
        s_b_out_m=sb_out,
        conflict_xy=c_xy,
        crossing_angle_rad=cross_angle,
        via_a_length_m=via_a_len,
        via_b_length_m=via_b_len,
        is_merge=bool(is_merge),
    )


def _match_junction_id_from_special_edge(edge_id: str, junction_ids: set[str]) -> str | None:
    raw_body = edge_id[1:] if edge_id.startswith(":") else edge_id
    matched: str | None = None
    for cand_jid in junction_ids:
        if raw_body.startswith(f"{cand_jid}_"):
            if matched is None or len(cand_jid) > len(matched):
                matched = cand_jid
    return matched


def load_or_build_topology(
    source: ScenarioConfig | Path | str,
    *,
    network_id: str | None = None,
    poly_xml_path: Path | str | None = None,
    junction_control_mode: JunctionControlMode | None = None,
    repo_root: Path | str | None = None,
) -> RoadTopology:
    """Parse and validate a SUMO ``.net.xml`` into a unified :class:`~swarm.contracts.RoadTopology`."""
    resolved_poly_str: str | None = None
    mode_override: JunctionControlMode | None = junction_control_mode

    if isinstance(source, ScenarioConfig):
        net_path, poly_p = source.resolve_paths(repo_root=repo_root, must_exist=True)
        net_id = network_id or source.network_id
        resolved_poly_str = str(poly_p) if poly_p is not None else None
        if mode_override is None:
            mode_override = source.junction_control_mode
    elif isinstance(source, (Path, str)):
        net_path = Path(source)
        if not net_path.is_absolute() and repo_root is not None:
            net_path = (Path(repo_root) / net_path).resolve()
        else:
            net_path = net_path.resolve()
        if not net_path.is_file():
            raise ConfigValidationError(
                f"Network XML file does not exist: {net_path}",
                context={"net_xml_path": str(net_path)},
            )
        net_id = network_id or net_path.stem.replace(".net", "")
        if poly_xml_path is not None:
            pp = Path(poly_xml_path)
            if not pp.is_absolute() and repo_root is not None:
                pp = (Path(repo_root) / pp).resolve()
            else:
                pp = pp.resolve()
            if not pp.is_file():
                raise ConfigValidationError(
                    f"Polygon XML file does not exist: {pp}",
                    context={"poly_xml_path": str(pp)},
                )
            resolved_poly_str = str(pp)
    else:
        raise ConfigValidationError(
            f"Unsupported source type {type(source).__name__} passed to load_or_build_topology."
        )

    if mode_override is not None and mode_override not in JUNCTION_CONTROL_MODES:
        raise ConfigValidationError(
            f"Invalid junction_control_mode={mode_override!r}; expected {list(JUNCTION_CONTROL_MODES)}."
        )

    mtime_ns = net_path.stat().st_mtime_ns
    cache_key = (str(net_path), mtime_ns, resolved_poly_str, net_id, mode_override)
    if cache_key in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[cache_key]

    xml_root = ET.parse(net_path).getroot()
    (
        req_matrices,
        tls_link_counts,
        junc_polygons,
        crossing_edges_by_id,
        crossing_tls_link_by_id,
    ) = _parse_junction_foe_tables_and_shapes(xml_root)
    net = sumolib.net.readNet(str(net_path), withInternal=True)

    normal_edges = [e for e in net.getEdges() if not e.isSpecial() and _passenger_lane_count(e) > 0]
    if not normal_edges:
        raise TopologyIntegrityError(
            f"Network {net_path} contains zero passenger-drivable normal edges.",
            context={"net_xml_path": str(net_path)},
        )

    edge_by_id: dict[str, sumolib.net.edge.Edge] = {e.getID(): e for e in normal_edges}
    valid_edge_ids = set(edge_by_id.keys())

    # Identify TLS-controlled junction node IDs
    tls_by_node_id: dict[str, str] = {}
    for tls in net.getTrafficLights():
        tls_id = tls.getID()
        for in_lane, _, _ in tls.getConnections():
            in_edge = in_lane.getEdge()
            if in_edge.isSpecial():
                continue
            nid = in_edge.getToNode().getID()
            if nid in tls_by_node_id and tls_by_node_id[nid] != tls_id:
                raise TopologyIntegrityError(
                    f"Junction {nid!r} is controlled by multiple distinct TLS IDs "
                    f"({tls_by_node_id[nid]!r}, {tls_id!r}).",
                    context={"junction_id": nid},
                )
            tls_by_node_id[nid] = tls_id

    out_targets_of_edge: dict[str, set[str]] = {}
    in_sources_of_edge: dict[str, set[str]] = {eid: set() for eid in valid_edge_ids}
    conns_by_edge: dict[str, list[sumolib.net.connection.Connection]] = {}

    for eid, edge in edge_by_id.items():
        conns = _non_turnaround_passenger_connections(edge, valid_edge_ids)
        conns_by_edge[eid] = conns
        targets = {c.getTo().getID() for c in conns}
        out_targets_of_edge[eid] = targets
        for tgt in targets:
            in_sources_of_edge[tgt].add(eid)

    # Identify pure internal split/continuation nodes (e.g. A0A1 -> A0A1.105 turn-pocket split)
    continuation_next: dict[str, str] = {}
    continuation_prev: dict[str, str] = {}

    for node in net.getNodes():
        nid = node.getID()
        ntype = node.getType()
        if nid in tls_by_node_id or "traffic_light" in ntype:
            continue
        in_e = [e.getID() for e in node.getIncoming() if e.getID() in valid_edge_ids]
        out_e = [e.getID() for e in node.getOutgoing() if e.getID() in valid_edge_ids]
        if not in_e or len(in_e) != len(out_e) or len(in_e) > 2:
            continue

        req_mat = req_matrices.get(nid, np.zeros((0, 0), dtype=bool))
        if req_mat.size > 0 and bool(req_mat.any()):
            continue

        bijective_pairs: list[tuple[str, str]] = []
        valid_split = True
        for ie_id in in_e:
            tgts = out_targets_of_edge[ie_id]
            if len(tgts) != 1:
                valid_split = False
                break
            oe_id = next(iter(tgts))
            if oe_id not in out_e or len(in_sources_of_edge[oe_id]) != 1:
                valid_split = False
                break
            if edge_by_id[oe_id].getToNode().getID() == edge_by_id[ie_id].getFromNode().getID():
                valid_split = False
                break
            bijective_pairs.append((ie_id, oe_id))

        if valid_split and len(bijective_pairs) == len(in_e):
            for ie_id, oe_id in bijective_pairs:
                continuation_next[ie_id] = oe_id
                continuation_prev[oe_id] = ie_id

    visited_edges: set[str] = set()
    raw_chains: list[list[str]] = []

    for eid in sorted(valid_edge_ids):
        if eid in visited_edges or eid in continuation_prev:
            continue
        chain: list[str] = []
        cur: str | None = eid
        while cur is not None and cur not in visited_edges:
            visited_edges.add(cur)
            chain.append(cur)
            nxt = continuation_next.get(cur)
            if nxt is not None and edge_by_id[nxt].getToNode().getID() == edge_by_id[chain[0]].getFromNode().getID():
                break
            cur = nxt
        raw_chains.append(chain)

    for eid in sorted(valid_edge_ids):
        if eid in visited_edges:
            continue
        chain = []
        cur = eid
        while cur is not None and cur not in visited_edges:
            visited_edges.add(cur)
            chain.append(cur)
            cur = continuation_next.get(cur)
        raw_chains.append(chain)

    edge_to_corridor: dict[str, str] = {}
    edge_offset_in_corridor: dict[str, float] = {}
    chain_by_cid: dict[str, list[str]] = {}

    for chain in raw_chains:
        cid = chain[0]
        chain_by_cid[cid] = chain
        cum_offset = 0.0
        for seg_eid in chain:
            edge_to_corridor[seg_eid] = cid
            edge_offset_in_corridor[seg_eid] = float(cum_offset)
            cum_offset += float(edge_by_id[seg_eid].getLength())

    junction_node_ids: set[str] = set()
    incoming_corrs_by_junc: dict[str, list[str]] = {}
    outgoing_corrs_by_junc: dict[str, list[str]] = {}

    for cid, chain in sorted(chain_by_cid.items()):
        from_jid = edge_by_id[chain[0]].getFromNode().getID()
        to_jid = edge_by_id[chain[-1]].getToNode().getID()
        junction_node_ids.add(from_jid)
        junction_node_ids.add(to_jid)
        outgoing_corrs_by_junc.setdefault(from_jid, []).append(cid)
        incoming_corrs_by_junc.setdefault(to_jid, []).append(cid)

    # Build TurnOptions, resampled via splines, and CorridorSpecs
    corridors: dict[str, CorridorSpec] = {}
    successor_corridors: dict[str, tuple[str, ...]] = {}
    predecessor_set: dict[str, set[str]] = {cid: set() for cid in chain_by_cid}
    splines_by_turn: dict[tuple[str, int], list[_ResampledSpline]] = {}

    for cid, chain in sorted(chain_by_cid.items()):
        first_edge = edge_by_id[chain[0]]
        last_edge = edge_by_id[chain[-1]]
        from_jid = first_edge.getFromNode().getID()
        to_jid = last_edge.getToNode().getID()

        offsets = tuple(edge_offset_in_corridor[eid] for eid in chain)
        total_len = float(sum(edge_by_id[eid].getLength() for eid in chain))
        base_lanes = min(_passenger_lane_count(edge_by_id[eid]) for eid in chain)
        has_sidewalk = any(_edge_has_sidewalk(edge_by_id[eid]) for eid in chain)
        weighted_speed = sum(
            float(edge_by_id[eid].getSpeed()) * float(edge_by_id[eid].getLength()) for eid in chain
        ) / max(total_len, 1e-6)

        grouped_conns: dict[str, list[sumolib.net.connection.Connection]] = {}
        for conn in conns_by_edge[last_edge.getID()]:
            to_eid = conn.getTo().getID()
            to_cid = edge_to_corridor.get(to_eid)
            if to_cid is None:
                raise TopologyIntegrityError(
                    f"Outgoing edge {to_eid!r} from {last_edge.getID()!r} is missing from edge_to_corridor.",
                    context={"from_edge": last_edge.getID(), "to_edge": to_eid},
                )
            grouped_conns.setdefault(to_cid, []).append(conn)

        unsorted_turns: list[
            tuple[
                float,
                str,
                str,
                str | None,
                tuple[int, ...],
                tuple[int, ...],
                str | None,
                float,
                float,
                list[_ResampledSpline],
            ]
        ] = []
        for to_cid, c_list in grouped_conns.items():
            target_first_eid = chain_by_cid[to_cid][0]
            to_edge_obj = edge_by_id[target_first_eid]
            angle = compute_turn_angle_rad(last_edge, to_edge_obj)
            tls_ids_present = {c.getTLSID() for c in c_list if c.getTLSID()}
            if len(tls_ids_present) > 1:
                raise TopologyIntegrityError(
                    f"Turn {last_edge.getID()!r}->{target_first_eid!r} spans multiple TLS IDs {tls_ids_present}.",
                    context={"from_edge": last_edge.getID(), "to_edge": target_first_eid},
                )
            tls_id_val = next(iter(tls_ids_present)) if tls_ids_present else tls_by_node_id.get(to_jid)
            tls_links = tuple(sorted({int(c.getTLLinkIndex()) for c in c_list if int(c.getTLLinkIndex()) >= 0}))
            req_indices = tuple(
                sorted({int(c.getJunctionIndex()) for c in c_list if int(c.getJunctionIndex()) >= 0})
            )

            ordered_c = sorted(
                c_list,
                key=lambda c: (int(c.getFromLane().getIndex()), int(c.getToLane().getIndex())),
            )
            via_ids: list[str] = []
            via_lens: list[float] = []
            radii: list[float] = []
            turn_splines: list[_ResampledSpline] = []

            for c_obj in ordered_c:
                v_id, v_pts, v_len, v_wid = _trace_connection_via_polyline(c_obj, net)
                if v_id is not None:
                    via_ids.append(v_id)
                via_lens.append(v_len)
                radii.append(_estimate_turn_radius_m(v_pts, angle, v_len))
                turn_splines.append(
                    _resample_polyline(
                        v_pts,
                        ds=0.25,
                        width_m=v_wid,
                        to_lane_id=c_obj.getToLane().getID(),
                    )
                )

            rep_via_id = via_ids[len(via_ids) // 2] if via_ids else None
            mean_via_len = max(0.5, float(sum(via_lens) / max(1, len(via_lens))))
            min_turn_rad = max(4.0, float(min(radii)) if radii else 15.0)

            unsorted_turns.append(
                (
                    angle,
                    to_cid,
                    target_first_eid,
                    tls_id_val,
                    tls_links,
                    req_indices,
                    rep_via_id,
                    mean_via_len,
                    min_turn_rad,
                    turn_splines,
                )
            )

        unsorted_turns.sort(key=lambda item: (item[0], item[1], item[2]))
        turn_opts_list: list[TurnOption] = []
        for idx, (
            angle,
            to_cid,
            to_eid,
            tls_id_val,
            tls_links,
            req_indices,
            rep_via_id,
            mean_via_len,
            min_turn_rad,
            turn_splines,
        ) in enumerate(unsorted_turns):
            turn_opts_list.append(
                TurnOption(
                    turn_idx=idx,
                    from_edge=last_edge.getID(),
                    to_corridor=to_cid,
                    to_edge=to_eid,
                    angle_rad=angle,
                    tls_id=tls_id_val,
                    tls_link_indices=tls_links,
                    junction_req_indices=req_indices,
                    via_lane_id=rep_via_id,
                    via_length_m=mean_via_len,
                    turn_radius_m=min_turn_rad,
                )
            )
            splines_by_turn[(cid, idx)] = turn_splines

        turn_options = tuple(turn_opts_list)
        is_entry = len(in_sources_of_edge[chain[0]]) == 0

        if len(turn_options) == 0:
            non_returning_out = [
                ocid
                for ocid in outgoing_corrs_by_junc.get(to_jid, [])
                if edge_by_id[chain_by_cid[ocid][-1]].getToNode().getID() != from_jid
            ]
            is_exit = len(non_returning_out) == 0
        else:
            is_exit = False

        corridors[cid] = CorridorSpec(
            corridor_id=cid,
            edges=tuple(chain),
            edge_offsets_m=offsets,
            from_junction=from_jid,
            to_junction=to_jid,
            length_m=total_len,
            base_lanes=base_lanes,
            speed_limit_mps=float(weighted_speed),
            turn_options=turn_options,
            is_entry_fringe=is_entry,
            is_exit_fringe=is_exit,
            has_sidewalk=has_sidewalk,
        )

        succs = tuple(t.to_corridor for t in turn_options)
        successor_corridors[cid] = succs
        for scid in succs:
            predecessor_set[scid].add(cid)

    predecessor_corridors: dict[str, tuple[str, ...]] = {
        cid: tuple(sorted(preds)) for cid, preds in predecessor_set.items()
    }

    # Index pedestrian crossing edges by junction
    crossings_by_junc: dict[str, list[sumolib.net.edge.Edge]] = {jid: [] for jid in junction_node_ids}
    for edge in net.getEdges():
        if edge.getFunction() != "crossing":
            continue
        ce_id = edge.getID()
        owner_jid = _match_junction_id_from_special_edge(ce_id, junction_node_ids)
        if owner_jid is None:
            for crossed_eid in crossing_edges_by_id.get(ce_id, ()):
                if crossed_eid in edge_by_id:
                    cand_to = edge_by_id[crossed_eid].getToNode().getID()
                    cand_fr = edge_by_id[crossed_eid].getFromNode().getID()
                    if cand_to in junction_node_ids:
                        owner_jid = cand_to
                        break
                    if cand_fr in junction_node_ids:
                        owner_jid = cand_fr
                        break
        if owner_jid is not None and owner_jid in crossings_by_junc:
            crossings_by_junc[owner_jid].append(edge)

    # Build JunctionSpecs with exact 2D conflict_cells, crosswalks, & foe matrices
    junctions: dict[str, JunctionSpec] = {}
    all_crosswalks: dict[str, CrosswalkSpec] = {}
    network_is_unregulated = (
        not tls_link_counts
        and any(net.getNode(nj).getType() == "unregulated" for nj in junction_node_ids)
    )

    for jid in sorted(junction_node_ids):
        node = net.getNode(jid)
        cx, cy = node.getCoord()
        ntype = node.getType()
        inc_corrs = tuple(sorted(incoming_corrs_by_junc.get(jid, [])))
        out_corrs = tuple(sorted(outgoing_corrs_by_junc.get(jid, [])))
        tls_id = tls_by_node_id.get(jid)

        if mode_override == "unregulated" or (
            mode_override is None and (ntype == "unregulated" or network_is_unregulated)
        ):
            junc_mode: JunctionControlMode = "unregulated"
        else:
            junc_mode = "regulated"

        req_mat = req_matrices.get(jid, np.zeros((0, 0), dtype=bool))
        total_turns_across_junc = sum(len(corridors[ic].turn_options) for ic in inc_corrs)
        if (
            junc_mode == "regulated"
            and ntype != "unregulated"
            and len(inc_corrs) > 1
            and total_turns_across_junc > 1
            and req_mat.size == 0
        ):
            raise TopologyIntegrityError(
                f"Multi-approach regulated junction {jid!r} is missing <request index=k foes=.../> entries in {net_path}.",
                context={"junction_id": jid, "incoming_corridors": list(inc_corrs)},
            )

        if tls_id is not None:
            if tls_id not in tls_link_counts:
                raise TopologyIntegrityError(
                    f"Junction {jid!r} references TLS {tls_id!r} missing from <tlLogic> definitions.",
                    context={"junction_id": jid, "tls_id": tls_id},
                )
            n_tls = tls_link_counts[tls_id]
            tls_foe = np.zeros((n_tls, n_tls), dtype=bool)
            reqs_for_tls_link: dict[int, set[int]] = {l_idx: set() for l_idx in range(n_tls)}
            for conn in node.getConnections():
                tl_idx = int(conn.getTLLinkIndex())
                rq_idx = int(conn.getJunctionIndex())
                if 0 <= tl_idx < n_tls and 0 <= rq_idx < req_mat.shape[0]:
                    reqs_for_tls_link[tl_idx].add(rq_idx)

            for l1 in range(n_tls):
                for l2 in range(l1 + 1, n_tls):
                    conflict = any(
                        bool(req_mat[r1, r2])
                        for r1 in reqs_for_tls_link[l1]
                        for r2 in reqs_for_tls_link[l2]
                    )
                    if conflict:
                        tls_foe[l1, l2] = True
                        tls_foe[l2, l1] = True
        else:
            n_tls = 0
            tls_foe = np.zeros((0, 0), dtype=bool)

        # Compute exact 2D swept-polygon ConflictCellSpecs for all distinct movement pairs at jid
        all_junc_turns: list[tuple[tuple[str, int], TurnOption]] = []
        for ic in inc_corrs:
            for opt in corridors[ic].turn_options:
                all_junc_turns.append(((ic, opt.turn_idx), opt))

        conflict_cells_list: list[ConflictCellSpec] = []
        for idx_a in range(len(all_junc_turns)):
            key_a, opt_a = all_junc_turns[idx_a]
            sp_a = splines_by_turn.get(key_a, [])
            for idx_b in range(idx_a + 1, len(all_junc_turns)):
                key_b, opt_b = all_junc_turns[idx_b]
                sp_b = splines_by_turn.get(key_b, [])
                cell = _compute_pair_conflict_cell(key_a, opt_a, sp_a, key_b, opt_b, sp_b, req_mat)
                if cell is not None:
                    conflict_cells_list.append(cell)

        # Build CrosswalkSpecs for all crossings at jid
        junc_crosswalks: list[CrosswalkSpec] = []
        for c_edge in sorted(crossings_by_junc.get(jid, []), key=lambda e: e.getID()):
            cw_id = c_edge.getID()
            c_lanes = c_edge.getLanes()
            if not c_lanes:
                continue
            c_lane = c_lanes[0]
            raw_shape = [(float(pt[0]), float(pt[1])) for pt in c_lane.getShape()]
            if len(raw_shape) < 2:
                continue
            cw_len = max(0.5, float(c_lane.getLength()))
            cw_wid = max(0.5, float(c_lane.getWidth()) if c_lane.getWidth() > 0 else 3.5)
            cw_spline = _resample_polyline(raw_shape, ds=0.25, width_m=cw_wid)
            mid_idx = cw_spline.xy.shape[0] // 2
            center_xy = (float(cw_spline.xy[mid_idx, 0]), float(cw_spline.xy[mid_idx, 1]))

            crossed_candidates = crossing_edges_by_id.get(cw_id, ())
            anchor_eid = ""
            for cand_eid in crossed_candidates:
                if cand_eid in edge_to_corridor:
                    anchor_eid = cand_eid
                    break
            if not anchor_eid and crossed_candidates:
                anchor_eid = crossed_candidates[0]
            if not anchor_eid and inc_corrs:
                anchor_eid = corridors[inc_corrs[0]].edges[-1]

            conf_turns: list[tuple[str, int]] = []
            s_in_vals: list[float] = []
            s_out_vals: list[float] = []
            cw_thresh = 0.5 * cw_wid + 1.10

            for turn_key, opt in all_junc_turns:
                t_splines = splines_by_turn.get(turn_key, [])
                t_s_in: list[float] = []
                t_s_out: list[float] = []
                for tsp in t_splines:
                    diff = tsp.xy[:, None, :] - cw_spline.xy[None, :, :]
                    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
                    hit = dmat <= cw_thresh
                    if bool(hit.any()):
                        idxs = np.flatnonzero(hit.any(axis=1))
                        t_s_in.append(float(tsp.s_m[int(idxs[0])]))
                        t_s_out.append(float(tsp.s_m[int(idxs[-1])]))
                if t_s_in:
                    vlen = max(0.5, float(opt.via_length_m))
                    s0 = float(np.clip(min(t_s_in), 0.0, vlen))
                    s1 = float(np.clip(max(t_s_out), s0, vlen))
                    conf_turns.append(turn_key)
                    s_in_vals.append(s0)
                    s_out_vals.append(s1)

            cw_tls_idx = crossing_tls_link_by_id.get(cw_id)
            if cw_tls_idx is not None and (tls_id is None or cw_tls_idx >= n_tls):
                cw_tls_idx = None

            cw_spec = CrosswalkSpec(
                crosswalk_id=cw_id,
                junction_id=jid,
                edge_id=anchor_eid,
                length_m=cw_len,
                width_m=cw_wid,
                center_xy=center_xy,
                shape_xy=tuple(raw_shape),
                conflicting_turns=tuple(conf_turns),
                s_conflict_in_m=tuple(s_in_vals),
                s_conflict_out_m=tuple(s_out_vals),
                tls_link_index=cw_tls_idx,
            )
            junc_crosswalks.append(cw_spec)
            all_crosswalks[cw_id] = cw_spec

        poly_pts = junc_polygons.get(jid, ())
        if not poly_pts:
            raw_nshape = node.getShape()
            if raw_nshape:
                poly_pts = tuple((float(p[0]), float(p[1])) for p in raw_nshape)

        junctions[jid] = JunctionSpec(
            junction_id=jid,
            tls_id=tls_id,
            coord_xy=(float(cx), float(cy)),
            incoming_corridors=inc_corrs,
            outgoing_corridors=out_corrs,
            num_tls_links=n_tls,
            tls_link_foe_matrix=tls_foe,
            req_foe_matrix=req_mat,
            control_mode=junc_mode,
            conflict_cells=tuple(conflict_cells_list),
            crosswalks=tuple(junc_crosswalks),
            polygon_xy=poly_pts,
        )

    # Unify tls_link_foe_matrix across any multi-node joined traffic lights (e.g., OSM joinedS_*)
    juncs_by_tls_id: dict[str, list[str]] = {}
    for jid_k, jspec_k in junctions.items():
        if jspec_k.tls_id is not None and jspec_k.num_tls_links > 0:
            juncs_by_tls_id.setdefault(jspec_k.tls_id, []).append(jid_k)
    for shared_jids in juncs_by_tls_id.values():
        if len(shared_jids) > 1:
            unified_foe = np.logical_or.reduce(
                [junctions[jid_k].tls_link_foe_matrix for jid_k in shared_jids]
            )
            np.fill_diagonal(unified_foe, False)
            for jid_k in shared_jids:
                junctions[jid_k] = replace(junctions[jid_k], tls_link_foe_matrix=unified_foe.copy())

    topology = RoadTopology(
        network_id=net_id,
        net_xml_path=str(net_path),
        poly_xml_path=resolved_poly_str,
        corridors=corridors,
        edge_to_corridor=edge_to_corridor,
        edge_offset_in_corridor=edge_offset_in_corridor,
        junctions=junctions,
        successor_corridors=successor_corridors,
        predecessor_corridors=predecessor_corridors,
        crosswalks=all_crosswalks,
    )
    _TOPOLOGY_CACHE[cache_key] = topology
    return topology


def build_internal_edge_lookup(topology: RoadTopology) -> dict[str, InternalEdgeMapping]:
    """Precompute O(1) mapping for all SUMO ``':'`` internal edges (junctions & split pockets)."""
    net_path = Path(topology.net_xml_path)
    mtime_ns = net_path.stat().st_mtime_ns
    cache_key = (str(net_path), mtime_ns)
    if cache_key in _INTERNAL_MAP_CACHE:
        return _INTERNAL_MAP_CACHE[cache_key]

    net = sumolib.net.readNet(str(net_path), withInternal=True)
    junc_id_set = set(topology.junctions.keys())
    mapping: dict[str, InternalEdgeMapping] = {}

    for edge in net.getEdges():
        if not edge.isSpecial():
            continue
        eid = edge.getID()
        q: deque[sumolib.net.edge.Edge] = deque([edge])
        seen: set[str] = {eid}
        target_normal: str | None = None
        while q:
            cur = q.popleft()
            for out_e in cur.getOutgoing():
                oid = out_e.getID()
                if not out_e.isSpecial() and oid in topology.edge_to_corridor:
                    target_normal = oid
                    break
                if out_e.isSpecial() and oid not in seen:
                    seen.add(oid)
                    q.append(out_e)
            if target_normal is not None:
                break

        if target_normal is None:
            q_in: deque[sumolib.net.edge.Edge] = deque([edge])
            seen_in: set[str] = {eid}
            while q_in:
                cur = q_in.popleft()
                for in_e in cur.getIncoming():
                    iid = in_e.getID()
                    if not in_e.isSpecial() and iid in topology.edge_to_corridor:
                        target_normal = iid
                        break
                    if in_e.isSpecial() and iid not in seen_in:
                        seen_in.add(iid)
                        q_in.append(in_e)
                if target_normal is not None:
                    break

        if target_normal is None:
            continue

        cid = topology.edge_to_corridor[target_normal]
        offset = topology.edge_offset_in_corridor[target_normal]

        node_id = edge.getFromNode().getID()
        if node_id not in junc_id_set:
            in_junc = _match_junction_id_from_special_edge(eid, junc_id_set)
        else:
            in_junc = node_id

        mapping[eid] = InternalEdgeMapping(
            corridor_id=cid,
            anchor_edge_id=target_normal,
            corridor_pos_m=float(offset),
            in_junction_id=in_junc,
        )

    _INTERNAL_MAP_CACHE[cache_key] = mapping
    return mapping


__all__ = [
    "InternalEdgeMapping",
    "build_internal_edge_lookup",
    "compute_turn_angle_rad",
    "load_or_build_topology",
]
