"""Candidate and directed DBN graph data structures plus strict-DAG priority orientation."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from nextgen.dbn.features import (
    DBN_GRAPH_SCHEMA_VERSION,
    EDGE_FEAT_DIM,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_NAMES,
    EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
)
from nextgen.dbn.kinematics import PRIORITY_LANE_EPS

_CAND_ARRAY_FIELDS: tuple[tuple[str, Any], ...] = (
    ("node_types", np.int64),
    ("node_feats", np.float32),
    ("free_conflict_eta", np.float32),
    ("priority_anchor", np.float32),
    ("pair_u", np.int64),
    ("pair_v", np.int64),
    ("pair_edge_type", np.int64),
    ("pair_conflict_subtype", np.int64),
    ("pair_fixed_dir", bool),
    ("edge_feats_uv", np.float32),
    ("edge_feats_vu", np.float32),
    ("tau_in_u", np.float32),
    ("tau_out_u", np.float32),
    ("tau_in_v", np.float32),
    ("tau_out_v", np.float32),
    ("d_enter_u", np.float32),
    ("d_exit_u", np.float32),
    ("d_enter_v", np.float32),
    ("d_exit_v", np.float32),
    ("follow_gap_m", np.float32),
    ("overlap_uv", np.float32),
    ("overlap_vu", np.float32),
)


@dataclass(frozen=True)
class CandidateGraph:
    """Causal per-intersection candidate interaction graph before priority DAG orientation."""

    junction_id: str
    node_ids: tuple[str, ...]
    node_types: np.ndarray
    node_feats: np.ndarray
    free_conflict_eta: np.ndarray
    priority_anchor: np.ndarray
    pair_u: np.ndarray
    pair_v: np.ndarray
    pair_edge_type: np.ndarray
    pair_conflict_subtype: np.ndarray
    pair_fixed_dir: np.ndarray
    edge_feats_uv: np.ndarray
    edge_feats_vu: np.ndarray
    tau_in_u: np.ndarray
    tau_out_u: np.ndarray
    tau_in_v: np.ndarray
    tau_out_v: np.ndarray
    d_enter_u: np.ndarray
    d_exit_u: np.ndarray
    d_enter_v: np.ndarray
    d_exit_v: np.ndarray
    follow_gap_m: np.ndarray
    overlap_uv: np.ndarray
    overlap_vu: np.ndarray
    follow_pairs_ordered: tuple[tuple[int, int], ...]

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_pairs(self) -> int:
        return int(self.pair_u.shape[0])

    def to_tensor_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": DBN_GRAPH_SCHEMA_VERSION,
            "junction_id": self.junction_id,
            "node_ids": list(self.node_ids),
            "follow_pairs_ordered": [list(p) for p in self.follow_pairs_ordered],
        }
        for name, _ in _CAND_ARRAY_FIELDS:
            out[name] = torch.from_numpy(getattr(self, name).copy())
        return out

    @classmethod
    def from_tensor_dict(cls, d: Mapping[str, Any]) -> CandidateGraph:
        ver = d.get("schema_version")
        if ver != DBN_GRAPH_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible CandidateGraph schema_version={ver!r}; "
                f"expected {DBN_GRAPH_SCHEMA_VERSION!r}. "
                "Regenerate dataset under the current schema instead of silently padding legacy tensors."
            )
        kwargs: dict[str, Any] = {
            "junction_id": str(d["junction_id"]),
            "node_ids": tuple(str(x) for x in d["node_ids"]),
            "follow_pairs_ordered": tuple((int(p[0]), int(p[1])) for p in d["follow_pairs_ordered"]),
        }
        for name, dt in _CAND_ARRAY_FIELDS:
            kwargs[name] = d[name].cpu().numpy().astype(dt, copy=False)

        nf = kwargs["node_feats"]
        ef_uv = kwargs["edge_feats_uv"]
        ef_vu = kwargs["edge_feats_vu"]
        if nf.ndim != 2 or nf.shape[1] != NODE_FEAT_DIM:
            raise ValueError(f"Expected node_feats shape [N, {NODE_FEAT_DIM}], got {tuple(nf.shape)}.")
        if ef_uv.ndim != 2 or ef_uv.shape[1] != EDGE_FEAT_DIM or ef_vu.shape != ef_uv.shape:
            raise ValueError(
                f"Expected edge_feats shape [P, {EDGE_FEAT_DIM}], "
                f"got uv={tuple(ef_uv.shape)}, vu={tuple(ef_vu.shape)}."
            )
        return cls(**kwargs)


def _safe_json_float(val: float, decimals: int = 6) -> float | str:
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    if math.isnan(val):
        return "nan"
    return round(float(val), decimals)


@dataclass(frozen=True)
class DirectedDBNGraph:
    """Strictly acyclic directed intersection DBN graph `G_t = (V_J(t), E_t)`."""

    junction_id: str
    node_ids: tuple[str, ...]
    node_types: np.ndarray
    priority: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    edge_types: np.ndarray
    conflict_subtypes: np.ndarray
    edge_keys: tuple[tuple[str, str], ...]
    edge_feats: np.ndarray
    tau_in_src: np.ndarray
    tau_out_src: np.ndarray
    tau_in_dst: np.ndarray
    tau_out_dst: np.ndarray
    d_enter_dst: np.ndarray
    d_exit_dst: np.ndarray
    follow_gap_m: np.ndarray
    overlap_matrix: np.ndarray
    in_edges: tuple[tuple[int, ...], ...]
    pair_flipped: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return int(self.src.shape[0])

    def topological_order(self) -> list[int]:
        """Deterministic Kahn topological ordering (ties broken by priority desc, then node ID)."""
        n = self.num_nodes
        if n == 0:
            return []
        indeg = [0] * n
        out_adj: list[list[int]] = [[] for _ in range(n)]
        for e in range(self.num_edges):
            u, v = int(self.src[e]), int(self.dst[e])
            if u == v:
                raise ValueError(f"Self-loop detected in DBN graph at node {self.node_ids[u]!r}.")
            out_adj[u].append(v)
            indeg[v] += 1

        def _sort_key(i: int) -> tuple[float, str]:
            return (-float(self.priority[i]), self.node_ids[i])

        queue: deque[int] = deque(sorted([i for i in range(n) if indeg[i] == 0], key=_sort_key))
        order: list[int] = []
        while queue:
            u = queue.popleft()
            order.append(u)
            ready: list[int] = []
            for v in out_adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            if ready:
                ready.sort(key=_sort_key)
                queue.extend(ready)

        if len(order) != n:
            raise ValueError(
                f"Cycle detected in DirectedDBNGraph for junction {self.junction_id!r}: "
                f"visited {len(order)}/{n} nodes."
            )
        return order

    def assert_is_dag(self) -> None:
        pos = {node: idx for idx, node in enumerate(self.topological_order())}
        for e in range(self.num_edges):
            j, i = int(self.src[e]), int(self.dst[e])
            if pos[j] >= pos[i]:
                raise ValueError(f"Topological violation on edge {j}->{i} in {self.junction_id!r}.")
            if int(self.edge_types[e]) == EDGE_TYPE_PEDESTRIAN:
                if int(self.node_types[j]) != NODE_TYPE_PEDESTRIAN or int(self.node_types[i]) != NODE_TYPE_VEHICLE:
                    raise ValueError(f"PEDESTRIAN edge {j}->{i} must orient pedestrian -> vehicle.")
                if not math.isinf(float(self.priority[j])) or float(self.priority[j]) <= 0.0:
                    raise ValueError(f"Pedestrian root node {self.node_ids[j]!r} must have +inf priority.")
            elif float(self.priority[j]) < float(self.priority[i]) - 1e-12:
                raise ValueError(f"Edge {self.node_ids[j]}->{self.node_ids[i]} violates priority ordering.")

    def to_inspectable_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "nodes": [
                {
                    "idx": i,
                    "id": self.node_ids[i],
                    "node_type": (
                        "PEDESTRIAN" if int(self.node_types[i]) == NODE_TYPE_PEDESTRIAN else "VEHICLE"
                    ),
                    "priority": _safe_json_float(float(self.priority[i])),
                }
                for i in range(self.num_nodes)
            ],
            "edges": [
                {
                    "idx": e,
                    "src_id": self.edge_keys[e][0],
                    "dst_id": self.edge_keys[e][1],
                    "src_idx": int(self.src[e]),
                    "dst_idx": int(self.dst[e]),
                    "edge_type": EDGE_TYPE_NAMES[int(self.edge_types[e])],
                    "tau_in_src": round(float(self.tau_in_src[e]), 4),
                    "tau_out_src": round(float(self.tau_out_src[e]), 4),
                    "tau_in_dst": round(float(self.tau_in_dst[e]), 4),
                    "tau_out_dst": round(float(self.tau_out_dst[e]), 4),
                }
                for e in range(self.num_edges)
            ],
            "topological_order": [self.node_ids[i] for i in self.topological_order()],
        }


def _follow_dag_topological_order(cand: CandidateGraph) -> tuple[list[int], list[list[int]]]:
    n = cand.num_nodes
    out_adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    seen: set[tuple[int, int]] = set()
    for lead_idx, foll_idx in cand.follow_pairs_ordered:
        u, v = int(lead_idx), int(foll_idx)
        if u != v and (u, v) not in seen:
            seen.add((u, v))
            out_adj[u].append(v)
            indeg[v] += 1

    queue: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        for v in out_adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(topo) != n:
        raise ValueError(
            f"Cycle detected in physical FOLLOW chains at junction {cand.junction_id!r}: "
            f"visited {len(topo)}/{n} nodes."
        )
    return topo, out_adj


def enforce_lane_monotone_priority(
    cand: CandidateGraph,
    raw_priority: torch.Tensor,
    *,
    lane_eps: float = PRIORITY_LANE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project raw priorities onto the same-lane `FOLLOW`-monotone cone (autograd-safe).

    Returns `(eff_finite, eff_with_inf)` with pedestrians pinned to `+inf` as DAG roots.
    """
    n = cand.num_nodes
    if n == 0:
        empty = raw_priority.new_zeros((0,))
        return empty, empty

    topo, out_adj = _follow_dag_topological_order(cand)
    pi_list = [raw_priority[i] for i in range(n)]
    for u in topo:
        for v in out_adj[u]:
            pi_list[v] = torch.minimum(pi_list[v], pi_list[u] - lane_eps)
    eff_fin = torch.stack(pi_list, dim=0)

    is_ped = torch.as_tensor(cand.node_types == NODE_TYPE_PEDESTRIAN, device=raw_priority.device)
    eff_inf = (
        torch.where(is_ped, torch.full_like(eff_fin, float("inf")), eff_fin)
        if bool(is_ped.any())
        else eff_fin
    )
    return eff_fin, eff_inf


def orient_candidate_graph(
    cand: CandidateGraph,
    raw_priority: torch.Tensor | np.ndarray,
    *,
    lane_eps: float = PRIORITY_LANE_EPS,
    verify_dag: bool = False,
) -> tuple[DirectedDBNGraph, torch.Tensor, torch.Tensor]:
    """Orient every candidate pair into a strictly acyclic `DirectedDBNGraph`."""
    raw_t = (
        torch.as_tensor(raw_priority, dtype=torch.float32)
        if isinstance(raw_priority, np.ndarray)
        else raw_priority
    )
    eff_fin, eff_inf = enforce_lane_monotone_priority(cand, raw_t, lane_eps=lane_eps)
    n, p = cand.num_nodes, cand.num_pairs
    pi_np = eff_inf.detach().cpu().numpy().astype(np.float64, copy=False)

    if p == 0:
        z0i = np.zeros(0, dtype=np.int64)
        z0f = np.zeros(0, dtype=np.float32)
        return (
            DirectedDBNGraph(
                junction_id=cand.junction_id,
                node_ids=cand.node_ids,
                node_types=cand.node_types,
                priority=pi_np,
                src=z0i,
                dst=z0i,
                edge_types=z0i,
                conflict_subtypes=z0i,
                edge_keys=(),
                edge_feats=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
                tau_in_src=z0f,
                tau_out_src=z0f,
                tau_in_dst=z0f,
                tau_out_dst=z0f,
                d_enter_dst=z0f,
                d_exit_dst=z0f,
                follow_gap_m=z0f,
                overlap_matrix=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
                in_edges=tuple(() for _ in range(n)),
                pair_flipped=np.zeros(0, dtype=bool),
            ),
            eff_fin,
            eff_inf,
        )

    src = np.empty(p, dtype=np.int64)
    dst = np.empty(p, dtype=np.int64)
    flipped = np.zeros(p, dtype=bool)
    edge_keys: list[tuple[str, str]] = []
    in_lists: list[list[int]] = [[] for _ in range(n)]

    for e in range(p):
        u, v = int(cand.pair_u[e]), int(cand.pair_v[e])
        if int(cand.pair_edge_type[e]) in (EDGE_TYPE_PEDESTRIAN, EDGE_TYPE_FOLLOW) and bool(cand.pair_fixed_dir[e]):
            flip = False
        else:
            pu, pv = float(pi_np[u]), float(pi_np[v])
            # Total order on (priority desc, node_id asc) guarantees acyclicity across all CONFLICT edges.
            flip = (pv > pu) if pu != pv else (cand.node_ids[v] < cand.node_ids[u])
        flipped[e] = flip
        s_idx, d_idx = (v, u) if flip else (u, v)
        src[e], dst[e] = s_idx, d_idx
        edge_keys.append((cand.node_ids[s_idx], cand.node_ids[d_idx]))
        in_lists[d_idx].append(e)

    graph = DirectedDBNGraph(
        junction_id=cand.junction_id,
        node_ids=cand.node_ids,
        node_types=cand.node_types,
        priority=pi_np,
        src=src,
        dst=dst,
        edge_types=cand.pair_edge_type,
        conflict_subtypes=cand.pair_conflict_subtype,
        edge_keys=tuple(edge_keys),
        edge_feats=np.where(flipped[:, None], cand.edge_feats_vu, cand.edge_feats_uv),
        tau_in_src=np.where(flipped, cand.tau_in_v, cand.tau_in_u),
        tau_out_src=np.where(flipped, cand.tau_out_v, cand.tau_out_u),
        tau_in_dst=np.where(flipped, cand.tau_in_u, cand.tau_in_v),
        tau_out_dst=np.where(flipped, cand.tau_out_u, cand.tau_out_v),
        d_enter_dst=np.where(flipped, cand.d_enter_u, cand.d_enter_v),
        d_exit_dst=np.where(flipped, cand.d_exit_u, cand.d_exit_v),
        follow_gap_m=cand.follow_gap_m.copy(),
        overlap_matrix=np.where(flipped[:, None, None], cand.overlap_vu, cand.overlap_uv),
        in_edges=tuple(tuple(lst) for lst in in_lists),
        pair_flipped=flipped,
    )
    if verify_dag:
        graph.assert_is_dag()
    return graph, eff_fin, eff_inf


__all__ = [
    "CandidateGraph",
    "DirectedDBNGraph",
    "enforce_lane_monotone_priority",
    "orient_candidate_graph",
]
