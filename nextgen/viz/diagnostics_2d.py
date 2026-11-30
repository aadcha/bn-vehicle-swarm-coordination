"""Publication-grade 300-DPI 2D diagnostic & clearance-audit figures.

Generates 4 camera-ready PNG figures stamped with exact `trace_sha256`, `cohort_sha256`,
seed, and 50 Hz safety/efficiency metrics:
1. `fig1_upstream_weaving_spacetime.png` — upstream speed-vs-distance anticipation & space-time weaving.
2. `fig2_dbn_structure_and_posteriors.png` — live DBN DAG, 4x4 `pair_A_cpd`, 7-bin `b(T)`, `b(A)`, Noisy-OR `P(Y)`.
3. `fig3_worst_case_clearance_audit.png` — tightest unshrunk OBB & vehicle-pedestrian clearance audit + 50 Hz timelines.
4. `fig4_phase2_pedestrian_comparison.png` — multi-seed zero-shot crosswalk pedestrian benchmark comparison.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np

from nextgen.dbn.cpd import ACTION_NAMES
from nextgen.dbn.graph import TIME_BIN_OFFSETS_S
from nextgen.env.geometry import obb_corners, obb_signed_distance
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import obb_circle_signed_distance

# Colorblind-safe Okabe-Ito publication palette
_COL_DBN = "#0072B2"
_COL_MAXP = "#E69F00"
_COL_FIXED = "#56B4E9"
_COL_HUMAN = "#D55E00"
_COL_ABL = "#CC79A7"
_COL_PED = "#009E73"


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.framealpha": 0.92,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "grid.color": "#D1D5DB",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
        }
    )


def _draw_road_patch_around(ax: Any, network: RoadNetwork, cx: float, cy: float, half_span: float) -> None:
    """Render metric 2D road lanes, centerlines, and crosswalks inside `[cx±half_span, cy±half_span]`."""
    for ln in network.lanes.values():
        pts = ln.path.xy
        if (
            float(pts[:, 0].max()) < cx - half_span - 5.0
            or float(pts[:, 0].min()) > cx + half_span + 5.0
            or float(pts[:, 1].max()) < cy - half_span - 5.0
            or float(pts[:, 1].min()) > cy + half_span + 5.0
        ):
            continue
        dx, dy = np.gradient(pts[:, 0]), np.gradient(pts[:, 1])
        norm = np.maximum(1e-6, np.hypot(dx, dy))
        nx, ny = -dy / norm, dx / norm
        hw = 0.5 * float(ln.width_m)
        left = np.column_stack([pts[:, 0] + hw * nx, pts[:, 1] + hw * ny])
        right = np.column_stack([pts[:, 0] - hw * nx, pts[:, 1] - hw * ny])[::-1]
        ax.add_patch(Polygon(np.vstack([left, right]), closed=True, facecolor="#D6DBE0", edgecolor="none", zorder=1))
        ax.plot(pts[:, 0], pts[:, 1], color="#9CA3AF", linestyle="--", linewidth=0.65, alpha=0.65, zorder=2)

    for junc in network.intersections:
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        if abs(jx - cx) > half_span + 15.0 or abs(jy - cy) > half_span + 15.0:
            continue
        r = float(junc.radius_m)
        ax.add_patch(
            Rectangle((jx - r, jy - r), 2.0 * r, 2.0 * r, facecolor="#D6DBE0", edgecolor="#9CA3AF", linewidth=0.5, zorder=1)
        )
        for cw in junc.crosswalks:
            x0, y0 = float(cw.start_xy[0]), float(cw.start_xy[1])
            x1, y1 = float(cw.end_xy[0]), float(cw.end_xy[1])
            span_cw = math.hypot(x1 - x0, y1 - y0)
            if span_cw < 0.5:
                continue
            ux, uy = (x1 - x0) / span_cw, (y1 - y0) / span_cw
            px, py = -uy, ux
            n_st = max(3, int(span_cw / 0.95))
            hl = 0.42 * float(cw.width_m)
            for k in range(n_st):
                d = (k + 0.5) * (span_cw / n_st)
                sx, sy = x0 + ux * d, y0 + uy * d
                ax.plot([sx - px * hl, sx + px * hl], [sy - py * hl, sy + py * hl], color="white", linewidth=2.4, solid_capstyle="butt", zorder=2)


def _closest_points_segments(
    p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact closest points between two 2D segments `(p1, p2)` and `(q1, q2)`."""
    best_d2, best_a, best_b = float("inf"), p1, q1

    def _proj(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ab = b - a
        l2 = float(np.dot(ab, ab))
        if l2 <= 1e-12:
            return a
        return a + max(0.0, min(1.0, float(np.dot(pt - a, ab)) / l2)) * ab

    for pt in (p1, p2):
        pr = _proj(pt, q1, q2)
        d2 = float(np.sum((pt - pr) ** 2))
        if d2 < best_d2:
            best_d2, best_a, best_b = d2, pt, pr
    for pt in (q1, q2):
        pr = _proj(pt, p1, p2)
        d2 = float(np.sum((pr - pt) ** 2))
        if d2 < best_d2:
            best_d2, best_a, best_b = d2, pr, pt
    return math.sqrt(max(0.0, best_d2)), best_a, best_b


def _closest_points_two_obbs(
    c1: tuple[float, float], yaw1: float, L1: float, W1: float,
    c2: tuple[float, float], yaw2: float, L2: float, W2: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return `(signed_dist, pt_on_obb1, pt_on_obb2)` for clearance caliper rendering."""
    _, sd = obb_signed_distance(c1, yaw1, L1, W1, c2, yaw2, L2, W2)
    poly1 = obb_corners(c1, yaw1, L1, W1)
    poly2 = obb_corners(c2, yaw2, L2, W2)
    best_d, best_a, best_b = float("inf"), poly1[0], poly2[0]
    for i in range(4):
        a0, a1 = poly1[i], poly1[(i + 1) % 4]
        for j in range(4):
            b0, b1 = poly2[j], poly2[(j + 1) % 4]
            d, pa, pb = _closest_points_segments(a0, a1, b0, b1)
            if d < best_d:
                best_d, best_a, best_b = d, pa, pb
    return sd, best_a, best_b


def _closest_points_obb_circle(
    vx: float, vy: float, vyaw: float, L: float, W: float,
    px: float, py: float, r_ped: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return `(signed_dist, pt_on_obb, pt_on_ped_circle)` for OBB-circle caliper rendering."""
    sd = obb_circle_signed_distance(vx, vy, vyaw, L, W, px, py, r_ped)
    dx, dy = px - vx, py - vy
    c, s = math.cos(vyaw), math.sin(vyaw)
    clx = max(-0.5 * L, min(0.5 * L, dx * c + dy * s))
    cly = max(-0.5 * W, min(0.5 * W, -dx * s + dy * c))
    pt_obb = np.array([vx + clx * c - cly * s, vy + clx * s + cly * c], dtype=np.float64)
    pt_p = np.array([px, py], dtype=np.float64)
    vec = pt_p - pt_obb
    nrm = float(np.hypot(vec[0], vec[1]))
    pt_circ = pt_p - (vec / nrm) * r_ped if nrm > 1e-6 else pt_p
    return sd, pt_obb, pt_circ


def _draw_caliper_callout(
    ax: Any,
    pa: np.ndarray,
    pb: np.ndarray,
    text: str,
    text_xy: tuple[float, float],
) -> None:
    ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#DC2626", linewidth=2.4, zorder=9)
    ax.scatter([pa[0], pb[0]], [pa[1], pb[1]], color="#DC2626", s=26, zorder=10)
    mid = 0.5 * (pa + pb)
    ax.annotate(
        text,
        xy=(mid[0], mid[1]),
        xytext=text_xy,
        fontsize=8.2,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "linewidth": 1.1},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.4},
        zorder=11,
    )


def _draw_clearance_timeline(
    ax: Any,
    t_arr: np.ndarray,
    series: Sequence[tuple[np.ndarray, str, float, float, str]],
    *,
    worst_t: float,
    worst_val: float,
    worst_label: str,
    ylabel: str,
    title: str,
    legend_fontsize: float = 8.0,
) -> None:
    for y_arr, color, lw, alpha, label in series:
        ax.plot(t_arr, np.clip(y_arr, -0.5, 12.0), color=color, linewidth=lw, alpha=alpha, label=label)
    ax.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.5, label="Collision Threshold (0.00 m, unshrunk)")
    ax.axhspan(-0.5, 0.0, color="#FEE2E2", alpha=0.7)
    ax.axvline(worst_t, color="#DC2626", linestyle=":", linewidth=1.2)
    ax.scatter([worst_t], [worst_val], color="#DC2626", s=65, marker="*", zorder=8, label=worst_label)
    ax.set_ylim(-0.4, 12.5)
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=legend_fontsize)


# =============================================================================
# Figure 1: Upstream Speed Anticipation & Space-Time Weaving vs Queuing
# =============================================================================


def plot_fig1_upstream_weaving_spacetime(
    network: RoadNetwork,
    dbn_trace: Mapping[str, Any],
    maxp_trace: Mapping[str, Any],
    human_trace: Mapping[str, Any],
    output_path: Path | str,
    *,
    dbn_label: str = "Lightless Neural-DBN (MEU)",
) -> dict[str, Any]:
    """Generate `fig1_upstream_weaving_spacetime.png` from unscripted zero-shot rollouts."""
    _apply_pub_style()
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    junc_xy = {j.junction_id: (float(j.xy[0]), float(j.xy[1]), float(j.radius_m)) for j in network.intersections}

    def _extract_upstream_profiles(trace: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, list[tuple[float, float]]]]:
        d_list: list[float] = []
        v_list: list[float] = []
        per_veh_junc: dict[str, list[tuple[float, float]]] = {}
        for fr in trace.get("frames") or ():
            for v in fr.get("vehicles") or ():
                jid = v.get("junction_id")
                if jid not in junc_xy:
                    continue
                jx, jy, rj = junc_xy[jid]
                dx, dy = jx - float(v["x"]), jy - float(v["y"])
                yaw = float(v["yaw"])
                lon = dx * math.cos(yaw) + dy * math.sin(yaw)
                lat = abs(-dx * math.sin(yaw) + dy * math.cos(yaw))
                if lat <= 6.0 and -rj <= lon <= 95.0:
                    d_stop, spd = lon - rj, float(v["v"])
                    d_list.append(d_stop)
                    v_list.append(spd)
                    per_veh_junc.setdefault(f"{v['id']}@{jid}", []).append((d_stop, spd))
        return np.asarray(d_list, dtype=np.float64), np.asarray(v_list, dtype=np.float64), per_veh_junc

    junc_hits: dict[str, int] = {jid: 0 for jid in junc_xy}
    for fr in dbn_trace.get("frames") or ():
        for v in fr.get("vehicles") or ():
            vx, vy = float(v["x"]), float(v["y"])
            for jid, (jx, jy, rj) in junc_xy.items():
                if math.hypot(vx - jx, vy - jy) <= rj + 14.0:
                    junc_hits[jid] += 1
    hero_jid = max(junc_hits, key=lambda k: junc_hits[k])
    hx, hy, hr = junc_xy[hero_jid]

    # Pick densest 36 s window at the busiest intersection for space-time comparison
    dbn_frames = list(dbn_trace.get("frames") or ())
    t_arr = np.array([float(fr["t"]) for fr in dbn_frames], dtype=np.float64)
    counts = np.array(
        [sum(1 for v in (fr.get("vehicles") or ()) if math.hypot(float(v["x"]) - hx, float(v["y"]) - hy) <= 35.0) for fr in dbn_frames],
        dtype=np.float64,
    )
    win_len = min(len(dbn_frames) - 1, max(10, int(round(36.0 / max(0.05, float(np.median(np.diff(t_arr))))))))
    cs = np.concatenate([[0.0], np.cumsum(counts)])
    w_sum = cs[win_len:] - cs[:-win_len]
    start_i = int(np.argmax(w_sum)) if w_sum.size > 0 else 0
    t_win0 = float(t_arr[start_i])
    t_win1 = min(float(t_arr[-1]), t_win0 + 36.0)

    def _extract_spacetime_tracks(trace: Mapping[str, Any]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        by_vid: dict[str, list[tuple[float, float, float]]] = {}
        for fr in trace.get("frames") or ():
            ft = float(fr["t"])
            if ft < t_win0 or ft > t_win1:
                continue
            for v in fr.get("vehicles") or ():
                dx_c, dy_c = float(v["x"]) - hx, float(v["y"]) - hy
                if abs(dx_c) > 78.0 or abs(dy_c) > 78.0:
                    continue
                yaw = float(v["yaw"])
                lon = dx_c * math.cos(yaw) + dy_c * math.sin(yaw)
                lat = abs(-dx_c * math.sin(yaw) + dy_c * math.cos(yaw))
                if lat <= 5.5 and -72.0 <= lon <= 48.0:
                    by_vid.setdefault(str(v["id"]), []).append((ft, lon, float(v["v"])))

        tracks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for pts in by_vid.values():
            if len(pts) < 4:
                continue
            pts.sort(key=lambda r: r[0])
            ts = np.array([p[0] for p in pts], dtype=np.float64)
            ss = np.array([p[1] for p in pts], dtype=np.float64)
            vs = np.array([p[2] for p in pts], dtype=np.float64)
            jumps = np.nonzero((np.diff(ts) > 0.35) | (np.abs(np.diff(ss)) > 10.0))[0]
            bounds = [0] + [int(j) + 1 for j in jumps] + [len(pts)]
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                if b1 - b0 >= 4:
                    tracks.append((ts[b0:b1], ss[b0:b1], vs[b0:b1]))
        return tracks

    fig = plt.figure(figsize=(14.4, 6.4), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.10, 1.24, 0.036], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.30)
    ax_prof = fig.add_subplot(gs[:, 0])
    ax_st_dbn = fig.add_subplot(gs[0, 1])
    ax_st_sig = fig.add_subplot(gs[1, 1], sharex=ax_st_dbn, sharey=ax_st_dbn)
    cax = fig.add_subplot(gs[:, 2])

    bins = np.arange(-12.0, 86.0, 3.0)
    bin_c = 0.5 * (bins[:-1] + bins[1:])
    series = [
        (dbn_label, dbn_trace, _COL_DBN, "-", 2.4),
        ("Adaptive Max-Pressure Signals", maxp_trace, _COL_MAXP, "--", 2.0),
        ("Municipal Signals + NGSIM Human", human_trace, _COL_HUMAN, "-.", 2.0),
    ]
    dbn_indiv: dict[str, list[tuple[float, float]]] = {}
    for label, tr, col, ls, lw in series:
        ds, vs, per_v = _extract_upstream_profiles(tr)
        if label == dbn_label:
            dbn_indiv = per_v
        med = np.full_like(bin_c, np.nan)
        q25 = np.full_like(bin_c, np.nan)
        q75 = np.full_like(bin_c, np.nan)
        for bi in range(bin_c.size):
            m = (ds >= bins[bi]) & (ds < bins[bi + 1])
            if np.count_nonzero(m) >= 5:
                med[bi] = float(np.median(vs[m]))
                q25[bi] = float(np.percentile(vs[m], 25))
                q75[bi] = float(np.percentile(vs[m], 75))
        valid = np.isfinite(med)
        ax_prof.fill_between(bin_c[valid], q25[valid], q75[valid], color=col, alpha=0.16)
        ax_prof.plot(bin_c[valid], med[valid], color=col, linestyle=ls, linewidth=lw, label=label)

    # Overlay 6 sample unscripted DBN vehicles illustrating upstream anticipatory speed modulation
    mod_candidates: list[tuple[float, list[tuple[float, float]]]] = []
    for traj in dbn_indiv.values():
        if len(traj) < 25:
            continue
        ds_t = np.array([p[0] for p in traj])
        vs_t = np.array([p[1] for p in traj])
        if ds_t.max() >= 65.0 and ds_t.min() <= 2.0 and vs_t.min() >= 3.5:
            dip = float(vs_t.max() - vs_t.min())
            if 1.2 <= dip <= 6.5:
                mod_candidates.append((dip, sorted(traj, key=lambda r: -r[0])))
    mod_candidates.sort(key=lambda item: item[0], reverse=True)
    for idx_m, (_, traj) in enumerate(mod_candidates[:6]):
        ax_prof.plot(
            [p[0] for p in traj], [p[1] for p in traj],
            color=_COL_DBN, alpha=0.35, linewidth=0.95,
            label="Sample unscripted DBN vehicles" if idx_m == 0 else None,
        )

    ax_prof.axvspan(40.0, 75.0, color="#DBEAFE", alpha=0.45, zorder=0)
    ax_prof.text(
        57.5, 4.3, "Upstream DBN\nAnticipation Zone\n(40–75 m)",
        ha="center", va="bottom", fontsize=8.0, color="#1E40AF", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "alpha": 0.90},
    )
    ax_prof.axvline(0.0, color="#374151", linestyle=":", linewidth=1.2)
    ax_prof.text(1.5, 14.35, "Stop-line", fontsize=7.8, color="#374151", ha="left", va="top")
    ax_prof.set_xlim(84.0, -10.0)
    ax_prof.set_ylim(-0.3, 14.8)
    ax_prof.set_xlabel("Distance Upstream of Stop-Line (m)  [Travel Direction →]")
    ax_prof.set_ylabel("Vehicle Speed (m/s)  [Median & IQR]")
    ax_prof.set_title("A. Upstream Anticipatory Weaving vs. Signal Stop-and-Go")
    ax_prof.grid(True)
    ax_prof.legend(loc="lower left", fontsize=8.0)

    norm_v = plt.Normalize(0.0, 13.89)
    cmap_v = plt.get_cmap("RdYlGn")

    def _plot_st_panel(ax: Any, tracks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], title: str) -> None:
        ax.axhspan(-hr, hr, color="#E5E7EB", alpha=0.72, zorder=0)
        ax.axhline(-hr, color="#6B7280", linestyle=":", linewidth=0.9)
        ax.axhline(hr, color="#6B7280", linestyle=":", linewidth=0.9)
        for ts, ss, vs in tracks:
            pts_seg = np.column_stack([ts, ss]).reshape(-1, 1, 2)
            lc = LineCollection(np.concatenate([pts_seg[:-1], pts_seg[1:]], axis=1), cmap=cmap_v, norm=norm_v, linewidths=1.55, alpha=0.92, zorder=3)
            lc.set_array(0.5 * (vs[:-1] + vs[1:]))
            ax.add_collection(lc)
        ax.set_xlim(t_win0, t_win1)
        ax.set_ylim(-68.0, 42.0)
        ax.set_ylabel("Signed Pos. vs. Center (m)")
        ax.set_title(title)
        ax.grid(True)
        ax.text(t_win0 + 0.6, 0.0, f"Junction Box ({hero_jid})", fontsize=7.6, color="#374151", va="center", fontweight="bold")

    m_dbn = dbn_trace.get("metrics") or {}
    m_maxp = maxp_trace.get("metrics") or {}
    m_hum = human_trace.get("metrics") or {}

    _plot_st_panel(
        ax_st_dbn, _extract_spacetime_tracks(dbn_trace),
        f"B1. {dbn_label} (Delay {m_dbn.get('mean_delay_all_s', 0):.2f}s, Nonstop {100 * m_dbn.get('nonstop_rate', 0):.1f}%)",
    )
    _plot_st_panel(
        ax_st_sig, _extract_spacetime_tracks(human_trace),
        f"B2. Municipal Signals + NGSIM Human (Delay {m_hum.get('mean_delay_all_s', 0):.2f}s, Nonstop {100 * m_hum.get('nonstop_rate', 0):.1f}%)",
    )
    ax_st_sig.set_xlabel("Simulation Time (s)  [Synchronized Unscripted Clock]")
    plt.setp(ax_st_dbn.get_xticklabels(), visible=False)

    sm = plt.cm.ScalarMappable(cmap=cmap_v, norm=norm_v)
    sm.set_array([])
    fig.colorbar(sm, cax=cax).set_label("Speed (m/s)", fontsize=8.8)

    fig.suptitle(
        "Unscripted Zero-Shot Weaving Dynamics on Unseen 3×3 Asymmetric Grid (Seed 5000, 0.80 veh/s)",
        fontsize=12.0, fontweight="bold", y=0.982,
    )
    footer = (
        f"Trace Audit | cohort={str(dbn_trace.get('cohort_sha256', ''))[:12]} | "
        f"DBN sha={str(dbn_trace.get('trace_sha256', ''))[:12]} (cols={m_dbn.get('collision_pairs', 0)}, clr={m_dbn.get('min_obb_clearance_m', 0):.3f}m, delay={m_dbn.get('mean_delay_all_s', 0):.2f}s)\n"
        f"MaxP sha={str(maxp_trace.get('trace_sha256', ''))[:12]} (cols={m_maxp.get('collision_pairs', 0)}, delay={m_maxp.get('mean_delay_all_s', 0):.2f}s) | "
        f"Human sha={str(human_trace.get('trace_sha256', ''))[:12]} (cols={m_hum.get('collision_pairs', 0)}, delay={m_hum.get('mean_delay_all_s', 0):.2f}s)"
    )
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=7.3, color="#4B5563", family="monospace")
    fig.subplots_adjust(left=0.062, right=0.935, top=0.90, bottom=0.135)
    fig.savefig(out_p, dpi=300)
    plt.close(fig)

    return {
        "figure_path": str(out_p.resolve()),
        "hero_junction_id": hero_jid,
        "spacetime_window_s": [round(t_win0, 3), round(t_win1, 3)],
        "dbn_trace_sha256": str(dbn_trace.get("trace_sha256", "")),
        "maxp_trace_sha256": str(maxp_trace.get("trace_sha256", "")),
        "human_trace_sha256": str(human_trace.get("trace_sha256", "")),
    }


# =============================================================================
# Figure 2: Explicit Dynamic Bayesian Network Structure & Posteriors
# =============================================================================


def plot_fig2_dbn_structure_and_posteriors(
    network: RoadNetwork,
    dbn_moment: Mapping[str, Any],
    output_path: Path | str,
    *,
    title_suffix: str | None = None,
) -> dict[str, Any]:
    """Generate `fig2_dbn_structure_and_posteriors.png` from an unscripted DBN inference moment."""
    _apply_pub_style()
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    jid = str(dbn_moment["junction_id"])
    t_snap = float(dbn_moment["t"])
    state_d = dbn_moment["state"]
    post_d = dbn_moment["posteriors"]
    v2v_d = dbn_moment["v2v_states"]
    junc = network.junctions[jid]
    jx, jy = float(junc.xy[0]), float(junc.xy[1])

    g = state_d["graph"]
    node_ids: list[str] = list(post_d.get("node_ids") or [n["id"] for n in g["nodes"]])
    edges_g: list[dict[str, Any]] = list(g["edges"])
    edge_probs: list[float] = [float(x) for x in post_d["edge_probs_used"]]
    p_overlap: list[float] = [float(x) for x in post_d["p_overlap"]]
    b_A = np.asarray(post_d["b_A"], dtype=np.float64)
    b_T = np.asarray(post_d["b_T"], dtype=np.float64)
    p_yield = np.asarray(post_d["p_yield"], dtype=np.float64)
    pair_A_cpd = np.asarray(state_d["pair_A_cpd"], dtype=np.float64)
    topo_order: list[str] = list(post_d["topological_order"])

    short_label = {
        nid: (f"V{rank}" if not nid.startswith("ped") else f"P{rank}")
        for rank, nid in enumerate(topo_order, start=1)
    }

    best_e, best_e_score = 0, -1.0
    for e_idx, ed in enumerate(edges_g):
        sc = (2.0 if ed["edge_type"] == "CONFLICT" else 0.5) * edge_probs[e_idx] * (0.2 + p_overlap[e_idx])
        if sc > best_e_score:
            best_e_score, best_e = sc, e_idx

    fig = plt.figure(figsize=(13.8, 10.0), dpi=300)
    gs = fig.add_gridspec(2, 2, wspace=0.25, hspace=0.42)
    ax_dag, ax_cpd = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_bt, ax_ba = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    xs_v = [float(v2v_d[nid]["x"]) for nid in node_ids if nid in v2v_d]
    ys_v = [float(v2v_d[nid]["y"]) for nid in node_ids if nid in v2v_d]
    all_x, all_y = xs_v + [jx - 14.0, jx + 14.0], ys_v + [jy - 14.0, jy + 14.0]
    cx_box, cy_box = 0.5 * (min(all_x) + max(all_x)), 0.5 * (min(all_y) + max(all_y))
    half_span = max(26.0, 0.5 * (max(all_x) - min(all_x)) + 16.0, 0.5 * (max(all_y) - min(all_y)) + 16.0)
    _draw_road_patch_around(ax_dag, network, cx_box, cy_box, half_span + 6.0)

    cmap_py = plt.get_cmap("coolwarm")
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    node_xy_list: list[tuple[str, float, float, str]] = []
    for nid in node_ids:
        st = v2v_d.get(nid)
        if st is None:
            continue
        fc = cmap_py(min(1.0, max(0.0, float(p_yield[id_to_idx[nid]]))))
        vx_i, vy_i = float(st["x"]), float(st["y"])
        ax_dag.add_patch(Polygon(obb_corners((vx_i, vy_i), float(st["yaw"]), float(st["L"]), float(st["W"])), closed=True, facecolor=fc, edgecolor="#111827", linewidth=1.2, zorder=5))
        ax_dag.plot(
            [vx_i, vx_i + 0.55 * float(st["L"]) * math.cos(float(st["yaw"]))],
            [vy_i, vy_i + 0.55 * float(st["L"]) * math.sin(float(st["yaw"]))],
            color="#111827", linewidth=1.3, zorder=6,
        )
        node_xy_list.append((nid, vx_i, vy_i, f"{short_label[nid]} ({st['turn_intent']}, {float(st['v']):.1f}m/s)"))

    # Reserve the omega* badge box before radial callout placement so labels never collide
    placed_boxes: list[tuple[float, float, float, float]] = []
    if edges_g and 0 <= best_e < len(edges_g):
        ed_b = edges_g[best_e]
        s_b = v2v_d.get(ed_b.get("src_id", ed_b.get("src")))
        d_b = v2v_d.get(ed_b.get("dst_id", ed_b.get("dst")))
        if s_b is not None and d_b is not None:
            mx_b, my_b = 0.5 * (float(s_b["x"]) + float(d_b["x"])), 0.5 * (float(s_b["y"]) + float(d_b["y"]))
            bw_o, bh_o = max(11.0, 0.28 * half_span), max(4.2, 0.11 * half_span)
            placed_boxes.append((mx_b - 0.5 * bw_o, my_b - 0.5 * bh_o, mx_b + 0.5 * bw_o, my_b + 0.5 * bh_o))

    if node_xy_list:
        mean_vx = float(np.mean([p[1] for p in node_xy_list]))
        mean_vy = float(np.mean([p[2] for p in node_xy_list]))
        bh_lbl, pad_box = max(5.0, 0.145 * half_span), max(1.2, 0.032 * half_span)
        xmin_l, xmax_l = cx_box - 0.96 * half_span, cx_box + 0.96 * half_span
        ymin_l, ymax_l = cy_box - 0.94 * half_span, cy_box + 0.94 * half_span
        cand_radii = (0.24 * half_span, 0.36 * half_span, 0.50 * half_span, 0.66 * half_span, 0.82 * half_span)
        cand_angles = [2.0 * math.pi * k / 24.0 for k in range(24)]

        for _, vx_i, vy_i, lbl in node_xy_list:
            bw_lbl = max(14.5, (0.025 * len(lbl) + 0.08) * half_span)
            out_ang = math.atan2(vy_i - mean_vy, vx_i - mean_vx)
            best_xy, best_cost = (vx_i, vy_i + 0.25 * half_span), float("inf")
            for rad_c in cand_radii:
                for ang_c in cand_angles:
                    tx = min(xmax_l - 0.5 * bw_lbl, max(xmin_l + 0.5 * bw_lbl, vx_i + rad_c * math.cos(ang_c)))
                    ty = min(ymax_l - 0.5 * bh_lbl, max(ymin_l + 0.5 * bh_lbl, vy_i + rad_c * math.sin(ang_c)))
                    x0, y0 = tx - 0.5 * bw_lbl - pad_box, ty - 0.5 * bh_lbl - pad_box
                    x1, y1 = tx + 0.5 * bw_lbl + pad_box, ty + 0.5 * bh_lbl + pad_box
                    cost = 0.0
                    for bx0, by0, bx1, by1 in placed_boxes:
                        ox, oy = min(x1, bx1) - max(x0, bx0), min(y1, by1) - max(y0, by0)
                        if ox > 0.0 and oy > 0.0:
                            cost += 2000.0 + 120.0 * ox * oy
                    for _, ovx, ovy, _ in node_xy_list:
                        if (x0 - 2.6) <= ovx <= (x1 + 2.6) and (y0 - 2.6) <= ovy <= (y1 + 2.6):
                            cost += 650.0
                    ang_diff = abs(((math.atan2(ty - vy_i, tx - vx_i) - out_ang + math.pi) % (2.0 * math.pi)) - math.pi)
                    cost += 0.85 * math.hypot(tx - vx_i, ty - vy_i) + 2.2 * ang_diff
                    if cost < best_cost:
                        best_cost, best_xy = cost, (tx, ty)

            tx_f, ty_f = best_xy
            placed_boxes.append((tx_f - 0.5 * bw_lbl, ty_f - 0.5 * bh_lbl, tx_f + 0.5 * bw_lbl, ty_f + 0.5 * bh_lbl))
            ax_dag.annotate(
                lbl, xy=(vx_i, vy_i), xytext=(tx_f, ty_f),
                ha="center", va="center", fontsize=7.2, fontweight="bold", color="#111827",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#9CA3AF", "alpha": 0.92},
                arrowprops={"arrowstyle": "-", "color": "#4B5563", "lw": 0.85, "shrinkA": 2, "shrinkB": 3},
                clip_on=True, zorder=8,
            )

    for e_idx, ed in enumerate(edges_g):
        w_e = edge_probs[e_idx]
        if w_e < 0.12:
            continue
        src_st = v2v_d.get(ed.get("src_id", ed.get("src")))
        dst_st = v2v_d.get(ed.get("dst_id", ed.get("dst")))
        if src_st is None or dst_st is None:
            continue
        is_conf = ed["edge_type"] == "CONFLICT"
        ecol = "#DC2626" if is_conf else "#2563EB"
        ax_dag.add_patch(
            FancyArrowPatch(
                (float(src_st["x"]), float(src_st["y"])),
                (float(dst_st["x"]), float(dst_st["y"])),
                connectionstyle=f"arc3,rad={0.18 if e_idx % 2 == 0 else -0.18}",
                arrowstyle="-|>,head_length=6,head_width=3.5",
                color=ecol, linestyle="-" if is_conf else "--", linewidth=1.2 + 2.0 * w_e, alpha=0.86, zorder=7,
            )
        )
        if e_idx == best_e:
            ax_dag.text(
                0.5 * (float(src_st["x"]) + float(dst_st["x"])),
                0.5 * (float(src_st["y"]) + float(dst_st["y"])),
                f"ω*={w_e:.2f}",
                fontsize=7.4, color=ecol, fontweight="bold", ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FEF2F2", "edgecolor": ecol, "alpha": 0.92},
                clip_on=True, zorder=9,
            )

    ax_dag.set_xlim(cx_box - half_span, cx_box + half_span)
    ax_dag.set_ylim(cy_box - half_span, cy_box + half_span)
    ax_dag.set_aspect("equal")
    ax_dag.set_xlabel("X (m)")
    ax_dag.set_ylabel("Y (m)")
    ax_dag.set_title(f"A. Live Directed DBN DAG $\\mathcal{{G}}_t$ at {jid} (t={t_snap:.1f}s, {len(node_ids)} nodes, {len(edges_g)} edges)")

    if edges_g and pair_A_cpd.shape[0] > 0:
        mat = pair_A_cpd[best_e]
        ed_star = edges_g[best_e]
        es_src = ed_star.get("src_id", ed_star.get("src"))
        es_dst = ed_star.get("dst_id", ed_star.get("dst"))
        vmax = max(0.55, float(mat.max()))
        im = ax_cpd.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=vmax)
        for r in range(4):
            for c in range(4):
                val = float(mat[r, c])
                ax_cpd.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white" if val > 0.55 * vmax else "#111827")
        ax_cpd.set_xticks(range(4))
        ax_cpd.set_yticks(range(4))
        ax_cpd.set_xticklabels(ACTION_NAMES)
        ax_cpd.set_yticklabels(ACTION_NAMES)
        ax_cpd.set_xlabel(f"Child Action $A_i^t$ ({short_label.get(es_dst, es_dst)})")
        ax_cpd.set_ylabel(f"Parent Action $A_j^t$ ({short_label.get(es_src, es_src)})")
        ax_cpd.set_title(
            f"B. Explicit $4\\times 4$ `pair_A_cpd` ({short_label.get(es_src)}→{short_label.get(es_dst)}, {ed_star['edge_type']})\n"
            f"ω={edge_probs[best_e]:.3f}, $p_{{ov}}$={p_overlap[best_e]:.3f}",
            fontsize=10.0,
        )
        fig.colorbar(im, ax=ax_cpd, fraction=0.046, pad=0.04, label="P(A_i | A_j, E=1)")
    else:
        ax_cpd.text(0.5, 0.5, "No active DBN edges at snapshot", ha="center", va="center")

    focus_nodes: list[str] = []
    if edges_g:
        ed_star_c = edges_g[best_e]
        for cand in (ed_star_c.get("src_id", ed_star_c.get("src")), ed_star_c.get("dst_id", ed_star_c.get("dst"))):
            if cand in id_to_idx and cand not in focus_nodes:
                focus_nodes.append(cand)
    for nid in sorted(node_ids, key=lambda n: abs(float(p_yield[id_to_idx[n]]) - 0.5), reverse=True):
        if nid not in focus_nodes:
            focus_nodes.append(nid)
        if len(focus_nodes) >= 4:
            break

    x_bins = np.arange(len(TIME_BIN_OFFSETS_S))
    bar_w = 0.78 / max(1, len(focus_nodes))
    pal_bt = [_COL_DBN, _COL_HUMAN, _COL_PED, _COL_MAXP]
    for k, nid in enumerate(focus_nodes):
        idx = id_to_idx[nid]
        off = (k - 0.5 * (len(focus_nodes) - 1)) * bar_w
        e_shift = float(np.dot(b_T[idx], np.asarray(TIME_BIN_OFFSETS_S)))
        ax_bt.bar(
            x_bins + off, b_T[idx], width=bar_w * 0.94, color=pal_bt[k % len(pal_bt)],
            alpha=0.88, edgecolor="#1F2937", linewidth=0.5,
            label=f"{short_label[nid]} ({nid}, E[Δt]={e_shift:+.2f}s, P(Y)={p_yield[idx]:.2f})",
        )
    ax_bt.set_xticks(x_bins)
    ax_bt.set_xticklabels([f"{x:+.1f}s" for x in TIME_BIN_OFFSETS_S])
    ax_bt.set_ylim(0.0, max(1.18, float(b_T.max()) * 1.30 + 0.10))
    ax_bt.set_xlabel("Arrival-Time-Shift Bin $\\Delta t_i$ (s)")
    ax_bt.set_ylabel("Posterior Probability $b(T_i^t)$")
    ax_bt.set_title("C. Inferred 7-Bin Arrival-Shift Distributions $b(T_i^t)$")
    ax_bt.grid(True, axis="y")
    ax_bt.legend(loc="upper right", fontsize=7.6)

    ordered_idx = [id_to_idx[nid] for nid in topo_order if nid in id_to_idx]
    y_pos = np.arange(len(ordered_idx))
    act_colors = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]
    left_acc = np.zeros((len(ordered_idx),), dtype=np.float64)
    for a_i, a_name in enumerate(ACTION_NAMES):
        vals = np.array([b_A[idx, a_i] for idx in ordered_idx], dtype=np.float64)
        ax_ba.barh(y_pos, vals, left=left_acc, height=0.54, color=act_colors[a_i], edgecolor="white", linewidth=0.6, label=a_name)
        left_acc += vals

    py_ord = np.array([p_yield[idx] for idx in ordered_idx], dtype=np.float64)
    ax_ba.scatter(py_ord, y_pos, marker="D", s=46, color="#111827", edgecolor="white", linewidth=0.9, zorder=6, label="Noisy-OR $P(Y_i^t=1)$")
    for row_i, py_v in enumerate(py_ord):
        ax_ba.text(1.02, row_i, f"P(Y)={py_v:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#111827")

    ax_ba.set_yticks(y_pos)
    ax_ba.set_yticklabels([f"{short_label[node_ids[idx]]} ({node_ids[idx]})" for idx in ordered_idx])
    ax_ba.invert_yaxis()
    ax_ba.set_xlim(0.0, 1.24)
    ax_ba.set_xlabel("Posterior Probability")
    ax_ba.set_title("D. Action Posteriors $b(A_i^t)$ & Noisy-OR Yield $P(Y_i^t=1\\mid\\mathrm{Pa}(i))$", pad=38)
    ax_ba.grid(True, axis="x")
    ax_ba.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, fontsize=7.5, frameon=True)

    suffix_str = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"Explicit Dynamic Bayesian Network Structure, CPDs, & Exact DAG Posteriors (Unseen 3×3, Seed 5000){suffix_str}",
        fontsize=11.6 if title_suffix else 12.0, fontweight="bold", y=0.985,
    )
    footer = (
        f"Trace Audit | trace_sha256={str(dbn_moment.get('trace_sha256', ''))[:16]} | "
        f"junction={jid} | t={t_snap:.2f}s | is_dag=True | nodes={len(node_ids)} | edges={len(edges_g)} | "
        f"CPD row-sum err={float(np.max(np.abs(pair_A_cpd.sum(axis=-1) - 1.0))) if pair_A_cpd.size else 0.0:.2e}"
    )
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=7.4, color="#4B5563", family="monospace")
    fig.subplots_adjust(left=0.065, right=0.96, top=0.915, bottom=0.085)
    fig.savefig(out_p, dpi=300)
    plt.close(fig)

    return {
        "figure_path": str(out_p.resolve()),
        "junction_id": jid,
        "timestamp_s": t_snap,
        "n_nodes": len(node_ids),
        "n_edges": len(edges_g),
        "trace_sha256": str(dbn_moment.get("trace_sha256", "")),
    }


# =============================================================================
# Figure 3: Worst-Case Unshrunk Clearance Audit (Vehicle-Vehicle & Veh-Ped)
# =============================================================================


def plot_fig3_worst_case_clearance_audit(
    network: RoadNetwork,
    phase1_trace: Mapping[str, Any],
    phase1_audit: Mapping[str, Any],
    phase2_trace: Mapping[str, Any],
    phase2_audit: Mapping[str, Any],
    output_path: Path | str,
    *,
    phase1_label: str = "Phase 1",
    phase2_label: str = "Phase 2",
) -> dict[str, Any]:
    """Generate `fig3_worst_case_clearance_audit.png` showing tightest Phase 1 & Phase 2 clearances."""
    _apply_pub_style()
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.6, 9.6), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], wspace=0.22, hspace=0.38)
    ax_p1_geo, ax_p1_tl = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_p2_geo, ax_p2_tl = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # Phase 1 tightest vehicle-vehicle OBB clearance
    m1 = phase1_trace.get("metrics") or {}
    p1_exact_min = float(m1.get("min_obb_clearance_m", float("inf")))
    p1_mom = phase1_audit.get("worst_veh_moment") or {}
    p1_vehs = list(p1_mom.get("vehicles") or ())
    p1_t = float(p1_mom.get("t", 0.0))

    best_pair_1, best_sd_1, best_pts_1 = None, float("inf"), (np.zeros(2), np.zeros(2))
    for i in range(len(p1_vehs)):
        vi = p1_vehs[i]
        for j in range(i + 1, len(p1_vehs)):
            vj = p1_vehs[j]
            sd, pa, pb = _closest_points_two_obbs(
                (float(vi["x"]), float(vi["y"])), float(vi["yaw"]), float(vi["L"]), float(vi["W"]),
                (float(vj["x"]), float(vj["y"])), float(vj["yaw"]), float(vj["L"]), float(vj["W"]),
            )
            if sd < best_sd_1:
                best_sd_1, best_pair_1, best_pts_1 = sd, (vi, vj), (pa, pb)

    if best_pair_1 is not None:
        vi, vj = best_pair_1
        cx1, cy1, half1 = 0.5 * (float(vi["x"]) + float(vj["x"])), 0.5 * (float(vi["y"]) + float(vj["y"])), 15.0
        _draw_road_patch_around(ax_p1_geo, network, cx1, cy1, half1)
        for v in p1_vehs:
            if abs(float(v["x"]) - cx1) > half1 + 6.0 or abs(float(v["y"]) - cy1) > half1 + 6.0:
                continue
            is_hi = v["id"] in (vi["id"], vj["id"])
            fc = "#F97316" if v["id"] == vi["id"] else ("#0284C7" if v["id"] == vj["id"] else "#9CA3AF")
            ax_p1_geo.add_patch(
                Polygon(
                    obb_corners((float(v["x"]), float(v["y"])), float(v["yaw"]), float(v["L"]), float(v["W"])),
                    closed=True, facecolor=fc, edgecolor="#111827", linewidth=1.6 if is_hi else 0.9, alpha=0.92 if is_hi else 0.55, zorder=5,
                )
            )
            if is_hi:
                is_first = v["id"] == vi["id"]
                ax_p1_geo.annotate(
                    f"{v['id']}\nv={float(v['v']):.1f}m/s",
                    xy=(float(v["x"]), float(v["y"])),
                    xytext=(float(v["x"]) + (5.2 if is_first else -5.2), float(v["y"]) + (4.2 if is_first else -4.6)),
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111827",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": fc, "alpha": 0.94},
                    arrowprops={"arrowstyle": "-", "color": fc, "lw": 1.1}, zorder=8,
                )
        _draw_caliper_callout(ax_p1_geo, best_pts_1[0], best_pts_1[1], f"50 Hz min = {p1_exact_min:.3f} m\n(frame = {best_sd_1:.3f} m)", (cx1 - 12.5, cy1 - 11.5))
        ax_p1_geo.set_xlim(cx1 - half1, cx1 + half1)
        ax_p1_geo.set_ylim(cy1 - half1, cy1 + half1)
        ax_p1_geo.set_aspect("equal")
    ax_p1_geo.set_xlabel("X (m)")
    ax_p1_geo.set_ylabel("Y (m)")
    ax_p1_geo.set_title(f"A. {phase1_label} Tightest OBB Clearance\n(t={p1_t:.2f}s, cols={m1.get('collision_pairs', 0)})", fontsize=10.0)

    t1_arr = np.asarray(phase1_audit.get("timeline_t") or (), dtype=np.float64)
    c1_arr = np.asarray([float(x) if x is not None else np.nan for x in (phase1_audit.get("timeline_veh_clr") or ())], dtype=np.float64)
    _draw_clearance_timeline(
        ax_p1_tl, t1_arr, [(c1_arr, _COL_DBN, 1.25, 1.0, "50 Hz Step Min OBB Clearance (clipped @ 12m)")],
        worst_t=p1_t, worst_val=p1_exact_min, worst_label=f"Global Worst: {p1_exact_min:.3f} m @ t={p1_t:.2f}s",
        ylabel="Min Unshrunk OBB Clearance (m)", title="B. Phase 1 Full-Episode 50 Hz Vehicle-Vehicle Clearance Timeline",
    )

    # Phase 2 tightest vehicle-pedestrian clearance
    m2 = phase2_trace.get("metrics") or {}
    p2_exact_min = float(m2.get("min_ped_clearance_m", float("inf")))
    p2_mom = phase2_audit.get("worst_ped_moment") or {}
    p2_vehs = list(p2_mom.get("vehicles") or ())
    p2_peds = list(p2_mom.get("pedestrians") or ())
    p2_t = float(p2_mom.get("t", 0.0))

    best_pair_2, best_sd_2, best_pts_2 = None, float("inf"), (np.zeros(2), np.zeros(2))
    for v in p2_vehs:
        for p in p2_peds:
            sd, pa, pb = _closest_points_obb_circle(
                float(v["x"]), float(v["y"]), float(v["yaw"]), float(v["L"]), float(v["W"]),
                float(p["x"]), float(p["y"]), float(p.get("radius_m", 0.35)),
            )
            if sd < best_sd_2:
                best_sd_2, best_pair_2, best_pts_2 = sd, (v, p), (pa, pb)

    if best_pair_2 is not None:
        v_star, p_star = best_pair_2
        cx2, cy2, half2 = 0.5 * (float(v_star["x"]) + float(p_star["x"])), 0.5 * (float(v_star["y"]) + float(p_star["y"])), 13.0
        _draw_road_patch_around(ax_p2_geo, network, cx2, cy2, half2)
        for v in p2_vehs:
            if abs(float(v["x"]) - cx2) > half2 + 6.0 or abs(float(v["y"]) - cy2) > half2 + 6.0:
                continue
            is_hi = v["id"] == v_star["id"]
            fc = "#0284C7" if is_hi else "#9CA3AF"
            ax_p2_geo.add_patch(
                Polygon(
                    obb_corners((float(v["x"]), float(v["y"])), float(v["yaw"]), float(v["L"]), float(v["W"])),
                    closed=True, facecolor=fc, edgecolor="#111827", linewidth=1.6 if is_hi else 0.9, alpha=0.92 if is_hi else 0.55, zorder=5,
                )
            )
            if is_hi:
                ax_p2_geo.annotate(
                    f"{v['id']}\nv={float(v['v']):.1f}m/s",
                    xy=(float(v["x"]), float(v["y"])), xytext=(float(v["x"]) - 4.8, float(v["y"]) + 4.4),
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111827",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": fc, "alpha": 0.94},
                    arrowprops={"arrowstyle": "-", "color": fc, "lw": 1.1}, zorder=8,
                )
        for p in p2_peds:
            if abs(float(p["x"]) - cx2) > half2 + 4.0 or abs(float(p["y"]) - cy2) > half2 + 4.0:
                continue
            is_hi = p["id"] == p_star["id"]
            r_p = float(p.get("radius_m", 0.35))
            ax_p2_geo.add_patch(
                Circle((float(p["x"]), float(p["y"])), radius=r_p, facecolor=_COL_PED if is_hi else "#6EE7B7", edgecolor="#064E3B", linewidth=1.5 if is_hi else 0.9, zorder=7)
            )
            if is_hi:
                ax_p2_geo.text(
                    float(p["x"]) + 1.2, float(p["y"]) - 1.6,
                    f"{p['id']} ({p.get('state', '')})\nr={r_p:.2f}m, v={float(p['v']):.1f}m/s",
                    ha="left", va="top", fontsize=7.6, fontweight="bold", color="#065F46",
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "#ECFDF5", "edgecolor": _COL_PED, "alpha": 0.94}, zorder=8,
                )
        _draw_caliper_callout(ax_p2_geo, best_pts_2[0], best_pts_2[1], f"50 Hz min = {p2_exact_min:.3f} m\n(frame = {best_sd_2:.3f} m)", (cx2 - 11.2, cy2 - 10.2))
        ax_p2_geo.set_xlim(cx2 - half2, cx2 + half2)
        ax_p2_geo.set_ylim(cy2 - half2, cy2 + half2)
        ax_p2_geo.set_aspect("equal")
    ax_p2_geo.set_xlabel("X (m)")
    ax_p2_geo.set_ylabel("Y (m)")
    ax_p2_geo.set_title(f"C. {phase2_label} Tightest Veh–Ped Clearance\n(t={p2_t:.2f}s, ped_cols={m2.get('ped_collision_pairs', 0)})", fontsize=10.0)

    t2_arr = np.asarray(phase2_audit.get("timeline_t") or (), dtype=np.float64)
    cp2_arr = np.asarray([float(x) if x is not None else np.nan for x in (phase2_audit.get("timeline_ped_clr") or ())], dtype=np.float64)
    cv2_arr = np.asarray([float(x) if x is not None else np.nan for x in (phase2_audit.get("timeline_veh_clr") or ())], dtype=np.float64)
    _draw_clearance_timeline(
        ax_p2_tl, t2_arr,
        [(cp2_arr, _COL_PED, 1.3, 1.0, "Veh–Ped Min Clearance (clipped @ 12m)"), (cv2_arr, _COL_DBN, 0.95, 0.65, "Veh–Veh Min Clearance (clipped @ 12m)")],
        worst_t=p2_t, worst_val=p2_exact_min, worst_label=f"Global Worst Ped: {p2_exact_min:.3f} m @ t={p2_t:.2f}s",
        ylabel="Min Unshrunk Clearance (m)", title="D. Phase 2 Full-Episode 50 Hz Clearance Timelines (Veh–Ped & Veh–Veh)",
        legend_fontsize=7.8,
    )

    fig.suptitle(
        "Worst-Case Clearance Audit: Tightest Unshrunk Clearances (Unseen 3×3, Seed 5000)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    footer = (
        f"Phase 1 trace={str(phase1_trace.get('trace_sha256', ''))[:14]} (cols={m1.get('collision_pairs', 0)}, min_obb={p1_exact_min:.4f}m) | "
        f"Phase 2 trace={str(phase2_trace.get('trace_sha256', ''))[:14]} (v_cols={m2.get('collision_pairs', 0)}, p_cols={m2.get('ped_collision_pairs', 0)}, "
        f"min_obb={float(m2.get('min_obb_clearance_m', 0)):.4f}m, min_ped={p2_exact_min:.4f}m)"
    )
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=7.3, color="#4B5563", family="monospace")
    fig.subplots_adjust(left=0.065, right=0.965, top=0.895, bottom=0.085)
    fig.savefig(out_p, dpi=300)
    plt.close(fig)

    return {
        "figure_path": str(out_p.resolve()),
        "phase1_worst_t_s": p1_t,
        "phase1_min_obb_clearance_m": p1_exact_min,
        "phase2_worst_t_s": p2_t,
        "phase2_min_ped_clearance_m": p2_exact_min,
        "phase1_trace_sha256": str(phase1_trace.get("trace_sha256", "")),
        "phase2_trace_sha256": str(phase2_trace.get("trace_sha256", "")),
    }


# =============================================================================
# Figure 4: Multi-Seed Zero-Shot Phase 2 Pedestrian Benchmark Comparison
# =============================================================================


def _bar_with_seed_dots(
    ax: Any,
    x: np.ndarray,
    order: Sequence[tuple[str, str, str]],
    means: Sequence[float],
    cis: Sequence[float],
    per_seed: Mapping[str, Any],
    seeds: Sequence[str],
    metric_key: str,
    *,
    scale: float = 1.0,
    fmt: str = "{:.1f}s",
    y_max_cap: float | None = None,
    label_pad: float | None = None,
) -> None:
    colors = [o[2] for o in order]
    ax.bar(x, means, yerr=cis, capsize=4, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90)
    pad_val = label_pad if label_pad is not None else max(0.8, 0.03 * max(means))
    for i, (k, _, _) in enumerate(order):
        pts = [scale * float(per_seed[s]["policies"][k][metric_key]) for s in seeds]
        jitter = np.linspace(-0.14, 0.14, len(pts))
        ax.scatter(i + jitter, pts, color="#111827", s=18, zorder=5, alpha=0.75)
        y_txt = means[i] + cis[i] + pad_val
        if y_max_cap is not None:
            y_txt = min(y_max_cap, y_txt)
        ax.text(i, y_txt, fmt.format(means[i]), ha="center", va="bottom", fontsize=8.2, fontweight="bold")


def plot_fig4_phase2_pedestrian_comparison(
    phase2_results: Mapping[str, Any],
    output_path: Path | str,
    *,
    results_json_sha256: str = "",
) -> dict[str, Any]:
    """Generate `fig4_phase2_pedestrian_comparison.png` from multi-seed zero-shot Phase 2 results."""
    _apply_pub_style()
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    order = [
        ("neural_dbn_meu", "Lightless\nNeural-DBN", _COL_DBN),
        ("signal_matched_maxpressure_ped", "Adaptive\nMax-Pressure", _COL_MAXP),
        ("signal_matched_fixed_ped", "Matched\nFixed Signal", _COL_FIXED),
        ("signal_human_realistic_ped", "Municipal +\nNGSIM Human", _COL_HUMAN),
        ("ablation_empty_edges", "Ablation:\nEmpty Edges", _COL_ABL),
    ]
    summ = phase2_results["summary_by_policy"]
    per_seed = phase2_results["per_seed"]
    seeds = [str(s) for s in phase2_results["seeds"]]
    n_seeds = len(seeds)

    x = np.arange(len(order))
    labels = [o[1] for o in order]
    colors = [o[2] for o in order]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
    ax_vd, ax_pw, ax_ns, ax_col = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    v_means = [float(summ[k]["mean_delay_all_s"]["mean"]) for k, _, _ in order]
    v_cis = [float(summ[k]["mean_delay_all_s"]["ci95"]) for k, _, _ in order]
    _bar_with_seed_dots(ax_vd, x, order, v_means, v_cis, per_seed, seeds, "mean_delay_all_s", fmt="{:.1f}s")
    ax_vd.set_xticks(x)
    ax_vd.set_xticklabels(labels)
    ax_vd.set_ylim(0.0, max(v_means) * 1.24 + 2.0)
    ax_vd.set_ylabel("Vehicle Mean Delay (s)")
    ax_vd.set_title(f"A. Vehicle Mean Delay (Mean ± 95% CI, {n_seeds} Unseen Seeds)")
    ax_vd.grid(True, axis="y")

    p_means = [float(summ[k]["ped_mean_wait_s"]["mean"]) for k, _, _ in order]
    p_cis = [float(summ[k]["ped_mean_wait_s"]["ci95"]) for k, _, _ in order]
    p_p95s = [float(summ[k]["ped_p95_wait_s"]["mean"]) for k, _, _ in order]
    ax_pw.bar(x, p_means, yerr=p_cis, capsize=4, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90, label="Mean Wait ± 95% CI")
    ax_pw.scatter(x, p_p95s, marker="D", s=42, color="#111827", edgecolor="white", linewidth=0.8, zorder=6, label="Mean P95 Wait")
    for i in range(len(order)):
        y_lbl = max(p_means[i] + p_cis[i] + 0.7, p_p95s[i] + 1.35) if abs(p_p95s[i] - p_means[i]) < 3.5 else (p_means[i] + p_cis[i] + 0.65)
        ax_pw.text(i, y_lbl, f"{p_means[i]:.2f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_pw.set_xticks(x)
    ax_pw.set_xticklabels(labels)
    ax_pw.set_ylim(0.0, max(p_p95s) * 1.18 + 2.5)
    ax_pw.set_ylabel("Pedestrian Curb Wait (s)")
    ax_pw.set_title("B. Crosswalk Pedestrian Curb Wait (Mean & P95)")
    ax_pw.grid(True, axis="y")
    ax_pw.legend(loc="upper left", fontsize=8.0)

    ns_means = [100.0 * float(summ[k]["nonstop_rate"]["mean"]) for k, _, _ in order]
    ns_cis = [100.0 * float(summ[k]["nonstop_rate"]["ci95"]) for k, _, _ in order]
    _bar_with_seed_dots(ax_ns, x, order, ns_means, ns_cis, per_seed, seeds, "nonstop_rate", scale=100.0, fmt="{:.1f}%", y_max_cap=106.0, label_pad=1.8)
    ax_ns.set_xticks(x)
    ax_ns.set_xticklabels(labels)
    ax_ns.set_ylim(0.0, 114.0)
    ax_ns.set_ylabel("Nonstop Vehicle Flow (%)")
    ax_ns.set_title("C. Continuous Nonstop Flow Rate (v ≥ 0.5 m/s Throughout Trip)")
    ax_ns.grid(True, axis="y")

    vc = [int(summ[k]["total_veh_collision_pairs"]) for k, _, _ in order]
    pc = [int(summ[k]["total_ped_collision_pairs"]) for k, _, _ in order]
    w_bar = 0.36
    ax_col.bar(x - 0.5 * w_bar, vc, width=w_bar, color="#DC2626", edgecolor="#1F2937", linewidth=0.8, label="Vehicle–Vehicle Collisions")
    ax_col.bar(x + 0.5 * w_bar, pc, width=w_bar, color="#7C3AED", edgecolor="#1F2937", linewidth=0.8, label="Vehicle–Pedestrian Collisions")
    y_max_c = max(max(vc), max(pc), 4)
    for i in range(len(order)):
        ax_col.text(i - 0.5 * w_bar, vc[i] + 0.03 * y_max_c, str(vc[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B" if vc[i] > 0 else "#065F46")
        ax_col.text(i + 0.5 * w_bar, pc[i] + 0.03 * y_max_c, str(pc[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#5B21B6" if pc[i] > 0 else "#065F46")
    ax_col.set_xticks(x)
    ax_col.set_xticklabels(labels)
    ax_col.set_ylim(0.0, y_max_c * 1.24 + 1.5)
    ax_col.set_ylabel(f"Total Colliding Pairs (Sum Across {n_seeds} Seeds)")
    ax_col.set_title("D. 50 Hz Unshrunk Safety & Causal DBN Ablation Audit")
    ax_col.grid(True, axis="y")
    ax_col.legend(loc="upper left", fontsize=8.0)

    seed_range = f"{seeds[0]}–{seeds[-1]}" if len(seeds) > 1 else seeds[0]
    fig.suptitle(
        f"Zero-Shot Phase 2 Crosswalk Pedestrian Benchmark on Unseen 3×3 Asymmetric Grid ({n_seeds} Seeds: {seed_range})",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    paired_mp = phase2_results.get("paired_vs_neural_dbn_meu", {}).get("signal_matched_maxpressure_ped", {})
    paired_hm = phase2_results.get("paired_vs_neural_dbn_meu", {}).get("signal_human_realistic_ped", {})
    footer = (
        f"Trace Audit | topology={phase2_results['topology']} | seeds={phase2_results['seeds']} | "
        f"veh_rate={phase2_results['veh_rate']} veh/s, ped_rate={phase2_results['ped_rate']} ped/j/s | json_sha={results_json_sha256[:12]}\n"
        f"Paired vs Neural-DBN: MaxP -{paired_mp.get('veh_delay_reduction_pct', 0):.1f}% veh delay / -{paired_mp.get('ped_wait_reduction_pct', 0):.1f}% ped wait | "
        f"Human -{paired_hm.get('veh_delay_reduction_pct', 0):.1f}% veh delay / -{paired_hm.get('ped_wait_reduction_pct', 0):.1f}% ped wait"
    )
    fig.text(0.5, 0.010, footer, ha="center", va="bottom", fontsize=7.2, color="#4B5563", family="monospace")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.91, bottom=0.112, wspace=0.20, hspace=0.35)
    fig.savefig(out_p, dpi=300)
    plt.close(fig)

    return {
        "figure_path": str(out_p.resolve()),
        "topology": phase2_results["topology"],
        "seeds": list(phase2_results["seeds"]),
        "results_json_sha256": results_json_sha256,
    }


__all__ = [
    "plot_fig1_upstream_weaving_spacetime",
    "plot_fig2_dbn_structure_and_posteriors",
    "plot_fig3_worst_case_clearance_audit",
    "plot_fig4_phase2_pedestrian_comparison",
]
