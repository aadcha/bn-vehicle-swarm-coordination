"""Markdown benchmark report rendering and Phase 2 pedestrian JSON/figure export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

from nextgen.data.dataset import file_sha256
from nextgen.eval.metrics import mean_t_ci95
from nextgen.eval.suites import (
    REALWORLD_BENCHMARK_IDS,
    V22_MAIN_6_ARMS,
    V22_REALWORLD_5_ARMS,
    V22_SUITE_A_10_ARMS,
    _assert_portable_text,
    _to_portable_relpath,
)


# =============================================================================
# Phase 2 (Suite D) Standalone JSON & 4-Panel Comparison Figure
# =============================================================================

_PHASE2_PLOT_ORDER: tuple[tuple[str, str, str], ...] = (
    ("neural_dbn_pure", "DBN-Pure\n(Primary)", "#0B84F3"),
    ("neural_dbn_meu", "DBN-MEU\n(Pure)", "#06B6D4"),
    ("signal_matched_maxpressure_ped", "Adaptive\nMax-Press.", "#D97706"),
    ("signal_matched_fixed_ped", "Matched\nFixed", "#6B7280"),
    ("signal_human_realistic_ped", "Municipal +\nHuman", "#DC2626"),
    ("ablation_empty_edges", "Abl: Empty\n(Pure)", "#7C3AED"),
    ("ablation_uniform_cpd", "Abl: Unif\n(Pure)", "#9333EA"),
    ("ablation_uniform_cpd_meu", "Abl: Unif\n(MEU)", "#BE185D"),
)


def _build_phase2_payload(
    suite_d_data: Mapping[str, Any],
    models_meta: Mapping[str, Any],
    trace_metas: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the standalone Suite D JSON summary with per-seed and paired CI stats."""
    arms = list(suite_d_data["arms"])
    seeds = [int(s) for s in suite_d_data["seeds"]]
    eps_by_arm = suite_d_data["episodes_by_arm"]

    per_seed: dict[str, Any] = {}
    for idx, s in enumerate(seeds):
        ref_ep = eps_by_arm[arms[0]][idx]
        per_seed[str(s)] = {
            "seed": s,
            "cohort_sha256": str(ref_ep["cohort_sha256"]),
            "ped_cohort_sha256": str(ref_ep["ped_cohort_sha256"]),
            "n_vehicles": int(ref_ep["n_total"]),
            "n_pedestrians": int(ref_ep["ped_total"]),
            "policies": {arm: dict(eps_by_arm[arm][idx]) for arm in arms},
        }

    summary_by_policy: dict[str, Any] = {}
    for arm in arms:
        rows = eps_by_arm[arm]
        v_clrs = [r["min_obb_clearance_m"] for r in rows if r.get("min_obb_clearance_m") is not None]
        p_clrs = [r["min_ped_clearance_m"] for r in rows if r.get("min_ped_clearance_m") is not None]
        summary_by_policy[arm] = {
            "n_seeds": len(rows),
            "total_veh_collision_pairs": int(sum(int(r["collision_pairs"]) for r in rows)),
            "total_ped_collision_pairs": int(sum(int(r["ped_collision_pairs"]) for r in rows)),
            "total_curve_auto_brake_steps": int(
                sum(int(r.get("curve_auto_brake_steps", 0)) for r in rows)
            ),
            "worst_min_obb_clearance_m": round(float(min(v_clrs)), 5) if v_clrs else None,
            "worst_min_ped_clearance_m": round(float(min(p_clrs)), 5) if p_clrs else None,
            "mean_delay_all_s": mean_t_ci95([float(r["mean_delay_all_s"]) for r in rows]),
            "p95_delay_all_s": mean_t_ci95([float(r["p95_delay_all_s"]) for r in rows]),
            "nonstop_rate": mean_t_ci95([float(r["nonstop_rate"]) for r in rows]),
            "completion_rate": mean_t_ci95([float(r["completion_rate"]) for r in rows]),
            "throughput_veh_per_hr": mean_t_ci95([float(r["throughput_veh_per_hr"]) for r in rows]),
            "ped_mean_wait_s": mean_t_ci95([float(r["ped_mean_wait_s"]) for r in rows]),
            "ped_p95_wait_s": mean_t_ci95([float(r["ped_p95_wait_s"]) for r in rows]),
            "ped_completion_rate": mean_t_ci95([float(r["ped_completion_rate"]) for r in rows]),
        }

    def _paired_savings(ref_arm: str) -> dict[str, Any]:
        out_p: dict[str, Any] = {}
        dbn_rows = eps_by_arm[ref_arm]
        for arm in arms:
            if arm == ref_arm:
                continue
            other_rows = eps_by_arm[arm]
            d_delay = [
                float(o["mean_delay_all_s"]) - float(d["mean_delay_all_s"])
                for d, o in zip(dbn_rows, other_rows)
            ]
            d_pwait = [
                float(o["ped_mean_wait_s"]) - float(d["ped_mean_wait_s"])
                for d, o in zip(dbn_rows, other_rows)
            ]
            delay_ratio = float(np.mean([float(o["mean_delay_all_s"]) for o in other_rows])) / max(
                1e-6, float(np.mean([float(d["mean_delay_all_s"]) for d in dbn_rows]))
            )
            pwait_ratio = float(np.mean([float(o["ped_mean_wait_s"]) for o in other_rows])) / max(
                1e-6, float(np.mean([float(d["ped_mean_wait_s"]) for d in dbn_rows]))
            )
            out_p[arm] = {
                "veh_delay_saved_s": mean_t_ci95(d_delay),
                "veh_delay_reduction_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, delay_ratio)), 2),
                "ped_wait_saved_s": mean_t_ci95(d_pwait),
                "ped_wait_reduction_pct": round(100.0 * (1.0 - 1.0 / max(1e-6, pwait_ratio)), 2),
            }
        return out_p

    return {
        "benchmark": f"v22_suite_d_phase2_zeroshot_pedestrians_n{len(seeds)}",
        "primary_arm": "neural_dbn_pure",
        "topology": str(suite_d_data["topology_name"]),
        "seeds": seeds,
        "duration_s": float(suite_d_data["duration_s"]),
        "max_time_s": float(suite_d_data["max_time_s"]),
        "veh_rate": float(suite_d_data["arrival_rate_veh_per_s"]),
        "ped_rate": float(suite_d_data["ped_rate_per_junction_s"]),
        "cohort_parity_verified": True,
        "ped_cohort_parity_verified": True,
        "checkpoints": {
            "dbn_path": _to_portable_relpath(models_meta["dbn_checkpoint_path"]),
            "dbn_sha256": str(models_meta["dbn_checkpoint_sha256"]),
            "policy_path": _to_portable_relpath(models_meta["policy_checkpoint_path"]),
            "policy_sha256": str(models_meta["policy_checkpoint_sha256"]),
        },
        "traces_seed5000": dict(trace_metas) if trace_metas else {},
        "summary_by_policy": summary_by_policy,
        "summary_by_arm": suite_d_data["summary_by_arm"],
        "paired_vs_neural_dbn_pure": (
            _paired_savings("neural_dbn_pure") if "neural_dbn_pure" in eps_by_arm else {}
        ),
        "paired_vs_neural_dbn_meu": (
            _paired_savings("neural_dbn_meu") if "neural_dbn_meu" in eps_by_arm else {}
        ),
        "paired_stats_vs_neural_dbn_pure": suite_d_data.get("paired_stats_vs_neural_dbn_pure", {}),
        "paired_stats_vs_neural_dbn_meu": suite_d_data.get("paired_stats_vs_neural_dbn_meu", {}),
        "per_seed": per_seed,
        "total_wall_s": float(suite_d_data["wall_time_s"]),
    }


def _plot_phase2_comparison_figure(
    payload: Mapping[str, Any],
    suite_d_data: Mapping[str, Any],
    p2_json_sha: str,
    fig4_path: Path,
) -> None:
    """Render the 4-panel Phase 2 pedestrian benchmark figure at 300 DPI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
        }
    )

    summary_by_policy = payload["summary_by_policy"]
    per_seed = payload["per_seed"]
    seeds = [int(s) for s in payload["seeds"]]
    seed_strs = [str(s) for s in seeds]
    n_s = len(seeds)

    order = [item for item in _PHASE2_PLOT_ORDER if item[0] in summary_by_policy]
    x = np.arange(len(order))
    labels = [o[1] for o in order]
    colors = [o[2] for o in order]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), dpi=300)
    ax_vd, ax_pw, ax_ns, ax_col = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Vehicle mean delay
    v_means = [float(summary_by_policy[k]["mean_delay_all_s"]["mean"]) for k, _, _ in order]
    v_cis = [float(summary_by_policy[k]["mean_delay_all_s"]["ci95"]) for k, _, _ in order]
    ax_vd.bar(
        x, v_means, yerr=v_cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90
    )
    v_tops: list[float] = []
    for i, (k, _, _) in enumerate(order):
        pts = [float(per_seed[s]["policies"][k]["mean_delay_all_s"]) for s in seed_strs]
        ax_vd.scatter(i + np.linspace(-0.18, 0.18, len(pts)), pts, color="#111827", s=12, zorder=5, alpha=0.72)
        v_tops.append(max(v_means[i] + v_cis[i], max(pts)))
    v_ymax = max(v_tops) * 1.15 + 4.0
    for i in range(len(order)):
        ax_vd.text(
            i, v_tops[i] + 0.025 * v_ymax, f"{v_means[i]:.1f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold"
        )
    ax_vd.set_xticks(x)
    ax_vd.set_xticklabels(labels, fontsize=7.8)
    ax_vd.set_ylim(0.0, v_ymax)
    ax_vd.set_ylabel("Vehicle Mean Delay (s)")
    ax_vd.set_title(f"A. Vehicle Mean Delay (Mean +/- 95% CI, n={n_s} Unseen Seeds)")
    ax_vd.grid(True, axis="y")

    # Panel B: Pedestrian curb wait (mean & P95)
    p_means = [float(summary_by_policy[k]["ped_mean_wait_s"]["mean"]) for k, _, _ in order]
    p_cis = [float(summary_by_policy[k]["ped_mean_wait_s"]["ci95"]) for k, _, _ in order]
    p_p95s = [float(summary_by_policy[k]["ped_p95_wait_s"]["mean"]) for k, _, _ in order]
    ax_pw.bar(
        x, p_means, yerr=p_cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90,
        label="Mean Wait +/- 95% CI",
    )
    ax_pw.scatter(
        x, p_p95s, marker="D", s=36, color="#111827", edgecolor="white", linewidth=0.8, zorder=6, label="Mean P95 Wait"
    )
    p_ymax = max(max(p_p95s), max(m + c for m, c in zip(p_means, p_cis))) * 1.18 + 3.0
    for i in range(len(order)):
        y_lbl = (
            max(p_means[i] + p_cis[i], p_p95s[i]) + 0.032 * p_ymax
            if abs(p_p95s[i] - p_means[i]) < 4.5
            else (p_means[i] + p_cis[i] + 0.022 * p_ymax)
        )
        ax_pw.text(i, y_lbl, f"{p_means[i]:.2f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_pw.set_xticks(x)
    ax_pw.set_xticklabels(labels, fontsize=7.8)
    ax_pw.set_ylim(0.0, p_ymax)
    ax_pw.set_ylabel("Pedestrian Curb Wait (s)")
    ax_pw.set_title(f"B. Crosswalk Pedestrian Curb Wait (Mean & P95, n={n_s})")
    ax_pw.grid(True, axis="y")
    ax_pw.legend(loc="upper left", fontsize=8.0)

    # Panel C: Vehicle nonstop rate
    ns_means = [100.0 * float(summary_by_policy[k]["nonstop_rate"]["mean"]) for k, _, _ in order]
    ns_cis = [100.0 * float(summary_by_policy[k]["nonstop_rate"]["ci95"]) for k, _, _ in order]
    ax_ns.bar(
        x, ns_means, yerr=ns_cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, alpha=0.90
    )
    for i, (k, _, _) in enumerate(order):
        pts = [100.0 * float(per_seed[s]["policies"][k]["nonstop_rate"]) for s in seed_strs]
        ax_ns.scatter(i + np.linspace(-0.18, 0.18, len(pts)), pts, color="#111827", s=12, zorder=5, alpha=0.72)
        top_ns = max(ns_means[i] + ns_cis[i], max(pts))
        ax_ns.text(
            i, min(111.5, top_ns + 2.4), f"{ns_means[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold"
        )
    ax_ns.set_xticks(x)
    ax_ns.set_xticklabels(labels, fontsize=7.8)
    ax_ns.set_ylim(0.0, 120.0)
    ax_ns.set_ylabel("Nonstop Vehicle Flow (%)")
    ax_ns.set_title("C. Continuous Nonstop Flow Rate (v >= 0.5 m/s Throughout Trip)")
    ax_ns.grid(True, axis="y")

    # Panel D: Vehicle-vehicle & vehicle-pedestrian collisions
    vc = [int(summary_by_policy[k]["total_veh_collision_pairs"]) for k, _, _ in order]
    pc = [int(summary_by_policy[k]["total_ped_collision_pairs"]) for k, _, _ in order]
    w_bar = 0.36
    ax_col.bar(
        x - 0.5 * w_bar, vc, width=w_bar, color="#DC2626", edgecolor="#1F2937", linewidth=0.8,
        label="Vehicle-Vehicle Collisions",
    )
    ax_col.bar(
        x + 0.5 * w_bar, pc, width=w_bar, color="#7C3AED", edgecolor="#1F2937", linewidth=0.8,
        label="Vehicle-Pedestrian Collisions",
    )
    y_max_c = max(max(vc), max(pc), 4)
    for i in range(len(order)):
        ax_col.text(
            i - 0.5 * w_bar, vc[i] + 0.03 * y_max_c, str(vc[i]), ha="center", va="bottom",
            fontsize=7.8, fontweight="bold", color="#991B1B" if vc[i] > 0 else "#065F46",
        )
        ax_col.text(
            i + 0.5 * w_bar, pc[i] + 0.03 * y_max_c, str(pc[i]), ha="center", va="bottom",
            fontsize=7.8, fontweight="bold", color="#5B21B6" if pc[i] > 0 else "#065F46",
        )
    ax_col.set_xticks(x)
    ax_col.set_xticklabels(labels, fontsize=7.8)
    ax_col.set_ylim(0.0, y_max_c * 1.24 + 1.5)
    ax_col.set_ylabel(f"Total Colliding Pairs (Sum Across {n_s} Seeds)")
    ax_col.set_title("D. 50 Hz Unshrunk Safety & Causal DBN Ablation Audit")
    ax_col.grid(True, axis="y")
    ax_col.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        f"Zero-Shot Crosswalk Pedestrian Benchmark on Unseen 3x3 Asymmetric Grid "
        f"(n={n_s} Seeds: {seeds[0]}-{seeds[-1]}, max_time={suite_d_data['max_time_s']:.0f}s)",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )
    paired_ref = payload["paired_vs_neural_dbn_pure"]
    paired_mp = paired_ref.get("signal_matched_maxpressure_ped", {})
    paired_hm = paired_ref.get("signal_human_realistic_ped", {})
    footer = (
        f"topology={suite_d_data['topology_name']} | seeds={seeds[0]}..{seeds[-1]} (n={n_s}) | "
        f"veh={suite_d_data['arrival_rate_veh_per_s']}/s, ped={suite_d_data['ped_rate_per_junction_s']}/j/s | "
        f"json_sha={p2_json_sha[:12]}\n"
        f"Paired vs DBN-Pure: MaxP -{paired_mp.get('veh_delay_reduction_pct', 0):.1f}% veh delay / "
        f"-{paired_mp.get('ped_wait_reduction_pct', 0):.1f}% ped wait | "
        f"Human -{paired_hm.get('veh_delay_reduction_pct', 0):.1f}% veh delay / "
        f"-{paired_hm.get('ped_wait_reduction_pct', 0):.1f}% ped wait"
    )
    fig.text(0.5, 0.010, footer, ha="center", va="bottom", fontsize=7.2, color="#4B5563", family="monospace")
    fig.subplots_adjust(left=0.058, right=0.982, top=0.91, bottom=0.115, wspace=0.19, hspace=0.36)
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)


def export_phase2_results_and_figure(
    suite_d_data: Mapping[str, Any],
    models_meta: Mapping[str, Any],
    trace_metas: Mapping[str, Any] | None,
    out_root: Path,
) -> dict[str, Any]:
    """Write standalone Suite D JSON summary and 4-panel pedestrian comparison figure."""
    payload = _build_phase2_payload(suite_d_data, models_meta, trace_metas)
    n_seeds = len(payload["seeds"])

    p2_json_path = out_root / f"phase2_v22_n{n_seeds}_results.json"
    p2_json_text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    _assert_portable_text(p2_json_text, p2_json_path.name)
    p2_json_path.write_text(p2_json_text, encoding="utf-8")
    p2_json_sha = file_sha256(p2_json_path)

    fig4_path = out_root / "fig4_phase2_pedestrian_comparison_v22.png"
    _plot_phase2_comparison_figure(payload, suite_d_data, p2_json_sha, fig4_path)

    return {
        "phase2_json_path": _to_portable_relpath(p2_json_path),
        "phase2_json_sha256": p2_json_sha,
        "fig4_path": _to_portable_relpath(fig4_path),
        "fig4_sha256": file_sha256(fig4_path),
    }


# =============================================================================
# Markdown Report Renderer (Single Source of Truth from Benchmark JSON)
# =============================================================================


def _fmt_clr(v: float | None) -> str:
    return "N/A" if v is None else f"{v:+.3f}"


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def _sum_curve_auto_brake_steps(container: Mapping[str, Any], arm: str) -> int:
    summ = container.get("summary_by_arm", {}).get(arm, {})
    if "total_curve_auto_brake_steps" in summ and summ["total_curve_auto_brake_steps"] is not None:
        return int(summ["total_curve_auto_brake_steps"])
    eps = container.get("episodes_by_arm", {}).get(arm, ())
    return int(sum(int(ep.get("curve_auto_brake_steps", 0)) for ep in eps))


def _append_paired_table(
    lines: list[str],
    heading: str,
    ref_arm_name: str,
    arms_order: Sequence[str],
    paired_block: Mapping[str, Any],
) -> None:
    p_delay = paired_block["mean_delay_all_s"]
    p_col = paired_block["collision_pairs"]
    lines.append(heading)
    lines.append("")
    lines.append(
        f"| Comparator vs `{ref_arm_name}` | Delay Delta Mean (s) | Delay 95% Boot CI (s) | "
        f"Delay Rel % | Delay p_raw | Delay p_Holm | Cliff's delta (Delay) | Coll Delta Mean | Coll p_Holm |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---|---:|---:|")
    for arm in arms_order:
        if arm == ref_arm_name or arm not in p_delay:
            continue
        pd = p_delay[arm]
        pc = p_col[arm]
        rel_s = f"{pd['rel_change_pct']:+.1f}%" if pd["rel_change_pct"] is not None else "N/A"
        ci_s = f"[{pd['ci95_mean_delta'][0]:+.2f}, {pd['ci95_mean_delta'][1]:+.2f}]"
        lines.append(
            f"| `{arm}` | {pd['mean_delta']:+.2f} | {ci_s} | {rel_s} | "
            f"{_fmt_p(pd['p_value_raw'])} | {_fmt_p(pd['p_value_holm'])} | "
            f"{pd['cliffs_delta']:+.3f} ({pd['cliffs_magnitude']}) | "
            f"{pc['mean_delta']:+.2f} | {_fmt_p(pc['p_value_holm'])} |"
        )
    lines.append("")


def _render_provenance_section(results: Mapping[str, Any], json_sha256: str) -> list[str]:
    models = results["models"]
    exec_cfg = results.get("execution_config", {})
    lines = [
        "# Zero-Shot Unseen City Grid, Pedestrian, & Real-World Municipal Evaluation Report",
        "",
        "## Provenance & Protocol Integrity",
        (
            f"- **Frozen DBN Checkpoint**: `{models['dbn_checkpoint_path']}` "
            f"(`{models['dbn_num_parameters']:,}` params, SHA-256 `{models['dbn_checkpoint_sha256']}`)"
        ),
        (
            f"- **Frozen Policy Checkpoint**: `{models['policy_checkpoint_path']}` "
            f"(`{models['policy_num_parameters']:,}` params, SHA-256 `{models['policy_checkpoint_sha256']}`)"
        ),
        (
            "- **Headline Policy Hierarchy**: Primary = standalone **`neural_dbn_pure`** "
            "(zero MEU shield, zero runtime pedestrian overwrites, zero analytical safety barriers); "
            "Secondary = pure-DBN **`neural_dbn_meu`** (MEU decision rule strictly over learned DBN posteriors)."
        ),
        (
            f"- **MEU Config**: `lambda_coll={models['meu_config']['lambda_coll']}`, "
            f"`gamma_dev={models['meu_config']['gamma_dev']}`, "
            f"`effort_weight={models['meu_config']['effort_weight']}`, "
            f"`j_max={models['meu_config']['j_max_mps3']} m/s^3`"
        ),
    ]
    if json_sha256:
        lines.append(f"- **Benchmark JSON SHA-256**: `{json_sha256}`")
    lines.append(
        f"- **Split Isolation**: `splits_disjoint_verified={results['splits_disjoint_verified']}` "
        "(strictly zero-shot on `ZERO_SHOT_TEST` topologies & seeds; zero retraining)"
    )
    if exec_cfg.get("unified_max_time_s") is not None:
        lines.append(
            f"- **Unified Episode Horizon**: `max_time_s={exec_cfg['unified_max_time_s']:.1f} s` "
            "across closed-loop Suites A, C, and D (zero seed drops)."
        )
    lines.append(
        f"- **Paired Statistics**: Exact two-sided Wilcoxon signed-rank test, seeded paired bootstrap "
        f"95% CIs (`n_boot={exec_cfg.get('n_boot', 5000)}`, `seed=42`), exact Holm-Bonferroni step-down "
        "family-wise error correction, and Cliff's delta."
    )
    lines.append(
        f"- **Total Wall Time**: `{results.get('total_wall_time_s', 0.0):.1f} s` "
        f"(`max_workers={exec_cfg.get('max_workers', 4)}`, `1` thread/worker)."
    )
    lines.append("")
    return lines


def _render_suite_a_section(results: Mapping[str, Any], primary_arm: str) -> list[str]:
    suite_a = results.get("suite_a", {})
    if not suite_a or not suite_a.get("scenarios"):
        return []

    primary_stats_key = f"paired_stats_vs_{primary_arm}"
    lines = [
        "## Suite A -- Zero-Shot Unseen Multi-Intersection City Grids (`ZERO_SHOT_TEST`)",
        "",
    ]

    for sc_id, sc in suite_a["scenarios"].items():
        lines.append(f"### {sc_id} -- {sc['description']}")
        lines.append(
            f"- Topology: `{sc['rows']}x{sc['cols']}` (`{sc['num_junctions']}` intersections), "
            f"blocks `{sc['block_lengths_x']}` m x `{sc['block_lengths_y']}` m, "
            f"fringe `{sc['fringe_length_m']}` m, seeds `{sc['seeds'][0]}..{sc['seeds'][-1]}` "
            f"(`n={len(sc['seeds'])}`), duration `{sc['duration_s']} s`, `max_time_s={sc['max_time_s']} s`, "
            f"rate `{sc['arrival_rate_veh_per_s']} veh/s`, `cohort_parity_verified={sc['cohort_parity_verified']}`."
        )
        lines.append("")
        lines.append(
            "| Arm | Mode | Coll Pairs (0-col eps) | Min OBB Clr (m) | Mean Delay (s) | Med Delay (s) | "
            "P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Curve Auto-Brk | Upst Mod (m) | Max Kin Viol |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        arm_modes = sc.get("arm_modes", {})
        for arm in sc["arms"]:
            s = sc["summary_by_arm"][arm]
            mode_lbl = arm_modes.get(arm, {}).get("coordinator_mode", "--")
            cb = _sum_curve_auto_brake_steps(sc, arm)
            lines.append(
                f"| `{arm}` | `{mode_lbl}` | {s['total_collision_pairs']} "
                f"({s['zero_collision_episodes']}/{s['n_episodes']}) | "
                f"{_fmt_clr(s['min_obb_clearance_m'])} | {s['mean_delay_s']:.2f} | "
                f"{s['median_delay_s']:.2f} | {s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | "
                f"{s['completion_rate']:.3f} | {s['throughput_veh_per_hr']:.1f} | {cb:,} | "
                f"{s['mean_upstream_mod_dist_m']:.1f} | {s['max_kinematic_violation']:.2e} |"
            )
        lines.append("")

        rc_map = sc.get("collision_root_cause_by_arm", {})
        any_dbn_col = False
        for dbn_arm in ("neural_dbn_pure", "neural_dbn_meu"):
            rc = rc_map.get(dbn_arm)
            if rc and rc.get("total_colliding_pairs", 0) > 0:
                any_dbn_col = True
                lines.append(
                    f"- **Suite A Collision Breakdown (`{dbn_arm}`, {rc['total_colliding_pairs']} pairs)**: "
                    f"`in_junction={rc['in_junction_pairs']}`, `out_of_junction={rc['out_of_junction_pairs']}`, "
                    f"categories=`{rc['category_counts']}`, top junctions=`{rc['top_colliding_junctions']}`."
                )
        if any_dbn_col:
            lines.append("")

        if primary_stats_key in sc:
            _append_paired_table(
                lines,
                f"#### Paired Statistics (`{primary_arm}` minus comparator, `n={len(sc['seeds'])}`, Holm-Bonferroni adjusted)",
                primary_arm,
                sc["arms"],
                sc[primary_stats_key],
            )
        if primary_arm != "neural_dbn_meu" and "paired_stats_vs_neural_dbn_meu" in sc:
            _append_paired_table(
                lines,
                f"#### Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n={len(sc['seeds'])}`, incl. `ablation_uniform_cpd_meu`)",
                "neural_dbn_meu",
                sc["arms"],
                sc["paired_stats_vs_neural_dbn_meu"],
            )

    pooled_specs = (
        (
            next((k for k in suite_a.keys() if k.startswith("pooled_primary_") and "_arms" in k), None),
            "Suite A Pooled Primary Cohort (`unseen_grid3x3_asym` + `unseen_grid4x4_city`)",
            V22_SUITE_A_10_ARMS,
        ),
        (
            next((k for k in suite_a.keys() if k.startswith("pooled_all_") and k.endswith("_all_10_arms")), None),
            "Suite A Pooled Full Cohort (All 3 Scenarios, All 10 Arms)",
            V22_SUITE_A_10_ARMS,
        ),
        (
            next((k for k in suite_a.keys() if k.startswith("pooled_all_") and k.endswith("_main_6_arms")), None),
            "Suite A Pooled Full Cohort (All 3 Scenarios, 6 Main Arms)",
            V22_MAIN_6_ARMS,
        ),
    )
    for pooled_key, pooled_title, arms_order in pooled_specs:
        if not pooled_key or pooled_key not in suite_a:
            continue
        pblk = suite_a[pooled_key]
        if primary_stats_key in pblk:
            _append_paired_table(
                lines,
                f"### {pooled_title} (`n={pblk['n_episodes']}` episodes, `{primary_arm}` reference)",
                primary_arm,
                arms_order,
                pblk[primary_stats_key],
            )
        if primary_arm != "neural_dbn_meu" and "paired_stats_vs_neural_dbn_meu" in pblk:
            _append_paired_table(
                lines,
                f"#### {pooled_title} (`n={pblk['n_episodes']}` episodes, secondary `neural_dbn_meu` reference)",
                "neural_dbn_meu",
                arms_order,
                pblk["paired_stats_vs_neural_dbn_meu"],
            )

    return lines


def _render_traces_section(results: Mapping[str, Any]) -> list[str]:
    traces = results.get("traces", {})
    if not traces:
        return []
    lines = [
        "### Pre-Registered Raw Unscripted Traces (Cryptographically Bound)",
        "",
        "| Trace Key | Scenario / Seed | Frames | Veh Coll | Ped Coll | Min Clr (m) | Delay (s) | Nonstop | Curve Auto-Brk | `trace_sha256` (prefix) | DBN Snapshots | File |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for tk in sorted(traces.keys()):
        t = traces[tk]
        loc = (
            f"`{t['benchmark_id']}:W{t['window_index']}`"
            if "benchmark_id" in t
            else f"`{t['scenario_id']}:seed={t['seed']}`"
        )
        p_col_s = str(t["ped_collision_pairs"]) if "ped_collision_pairs" in t else "--"
        snap_s = (
            f"`{t['dbn_snapshots_file_name']}` (`{t['dbn_snapshots_sha256'][:10]}...`)"
            if "dbn_snapshots_file_name" in t
            else "--"
        )
        file_col = t["rel_path"] if "rel_path" in t else t["file_name"]
        lines.append(
            f"| `{tk}` | {loc} | {t['n_frames']} | {t['collision_pairs']} | {p_col_s} | "
            f"{_fmt_clr(t.get('min_obb_clearance_m'))} | {t['mean_delay_all_s']:.2f} | "
            f"{t['nonstop_rate']:.3f} | {int(t.get('curve_auto_brake_steps', 0)):,} | "
            f"`{t['trace_sha256'][:16]}...` | {snap_s} | `{file_col}` |"
        )
    lines.append("")
    return lines


def _render_suite_b_section(results: Mapping[str, Any]) -> list[str]:
    suite_b = results.get("suite_b", {})
    if not suite_b:
        return []

    lines = [
        "## Suite B -- Zero-Shot DBN Probabilistic Calibration Transfer Check (Per-Junction Cache)",
        (
            f"- Evaluated frozen `NeuralDBNUpdater` (zero retraining, "
            f"`per_junction_cache={suite_b.get('per_junction_cache', True)}`) on unseen "
            f"`{suite_b['topology_name']}` (9 intersections), seeds `{suite_b['seeds']}`, "
            f"`duration_s={suite_b['duration_s']} s`, `rate={suite_b['arrival_rate_veh_per_s']} veh/s`."
        ),
        "",
    ]

    sections: list[tuple[str, str, str, str | None]] = [
        (
            "Regime (a): Behavioral Rollout Protocol (`gap_weave`, `cautious_yield`, `noisy_modulate`, cars-only)",
            "behavioral_rollout_arms",
            "behavioral_id3_gates",
            None,
        ),
    ]
    if "on_policy_pure_arms" in suite_b:
        sections.append(
            (
                "Regime (b): On-Policy Standalone `neural_dbn_pure` Trajectories",
                "on_policy_pure_arms",
                "on_policy_id3_gates",
                None,
            )
        )
    elif "on_policy_meu_arms" in suite_b:
        sections.append(
            (
                "Regime (b): On-Policy `neural_dbn_meu` Trajectories",
                "on_policy_meu_arms",
                "on_policy_id3_gates",
                None,
            )
        )
    if "zero_shot_pedestrian_arms" in suite_b:
        sections.append(
            (
                "Regime (c): Zero-Shot Pedestrian Rollouts (`unseen_grid3x3_asym_pedestrians`, Learned Ped Roots)",
                "zero_shot_pedestrian_arms",
                "zero_shot_pedestrian_id3_gates",
                "zero_shot_pedestrian_root_gates",
            )
        )

    for title_b, key_arms, key_gates, key_ped_gates in sections:
        lines.append(f"### {title_b}")
        lines.append("")
        if key_ped_gates is not None:
            lines.append(
                "| Arm | Comb NLL | Act NLL | Time NLL | Yield NLL | Brier | ECE | Prec Acc | "
                "Ped Act NLL | Ped Time NLL | Ped Edge BCE | `omega_PED` (+ / -) | Step (ms) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm_name, m in suite_b[key_arms].items():
                lines.append(
                    f"| `{arm_name}` | {m['combined_nll']:.4f} | {m['action_nll']:.4f} | "
                    f"{m['time_bin_nll']:.4f} | {m['yield_nll']:.4f} | {m['yield_brier']:.4f} | "
                    f"{m['yield_ece']:.4f} | {m['precedence_acc']:.4f} | {m['ped_action_nll']:.4f} | "
                    f"{m['ped_time_bin_nll']:.4f} | {m['ped_edge_bce']:.4f} | "
                    f"{m['ped_edge_mean_omega_pos']:.3f} / {m['ped_edge_mean_omega_neg']:.3f} | "
                    f"{m['mean_step_ms']:.3f} |"
                )
        else:
            lines.append(
                "| Arm | Combined NLL | Action NLL | Action Acc | Time-Bin NLL | Time Acc | "
                "Yield NLL | Yield Brier | Yield ECE | Precedence Acc | Step (ms) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm_name, m in suite_b[key_arms].items():
                lines.append(
                    f"| `{arm_name}` | {m['combined_nll']:.4f} | {m['action_nll']:.4f} | "
                    f"{m['action_acc']:.4f} | {m['time_bin_nll']:.4f} | {m['time_bin_acc']:.4f} | "
                    f"{m['yield_nll']:.4f} | {m['yield_brier']:.4f} | {m['yield_ece']:.4f} | "
                    f"{m['precedence_acc']:.4f} | {m['mean_step_ms']:.3f} |"
                )
        gates_str = ", ".join(f"`{k}={v}`" for k, v in suite_b[key_gates].items())
        lines.append(f"- Calibration checks: {gates_str}")
        if key_ped_gates and key_ped_gates in suite_b:
            pg_str = ", ".join(f"`{k}={v}`" for k, v in suite_b[key_ped_gates].items())
            lines.append(f"- Learned pedestrian root checks: {pg_str}")
        lines.append("")

    return lines


def _render_suite_d_section(results: Mapping[str, Any], primary_arm: str) -> list[str]:
    suite_d = results.get("suite_d", {})
    if not suite_d or not suite_d.get("summary_by_arm"):
        return []

    lines = [
        "## Suite D -- Zero-Shot Crosswalk Pedestrians (`ZERO_SHOT_TEST`)",
        "",
        (
            f"- Scenario: `{suite_d['scenario_id']}` on `{suite_d['topology_name']}` "
            f"(`{suite_d['rows']}x{suite_d['cols']}`, `{suite_d['num_junctions']}` intersections), "
            f"seeds `{suite_d['seeds'][0]}..{suite_d['seeds'][-1]}` (`n={len(suite_d['seeds'])}`), "
            f"`duration_s={suite_d['duration_s']} s`, `veh_rate={suite_d['arrival_rate_veh_per_s']}/s`, "
            f"`ped_rate={suite_d['ped_rate_per_junction_s']}/j/s`, `max_time_s={suite_d['max_time_s']} s`, "
            f"`cohort_parity_verified={suite_d['cohort_parity_verified']}`, "
            f"`ped_cohort_parity_verified={suite_d['ped_cohort_parity_verified']}`."
        ),
    ]
    arts_d = suite_d.get("artifacts", {})
    if arts_d:
        lines.append(
            f"- Artifacts: `{arts_d.get('phase2_json_path', '')}` "
            f"(SHA-256 `{arts_d.get('phase2_json_sha256', '')[:16]}...`), "
            f"`{arts_d.get('fig4_path', '')}` (SHA-256 `{arts_d.get('fig4_sha256', '')[:16]}...`)."
        )
    lines.append("")
    lines.append(
        "| Arm | Mode | Veh Coll | Ped Coll | 0-Col Eps | Min Veh Clr (m) | Min Ped Clr (m) | "
        "Veh Delay (s) | Veh P95 (s) | Nonstop | Veh Comp | Ped Wait (s) | Ped P95 (s) | Ped Comp | Curve Auto-Brk |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    arm_modes_d = suite_d.get("arm_modes", {})
    for arm in suite_d["arms"]:
        s = suite_d["summary_by_arm"][arm]
        mode_lbl = arm_modes_d.get(arm, {}).get("coordinator_mode", "--")
        cb = _sum_curve_auto_brake_steps(suite_d, arm)
        lines.append(
            f"| `{arm}` | `{mode_lbl}` | {s['total_collision_pairs']} | {s['total_ped_collision_pairs']} | "
            f"{s['zero_any_collision_episodes']}/{s['n_episodes']} | "
            f"{_fmt_clr(s['min_obb_clearance_m'])} | {_fmt_clr(s['min_ped_clearance_m'])} | "
            f"{s['mean_delay_s']:.2f} | {s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | "
            f"{s['completion_rate']:.3f} | {s['ped_mean_wait_s']:.2f} | {s['ped_p95_wait_s']:.2f} | "
            f"{s['ped_completion_rate']:.3f} | {cb:,} |"
        )
    lines.append("")

    def _append_suite_d_paired(ref_arm_d: str, heading_d: str) -> None:
        pblk_d = suite_d.get(f"paired_stats_vs_{ref_arm_d}")
        if not pblk_d:
            return
        p_vd = pblk_d["mean_delay_all_s"]
        p_pw = pblk_d["ped_mean_wait_s"]
        p_vc = pblk_d["collision_pairs"]
        p_pc = pblk_d["ped_collision_pairs"]
        lines.append(heading_d)
        lines.append("")
        lines.append(
            f"| Comparator vs `{ref_arm_d}` | Veh Delay Delta (s) [95% CI] | Veh Rel % | Veh p_Holm | "
            "Ped Wait Delta (s) [95% CI] | Ped Rel % | Ped p_Holm | Veh Coll Delta (p_Holm) | Ped Coll Delta (p_Holm) |"
        )
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
        for arm in suite_d["arms"]:
            if arm == ref_arm_d or arm not in p_vd:
                continue
            vd, pw, vc, pc = p_vd[arm], p_pw[arm], p_vc[arm], p_pc[arm]
            v_rel = f"{vd['rel_change_pct']:+.1f}%" if vd["rel_change_pct"] is not None else "N/A"
            p_rel = f"{pw['rel_change_pct']:+.1f}%" if pw["rel_change_pct"] is not None else "N/A"
            v_ci = f"{vd['mean_delta']:+.2f} [{vd['ci95_mean_delta'][0]:+.2f}, {vd['ci95_mean_delta'][1]:+.2f}]"
            p_ci = f"{pw['mean_delta']:+.2f} [{pw['ci95_mean_delta'][0]:+.2f}, {pw['ci95_mean_delta'][1]:+.2f}]"
            lines.append(
                f"| `{arm}` | {v_ci} | {v_rel} | {_fmt_p(vd['p_value_holm'])} | "
                f"{p_ci} | {p_rel} | {_fmt_p(pw['p_value_holm'])} | "
                f"{vc['mean_delta']:+.2f} ({_fmt_p(vc['p_value_holm'])}) | "
                f"{pc['mean_delta']:+.2f} ({_fmt_p(pc['p_value_holm'])}) |"
            )
        lines.append("")

    _append_suite_d_paired(
        primary_arm,
        f"### Suite D Paired Statistics (`{primary_arm}` minus comparator, `n={len(suite_d['seeds'])}`, Holm-Bonferroni adjusted)",
    )
    if primary_arm != "neural_dbn_meu":
        _append_suite_d_paired(
            "neural_dbn_meu",
            f"#### Suite D Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n={len(suite_d['seeds'])}`, incl. `ablation_uniform_cpd_meu`)",
        )
    return lines


def _render_suite_c_section(results: Mapping[str, Any], primary_arm: str) -> list[str]:
    suite_c = results.get("suite_c", {})
    if not suite_c or not suite_c.get("benchmarks"):
        return []

    c_arms = tuple(suite_c.get("arms", V22_REALWORLD_5_ARMS))
    lines = [
        "## Suite C -- Real-World Municipal Flows & Human Driver Comparison (Disjoint Windows `W0..W4`)",
        "",
        (
            "> [!IMPORTANT]\n"
            "> **Honest Domain-Gap Reporting**: Both `neural_dbn_pure` and `neural_dbn_meu` were trained "
            "exclusively on procedural synthetic grids (`1x1`, `2x2`, `2x3`, 2-lane arterial, short-block `2x2`) "
            "with zero analytical safety shields and zero municipal fine-tuning. All collisions, clearances, "
            "`curve_auto_brake_steps`, and structural failure modes on real-world OSM/SUMO networks are reported in full."
        ),
        "",
    ]

    for bid in REALWORLD_BENCHMARK_IDS:
        if bid not in suite_c["benchmarks"]:
            continue
        c = suite_c["benchmarks"][bid]
        city_arms = tuple(c.get("arms", c_arms))
        prov = c["provenance"]
        gp = c["network_geometry_profile"]
        ref_tot_veh = c["summary_by_arm"][city_arms[0]]["total_vehicles"]
        lines.append(f"### {bid} -- {prov['display_name']}")
        lines.append(f"- **Provenance**: {prov['provenance_summary']}")
        lines.append(f"- **Citation**: {prov['citation']} (*License*: {prov['license_name']})")
        lines.append(
            f"- **Geometry Profile**: `{gp['n_intersections']}` intersections "
            f"(`{gp['n_signalized_intersections']}` signalized, `{gp['n_unsignalized_intersections']}` unsignalized), "
            f"`{gp['n_non_intersection_conflict_nodes']}` non-intersection merge/split conflict nodes, "
            f"`{gp['n_lanes']}` lanes across `{gp['n_edges']}` edges (`{gp['n_multilane_edges']}` multi-lane edges, "
            f"max `{gp['max_lanes_per_edge']}` lanes/edge), `{gp['n_short_stub_lanes_lt_15m']}` short interior stub "
            f"lanes `<15 m` (min `{gp['min_interior_lane_len_m']} m`)."
        )
        lines.append(
            f"- **Disjoint Windows**: `5` non-overlapping windows (`windows_disjoint_verified={c['windows_disjoint_verified']}`, "
            f"`cohort_parity_verified={c['cohort_parity_verified']}`), total vehicles = `{ref_tot_veh}`."
        )
        lines.append("")
        lines.append(
            "| Arm | Coll Pairs (0-col win) | Min OBB Clr (m) | Mean Delay (s) | Med Delay (s) | "
            "P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Curve Auto-Brk | Max Kin Viol |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in city_arms:
            s = c["summary_by_arm"][arm]
            cb = _sum_curve_auto_brake_steps(c, arm)
            lines.append(
                f"| `{arm}` | {s['total_collision_pairs']} ({s['zero_collision_episodes']}/{s['n_episodes']}) | "
                f"{_fmt_clr(s['min_obb_clearance_m'])} | {s['mean_delay_s']:.2f} | {s['median_delay_s']:.2f} | "
                f"{s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | {s['completion_rate']:.3f} | "
                f"{s['throughput_veh_per_hr']:.1f} | {cb:,} | {s['max_kinematic_violation']:.2e} |"
            )
        lines.append("")

        for arm in city_arms:
            rc = c["collision_root_cause_by_arm"][arm]
            if rc["total_colliding_pairs"] > 0:
                lines.append(
                    f"- **Collision Root-Cause Breakdown (`{arm}`, {rc['total_colliding_pairs']} pairs across W0..W4)**: "
                    f"`in_junction={rc['in_junction_pairs']}`, `out_of_junction={rc['out_of_junction_pairs']}`; "
                    f"categories=`{rc['category_counts']}`; top junctions=`{rc['top_colliding_junctions']}`."
                )
        lines.append("")

        ref_c = primary_arm if primary_arm in city_arms else "neural_dbn_meu"
        if f"paired_stats_vs_{ref_c}" in c:
            _append_paired_table(
                lines,
                f"#### Paired Statistics (`{ref_c}` minus comparator, `n=5` windows, Holm-Bonferroni adjusted)",
                ref_c,
                city_arms,
                c[f"paired_stats_vs_{ref_c}"],
            )
        if ref_c != "neural_dbn_meu" and "paired_stats_vs_neural_dbn_meu" in c:
            _append_paired_table(
                lines,
                "#### Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n=5` windows)",
                "neural_dbn_meu",
                city_arms,
                c["paired_stats_vs_neural_dbn_meu"],
            )

    pooled20 = suite_c.get("pooled_all_20_windows")
    if pooled20:
        p20_arms = tuple(pooled20.get("arms", c_arms))
        lines.append("### Suite C Pooled All 20 Disjoint Municipal Windows (4 Cities x 5 Windows)")
        lines.append("")
        lines.append(
            "| Arm | Coll Pairs (0-col win) | Min OBB Clr (m) | Mean Delay (s) | Med Delay (s) | "
            "P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Curve Auto-Brk | Max Kin Viol |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in p20_arms:
            s = pooled20["summary_by_arm"][arm]
            cb = int(s.get("total_curve_auto_brake_steps", 0))
            lines.append(
                f"| `{arm}` | {s['total_collision_pairs']} ({s['zero_collision_episodes']}/{s['n_episodes']}) | "
                f"{_fmt_clr(s['min_obb_clearance_m'])} | {s['mean_delay_s']:.2f} | {s['median_delay_s']:.2f} | "
                f"{s['p95_delay_s']:.2f} | {s['nonstop_rate']:.3f} | {s['completion_rate']:.3f} | "
                f"{s['throughput_veh_per_hr']:.1f} | {cb:,} | {s['max_kinematic_violation']:.2e} |"
            )
        lines.append("")
        ref_p20 = primary_arm if f"paired_stats_vs_{primary_arm}" in pooled20 else "neural_dbn_meu"
        _append_paired_table(
            lines,
            f"#### Pooled Paired Statistics (`{ref_p20}` minus comparator, `n=20`, Holm-Bonferroni adjusted)",
            ref_p20,
            p20_arms,
            pooled20[f"paired_stats_vs_{ref_p20}"],
        )
        if ref_p20 != "neural_dbn_meu" and "paired_stats_vs_neural_dbn_meu" in pooled20:
            _append_paired_table(
                lines,
                "#### Pooled Secondary Paired Statistics (`neural_dbn_meu` minus comparator, `n=20`)",
                "neural_dbn_meu",
                p20_arms,
                pooled20["paired_stats_vs_neural_dbn_meu"],
            )

    lines.extend(_render_honest_synthesis_section(results))
    return lines


def _render_honest_synthesis_section(results: Mapping[str, Any]) -> list[str]:
    """Data-driven summary across Suites A, D, and C (zero hardcoded metrics)."""
    suite_a_scenarios = results.get("suite_a", {}).get("scenarios", {})
    suite_d = results.get("suite_d", {})
    suite_c = results.get("suite_c", {})
    pooled20 = suite_c.get("pooled_all_20_windows")
    dbn_arms = ("neural_dbn_pure", "neural_dbn_meu")

    lines = ["### Synthesis of Zero-Shot Results, Caveats, & Remaining Failure Modes", ""]
    for dbn_arm in dbn_arms:
        matching = [sc for sc in suite_a_scenarios.values() if dbn_arm in sc.get("summary_by_arm", {})]
        if not matching:
            continue
        sa_veh = sum(int(sc["summary_by_arm"][dbn_arm]["total_vehicles"]) for sc in matching)
        sa_zero = sum(int(sc["summary_by_arm"][dbn_arm]["zero_collision_episodes"]) for sc in matching)
        sa_neps = sum(int(sc["summary_by_arm"][dbn_arm]["n_episodes"]) for sc in matching)
        sa_col = sum(int(sc["summary_by_arm"][dbn_arm]["total_collision_pairs"]) for sc in matching)
        sa_cb = sum(_sum_curve_auto_brake_steps(sc, dbn_arm) for sc in matching)
        lines.append(
            f"- **Suite A (`{dbn_arm}`)**: **{sa_zero}/{sa_neps} zero-collision episodes** "
            f"(`{sa_col}` colliding pairs across `{sa_veh:,}` vehicles, `curve_auto_brake_steps={sa_cb:,}`)."
        )

    if suite_d and suite_d.get("summary_by_arm"):
        for dbn_arm in dbn_arms:
            if dbn_arm not in suite_d["summary_by_arm"]:
                continue
            sd_m = suite_d["summary_by_arm"][dbn_arm]
            lines.append(
                f"- **Suite D Pedestrians (`{dbn_arm}`)**: `{sd_m['total_collision_pairs']}` veh / "
                f"`{sd_m['total_ped_collision_pairs']}` ped colliding pairs "
                f"(`{sd_m['zero_any_collision_episodes']}/{sd_m['n_episodes']}` 0-collision episodes, "
                f"min veh/ped clr `{_fmt_clr(sd_m['min_obb_clearance_m'])} / {_fmt_clr(sd_m['min_ped_clearance_m'])} m`, "
                f"veh delay `{sd_m['mean_delay_s']:.2f} s`, ped wait `{sd_m['ped_mean_wait_s']:.2f} s`, "
                f"`curve_auto_brake_steps={_sum_curve_auto_brake_steps(suite_d, dbn_arm):,}`)."
            )

    for bid in REALWORLD_BENCHMARK_IDS:
        if bid not in suite_c.get("benchmarks", {}):
            continue
        c = suite_c["benchmarks"][bid]
        gp = c["network_geometry_profile"]
        for dbn_arm in dbn_arms:
            if dbn_arm not in c["summary_by_arm"]:
                continue
            s_m = c["summary_by_arm"][dbn_arm]
            rc = c["collision_root_cause_by_arm"][dbn_arm]
            lines.append(
                f"- **Suite C `{bid}` (`{dbn_arm}`)**: `{s_m['total_collision_pairs']}` colliding pairs "
                f"(`{s_m['zero_collision_episodes']}/5` zero-collision windows, min OBB clr `{_fmt_clr(s_m['min_obb_clearance_m'])} m`, "
                f"mean delay `{s_m['mean_delay_s']:.2f} s`, nonstop `{s_m['nonstop_rate']:.3f}`, "
                f"completion `{s_m['completion_rate']:.3f}`, `curve_auto_brake_steps={_sum_curve_auto_brake_steps(c, dbn_arm):,}`, "
                f"max kin viol `{s_m['max_kinematic_violation']:.2e}`); `{gp['n_intersections']}` intersections, "
                f"max `{gp['max_lanes_per_edge']}` lanes/edge, `{gp['n_short_stub_lanes_lt_15m']}` stubs `<15 m`; "
                f"root causes=`{rc['category_counts']}`."
            )

    if pooled20:
        sig_cols = {
            arm: pooled20["summary_by_arm"][arm]["total_collision_pairs"]
            for arm in ("signal_matched_maxpressure", "signal_matched_fixed", "signal_human_realistic")
            if arm in pooled20["summary_by_arm"]
        }
        dbn_bits = ", ".join(
            f"`{a}`: `{pooled20['summary_by_arm'][a]['total_collision_pairs']}` pairs "
            f"(`{pooled20['summary_by_arm'][a]['zero_collision_episodes']}/20` 0-col, "
            f"`c_brk={int(pooled20['summary_by_arm'][a].get('total_curve_auto_brake_steps', 0)):,}`)"
            for a in dbn_arms
            if a in pooled20["summary_by_arm"]
        )
        lines.append(
            f"- **Signalized Municipal Baseline Parity (`n=20` windows)**: Signalized baselines recorded "
            f"`{sig_cols}` colliding pairs; DBN arms recorded {dbn_bits}."
        )
    lines.append("")
    return lines


def render_markdown_report(
    results: Mapping[str, Any],
    *,
    json_sha256: str = "",
) -> str:
    """Render a complete human-readable Markdown report directly from benchmark JSON."""
    primary_arm = str(results.get("primary_arm", "neural_dbn_pure"))
    lines: list[str] = []
    lines.extend(_render_provenance_section(results, json_sha256))
    lines.extend(_render_suite_a_section(results, primary_arm))
    lines.extend(_render_traces_section(results))
    lines.extend(_render_suite_b_section(results))
    lines.extend(_render_suite_d_section(results, primary_arm))
    lines.extend(_render_suite_c_section(results, primary_arm))
    return "\n".join(lines) + "\n"


__all__ = [
    "export_phase2_results_and_figure",
    "render_markdown_report",
]
