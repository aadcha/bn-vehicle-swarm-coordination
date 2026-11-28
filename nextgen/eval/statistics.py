"""Deterministic paired statistical testing, cohort aggregation, and SHA-256 parity auditing.

Implements:
- Exact paired Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) with zero-diff edge handling
- Seeded paired bootstrap 95% confidence intervals (`n_boot=5000`, mean & median deltas)
- Exact Holm-Bonferroni step-down family-wise error rate adjustment
- Cliff's delta nonparametric effect size + Romano magnitude labels
- Full cohort episode-metric aggregation (`n_episodes`, `total_vehicles`, `total_collision_pairs`,
  `mean_collisions_per_ep`, `zero_collision_episodes`, `min_obb_clearance_m`, `mean_delay_s`,
  `median_delay_s`, `p95_delay_s`, `completion_rate`, `throughput_veh_per_hr`, `nonstop_rate`,
  `mean_upstream_mod_dist_m`, `max_kinematic_violation`)
- Strict cross-arm `cohort_sha256` parity verification (zero seed drops, zero mismatched demand)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, Literal

import numpy as np
from scipy import stats


# =============================================================================
# Nonparametric Effect Size & Paired Statistical Tests
# =============================================================================


def cliffs_delta(
    x: Sequence[float],
    y: Sequence[float],
) -> tuple[float, str]:
    """Compute exact Cliff's delta in `[-1, 1]` and standard Romano magnitude label.

    Positive delta indicates values in `x` tend to be larger than values in `y`.
    """
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size == 0 or ay.size == 0:
        raise ValueError("cliffs_delta requires non-empty sequences.")
    if not (np.all(np.isfinite(ax)) and np.all(np.isfinite(ay))):
        raise ValueError("cliffs_delta received non-finite values.")

    diff = ax[:, None] - ay[None, :]
    n_gt = int(np.sum(diff > 1e-12))
    n_lt = int(np.sum(diff < -1e-12))
    delta = float((n_gt - n_lt) / (ax.size * ay.size))

    ad = abs(delta)
    if ad < 0.147:
        label = "negligible"
    elif ad < 0.330:
        label = "small"
    elif ad < 0.474:
        label = "medium"
    else:
        label = "large"
    return delta, label


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
    stat: Literal["mean", "median"] = "mean",
) -> dict[str, float]:
    """Deterministic seeded paired bootstrap CI for `stat(x - y)`."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.shape != ay.shape or ax.ndim != 1 or ax.size == 0:
        raise ValueError(f"paired_bootstrap_ci requires equal-length 1D non-empty arrays, got {ax.shape} vs {ay.shape}.")
    if not (np.all(np.isfinite(ax)) and np.all(np.isfinite(ay))):
        raise ValueError("paired_bootstrap_ci received non-finite values.")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if stat not in ("mean", "median"):
        raise ValueError(f"Unsupported stat {stat!r}; expected 'mean' or 'median'.")

    diffs = ax - ay
    n = int(diffs.size)
    point = float(np.mean(diffs)) if stat == "mean" else float(np.median(diffs))

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    samples = diffs[idx]
    boot_vals = samples.mean(axis=1) if stat == "mean" else np.median(samples, axis=1)

    lo = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(boot_vals, ddof=1))
    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "se": se,
        "n_boot": float(n_boot),
        "alpha": float(alpha),
    }


def paired_wilcoxon(
    x: Sequence[float],
    y: Sequence[float],
    *,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    zero_tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact paired Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) with zero-diff guard."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.shape != ay.shape or ax.ndim != 1 or ax.size == 0:
        raise ValueError(f"paired_wilcoxon requires equal-length 1D non-empty arrays, got {ax.shape} vs {ay.shape}.")
    if not (np.all(np.isfinite(ax)) and np.all(np.isfinite(ay))):
        raise ValueError("paired_wilcoxon received non-finite values.")

    diffs = ax - ay
    diffs = np.where(np.abs(diffs) <= zero_tol, 0.0, diffs)
    nz = diffs[diffs != 0.0]
    n_pairs = int(diffs.size)
    n_nonzero = int(nz.size)

    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "method": "all_zero",
        }

    # Exact method is valid whenever there are no ties among |nz|; otherwise scipy auto-selects approx
    abs_nz = np.abs(nz)
    has_ties = np.unique(np.round(abs_nz, 12)).size < abs_nz.size
    method = "approx" if (has_ties or n_nonzero > 50) else "exact"
    res = stats.wilcoxon(
        nz,
        zero_method="wilcox",
        alternative=alternative,
        method=method,
    )
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    if not math.isfinite(p_val):
        p_val = 1.0
    p_val = max(0.0, min(1.0, p_val))
    return {
        "statistic": stat_val,
        "p_value": p_val,
        "n_pairs": n_pairs,
        "n_nonzero": n_nonzero,
        "method": method,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute exact Holm-Bonferroni step-down adjusted p-values (monotone, in `[0, 1]`)."""
    raw = [float(p) for p in p_values]
    m = len(raw)
    if m == 0:
        return []
    for p in raw:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value {p!r}; expected finite value in [0, 1].")

    order = sorted(range(m), key=lambda i: (raw[i], i))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = min(1.0, (m - rank) * raw[orig_idx])
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def holm_bonferroni_dict(p_map: Mapping[str, float]) -> dict[str, float]:
    """Apply exact Holm-Bonferroni step-down adjustment to a keyed mapping of p-values."""
    keys = list(p_map.keys())
    adj = holm_bonferroni([p_map[k] for k in keys])
    return {k: adj[i] for i, k in enumerate(keys)}


def paired_comparison(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    lower_is_better: bool = True,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
    tie_tol: float = 1e-9,
) -> dict[str, Any]:
    """Full paired comparison of `arm_a` minus `arm_b` (`delta = arm_a - arm_b`)."""
    ax = np.asarray(arm_a, dtype=np.float64)
    ay = np.asarray(arm_b, dtype=np.float64)
    if ax.shape != ay.shape or ax.ndim != 1 or ax.size == 0:
        raise ValueError(f"paired_comparison requires equal-length 1D non-empty sequences, got {ax.shape} vs {ay.shape}.")
    if not (np.all(np.isfinite(ax)) and np.all(np.isfinite(ay))):
        raise ValueError("paired_comparison received non-finite values.")

    diffs = ax - ay
    mean_a = float(np.mean(ax))
    mean_b = float(np.mean(ay))
    median_a = float(np.median(ax))
    median_b = float(np.median(ay))
    mean_delta = float(np.mean(diffs))
    median_delta = float(np.median(diffs))
    rel_pct: float | None = (
        float(100.0 * (mean_a - mean_b) / abs(mean_b)) if abs(mean_b) > 1e-12 else None
    )

    boot_mean = paired_bootstrap_ci(ax, ay, n_boot=n_boot, alpha=alpha, seed=seed, stat="mean")
    boot_median = paired_bootstrap_ci(ax, ay, n_boot=n_boot, alpha=alpha, seed=seed + 17, stat="median")
    wilc = paired_wilcoxon(ax, ay, alternative="two-sided")
    cd, cd_mag = cliffs_delta(ax, ay)

    if lower_is_better:
        n_a_better = int(np.sum(diffs < -tie_tol))
        n_b_better = int(np.sum(diffs > tie_tol))
    else:
        n_a_better = int(np.sum(diffs > tie_tol))
        n_b_better = int(np.sum(diffs < -tie_tol))
    n_ties = int(diffs.size) - n_a_better - n_b_better

    return {
        "n_pairs": int(diffs.size),
        "lower_is_better": bool(lower_is_better),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "median_a": round(median_a, 6),
        "median_b": round(median_b, 6),
        "mean_delta": round(mean_delta, 6),
        "median_delta": round(median_delta, 6),
        "rel_change_pct": round(rel_pct, 3) if rel_pct is not None else None,
        "ci95_mean_delta": [round(boot_mean["ci_low"], 6), round(boot_mean["ci_high"], 6)],
        "ci95_median_delta": [round(boot_median["ci_low"], 6), round(boot_median["ci_high"], 6)],
        "boot_se_mean_delta": round(boot_mean["se"], 6),
        "n_boot": int(n_boot),
        "wilcoxon_stat": round(float(wilc["statistic"]), 6),
        "wilcoxon_method": str(wilc["method"]),
        "n_nonzero_pairs": int(wilc["n_nonzero"]),
        "p_value_raw": float(wilc["p_value"]),
        "cliffs_delta": round(float(cd), 6),
        "cliffs_magnitude": cd_mag,
        "n_a_better": n_a_better,
        "n_ties": n_ties,
        "n_b_better": n_b_better,
    }


def compare_reference_against_arms(
    reference_arm: str,
    arm_series: Mapping[str, Sequence[float]],
    *,
    lower_is_better: bool = True,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run paired comparisons of `reference_arm` vs every other arm + Holm-Bonferroni correction."""
    if reference_arm not in arm_series:
        raise KeyError(f"Reference arm {reference_arm!r} missing from arm_series: {sorted(arm_series)}.")

    ref_vals = arm_series[reference_arm]
    others = [k for k in arm_series.keys() if k != reference_arm]
    results: dict[str, dict[str, Any]] = {}
    raw_p: dict[str, float] = {}

    for other in others:
        comp = paired_comparison(
            ref_vals,
            arm_series[other],
            lower_is_better=lower_is_better,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )
        results[other] = comp
        raw_p[other] = float(comp["p_value_raw"])

    adj_p = holm_bonferroni_dict(raw_p)
    for other in others:
        p_h = float(adj_p[other])
        results[other]["p_value_holm"] = float(p_h)
        results[other]["significant_holm_05"] = bool(p_h < 0.05)

    return results


# =============================================================================
# Episode Metric Aggregation & Cross-Arm Cohort SHA-256 Parity
# =============================================================================


def _ep_float(ep: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        if k in ep and ep[k] is not None:
            return float(ep[k])
    return float(default)


def _ep_int(ep: Mapping[str, Any], *keys: str, default: int = 0) -> int:
    for k in keys:
        if k in ep and ep[k] is not None:
            return int(ep[k])
    return int(default)


def aggregate_episode_metrics(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-episode metric dicts cleanly into a complete cohort summary.

    Supports raw `TrafficSimulator.episode_metrics()` dicts as well as enriched episode records
    carrying `mean_upstream_mod_dist_m`. Sanitizes non-finite clearances to `None` for strict
    RFC 8259 JSON compliance (`allow_nan=False`).
    """
    if not episodes:
        raise ValueError("aggregate_episode_metrics requires at least one episode dict.")

    n_ep = len(episodes)
    n_totals = [_ep_int(ep, "n_total") for ep in episodes]
    n_completeds = [_ep_int(ep, "n_completed") for ep in episodes]
    col_pairs = [_ep_int(ep, "collision_pairs", "collisions") for ep in episodes]
    col_events = [_ep_int(ep, "collision_events") for ep in episodes]

    mean_delays = [_ep_float(ep, "mean_delay_all_s", "mean_delay_s") for ep in episodes]
    p95_delays = [_ep_float(ep, "p95_delay_all_s", "p95_delay_s") for ep in episodes]
    depart_delays = [_ep_float(ep, "mean_depart_delay_s") for ep in episodes]
    comp_rates = [_ep_float(ep, "completion_rate") for ep in episodes]
    throughputs = [_ep_float(ep, "throughput_veh_per_hr") for ep in episodes]
    nonstops = [_ep_float(ep, "nonstop_rate") for ep in episodes]
    up_mods = [_ep_float(ep, "mean_upstream_mod_dist_m") for ep in episodes]
    curve_brakes = [_ep_int(ep, "curve_auto_brake_steps") for ep in episodes]

    for metric_lbl, vals in (
        ("mean_delay_all_s", mean_delays),
        ("p95_delay_all_s", p95_delays),
        ("completion_rate", comp_rates),
        ("throughput_veh_per_hr", throughputs),
        ("nonstop_rate", nonstops),
    ):
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"aggregate_episode_metrics received non-finite values in {metric_lbl!r}.")

    finite_clrs = [
        float(ep["min_obb_clearance_m"])
        for ep in episodes
        if ep.get("min_obb_clearance_m") is not None and math.isfinite(float(ep["min_obb_clearance_m"]))
    ]

    kin_viols: list[float] = []
    for ep in episodes:
        kin_viols.append(
            max(
                _ep_float(ep, "max_v_violation_mps", "max_v_viol"),
                _ep_float(ep, "max_a_violation_mps2", "max_a_viol"),
                _ep_float(ep, "max_jerk_violation_mps3", "max_jerk_viol"),
                _ep_float(ep, "max_friction_violation_mps2", "max_fric_viol"),
                _ep_float(ep, "max_kinematic_violation"),
            )
        )

    total_veh = int(sum(n_totals))
    total_comp = int(sum(n_completeds))
    total_col_pairs = int(sum(col_pairs))
    total_col_events = int(sum(col_events))
    zero_col_eps = int(sum(1 for c in col_pairs if c == 0))
    any_nan = any(bool(ep.get("nan_detected", False)) for ep in episodes)
    total_teleports = int(sum(_ep_int(ep, "teleport_count") for ep in episodes))

    veh_weighted_delay = (
        float(sum(d * n for d, n in zip(mean_delays, n_totals)) / total_veh)
        if total_veh > 0
        else float(np.mean(mean_delays))
    )

    return {
        "n_episodes": n_ep,
        "total_vehicles": total_veh,
        "total_completed": total_comp,
        "total_collision_pairs": total_col_pairs,
        "total_collision_events": total_col_events,
        "mean_collisions_per_ep": round(float(np.mean(col_pairs)), 4),
        "zero_collision_episodes": zero_col_eps,
        "min_obb_clearance_m": round(float(min(finite_clrs)), 4) if finite_clrs else None,
        "mean_min_obb_clearance_m": round(float(np.mean(finite_clrs)), 4) if finite_clrs else None,
        "mean_delay_s": round(float(np.mean(mean_delays)), 4),
        "std_delay_s": round(float(np.std(mean_delays, ddof=1)) if n_ep > 1 else 0.0, 4),
        "veh_weighted_mean_delay_s": round(veh_weighted_delay, 4),
        "median_delay_s": round(float(np.median(mean_delays)), 4),
        "p95_delay_s": round(float(np.mean(p95_delays)), 4),
        "mean_depart_delay_s": round(float(np.mean(depart_delays)), 4),
        "completion_rate": round(float(np.mean(comp_rates)), 4),
        "throughput_veh_per_hr": round(float(np.mean(throughputs)), 2),
        "nonstop_rate": round(float(np.mean(nonstops)), 4),
        "mean_upstream_mod_dist_m": round(float(np.mean(up_mods)), 2),
        "total_curve_auto_brake_steps": int(sum(curve_brakes)),
        "mean_curve_auto_brake_steps": round(float(np.mean(curve_brakes)), 2),
        "max_kinematic_violation": float(max(kin_viols)) if kin_viols else 0.0,
        "any_nan": any_nan,
        "total_teleports": total_teleports,
    }


def _episode_pair_key(ep: Mapping[str, Any]) -> str:
    if "episode_key" in ep and ep["episode_key"] is not None:
        return str(ep["episode_key"])
    scenario = str(ep.get("scenario", ep.get("network_name", ep.get("topology", "unknown"))))
    if "window_index" in ep and ep["window_index"] is not None:
        return f"{scenario}:W{int(ep['window_index'])}"
    return f"{scenario}:seed={int(ep.get('seed', -1))}"


def verify_arm_cohort_parity(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_keys: Sequence[str] | None = None,
) -> tuple[bool, list[str], dict[str, str]]:
    """Verify 100% `cohort_sha256` and episode-key parity across all benchmark arms (I-R1).

    Returns `(is_valid, errors, canonical_sha_by_key)`.
    """
    errors: list[str] = []
    if not arm_episodes:
        return False, ["No arms provided for cohort parity verification."], {}

    arm_names = sorted(arm_episodes.keys())
    canonical_sha: dict[str, str] = {}
    arm_key_sets: dict[str, set[str]] = {}

    for arm in arm_names:
        eps = arm_episodes[arm]
        seen_keys: set[str] = set()
        for ep in eps:
            key = _episode_pair_key(ep)
            if key in seen_keys:
                errors.append(f"Duplicate episode key {key!r} in arm {arm!r}.")
            seen_keys.add(key)

            sha = ep.get("cohort_sha256")
            if not isinstance(sha, str) or len(sha) != 64:
                errors.append(f"Missing or malformed cohort_sha256 in arm {arm!r} for {key!r}: {sha!r}.")
                continue

            if key not in canonical_sha:
                canonical_sha[key] = sha
            elif canonical_sha[key] != sha:
                errors.append(
                    f"Cohort SHA-256 mismatch for {key!r}: arm {arm!r} has {sha[:12]}... "
                    f"vs canonical {canonical_sha[key][:12]}..."
                )
        arm_key_sets[arm] = seen_keys

    ref_arm = arm_names[0]
    ref_keys = arm_key_sets[ref_arm]
    for arm in arm_names[1:]:
        missing = sorted(ref_keys - arm_key_sets[arm])
        extra = sorted(arm_key_sets[arm] - ref_keys)
        if missing:
            errors.append(f"Arm {arm!r} missing episodes present in {ref_arm!r}: {missing[:5]}")
        if extra:
            errors.append(f"Arm {arm!r} has extra episodes absent in {ref_arm!r}: {extra[:5]}")

    if expected_keys is not None:
        exp_set = set(expected_keys)
        for arm in arm_names:
            missing_exp = sorted(exp_set - arm_key_sets[arm])
            extra_exp = sorted(arm_key_sets[arm] - exp_set)
            if missing_exp:
                errors.append(f"Arm {arm!r} missing pre-registered episodes: {missing_exp[:5]}")
            if extra_exp:
                errors.append(f"Arm {arm!r} has unregistered extra episodes: {extra_exp[:5]}")

    return len(errors) == 0, errors, canonical_sha


def assert_arm_cohort_parity(
    arm_episodes: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_keys: Sequence[str] | None = None,
) -> dict[str, str]:
    """Raise `ValueError` immediately on any cohort SHA-256 or seed-set mismatch."""
    ok, errs, sha_map = verify_arm_cohort_parity(arm_episodes, expected_keys=expected_keys)
    if not ok:
        raise ValueError("I-R1 cohort parity check failed:\n  - " + "\n  - ".join(errs))
    return sha_map


__all__ = [
    "aggregate_episode_metrics",
    "assert_arm_cohort_parity",
    "cliffs_delta",
    "compare_reference_against_arms",
    "holm_bonferroni",
    "holm_bonferroni_dict",
    "paired_bootstrap_ci",
    "paired_comparison",
    "paired_wilcoxon",
    "verify_arm_cohort_parity",
]
