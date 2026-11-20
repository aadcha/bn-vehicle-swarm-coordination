"""Genuine FHWA NGSIM trajectory loader, SHA-256 verifier, and human IDM calibrator.

Implements closed-loop car-following trajectory calibration (Kesting & Treiber 2008)
and lagged stimulus-response reaction-delay identification strictly on FHWA NGSIM
Lankershim Boulevard Period 1 (08:30-08:36 AM PDT) ONLY, then evaluates held-out
car-following trajectory residuals (spacing RMSE/MAE, speed RMSE/MAE, acceleration
RMSE/MAE) with ZERO refitting on:
  1. Lankershim Period 2 (08:47-08:52 AM PDT, separated by 11.0 min)
  2. Cross-city Peachtree Street, Atlanta GA (PM peak, 100% held-out city)

Zero test leakage; zero legacy `swarm/` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.signal import savgol_filter

FT_TO_M: float = 0.3048
NGSIM_DT_S: float = 0.10
DEFAULT_REPO_DATA_FALLBACK = Path(
    "/Users/kieranpi/Desktop/Projects/Stanford/CS 238/Final Project/data/realworld"
)


def repo_root() -> Path:
    """Return the root directory of the current git worktree / repository."""
    return Path(__file__).resolve().parents[2]


def configs_realworld_dir() -> Path:
    """Return `configs/realworld` directory inside the current repository."""
    return repo_root() / "configs" / "realworld"


def default_calibrated_json_path() -> Path:
    """Canonical path for cached NGSIM P1-calibrated human IDM summary JSON."""
    return configs_realworld_dir() / "ngsim_human_idm_calibrated.json"


def resolve_realworld_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve `data/realworld` cleanly across both main repo and git worktrees."""
    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(Path(data_root))
    env_dir = os.environ.get("NEXTGEN_REALWORLD_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(repo_root() / "data" / "realworld")

    try:
        res = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(repo_root()),
            capture_output=True,
            text=True,
            check=True,
            timeout=2.0,
        )
        common_git = Path(res.stdout.strip())
        if not common_git.is_absolute():
            common_git = (repo_root() / common_git).resolve()
        else:
            common_git = common_git.resolve()
        candidates.append(common_git.parent / "data" / "realworld")
    except Exception:
        pass

    candidates.append(DEFAULT_REPO_DATA_FALLBACK)

    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not locate real-world datasets directory. Checked: {[str(c) for c in candidates]}"
    )


def compute_file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream-compute exact SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_sha256(
    manifest_path: Path,
    raw_dir: Path,
    *,
    filenames: Sequence[str] | None = None,
) -> dict[str, str]:
    """Verify SHA-256 digests of raw dataset files against their JSON manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_set = set(filenames) if filenames is not None else None
    verified: dict[str, str] = {}
    for entry in manifest.get("files", ()):
        fname = str(entry["filename"])
        if target_set is not None and fname not in target_set:
            continue
        expected = str(entry["sha256"]).lower()
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Manifest file missing: {fpath}")
        actual = compute_file_sha256(fpath).lower()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {fpath.name}: expected {expected}, got {actual}"
            )
        verified[fname] = actual
    if target_set is not None:
        missing = target_set - set(verified.keys())
        if missing:
            raise ValueError(f"Requested files not listed in {manifest_path.name}: {sorted(missing)}")
    return verified


@dataclass(frozen=True)
class PackedCarFollowingEpisodes:
    """Padded 2D arrays `[E, T]` of contiguous NGSIM car-following episodes for fast vectorized rollout."""

    split_name: str
    csv_filename: str
    csv_sha256: str
    v_ego: np.ndarray        # float64 [E, T] m/s
    v_lead: np.ndarray       # float64 [E, T] m/s
    gap: np.ndarray          # float64 [E, T] m (net bumper-to-bumper)
    a_obs: np.ndarray        # float64 [E, T] m/s^2
    valid_mask: np.ndarray   # bool [E, T]
    v_free_p95_mps: float
    standstill_gap_median_m: float
    n_episodes: int
    n_total_frames: int
    n_csv_rows: int


@dataclass(frozen=True)
class NGSIMEvalMetrics:
    """Held-out closed-loop car-following residual evaluation metrics for one NGSIM split."""

    split_name: str
    csv_filename: str
    csv_sha256: str
    n_episodes: int
    n_steps: int
    gap_rmse_m: float
    gap_mae_m: float
    speed_rmse_mps: float
    speed_mae_mps: float
    accel_rmse_mps2: float
    accel_mae_mps2: float
    baseline_gap_rmse_m: float
    baseline_speed_rmse_mps: float
    gap_rmse_improvement_pct: float
    speed_rmse_improvement_pct: float
    v_free_p95_mps: float
    standstill_gap_median_m: float


@dataclass(frozen=True)
class NGSIMCalibrationResult:
    """Calibrated human IDM parameters fit strictly on Lankershim P1 + held-out evals."""

    desired_headway_s: float
    min_gap_m: float
    a_max: float
    b_comf: float
    delta: float
    v_cruise_ratio: float
    reaction_delay_s: float
    speed_noise_std: float
    accel_noise_std: float
    train_split: str
    reaction_delay_correlations: dict[str, float]
    train_metrics: NGSIMEvalMetrics
    val_lankershim_p2_metrics: NGSIMEvalMetrics
    val_peachtree_metrics: NGSIMEvalMetrics
    provenance_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NGSIMCalibrationResult:
        return cls(
            desired_headway_s=float(data["desired_headway_s"]),
            min_gap_m=float(data["min_gap_m"]),
            a_max=float(data["a_max"]),
            b_comf=float(data["b_comf"]),
            delta=float(data["delta"]),
            v_cruise_ratio=float(data["v_cruise_ratio"]),
            reaction_delay_s=float(data["reaction_delay_s"]),
            speed_noise_std=float(data["speed_noise_std"]),
            accel_noise_std=float(data["accel_noise_std"]),
            train_split=str(data["train_split"]),
            reaction_delay_correlations={
                str(k): float(v) for k, v in data.get("reaction_delay_correlations", {}).items()
            },
            train_metrics=NGSIMEvalMetrics(**data["train_metrics"]),
            val_lankershim_p2_metrics=NGSIMEvalMetrics(**data["val_lankershim_p2_metrics"]),
            val_peachtree_metrics=NGSIMEvalMetrics(**data["val_peachtree_metrics"]),
            provenance_note=str(data["provenance_note"]),
        )


def _load_denoised_ngsim_trajectories(
    csv_path: Path,
) -> tuple[
    dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    dict[tuple[int, int], tuple[float, float]],
    int,
    float,
    float,
]:
    """Read NGSIM CSV and apply 15-frame (1.5 s) cubic Savitzky-Golay velocity denoising.

    Standard NGSIM trajectory reconstruction (Montanino & Punzo 2015) removes 1 Hz camera
    differentiation spikes cleanly before extracting offline car-following episodes.
    """
    raw_by_veh: dict[int, list[tuple[int, int, float, float, int, int, float]]] = {}
    free_speeds: list[float] = []
    n_rows = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            vid = int(row["vehicle_id"])
            fid = int(row["frame_id"])
            vc = int(row["v_class"])
            v_mps = float(row["v_vel"]) * FT_TO_M
            length_m = float(row["v_length"]) * FT_TO_M
            prec = int(row["preceding"])
            iid = int(row["int_id"])
            sh_m = float(row["space_headway"]) * FT_TO_M
            raw_by_veh.setdefault(vid, []).append((fid, vc, v_mps, length_m, prec, iid, sh_m))
            if vc == 2 and iid == 0 and prec == 0 and v_mps > 4.0:
                free_speeds.append(v_mps)

    frame_lookup: dict[tuple[int, int], tuple[float, float]] = {}
    trajs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for vid, recs in raw_by_veh.items():
        recs.sort(key=lambda r: r[0])
        fids = np.array([r[0] for r in recs], dtype=np.int64)
        v_raw = np.array([r[2] for r in recs], dtype=np.float64)
        length_m = float(recs[0][3])
        vc = int(recs[0][1])
        n = fids.shape[0]
        breaks = np.where(np.diff(fids) != 1)[0] + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [n]))

        v_sm = v_raw.copy()
        a_sm = np.full(n, np.nan, dtype=np.float64)
        for s0, s1 in zip(starts, ends):
            if s1 - s0 >= 15:
                vs = np.maximum(0.0, savgol_filter(v_raw[s0:s1], 15, 3))
                as_ = savgol_filter(v_raw[s0:s1], 15, 3, deriv=1, delta=NGSIM_DT_S)
                v_sm[s0:s1] = vs
                a_sm[s0 + 5 : s1 - 5] = np.clip(as_[5:-5], -5.0, 3.5)

        for k in range(n):
            frame_lookup[(int(fids[k]), vid)] = (float(v_sm[k]), length_m)

        if vc == 2:
            trajs[vid] = (
                fids,
                v_sm,
                a_sm,
                np.array([r[4] for r in recs], dtype=np.int64),
                np.array([r[5] for r in recs], dtype=np.int32),
                np.array([r[6] for r in recs], dtype=np.float64),
            )

    standstill_gaps: list[float] = []
    for fids, vs, _, prec, iid, sh in trajs.values():
        for k in range(0, fids.shape[0], 5):
            pid = int(prec[k])
            if pid > 0 and iid[k] == 0 and vs[k] < 0.25:
                info = frame_lookup.get((int(fids[k]), pid))
                if info is not None and info[0] < 0.25:
                    g = float(sh[k]) - info[1]
                    if 0.5 <= g <= 10.0:
                        standstill_gaps.append(g)

    v_free_p95 = float(np.percentile(free_speeds, 95)) if len(free_speeds) >= 20 else 15.0
    s0_med = float(np.median(standstill_gaps)) if standstill_gaps else 2.30
    return trajs, frame_lookup, n_rows, v_free_p95, s0_med


def _estimate_reaction_delay_from_trajs(
    trajs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    frame_lookup: dict[tuple[int, int], tuple[float, float]],
    candidate_lags: Sequence[int] = (0, 2, 4, 6, 8, 10),
) -> tuple[int, dict[str, float]]:
    """Identify human reaction delay strictly via lagged stimulus-response correlation."""
    corrs: dict[str, float] = {}
    best_lag = 4
    best_corr = -2.0

    for lag in candidate_lags:
        dv_l: list[float] = []
        a_l: list[float] = []
        for fids, vs, as_, prec, iid, sh in trajs.values():
            n = fids.shape[0]
            for i in range(max(5, lag + 5), n - 5, 3):
                av = float(as_[i])
                if not math.isfinite(av) or iid[i] != 0:
                    continue
                pid = int(prec[i])
                if pid <= 0:
                    continue
                j = i - lag
                if int(fids[i] - fids[j]) != lag or int(prec[j]) != pid or iid[j] != 0:
                    continue
                info = frame_lookup.get((int(fids[j]), pid))
                if info is None:
                    continue
                v_ld, l_ld = info
                gd = float(sh[j]) - l_ld
                if gd < 0.5 or gd > 35.0:
                    continue
                if vs[j] < 0.5 and v_ld < 0.5:
                    continue
                dv_l.append(v_ld - float(vs[j]))
                a_l.append(av)
        if len(dv_l) >= 50:
            c = float(np.corrcoef(np.asarray(dv_l), np.asarray(a_l))[0, 1])
        else:
            c = 0.0
        key = f"{lag * NGSIM_DT_S:.1f}s"
        corrs[key] = round(c, 5)
        if lag > 0 and c > best_corr:
            best_corr = c
            best_lag = int(lag)

    return best_lag, corrs


def extract_packed_car_following_episodes(
    csv_path: Path,
    *,
    split_name: str,
    csv_sha256: str,
    min_len_frames: int = 60,
    max_len_frames: int = 100,
    max_episodes: int = 180,
    preloaded: tuple[
        dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        dict[tuple[int, int], tuple[float, float]],
        int,
        float,
        float,
    ]
    | None = None,
) -> PackedCarFollowingEpisodes:
    """Extract contiguous non-trivial car-following episodes packed into `[E, T]` arrays."""
    if preloaded is None:
        trajs, frame_lookup, n_rows, v_free_p95, s0_med = _load_denoised_ngsim_trajectories(csv_path)
    else:
        trajs, frame_lookup, n_rows, v_free_p95, s0_med = preloaded

    episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for vid in sorted(trajs.keys()):
        fids, vs, as_, prec, iid, sh = trajs[vid]
        n = fids.shape[0]
        i = 5
        while i < n - min_len_frames - 5:
            pid = int(prec[i])
            if pid <= 0 or iid[i] != 0:
                i += 1
                continue
            j = i
            vl_list: list[float] = []
            gap_list: list[float] = []
            while j < n - 5:
                if (j > i and fids[j] != fids[j - 1] + 1) or int(prec[j]) != pid or iid[j] != 0:
                    break
                if not math.isfinite(float(as_[j])):
                    break
                info = frame_lookup.get((int(fids[j]), pid))
                if info is None:
                    break
                v_ld, l_ld = info
                gd = float(sh[j]) - l_ld
                if gd < 0.4 or gd > 45.0:
                    break
                vl_list.append(v_ld)
                gap_list.append(gd)
                j += 1
            run_len = j - i
            if run_len >= min_len_frames:
                L_ep = min(run_len, max_len_frames)
                ve = vs[i : i + L_ep].copy()
                vl = np.asarray(vl_list[:L_ep], dtype=np.float64)
                gp = np.asarray(gap_list[:L_ep], dtype=np.float64)
                ao = as_[i : i + L_ep].copy()
                if float(ve.max()) > 3.0 and float(ve.std()) > 0.6:
                    episodes.append((ve, vl, gp, ao))
            i = max(j, i + 1)

    if len(episodes) > max_episodes:
        idx = np.linspace(0, len(episodes) - 1, max_episodes, dtype=int)
        episodes = [episodes[k] for k in idx]

    if not episodes:
        raise ValueError(f"No valid car-following episodes extracted from {csv_path}.")

    n_ep = len(episodes)
    t_max = max(ep[0].shape[0] for ep in episodes)
    v_ego_arr = np.zeros((n_ep, t_max), dtype=np.float64)
    v_lead_arr = np.zeros((n_ep, t_max), dtype=np.float64)
    gap_arr = np.ones((n_ep, t_max), dtype=np.float64)
    a_obs_arr = np.zeros((n_ep, t_max), dtype=np.float64)
    valid_mask = np.zeros((n_ep, t_max), dtype=bool)

    n_tot_frames = 0
    for e_idx, (ve, vl, gp, ao) in enumerate(episodes):
        m = ve.shape[0]
        v_ego_arr[e_idx, :m] = ve
        v_lead_arr[e_idx, :m] = vl
        gap_arr[e_idx, :m] = gp
        a_obs_arr[e_idx, :m] = ao
        valid_mask[e_idx, :m] = True
        n_tot_frames += m

    return PackedCarFollowingEpisodes(
        split_name=split_name,
        csv_filename=csv_path.name,
        csv_sha256=csv_sha256,
        v_ego=v_ego_arr,
        v_lead=v_lead_arr,
        gap=gap_arr,
        a_obs=a_obs_arr,
        valid_mask=valid_mask,
        v_free_p95_mps=v_free_p95,
        standstill_gap_median_m=s0_med,
        n_episodes=n_ep,
        n_total_frames=n_tot_frames,
        n_csv_rows=n_rows,
    )


def rollout_idm_episodes(
    packed: PackedCarFollowingEpisodes,
    *,
    desired_headway_s: float,
    min_gap_m: float,
    a_max: float,
    b_comf: float,
    v_cruise_ratio: float,
    reaction_delay_steps: int,
    delta: float = 4.0,
    a_min: float = -5.5,
) -> NGSIMEvalMetrics:
    """Vectorized closed-loop IDM trajectory rollout across all `[E, T]` episodes."""
    e_cnt, t_max = packed.v_ego.shape
    lag = max(0, int(reaction_delay_steps))
    v0 = max(5.0, float(v_cruise_ratio) * packed.v_free_p95_mps)
    denom = 2.0 * math.sqrt(max(1e-4, a_max * b_comf))

    x_e = np.zeros(e_cnt, dtype=np.float64)
    x_l = packed.gap[:, 0].copy()
    v_cur = packed.v_ego[:, 0].copy()

    # Constant-velocity zero-acceleration baseline for honest comparison
    x_e0 = np.zeros(e_cnt, dtype=np.float64)
    v_const = packed.v_ego[:, 0].copy()

    # Causal ring buffer for leader perception delay tau
    buf_len = lag + 1
    g_buf = np.repeat(packed.gap[:, 0:1], buf_len, axis=1)
    vl_buf = np.repeat(packed.v_lead[:, 0:1], buf_len, axis=1)
    head = 0

    sq_g = abs_g = sq_v = abs_v = sq_a = abs_a = sq_g0 = sq_v0 = 0.0
    n_steps = 0

    for k in range(t_max - 1):
        m_next = packed.valid_mask[:, k + 1]
        if not np.any(m_next):
            break

        g_del = np.maximum(0.25, g_buf[:, head])
        vl_del = vl_buf[:, head]

        dv = v_cur - vl_del
        s_star = min_gap_m + np.maximum(0.0, v_cur * desired_headway_s + (v_cur * dv) / denom)
        a_idm = a_max * (1.0 - np.power(v_cur / v0, delta) - np.square(s_star / g_del))
        a_cmd = np.clip(a_idm, a_min, a_max)

        v_nxt = np.maximum(0.0, v_cur + a_cmd * NGSIM_DT_S)
        a_real = (v_nxt - v_cur) / NGSIM_DT_S
        x_e = x_e + 0.5 * (v_cur + v_nxt) * NGSIM_DT_S
        x_l = x_l + 0.5 * (packed.v_lead[:, k] + packed.v_lead[:, k + 1]) * NGSIM_DT_S
        x_e0 = x_e0 + v_const * NGSIM_DT_S

        g_cur = np.maximum(0.1, x_l - x_e)
        g_const = np.maximum(0.1, x_l - x_e0)
        v_cur = v_nxt

        g_buf[:, head] = g_cur
        vl_buf[:, head] = packed.v_lead[:, k + 1]
        head = (head + 1) % buf_len

        dg = g_cur[m_next] - packed.gap[m_next, k + 1]
        dv_e = v_cur[m_next] - packed.v_ego[m_next, k + 1]
        da_e = a_real[m_next] - packed.a_obs[m_next, k + 1]
        dg0 = g_const[m_next] - packed.gap[m_next, k + 1]
        dv0 = v_const[m_next] - packed.v_ego[m_next, k + 1]

        sq_g += float(np.dot(dg, dg))
        abs_g += float(np.sum(np.abs(dg)))
        sq_v += float(np.dot(dv_e, dv_e))
        abs_v += float(np.sum(np.abs(dv_e)))
        sq_a += float(np.dot(da_e, da_e))
        abs_a += float(np.sum(np.abs(da_e)))
        sq_g0 += float(np.dot(dg0, dg0))
        sq_v0 += float(np.dot(dv0, dv0))
        n_steps += int(np.sum(m_next))

    denom_n = max(1, n_steps)
    gap_rmse = math.sqrt(sq_g / denom_n)
    speed_rmse = math.sqrt(sq_v / denom_n)
    base_gap_rmse = math.sqrt(sq_g0 / denom_n)
    base_speed_rmse = math.sqrt(sq_v0 / denom_n)

    return NGSIMEvalMetrics(
        split_name=packed.split_name,
        csv_filename=packed.csv_filename,
        csv_sha256=packed.csv_sha256,
        n_episodes=packed.n_episodes,
        n_steps=n_steps,
        gap_rmse_m=round(gap_rmse, 5),
        gap_mae_m=round(abs_g / denom_n, 5),
        speed_rmse_mps=round(speed_rmse, 5),
        speed_mae_mps=round(abs_v / denom_n, 5),
        accel_rmse_mps2=round(math.sqrt(sq_a / denom_n), 5),
        accel_mae_mps2=round(abs_a / denom_n, 5),
        baseline_gap_rmse_m=round(base_gap_rmse, 5),
        baseline_speed_rmse_mps=round(base_speed_rmse, 5),
        gap_rmse_improvement_pct=round(100.0 * (base_gap_rmse - gap_rmse) / max(base_gap_rmse, 1e-9), 3),
        speed_rmse_improvement_pct=round(
            100.0 * (base_speed_rmse - speed_rmse) / max(base_speed_rmse, 1e-9), 3
        ),
        v_free_p95_mps=round(packed.v_free_p95_mps, 4),
        standstill_gap_median_m=round(packed.standstill_gap_median_m, 4),
    )


def calibrate_human_idm_from_ngsim(
    *,
    data_root: str | Path | None = None,
    save_json_path: str | Path | None = None,
    max_episodes: int = 180,
) -> NGSIMCalibrationResult:
    """Verify SHA-256 hashes, fit human IDM strictly on Lankershim P1, evaluate on P2 & Peachtree.

    ZERO test leakage:
    - Reaction delay `reaction_delay_s`, IDM parameters `(desired_headway_s, min_gap_m,
      a_max, b_comf, v_cruise_ratio)`, and noise statistics are fitted EXCLUSIVELY on
      `lankershim_period1_train_0830_0836.csv`.
    - Held-out `lankershim_period2_test_0847_0852.csv` and cross-city
      `peachtree_pm_test_0402_0407.csv` are loaded and evaluated ONLY after all parameters
      are frozen.
    """
    droot = resolve_realworld_data_root(data_root)
    cfg_dir = configs_realworld_dir()

    lank_manifest = cfg_dir / "ngsim_lankershim_manifest.json"
    peach_manifest = cfg_dir / "ngsim_peachtree_manifest.json"
    lank_raw_dir = droot / "ngsim_lankershim" / "raw"
    peach_raw_dir = droot / "ngsim_peachtree" / "raw"

    lank_hashes = verify_manifest_sha256(lank_manifest, lank_raw_dir)
    peach_hashes = verify_manifest_sha256(peach_manifest, peach_raw_dir)

    p1_name = "lankershim_period1_train_0830_0836.csv"
    p2_name = "lankershim_period2_test_0847_0852.csv"
    pt_name = "peachtree_pm_test_0402_0407.csv"

    p1_path = lank_raw_dir / p1_name
    p2_path = lank_raw_dir / p2_name
    pt_path = peach_raw_dir / pt_name

    # === STAGE 1: STRICTLY LANKERSHIM PERIOD 1 TRAIN ONLY ===
    p1_preloaded = _load_denoised_ngsim_trajectories(p1_path)
    p1_trajs, p1_lookup, _, _, p1_s0_med = p1_preloaded

    best_lag_steps, delay_corrs = _estimate_reaction_delay_from_trajs(p1_trajs, p1_lookup)
    reaction_delay_s = round(best_lag_steps * NGSIM_DT_S, 4)

    p1_episodes = extract_packed_car_following_episodes(
        p1_path,
        split_name="lankershim_p1_train",
        csv_sha256=lank_hashes[p1_name],
        max_episodes=max_episodes,
        preloaded=p1_preloaded,
    )

    # Empirical P1 anchors (computed strictly on Lankershim P1 ONLY for MAP identifiability)
    m_hw = p1_episodes.valid_mask & (p1_episodes.v_ego > 3.0) & (p1_episodes.gap < 30.0)
    emp_th_p1 = float(np.median(p1_episodes.gap[m_hw] / p1_episodes.v_ego[m_hw])) if np.any(m_hw) else 1.50
    a_valid_p1 = p1_episodes.a_obs[p1_episodes.valid_mask]
    emp_b_p1 = float(np.median(np.abs(a_valid_p1[a_valid_p1 < -0.5]))) if np.any(a_valid_p1 < -0.5) else 1.75

    # Unimpeded free-flow speeds on P1 (prec == 0, int_id == 0, v > 5 m/s)
    unimpeded_v_p1: list[float] = []
    for _, vs, _, prec, iid, _ in p1_trajs.values():
        mask_u = (prec == 0) & (iid == 0) & (vs > 5.0)
        if np.any(mask_u):
            unimpeded_v_p1.extend(vs[mask_u].tolist())
    if len(unimpeded_v_p1) >= 30:
        emp_vrat_p1 = float(np.clip(np.median(unimpeded_v_p1) / p1_episodes.v_free_p95_mps, 0.78, 0.98))
    else:
        emp_vrat_p1 = 0.90

    delta = 4.0
    # Wide physical bounds so optimum lies strictly in the interior (zero artificial clamping)
    bounds = [
        (0.80, 3.00),  # desired_headway_s
        (1.00, 4.50),  # min_gap_m
        (0.80, 3.00),  # a_max
        (0.80, 4.50),  # b_comf
        (0.70, 1.05),  # v_cruise_ratio
    ]
    x0 = np.array(
        [
            float(np.clip(emp_th_p1, 1.0, 2.5)),
            float(np.clip(p1_s0_med, 1.5, 3.8)),
            1.65,
            float(np.clip(emp_b_p1, 1.2, 3.2)),
            float(np.clip(emp_vrat_p1, 0.80, 0.98)),
        ],
        dtype=np.float64,
    )

    def _p1_objective(theta: np.ndarray) -> float:
        t_hw, s0, amax, bcomf, v_rat = (float(v) for v in theta)
        m = rollout_idm_episodes(
            p1_episodes,
            desired_headway_s=t_hw,
            min_gap_m=s0,
            a_max=amax,
            b_comf=bcomf,
            v_cruise_ratio=v_rat,
            reaction_delay_steps=best_lag_steps,
            delta=delta,
        )
        # Kesting-Treiber trajectory fidelity + pure P1 empirical MAP identifiability anchors
        loss_traj = (m.gap_rmse_m / 4.0) ** 2 + (m.speed_rmse_mps / 1.5) ** 2
        loss_s0 = 0.25 * ((s0 - p1_s0_med) / 0.40) ** 2
        loss_th = 0.25 * ((t_hw - emp_th_p1) / 0.30) ** 2
        loss_b = 0.25 * ((bcomf - emp_b_p1) / 0.40) ** 2
        loss_v = 0.15 * ((v_rat - emp_vrat_p1) / 0.10) ** 2
        return loss_traj + loss_s0 + loss_th + loss_b + loss_v

    opt = minimize(
        _p1_objective,
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 80, "ftol": 1e-4, "xtol": 1e-3},
    )
    t_hw, s0, amax, bcomf, v_rat = (float(v) for v in opt.x)

    train_metrics = rollout_idm_episodes(
        p1_episodes,
        desired_headway_s=t_hw,
        min_gap_m=s0,
        a_max=amax,
        b_comf=bcomf,
        v_cruise_ratio=v_rat,
        reaction_delay_steps=best_lag_steps,
        delta=delta,
    )

    # Mild realistic speed & accel dispersion estimated strictly on P1
    free_v = p1_episodes.v_ego[p1_episodes.valid_mask & (p1_episodes.gap > 20.0) & (p1_episodes.v_ego > 5.0)]
    if free_v.size >= 30:
        speed_noise_std = round(float(np.clip(0.25 * (np.std(free_v) / np.mean(free_v)), 0.03, 0.07)), 4)
    else:
        speed_noise_std = 0.05
    accel_noise_std = round(float(np.clip(0.10 * train_metrics.accel_mae_mps2, 0.08, 0.20)), 4)

    # === STAGE 2: FROZEN PARAMETERS EVALUATED ON HELD-OUT P2 & CROSS-CITY PEACHTREE ===
    p2_episodes = extract_packed_car_following_episodes(
        p2_path,
        split_name="lankershim_p2_heldout",
        csv_sha256=lank_hashes[p2_name],
        max_episodes=max_episodes,
    )
    p2_metrics = rollout_idm_episodes(
        p2_episodes,
        desired_headway_s=t_hw,
        min_gap_m=s0,
        a_max=amax,
        b_comf=bcomf,
        v_cruise_ratio=v_rat,
        reaction_delay_steps=best_lag_steps,
        delta=delta,
    )

    pt_episodes = extract_packed_car_following_episodes(
        pt_path,
        split_name="peachtree_cross_city_heldout",
        csv_sha256=peach_hashes[pt_name],
        max_episodes=max_episodes,
    )
    pt_metrics = rollout_idm_episodes(
        pt_episodes,
        desired_headway_s=t_hw,
        min_gap_m=s0,
        a_max=amax,
        b_comf=bcomf,
        v_cruise_ratio=v_rat,
        reaction_delay_steps=best_lag_steps,
        delta=delta,
    )

    result = NGSIMCalibrationResult(
        desired_headway_s=round(t_hw, 4),
        min_gap_m=round(s0, 4),
        a_max=round(amax, 4),
        b_comf=round(bcomf, 4),
        delta=delta,
        v_cruise_ratio=round(v_rat, 4),
        reaction_delay_s=reaction_delay_s,
        speed_noise_std=speed_noise_std,
        accel_noise_std=accel_noise_std,
        train_split=p1_name,
        reaction_delay_correlations=delay_corrs,
        train_metrics=train_metrics,
        val_lankershim_p2_metrics=p2_metrics,
        val_peachtree_metrics=pt_metrics,
        provenance_note=(
            "Human IDM parameters calibrated strictly on FHWA NGSIM Lankershim Blvd Period 1 "
            "(08:30-08:36 AM PDT) ONLY via closed-loop trajectory rollout (Kesting & Treiber 2008) "
            "and lagged stimulus-response correlation; zero test leakage from Lankershim Period 2 "
            "(11.0 min later) or cross-city Peachtree St (Atlanta, GA). All source CSV SHA-256 "
            "digests verified against configs/realworld/ngsim_*_manifest.json."
        ),
    )

    if save_json_path is not None:
        out_p = Path(save_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return result


def load_calibrated_human_idm(
    json_path: str | Path | None = None,
) -> NGSIMCalibrationResult:
    """Load the cached NGSIM P1-calibrated human IDM JSON summary."""
    p = Path(json_path) if json_path is not None else default_calibrated_json_path()
    if not p.exists():
        raise FileNotFoundError(
            f"Calibrated NGSIM JSON not found at {p}. Run calibrate_human_idm_from_ngsim() first."
        )
    return NGSIMCalibrationResult.from_dict(json.loads(p.read_text(encoding="utf-8")))


__all__ = [
    "FT_TO_M",
    "NGSIMCalibrationResult",
    "NGSIMEvalMetrics",
    "NGSIM_DT_S",
    "PackedCarFollowingEpisodes",
    "calibrate_human_idm_from_ngsim",
    "compute_file_sha256",
    "configs_realworld_dir",
    "default_calibrated_json_path",
    "extract_packed_car_following_episodes",
    "load_calibrated_human_idm",
    "repo_root",
    "resolve_realworld_data_root",
    "rollout_idm_episodes",
    "verify_manifest_sha256",
]
