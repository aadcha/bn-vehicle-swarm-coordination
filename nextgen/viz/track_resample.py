"""Exact-knot C^2 trajectory resampling, vehicle sizing, and package fidelity auditing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from nextgen.viz.city_scene import _hash01, _quintic_smoothstep


def _exact_knot_matches(t_knots: np.ndarray, t_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find indices in `t_eval` landing within 1e-7 s of a simulation knot so positions clamp to 0.0 m error."""
    k_len = int(t_knots.shape[0])
    nearest = np.clip(np.searchsorted(t_knots, t_eval), 0, k_len - 1)
    prev = np.maximum(0, nearest - 1)
    closest = np.where(np.abs(t_eval - t_knots[prev]) < np.abs(t_eval - t_knots[nearest]), prev, nearest)
    exact_hit = np.abs(t_eval - t_knots[closest]) <= 1e-7
    return exact_hit, closest


def _integrate_suspension_tilt(
    accel_lon: np.ndarray,
    accel_lat: np.ndarray,
    dt_sub: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate damped second-order pitch/roll suspension response for visual braking/cornering realism."""
    n = int(accel_lon.shape[0])
    pitch = np.zeros((n,), dtype=np.float64)
    roll = np.zeros((n,), dtype=np.float64)
    if n <= 1:
        return pitch, roll

    k_pitch, k_roll = math.radians(0.32), math.radians(0.46)
    max_pitch, max_roll = math.radians(2.4), math.radians(3.2)
    omega_n, zeta = 9.5, 0.88

    p_val = float(np.clip(-k_pitch * float(accel_lon[0]), -max_pitch, max_pitch))
    r_val = float(np.clip(k_roll * float(accel_lat[0]), -max_roll, max_roll))
    p_vel, r_vel = 0.0, 0.0
    pitch[0], roll[0] = p_val, r_val

    sub_steps = max(1, int(math.ceil(dt_sub / (1.0 / 120.0))))
    h = dt_sub / float(sub_steps)
    for i in range(1, n):
        p_tgt = float(np.clip(-k_pitch * float(accel_lon[i]), -max_pitch, max_pitch))
        r_tgt = float(np.clip(k_roll * float(accel_lat[i]), -max_roll, max_roll))
        for _ in range(sub_steps):
            p_vel += (omega_n * omega_n * (p_tgt - p_val) - 2.0 * zeta * omega_n * p_vel) * h
            r_vel += (omega_n * omega_n * (r_tgt - r_val) - 2.0 * zeta * omega_n * r_vel) * h
            p_val += p_vel * h
            r_val += r_vel * h
        pitch[i] = float(np.clip(p_val, -max_pitch, max_pitch))
        roll[i] = float(np.clip(r_val, -max_roll, max_roll))
    return pitch, roll


def _resolve_nextgen_vehicle_spec(
    veh_entry: Mapping[str, Any],
    *,
    is_av: bool = True,
) -> dict[str, Any]:
    """Map simulated vehicle collider `(L, W)` 1:1 onto a deterministic 3D mesh archetype."""
    vid = str(veh_entry["id"])
    vtype = str(veh_entry.get("vtype", "passenger"))
    length_m = float(veh_entry.get("L", 4.5))
    width_m = float(veh_entry.get("W", 1.85))
    seed_h = _hash01(f"veh_arch:{vid}")
    if length_m >= 9.0:
        archetype, height_m, wheel_r = "transit_bus", 3.12, 0.48
    elif length_m >= 5.5:
        archetype, height_m, wheel_r = "delivery_van", 2.48, 0.38
    elif seed_h < 0.32:
        archetype, height_m, wheel_r = "suv", 1.62, 0.355
    elif seed_h < 0.48:
        archetype, height_m, wheel_r = "compact_ev", 1.44, 0.330
    else:
        archetype, height_m, wheel_r = "sedan", 1.45, 0.340

    wheel_r = min(wheel_r, 0.16 * length_m)
    wheelbase_m = min(length_m * 0.611, max(0.8, length_m - 2.25 * wheel_r))
    return {
        "id": vid,
        "vtype": vtype,
        "vehicle_class": archetype,
        "length_m": round(length_m, 8),
        "width_m": round(width_m, 8),
        "height_m": round(height_m, 8),
        "wheelbase_m": round(wheelbase_m, 8),
        "wheel_radius_m": round(wheel_r, 8),
        "is_av": bool(is_av),
        "is_emergency": False,
        "paint_seed": round(_hash01(f"paint:{vid}"), 6),
    }


def _turn_str_to_int(val: Any) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).upper()
    if s == "L":
        return 1
    if s == "R":
        return -1
    return 0


def resample_vehicle_track_c2(
    raw_samples: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    veh_spec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resample one contiguous vehicle track onto `eval_times` with exact 0.0 m knot pass-through."""
    k_len = len(raw_samples)
    if k_len == 0 or eval_times.size == 0:
        return []

    t_knots = np.array([float(s["t"]) for s in raw_samples], dtype=np.float64)
    x_knots = np.array([float(s["x"]) for s in raw_samples], dtype=np.float64)
    y_knots = np.array([float(s["y"]) for s in raw_samples], dtype=np.float64)
    z_knots = np.zeros((k_len,), dtype=np.float64)
    yaw_raw = np.array([float(s["yaw"]) for s in raw_samples], dtype=np.float64)
    v_knots = np.array([max(0.0, float(s.get("v", 0.0))) for s in raw_samples], dtype=np.float64)
    a_knots = np.array([float(s.get("a", 0.0)) for s in raw_samples], dtype=np.float64)
    turn_knots = np.array([_turn_str_to_int(s.get("turn", "NONE")) for s in raw_samples], dtype=np.int64)

    valid_mask = (eval_times >= float(t_knots[0]) - 1e-7) & (eval_times <= float(t_knots[-1]) + 1e-7)
    sub_idx = np.nonzero(valid_mask)[0]
    if sub_idx.size == 0:
        return []

    t_eval = np.clip(eval_times[sub_idx], float(t_knots[0]), float(t_knots[-1]))
    wheelbase_m = float(veh_spec["wheelbase_m"])
    wheel_radius_m = max(0.12, float(veh_spec["wheel_radius_m"]))

    if k_len == 1:
        brake0 = 1.0 if (a_knots[0] < -0.85 or v_knots[0] < 0.20) else 0.0
        return [
            {
                "frame_idx": int(f_i),
                "t": round(float(t_val), 6),
                "x": round(float(x_knots[0]), 8),
                "y": round(float(y_knots[0]), 8),
                "z": 0.0,
                "yaw": round(float(yaw_raw[0]), 6),
                "pitch": 0.0,
                "roll": 0.0,
                "speed_mps": round(float(v_knots[0]), 5),
                "accel_mps2": round(float(a_knots[0]), 5),
                "lat_accel_mps2": 0.0,
                "steer_angle_rad": 0.0,
                "wheel_spin_rad": 0.0,
                "brake_light": brake0,
                "turn_signal": int(turn_knots[0]),
            }
            for f_i, t_val in zip(sub_idx.tolist(), t_eval.tolist(), strict=True)
        ]

    yaw_unwrapped = np.unwrap(yaw_raw)
    pos_knots = np.column_stack([x_knots, y_knots, z_knots])
    cs_pos = CubicSpline(t_knots, pos_knots, axis=0, bc_type="natural")
    cs_yaw = CubicSpline(t_knots, yaw_unwrapped, bc_type="natural")

    pos_eval = cs_pos(t_eval)
    vel_eval = cs_pos(t_eval, 1)
    acc_eval = cs_pos(t_eval, 2)

    exact_hit, closest_k = _exact_knot_matches(t_knots, t_eval)
    if np.any(exact_hit):
        pos_eval[exact_hit] = pos_knots[closest_k[exact_hit]]

    # Blend spline yaw with velocity tangent once moving so wheels track the arc smoothly without low-speed jitter
    yaw_spline = cs_yaw(t_eval)
    vx, vy = vel_eval[:, 0], vel_eval[:, 1]
    planar_speed = np.hypot(vx, vy)
    motion_blend = _quintic_smoothstep((planar_speed - 0.45) / 1.10)
    ux = (1.0 - motion_blend) * np.cos(yaw_spline) + motion_blend * (vx / np.maximum(planar_speed, 1e-6))
    uy = (1.0 - motion_blend) * np.sin(yaw_spline) + motion_blend * (vy / np.maximum(planar_speed, 1e-6))
    yaw_blended = np.unwrap(np.arctan2(uy, ux))
    branch_shift = round((float(yaw_unwrapped[0]) - float(yaw_blended[0])) / (2.0 * math.pi)) * (2.0 * math.pi)
    yaw_eval = yaw_blended + branch_shift

    if t_eval.size >= 3:
        dt_sub = float(np.median(np.diff(t_eval)))
        yaw_rate = np.gradient(yaw_eval, t_eval)
    else:
        dt_sub = 1.0 / 24.0
        yaw_rate = cs_yaw(t_eval, 1)

    cos_psi, sin_psi = np.cos(yaw_eval), np.sin(yaw_eval)
    speed_eval = np.maximum(0.0, vx * cos_psi + vy * sin_psi)
    accel_lon = np.clip(acc_eval[:, 0] * cos_psi + acc_eval[:, 1] * sin_psi, -8.5, 5.5)
    accel_lat = np.clip(-acc_eval[:, 0] * sin_psi + acc_eval[:, 1] * cos_psi, -7.5, 7.5)

    steer_fade = _quintic_smoothstep((speed_eval - 0.18) / 0.65)
    eff_kappa = (yaw_rate / np.sqrt(speed_eval * speed_eval + 0.55 * 0.55)) * steer_fade
    steer_eval = np.clip(np.arctan(wheelbase_m * eff_kappa), -0.60, 0.60)

    wheel_spin = np.zeros_like(speed_eval)
    if speed_eval.size >= 2:
        dt_steps = np.diff(t_eval)
        wheel_spin[1:] = np.cumsum((0.5 * (speed_eval[:-1] + speed_eval[1:]) * dt_steps) / wheel_radius_m)

    pitch_eval, roll_eval = _integrate_suspension_tilt(accel_lon, accel_lat, dt_sub=max(1e-3, dt_sub))

    # Threshold at -0.85 m/s^2 so gentle coasting doesn't light up brake lamps constantly
    knot_lookup_idx = np.clip(np.searchsorted(t_knots, t_eval, side="right") - 1, 0, k_len - 1)
    a_interp = np.interp(t_eval, t_knots, a_knots)
    kin_brake = _quintic_smoothstep((-np.minimum(accel_lon, a_interp) - 0.85) / 0.75)
    stopped_hold = _quintic_smoothstep((0.25 - speed_eval) / 0.20)
    brake_eval = np.clip(np.maximum(kin_brake, stopped_hold), 0.0, 1.0)

    turn_eval = turn_knots[knot_lookup_idx].copy()
    for idx_i in range(turn_eval.size):
        if turn_eval[idx_i] == 0 and abs(float(steer_eval[idx_i])) >= 0.13 and float(speed_eval[idx_i]) > 0.8:
            turn_eval[idx_i] = 1 if float(steer_eval[idx_i]) > 0.0 else -1

    return [
        {
            "frame_idx": int(f_idx),
            "t": round(float(t_eval[j]), 6),
            "x": round(float(pos_eval[j, 0]), 8),
            "y": round(float(pos_eval[j, 1]), 8),
            "z": round(float(pos_eval[j, 2]), 8),
            "yaw": round(float(yaw_eval[j]), 6),
            "pitch": round(float(pitch_eval[j]), 6),
            "roll": round(float(roll_eval[j]), 6),
            "speed_mps": round(float(speed_eval[j]), 5),
            "accel_mps2": round(float(accel_lon[j]), 5),
            "lat_accel_mps2": round(float(accel_lat[j]), 5),
            "steer_angle_rad": round(float(steer_eval[j]), 6),
            "wheel_spin_rad": round(float(wheel_spin[j]), 5),
            "brake_light": round(float(brake_eval[j]), 4),
            "turn_signal": int(turn_eval[j]),
        }
        for j, f_idx in enumerate(sub_idx.tolist())
    ]


def resample_pedestrian_track_c2(
    raw_samples: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    ped_id: str,
) -> list[dict[str, Any]]:
    """Resample one pedestrian track onto `eval_times` with exact 0.0 m knot pass-through."""
    k_len = len(raw_samples)
    if k_len == 0 or eval_times.size == 0:
        return []

    t_knots = np.array([float(s["t"]) for s in raw_samples], dtype=np.float64)
    x_knots = np.array([float(s["x"]) for s in raw_samples], dtype=np.float64)
    y_knots = np.array([float(s["y"]) for s in raw_samples], dtype=np.float64)
    yaw_knots = np.unwrap(np.array([float(s.get("yaw", 0.0)) for s in raw_samples], dtype=np.float64))
    v_knots = np.array([max(0.0, float(s.get("v", 0.0))) for s in raw_samples], dtype=np.float64)

    valid_mask = (eval_times >= float(t_knots[0]) - 1e-7) & (eval_times <= float(t_knots[-1]) + 1e-7)
    sub_idx = np.nonzero(valid_mask)[0]
    if sub_idx.size == 0:
        return []

    t_eval = np.clip(eval_times[sub_idx], float(t_knots[0]), float(t_knots[-1]))
    phase0 = 2.0 * math.pi * _hash01(f"ped_phase:{ped_id}")

    if k_len == 1:
        return [
            {
                "frame_idx": int(f_i),
                "t": round(float(t_val), 6),
                "x": round(float(x_knots[0]), 8),
                "y": round(float(y_knots[0]), 8),
                "z": 0.0,
                "yaw": round(float(yaw_knots[0]), 6),
                "speed_mps": round(float(v_knots[0]), 5),
                "stride_phase_rad": round(phase0, 5),
            }
            for f_i, t_val in zip(sub_idx.tolist(), t_eval.tolist(), strict=True)
        ]

    # Piecewise-linear avoids cubic spline overshoot when pedestrians step off the curb from v=0
    x_eval = np.interp(t_eval, t_knots, x_knots)
    y_eval = np.interp(t_eval, t_knots, y_knots)
    yaw_eval = np.interp(t_eval, t_knots, yaw_knots)
    v_eval = np.interp(t_eval, t_knots, v_knots)

    exact_hit, closest_k = _exact_knot_matches(t_knots, t_eval)
    if np.any(exact_hit):
        x_eval[exact_hit] = x_knots[closest_k[exact_hit]]
        y_eval[exact_hit] = y_knots[closest_k[exact_hit]]

    # Walking stride phase (~1.35 m per full stride cycle)
    stride_phase = np.full_like(v_eval, phase0)
    if v_eval.size >= 2:
        dist_steps = 0.5 * (v_eval[:-1] + v_eval[1:]) * np.diff(t_eval)
        stride_phase[1:] = phase0 + np.cumsum(dist_steps * (2.0 * math.pi / 1.35))

    return [
        {
            "frame_idx": int(f_idx),
            "t": round(float(t_eval[j]), 6),
            "x": round(float(x_eval[j]), 8),
            "y": round(float(y_eval[j]), 8),
            "z": 0.02,
            "yaw": round(float(yaw_eval[j]), 6),
            "speed_mps": round(float(v_eval[j]), 5),
            "stride_phase_rad": round(float(stride_phase[j]), 5),
        }
        for j, f_idx in enumerate(sub_idx.tolist())
    ]


def verify_nextgen_package_fidelity(
    trace_dict: Mapping[str, Any],
    package: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.0 m knot pass-through and 1:1 collider dimensions between raw trace & Blender package."""
    frames = list(trace_dict.get("frames") or ())
    t_lo = float(package["t_start_s"]) - 1e-7
    t_hi = float(package["t_end_s"]) + 1e-7

    pkg_vehs: dict[str, Mapping[str, Any]] = {str(v["id"]): v for v in (package.get("vehicles") or ())}
    pkg_kf_by_vid = {
        vid: [(float(kf["t"]), float(kf["x"]), float(kf["y"])) for kf in (v.get("frames") or ())]
        for vid, v in pkg_vehs.items()
    }
    pkg_peds: dict[str, Mapping[str, Any]] = {str(p["id"]): p for p in (package.get("pedestrians") or ())}
    pkg_ped_kf_by_pid = {
        pid: [(float(kf["t"]), float(kf["x"]), float(kf["y"])) for kf in (p.get("frames") or ())]
        for pid, p in pkg_peds.items()
    }

    max_pos_err = 0.0
    max_dim_err = 0.0
    max_ped_pos_err = 0.0
    eval_veh_knots = 0
    eval_ped_knots = 0
    seen_dims: set[str] = set()

    for fr in frames:
        ft = float(fr["t"])
        if ft < t_lo or ft > t_hi:
            continue
        for v in fr.get("vehicles") or ():
            vid = str(v["id"])
            pv = pkg_vehs.get(vid)
            if pv is None:
                continue
            if vid not in seen_dims:
                seen_dims.add(vid)
                max_dim_err = max(
                    max_dim_err,
                    abs(float(pv["length_m"]) - float(v["L"])),
                    abs(float(pv["width_m"]) - float(v["W"])),
                )
            for kt, kx, ky in pkg_kf_by_vid[vid]:
                if abs(kt - ft) <= 1e-5:
                    max_pos_err = max(max_pos_err, math.hypot(kx - float(v["x"]), ky - float(v["y"])))
                    eval_veh_knots += 1
                    break

        for p in fr.get("pedestrians") or ():
            pid = str(p["id"])
            if pid not in pkg_ped_kf_by_pid:
                continue
            for kt, kx, ky in pkg_ped_kf_by_pid[pid]:
                if abs(kt - ft) <= 1e-5:
                    max_ped_pos_err = max(max_ped_pos_err, math.hypot(kx - float(p["x"]), ky - float(p["y"])))
                    eval_ped_knots += 1
                    break

    return {
        "max_pos_err_m": round(max_pos_err, 10),
        "max_ped_pos_err_m": round(max_ped_pos_err, 10),
        "max_dim_err_m": round(max_dim_err, 10),
        "evaluated_vehicle_knots": eval_veh_knots,
        "evaluated_pedestrian_knots": eval_ped_knots,
        "verified_vehicles": len(pkg_vehs),
        "verified_pedestrians": len(pkg_peds),
    }


__all__ = [
    "_resolve_nextgen_vehicle_spec",
    "resample_pedestrian_track_c2",
    "resample_vehicle_track_c2",
    "verify_nextgen_package_fidelity",
]
