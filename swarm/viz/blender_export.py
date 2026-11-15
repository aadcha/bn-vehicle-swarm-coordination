"""Sub-tick C^2-continuous 60 fps trajectory resampler and signal-free 3D city exporter for Blender Cycles.

Strictly consumes real closed-loop simulation traces (:class:`~swarm.viz.trace_recorder.EpisodeTraceRecorder`
JSON payloads) and real SUMO ``.net.xml`` / OSM ``.poly.xml`` geometry—never scripting, faking, or
inventing vehicle or pedestrian trajectories.

Exports:
1. 60 fps ``C^2``-continuous cubic-spline vehicle tracks with 1:1 physics collider dimensions
   (``length_m``, ``width_m``, ``wheelbase_m``), Ackermann front-wheel ``steer_angle_rad``, cumulative
   arc-length ``wheel_spin_rad``, critically damped suspension ``pitch`` and ``roll``, ``brake_light``,
   ``turn_signal``, ``vtype``, ``is_av``, and ``is_emergency``.
2. 60 fps ``C^2``-continuous pedestrian tracks with walking ``stride_phase_rad`` and jaywalk flags.
3. Optional 60 fps 3D cubic Bezier curves for calibrated Neural DBN directed causal edges.
4. High-detail urban streetscape geometry (drivable lanes, internal junction wear splines, sidewalks,
   raised curbs, zebra crosswalks, clearance-verified street trees & streetlamps, and extruded OSM 3D
   buildings), automatically omitting all traffic signal poles/gantries and painted stop bars in
   signal-free ``unregulated`` scenarios.
5. Automated weaving-activity junction scoring & unobstructed camera sightline anchors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Final, Literal
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline
import sumolib

from ..logging_utils import (
    ConfigValidationError,
    NumericalInvariantError,
    TopologyIntegrityError,
    require_finite,
)
from .scene_builder import (
    _clean_polygon_ring,
    _offset_polyline,
    _polyline_heading_end,
    _polyline_heading_start,
    _signed_polygon_area,
    export_scene_3d_from_files,
    triangulate_polygon_2d,
)
from .trace_recorder import load_trace_json

BLENDER_EXPORT_SCHEMA_VERSION: Final[int] = 1

VehicleClassArchetype = Literal[
    "compact_ev",
    "sedan",
    "suv",
    "delivery_van",
    "transit_bus",
    "emergency",
]

CameraPresetName = Literal[
    "intersection_weave_corner",
    "intersection_overhead_angle",
    "street_chase_weave",
    "city_hero_orbit",
]

VALID_CAMERA_PRESETS: Final[tuple[CameraPresetName, ...]] = (
    "intersection_weave_corner",
    "intersection_overhead_angle",
    "street_chase_weave",
    "city_hero_orbit",
)

# Canonical empirical lookup grounded in docs/EMPIRICAL_GROUNDING.md (EPA/FHWA/NGSIM)
_EMPIRICAL_VTYPE_TABLE: Final[dict[str, dict[str, Any]]] = {
    "av_compact_ev": {
        "vehicle_class": "compact_ev",
        "wheelbase_ratio": 2.77 / 4.26,
        "wheel_radius_m": 0.325,
        "height_m": 1.44,
        "is_av": True,
        "is_emergency": False,
    },
    "av_sedan": {
        "vehicle_class": "sedan",
        "wheelbase_ratio": 2.87 / 4.72,
        "wheel_radius_m": 0.340,
        "height_m": 1.45,
        "is_av": True,
        "is_emergency": False,
    },
    "av_suv": {
        "vehicle_class": "suv",
        "wheelbase_ratio": 2.89 / 4.75,
        "wheel_radius_m": 0.370,
        "height_m": 1.69,
        "is_av": True,
        "is_emergency": False,
    },
    "av_delivery_van": {
        "vehicle_class": "delivery_van",
        "wheelbase_ratio": 3.66 / 6.30,
        "wheel_radius_m": 0.385,
        "height_m": 2.52,
        "is_av": True,
        "is_emergency": False,
    },
    "av_transit_bus": {
        "vehicle_class": "transit_bus",
        "wheelbase_ratio": 7.21 / 12.20,
        "wheel_radius_m": 0.490,
        "height_m": 3.16,
        "is_av": True,
        "is_emergency": False,
    },
    "av_emergency": {
        "vehicle_class": "emergency",
        "wheelbase_ratio": 4.01 / 6.70,
        "wheel_radius_m": 0.395,
        "height_m": 2.48,
        "is_av": True,
        "is_emergency": True,
    },
    "human_cautious": {
        "vehicle_class": "suv",
        "wheelbase_ratio": 2.82 / 4.70,
        "wheel_radius_m": 0.355,
        "height_m": 1.62,
        "is_av": False,
        "is_emergency": False,
    },
    "human_nominal": {
        "vehicle_class": "sedan",
        "wheelbase_ratio": 2.84 / 4.65,
        "wheel_radius_m": 0.340,
        "height_m": 1.46,
        "is_av": False,
        "is_emergency": False,
    },
    "human_aggressive": {
        "vehicle_class": "sedan",
        "wheelbase_ratio": 2.87 / 4.72,
        "wheel_radius_m": 0.345,
        "height_m": 1.43,
        "is_av": False,
        "is_emergency": False,
    },
    "passenger_urban": {
        "vehicle_class": "sedan",
        "wheelbase_ratio": 2.75 / 4.50,
        "wheel_radius_m": 0.335,
        "height_m": 1.45,
        "is_av": True,
        "is_emergency": False,
    },
    "passenger_cautious": {
        "vehicle_class": "suv",
        "wheelbase_ratio": 2.82 / 4.70,
        "wheel_radius_m": 0.360,
        "height_m": 1.65,
        "is_av": True,
        "is_emergency": False,
    },
    "delivery_van": {
        "vehicle_class": "delivery_van",
        "wheelbase_ratio": 3.66 / 6.20,
        "wheel_radius_m": 0.385,
        "height_m": 2.50,
        "is_av": True,
        "is_emergency": False,
    },
}

_ARCHETYPE_DEFAULTS: Final[dict[VehicleClassArchetype, dict[str, float]]] = {
    "compact_ev": {"wheelbase_ratio": 0.635, "wheel_radius_m": 0.325, "height_m": 1.44},
    "sedan": {"wheelbase_ratio": 0.608, "wheel_radius_m": 0.340, "height_m": 1.45},
    "suv": {"wheelbase_ratio": 0.605, "wheel_radius_m": 0.370, "height_m": 1.69},
    "delivery_van": {"wheelbase_ratio": 0.585, "wheel_radius_m": 0.385, "height_m": 2.52},
    "transit_bus": {"wheelbase_ratio": 0.590, "wheel_radius_m": 0.490, "height_m": 3.16},
    "emergency": {"wheelbase_ratio": 0.598, "wheel_radius_m": 0.395, "height_m": 2.48},
}


def _stable_hash_float(seed_key: str) -> float:
    """Return deterministic float in ``[0, 1)`` from ``seed_key``."""
    digest = hashlib.blake2b(seed_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _quintic_smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    """C^2-continuous quintic smoothstep ``6 t^5 - 15 t^4 + 10 t^3`` on ``[0, 1]``."""
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _wrap_angle_rad(angle: float) -> float:
    """Wrap radian angle into ``[-pi, pi)``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _point_to_segment_dist_sq(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    """Return squared 2D Euclidean distance from ``(px, py)`` to segment ``(a, b)``."""
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-9:
        return wx * wx + wy * wy
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return dx * dx + dy * dy


def _segments_intersect_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    """Return ``True`` if 2D line segments ``AB`` and ``CD`` intersect."""

    def _ccw(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    d1 = _ccw(ax, ay, bx, by, cx, cy)
    d2 = _ccw(ax, ay, bx, by, dx, dy)
    d3 = _ccw(cx, cy, dx, dy, ax, ay)
    d4 = _ccw(cx, cy, dx, dy, bx, by)
    return ((d1 > 0.0 and d2 < 0.0) or (d1 < 0.0 and d2 > 0.0)) and (
        (d3 > 0.0 and d4 < 0.0) or (d3 < 0.0 and d4 > 0.0)
    )


def _point_in_polygon_2d(px: float, py: float, ring: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon check for 2D footprint clearance."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _sightline_clear_of_buildings(
    cam_xy: tuple[float, float],
    target_xy: tuple[float, float],
    buildings: Sequence[Mapping[str, Any]],
) -> bool:
    """Verify 2D camera sightline to intersection center is not occluded by any building footprint."""
    cx, cy = cam_xy
    tx, ty = target_xy
    min_rx, max_rx = min(cx, tx) - 1.5, max(cx, tx) + 1.5
    min_ry, max_ry = min(cy, ty) - 1.5, max(cy, ty) + 1.5

    for bldg in buildings:
        fp = bldg.get("footprint") or ()
        if len(fp) < 3:
            continue
        bxs = [float(p[0]) for p in fp]
        bys = [float(p[1]) for p in fp]
        if max(bxs) < min_rx or min(bxs) > max_rx or max(bys) < min_ry or min(bys) > max_ry:
            continue
        if _point_in_polygon_2d(cx, cy, fp):
            return False
        m = len(fp)
        for i in range(m):
            x0, y0 = float(fp[i][0]), float(fp[i][1])
            x1, y1 = float(fp[(i + 1) % m][0]), float(fp[(i + 1) % m][1])
            if _segments_intersect_2d(cx, cy, tx, ty, x0, y0, x1, y1):
                return False
    return True


@dataclass(frozen=True)
class BlenderExportConfig:
    """Configuration for sub-tick 60 fps trajectory resampling and urban scene extraction."""

    target_fps: int = 60
    t_start_s: float | None = None
    t_end_s: float | None = None
    clip_duration_s: float | None = 10.0
    include_dbn_arcs: bool = False
    min_dbn_omega: float = 0.20
    max_dbn_arcs_per_frame: int = 36
    force_unregulated: bool | None = None
    grip_mu: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.target_fps, bool) or not isinstance(self.target_fps, int) or self.target_fps < 10:
            raise ConfigValidationError(
                f"BlenderExportConfig.target_fps must be an int >= 10, got {self.target_fps!r}."
            )
        if self.t_start_s is not None:
            require_finite(self.t_start_s, "BlenderExportConfig.t_start_s")
        if self.t_end_s is not None:
            require_finite(self.t_end_s, "BlenderExportConfig.t_end_s")
        if self.t_start_s is not None and self.t_end_s is not None and self.t_end_s <= self.t_start_s:
            raise ConfigValidationError(
                f"Require t_start_s < t_end_s, got ({self.t_start_s}, {self.t_end_s})."
            )
        if self.clip_duration_s is not None:
            require_finite(self.clip_duration_s, "BlenderExportConfig.clip_duration_s")
            if self.clip_duration_s <= 0.0:
                raise ConfigValidationError(
                    f"BlenderExportConfig.clip_duration_s must be > 0, got {self.clip_duration_s}."
                )
        require_finite(self.min_dbn_omega, "BlenderExportConfig.min_dbn_omega")
        if self.grip_mu is not None:
            require_finite(self.grip_mu, "BlenderExportConfig.grip_mu")
            if self.grip_mu <= 0.0 or self.grip_mu > 1.5:
                raise ConfigValidationError(f"grip_mu must lie in (0, 1.5], got {self.grip_mu}.")


def _infer_vehicle_archetype(
    vtype: str,
    length_m: float,
    width_m: float,
    is_emergency: bool,
) -> VehicleClassArchetype:
    """Classify a vehicle's 3D body archetype while keeping its exact ``(length_m, width_m)`` collider."""
    vt_low = vtype.lower()
    if is_emergency or any(tok in vt_low for tok in ("emerg", "ambulance", "police", "fire", "patrol")):
        return "emergency"
    if any(tok in vt_low for tok in ("bus", "transit", "coach")) or length_m >= 9.2:
        return "transit_bus"
    if any(tok in vt_low for tok in ("van", "delivery", "sprinter", "truck", "freight")) or 5.7 <= length_m < 9.2:
        return "delivery_van"
    if any(tok in vt_low for tok in ("suv", "crossover")) or (length_m >= 4.68 and width_m >= 1.90):
        return "suv"
    if any(tok in vt_low for tok in ("compact", "ev", "hatch")) or length_m <= 4.38:
        return "compact_ev"
    return "sedan"


def resolve_vehicle_physical_spec(
    veh_entry: Mapping[str, Any],
    scenario_vtypes: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve 1:1 physical dimensions, wheelbase, wheel radius, and AV/emergency flags for one vehicle."""
    vid = str(veh_entry.get("id", ""))
    if not vid:
        raise ConfigValidationError("Vehicle entry in trace frame is missing 'id'.")
    vtype = str(veh_entry.get("vtype", "passenger_urban") or "passenger_urban")
    vt_low = vtype.lower()

    scen_spec = scenario_vtypes.get(vtype, {}) if scenario_vtypes else {}
    emp_spec = _EMPIRICAL_VTYPE_TABLE.get(vtype, {})

    raw_len = veh_entry.get("L", veh_entry.get("length_m", scen_spec.get("length_m", 4.5)))
    raw_wid = veh_entry.get("W", veh_entry.get("width_m", scen_spec.get("width_m", 1.85)))
    length_m = float(raw_len)
    width_m = float(raw_wid)
    require_finite(length_m, f"vehicle[{vid}].length_m")
    require_finite(width_m, f"vehicle[{vid}].width_m")
    if length_m <= 0.5 or width_m <= 0.4:
        raise ConfigValidationError(
            f"Invalid collider dimensions on vehicle {vid!r}: L={length_m}, W={width_m}.",
            context={"veh_id": vid, "length_m": length_m, "width_m": width_m},
        )

    # Emergency flag
    if "is_emergency" in veh_entry:
        is_emergency = bool(veh_entry["is_emergency"])
    elif "is_emerg" in veh_entry:
        is_emergency = bool(veh_entry["is_emerg"])
    elif "emerg" in veh_entry:
        is_emergency = bool(veh_entry["emerg"])
    elif "is_emergency" in scen_spec:
        is_emergency = bool(scen_spec["is_emergency"])
    elif "is_emergency" in emp_spec:
        is_emergency = bool(emp_spec["is_emergency"])
    else:
        is_emergency = any(tok in vt_low for tok in ("emerg", "ambulance", "police", "fire"))

    # Autonomous / V2X flag
    if "is_av" in veh_entry:
        is_av = bool(veh_entry["is_av"])
    elif "av" in veh_entry:
        is_av = bool(veh_entry["av"])
    elif "is_v2x_av" in veh_entry:
        is_av = bool(veh_entry["is_v2x_av"])
    elif "is_autonomous" in veh_entry:
        is_av = bool(veh_entry["is_autonomous"])
    elif "is_autonomous" in scen_spec:
        is_av = bool(scen_spec["is_autonomous"])
    elif "is_av" in scen_spec:
        is_av = bool(scen_spec["is_av"])
    elif "is_av" in emp_spec:
        is_av = bool(emp_spec["is_av"])
    else:
        is_av = "human" not in vt_low

    archetype: VehicleClassArchetype = emp_spec.get("vehicle_class") or _infer_vehicle_archetype(
        vtype=vtype,
        length_m=length_m,
        width_m=width_m,
        is_emergency=is_emergency,
    )
    arch_defaults = _ARCHETYPE_DEFAULTS[archetype]

    # Wheelbase (strictly bounded inside collider length so wheels never protrude past bumpers)
    raw_wb = veh_entry.get(
        "wheelbase_m",
        veh_entry.get("wb", scen_spec.get("wheelbase_m")),
    )
    if raw_wb is not None:
        wheelbase_m = float(raw_wb)
    else:
        wb_ratio = float(emp_spec.get("wheelbase_ratio", arch_defaults["wheelbase_ratio"]))
        wheelbase_m = length_m * wb_ratio
    require_finite(wheelbase_m, f"vehicle[{vid}].wheelbase_m")

    wheel_radius_m = float(emp_spec.get("wheel_radius_m", arch_defaults["wheel_radius_m"]))
    # Scale wheel radius gently if collider length is unusually compact, ensuring zero bumper overhang
    wheel_radius_m = min(wheel_radius_m, 0.16 * length_m)
    max_legal_wb = max(0.8, length_m - 2.25 * wheel_radius_m)
    wheelbase_m = max(0.75, min(wheelbase_m, max_legal_wb))

    height_m = float(emp_spec.get("height_m", arch_defaults["height_m"]))

    return {
        "id": vid,
        "vtype": vtype,
        "vehicle_class": archetype,
        "length_m": round(length_m, 4),
        "width_m": round(width_m, 4),
        "height_m": round(height_m, 4),
        "wheelbase_m": round(wheelbase_m, 4),
        "wheel_radius_m": round(wheel_radius_m, 4),
        "is_av": is_av,
        "is_emergency": is_emergency,
        "paint_seed": round(_stable_hash_float(f"paint:{vid}"), 6),
    }


def _integrate_suspension_tilt(
    accel_lon: np.ndarray,
    accel_lat: np.ndarray,
    dt_sub: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate critically damped 2nd-order body-transfer suspension ODE for pitch and roll.

    Right-hand coordinate convention (``+X`` forward, ``+Y`` left, ``+Z`` up):
    - Braking (``accel_lon < 0``) produces ``pitch > 0`` (front nose dives downward).
    - Left turn (``accel_lat > 0``) produces ``roll > 0`` (body leans outward to the right).
    """
    n = int(accel_lon.shape[0])
    pitch = np.zeros((n,), dtype=np.float64)
    roll = np.zeros((n,), dtype=np.float64)
    if n <= 1:
        return pitch, roll

    # Realistic automotive suspension compliance (~0.32 deg per m/s^2 pitch, ~0.46 deg per m/s^2 roll)
    k_pitch = math.radians(0.32)
    k_roll = math.radians(0.46)
    max_pitch = math.radians(2.4)
    max_roll = math.radians(3.2)

    omega_n = 9.5
    zeta = 0.88
    p_val = float(np.clip(-k_pitch * float(accel_lon[0]), -max_pitch, max_pitch))
    r_val = float(np.clip(k_roll * float(accel_lat[0]), -max_roll, max_roll))
    p_vel = 0.0
    r_vel = 0.0
    pitch[0] = p_val
    roll[0] = r_val

    sub_steps = max(1, int(math.ceil(dt_sub / (1.0 / 120.0))))
    h = dt_sub / float(sub_steps)

    for i in range(1, n):
        p_tgt = float(np.clip(-k_pitch * float(accel_lon[i]), -max_pitch, max_pitch))
        r_tgt = float(np.clip(k_roll * float(accel_lat[i]), -max_roll, max_roll))
        for _ in range(sub_steps):
            p_acc = omega_n * omega_n * (p_tgt - p_val) - 2.0 * zeta * omega_n * p_vel
            r_acc = omega_n * omega_n * (r_tgt - r_val) - 2.0 * zeta * omega_n * r_vel
            p_vel += p_acc * h
            r_vel += r_acc * h
            p_val += p_vel * h
            r_val += r_vel * h
        pitch[i] = float(np.clip(p_val, -max_pitch, max_pitch))
        roll[i] = float(np.clip(r_val, -max_roll, max_roll))

    return pitch, roll


def resample_vehicle_segment_c2(
    raw_samples: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    veh_spec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resample one contiguous real simulation vehicle track onto ``eval_times`` with ``C^2`` continuity."""
    k_len = len(raw_samples)
    if k_len == 0 or eval_times.size == 0:
        return []

    t_knots = np.array([float(s["t"]) for s in raw_samples], dtype=np.float64)
    x_knots = np.array([float(s["x"]) for s in raw_samples], dtype=np.float64)
    y_knots = np.array([float(s["y"]) for s in raw_samples], dtype=np.float64)
    z_knots = np.array([float(s.get("z", s.get("elevation_z_m", 0.0))) for s in raw_samples], dtype=np.float64)
    yaw_raw = np.array([float(s["yaw"]) for s in raw_samples], dtype=np.float64)
    v_knots = np.array([max(0.0, float(s.get("v", 0.0))) for s in raw_samples], dtype=np.float64)
    brake_knots = np.array([1.0 if s.get("brake", False) else 0.0 for s in raw_samples], dtype=np.float64)
    turn_knots = np.array([int(s.get("turn", 0)) for s in raw_samples], dtype=np.int64)
    mode_knots = np.array([int(s.get("mode", -1)) for s in raw_samples], dtype=np.int64)

    require_finite(t_knots, f"veh[{veh_spec['id']}].t_knots")
    require_finite(x_knots, f"veh[{veh_spec['id']}].x_knots")
    require_finite(y_knots, f"veh[{veh_spec['id']}].y_knots")
    require_finite(z_knots, f"veh[{veh_spec['id']}].z_knots")
    require_finite(yaw_raw, f"veh[{veh_spec['id']}].yaw_knots")
    require_finite(v_knots, f"veh[{veh_spec['id']}].v_knots")

    if np.any(np.diff(t_knots) <= 1e-7):
        raise ConfigValidationError(
            f"Non-strictly-increasing timestamps in vehicle {veh_spec['id']!r} track.",
            context={"veh_id": veh_spec["id"]},
        )

    t_lo = float(t_knots[0]) - 1e-7
    t_hi = float(t_knots[-1]) + 1e-7
    valid_mask = (eval_times >= t_lo) & (eval_times <= t_hi)
    sub_idx = np.nonzero(valid_mask)[0]
    if sub_idx.size == 0:
        return []

    t_eval = np.clip(eval_times[sub_idx], float(t_knots[0]), float(t_knots[-1]))
    wheelbase_m = float(veh_spec["wheelbase_m"])
    wheel_radius_m = max(0.12, float(veh_spec["wheel_radius_m"]))

    if k_len == 1:
        s0 = raw_samples[0]
        return [
            {
                "frame_idx": int(f_i),
                "t": round(float(t_val), 5),
                "x": round(float(x_knots[0]), 4),
                "y": round(float(y_knots[0]), 4),
                "z": round(float(z_knots[0]), 4),
                "yaw": round(float(yaw_raw[0]), 5),
                "pitch": 0.0,
                "roll": 0.0,
                "speed_mps": round(float(v_knots[0]), 4),
                "accel_mps2": round(float(s0.get("a", 0.0)), 4),
                "lat_accel_mps2": 0.0,
                "steer_angle_rad": 0.0,
                "wheel_spin_rad": 0.0,
                "brake_light": float(brake_knots[0]),
                "turn_signal": int(turn_knots[0]),
                "mode": int(mode_knots[0]),
            }
            for f_i, t_val in zip(sub_idx.tolist(), t_eval.tolist(), strict=True)
        ]

    yaw_unwrapped = np.unwrap(yaw_raw)
    pos_knots = np.column_stack([x_knots, y_knots, z_knots])
    v0_vec = np.array(
        [v_knots[0] * math.cos(yaw_unwrapped[0]), v_knots[0] * math.sin(yaw_unwrapped[0]), 0.0],
        dtype=np.float64,
    )
    vn_vec = np.array(
        [v_knots[-1] * math.cos(yaw_unwrapped[-1]), v_knots[-1] * math.sin(yaw_unwrapped[-1]), 0.0],
        dtype=np.float64,
    )

    # Exact C^2-continuous cubic spline through every simulation knot with physical endpoint velocities
    cs_pos = CubicSpline(t_knots, pos_knots, axis=0, bc_type=((1, v0_vec), (1, vn_vec)))
    cs_yaw = CubicSpline(t_knots, yaw_unwrapped, bc_type="natural")

    pos_eval = cs_pos(t_eval)
    vel_eval = cs_pos(t_eval, 1)
    acc_eval = cs_pos(t_eval, 2)

    yaw_spline = cs_yaw(t_eval)
    yaw_rate_spline = cs_yaw(t_eval, 1)

    # Align visual heading smoothly with 2D trajectory tangent at moving speeds while keeping C^2 smoothness
    vx = vel_eval[:, 0]
    vy = vel_eval[:, 1]
    planar_speed = np.hypot(vx, vy)
    motion_blend = _quintic_smoothstep((planar_speed - 0.45) / 1.10)

    ux = (1.0 - motion_blend) * np.cos(yaw_spline) + motion_blend * (
        vx / np.maximum(planar_speed, 1e-6)
    )
    uy = (1.0 - motion_blend) * np.sin(yaw_spline) + motion_blend * (
        vy / np.maximum(planar_speed, 1e-6)
    )
    yaw_blended = np.unwrap(np.arctan2(uy, ux))
    # Anchor branch to yaw_unwrapped[0]
    branch_shift = round((float(yaw_unwrapped[0]) - float(yaw_blended[0])) / (2.0 * math.pi)) * (2.0 * math.pi)
    yaw_eval = yaw_blended + branch_shift

    if t_eval.size >= 3:
        dt_sub = float(np.median(np.diff(t_eval)))
        yaw_rate = np.gradient(yaw_eval, t_eval)
    else:
        dt_sub = 1.0 / 60.0
        yaw_rate = yaw_rate_spline

    cos_psi = np.cos(yaw_eval)
    sin_psi = np.sin(yaw_eval)
    v_forward = vx * cos_psi + vy * sin_psi
    speed_eval = np.maximum(0.0, v_forward)

    accel_lon = np.clip(acc_eval[:, 0] * cos_psi + acc_eval[:, 1] * sin_psi, -10.5, 7.5)
    accel_lat = np.clip(-acc_eval[:, 0] * sin_psi + acc_eval[:, 1] * cos_psi, -7.5, 7.5)

    # Exact bicycle/Ackermann steering angle from smooth path curvature kappa = yaw_rate / v
    steer_fade = _quintic_smoothstep((speed_eval - 0.18) / 0.65)
    eff_kappa = (yaw_rate / np.sqrt(speed_eval * speed_eval + 0.55 * 0.55)) * steer_fade
    steer_eval = np.clip(np.arctan(wheelbase_m * eff_kappa), -0.60, 0.60)

    # Cumulative non-slipping wheel rotation integral theta(t) = int (v(t) / r_wheel) dt
    wheel_spin = np.zeros_like(speed_eval)
    if speed_eval.size >= 2:
        dt_steps = np.diff(t_eval)
        avg_spd = 0.5 * (speed_eval[:-1] + speed_eval[1:])
        wheel_spin[1:] = np.cumsum((avg_spd * dt_steps) / wheel_radius_m)

    pitch_eval, roll_eval = _integrate_suspension_tilt(accel_lon, accel_lat, dt_sub=max(1e-3, dt_sub))

    # Nearest/interpolated discrete vehicle signals (brake LED + turn indicator)
    knot_lookup_idx = np.clip(np.searchsorted(t_knots, t_eval, side="right") - 1, 0, k_len - 1)
    raw_brake_interp = np.interp(t_eval, t_knots, brake_knots)
    kinematic_brake = _quintic_smoothstep((-accel_lon - 0.42) / 0.75)
    stopped_hold = _quintic_smoothstep((0.18 - speed_eval) / 0.14) * raw_brake_interp
    brake_eval = np.clip(np.maximum(np.maximum(raw_brake_interp, kinematic_brake), stopped_hold), 0.0, 1.0)

    turn_eval = turn_knots[knot_lookup_idx].copy()
    # Activate realistic automatic turn indicator during significant intersection turns if trace turn==0
    for idx_i in range(turn_eval.size):
        if turn_eval[idx_i] == 0 and abs(float(steer_eval[idx_i])) >= 0.13 and float(speed_eval[idx_i]) > 0.8:
            turn_eval[idx_i] = 1 if float(steer_eval[idx_i]) > 0.0 else -1

    mode_eval = mode_knots[knot_lookup_idx]

    out_frames: list[dict[str, Any]] = []
    for j, f_idx in enumerate(sub_idx.tolist()):
        out_frames.append(
            {
                "frame_idx": int(f_idx),
                "t": round(float(t_eval[j]), 5),
                "x": round(float(pos_eval[j, 0]), 4),
                "y": round(float(pos_eval[j, 1]), 4),
                "z": round(float(pos_eval[j, 2]), 4),
                "yaw": round(float(yaw_eval[j]), 5),
                "pitch": round(float(pitch_eval[j]), 5),
                "roll": round(float(roll_eval[j]), 5),
                "speed_mps": round(float(speed_eval[j]), 4),
                "accel_mps2": round(float(accel_lon[j]), 4),
                "lat_accel_mps2": round(float(accel_lat[j]), 4),
                "steer_angle_rad": round(float(steer_eval[j]), 5),
                "wheel_spin_rad": round(float(wheel_spin[j]), 4),
                "brake_light": round(float(brake_eval[j]), 3),
                "turn_signal": int(turn_eval[j]),
                "mode": int(mode_eval[j]),
            }
        )
    return out_frames


def _resample_pedestrian_segment_c2(
    raw_samples: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    ped_id: str,
) -> list[dict[str, Any]]:
    """Resample one real pedestrian trajectory onto 60 fps ``eval_times`` with walking gait phase."""
    k_len = len(raw_samples)
    if k_len == 0 or eval_times.size == 0:
        return []

    t_knots = np.array([float(s["t"]) for s in raw_samples], dtype=np.float64)
    x_knots = np.array([float(s["x"]) for s in raw_samples], dtype=np.float64)
    y_knots = np.array([float(s["y"]) for s in raw_samples], dtype=np.float64)
    z_knots = np.array([float(s.get("z", s.get("elevation_z_m", 0.0))) for s in raw_samples], dtype=np.float64)
    yaw_knots = np.unwrap(np.array([float(s.get("yaw", 0.0)) for s in raw_samples], dtype=np.float64))
    v_knots = np.array([max(0.0, float(s.get("v", s.get("speed", 0.0)))) for s in raw_samples], dtype=np.float64)

    t_lo = float(t_knots[0]) - 1e-7
    t_hi = float(t_knots[-1]) + 1e-7
    valid_mask = (eval_times >= t_lo) & (eval_times <= t_hi)
    sub_idx = np.nonzero(valid_mask)[0]
    if sub_idx.size == 0:
        return []

    t_eval = np.clip(eval_times[sub_idx], float(t_knots[0]), float(t_knots[-1]))
    phase0 = 2.0 * math.pi * _stable_hash_float(f"ped_phase:{ped_id}")

    if k_len == 1:
        return [
            {
                "frame_idx": int(f_i),
                "t": round(float(t_val), 5),
                "x": round(float(x_knots[0]), 4),
                "y": round(float(y_knots[0]), 4),
                "z": round(float(z_knots[0]), 4),
                "yaw": round(float(yaw_knots[0]), 5),
                "speed_mps": round(float(v_knots[0]), 4),
                "stride_phase_rad": round(phase0, 4),
            }
            for f_i, t_val in zip(sub_idx.tolist(), t_eval.tolist(), strict=True)
        ]

    pos_knots = np.column_stack([x_knots, y_knots, z_knots])
    v0 = np.array([v_knots[0] * math.cos(yaw_knots[0]), v_knots[0] * math.sin(yaw_knots[0]), 0.0])
    vn = np.array([v_knots[-1] * math.cos(yaw_knots[-1]), v_knots[-1] * math.sin(yaw_knots[-1]), 0.0])
    cs_pos = CubicSpline(t_knots, pos_knots, axis=0, bc_type=((1, v0), (1, vn)))
    cs_yaw = CubicSpline(t_knots, yaw_knots, bc_type="natural")

    pos_eval = cs_pos(t_eval)
    vel_eval = cs_pos(t_eval, 1)
    yaw_sp = cs_yaw(t_eval)

    planar_spd = np.hypot(vel_eval[:, 0], vel_eval[:, 1])
    w_m = _quintic_smoothstep((planar_spd - 0.15) / 0.45)
    ux = (1.0 - w_m) * np.cos(yaw_sp) + w_m * (vel_eval[:, 0] / np.maximum(planar_spd, 1e-6))
    uy = (1.0 - w_m) * np.sin(yaw_sp) + w_m * (vel_eval[:, 1] / np.maximum(planar_spd, 1e-6))
    yaw_eval = np.unwrap(np.arctan2(uy, ux))

    # Human step stride length ~ 0.74m -> full two-step gait cycle ~ 1.48m -> 2*pi rad per 1.48m walked
    stride_cycle_m = 1.48
    stride_phase = np.full_like(planar_spd, phase0)
    if planar_spd.size >= 2:
        dt_steps = np.diff(t_eval)
        avg_spd = 0.5 * (planar_spd[:-1] + planar_spd[1:])
        stride_phase[1:] = phase0 + np.cumsum((avg_spd * dt_steps) * (2.0 * math.pi / stride_cycle_m))

    return [
        {
            "frame_idx": int(f_idx),
            "t": round(float(t_eval[j]), 5),
            "x": round(float(pos_eval[j, 0]), 4),
            "y": round(float(pos_eval[j, 1]), 4),
            "z": round(float(pos_eval[j, 2]), 4),
            "yaw": round(float(yaw_eval[j]), 5),
            "speed_mps": round(float(planar_spd[j]), 4),
            "stride_phase_rad": round(float(stride_phase[j]), 4),
        }
        for j, f_idx in enumerate(sub_idx.tolist())
    ]


def select_hero_weaving_focus(
    frames: Sequence[Mapping[str, Any]],
    scene_data: Mapping[str, Any],
    *,
    clip_duration_s: float = 10.0,
) -> dict[str, Any]:
    """Identify the highest-activity intersection, peak weaving time window, and hero chase vehicle."""
    if not frames:
        raise ConfigValidationError("Cannot select hero weaving focus from empty trace frames.")

    junctions = list(scene_data.get("junctions") or ())
    lanes = list(scene_data.get("lanes") or ())
    buildings = list(scene_data.get("buildings") or ())
    bounds = scene_data["bounds"]

    # Prefer true multi-direction 4-way cross-intersections (exclude roundabouts & perimeter dead-ends)
    incoming_counts: dict[str, int] = {}
    incoming_quadrants: dict[str, set[int]] = {}
    net_cx = float(bounds.get("center_x", 0.0))
    net_cy = float(bounds.get("center_y", 0.0))
    for ln in lanes:
        pts = ln.get("shape") or ()
        if len(pts) >= 2:
            sx, sy = float(pts[-2][0]), float(pts[-2][1])
            ex, ey = float(pts[-1][0]), float(pts[-1][1])
            seg_ang = math.atan2(ey - sy, ex - sx)
            quad = int(math.floor(((seg_ang + math.pi) / (0.5 * math.pi)) + 0.5)) % 4
            for junc in junctions:
                jx, jy = float(junc["coord_xy"][0]), float(junc["coord_xy"][1])
                if math.hypot(ex - jx, ey - jy) <= 24.0:
                    jid = str(junc["junction_id"])
                    incoming_counts[jid] = incoming_counts.get(jid, 0) + 1
                    incoming_quadrants.setdefault(jid, set()).add(quad)

    # Exclude explicit SUMO <roundabout> nodes + tight splitter clusters (3+ junctions within 26m)
    splitter_ids: set[str] = {str(x) for x in (scene_data.get("roundabout_junction_ids") or ())}
    for j_a in junctions:
        ax_j, ay_j = float(j_a["coord_xy"][0]), float(j_a["coord_xy"][1])
        close_neighbors = sum(
            1
            for j_b in junctions
            if math.hypot(float(j_b["coord_xy"][0]) - ax_j, float(j_b["coord_xy"][1]) - ay_j) <= 26.0
        )
        if close_neighbors >= 3 and incoming_counts.get(str(j_a["junction_id"]), 0) <= 5:
            splitter_ids.add(str(j_a["junction_id"]))

    cand_junctions = [
        j
        for j in junctions
        if str(j["junction_id"]) not in splitter_ids
        and len(incoming_quadrants.get(str(j["junction_id"]), set())) >= 4
        and incoming_counts.get(str(j["junction_id"]), 0) >= 4
    ]
    if not cand_junctions:
        cand_junctions = [
            j
            for j in junctions
            if str(j["junction_id"]) not in splitter_ids
            and len(incoming_quadrants.get(str(j["junction_id"]), set())) >= 3
            and incoming_counts.get(str(j["junction_id"]), 0) >= 4
        ]
    if not cand_junctions:
        cand_junctions = [
            j for j in junctions if incoming_counts.get(str(j["junction_id"]), 0) >= 3
        ]
    if not cand_junctions:
        cand_junctions = list(junctions)

    t_series = np.array([float(f["t"]) for f in frames], dtype=np.float64)
    n_frames = len(frames)
    t_min, t_max = float(t_series[0]), float(t_series[-1])
    total_span = max(0.0, t_max - t_min)
    eff_dur = min(float(clip_duration_s), total_span) if total_span > 0.0 else 0.0

    best_junc: Mapping[str, Any] | None = None
    best_clean_flag = -1
    best_win_score = -1.0
    best_junc_series = np.zeros((n_frames,), dtype=np.float64)
    win_start = t_min
    win_end = t_min + eff_dur

    for junc in cand_junctions:
        jx, jy = float(junc["coord_xy"][0]), float(junc["coord_xy"][1])
        near_bldgs = sum(
            1
            for b in buildings
            if b.get("footprint")
            and math.hypot(float(b["footprint"][0][0]) - jx, float(b["footprint"][0][1]) - jy) <= 115.0
        )
        urban_mult = 1.0 + 0.015 * min(near_bldgs, 32)
        step_scores = np.zeros((n_frames,), dtype=np.float64)
        step_overlaps = np.zeros((n_frames,), dtype=np.int32)

        for f_idx, frame in enumerate(frames):
            vehs = frame.get("vehicles") or ()
            all_near: list[tuple[float, float, float, float]] = []
            for v in vehs:
                vx, vy = float(v["x"]), float(v["y"])
                d = math.hypot(vx - jx, vy - jy)
                spd = float(v.get("v", 0.0))
                if d <= 36.0:
                    all_near.append((vx, vy, float(v["yaw"]), spd))

            ov_cnt = 0
            pair_score = 0.0
            core_cross_pairs = 0
            for a_i in range(len(all_near)):
                ax, ay, ayaw, aspd = all_near[a_i]
                da_j = math.hypot(ax - jx, ay - jy)
                for b_i in range(a_i + 1, len(all_near)):
                    bx, by, byaw, bspd = all_near[b_i]
                    sep = math.hypot(ax - bx, ay - by)
                    if sep < 2.55:
                        ov_cnt += 1
                    elif aspd >= 0.8 and bspd >= 0.8:
                        cross_sin = abs(math.sin(ayaw - byaw))
                        db_j = math.hypot(bx - jx, by - jy)
                        if cross_sin >= 0.42 and da_j <= 24.5 and db_j <= 24.5:
                            core_cross_pairs += 1
                        if cross_sin >= 0.30:
                            pair_score += cross_sin * min(aspd, bspd) * math.exp(-sep / 18.0)
                        else:
                            pair_score += 0.12 * min(aspd, bspd) * math.exp(-sep / 24.0)

            step_overlaps[f_idx] = ov_cnt
            if ov_cnt == 0:
                ped_bonus = 0.45 * sum(
                    1
                    for p in (frame.get("pedestrians") or ())
                    if math.hypot(float(p["x"]) - jx, float(p["y"]) - jy) <= 32.0
                )
                core_n = sum(
                    1
                    for vx, vy, _, vspd in all_near
                    if vspd >= 0.8 and math.hypot(vx - jx, vy - jy) <= 24.5
                )
                simul_mult = 2.4 if (core_n >= 4 and core_cross_pairs >= 2) else (1.5 if core_n >= 3 and core_cross_pairs >= 1 else 1.0)
                moving_n = sum(1 for item in all_near if item[3] >= 0.9)
                if moving_n >= 2:
                    step_scores[f_idx] = urban_mult * simul_mult * (pair_score + ped_bonus)
                elif moving_n == 1:
                    step_scores[f_idx] = urban_mult * (0.12 * all_near[0][3] + ped_bonus)

        if eff_dur <= 1e-6 or n_frames <= 2:
            cand_clean = 1 if int(np.sum(step_overlaps)) == 0 else 0
            cand_sum = float(np.sum(step_scores))
            if (cand_clean, cand_sum) > (best_clean_flag, best_win_score):
                best_clean_flag = cand_clean
                best_win_score = cand_sum
                best_junc = junc
                best_junc_series = step_scores
                win_start, win_end = t_min, t_max
        else:
            for i in range(n_frames):
                c_start = float(t_series[i])
                if c_start + eff_dur > t_max + 1e-6 and i > 0:
                    break
                c_end = min(t_max, c_start + eff_dur)
                mask = (t_series >= c_start - 1e-7) & (t_series <= c_end + 1e-7)
                ov_sum = int(np.sum(step_overlaps[mask]))
                cand_clean = 1 if ov_sum == 0 else 0
                sub_scores = step_scores[mask]
                w_raw = float(np.sum(sub_scores))
                if w_raw < 1.0 and best_win_score >= 1.0:
                    continue
                # Reward windows whose peak multi-car weave sits near mid-clip ([22%, 78%]) + high peak density!
                loc_indices = np.nonzero(mask)[0]
                loc_pk_idx = int(loc_indices[int(np.argmax(sub_scores))]) if loc_indices.size > 0 else i
                loc_pk_t = float(t_series[loc_pk_idx])
                loc_pk_val = float(step_scores[loc_pk_idx])
                centered_mult = (
                    1.18
                    if (c_start + 0.22 * eff_dur <= loc_pk_t <= c_end - 0.22 * eff_dur)
                    else 1.0
                )
                w_sum = centered_mult * (w_raw + 3.5 * loc_pk_val)
                if (cand_clean, w_sum) > (best_clean_flag, best_win_score):
                    best_clean_flag = cand_clean
                    best_win_score = w_sum
                    best_junc = junc
                    best_junc_series = step_scores
                    win_start = c_start
                    win_end = c_end

    if best_junc is not None:
        hero_jx = float(best_junc["coord_xy"][0])
        hero_jy = float(best_junc["coord_xy"][1])
        hero_jid = str(best_junc["junction_id"])
    else:
        hero_jx, hero_jy, hero_jid = net_cx, net_cy, "center"

    if eff_dur <= 1e-6 or n_frames <= 2:
        peak_t = 0.5 * (t_min + t_max)
    else:
        win_mask = (t_series >= win_start - 1e-7) & (t_series <= win_end + 1e-7)
        local_idx = np.nonzero(win_mask)[0]
        peak_idx = int(local_idx[int(np.argmax(best_junc_series[local_idx]))]) if local_idx.size > 0 else 0
        peak_t = float(t_series[peak_idx])

    # Select a hero vehicle that smoothly traverses right through (hero_jx, hero_jy) during [win_start, win_end]
    veh_window_stats: dict[str, dict[str, float]] = {}
    for frame in frames:
        ft = float(frame["t"])
        if ft < win_start - 1e-6 or ft > win_end + 1e-6:
            continue
        for v in frame.get("vehicles") or ():
            vid = str(v["id"])
            vx, vy = float(v["x"]), float(v["y"])
            spd = float(v.get("v", 0.0))
            d_junc = math.hypot(vx - hero_jx, vy - hero_jy)
            st = veh_window_stats.setdefault(
                vid,
                {"min_dist": 1e9, "sum_speed": 0.0, "count": 0.0, "near_count": 0.0},
            )
            st["min_dist"] = min(st["min_dist"], d_junc)
            st["sum_speed"] += spd
            st["count"] += 1.0
            if d_junc <= 26.0 and spd >= 1.5:
                st["near_count"] += 1.0

    hero_veh_id: str | None = None
    best_veh_rank = -1e9
    min_needed_ticks = max(2.0, 0.35 * max(1.0, (win_end - win_start) / max(0.1, float(np.median(np.diff(t_series))) if n_frames >= 2 else 0.5)))
    for vid, st in veh_window_stats.items():
        if st["count"] < min_needed_ticks:
            continue
        mean_spd = st["sum_speed"] / max(1.0, st["count"])
        rank = st["near_count"] * 4.0 + mean_spd * 1.5 - st["min_dist"] * 0.65 + st["count"] * 0.25
        if rank > best_veh_rank:
            best_veh_rank = rank
            hero_veh_id = vid

    if hero_veh_id is None and veh_window_stats:
        hero_veh_id = max(veh_window_stats.items(), key=lambda kv: kv[1]["count"] * 2.0 - kv[1]["min_dist"])[0]

    # Compute unobstructed street-corner & overhead sightline azimuths around (hero_jx, hero_jy)
    approach_angles: list[float] = []
    for ln in lanes:
        pts = ln.get("shape") or ()
        if len(pts) >= 2:
            ex, ey = float(pts[-1][0]), float(pts[-1][1])
            if math.hypot(ex - hero_jx, ey - hero_jy) <= 26.0:
                ang = math.atan2(pts[0][1] - hero_jy, pts[0][0] - hero_jx)
                approach_angles.append(ang)

    candidate_azimuths: list[float] = []
    # Diagonal sidewalk corners (between orthogonal approaches) + direct street corridors
    for deg in range(0, 360, 15):
        candidate_azimuths.append(math.radians(float(deg)))
    for a_ang in approach_angles:
        candidate_azimuths.append(a_ang)
        candidate_azimuths.append(a_ang + math.radians(38.0))
        candidate_azimuths.append(a_ang - math.radians(38.0))

    best_corner_xy = [round(hero_jx + 20.0, 3), round(hero_jy - 20.0, 3)]
    best_corner_score = -1e9
    for az in candidate_azimuths:
        for dist_r in (21.0, 25.0, 17.5):
            cx = hero_jx + dist_r * math.cos(az)
            cy = hero_jy + dist_r * math.sin(az)
            if not _sightline_clear_of_buildings((cx, cy), (hero_jx, hero_jy), buildings):
                continue
            # Prefer sidewalk corners slightly off-axis from road centerlines so cars don't drive through tripod
            min_lane_dist = 999.0
            for ln in lanes:
                pts = ln.get("shape") or ()
                for s_i in range(len(pts) - 1):
                    d2 = _point_to_segment_dist_sq(
                        cx, cy, float(pts[s_i][0]), float(pts[s_i][1]), float(pts[s_i + 1][0]), float(pts[s_i + 1][1])
                    )
                    min_lane_dist = min(min_lane_dist, math.sqrt(d2))
            curb_pref = -abs(min_lane_dist - 6.8)
            if curb_pref > best_corner_score:
                best_corner_score = curb_pref
                best_corner_xy = [round(cx, 3), round(cy, 3)]

    best_overhead_xy = [round(hero_jx + 34.0, 3), round(hero_jy - 34.0, 3)]
    for az in candidate_azimuths:
        ox = hero_jx + 38.0 * math.cos(az)
        oy = hero_jy + 38.0 * math.sin(az)
        if _sightline_clear_of_buildings((ox, oy), (hero_jx, hero_jy), buildings):
            best_overhead_xy = [round(ox, 3), round(oy, 3)]
            break

    return {
        "junction_id": hero_jid,
        "center_xy": [round(hero_jx, 3), round(hero_jy, 3)],
        "weaving_score": round(max(0.0, best_win_score), 3),
        "recommended_window": {
            "t_start_s": round(win_start, 4),
            "t_end_s": round(win_end, 4),
            "peak_time_s": round(peak_t, 4),
        },
        "hero_vehicle_id": hero_veh_id,
        "corner_camera_xy": best_corner_xy,
        "overhead_camera_xy": best_overhead_xy,
    }


def extract_blender_city_scene(
    net_xml_path: Path | str,
    poly_xml_path: Path | str | None = None,
    *,
    network_id: str = "urban_network",
    is_signal_free: bool = False,
) -> dict[str, Any]:
    """Extract rich 3D urban road, sidewalk, curb, crosswalk, tree, streetlamp, and OSM building geometry.

    When ``is_signal_free=True`` (or the SUMO ``.net.xml`` contains zero traffic lights), all traffic
    signal poles/heads and painted white stop bars are completely omitted so intersections look 100%
    authentically signal-free.
    """
    base_scene = export_scene_3d_from_files(
        net_xml_path=net_xml_path,
        poly_xml_path=poly_xml_path,
        network_id=network_id,
    )
    net_p = Path(net_xml_path)
    net = sumolib.net.readNet(str(net_p), withInternal=True)

    net_has_tls = len(net.getTrafficLights()) > 0
    signal_free_final = bool(is_signal_free or (not net_has_tls))

    # Extract internal junction connection splines & explicit SUMO pedestrian crossings / sidewalks
    internal_lanes: list[dict[str, Any]] = []
    explicit_sidewalks: list[dict[str, Any]] = []
    explicit_crossings: list[dict[str, Any]] = []

    root_xml = ET.parse(net_p).getroot()
    roundabout_node_ids: set[str] = set()
    for rb_el in root_xml.findall("roundabout"):
        roundabout_node_ids.update(rb_el.attrib.get("nodes", "").split())

    for edge_el in root_xml.findall("edge"):
        eid = edge_el.attrib.get("id", "")
        func = edge_el.attrib.get("function", "")
        if func == "crossing":
            for lane_el in edge_el.findall("lane"):
                shape_str = lane_el.attrib.get("shape", "")
                pts: list[tuple[float, float]] = []
                for tok in shape_str.split():
                    parts = tok.split(",")
                    if len(parts) >= 2:
                        pts.append((float(parts[0]), float(parts[1])))
                if len(pts) >= 2:
                    w_m = float(lane_el.attrib.get("width", "3.0"))
                    d_m = sum(
                        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                        for i in range(len(pts) - 1)
                    )
                    mx = 0.5 * (pts[0][0] + pts[-1][0])
                    my = 0.5 * (pts[0][1] + pts[-1][1])
                    yaw_c = _polyline_heading_start(pts)
                    explicit_crossings.append(
                        {
                            "edge_id": eid,
                            "xy": [round(mx, 3), round(my, 3)],
                            "yaw_ccw_rad": round(yaw_c + 0.5 * math.pi, 4),
                            "width_m": round(max(2.0, d_m), 3),
                            "depth_m": round(max(1.8, w_m), 3),
                            "shape": [[round(x, 3), round(y, 3)] for x, y in pts],
                        }
                    )
        elif func == "internal":
            for lane_el in edge_el.findall("lane"):
                disallow = lane_el.attrib.get("disallow", "")
                allow = lane_el.attrib.get("allow", "")
                if allow and "passenger" not in allow and "private" not in allow:
                    continue
                if "passenger" in disallow:
                    continue
                shape_str = lane_el.attrib.get("shape", "")
                pts_i = []
                for tok in shape_str.split():
                    parts = tok.split(",")
                    if len(parts) >= 2:
                        pts_i.append([round(float(parts[0]), 3), round(float(parts[1]), 3)])
                if len(pts_i) >= 2:
                    internal_lanes.append(
                        {
                            "lane_id": lane_el.attrib.get("id", eid),
                            "width_m": round(float(lane_el.attrib.get("width", "3.2")), 3),
                            "shape": pts_i,
                        }
                    )

    for edge in net.getEdges():
        if edge.isSpecial():
            continue
        for lane in edge.getLanes():
            if lane.allows("pedestrian") and not lane.allows("passenger"):
                pts_sw = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in lane.getShape()]
                sw_len = sum(
                    math.hypot(pts_sw[k + 1][0] - pts_sw[k][0], pts_sw[k + 1][1] - pts_sw[k][1])
                    for k in range(len(pts_sw) - 1)
                )
                if len(pts_sw) >= 2 and sw_len >= 8.5:
                    explicit_sidewalks.append(
                        {
                            "id": lane.getID(),
                            "width_m": round(float(lane.getWidth()), 3),
                            "shape": pts_sw,
                        }
                    )

    explicit_sw_ids = {str(sw["id"]) for sw in explicit_sidewalks}

    # Synthesize raised curbed sidewalks along outermost right lanes when not explicitly in .net.xml
    junctions = list(base_scene.get("junctions") or ())
    lanes = [
        ln for ln in (base_scene.get("lanes") or ()) if str(ln.get("lane_id", "")) not in explicit_sw_ids
    ]
    raw_buildings = list(base_scene.get("buildings") or ())

    road_segments: list[tuple[float, float, float, float, float]] = []
    road_sample_pts: list[tuple[float, float]] = []
    lanes_by_edge: dict[str, list[Mapping[str, Any]]] = {}
    for ln in lanes:
        lanes_by_edge.setdefault(str(ln["edge_id"]), []).append(ln)
        pts = ln.get("shape") or ()
        hw = 0.5 * float(ln.get("width_m", 3.2))
        for s_i in range(len(pts) - 1):
            ax_r, ay_r = float(pts[s_i][0]), float(pts[s_i][1])
            bx_r, by_r = float(pts[s_i + 1][0]), float(pts[s_i + 1][1])
            road_segments.append((ax_r, ay_r, bx_r, by_r, hw))
            for f_samp in (0.0, 0.33, 0.67, 1.0):
                road_sample_pts.append((ax_r + f_samp * (bx_r - ax_r), ay_r + f_samp * (by_r - ay_r)))
    for j_item in junctions:
        road_sample_pts.append((float(j_item["coord_xy"][0]), float(j_item["coord_xy"][1])))

    # Filter out OSM building footprints (e.g. parking garages / overpasses) that physically overlap roads or junctions!
    buildings: list[Mapping[str, Any]] = []
    for bldg in raw_buildings:
        fp = bldg.get("footprint") or ()
        if len(fp) < 3:
            continue
        xs_b = [float(p[0]) for p in fp]
        ys_b = [float(p[1]) for p in fp]
        b_xmin, b_xmax = min(xs_b), max(xs_b)
        b_ymin, b_ymax = min(ys_b), max(ys_b)
        overlaps_road = False
        # 1. Check if any roadway/junction sample point falls inside building polygon
        for sx_r, sy_r in road_sample_pts:
            if b_xmin <= sx_r <= b_xmax and b_ymin <= sy_r <= b_ymax:
                if _point_in_polygon_2d(sx_r, sy_r, fp):
                    overlaps_road = True
                    break
        # 2. Check if any building corner or edge midpoint encroaches onto roadway asphalt
        if not overlaps_road:
            check_b_pts: list[tuple[float, float]] = []
            for k_b in range(len(fp)):
                p0_x, p0_y = float(fp[k_b][0]), float(fp[k_b][1])
                p1_x, p1_y = float(fp[(k_b + 1) % len(fp)][0]), float(fp[(k_b + 1) % len(fp)][1])
                check_b_pts.append((p0_x, p0_y))
                check_b_pts.append((0.5 * (p0_x + p1_x), 0.5 * (p0_y + p1_y)))
            for ax_r, ay_r, bx_r, by_r, hw in road_segments:
                pad = hw + 0.55
                if max(ax_r, bx_r) + pad < b_xmin or min(ax_r, bx_r) - pad > b_xmax:
                    continue
                if max(ay_r, by_r) + pad < b_ymin or min(ay_r, by_r) - pad > b_ymax:
                    continue
                thresh_sq = pad * pad
                if any(_point_to_segment_dist_sq(px_b, py_b, ax_r, ay_r, bx_r, by_r) < thresh_sq for px_b, py_b in check_b_pts):
                    overlaps_road = True
                    break
        if not overlaps_road:
            buildings.append(bldg)

    sidewalks_out: list[dict[str, Any]] = list(explicit_sidewalks)
    curbs_out: list[dict[str, Any]] = []
    for sw_item in explicit_sidewalks:
        sw_pts = [(float(p[0]), float(p[1])) for p in sw_item["shape"]]
        sw_w_val = float(sw_item.get("width_m", 2.2))
        curb_pts = _offset_polyline(sw_pts, +(0.5 * sw_w_val + 0.12))
        curbs_out.append(
            {
                "id": f"curb_{sw_item['id']}",
                "width_m": 0.26,
                "shape": curb_pts,
            }
        )
    trees_out: list[dict[str, Any]] = []
    streetlamps_out: list[dict[str, Any]] = []

    def _run_length(run_pts: Sequence[Sequence[float]]) -> float:
        return sum(
            math.hypot(
                float(run_pts[k + 1][0]) - float(run_pts[k][0]),
                float(run_pts[k + 1][1]) - float(run_pts[k][1]),
            )
            for k in range(len(run_pts) - 1)
        )

    def _clear_of_all_roadways_and_junctions(px: float, py: float, road_margin_m: float, junc_margin_m: float) -> bool:
        for ax, ay, bx, by, hw in road_segments:
            thresh = hw + road_margin_m
            if _point_to_segment_dist_sq(px, py, ax, ay, bx, by) < thresh * thresh:
                return False
        for j in junctions:
            poly = j.get("polygon") or ()
            if len(poly) >= 3 and _point_in_polygon_2d(px, py, poly):
                return False
            jx, jy = float(j["coord_xy"][0]), float(j["coord_xy"][1])
            if (px - jx) ** 2 + (py - jy) ** 2 < junc_margin_m * junc_margin_m:
                return False
        return True

    def _clear_of_buildings(px: float, py: float) -> bool:
        for bldg in buildings:
            fp = bldg.get("footprint") or ()
            if len(fp) >= 3 and _point_in_polygon_2d(px, py, fp):
                return False
        return True

    placed_props_xy: list[tuple[float, float]] = []

    for edge_id, edge_lanes in sorted(lanes_by_edge.items()):
        edge_lanes_sorted = sorted(edge_lanes, key=lambda item: int(item["lane_index"]))
        outer_lane = edge_lanes_sorted[0]
        raw_pts = [(float(p[0]), float(p[1])) for p in (outer_lane.get("shape") or ())]
        if len(raw_pts) < 2:
            continue
        lane_w = float(outer_lane.get("width_m", 3.2))
        sidewalk_w = 2.6

        # Trim near both ends so curb/sidewalk stops cleanly at intersection corners
        seg_len = float(outer_lane.get("length_m", 0.0))
        if seg_len < 22.0:
            continue

        curb_line = _offset_polyline(raw_pts, -(0.5 * lane_w + 0.16))
        sw_center = _offset_polyline(raw_pts, -(0.5 * lane_w + 0.16 + 0.5 * sidewalk_w))

        # Keep contiguous interior runs >= 8.5m that never intrude into any lane or junction polygon
        valid_curb_run: list[list[float]] = []
        valid_sw_run: list[list[float]] = []
        for c_pt, s_pt in zip(curb_line, sw_center, strict=True):
            if _clear_of_all_roadways_and_junctions(float(s_pt[0]), float(s_pt[1]), road_margin_m=0.55, junc_margin_m=11.0):
                valid_curb_run.append(c_pt)
                valid_sw_run.append(s_pt)
            else:
                if len(valid_sw_run) >= 2 and not explicit_sidewalks and _run_length(valid_sw_run) >= 8.5:
                    sidewalks_out.append({"id": f"sw_{edge_id}_{len(sidewalks_out)}", "width_m": sidewalk_w, "shape": list(valid_sw_run)})
                    curbs_out.append({"id": f"curb_{edge_id}_{len(curbs_out)}", "width_m": 0.28, "shape": list(valid_curb_run)})
                valid_curb_run = []
                valid_sw_run = []
        if len(valid_sw_run) >= 2 and not explicit_sidewalks and _run_length(valid_sw_run) >= 8.5:
            sidewalks_out.append({"id": f"sw_{edge_id}_{len(sidewalks_out)}", "width_m": sidewalk_w, "shape": list(valid_sw_run)})
            curbs_out.append({"id": f"curb_{edge_id}_{len(curbs_out)}", "width_m": 0.28, "shape": list(valid_curb_run)})

        # Place deterministic curbside street trees & architectural streetlamps along long street blocks
        cum_s = 0.0
        next_lamp_s = 14.0
        next_tree_s = 23.0
        for idx_p in range(len(raw_pts) - 1):
            x0, y0 = raw_pts[idx_p]
            x1, y1 = raw_pts[idx_p + 1]
            ds = math.hypot(x1 - x0, y1 - y0)
            if ds < 1e-3:
                continue
            tx_u, ty_u = (x1 - x0) / ds, (y1 - y0) / ds
            # Right-hand outward curb normal (+sin, -cos)
            rx_u, ry_u = ty_u, -tx_u
            road_yaw = math.atan2(ty_u, tx_u)

            while next_lamp_s < cum_s + ds and next_lamp_s < seg_len - 12.0:
                frac = (next_lamp_s - cum_s) / ds
                lx = x0 + frac * (x1 - x0) + rx_u * (0.5 * lane_w + 1.15)
                ly = y0 + frac * (y1 - y0) + ry_u * (0.5 * lane_w + 1.15)
                if (
                    _clear_of_all_roadways_and_junctions(lx, ly, road_margin_m=0.85, junc_margin_m=11.0)
                    and _clear_of_buildings(lx, ly)
                    and all((lx - px) ** 2 + (ly - py) ** 2 >= 64.0 for px, py in placed_props_xy)
                ):
                    placed_props_xy.append((lx, ly))
                    streetlamps_out.append(
                        {
                            "id": f"lamp_{len(streetlamps_out)}",
                            "xy": [round(lx, 3), round(ly, 3)],
                            "yaw_ccw_rad": round(road_yaw + 0.5 * math.pi, 4),
                            "height_m": 6.2,
                        }
                    )
                next_lamp_s += 36.0

            while next_tree_s < cum_s + ds and next_tree_s < seg_len - 14.0:
                frac = (next_tree_s - cum_s) / ds
                trx = x0 + frac * (x1 - x0) + rx_u * (0.5 * lane_w + 1.85)
                try_y = y0 + frac * (y1 - y0) + ry_u * (0.5 * lane_w + 1.85)
                if (
                    _clear_of_all_roadways_and_junctions(trx, try_y, road_margin_m=1.35, junc_margin_m=13.5)
                    and _clear_of_buildings(trx, try_y)
                    and all((trx - px) ** 2 + (try_y - py) ** 2 >= 81.0 for px, py in placed_props_xy)
                ):
                    placed_props_xy.append((trx, try_y))
                    h_u = _stable_hash_float(f"tree:{edge_id}:{len(trees_out)}")
                    trees_out.append(
                        {
                            "id": f"tree_{len(trees_out)}",
                            "xy": [round(trx, 3), round(try_y, 3)],
                            "height_m": round(5.8 + 3.4 * h_u, 2),
                            "canopy_radius_m": round(2.1 + 1.15 * h_u, 2),
                            "seed": round(h_u, 5),
                        }
                    )
                next_tree_s += 24.0

            cum_s += ds

    # Enrich buildings with deterministic architectural facade material styles
    arch_styles = ("curtain_glass", "limestone_classic", "terracotta_midrise", "modern_concrete", "warm_brick")
    enriched_buildings: list[dict[str, Any]] = []
    for bldg in buildings:
        bid = str(bldg["id"])
        style_idx = int(_stable_hash_float(f"arch:{bid}") * len(arch_styles)) % len(arch_styles)
        h_m = float(bldg["height_m"])
        if h_m >= 24.0 and style_idx in (2, 4):
            style_name = "curtain_glass"
        else:
            style_name = arch_styles[style_idx]
        b_copy = dict(bldg)
        b_copy["arch_style"] = style_name
        b_copy["floor_height_m"] = 3.55
        b_copy["parapet_height_m"] = 0.55
        b_copy["has_rooftop_hvac"] = h_m >= 11.5 and _stable_hash_float(f"hvac:{bid}") > 0.32
        enriched_buildings.append(b_copy)

    crosswalks_final = explicit_crossings if explicit_crossings else list(base_scene.get("crosswalks") or ())

    out_scene = dict(base_scene)
    out_scene["lanes"] = lanes
    out_scene["is_signal_free"] = signal_free_final
    out_scene["roundabout_junction_ids"] = sorted(roundabout_node_ids)
    out_scene["signals"] = [] if signal_free_final else list(base_scene.get("signals") or ())
    out_scene["stop_bars"] = [] if signal_free_final else list(base_scene.get("stop_bars") or ())
    out_scene["crosswalks"] = crosswalks_final
    out_scene["internal_lanes"] = internal_lanes
    out_scene["sidewalks"] = sidewalks_out
    out_scene["curbs"] = curbs_out
    out_scene["trees"] = trees_out
    out_scene["streetlamps"] = streetlamps_out
    out_scene["buildings"] = enriched_buildings
    return out_scene


def _unpack_trace_if_needed(trace_data: Mapping[str, Any]) -> dict[str, Any]:
    """Support both raw ``EpisodeTraceRecorder`` JSON dicts and ``soa_v2`` packed viewer payloads."""
    if trace_data.get("encoding") == "soa_v2" and "packed_frames" in trace_data:
        from .viewer_3d import _unpack_trace_soa  # local read-only import

        unpacked = _unpack_trace_soa(trace_data)
        if unpacked is None:
            raise ConfigValidationError("Failed to unpack soa_v2 trace payload.")
        return unpacked
    return dict(trace_data)


def export_blender_package(
    trace_input: Mapping[str, Any] | Path | str,
    *,
    net_xml_path: Path | str,
    poly_xml_path: Path | str | None = None,
    config: BlenderExportConfig = BlenderExportConfig(),
    scenario_config: Mapping[str, Any] | None = None,
    output_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build a complete 60 fps ``C^2``-continuous Blender scene + trajectory package from a real trace.

    Strictly validates that ``trace_input`` contains authentic monotonic ``EpisodeTraceRecorder``
    simulation steps and preserves 1:1 vehicle collider geometry.
    """
    raw_trace = load_trace_json(trace_input) if isinstance(trace_input, (str, Path)) else dict(trace_input)
    trace_dict = _unpack_trace_if_needed(raw_trace)
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ConfigValidationError(
            f"export_blender_package requires at least 2 simulation frames, got {len(frames)}."
        )

    sim_times = np.array([float(f["t"]) for f in frames], dtype=np.float64)
    require_finite(sim_times, "trace.sim_times")
    if np.any(np.diff(sim_times) <= 1e-7):
        raise ConfigValidationError("Trace frame timestamps 't' must be strictly increasing.")

    sim_dt = float(np.median(np.diff(sim_times)))

    # Detect signal-free unregulated mode from config, scenario_config, network, or empty/off TLS states
    scen_dict = dict(scenario_config) if scenario_config is not None else {}
    scen_mode = str(
        scen_dict.get(
            "junction_control_mode",
            trace_dict.get("junction_control_mode", ""),
        )
    ).lower()
    policy_name = str(trace_dict.get("policy_name", "unknown"))

    tls_all_off_or_empty = True
    for fr in frames:
        tls_map = fr.get("tls") or {}
        for ryg in tls_map.values():
            if any(ch not in ("O", "o", "-") for ch in str(ryg)):
                tls_all_off_or_empty = False
                break
        if not tls_all_off_or_empty:
            break

    trace_signal_free_flag = any(bool(fr.get("signal_free", False)) for fr in frames[:5])
    if config.force_unregulated is not None:
        is_signal_free = bool(config.force_unregulated)
    else:
        is_signal_free = (
            trace_signal_free_flag
            or scen_mode == "unregulated"
            or "unregulated" in policy_name.lower()
            or "weaving" in str(trace_dict.get("scenario_id", "")).lower()
            or tls_all_off_or_empty
        )

    network_id = str(scen_dict.get("network_id", trace_dict.get("scenario_id", Path(net_xml_path).stem)))
    city_scene = extract_blender_city_scene(
        net_xml_path=net_xml_path,
        poly_xml_path=poly_xml_path,
        network_id=network_id,
        is_signal_free=is_signal_free,
    )

    hero_focus = select_hero_weaving_focus(
        frames=frames,
        scene_data=city_scene,
        clip_duration_s=config.clip_duration_s if config.clip_duration_s is not None else 10.0,
    )

    # Resolve export time window [t_start, t_end]
    if config.t_start_s is not None and config.t_end_s is not None:
        t_start = max(float(sim_times[0]), float(config.t_start_s))
        t_end = min(float(sim_times[-1]), float(config.t_end_s))
    elif config.t_start_s is not None:
        t_start = max(float(sim_times[0]), float(config.t_start_s))
        dur = float(config.clip_duration_s) if config.clip_duration_s is not None else (float(sim_times[-1]) - t_start)
        t_end = min(float(sim_times[-1]), t_start + dur)
    elif config.clip_duration_s is not None:
        rec = hero_focus["recommended_window"]
        t_start = float(rec["t_start_s"])
        t_end = float(rec["t_end_s"])
    else:
        t_start = float(sim_times[0])
        t_end = float(sim_times[-1])

    if t_end <= t_start + 1e-6:
        raise ConfigValidationError(
            f"Resolved empty export window [{t_start}, {t_end}] vs trace [{sim_times[0]}, {sim_times[-1]}]."
        )

    target_fps = int(config.target_fps)
    dt_60 = 1.0 / float(target_fps)
    n_render_frames = max(2, int(round((t_end - t_start) * target_fps)) + 1)
    eval_times = t_start + np.arange(n_render_frames, dtype=np.float64) * dt_60
    eval_times = np.clip(eval_times, float(sim_times[0]), float(sim_times[-1]))

    # Include boundary padding ticks outside [t_start, t_end] so spline boundary derivatives are smooth!
    pad_s = max(2.0, 4.0 * sim_dt)
    padded_frames = [
        fr for fr in frames if (t_start - pad_s) <= float(fr["t"]) <= (t_end + pad_s)
    ]

    # Build vtype metadata map from optional ScenarioConfig dictionary
    scenario_vtypes: dict[str, Mapping[str, Any]] = {}
    for vt_entry in scen_dict.get("vehicle_types") or ():
        if isinstance(vt_entry, Mapping) and "vtype_id" in vt_entry:
            scenario_vtypes[str(vt_entry["vtype_id"])] = vt_entry

    # Group raw vehicle observations across padded simulation frames
    veh_raw_by_id: dict[str, list[dict[str, Any]]] = {}
    veh_first_entry: dict[str, Mapping[str, Any]] = {}
    for fr in padded_frames:
        ft = float(fr["t"])
        for v in fr.get("vehicles") or ():
            vid = str(v["id"])
            if vid not in veh_first_entry:
                veh_first_entry[vid] = v
            veh_raw_by_id.setdefault(vid, []).append({"t": ft, **dict(v)})

    max_gap_s = 2.6 * sim_dt
    vehicle_tracks_out: list[dict[str, Any]] = []
    # Fast lookup (frame_idx, veh_id) -> (x, y, z, roof_z) for 60fps DBN Bezier arc attachment
    veh_pose_at_frame: dict[tuple[int, str], tuple[float, float, float]] = {}

    for vid in sorted(veh_raw_by_id):
        samples = veh_raw_by_id[vid]
        spec = resolve_vehicle_physical_spec(veh_first_entry[vid], scenario_vtypes=scenario_vtypes)

        # Split into contiguous segments if a vehicle ever re-spawned after a gap
        segments: list[list[dict[str, Any]]] = [[samples[0]]]
        for samp in samples[1:]:
            if float(samp["t"]) - float(segments[-1][-1]["t"]) > max_gap_s:
                segments.append([samp])
            else:
                segments[-1].append(samp)

        track_keyframes: list[dict[str, Any]] = []
        for seg in segments:
            track_keyframes.extend(resample_vehicle_segment_c2(seg, eval_times, spec))

        if not track_keyframes:
            continue

        roof_h = float(spec["height_m"])
        for kf in track_keyframes:
            veh_pose_at_frame[(int(kf["frame_idx"]), vid)] = (
                float(kf["x"]),
                float(kf["y"]),
                float(kf["z"]) + roof_h + 0.18,
            )

        vehicle_tracks_out.append(
            {
                **spec,
                "frames": track_keyframes,
            }
        )

    # Group and resample real pedestrian trajectories (if recorded in trace)
    ped_raw_by_id: dict[str, list[dict[str, Any]]] = {}
    ped_meta_by_id: dict[str, Mapping[str, Any]] = {}
    for fr in padded_frames:
        ft = float(fr["t"])
        raw_peds = fr.get("pedestrians") or fr.get("persons") or ()
        for p in raw_peds:
            pid = str(p["id"])
            if pid not in ped_meta_by_id:
                ped_meta_by_id[pid] = p
            ped_raw_by_id.setdefault(pid, []).append({"t": ft, **dict(p)})

    pedestrian_tracks_out: list[dict[str, Any]] = []
    for pid in sorted(ped_raw_by_id):
        p_samples = ped_raw_by_id[pid]
        p_meta = ped_meta_by_id[pid]
        p_segs: list[list[dict[str, Any]]] = [[p_samples[0]]]
        for samp in p_samples[1:]:
            if float(samp["t"]) - float(p_segs[-1][-1]["t"]) > max_gap_s:
                p_segs.append([samp])
            else:
                p_segs[-1].append(samp)

        p_keyframes: list[dict[str, Any]] = []
        for seg in p_segs:
            p_keyframes.extend(_resample_pedestrian_segment_c2(seg, eval_times, pid))
        if p_keyframes:
            pedestrian_tracks_out.append(
                {
                    "id": pid,
                    "length_m": round(float(p_meta.get("length_m", p_meta.get("L", 0.38))), 3),
                    "width_m": round(float(p_meta.get("width_m", p_meta.get("W", 0.54))), 3),
                    "height_m": round(1.66 + 0.16 * _stable_hash_float(f"ped_h:{pid}"), 3),
                    "is_jaywalking": bool(
                        p_meta.get("is_jaywalking", p_meta.get("jaywalking", p_meta.get("jaywalk", False)))
                    ),
                    "outfit_seed": round(_stable_hash_float(f"ped_outfit:{pid}"), 5),
                    "frames": p_keyframes,
                }
            )

    # Optional 60 fps 3D Bezier curves for active Neural DBN causal edges
    dbn_arcs_by_frame: list[dict[str, Any]] = []
    if config.include_dbn_arcs:
        for f_idx, t_val in enumerate(eval_times.tolist()):
            nearest_sim_idx = int(np.argmin(np.abs(sim_times - t_val)))
            raw_edges = frames[nearest_sim_idx].get("dbn_edges") or ()
            frame_arcs: list[dict[str, Any]] = []
            for edge in raw_edges:
                omega = float(edge.get("omega", 0.0))
                if omega < config.min_dbn_omega:
                    continue
                src_id = str(edge.get("src", ""))
                dst_id = str(edge.get("dst", ""))
                p_src = veh_pose_at_frame.get((f_idx, src_id))
                p_dst = veh_pose_at_frame.get((f_idx, dst_id))
                if p_src is None or p_dst is None:
                    continue
                span = math.hypot(p_dst[0] - p_src[0], p_dst[1] - p_src[1])
                apex_z = max(p_src[2], p_dst[2]) + min(9.5, max(1.8, 0.18 * span))
                c1 = [
                    round(p_src[0] + 0.33 * (p_dst[0] - p_src[0]), 3),
                    round(p_src[1] + 0.33 * (p_dst[1] - p_src[1]), 3),
                    round(apex_z, 3),
                ]
                c2 = [
                    round(p_src[0] + 0.67 * (p_dst[0] - p_src[0]), 3),
                    round(p_src[1] + 0.67 * (p_dst[1] - p_src[1]), 3),
                    round(apex_z, 3),
                ]
                frame_arcs.append(
                    {
                        "src": src_id,
                        "dst": dst_id,
                        "omega": round(omega, 4),
                        "p_conflict": round(float(edge.get("p_conf", edge.get("p_conflict", 0.0))), 4),
                        "relation": int(edge.get("rel", edge.get("relation", 0))),
                        "p0": [round(p_src[0], 3), round(p_src[1], 3), round(p_src[2], 3)],
                        "p1": c1,
                        "p2": c2,
                        "p3": [round(p_dst[0], 3), round(p_dst[1], 3), round(p_dst[2], 3)],
                    }
                )
                if len(frame_arcs) >= config.max_dbn_arcs_per_frame:
                    break
            dbn_arcs_by_frame.append({"frame_idx": f_idx, "t": round(t_val, 5), "arcs": frame_arcs})

    # Per-frame TLS RYG state series (empty when signal-free)
    tls_timeline: list[dict[str, str]] = []
    if not city_scene["is_signal_free"]:
        for t_val in eval_times.tolist():
            idx_near = int(np.clip(np.searchsorted(sim_times, t_val, side="right") - 1, 0, len(frames) - 1))
            tls_timeline.append({str(k): str(v) for k, v in (frames[idx_near].get("tls") or {}).items()})

    # Resolve surface grip / weather state
    weather_spec = scen_dict.get("weather") or trace_dict.get("weather") or {}
    if config.grip_mu is not None:
        grip_mu = float(config.grip_mu)
    elif isinstance(weather_spec, Mapping) and "grip_mu" in weather_spec:
        grip_mu = float(weather_spec["grip_mu"])
    elif "grip_mu" in frames[0]:
        grip_mu = float(frames[0]["grip_mu"])
    else:
        grip_mu = 0.85

    closed_lanes_union: set[str] = set()
    for fr in padded_frames:
        for cl in fr.get("closed_lanes") or ():
            closed_lanes_union.add(str(cl))

    rec_peak_t = float(hero_focus["recommended_window"]["peak_time_s"])
    peak_frame_1b = int(np.argmin(np.abs(eval_times - rec_peak_t))) + 1
    hero_focus_out = dict(hero_focus)
    hero_focus_out["peak_frame_1b"] = max(1, min(int(n_render_frames), peak_frame_1b))

    payload: dict[str, Any] = {
        "schema_version": BLENDER_EXPORT_SCHEMA_VERSION,
        "scenario_id": str(trace_dict.get("scenario_id", "unknown")),
        "policy_name": policy_name,
        "seed": int(trace_dict.get("seed", 0)),
        "source_sim_dt_s": round(sim_dt, 5),
        "fps": target_fps,
        "frame_count": int(n_render_frames),
        "t_start_s": round(float(eval_times[0]), 5),
        "t_end_s": round(float(eval_times[-1]), 5),
        "is_signal_free": bool(city_scene["is_signal_free"]),
        "grip_mu": round(grip_mu, 3),
        "weather_surface": "wet" if grip_mu < 0.72 else "dry",
        "closed_lanes": sorted(closed_lanes_union),
        "world_origin_xy": [
            round(float(hero_focus_out["center_xy"][0]), 3),
            round(float(hero_focus_out["center_xy"][1]), 3),
        ],
        "hero_focus": hero_focus_out,
        "export_config": asdict(config),
        "scene": city_scene,
        "vehicles": vehicle_tracks_out,
        "pedestrians": pedestrian_tracks_out,
        "dbn_arcs_by_frame": dbn_arcs_by_frame,
        "tls_by_frame": tls_timeline,
        "summary_metrics": trace_dict.get("summary_metrics"),
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.parent / f".{out_p.name}.pid{os.getpid()}.tmp"
        tmp_p.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)

    return payload


__all__ = [
    "BLENDER_EXPORT_SCHEMA_VERSION",
    "BlenderExportConfig",
    "CameraPresetName",
    "VALID_CAMERA_PRESETS",
    "VehicleClassArchetype",
    "export_blender_package",
    "extract_blender_city_scene",
    "resample_vehicle_segment_c2",
    "resolve_vehicle_physical_spec",
    "select_hero_weaving_focus",
]
