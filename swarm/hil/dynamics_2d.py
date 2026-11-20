"""200 Hz RK4 Nonlinear Dynamic Single-Track Vehicle Physics, Pacejka Tires, & Exact 2D OBB SAT (`v0.4.0` Step 5.1).

Grounded in peer-reviewed scaled & full-scale autonomous racing / urban dynamics literature:
- M. O'Kelly, H. Zheng, D. Karthik, and R. Mangharam, "F1TENTH: An Open-Source Evaluation
  Environment for Continuous Control and Reinforcement Learning", NeurIPS 2020 Competition &
  Demonstration Track (`f1tenth_gym`, UPenn Traxxas Slash 1:10 VESC platform).
- M. Althoff, M. Koschi, and S. Manzinger, "CommonRoad: Composable Benchmarks for Motion Planning
  on Roads", IEEE IV 2017 (Dynamic Single-Track `ST` & low-speed Kinematic Single-Track `KS` blend).
- H. B. Pacejka, *Tire and Vehicle Dynamics*, 3rd ed., Butterworth-Heinemann, 2012.

Implements:
1. 8-state continuous nonlinear dynamic single-track ODE (`[x, y, psi, v_x, v_y, r, delta_act, a_act]`)
   integrated at `200 Hz` (`dt_phys = 0.005 s`) via 4th-order Runge-Kutta (`RK4`), with smooth
   kinematic single-track blending below `|v_x| < 0.4 m/s` to eliminate standstill slip singularities.
2. Nonlinear Pacejka Magic-Formula front/rear lateral tire forces with genuine slip angles
   `(alpha_f, alpha_r)`, per-axle & total friction-ellipse saturation `sqrt(F_x^2 + F_y^2) <= mu m g`,
   first-order steering servo lag `tau_steer` (rate-clamped by `steer_rate_max`), and first-order
   drivetrain motor/brake lag `tau_motor`.
3. Exact `f1tenth_1_10` (`1:10` physical RC lab twin) and `fullscale_1_1` (`1:1` urban EV twin)
   parameterizations.
4. Vectorized exact 2D Oriented Bounding Box (`OBB`) Separating Axis Theorem (`SAT`) collision
   detection AND exact 2D Euclidean segment-to-segment minimum bumper clearance (`min_obb_clearance_m`).
5. Curvature- & friction-aware Stanley lateral + longitudinal path-tracking controller.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any, Final, Literal

import numpy as np

from ..logging_utils import ConfigValidationError, NumericalInvariantError, require_finite

GRAVITY_MPS2: Final[float] = 9.81
PHYSICS_DT_S: Final[float] = 0.005  # 200 Hz continuous RK4 integration step
ScalePlatformId = Literal["f1tenth_1_10", "fullscale_1_1"]


def wrap_angle_rad(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) into `(-pi, +pi]`."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class DynamicVehicleParams:
    """Complete physical rigid-body, Pacejka tire, & actuator lag parameters for a 2D vehicle."""

    platform_id: ScalePlatformId
    citation: str
    geometric_scale: float            # 0.1 for 1:10 F1TENTH, 1.0 for 1:1 full-scale
    length_m: float
    width_m: float
    lf_m: float                       # CG to front axle [m]
    lr_m: float                       # CG to rear axle [m]
    mass_kg: float
    iz_kgm2: float                    # Yaw moment of inertia [kg m^2]
    tau_steer_s: float                # First-order steering servo time constant [s]
    tau_motor_s: float                # First-order motor/brake time constant [s]
    steer_max_rad: float              # Mechanical steering lock |delta| <= steer_max_rad
    steer_rate_max_radps: float       # Servo slew rate |d(delta)/dt| <= steer_rate_max_radps
    accel_max_mps2: float
    decel_max_mps2: float             # Positive magnitude; min accel = -decel_max_mps2
    v_max_mps: float
    pacejka_b_f: float
    pacejka_c_f: float
    pacejka_d_peak_f: float
    pacejka_b_r: float
    pacejka_c_r: float
    pacejka_d_peak_r: float
    mocap_pos_std_m: float            # Position sensor noise std (OptiTrack MoCap or roadside radar)
    mocap_yaw_std_rad: float          # Heading sensor noise std
    mocap_vel_std_mps: float          # Speed measurement noise std
    stanley_k_e: float                # Cross-track error gain
    stanley_v_soft_mps: float         # Low-speed softening velocity in Stanley denominator

    @property
    def wheelbase_m(self) -> float:
        return self.lf_m + self.lr_m

    @property
    def cg_to_geom_center_m(self) -> float:
        """Longitudinal offset from CG to OBB geometric center `(lf - lr) / 2`."""
        return 0.5 * (self.lf_m - self.lr_m)

    def __post_init__(self) -> None:
        if min(
            self.geometric_scale,
            self.length_m,
            self.width_m,
            self.lf_m,
            self.lr_m,
            self.mass_kg,
            self.iz_kgm2,
            self.tau_steer_s,
            self.tau_motor_s,
            self.steer_max_rad,
            self.steer_rate_max_radps,
            self.accel_max_mps2,
            self.decel_max_mps2,
            self.v_max_mps,
        ) <= 0.0:
            raise ConfigValidationError(f"Non-positive physical parameter in {self.platform_id}.")
        if self.wheelbase_m >= self.length_m:
            raise ConfigValidationError(
                f"Wheelbase {self.wheelbase_m}m must be < body length {self.length_m}m."
            )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "wheelbase_m": self.wheelbase_m}


F1TENTH_1_10_PARAMS: Final[DynamicVehicleParams] = DynamicVehicleParams(
    platform_id="f1tenth_1_10",
    citation=(
        "M. O'Kelly et al., 'F1TENTH: An Open-Source Evaluation Environment for Continuous Control "
        "and Reinforcement Learning', NeurIPS 2020 (UPenn 1:10 Traxxas Slash 4x4 VESC + Hokuyo/MoCap)."
    ),
    geometric_scale=0.10,
    length_m=0.53,
    width_m=0.29,
    lf_m=0.15875,
    lr_m=0.17145,
    mass_kg=3.74,
    iz_kgm2=0.04712,
    tau_steer_s=0.045,
    tau_motor_s=0.065,
    steer_max_rad=0.4189,             # 24.0 deg
    steer_rate_max_radps=3.20,
    accel_max_mps2=3.50,
    decel_max_mps2=5.00,
    v_max_mps=2.60,
    pacejka_b_f=7.40,
    pacejka_c_f=1.25,
    pacejka_d_peak_f=1.05,
    pacejka_b_r=8.20,
    pacejka_c_r=1.25,
    pacejka_d_peak_r=1.08,
    mocap_pos_std_m=0.004,            # OptiTrack / Vicon indoor 1:10 MoCap ~4 mm std
    mocap_yaw_std_rad=0.005,
    mocap_vel_std_mps=0.025,
    stanley_k_e=2.40,
    stanley_v_soft_mps=0.35,
)

FULLSCALE_1_1_PARAMS: Final[DynamicVehicleParams] = DynamicVehicleParams(
    platform_id="fullscale_1_1",
    citation=(
        "M. Althoff et al., 'CommonRoad: Composable Benchmarks for Motion Planning on Roads', "
        "IEEE IV 2017 (Full-Scale Urban Passenger EV Dynamic Single-Track + Pacejka Magic Formula)."
    ),
    geometric_scale=1.00,
    length_m=4.72,
    width_m=1.85,
    lf_m=1.38,
    lr_m=1.49,
    mass_kg=1760.0,
    iz_kgm2=2850.0,
    tau_steer_s=0.12,
    tau_motor_s=0.16,
    steer_max_rad=0.6109,             # 35.0 deg
    steer_rate_max_radps=0.85,
    accel_max_mps2=2.60,
    decel_max_mps2=7.80,
    v_max_mps=15.65,
    pacejka_b_f=10.0,
    pacejka_c_f=1.30,
    pacejka_d_peak_f=1.00,
    pacejka_b_r=11.0,
    pacejka_c_r=1.30,
    pacejka_d_peak_r=1.02,
    mocap_pos_std_m=0.22,
    mocap_yaw_std_rad=0.02,
    mocap_vel_std_mps=0.18,
    stanley_k_e=1.85,
    stanley_v_soft_mps=1.20,
)

PLATFORM_PARAMS_REGISTRY: Final[dict[str, DynamicVehicleParams]] = {
    "f1tenth_1_10": F1TENTH_1_10_PARAMS,
    "fullscale_1_1": FULLSCALE_1_1_PARAMS,
}


# =============================================================================
# 1. Pacejka Tire Forces & 200 Hz RK4 Dynamic Single-Track Integrator
# =============================================================================


def compute_pacejka_axle_forces_batch(
    vx: np.ndarray,
    vy: np.ndarray,
    yaw_rate: np.ndarray,
    delta_act: np.ndarray,
    a_act: np.ndarray,
    params: DynamicVehicleParams,
    grip_mu: float,
    *,
    v_reg_mps: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute friction-ellipse-saturated `(Fx_total, Fy_f, Fy_r, alpha_f, alpha_r)` for `[N]` vehicles.

    Enforces per-axle and total combined friction-ellipse bounds:
    `sqrt(Fx_f^2 + Fy_f^2) <= mu * Fz_f`, `sqrt(Fx_r^2 + Fy_r^2) <= mu * Fz_r`, and therefore
    `sqrt(Fx_total^2 + (Fy_f + Fy_r)^2) <= mu * m * g` identically.
    """
    mu = max(0.05, float(grip_mu))
    wb = params.wheelbase_m
    fz_total = params.mass_kg * GRAVITY_MPS2
    fz_f = fz_total * (params.lr_m / wb)
    fz_r = fz_total * (params.lf_m / wb)

    vx_denom = np.maximum(np.abs(vx), v_reg_mps)
    alpha_f = delta_act - np.arctan2(vy + params.lf_m * yaw_rate, vx_denom)
    alpha_r = -np.arctan2(vy - params.lr_m * yaw_rate, vx_denom)

    df = mu * params.pacejka_d_peak_f * fz_f
    dr = mu * params.pacejka_d_peak_r * fz_r
    fy_f_raw = df * np.sin(params.pacejka_c_f * np.arctan(params.pacejka_b_f * alpha_f))
    fy_r_raw = dr * np.sin(params.pacejka_c_r * np.arctan(params.pacejka_b_r * alpha_r))

    # Longitudinal force demand split proportionally to static axle normal loads
    fx_dem = np.clip(params.mass_kg * a_act, -mu * fz_total, mu * fz_total)
    fx_f_raw = fx_dem * (params.lr_m / wb)
    fx_r_raw = fx_dem * (params.lf_m / wb)

    # Combined friction-ellipse saturation on front and rear axles
    fmax_f = mu * fz_f
    fmax_r = mu * fz_r
    norm_f = np.hypot(fx_f_raw, fy_f_raw)
    norm_r = np.hypot(fx_r_raw, fy_r_raw)
    scale_f = np.where(norm_f > fmax_f, fmax_f / np.maximum(norm_f, 1e-9), 1.0)
    scale_r = np.where(norm_r > fmax_r, fmax_r / np.maximum(norm_r, 1e-9), 1.0)

    fx_f = fx_f_raw * scale_f
    fy_f = fy_f_raw * scale_f
    fx_r = fx_r_raw * scale_r
    fy_r = fy_r_raw * scale_r
    fx_total = fx_f + fx_r

    return fx_total, fy_f, fy_r, alpha_f, alpha_r


def single_track_rhs_batch(
    state: np.ndarray,
    steer_cmd: np.ndarray,
    accel_cmd: np.ndarray,
    params: DynamicVehicleParams,
    grip_mu: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate continuous 8-state derivative `dx/dt [N, 8]` + slip angles `(alpha_f, alpha_r)`.

    State columns: `[0:x, 1:y, 2:psi, 3:v_x, 4:v_y, 5:r, 6:delta_act, 7:a_act]`.
    Smoothly blends Kinematic Single-Track (`|v_x| <= 0.15 m/s`) into full Nonlinear Pacejka
    Dynamic Single-Track (`|v_x| >= 0.55 m/s`) via C^1 cubic Hermite smoothstep around `0.35 m/s`.
    """
    psi = state[:, 2]
    vx = state[:, 3]
    vy = state[:, 4]
    r = state[:, 5]
    delta_act = np.clip(state[:, 6], -params.steer_max_rad, params.steer_max_rad)
    a_act = state[:, 7]

    d_cmd = np.clip(steer_cmd, -params.steer_max_rad, params.steer_max_rad)
    a_c = np.clip(accel_cmd, -params.decel_max_mps2, params.accel_max_mps2)

    d_delta = np.clip(
        (d_cmd - delta_act) / params.tau_steer_s,
        -params.steer_rate_max_radps,
        params.steer_rate_max_radps,
    )
    d_a = (a_c - a_act) / params.tau_motor_s

    v_reg = 0.12 if params.geometric_scale < 0.5 else 0.35
    fx_tot, fy_f, fy_r, alpha_f, alpha_r = compute_pacejka_axle_forces_batch(
        vx,
        vy,
        r,
        delta_act,
        a_act,
        params,
        grip_mu,
        v_reg_mps=v_reg,
    )

    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    cos_d = np.cos(delta_act)
    sin_d = np.sin(delta_act)

    # Dynamic single-track RHS
    dx_dyn = vx * cos_psi - vy * sin_psi
    dy_dyn = vx * sin_psi + vy * cos_psi
    dpsi_dyn = r
    dvx_dyn = (fx_tot - fy_f * sin_d) / params.mass_kg + vy * r
    dvy_dyn = (fy_r + fy_f * cos_d) / params.mass_kg - vx * r
    dr_dyn = (params.lf_m * fy_f * cos_d - params.lr_m * fy_r) / params.iz_kgm2

    # Low-speed kinematic single-track RHS (prevents slip singularity near v_x -> 0)
    wb = params.wheelbase_m
    beta = np.arctan((params.lr_m / wb) * np.tan(delta_act))
    r_kin = (vx * np.cos(beta) / wb) * np.tan(delta_act)
    vy_kin = vx * np.tan(beta)
    dx_kin = vx * np.cos(psi + beta)
    dy_kin = vx * np.sin(psi + beta)
    dpsi_kin = r_kin
    dvx_kin = fx_tot / params.mass_kg
    tau_relax = 0.04
    dvy_kin = (vy_kin - vy) / tau_relax
    dr_kin = (r_kin - r) / tau_relax

    # Smoothstep blend centered below 0.4 m/s (scaled appropriately for 1:10 vs 1:1)
    v_lo = 0.12 if params.geometric_scale < 0.5 else 0.18
    v_hi = 0.40 if params.geometric_scale < 0.5 else 0.55
    s_raw = np.clip((np.abs(vx) - v_lo) / (v_hi - v_lo), 0.0, 1.0)
    w_dyn = s_raw * s_raw * (3.0 - 2.0 * s_raw)

    # Zero-out pure standstill slip angle reporting when |v_x| < 0.05 m/s
    moving_mask = np.abs(vx) >= 0.05
    alpha_f_eff = np.where(moving_mask, alpha_f * w_dyn, 0.0)
    alpha_r_eff = np.where(moving_mask, alpha_r * w_dyn, 0.0)

    deriv = np.empty_like(state)
    deriv[:, 0] = w_dyn * dx_dyn + (1.0 - w_dyn) * dx_kin
    deriv[:, 1] = w_dyn * dy_dyn + (1.0 - w_dyn) * dy_kin
    deriv[:, 2] = w_dyn * dpsi_dyn + (1.0 - w_dyn) * dpsi_kin
    deriv[:, 3] = w_dyn * dvx_dyn + (1.0 - w_dyn) * dvx_kin
    deriv[:, 4] = w_dyn * dvy_dyn + (1.0 - w_dyn) * dvy_kin
    deriv[:, 5] = w_dyn * dr_dyn + (1.0 - w_dyn) * dr_kin
    deriv[:, 6] = d_delta
    deriv[:, 7] = d_a
    return deriv, alpha_f_eff, alpha_r_eff


def step_rk4_single_track_batch(
    state: np.ndarray,
    steer_cmd: np.ndarray,
    accel_cmd: np.ndarray,
    params: DynamicVehicleParams,
    grip_mu: float,
    dt_s: float = PHYSICS_DT_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance `[N, 8]` vehicles by one `dt_s` (`0.005 s` = `200 Hz`) RK4 step.

    Returns `(next_state [N, 8], peak_abs_slip_rad [N])`.
    """
    if state.shape[0] == 0:
        return state.copy(), np.zeros((0,), dtype=np.float64)

    k1, af1, ar1 = single_track_rhs_batch(state, steer_cmd, accel_cmd, params, grip_mu)
    k2, af2, ar2 = single_track_rhs_batch(state + 0.5 * dt_s * k1, steer_cmd, accel_cmd, params, grip_mu)
    k3, af3, ar3 = single_track_rhs_batch(state + 0.5 * dt_s * k2, steer_cmd, accel_cmd, params, grip_mu)
    k4, af4, ar4 = single_track_rhs_batch(state + dt_s * k3, steer_cmd, accel_cmd, params, grip_mu)

    nxt = state + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    nxt[:, 2] = wrap_angle_rad(nxt[:, 2])
    nxt[:, 6] = np.clip(nxt[:, 6], -params.steer_max_rad, params.steer_max_rad)
    nxt[:, 7] = np.clip(nxt[:, 7], -params.decel_max_mps2, params.accel_max_mps2)

    # Non-reversing brake stop guard: braking cannot make a forward vehicle roll backward
    stopped = nxt[:, 3] <= 0.0
    nxt[:, 3] = np.clip(nxt[:, 3], 0.0, 1.35 * params.v_max_mps)
    nxt[:, 4] = np.where(stopped, 0.0, nxt[:, 4])
    nxt[:, 5] = np.where(stopped, 0.0, nxt[:, 5])
    nxt[:, 7] = np.where(stopped & (accel_cmd <= 0.0), np.maximum(0.0, nxt[:, 7]), nxt[:, 7])

    require_finite(nxt, "step_rk4_single_track_batch.next_state")

    peak_slip = np.maximum.reduce(
        [
            np.abs(af1),
            np.abs(ar1),
            np.abs(af2),
            np.abs(ar2),
            np.abs(af3),
            np.abs(ar3),
            np.abs(af4),
            np.abs(ar4),
        ]
    )
    return nxt, peak_slip


# =============================================================================
# 2. Exact 2D Oriented Bounding Box (OBB) SAT Collision & Euclidean Clearance
# =============================================================================


def obb_corners_from_poses(
    centers_xy: np.ndarray,
    yaws_rad: np.ndarray,
    lengths_m: np.ndarray,
    widths_m: np.ndarray,
) -> np.ndarray:
    """Compute CCW 2D OBB corners `[N, 4, 2]` around geometric `centers_xy [N, 2]`."""
    hl = 0.5 * lengths_m
    hw = 0.5 * widths_m
    c = np.cos(yaws_rad)
    s = np.sin(yaws_rad)
    # Unit longitudinal u = (cos, sin), unit left normal v = (-sin, cos)
    ux, uy = c, s
    vx, vy = -s, c

    # 4 CCW corners: (+hl, +hw), (-hl, +hw), (-hl, -hw), (+hl, -hw)
    signs_l = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)[None, :]
    signs_w = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)[None, :]

    cx = centers_xy[:, 0:1] + signs_l * (hl * ux)[:, None] + signs_w * (hw * vx)[:, None]
    cy = centers_xy[:, 1:2] + signs_l * (hl * uy)[:, None] + signs_w * (hw * vy)[:, None]
    return np.stack([cx, cy], axis=-1)


def _point_to_segment_dist_sq(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-15:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    qx = ax + t * abx
    qy = ay + t * aby
    return (px - qx) ** 2 + (py - qy) ** 2


def exact_obb_pair_signed_distance(
    center_a: tuple[float, float],
    yaw_a: float,
    len_a: float,
    wid_a: float,
    center_b: tuple[float, float],
    yaw_b: float,
    len_b: float,
    wid_b: float,
) -> tuple[bool, float]:
    """Exact 2D OBB Separating Axis Theorem (`SAT`) collision & Euclidean signed distance.

    Returns `(is_colliding, signed_distance_m)`:
    - If colliding/overlapping: `(True, -penetration_depth_m <= 0.0)`.
    - If separated: `(False, exact_euclidean_bumper_clearance_m > 0.0)`.
    """
    ca = np.array([[center_a[0], center_a[1]]], dtype=np.float64)
    cb = np.array([[center_b[0], center_b[1]]], dtype=np.float64)
    corners_a = obb_corners_from_poses(ca, np.array([yaw_a]), np.array([len_a]), np.array([wid_a]))[0]
    corners_b = obb_corners_from_poses(cb, np.array([yaw_b]), np.array([len_b]), np.array([wid_b]))[0]

    ca_cos, sa_sin = math.cos(yaw_a), math.sin(yaw_a)
    cb_cos, sb_sin = math.cos(yaw_b), math.sin(yaw_b)
    axes = (
        (ca_cos, sa_sin),
        (-sa_sin, ca_cos),
        (cb_cos, sb_sin),
        (-sb_sin, cb_cos),
    )

    min_overlap = float("inf")
    for ax_x, ax_y in axes:
        proj_a = corners_a[:, 0] * ax_x + corners_a[:, 1] * ax_y
        proj_b = corners_b[:, 0] * ax_x + corners_b[:, 1] * ax_y
        gap = max(float(proj_a.min() - proj_b.max()), float(proj_b.min() - proj_a.max()))
        if gap > 0.0:
            # Separated! Compute exact 2D Euclidean distance between the two convex 4-gons
            best_d2 = float("inf")
            for i in range(4):
                p_ax, p_ay = float(corners_a[i, 0]), float(corners_a[i, 1])
                p_bx, p_by = float(corners_b[i, 0]), float(corners_b[i, 1])
                for j in range(4):
                    j2 = (j + 1) & 3
                    d2_ab = _point_to_segment_dist_sq(
                        p_ax,
                        p_ay,
                        float(corners_b[j, 0]),
                        float(corners_b[j, 1]),
                        float(corners_b[j2, 0]),
                        float(corners_b[j2, 1]),
                    )
                    if d2_ab < best_d2:
                        best_d2 = d2_ab
                    d2_ba = _point_to_segment_dist_sq(
                        p_bx,
                        p_by,
                        float(corners_a[j, 0]),
                        float(corners_a[j, 1]),
                        float(corners_a[j2, 0]),
                        float(corners_a[j2, 1]),
                    )
                    if d2_ba < best_d2:
                        best_d2 = d2_ba
            return False, math.sqrt(max(0.0, best_d2))

        overlap = min(float(proj_a.max()), float(proj_b.max())) - max(
            float(proj_a.min()), float(proj_b.min())
        )
        if overlap < min_overlap:
            min_overlap = overlap

    return True, -max(0.0, min_overlap)


def evaluate_fleet_obb_clearance_and_collisions(
    cg_xy: np.ndarray,
    yaws_rad: np.ndarray,
    params: DynamicVehicleParams,
    veh_ids: Sequence[str],
) -> tuple[float, set[tuple[str, str]]]:
    """Evaluate exact 2D OBB SAT across all active pairs at a `200 Hz` physics sub-step."""
    n = int(cg_xy.shape[0])
    if n < 2:
        return float("inf"), set()

    # Shift from CG to geometric center of vehicle rectangle
    shift = params.cg_to_geom_center_m
    geom_x = cg_xy[:, 0] + shift * np.cos(yaws_rad)
    geom_y = cg_xy[:, 1] + shift * np.sin(yaws_rad)
    diag_bound = math.hypot(params.length_m, params.width_m) + 12.0 * params.geometric_scale

    min_clearance = float("inf")
    colliding_pairs: set[tuple[str, str]] = set()

    for i in range(n - 1):
        xi, yi, psi_i = float(geom_x[i]), float(geom_y[i]), float(yaws_rad[i])
        for j in range(i + 1, n):
            xj, yj, psi_j = float(geom_x[j]), float(geom_y[j]), float(yaws_rad[j])
            center_dist = math.hypot(xj - xi, yj - yi)
            if center_dist > diag_bound and center_dist - diag_bound >= min_clearance:
                continue
            is_coll, signed_d = exact_obb_pair_signed_distance(
                (xi, yi),
                psi_i,
                params.length_m,
                params.width_m,
                (xj, yj),
                psi_j,
                params.length_m,
                params.width_m,
            )
            if signed_d < min_clearance:
                min_clearance = signed_d
            if is_coll:
                pair = (veh_ids[i], veh_ids[j]) if veh_ids[i] < veh_ids[j] else (veh_ids[j], veh_ids[i])
                colliding_pairs.add(pair)

    return min_clearance, colliding_pairs


# =============================================================================
# 3. Smooth Reference Path & Curvature-Aware Stanley Path-Tracking Controller
# =============================================================================


@dataclass(frozen=True)
class ReferencePolylinePath:
    """Arc-length parameterized 2D lane-centerline trajectory `[approach -> :J spline -> exit]`."""

    path_id: str
    route_edges: tuple[str, ...]
    corridor_ids: tuple[str, ...]
    approach_end_s_m: float
    junction_exit_s_m: float
    junction_id: str
    total_length_m: float
    s_grid_m: np.ndarray               # float64 [K] strictly increasing from 0 to total_length_m
    xy_grid_m: np.ndarray              # float64 [K, 2]
    yaw_grid_rad: np.ndarray           # float64 [K]
    curvature_grid_inv_m: np.ndarray   # float64 [K] signed curvature d(psi)/ds


def build_reference_polyline_path(
    *,
    path_id: str,
    route_edges: tuple[str, ...],
    corridor_ids: tuple[str, ...],
    junction_id: str,
    approach_pts: Sequence[tuple[float, float]],
    internal_pts: Sequence[tuple[float, float]],
    exit_pts: Sequence[tuple[float, float]],
    resample_ds_m: float = 0.05,
) -> ReferencePolylinePath:
    """Build dense C^1-smoothed arc-length reference polyline with curvature profile."""
    raw_pts: list[tuple[float, float]] = []
    seg_tags: list[int] = []  # 0=approach, 1=junction, 2=exit
    for tag, seq in ((0, approach_pts), (1, internal_pts), (2, exit_pts)):
        for px, py in seq:
            if not raw_pts or math.hypot(px - raw_pts[-1][0], py - raw_pts[-1][1]) >= 1e-4:
                raw_pts.append((float(px), float(py)))
                seg_tags.append(tag)

    if len(raw_pts) < 3:
        raise ConfigValidationError(f"ReferencePolylinePath {path_id!r} requires >= 3 distinct points.")

    xy_raw = np.asarray(raw_pts, dtype=np.float64)
    diffs = np.diff(xy_raw, axis=0)
    ds_raw = np.hypot(diffs[:, 0], diffs[:, 1])
    s_raw = np.concatenate([[0.0], np.cumsum(ds_raw)])
    total_len = float(s_raw[-1])

    app_indices = [i for i, t in enumerate(seg_tags) if t == 0]
    junc_indices = [i for i, t in enumerate(seg_tags) if t <= 1]
    approach_end_s = float(s_raw[app_indices[-1]]) if app_indices else 0.35 * total_len
    junc_exit_s = float(s_raw[junc_indices[-1]]) if junc_indices else 0.65 * total_len

    n_samples = max(32, int(math.ceil(total_len / max(0.01, resample_ds_m))) + 1)
    s_grid = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
    x_grid = np.interp(s_grid, s_raw, xy_raw[:, 0])
    y_grid = np.interp(s_grid, s_raw, xy_raw[:, 1])

    # Light Gaussian-like 5-tap smoothing around internal junction corners for C^1 curvature continuity
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    if n_samples > 10:
        x_pad = np.pad(x_grid, (2, 2), mode="edge")
        y_pad = np.pad(y_grid, (2, 2), mode="edge")
        x_grid = np.convolve(x_pad, kernel, mode="valid")
        y_grid = np.convolve(y_pad, kernel, mode="valid")

    dx = np.gradient(x_grid, s_grid)
    dy = np.gradient(y_grid, s_grid)
    yaw_grid = np.arctan2(dy, dx)
    yaw_unwrap = np.unwrap(yaw_grid)
    curv_grid = np.gradient(yaw_unwrap, s_grid)

    return ReferencePolylinePath(
        path_id=path_id,
        route_edges=route_edges,
        corridor_ids=corridor_ids,
        approach_end_s_m=approach_end_s,
        junction_exit_s_m=junc_exit_s,
        junction_id=junction_id,
        total_length_m=total_len,
        s_grid_m=s_grid,
        xy_grid_m=np.stack([x_grid, y_grid], axis=-1),
        yaw_grid_rad=wrap_angle_rad(yaw_grid),  # type: ignore[arg-type]
        curvature_grid_inv_m=curv_grid,
    )


def project_pose_onto_path(
    path: ReferencePolylinePath,
    x_m: float,
    y_m: float,
    hint_s_m: float | None = None,
) -> tuple[float, float, float, float]:
    """Project `(x_m, y_m)` onto `path`, returning `(s_proj, e_lat, path_yaw, curv)`."""
    n_pts = int(path.s_grid_m.shape[0])
    if hint_s_m is None:
        i0 = 0
        i1 = n_pts
    else:
        ds = float(path.s_grid_m[1] - path.s_grid_m[0])
        win_m = max(3.5, 25.0 * ds)
        i_center = int(np.clip(round(hint_s_m / max(ds, 1e-6)), 0, n_pts - 1))
        half_w = max(8, int(math.ceil(win_m / max(ds, 1e-6))))
        i0 = max(0, i_center - half_w)
        i1 = min(n_pts, i_center + half_w + 1)

    sub_xy = path.xy_grid_m[i0:i1]
    d2 = (sub_xy[:, 0] - x_m) ** 2 + (sub_xy[:, 1] - y_m) ** 2
    best_local = int(np.argmin(d2))
    idx = i0 + best_local

    s_p = float(path.s_grid_m[idx])
    px, py = float(path.xy_grid_m[idx, 0]), float(path.xy_grid_m[idx, 1])
    p_yaw = float(path.yaw_grid_rad[idx])
    curv = float(path.curvature_grid_inv_m[idx])

    # Signed lateral error: positive when vehicle lies to the RIGHT of path tangent, requiring +left steer
    nx_left = -math.sin(p_yaw)
    ny_left = math.cos(p_yaw)
    lat_left = (x_m - px) * nx_left + (y_m - py) * ny_left
    e_lat = -lat_left
    return s_p, e_lat, p_yaw, curv


def compute_stanley_and_speed_tracking_cmd(
    *,
    path: ReferencePolylinePath,
    state_row: np.ndarray,
    hint_s_m: float,
    target_speed_mps: float,
    params: DynamicVehicleParams,
    grip_mu: float,
) -> tuple[float, float, float]:
    """Compute `(steer_cmd_rad, accel_cmd_mps2, front_axle_s_m)` via Stanley + curvature speed cap."""
    psi = float(state_row[2])
    vx = float(max(0.0, state_row[3]))

    # Stanley measures cross-track error at the front axle!
    fx = float(state_row[0]) + params.lf_m * math.cos(psi)
    fy = float(state_row[1]) + params.lf_m * math.sin(psi)
    s_front, e_lat, path_yaw, curv_now = project_pose_onto_path(path, fx, fy, hint_s_m + params.lf_m)

    # Continuous friction-circle braking-to-corner speed envelope over upcoming lookahead horizon
    mu_eff = max(0.15, float(grip_mu))
    a_prebrake = 0.50 * mu_eff * GRAVITY_MPS2
    look_m = max(3.0 * params.length_m, (vx * vx) / (2.0 * max(0.4, a_prebrake)) + 2.0 * params.length_m)
    ds = float(path.s_grid_m[1] - path.s_grid_m[0])
    i_now = int(np.clip(round(s_front / max(ds, 1e-6)), 0, path.s_grid_m.shape[0] - 1))
    i_end = min(int(path.s_grid_m.shape[0]), i_now + max(4, int(math.ceil(look_m / max(ds, 1e-6)))))
    lead_curv = float(path.curvature_grid_inv_m[min(i_now + 3, path.s_grid_m.shape[0] - 1)])

    heading_err = float(wrap_angle_rad(path_yaw - psi))
    stanley_term = math.atan2(params.stanley_k_e * e_lat, params.stanley_v_soft_mps + vx)
    ff_curv_term = math.atan(params.wheelbase_m * (0.5 * curv_now + 0.5 * lead_curv))
    steer_cmd = float(
        np.clip(heading_err + stanley_term + ff_curv_term, -params.steer_max_rad, params.steer_max_rad)
    )

    curv_slice = np.abs(path.curvature_grid_inv_m[i_now:i_end])
    if curv_slice.size > 0 and float(np.max(curv_slice)) > 1e-3:
        ds_ahead = np.maximum(0.0, path.s_grid_m[i_now:i_end] - s_front - 0.30 * vx)
        v_apex_sq = (0.52 * mu_eff * GRAVITY_MPS2) / np.maximum(curv_slice, 1e-4)
        v_allow_sq = v_apex_sq + 2.0 * a_prebrake * ds_ahead
        v_curve_cap = float(math.sqrt(max(0.04, float(np.min(v_allow_sq)))))
    else:
        v_curve_cap = params.v_max_mps

    v_ref = min(float(max(0.0, target_speed_mps)), params.v_max_mps, v_curve_cap)
    kp_v = 3.2 if params.geometric_scale < 0.5 else 1.85
    if v_ref <= 0.03 and vx < 0.25:
        accel_cmd = -0.65 * params.decel_max_mps2
    else:
        accel_cmd = kp_v * (v_ref - vx)
    accel_cmd = float(np.clip(accel_cmd, -params.decel_max_mps2, params.accel_max_mps2))

    s_cg = max(0.0, s_front - params.lf_m)
    return steer_cmd, accel_cmd, s_cg


__all__ = [
    "DynamicVehicleParams",
    "F1TENTH_1_10_PARAMS",
    "FULLSCALE_1_1_PARAMS",
    "GRAVITY_MPS2",
    "PHYSICS_DT_S",
    "PLATFORM_PARAMS_REGISTRY",
    "ReferencePolylinePath",
    "ScalePlatformId",
    "build_reference_polyline_path",
    "compute_pacejka_axle_forces_batch",
    "compute_stanley_and_speed_tracking_cmd",
    "evaluate_fleet_obb_clearance_and_collisions",
    "exact_obb_pair_signed_distance",
    "obb_corners_from_poses",
    "project_pose_onto_path",
    "single_track_rhs_batch",
    "step_rk4_single_track_batch",
    "wrap_angle_rad",
]
