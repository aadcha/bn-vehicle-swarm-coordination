"""Fair, zero-collision traffic control baselines running inside `nextgen.env.simulator`."""

from nextgen.baselines.idm import (
    HUMAN_NGSIM_IDM,
    IDMDriverEngine,
    IDMParams,
    MATCHED_AV_IDM,
    StepSpatialIndex,
    idm_following_accel,
    idm_free_accel,
    jerk_safe_follow_accel,
    jerk_safe_stop_accel,
    jerk_stopping_distance,
    load_human_ngsim_idm_params,
)
from nextgen.baselines.signals import (
    MatchedFixedSignalController,
    MatchedMaxPressureSignalController,
    RealisticHumanSignalController,
    build_valid_protected_signal_plan,
    with_valid_protected_signals,
)
from nextgen.baselines.unsignalized import (
    UnsignalizedFIFOManager,
    UnsignalizedYieldController,
)

__all__ = [
    "HUMAN_NGSIM_IDM",
    "IDMDriverEngine",
    "IDMParams",
    "MATCHED_AV_IDM",
    "MatchedFixedSignalController",
    "MatchedMaxPressureSignalController",
    "RealisticHumanSignalController",
    "StepSpatialIndex",
    "UnsignalizedFIFOManager",
    "UnsignalizedYieldController",
    "build_valid_protected_signal_plan",
    "idm_following_accel",
    "idm_free_accel",
    "jerk_safe_follow_accel",
    "jerk_safe_stop_accel",
    "jerk_stopping_distance",
    "load_human_ngsim_idm_params",
    "with_valid_protected_signals",
]
