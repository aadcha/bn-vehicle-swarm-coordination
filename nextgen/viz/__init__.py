"""Unscripted 3D Blender visualization bridge, 300-DPI 2D diagnostics, and pedestrian benchmark suite."""

from __future__ import annotations

import importlib
from typing import Any

from nextgen.viz.blender_bridge import (
    BLENDER_BRIDGE_SCHEMA_VERSION,
    NextGenBlenderExportConfig,
    build_blender_city_scene,
    compose_split_screen_image,
    compose_split_screen_sequence,
    compute_live_trace_hud_timeline,
    export_nextgen_blender_package,
    load_blender_render_engine,
    overlay_single_view_hud_image,
    overlay_single_view_hud_sequence,
    resample_pedestrian_track_c2,
    resample_vehicle_track_c2,
    select_city_corridor_window,
    select_peak_weaving_window,
    select_synchronized_split_window,
    verify_nextgen_package_fidelity,
)
from nextgen.viz.diagnostics_2d import (
    plot_fig1_upstream_weaving_spacetime,
    plot_fig2_dbn_structure_and_posteriors,
    plot_fig3_worst_case_clearance_audit,
    plot_fig4_phase2_pedestrian_comparison,
)
from nextgen.viz.phase2_zeroshot import (
    Phase2ZeroShotConfig,
    SignalPedestrianYieldWrapper,
    run_phase2_episode_with_audit,
    run_phase2_zeroshot_benchmark,
)

# Lazily exported to avoid eagerly importing `nextgen.viz.pipeline` before `python -m nextgen.viz.pipeline`
_PIPELINE_EXPORTS = frozenset(
    {
        "InspectingDBNCoordinator",
        "run_preregistered_viz_pipeline",
        "run_viz_pipeline",
    }
)

__all__ = [
    "BLENDER_BRIDGE_SCHEMA_VERSION",
    "InspectingDBNCoordinator",
    "NextGenBlenderExportConfig",
    "Phase2ZeroShotConfig",
    "SignalPedestrianYieldWrapper",
    "build_blender_city_scene",
    "compose_split_screen_image",
    "compose_split_screen_sequence",
    "compute_live_trace_hud_timeline",
    "export_nextgen_blender_package",
    "load_blender_render_engine",
    "overlay_single_view_hud_image",
    "overlay_single_view_hud_sequence",
    "plot_fig1_upstream_weaving_spacetime",
    "plot_fig2_dbn_structure_and_posteriors",
    "plot_fig3_worst_case_clearance_audit",
    "plot_fig4_phase2_pedestrian_comparison",
    "resample_pedestrian_track_c2",
    "resample_vehicle_track_c2",
    "run_phase2_episode_with_audit",
    "run_phase2_zeroshot_benchmark",
    "run_preregistered_viz_pipeline",
    "run_viz_pipeline",
    "select_city_corridor_window",
    "select_peak_weaving_window",
    "select_synchronized_split_window",
    "verify_nextgen_package_fidelity",
]


def __getattr__(name: str) -> Any:
    if name in _PIPELINE_EXPORTS:
        mod = importlib.import_module("nextgen.viz.pipeline")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
