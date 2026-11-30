"""Unscripted 3D Blender visualization bridge, 300-DPI 2D diagnostics, and pedestrian benchmark suite."""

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

__all__ = [
    "BLENDER_BRIDGE_SCHEMA_VERSION",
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
    "select_city_corridor_window",
    "select_peak_weaving_window",
    "select_synchronized_split_window",
    "verify_nextgen_package_fidelity",
]
