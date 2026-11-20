"""Stage 7 Unscripted Visual Verification, 2D Diagnostics, & Phase 2 Zero-Shot Pedestrian Suite."""

from nextgen.viz.blender_bridge import (
    BLENDER_BRIDGE_SCHEMA_VERSION,
    NextGenBlenderExportConfig,
    build_blender_city_scene,
    compose_split_screen_image,
    compose_split_screen_sequence,
    export_nextgen_blender_package,
    load_blender_render_engine,
    resample_pedestrian_track_c2,
    resample_vehicle_track_c2,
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
    "export_nextgen_blender_package",
    "load_blender_render_engine",
    "plot_fig1_upstream_weaving_spacetime",
    "plot_fig2_dbn_structure_and_posteriors",
    "plot_fig3_worst_case_clearance_audit",
    "plot_fig4_phase2_pedestrian_comparison",
    "resample_pedestrian_track_c2",
    "resample_vehicle_track_c2",
    "run_phase2_episode_with_audit",
    "run_phase2_zeroshot_benchmark",
    "select_peak_weaving_window",
    "select_synchronized_split_window",
    "verify_nextgen_package_fidelity",
]
