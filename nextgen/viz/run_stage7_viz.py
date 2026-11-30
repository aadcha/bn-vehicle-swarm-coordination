#!/usr/bin/env python3
"""Backward-compatible CLI & re-export shim for `nextgen.viz.pipeline` and `nextgen.viz.manifest`."""

from __future__ import annotations

from nextgen.viz.clip_renderer import (
    _extract_named_qa_frames,
    render_single_clip_with_hud,
)
from nextgen.viz.manifest import (
    _assert_manifest_paths_portable,
    _check_reusable_blender_manifest,
    _load_dbn_snapshots_payload,
    _load_preregistered_trace_and_snapshots,
    _resolve_checkpoint_and_meta,
    _resolve_manifest_artifact_path,
    _to_repo_relative_path,
    _trace_binding_summary,
    _verify_reusable_blender_manifest,
)
from nextgen.viz.pipeline import (
    InspectingDBNCoordinator,
    _InspectingDBNCoordinator,
    _run_phase1_traced_episode,
    main,
    run_preregistered_viz_pipeline,
    run_stage7_pipeline,
    run_v22_preregistered_pipeline,
    run_viz_pipeline,
)

__all__ = [
    "InspectingDBNCoordinator",
    "_InspectingDBNCoordinator",
    "_assert_manifest_paths_portable",
    "_check_reusable_blender_manifest",
    "_extract_named_qa_frames",
    "_load_dbn_snapshots_payload",
    "_load_preregistered_trace_and_snapshots",
    "_resolve_checkpoint_and_meta",
    "_resolve_manifest_artifact_path",
    "_run_phase1_traced_episode",
    "_to_repo_relative_path",
    "_trace_binding_summary",
    "_verify_reusable_blender_manifest",
    "main",
    "render_single_clip_with_hud",
    "run_preregistered_viz_pipeline",
    "run_stage7_pipeline",
    "run_v22_preregistered_pipeline",
    "run_viz_pipeline",
]

if __name__ == "__main__":
    raise SystemExit(main())
