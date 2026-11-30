"""Neural DBN and weaving policy training and evaluation pipeline."""

from __future__ import annotations

import importlib
from typing import Any

_COMMON_EXPORTS = {
    "clone_state_dict",
    "load_verified_checkpoint_meta",
    "save_checkpoint",
    "seed_training",
    "to_portable_relpath",
    "write_json_meta",
}

_DBN_EXPORTS = {
    "EpisodePlanItem",
    "LossWeights",
    "compute_ece",
    "compute_junction_step_loss",
    "evaluate_dbn_all_regimes",
    "evaluate_dbn_model",
    "generate_v22_datasets",
    "load_trained_dbn",
    "load_v22_datasets",
    "train_dbn",
}

_POLICY_EXPORTS = {
    "PolicyEvalSpec",
    "RewardConfig",
    "compute_action_l1_delta",
    "evaluate_policy_suite",
    "load_trained_policy",
    "make_split_episode",
    "train_policy_v22",
}

__all__ = sorted(_COMMON_EXPORTS | _DBN_EXPORTS | _POLICY_EXPORTS)


def __getattr__(name: str) -> Any:
    # Lazy re-exports avoid importing heavy torch training modules on `python -m nextgen.train.*`
    if name in _COMMON_EXPORTS:
        return getattr(importlib.import_module("nextgen.train.common"), name)
    if name in _DBN_EXPORTS:
        return getattr(importlib.import_module("nextgen.train.train_dbn"), name)
    if name in _POLICY_EXPORTS:
        return getattr(importlib.import_module("nextgen.train.train_policy"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
