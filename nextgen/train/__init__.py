"""Unified v2.2 Neural DBN & Weaving Policy training and evaluation pipeline."""

from __future__ import annotations

import importlib
from typing import Any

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

__all__ = sorted(_DBN_EXPORTS | _POLICY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _DBN_EXPORTS:
        mod = importlib.import_module("nextgen.train.train_dbn")
        return getattr(mod, name)
    if name in _POLICY_EXPORTS:
        mod = importlib.import_module("nextgen.train.train_policy")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
