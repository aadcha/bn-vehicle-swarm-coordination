"""Neural DBN probabilistic training and evaluation pipeline."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "LossWeights",
    "compute_ece",
    "compute_junction_step_loss",
    "evaluate_dbn_model",
    "load_trained_dbn",
    "train_dbn",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = importlib.import_module("nextgen.train.train_dbn")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
