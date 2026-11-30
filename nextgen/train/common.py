"""Shared training utilities: seeding, portable paths, and verified checkpoint I/O."""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nextgen.data.dataset import file_sha256
from nextgen.policy.coordinator import resolve_artifact_path

logger = logging.getLogger(__name__)
_REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def to_portable_relpath(path: str | Path) -> str:
    """Convert path to a repo-relative POSIX string when inside the repository."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    resolved, root_resolved = p.resolve(), _REPO_ROOT.resolve()
    if resolved == root_resolved or root_resolved in resolved.parents:
        return resolved.relative_to(root_resolved).as_posix()
    return p.as_posix()


def seed_training(seed: int, *, num_threads: int = 4) -> None:
    """Set deterministic RNG seeds and CPU thread count for training runs."""
    torch.set_num_threads(int(num_threads))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))


def clone_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Detach and clone a module's state dict onto CPU for checkpoint snapshots."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def save_checkpoint(
    state_dict: Mapping[str, torch.Tensor], checkpoint_path: str | Path
) -> tuple[Path, str]:
    """Save a pure tensor state dict and return `(resolved_path, sha256)`."""
    ckpt_p = Path(checkpoint_path)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict), ckpt_p)
    return ckpt_p, file_sha256(ckpt_p)


def write_json_meta(meta: Mapping[str, Any], meta_path: str | Path) -> Path:
    """Write strict JSON metadata (no NaNs, deterministic key order)."""
    meta_p = Path(meta_path)
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(
        json.dumps(meta, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    return meta_p


def load_verified_checkpoint_meta(
    checkpoint_path: str | Path,
    meta_path: str | Path | None,
    *,
    config_key: str,
    expected_schema_version: str,
    verify_sha256: bool = True,
    label: str = "Checkpoint",
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Resolve checkpoint + JSON sidecar and enforce SHA-256 and schema integrity."""
    ckpt_p = resolve_artifact_path(checkpoint_path, must_exist=True)
    meta: dict[str, Any] = {}
    if meta_path is not None:
        meta_p = resolve_artifact_path(meta_path, must_exist=True)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if verify_sha256:
            expected = meta.get("checkpoint_sha256")
            if not expected:
                raise ValueError(
                    f"{label} meta {meta_p} missing required 'checkpoint_sha256' key."
                )
            actual = file_sha256(ckpt_p)
            if actual != str(expected):
                msg = (
                    f"{label} SHA-256 mismatch for {ckpt_p}: "
                    f"expected {expected}, got {actual}."
                )
                logger.error(msg)
                raise ValueError(msg)
    elif verify_sha256:
        raise ValueError(
            f"{label} loading with verify_sha256=True requires a valid meta_path."
        )

    cfg = meta.get(config_key, {})
    if cfg and "schema_version" in cfg and cfg["schema_version"] != expected_schema_version:
        msg = (
            f"Incompatible {label.lower()} schema_version={cfg['schema_version']!r} in {ckpt_p}; "
            f"expected {expected_schema_version!r}."
        )
        logger.error(msg)
        raise ValueError(msg)

    return ckpt_p, meta, cfg


__all__ = [
    "clone_state_dict",
    "load_verified_checkpoint_meta",
    "save_checkpoint",
    "seed_training",
    "to_portable_relpath",
    "write_json_meta",
]
