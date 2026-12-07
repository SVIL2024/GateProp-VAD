"""Locate locally stored checkpoints, evaluation records, and figure inputs."""

import os
from pathlib import Path


def artifact_root(source_root: Path) -> Path:
    """Locate bundled reproducibility artifacts inside the code tree first, falling back to sibling artifacts."""
    configured = os.environ.get("GATEPROP_ARTIFACTS")
    if configured:
        return Path(configured).expanduser().resolve()
    local = source_root.resolve() / "artifacts"
    if local.is_dir():
        return local
    return source_root.resolve().parent / "artifacts"


def checkpoints_root(source_root: Path) -> Path:
    """Locate checkpoints inside the code tree first, falling back to sibling artifacts."""
    configured = os.environ.get("GATEPROP_CHECKPOINTS")
    if configured:
        return Path(configured).expanduser().resolve()
    local = source_root.resolve() / "checkpoints"
    if local.is_dir():
        return local
    return artifact_root(source_root) / "checkpoints"
