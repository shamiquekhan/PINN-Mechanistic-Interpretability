"""Shared output guard for audit, verification and provenance utilities.

The default for these tools is to report to stdout.  A write requires an
explicit output path and must never overwrite a frozen evidence file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FROZEN_ROOTS = (
    "runs/r11_causal_alignment",
    "runs/r12_fidelity",
    "runs/r13_physics_fidelity",
    "runs/r14_replication",
    "data",
    "paper/main.tex",
    "paper/sections",
    "paper/references.bib",
)

PROTECTED_FILES = (
    "runs/r13_physics_fidelity/checksums.sha256",
    "runs/r13_physics_fidelity/manifest.json",
    "runs/r14_replication/checksums.sha256",
    "runs/r14_replication/manifest.json",
    "runs/r14_replication/audits/repository_state.json",
    "runs/r14_replication/audits/checkpoint_inventory.json",
    "runs/r14_replication/audits/r14_4_checkpoint_readiness.json",
    "runs/r14_replication/audits/r14_7_readiness.json",
    "runs/r14_replication/configs/allen_cahn_fourier_seed11_train_config.json",
    "runs/r14_replication/configs/allen_cahn_fourier_seed22_train_config.json",
    "publication/dependency_versions.csv",
)


class ProtectedPathError(RuntimeError):
    """Raised when a utility would overwrite frozen or protected evidence."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(root: Path, output: str | Path) -> Path:
    path = Path(output).expanduser()
    if not path.is_absolute():
        path = Path(root) / path
    return path.resolve()


def _relative_to_root(root: Path, path: Path) -> str | None:
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def is_protected(root: Path, path: str | Path) -> bool:
    """Return True when *path* is frozen evidence or a protected manifest.

    New candidate files under a frozen audit directory are allowed; existing
    files under a frozen root are never writable.
    """
    resolved = _resolve(root, path)
    rel = _relative_to_root(root, resolved)
    if rel is None:
        return False
    if rel in PROTECTED_FILES:
        return True
    if resolved.exists() and any(
            rel == frozen or rel.startswith(frozen + "/")
            for frozen in FROZEN_ROOTS):
        return True
    return False


def prepare_output(root: Path, output: str | Path, *, force: bool = False) -> Path:
    """Validate an explicit output path and create its parent directory."""
    resolved = _resolve(root, output)
    if resolved.exists():
        if is_protected(root, resolved):
            raise ProtectedPathError(
                f"refusing to overwrite protected evidence: {resolved}")
        if not force:
            raise FileExistsError(
                f"refusing to overwrite existing output without --force: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json(root: Path, output: str | Path, data: Any, *,
               force: bool = False, indent: int = 2) -> Path:
    path = prepare_output(root, output, force=force)
    path.write_text(json.dumps(data, indent=indent, default=float) + "\n")
    return path


def write_text(root: Path, output: str | Path, text: str, *,
               force: bool = False) -> Path:
    path = prepare_output(root, output, force=force)
    path.write_text(text)
    return path
