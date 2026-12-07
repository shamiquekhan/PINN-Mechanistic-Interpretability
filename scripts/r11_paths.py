"""Shared path filters for R11 artifacts."""
from __future__ import annotations

import re
from pathlib import Path

_TAG_RE = re.compile(r"_(k\d+|layer\d+)$")


def is_confirmatory_report(path: Path) -> bool:
    name = path.parent.name
    if name.endswith("_repl") or name.endswith("_audit"):
        return False
    if name.startswith("allen_cahn_"):
        return False
    if _TAG_RE.search(name):
        return False
    return True


def confirmatory_reports(root: Path):
    return [p for p in sorted((root / "pinn").glob("*/report.json"))
            if is_confirmatory_report(p)]


def replication_reports(root: Path):
    return sorted((root / "pinn").glob("*_repl/report.json"))
