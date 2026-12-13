#!/usr/bin/env python3
"""Write the R15.6 analysis manifest over every committed artifact.

The manifest covers the endpoint analysis, the diagnostics, the table
generator and every per-run diagnostic JSON. The local ``canonical_work/``
symlink mirror is a regeneration workspace and is excluded; its receipt is
``canonical_reproduction.json``.

Run after ``recompute_endpoints.py``, ``evaluate_diagnostics.py``,
``summarize_diagnostics.py`` and ``make_tables.py``.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXCLUDE_DIRS = {"canonical_work", "__pycache__"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.name == "manifest.csv":
            continue
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        rows.append({
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        })
    with (OUT / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "sha256", "bytes"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} manifest entries to {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
