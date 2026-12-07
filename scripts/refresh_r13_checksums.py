#!/usr/bin/env python3
"""Refresh the R13 physics-fidelity checksums and manifest file list."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity"
SKIP = {"checksums.sha256", "manifest.json"}


def main() -> None:
    files = sorted(
        p for p in RUNS.rglob("*")
        if p.is_file() and p.name not in SKIP and "__pycache__" not in p.parts
    )
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}"
             for p in files]
    (RUNS / "checksums.sha256").write_text("\n".join(lines) + "\n")
    manifest = json.loads((RUNS / "manifest.json").read_text())
    manifest["files"] = [p.relative_to(ROOT).as_posix() for p in files]
    manifest["n_files"] = len(files)
    manifest["r13_5_3_2bcd"] = "matched replications: Burgers, Allen-Cahn, Poisson"
    (RUNS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(files)} checksums")


if __name__ == "__main__":
    main()
