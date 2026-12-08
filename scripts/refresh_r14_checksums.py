#!/usr/bin/env python3
"""Refresh checksums and manifest for runs/r14_replication."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r14_replication"
SKIP = {"checksums.sha256", "manifest.json"}


def main() -> None:
    files = sorted(p for p in RUNS.rglob("*")
                   if p.is_file() and p.name not in SKIP
                   and "__pycache__" not in p.parts)
    (RUNS / "checksums.sha256").write_text(
        "\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  "
                  f"{p.relative_to(ROOT).as_posix()}" for p in files) + "\n")
    man_path = RUNS / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man.update({
        "campaign": "r14_replication",
        "r14_2_status": "burgers independent-checkpoint campaign",
        "files": [p.relative_to(ROOT).as_posix() for p in files],
        "n_files": len(files),
    })
    man_path.write_text(json.dumps(man, indent=2))
    print(f"wrote {len(files)} checksums")


if __name__ == "__main__":
    main()
