#!/usr/bin/env python3
"""Write a provenance manifest for one experiment artifact.

Usage:
    python scripts/write_experiment_manifest.py \
      --experiment-id r13_autograd_poisson_seed7 \
      --protocol r13 --status exploratory \
      --checkpoint runs/.../checkpoint.pt \
      --config configs/r13/poisson.yaml \
      --command "python -m experiments.r13_autograd_audit ..." \
      --output runs/r13_physics_fidelity/manifests/r13_autograd_poisson_seed7.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--status", choices=["exploratory", "confirmatory", "pilot"],
                   default="exploratory")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--command", default="")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    manifest = {
        "experiment_id": args.experiment_id,
        "protocol": args.protocol,
        "status": args.status,
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": args.command,
        "artifacts": [],
    }
    for label, path in (("checkpoint", args.checkpoint), ("config", args.config)):
        if path:
            f = Path(path)
            manifest[label] = {
                "path": str(f),
                "sha256": sha256(f) if f.exists() else None,
            }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
