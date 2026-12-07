#!/usr/bin/env python3
"""Capture the experiment environment as machine-readable JSON."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "r13_physics_fidelity" / "manifests" / "environment.json"


def cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True,
                                       stderr=subprocess.DEVNULL).strip().splitlines()[0]
    except Exception:
        return None


def main():
    import torch
    import numpy
    import scipy
    import sklearn

    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": cmd("git rev-parse HEAD"),
        "git_status": cmd("git status --porcelain"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "gpu": cmd("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
        "uv": cmd("uv --version"),
        "bun": cmd("$HOME/.bun/bin/bun --version"),
        "repowise": cmd("repowise --version"),
        "opencode": cmd("opencode --version"),
        "gstack_git": cmd("git -C ~/src/gstack rev-parse HEAD"),
        "aas_git": cmd("git -C ~/src/agentic-awesome-skills rev-parse HEAD"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(env, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
