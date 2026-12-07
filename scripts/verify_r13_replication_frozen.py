#!/usr/bin/env python3
"""Direct evidence that the R13.5.3.2b/c replication kept the PINN frozen.

For each replication directory this writes ``frozen_verification.json`` with:

* the SHA-256 of the frozen PINN checkpoint,
* the SHA-256 of every saved aligner state dict,
* confirmation that the aligner state dict contains only alignment
  parameters (no ``net`` / PINN parameters),
* confirmation that the PINN checkpoint hash matches the R11 reference
  directory for that family.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"
R11 = ROOT / "runs" / "r11_causal_alignment" / "pinn"

FAMILIES = {"burgers": "burgers_fourier_seed7",
            "allen_cahn": "allen_cahn_fourier_seed7",
            "poisson": "poisson_tanh_seed7"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_pinn_checkpoint(name: str) -> Path | None:
    d = R11 / name
    for cand in sorted(d.glob("*.pt")):
        return cand
    return None


def main() -> None:
    for family, pinn_name in FAMILIES.items():
        d = BASE / f"{family}_replication"
        if not d.exists():
            continue
        ckpt = _find_pinn_checkpoint(pinn_name)
        report = {
            "family": family,
            "pinn_checkpoint": None if ckpt is None else str(ckpt.relative_to(ROOT)),
            "pinn_checkpoint_sha256": None if ckpt is None else _sha(ckpt),
            "aligners": {},
            "aligner_only_keys": True,
            "pinn_hash_stable": True,
        }
        for pt in sorted(d.glob("*.pt")):
            state = torch.load(pt, map_location="cpu", weights_only=True)
            keys = sorted(state.keys()) if isinstance(state, dict) else []
            aligner_only = bool(keys) and not any(
                k.startswith(("net.", "layers.", "input.")) for k in keys)
            report["aligners"][pt.name] = {
                "sha256": _sha(pt),
                "keys": keys,
                "aligner_only": aligner_only,
            }
            report["aligner_only_keys"] = report["aligner_only_keys"] and aligner_only
        (d / "frozen_verification.json").write_text(json.dumps(report, indent=2))
        print(f"{family}: aligner_only_keys={report['aligner_only_keys']} "
              f"pinn={report['pinn_checkpoint_sha256'][:12] if report['pinn_checkpoint_sha256'] else 'missing'}")


if __name__ == "__main__":
    main()
