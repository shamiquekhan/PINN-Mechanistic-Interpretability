#!/usr/bin/env python3
"""R14.7 readiness audit: architecture variants and intervention layers.

Read-only by default: the report is printed to stdout.  Use ``--output PATH``
for an explicit candidate report.  Frozen audit files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from audit_io import ProtectedPathError, write_json

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.r11_das_pinn import (  # noqa: E402
    R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)
from experiments.r14_train_pinn_checkpoints import _quality  # noqa: E402

PINN = ROOT / "runs" / "r11_causal_alignment" / "pinn"
CELLS = [
    ("burgers", "tanh", (7, 11, 22)),
    ("poisson", "fourier", (7, 11, 22)),
]
GATES = {
    "burgers": {"field": 0.12, "pde": 0.40, "bc": 0.20, "ic": 0.25},
    "poisson": {"field": 0.10, "pde": 0.12, "bc": 0.30, "ic": None},
}
LAYER_BASE = ("burgers", "fourier", (7, 33, 123))


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect_readiness() -> dict:
    rec = {"stage": "r14_7_readiness", "architecture_variants": [],
           "layer_sweep": {}, "blockers": []}
    for family, arch, seeds in CELLS:
        for seed in seeds:
            name = f"{family}_{arch}_seed{seed}"
            ckpt = PINN / name / "checkpoint.pt"
            cell = {"family": family, "arch": arch, "seed": seed,
                    "checkpoint_present": ckpt.exists()}
            if not ckpt.exists():
                rec["blockers"].append(f"{name} missing")
                rec["architecture_variants"].append(cell)
                continue
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            cfg = R11Config(pde=family, arch=arch, seed=seed)
            pde = _build_pde(cfg)
            model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            q = _quality(pde, model, splits, seed)
            cell.update({
                "checkpoint_sha256": _sha(ckpt),
                "pde": state.get("pde"),
                "fourier_embed": state["config"].get("fourier_embed"),
                "parameter_count": int(sum(v.numel()
                                           for v in state["model"].values())),
                "best_step": state.get("best_step"),
                "quality": q,
                "compatible": bool(
                    state["config"].get("fourier_embed") == (arch == "fourier")),
            })
            gate = GATES[family]
            cell["gate_pass"] = bool(
                q["field_error_scaled_mean"] <= gate["field"]
                and q["pde_global_relative_l2"] <= gate["pde"]
                and q["bc_max_abs"] <= gate["bc"]
                and (gate["ic"] is None or q["ic_max_abs"] <= gate["ic"]))
            if not cell["compatible"]:
                rec["blockers"].append(f"{name} architecture mismatch")
            rec["architecture_variants"].append(cell)
            print(f"{name}: field={q['field_error_scaled_mean']:.4f} "
                  f"pde={q['pde_global_relative_l2']:.4f}")
    fam, arch, seeds = LAYER_BASE
    for seed in seeds:
        name = f"{fam}_{arch}_seed{seed}"
        custom = (ROOT / "runs" / "r14_replication" / fam / "checkpoints" / name /
                  "checkpoint.pt")
        ok = (PINN / name / "checkpoint.pt").exists() or custom.exists()
        rec["layer_sweep"][name] = {
            "checkpoint_present": ok,
            "layers": [0, 1, 2],
            "note": "layer is an alignment property; the PINN checkpoint is shared",
        }
        if not ok:
            rec["blockers"].append(f"layer base {name} missing")
    return rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write the readiness JSON to this path")
    parser.add_argument("--force", action="store_true",
                        help="allow overwriting an existing non-protected output")
    args = parser.parse_args(argv)

    rec = collect_readiness()
    if args.output:
        try:
            path = write_json(ROOT, args.output, rec, force=args.force)
        except (ProtectedPathError, FileExistsError) as exc:
            print(f"ERROR {exc}", file=sys.stderr)
            return 2
        print(f"wrote {path}")
    else:
        print(json.dumps(rec, indent=2, default=float))
    return 1 if rec["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
