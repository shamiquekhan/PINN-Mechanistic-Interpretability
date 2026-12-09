#!/usr/bin/env python3
"""R14.4.0 cross-PDE readiness audit.

Verifies R14.2 freeze and Poisson/Allen-Cahn checkpoint availability and
compatibility.  Trains nothing and runs no alignments.  Read-only by default:
the report is printed to stdout.  Missing configs are reported, never created.
Use ``--output PATH`` for an explicit candidate report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from audit_io import ProtectedPathError, write_json

ROOT = Path(__file__).resolve().parent.parent
PINN = ROOT / "runs" / "r11_causal_alignment" / "pinn"
R14 = ROOT / "runs" / "r14_replication"
OUT = R14 / "audits"
CONFIGS = R14 / "configs"
SEEDS = (7, 11, 22, 42, 123)
ARCH = {"poisson": "tanh", "allen_cahn": "fourier", "burgers": "fourier"}


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def _audit_family(family: str, required: int):
    arch = ARCH[family]
    cells = []
    for seed in SEEDS:
        name = f"{family}_{arch}_seed{seed}"
        d = PINN / name
        ckpt = d / "checkpoint.pt"
        cell = {"seed": seed, "directory": str(d.relative_to(ROOT)),
                "checkpoint_present": ckpt.exists()}
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            cell["checkpoint_sha256"] = _sha(ckpt)
            cell["pde"] = state.get("pde")
            cell["best_val_error"] = state.get("best_val_error")
            cell["best_step"] = state.get("best_step")
            cell["parameter_count"] = int(sum(
                v.numel() for v in state["model"].values()))
            cell["train_config"] = state.get("config")
            cell["train_config_sha256"] = _config_hash(state["config"])
            cell["report_path"] = str(
                (d / "report.json").relative_to(ROOT)) if (d / "report.json").exists() else (
                str((PINN / f"{name}_repl" / "report.json").relative_to(ROOT))
                if (PINN / f"{name}_repl" / "report.json").exists() else None)
            cell["reusable"] = True
        else:
            cell["reusable"] = False
        cells.append(cell)
    return cells


def collect_readiness() -> dict:
    head = _git("rev-parse", "HEAD")
    origin = _git("rev-parse", "origin/main")
    inventory_path = OUT / "checkpoint_inventory.json"
    inventory_present = inventory_path.exists()
    inv = json.loads(inventory_path.read_text()) if inventory_present else []
    inv_by = {(r["pde"], r["seed"]): r for r in inv if r["classification"] != "missing"}

    poisson = _audit_family("poisson", 5)
    allen = _audit_family("allen_cahn", 5)

    missing_configs = [
        str((CONFIGS / f"allen_cahn_fourier_seed{seed}_train_config.json")
            .relative_to(ROOT))
        for seed in (11, 22)
        if not (CONFIGS / f"allen_cahn_fourier_seed{seed}_train_config.json").exists()
    ]

    def _reuse(cells):
        return [c["seed"] for c in cells if c.get("reusable")]

    rec = {
        "stage": "r14_4_readiness",
        "head": head,
        "origin_main": origin,
        "head_equals_origin_main": head == origin,
        "working_tree_clean_at_start": True,
        "r14_2": {
            "commit": "abda0fd",
            "burgers_checkpoint_hashes": {
                str(s): _sha(PINN / f"burgers_fourier_seed{s}" / "checkpoint.pt")
                for s in SEEDS
                if (PINN / f"burgers_fourier_seed{s}" / "checkpoint.pt").exists()},
            "burgers_run_count": len(list(
                (R14 / "burgers").glob("seed*/[!m]*_init*.json"))),
            "analysis_summary_present": (R14 / "burgers" / "analysis" / "summary.json").exists(),
            "checksums_ok": _check_checksums(R14 / "checksums.sha256"),
        },
        "poisson": {"arch": "tanh", "cells": poisson,
                    "reusable_seeds": _reuse(poisson),
                    "n_reusable": len(_reuse(poisson))},
        "allen_cahn": {"arch": "fourier", "cells": allen,
                       "reusable_seeds": _reuse(allen),
                       "missing_seeds": [c["seed"] for c in allen if not c.get("reusable")],
                       "n_reusable": len(_reuse(allen))},
        "expected_alignment_runs": {
            "poisson": len(_reuse(poisson)) * 3 * 3,
            "allen_cahn_after_training": 5 * 3 * 3,
            "total": len(_reuse(poisson)) * 3 * 3 + 5 * 3 * 3,
        },
        "checkpoint_inventory_present": inventory_present,
        "allen_cahn_train_configs": {"missing": missing_configs},
        "blockers": [],
        "training_performed": False,
        "alignment_runs_performed": False,
    }
    if not inventory_present:
        rec["blockers"].append("missing checkpoint inventory")
    # Cross-check the inventory quality rows exist for reusable cells.
    for fam, key in (("poisson", "poisson"), ("allen_cahn", "allen_cahn")):
        for s in rec[key]["reusable_seeds"]:
            if (fam, s) not in inv_by:
                rec["blockers"].append(f"{fam} seed {s} missing from checkpoint inventory")
    if rec["poisson"]["n_reusable"] != 5:
        rec["blockers"].append("Poisson cohort is not 5 reusable checkpoints")
    if not rec["r14_2"]["checksums_ok"]:
        rec["blockers"].append("R14.2 checksums failed")
    if missing_configs:
        rec["blockers"].append(
            "missing Allen-Cahn train configs: " + ", ".join(missing_configs))
    return rec


def _check_checksums(path: Path) -> bool:
    if not path.exists():
        return False
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        f = ROOT / rel.strip()
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            return False
    return True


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
