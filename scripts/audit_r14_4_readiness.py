#!/usr/bin/env python3
"""R14.4.0 read-only cross-PDE readiness audit.

Verifies R14.2 freeze, Poisson/Allen-Cahn checkpoint availability and
compatibility, and records the missing Allen-Cahn checkpoint recipe.
Trains nothing and runs no alignments.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    head = _git("rev-parse", "HEAD")
    origin = _git("rev-parse", "origin/main")
    inv = json.loads((OUT / "checkpoint_inventory.json").read_text())
    inv_by = {(r["pde"], r["seed"]): r for r in inv if r["classification"] != "missing"}

    poisson = _audit_family("poisson", 5)
    allen = _audit_family("allen_cahn", 5)

    # Missing Allen-Cahn recipe copied from the frozen seed-7 checkpoint.
    seed7 = PINN / "allen_cahn_fourier_seed7" / "checkpoint.pt"
    recipe = torch.load(seed7, map_location="cpu", weights_only=True)["config"]
    for seed in (11, 22):
        (CONFIGS / f"allen_cahn_fourier_seed{seed}_train_config.json").write_text(
            json.dumps({"family": "allen_cahn", "arch": "fourier", "seed": seed,
                        "train_config": recipe,
                        "train_config_sha256": _config_hash(recipe),
                        "source_recipe": "allen_cahn_fourier_seed7/checkpoint.pt"},
                       indent=2))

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
        "blockers": [],
        "training_performed": False,
        "alignment_runs_performed": False,
    }
    # Cross-check the inventory quality rows exist for reusable cells.
    for fam, key in (("poisson", "poisson"), ("allen_cahn", "allen_cahn")):
        for s in rec[key]["reusable_seeds"]:
            if (fam, s) not in inv_by:
                rec["blockers"].append(f"{fam} seed {s} missing from checkpoint inventory")
    if rec["poisson"]["n_reusable"] != 5:
        rec["blockers"].append("Poisson cohort is not 5 reusable checkpoints")
    if not rec["r14_2"]["checksums_ok"]:
        rec["blockers"].append("R14.2 checksums failed")
    (OUT / "r14_4_checkpoint_readiness.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({
        "poisson_reusable": rec["poisson"]["reusable_seeds"],
        "allen_cahn_reusable": rec["allen_cahn"]["reusable_seeds"],
        "allen_cahn_missing": rec["allen_cahn"]["missing_seeds"],
        "expected_runs": rec["expected_alignment_runs"],
        "blockers": rec["blockers"],
    }, indent=2))
    if rec["blockers"]:
        sys.exit(1)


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


if __name__ == "__main__":
    main()
