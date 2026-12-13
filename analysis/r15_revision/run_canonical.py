#!/usr/bin/env python3
"""Run the historical R14 analysis scripts against mirrored frozen inputs.

This is the canonical-script reproduction check for R15.6.  The scripts in
``scripts/`` are imported or invoked unchanged; their input paths are pointed
at a symlink mirror of ``runs/r14_replication`` and their outputs are written
under ``analysis/r15_revision/canonical_work``.  Nothing under ``runs/`` is
written, moved or re-hashed by this script.

Run:
    python analysis/r15_revision/run_canonical.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "runs" / "r14_replication"
OUT = ROOT / "analysis" / "r15_revision"
WORK = OUT / "canonical_work"
CANON = OUT / "canonical"

FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS5 = (7, 11, 22, 42, 123)
SEEDS6 = (7, 11, 22, 33, 42, 123)
TOL = 1e-9


def _link_seeds(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS6:
        link = dst / f"seed{seed}"
        if not link.exists():
            link.symlink_to(src / f"seed{seed}", target_is_directory=True)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _close(got, want) -> bool:
    if isinstance(want, bool):
        return bool(got) is bool(want)
    if want is None:
        return got is None
    return abs(float(got) - float(want)) <= TOL


def _compare(name: str, got: dict, want: dict, keys: List[tuple]) -> List[dict]:
    rows = []
    for dotted, label in keys:
        node_g, node_w = got, want
        for part in dotted.split("."):
            node_g = node_g[part]
            node_w = node_w[part]
        rows.append({
            "check": f"{name}: {label or dotted}",
            "got": node_g if isinstance(node_g, (bool, type(None))) else float(node_g),
            "want": node_w if isinstance(node_w, (bool, type(None))) else float(node_w),
            "pass": _close(node_g, node_w),
        })
    return rows


def run_family() -> List[dict]:
    checks: List[dict] = []
    for fam in FAMILIES:
        mirror = WORK / "families" / fam
        _link_seeds(FROZEN / fam, mirror)
        for label, seeds, out_name in (
            ("n5", SEEDS5, "canonical_n5"),
            ("n6", SEEDS6, "canonical_n6"),
        ):
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "analyze_r14_family.py"),
                "--family", fam,
                "--base", str(WORK / "families"),
                "--seeds", ",".join(str(s) for s in seeds),
                "--out-name", out_name,
            ]
            subprocess.run(cmd, cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
            got = json.loads((mirror / out_name / "summary.json").read_text())
            frozen_dir = "analysis" if label == "n5" else "analysis_n6"
            want = json.loads((FROZEN / fam / frozen_dir / "summary.json").read_text())
            keys = [
                ("primary.delta_field.median", "field median"),
                ("primary.delta_field.bootstrap.ci90_lower", "field CI low"),
                ("primary.delta_field.bootstrap.ci90_upper", "field CI high"),
                ("primary.delta_pde_rel.median", "PDE median"),
                ("primary.delta_pde_rel.bootstrap.ci90_lower", "PDE CI low"),
                ("primary.delta_pde_rel.bootstrap.ci90_upper", "PDE CI high"),
                ("primary.delta_uxx_rel.median", "u_xx median"),
                ("primary.delta_agreement_rel.median", "agreement rel median"),
                ("primary.H1_physical_consistency.pass", "H1"),
                ("primary.H2_field_non_inferiority.pass", "H2 reference"),
                ("primary.overall_success", "overall"),
            ]
            checks += _compare(f"{fam}/{label}", got, want, keys)
            gp = got["per_checkpoint_primary"]
            wp = want["per_checkpoint_primary"]
            if [r["seed"] for r in gp] != [r["seed"] for r in wp]:
                checks.append({"check": f"{fam}/{label}: checkpoint ids",
                               "got": [r["seed"] for r in gp],
                               "want": [r["seed"] for r in wp], "pass": False})
            else:
                for g, w in zip(gp, wp):
                    checks.append({
                        "check": f"{fam}/{label}: seed {g['seed']} field",
                        "got": g["delta_field"], "want": w["delta_field"],
                        "pass": _close(g["delta_field"], w["delta_field"]),
                    })
    return checks


def run_derivative() -> List[dict]:
    mirror_root = WORK / "derivative" / "base"
    _link_seeds(FROZEN / "burgers", mirror_root / "burgers")
    _link_seeds(FROZEN / "r14_6_derivative" / "burgers",
                mirror_root / "r14_6_derivative" / "burgers")

    mod = _load_module("analyze_r14_6", ROOT / "scripts" / "analyze_r14_6.py")
    mod.BASE = mirror_root
    mod.DERIV = mirror_root / "r14_6_derivative" / "burgers"
    mod.OUT = CANON / "derivative_n6"
    mod.SEEDS = SEEDS6
    mod.main()

    got = json.loads((CANON / "derivative_n6" / "summary.json").read_text())
    want = json.loads(
        (FROZEN / "r14_6_derivative" / "burgers" / "analysis" / "summary.json").read_text())
    keys = [
        ("delta_field.median", "field median"),
        ("delta_field.bootstrap.lo", "field CI low"),
        ("delta_field.bootstrap.hi", "field CI high"),
        ("delta_pde_rel.median", "PDE median"),
        ("delta_uxx_rel.median", "u_xx median"),
        ("D1_differential.pass", "D1"),
        ("D2_field_non_inferiority.pass", "D2 reference"),
        ("D3_physical_not_worse.pass", "D3"),
        ("overall_success", "overall"),
    ]
    checks = _compare("derivative/n6", got, want, keys)
    gp = got["per_checkpoint"]
    wp = want["per_checkpoint"]
    if [r["seed"] for r in gp] != [r["seed"] for r in wp]:
        checks.append({"check": "derivative/n6: checkpoint ids",
                       "got": [r["seed"] for r in gp],
                       "want": [r["seed"] for r in wp], "pass": False})
    else:
        for g, w in zip(gp, wp):
            checks.append({
                "check": f"derivative/n6: seed {g['seed']} field",
                "got": g["delta_field"], "want": w["delta_field"],
                "pass": _close(g["delta_field"], w["delta_field"]),
            })
    return checks


def main() -> None:
    CANON.mkdir(parents=True, exist_ok=True)
    checks = run_family() + run_derivative()
    n_pass = sum(1 for c in checks if c["pass"])
    record = {
        "stage": "r15_6_canonical_reproduction",
        "scripts": [
            "scripts/analyze_r14_family.py",
            "scripts/analyze_r14_6.py",
        ],
        "inputs": "symlink mirrors of runs/r14_replication (read-only)",
        "n_checks": len(checks),
        "n_pass": n_pass,
        "all_pass": n_pass == len(checks),
        "checks": checks,
    }
    (OUT / "canonical_reproduction.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n")
    print(f"canonical reproduction: {n_pass}/{len(checks)} checks pass")
    for c in checks:
        if not c["pass"]:
            print("  FAIL", c)
    if not record["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
