#!/usr/bin/env python3
"""R15.1: generate supplementary CSVs from raw R14 artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT = ROOT / "paper" / "r15_fidelity" / "supplementary"
FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS = (7, 11, 22, 33, 42, 123)
GATES = {
    "burgers": (0.12, 0.40, 0.20, 0.25),
    "poisson": (0.10, 0.12, 0.30, None),
    "allen_cahn": (0.10, 0.20, 0.20, 0.20),
}


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def _write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def cross_pde():
    rows = []
    for fam in FAMILIES:
        d = _load(f"runs/r14_replication/{fam}/analysis_n6/summary.json")
        if len(d["per_checkpoint_primary"]) != 6:
            raise SystemExit(f"{fam}: expected 6 checkpoints")
        for r in d["per_checkpoint_primary"]:
            for pi in r["per_init"]:
                rows.append([fam, r["seed"], pi["init"], pi["delta_field"],
                             pi["delta_pde_rel"], pi["delta_uxx_rel"]])
    _write("per_checkpoint_cross_pde.csv",
           ["family", "pinn_seed", "alignment_init", "delta_field",
            "delta_pde_rel", "delta_uxx_rel"], rows)


def derivative():
    d = _load("runs/r14_replication/r14_6_derivative/burgers/analysis/summary.json")
    rows = [[r["seed"], r["delta_field"], r["delta_pde_rel"], r["delta_uxx_rel"]]
            for r in d["per_checkpoint"]]
    _write("per_checkpoint_derivative.csv",
           ["pinn_seed", "delta_field", "delta_pde_rel", "delta_uxx_rel"], rows)


def arch_layers():
    rows = []
    d = _load("runs/r14_replication/r14_7_arch/poisson_fourier/poisson/analysis/summary.json")
    for r in d["per_checkpoint_primary"]:
        rows.append(["poisson_fourier", r["seed"], 1, r["delta_field"],
                     r["delta_pde_rel"], r["delta_uxx_rel"]])
    for layer in (0, 2):
        d = _load(f"runs/r14_replication/r14_7_layers/layer{layer}/burgers/analysis/summary.json")
        for r in d["per_checkpoint_primary"]:
            rows.append(["burgers_fourier", r["seed"], layer, r["delta_field"],
                         r["delta_pde_rel"], r["delta_uxx_rel"]])
    _write("architecture_layers.csv",
           ["variant", "pinn_seed", "layer", "delta_field",
            "delta_pde_rel", "delta_uxx_rel"], rows)


def fixed_budget():
    rows = []
    for fam in ("poisson", "allen_cahn"):
        d = _load(f"runs/r14_replication/{fam}/analysis_n6/summary.json")
        p = d["fixed_budget"]["primary"]
        rows.append([fam, "N=6", p["delta_pde_rel"]["median"],
                     p["delta_field"]["median"]])
    d = _load("runs/r14_replication/burgers_fixed_budget/burgers/analysis/summary.json")
    p = d["fixed_budget"]["primary"]
    rows.append(["burgers", "N=5", p["delta_pde_rel"]["median"],
                 p["delta_field"]["median"]])
    _write("fixed_budget.csv",
           ["family", "cohort", "median_delta_pde_rel", "median_delta_field"], rows)


def distribution():
    rows = []
    for fam in FAMILIES:
        for seed in SEEDS:
            p = BASE / fam / f"seed{seed}" / "distribution_secondary.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            vals_m, vals_t = [], []
            for k in range(3):
                a = d.get(f"pde_norm_init{k}")
                b = d.get(f"standard_raw_init{k}")
                if a and b:
                    vals_m.append(a["excess_mahalanobis"] - b["excess_mahalanobis"])
                    vals_t.append(a["conditional_distance_to_target_mean"] -
                                  b["conditional_distance_to_target_mean"])
            if vals_m:
                rows.append([fam, seed, sum(vals_m) / len(vals_m),
                             sum(vals_t) / len(vals_t)])
    _write("distribution.csv",
           ["family", "pinn_seed", "delta_excess_mahalanobis",
            "delta_conditional_target"], rows)


def quality():
    inv = _load("runs/r14_replication/audits/checkpoint_inventory.json")
    q = {(r["pde"], r["seed"]): r for r in inv if r["classification"] != "missing"}
    rows = []
    for fam in FAMILIES:
        for seed in SEEDS:
            man = BASE / fam / f"seed{seed}" / "manifest.json"
            if not man.exists():
                continue
            m = json.loads(man.read_text())
            base = q.get((fam, seed))
            fmax, pmax, bmax, imax = GATES[fam]
            if base:
                qual = base["quality"]
                field = qual["field_error_scaled_mean"]
                pde = qual["pde_global_relative_l2"]
                bc = qual["bc_max_abs"]
                ic = qual["ic_max_abs"]
            else:
                prov = (BASE / fam / "checkpoints" /
                        f"{fam}_{'tanh' if fam == 'poisson' else 'fourier'}_seed{seed}" /
                        "provenance.json")
                if not prov.exists():
                    continue
                d = json.loads(prov.read_text())
                field = d["quality"]["field_error_scaled_mean"]
                pde = d["quality"]["pde_global_relative_l2"]
                bc = d["quality"]["bc_max_abs"]
                ic = d["quality"]["ic_max_abs"]
            gate = (field <= fmax and pde <= pmax and bc <= bmax
                    and (imax is None or (ic is not None and ic <= imax)))
            rows.append([fam, seed, field, pde, bc, ic, bool(gate),
                         m["checkpoint_sha256"]])
    _write("checkpoint_quality.csv",
           ["family", "pinn_seed", "field_error_scaled", "pde_global",
            "bc_max_abs", "ic_max_abs", "gate_pass", "checkpoint_sha256"], rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cross_pde()
    derivative()
    arch_layers()
    fixed_budget()
    distribution()
    quality()
    print(f"wrote 6 supplementary CSVs to {OUT}")


if __name__ == "__main__":
    main()
