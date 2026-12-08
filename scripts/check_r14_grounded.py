#!/usr/bin/env python3
"""Grounding gate for the R14.2/R14.4 replications."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
SEEDS = (7, 11, 22, 33, 42, 123)
MODES = ("standard_raw", "pde_norm", "pde_off")
FAMILIES = ("burgers", "poisson", "allen_cahn")
CUSTOM = {}
for _fam, _arch in (("burgers", "fourier"), ("poisson", "tanh"),
                    ("allen_cahn", "fourier")):
    for _seed in (11, 22, 33):
        CUSTOM[(_fam, _seed)] = (BASE / _fam / "checkpoints" /
                                 f"{_fam}_{_arch}_seed{_seed}")
failures = 0


def fail(msg):
    global failures
    failures += 1
    print(f"FAIL  {msg}")


def main():
    for family in FAMILIES:
        root = BASE / family
        if not (root / "seed7").exists():
            if family == "burgers":
                fail("burgers replication missing")
            continue
        for seed in SEEDS:
            d = root / f"seed{seed}"
            man_path = d / "manifest.json"
            if not man_path.exists():
                fail(f"{family}/seed{seed}: manifest.json missing")
                continue
            man = json.loads(man_path.read_text())
            if man.get("family") != family or man.get("pinn_seed") != seed:
                fail(f"{family}/seed{seed}: manifest family/seed mismatch")
            if not man.get("checkpoint_sha256"):
                fail(f"{family}/seed{seed}: missing checkpoint hash")
            if man.get("steps") != 2000:
                fail(f"{family}/seed{seed}: steps != 2000")
            custom = CUSTOM.get((family, seed))
            required_custom = ((family, seed) in (("allen_cahn", 11),
                                                 ("allen_cahn", 22)) or seed == 33)
            if required_custom and (custom is None or not (custom / "checkpoint.pt").exists()):
                fail(f"{family}/seed{seed}: required trained checkpoint missing")
            if custom is not None and (custom / "checkpoint.pt").exists():
                ckpt = custom / "checkpoint.pt"
            else:
                ckpt = (ROOT / "runs" / "r11_causal_alignment" / "pinn" /
                        f"{family}_{'tanh' if family == 'poisson' else 'fourier'}_seed{seed}" /
                        "checkpoint.pt")
            if ckpt.exists():
                if hashlib.sha256(ckpt.read_bytes()).hexdigest() != man["checkpoint_sha256"]:
                    fail(f"{family}/seed{seed}: checkpoint hash mismatch")
            for mode in MODES:
                for init in range(3):
                    p = d / f"{mode}_init{init}.json"
                    if not p.exists():
                        fail(f"{family}/seed{seed}: missing {p.name}")
                        continue
                    r = json.loads(p.read_text())
                    if r.get("source_path") != "coupled":
                        fail(f"{family}/{seed}/{p.name}: source_path != coupled")
                    if not r.get("frozen_pinn_unchanged"):
                        fail(f"{family}/{seed}/{p.name}: PINN changed")
                    if r.get("init_seed") != seed + 101 * init:
                        fail(f"{family}/{seed}/{p.name}: init_seed mismatch")
                    if r.get("coordinates") != man.get("coordinates"):
                        fail(f"{family}/{seed}/{p.name}: coordinate hash mismatch")
                    sel = r.get("selection", {})
                    steps = [h.get("step") for h in sel.get("val_history", [])
                             if "val_total" in h]
                    if sel.get("selected_step") not in steps:
                        fail(f"{family}/{seed}/{p.name}: selected step absent")
                    if mode == "standard_raw" and abs(r["lambda_pde"] - 1e-3) > 1e-12:
                        fail(f"{family}/{seed}/{p.name}: raw lambda != 1e-3")
                    if mode == "pde_norm" and abs(r["lambda_pde"] - 0.01) > 1e-12:
                        fail(f"{family}/{seed}/{p.name}: norm lambda != 0.01")
                    if family in ("poisson", "allen_cahn") and "test_final_budget" not in r:
                        fail(f"{family}/{seed}/{p.name}: fixed-budget test missing")
        summary = root / "analysis" / "summary.json"
        if not summary.exists():
            fail(f"{family}: analysis/summary.json missing")
        else:
            s = json.loads(summary.read_text())
            if s.get("missing_runs"):
                fail(f"{family}: analysis reports missing runs")
            if not s.get("primary") or s["primary"].get("n_checkpoints") != 5:
                fail(f"{family}: primary analysis does not cover 5 checkpoints")
        n6 = root / "analysis_n6" / "summary.json"
        if n6.exists():
            s6 = json.loads(n6.read_text())
            if not s6.get("primary") or s6["primary"].get("n_checkpoints") != 6:
                fail(f"{family}: N=6 analysis does not cover 6 checkpoints")
        else:
            fail(f"{family}: analysis_n6/summary.json missing")
    fb = BASE / "burgers_fixed_budget" / "burgers"
    if fb.exists():
        n = len(list(fb.glob("seed*/*_init*.json")))
        if n < 45:
            fail(f"burgers fixed-budget runs incomplete: {n}/45")
        for p in fb.glob("seed*/*_init*.json"):
            if "test_final_budget" not in json.loads(p.read_text()):
                fail(f"burgers fixed-budget missing test_final_budget: {p.name}")
    arch = BASE / "r14_7_arch" / "poisson_fourier" / "poisson"
    if arch.exists():
        n = len(list(arch.glob("seed*/*_init*.json")))
        if n < 27:
            fail(f"R14.7 architecture runs incomplete: {n}/27")
        a = arch / "analysis" / "summary.json"
        if not a.exists():
            fail("R14.7 architecture analysis missing")
    for layer in (0, 2):
        d = BASE / "r14_7_layers" / f"layer{layer}" / "burgers"
        if d.exists():
            n = len(list(d.glob("seed*/*_init*.json")))
            if n < 27:
                fail(f"R14.7 layer{layer} runs incomplete: {n}/27")
            if not (d / "analysis" / "summary.json").exists():
                fail(f"R14.7 layer{layer} analysis missing")
    if (BASE / "r14_7_arch").exists() and not (
            BASE / "statistics" / "r14_7_summary.json").exists():
        fail("R14.7 consolidated summary missing")
    der = BASE / "r14_6_derivative" / "burgers"
    if der.exists():
        n = len(list(der.glob("seed*/derivative_init*.json")))
        if n < 18:
            fail(f"R14.6 derivative runs incomplete: {n}/18")
        a = der / "analysis" / "summary.json"
        if not a.exists():
            fail("R14.6 derivative analysis missing")
        else:
            d = json.loads(a.read_text())
            if d.get("n_checkpoints") != 6 and len(d.get("per_checkpoint", [])) != 6:
                fail("R14.6 derivative analysis does not cover 6 checkpoints")
    for rel in ("statistics/cross_pde_summary.json",
                "statistics/power_update.json",
                "statistics/bootstrap_results.json"):
        if not (BASE / rel).exists():
            fail(f"missing {rel}")
    cs = BASE / "checksums.sha256"
    if not cs.exists():
        fail("r14 checksums.sha256 missing")
    else:
        for line in cs.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            f = ROOT / rel.strip()
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                fail(f"checksum mismatch: {rel.strip()}")
    if failures:
        print(f"\n{failures} R14 grounding failure(s)")
        return 1
    print("OK  R14.2/R14.4 replications grounded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
