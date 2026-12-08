#!/usr/bin/env python3
"""Grounding gate for the R14.2 Burgers replication."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication" / "burgers"
SEEDS = (7, 11, 22, 42, 123)
MODES = ("standard_raw", "pde_norm", "pde_off")
failures = 0


def fail(msg):
    global failures
    failures += 1
    print(f"FAIL  {msg}")


def main():
    for seed in SEEDS:
        d = BASE / f"seed{seed}"
        man_path = d / "manifest.json"
        if not man_path.exists():
            fail(f"seed{seed}: manifest.json missing")
            continue
        man = json.loads(man_path.read_text())
        if man.get("family") != "burgers" or man.get("pinn_seed") != seed:
            fail(f"seed{seed}: manifest family/seed mismatch")
        if not man.get("checkpoint_sha256"):
            fail(f"seed{seed}: missing checkpoint hash")
        if man.get("steps") != 2000:
            fail(f"seed{seed}: steps != 2000")
        for mode in MODES:
            for init in range(3):
                p = d / f"{mode}_init{init}.json"
                if not p.exists():
                    fail(f"seed{seed}: missing {p.name}")
                    continue
                r = json.loads(p.read_text())
                if r.get("source_path") != "coupled":
                    fail(f"seed{seed}/{p.name}: source_path != coupled")
                if not r.get("frozen_pinn_unchanged"):
                    fail(f"seed{seed}/{p.name}: PINN changed")
                if r.get("init_seed") != seed + 101 * init:
                    fail(f"seed{seed}/{p.name}: init_seed mismatch")
                if r.get("coordinates") != man.get("coordinates"):
                    fail(f"seed{seed}/{p.name}: coordinate hash mismatch")
                sel = r.get("selection", {})
                steps = [h.get("step") for h in sel.get("val_history", [])
                         if "val_total" in h]
                if sel.get("selected_step") not in steps:
                    fail(f"seed{seed}/{p.name}: selected step absent from val history")
                if r.get("mode") == "standard_raw" and abs(r["lambda_pde"] - 1e-3) > 1e-12:
                    fail(f"seed{seed}/{p.name}: standard raw lambda != 1e-3")
                if r.get("mode") == "pde_norm" and abs(r["lambda_pde"] - 0.01) > 1e-12:
                    fail(f"{seed}/{p.name}: normalized lambda != 0.01")
    summary = BASE / "analysis" / "summary.json"
    if not summary.exists():
        fail("analysis/summary.json missing")
    else:
        s = json.loads(summary.read_text())
        if s.get("missing_runs"):
            fail(f"analysis reports missing runs: {s['missing_runs']}")
        if s.get("primary", {}).get("n_checkpoints") != 5:
            fail("primary analysis does not cover 5 checkpoints")
    cs = BASE.parent / "checksums.sha256"
    if cs.exists():
        for line in cs.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            f = ROOT / rel.strip()
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                fail(f"checksum mismatch: {rel.strip()}")
    else:
        fail("burgers checksums.sha256 missing")
    if failures:
        print(f"\n{failures} R14 grounding failure(s)")
        return 1
    print("OK  R14.2 Burgers replication grounded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
