#!/usr/bin/env python3
"""Grounding checks for the R13 physics-fidelity audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity"
failures = 0


def fail(msg):
    global failures
    failures += 1
    print(f"FAIL  {msg}")


def main():
    audits = sorted((RUNS / "autograd").glob("*.json"))
    dist = sorted((RUNS / "distribution").glob("*.json"))
    if len(audits) < 3:
        fail(f"expected 3 autograd audits, found {len(audits)}")
    if len(dist) < 3:
        fail(f"expected 3 distribution audits, found {len(dist)}")
    for p in audits:
        d = json.loads(p.read_text())
        g = d.get("gate", {})
        if not g.get("pass"):
            fail(f"{p}: gate not passed")
        for key in ("full_donor_values", "no_swap_values", "synthetic",
                    "finite_difference", "full_donor_derivatives",
                    "no_swap_derivatives"):
            if key not in g:
                fail(f"{p}: missing gate field {key}")
        if "residual_terms" not in d or "derivative_differences" not in d:
            fail(f"{p}: missing residual/derivative data")
    for p in dist:
        d = json.loads(p.read_text())
        for key in ("natural_natural", "das_natural", "excess_mahalanobis",
                    "conditional_distance_to_source_mean",
                    "conditional_distance_to_target_mean"):
            if key not in d:
                fail(f"{p}: missing {key}")
    recon = RUNS / "reconciliation" / "reconstruction.json"
    if not recon.exists():
        fail("reconciliation artifact missing")
    else:
        r = json.loads(recon.read_text())
        if not all(v.get("match") for v in r.get("historical_comparisons", {}).values()):
            fail("reconciliation historical comparisons do not all match")
    if not (RUNS / "manifests" / "environment.json").exists():
        fail("environment capture missing")
    if not (RUNS / "RESULTS.md").exists():
        fail("RESULTS.md missing; run scripts/summarize_r13.py")
    _check_replications()
    if failures:
        print(f"\n{failures} R13 grounding failure(s)")
        return 1
    print(f"OK  {len(audits)} R13 autograd audits and {len(dist)} distribution audits grounded")
    return 0


REPLICATION_FAMILIES = ("burgers", "allen_cahn", "poisson")


def _check_replications():
    """Verify the R13.5.3.2b/c/d matched-replication gates."""
    base = RUNS / "objectives" / "physics_das"
    required = {"burgers", "allen_cahn"}
    for family in REPLICATION_FAMILIES:
        d = base / f"{family}_replication"
        if not d.exists():
            if family in required:
                fail(f"{family} replication directory missing")
            continue
        manifest = d / "coordinate_manifest.json"
        if not manifest.exists():
            fail(f"{family}: coordinate_manifest.json missing")
            continue
        m = json.loads(manifest.read_text())
        if len({m.get("train_hash"), m.get("val_hash"), m.get("test_hash")}) != 3:
            fail(f"{family}: coordinate hashes are not disjoint")
        for mode in ("standard_raw", "pde_off", "pde_norm"):
            for init in range(3):
                p = d / f"{mode}_init{init}.json"
                if not p.exists():
                    fail(f"{family}: missing {p.name}")
                    continue
                rec = json.loads(p.read_text())
                if rec.get("source_path") != "coupled":
                    fail(f"{family}:{p.name} source_path != coupled")
                if rec.get("validation") is None or rec.get("test") is None:
                    fail(f"{family}:{p.name} missing validation/test")
        std = d / "standard_raw_init0.json"
        eq = d / "pde_norm_equivalent_init0.json"
        if std.exists() and eq.exists():
            s = json.loads(std.read_text())["test"]
            e = json.loads(eq.read_text())["test"]
            for key in ("field_error_vs_reference", "pde_per_example_relative_mean"):
                tol = 1e-4 * max(1.0, abs(s[key]))
                if abs(s[key] - e[key]) > tol:
                    fail(f"{family}: normalized equivalence does not reproduce standard ({key})")
        fv = d / "frozen_verification.json"
        if fv.exists():
            if not json.loads(fv.read_text()).get("aligner_only_keys"):
                fail(f"{family}: aligner state contains non-alignment keys")
        else:
            fail(f"{family}: frozen_verification.json missing")
        man = d / "manifest.json"
        if man.exists():
            mm = json.loads(man.read_text())
            if mm.get("source_path") != "coupled" or mm.get("lambda_pde") != 0.01:
                fail(f"{family}: manifest does not declare coupled source / lambda 0.01")
            if mm.get("bc_ic_training_included") is not False:
                fail(f"{family}: manifest reports BC/IC training included")
            if not mm.get("pinn_checkpoint_sha256"):
                fail(f"{family}: manifest missing PINN checkpoint hash")
        else:
            fail(f"{family}: manifest.json missing")
        for extra in ("bc_ic_deterministic.json", "distribution_secondary.json"):
            if not (d / extra).exists():
                fail(f"{family}: {extra} missing")
        audit = d / "bc_ic_gradient_audit.json"
        if family in required:
            if audit.exists():
                rows = json.loads(audit.read_text())
                comps = {r["component"] for r in rows}
                if not {"field", "pde", "bc", "ic"} <= comps:
                    fail(f"{family}: gradient audit missing components")
                if not all(r.get("classification") for r in rows):
                    fail(f"{family}: gradient audit row without classification")
            else:
                fail(f"{family}: bc_ic_gradient_audit.json missing")


if __name__ == "__main__":
    sys.exit(main())
