#!/usr/bin/env python3
"""R15.6 endpoint rerun: direct-source agreement as the primary field metric.

This script does not modify ``runs/``.  It reads the frozen R14 checkpoint
JSONs, reproduces the historical reference-error analysis as a validation
check, and writes the amended agreement-endpoint analysis to
``analysis/r15_revision/``.

Run:
    python analysis/r15_revision/recompute_endpoints.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs" / "r14_replication"
DERIV = BASE / "r14_6_derivative" / "burgers"
OUT = ROOT / "analysis" / "r15_revision"

FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS6 = (7, 11, 22, 33, 42, 123)
SEEDS5 = (7, 11, 22, 42, 123)
MODES = ("standard_raw", "pde_norm", "pde_off")

DELTA_U = 0.003
DELTA_U_CI = 0.006
DELTA_U_STRICT = 0.0015
H1_REL = -0.10
N_BOOT = 10000
BOOT_SEED = 0


# ---------------------------------------------------------------------------
# Loading and metrics
# ---------------------------------------------------------------------------

def _metrics(rec: dict, which: str = "test") -> dict:
    t = rec[which]
    der = t.get("derivative_relative_errors", {})
    return {
        "reference": float(t["field_error_vs_reference"]),
        "agreement": float(t["agreement_with_direct"]),
        "pde_global": float(t["pde_global_relative_l2"]),
        "pde_ex": float(t["pde_per_example_relative_mean"]),
        "uxx": None if der.get("u_xx") is None else float(der["u_xx"]),
    }


def load_family(family: str) -> Tuple[Dict[Tuple[int, str, int], dict], List[str]]:
    base = BASE / family
    runs: Dict[Tuple[int, str, int], dict] = {}
    missing: List[str] = []
    for seed in SEEDS6:
        for mode in MODES:
            for init in range(3):
                p = base / f"seed{seed}" / f"{mode}_init{init}.json"
                if p.exists():
                    runs[(seed, mode, init)] = json.loads(p.read_text())
                else:
                    missing.append(f"{family}/seed{seed}/{mode}_init{init}")
    return runs, missing


def load_derivative() -> Tuple[Dict[Tuple[int, str, int], dict], List[str]]:
    runs: Dict[Tuple[int, str, int], dict] = {}
    missing: List[str] = []
    for seed in SEEDS6:
        for init in range(3):
            p = DERIV / f"seed{seed}" / f"derivative_init{init}.json"
            if p.exists():
                runs[(seed, "derivative", init)] = json.loads(p.read_text())
            else:
                missing.append(f"derivative/seed{seed}/derivative_init{init}")
        for init in range(3):
            p = BASE / "burgers" / f"seed{seed}" / f"standard_raw_init{init}.json"
            if p.exists():
                runs[(seed, "standard_raw", init)] = json.loads(p.read_text())
            else:
                missing.append(f"burgers/seed{seed}/standard_raw_init{init}")
    return runs, missing


# ---------------------------------------------------------------------------
# Statistics (same conventions as scripts/analyze_r14_*.py)
# ---------------------------------------------------------------------------

def bootstrap_median(x: Iterable[float], seed: int = BOOT_SEED) -> dict:
    x = np.asarray(list(x), dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.array(
        [np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(N_BOOT)]
    )
    return {
        "point": float(np.median(x)),
        "ci90_lower": float(np.percentile(meds, 5)),
        "ci90_upper": float(np.percentile(meds, 95)),
        "n_boot": N_BOOT,
    }


def sign_test(x: Sequence[float]) -> dict:
    x = np.asarray(x, dtype=float)
    neg = int((x < 0).sum())
    pos = int((x > 0).sum())
    n = neg + pos
    if n == 0:
        return {"n": 0, "better": 0, "worse": 0, "p_two_sided": None}
    k = min(neg, pos)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"n": n, "better": neg, "worse": pos,
            "p_two_sided": float(min(1.0, p))}


def _endpoint_summary(values: Sequence[float]) -> dict:
    values = list(values)
    ci = bootstrap_median(values)
    return {
        "median": float(np.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "bootstrap": ci,
        "n_better": int(sum(v < 0 for v in values)),
        "n_worse": int(sum(v > 0 for v in values)),
        "n_zero": int(sum(v == 0 for v in values)),
        "sign_test": sign_test(values),
    }


def _h2(median: float, ci_upper: float, margin: float,
        ci_margin: Optional[float] = None) -> dict:
    ci_margin = margin if ci_margin is None else ci_margin
    return {
        "pass": bool(median <= margin and ci_upper <= ci_margin),
        "median": float(median),
        "ci90_upper": float(ci_upper),
        "median_margin": float(margin),
        "ci_margin": float(ci_margin),
    }


def leave_one_out(rows: List[dict], key: str) -> List[dict]:
    """Drop each checkpoint in turn; report the remaining median and CI."""
    out = []
    for drop in [r["seed"] for r in rows]:
        sub = [r[key] for r in rows if r["seed"] != drop and r.get(key) is not None]
        if len(sub) < 2:
            continue
        ci = bootstrap_median(sub)
        out.append({
            "dropped_seed": drop,
            "n": len(sub),
            "median": float(np.median(sub)),
            "ci90_lower": ci["ci90_lower"],
            "ci90_upper": ci["ci90_upper"],
        })
    return out


# ---------------------------------------------------------------------------
# Checkpoint effects
# ---------------------------------------------------------------------------

def checkpoint_effects(
    runs: Dict[Tuple[int, str, int], dict],
    candidate: str,
    reference: str,
    seeds: Sequence[int],
) -> Tuple[List[dict], List[str]]:
    rows: List[dict] = []
    missing: List[str] = []
    for seed in seeds:
        inits = [
            k for k in range(3)
            if (seed, candidate, k) in runs and (seed, reference, k) in runs
        ]
        if len(inits) != 3:
            missing.append(f"seed{seed}: {candidate} vs {reference} has {len(inits)} inits")
            continue
        d = {k: [] for k in
             ("reference_abs", "agreement_abs", "agreement_rel",
              "pde_rel", "pde_ex_rel", "uxx_rel")}
        per_init = []
        for k in inits:
            c = _metrics(runs[(seed, candidate, k)])
            r = _metrics(runs[(seed, reference, k)])
            ref_abs = c["reference"] - r["reference"]
            agree_abs = c["agreement"] - r["agreement"]
            agree_rel = agree_abs / r["agreement"]
            pde_rel = (c["pde_global"] - r["pde_global"]) / r["pde_global"]
            pde_ex_rel = (c["pde_ex"] - r["pde_ex"]) / r["pde_ex"]
            uxx_rel = (
                None if c["uxx"] is None or r["uxx"] in (None, 0.0)
                else (c["uxx"] - r["uxx"]) / r["uxx"]
            )
            d["reference_abs"].append(ref_abs)
            d["agreement_abs"].append(agree_abs)
            d["agreement_rel"].append(agree_rel)
            d["pde_rel"].append(pde_rel)
            d["pde_ex_rel"].append(pde_ex_rel)
            if uxx_rel is not None:
                d["uxx_rel"].append(uxx_rel)
            per_init.append({
                "init": k,
                "reference_abs": float(ref_abs),
                "agreement_abs": float(agree_abs),
                "agreement_rel": float(agree_rel),
                "pde_rel": float(pde_rel),
                "pde_ex_rel": float(pde_ex_rel),
                "uxx_rel": None if uxx_rel is None else float(uxx_rel),
            })
        row = {
            "seed": seed,
            "n_inits": len(inits),
            "reference_abs": float(np.mean(d["reference_abs"])),
            "agreement_abs": float(np.mean(d["agreement_abs"])),
            "agreement_rel": float(np.mean(d["agreement_rel"])),
            "pde_rel": float(np.mean(d["pde_rel"])),
            "pde_ex_rel": float(np.mean(d["pde_ex_rel"])),
            "uxx_rel": (float(np.mean(d["uxx_rel"])) if d["uxx_rel"] else None),
            "per_init": per_init,
        }
        rows.append(row)
    return rows, missing


def summarize_comparison(
    rows: List[dict],
    label: str,
) -> dict:
    if not rows:
        return {"label": label, "available": False, "n_checkpoints": 0}

    n = len(rows)
    reference = _endpoint_summary([r["reference_abs"] for r in rows])
    agreement = _endpoint_summary([r["agreement_abs"] for r in rows])
    agreement_rel = _endpoint_summary([r["agreement_rel"] for r in rows])
    pde = _endpoint_summary([r["pde_rel"] for r in rows])
    pde_ex = _endpoint_summary([r["pde_ex_rel"] for r in rows])
    uxx_rows = [r["uxx_rel"] for r in rows if r["uxx_rel"] is not None]
    uxx = _endpoint_summary(uxx_rows) if uxx_rows else None

    required = max(1, n - 1)
    h1 = {
        "pass": bool(pde["median"] <= H1_REL and pde["n_better"] >= required),
        "rule": f"median delta_PDE <= -0.10 and >= {required}/{n} checkpoints improve",
    }
    h2_ref = _h2(reference["median"], reference["bootstrap"]["ci90_upper"],
                 DELTA_U, DELTA_U_CI)
    h2_agree = _h2(agreement["median"], agreement["bootstrap"]["ci90_upper"],
                   DELTA_U, DELTA_U_CI)
    h2_agree_strict = _h2(agreement["median"],
                          agreement["bootstrap"]["ci90_upper"],
                          DELTA_U_STRICT, DELTA_U_STRICT)
    h2_agree_loose = _h2(agreement["median"],
                         agreement["bootstrap"]["ci90_upper"],
                         DELTA_U_CI, DELTA_U_CI)
    h2_agree_rel5 = _h2(agreement_rel["median"],
                        agreement_rel["bootstrap"]["ci90_upper"],
                        0.05, 0.05)
    h2_agree_rel5_guard = _h2(agreement_rel["median"],
                              agreement_rel["bootstrap"]["ci90_upper"],
                              0.05, 0.10)
    h2_agree_rel25 = _h2(agreement_rel["median"],
                         agreement_rel["bootstrap"]["ci90_upper"],
                         0.025, 0.025)
    h2_agree_rel75 = _h2(agreement_rel["median"],
                         agreement_rel["bootstrap"]["ci90_upper"],
                         0.075, 0.075)
    h3 = None
    if uxx is not None:
        h3 = {
            "support": bool(uxx["median"] <= 0.0),
            "role": "secondary; does not establish success",
        }

    return {
        "label": label,
        "available": True,
        "n_checkpoints": n,
        "endpoints": {
            "reference": {
                "delta_abs": reference,
                "note": "accuracy diagnostic; original protocol endpoint",
            },
            "agreement": {
                "delta_abs": agreement,
                "delta_rel": agreement_rel,
                "note": "amended primary field endpoint (Eq. 6)",
            },
        },
        "pde": pde,
        "pde_ex": pde_ex,
        "uxx": uxx,
        "H1": h1,
        "H2_reference": h2_ref,
        "H2_agreement": h2_agree,
        "H2_agreement_margins": {
            "strict_0p0015": h2_agree_strict,
            "primary_0p003_0p006": h2_agree,
            "loose_0p006": h2_agree_loose,
            "relative_2p5": h2_agree_rel25,
            "relative_5p0": h2_agree_rel5,
            "relative_5p0_ci10": h2_agree_rel5_guard,
            "relative_7p5": h2_agree_rel75,
        },
        "H3": h3,
        "overall_reference": bool(h1["pass"] and h2_ref["pass"]),
        "overall_agreement": bool(h1["pass"] and h2_agree["pass"]),
        "leave_one_out": {
            "reference": leave_one_out(rows, "reference_abs"),
            "agreement": leave_one_out(rows, "agreement_abs"),
            "agreement_rel": leave_one_out(rows, "agreement_rel"),
            "pde": leave_one_out(rows, "pde_rel"),
            "uxx": (leave_one_out(rows, "uxx_rel") if uxx_rows else None),
        },
        "per_checkpoint": rows,
    }


# ---------------------------------------------------------------------------
# Family and derivative summaries
# ---------------------------------------------------------------------------

def summarize_family(family: str) -> dict:
    runs, missing = load_family(family)
    out = {
        "family": family,
        "seeds_available": sorted({s for (s, _, _) in runs}),
        "missing": missing,
        "n6": {},
        "n5": {},
    }
    for label, seeds in (("n6", SEEDS6), ("n5", SEEDS5)):
        primary_rows, pm = checkpoint_effects(runs, "pde_norm", "standard_raw", seeds)
        ablation_rows, am = checkpoint_effects(runs, "pde_off", "standard_raw", seeds)
        out[label] = {
            "primary": summarize_comparison(primary_rows, "pde_norm vs standard_raw"),
            "ablation_pde_off": summarize_comparison(
                ablation_rows, "pde_off vs standard_raw"),
            "missing": {"primary": pm, "ablation": am},
        }
    return out


def summarize_derivative(seeds: Sequence[int] = SEEDS6,
                         cohort: str = "n6") -> dict:
    runs, missing = load_derivative()
    rows, m = checkpoint_effects(runs, "derivative", "standard_raw", seeds)

    d1_rule = -0.05
    d2 = summarize_comparison(rows, "derivative vs standard_raw")
    d1 = {
        "pass": bool(
            d2["uxx"] is not None
            and d2["uxx"]["median"] <= d1_rule
            and d2["uxx"]["n_better"] >= len(rows) - 1
        ),
        "rule": "median relative u_xx <= -0.05 and >= 5/6 improve",
    }
    d3 = {
        "pass": bool(d2["pde"]["median"] <= 0.0),
        "rule": "median relative PDE <= 0",
    }
    return {
        "family": "burgers",
        "cohort": cohort,
        "seeds": list(seeds),
        "source": "r14_6_derivative",
        "missing": missing,
        "n_checkpoints": len(rows),
        "D1_differential": d1,
        "D2_reference": d2["H2_reference"],
        "D2_agreement": d2["H2_agreement"],
        "D2_agreement_margins": d2["H2_agreement_margins"],
        "D3_physical": d3,
        "overall_reference": bool(d1["pass"] and d2["H2_reference"]["pass"] and d3["pass"]),
        "overall_agreement": bool(d1["pass"] and d2["H2_agreement"]["pass"] and d3["pass"]),
        "endpoints": d2["endpoints"],
        "pde": d2["pde"],
        "uxx": d2["uxx"],
        "leave_one_out": d2["leave_one_out"],
        "per_checkpoint": rows,
    }


# ---------------------------------------------------------------------------
# Validation against the frozen summaries
# ---------------------------------------------------------------------------

def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def validate(families: dict, derivative: dict) -> dict:
    checks = []

    def add(name: str, got: float, want: float, tol: float = 1e-9):
        ok = _close(got, want, tol)
        checks.append({"check": name, "got": float(got), "want": float(want),
                       "abs_diff": abs(float(got) - float(want)), "pass": ok})

    for fam in FAMILIES:
        for label, subdir in (("n6", "analysis_n6"), ("n5", "analysis")):
            p = BASE / fam / subdir / "summary.json"
            if not p.exists():
                checks.append({"check": f"{fam}/{label} summary exists",
                               "pass": False, "note": str(p)})
                continue
            frozen = json.loads(p.read_text())
            summary = families[fam][label]["primary"]
            add(f"{fam}/{label} reference median",
                summary["endpoints"]["reference"]["delta_abs"]["median"],
                frozen["primary"]["delta_field"]["median"])
            add(f"{fam}/{label} reference CI low",
                summary["endpoints"]["reference"]["delta_abs"]["bootstrap"]["ci90_lower"],
                frozen["primary"]["delta_field"]["bootstrap"]["ci90_lower"])
            add(f"{fam}/{label} reference CI high",
                summary["endpoints"]["reference"]["delta_abs"]["bootstrap"]["ci90_upper"],
                frozen["primary"]["delta_field"]["bootstrap"]["ci90_upper"])
            add(f"{fam}/{label} PDE median",
                summary["pde"]["median"],
                frozen["primary"]["delta_pde_rel"]["median"])
            add(f"{fam}/{label} uxx median",
                summary["uxx"]["median"],
                frozen["primary"]["delta_uxx_rel"]["median"])
            add(f"{fam}/{label} agreement rel median",
                summary["endpoints"]["agreement"]["delta_rel"]["median"],
                frozen["primary"]["delta_agreement_rel"]["median"])

    p = DERIV / "analysis" / "summary.json"
    if p.exists():
        frozen = json.loads(p.read_text())
        add("derivative reference median",
            derivative["endpoints"]["reference"]["delta_abs"]["median"],
            frozen["delta_field"]["median"])
        add("derivative PDE median",
            derivative["pde"]["median"],
            frozen["delta_pde_rel"]["median"])
        add("derivative uxx median",
            derivative["uxx"]["median"],
            frozen["delta_uxx_rel"]["median"])
        frozen_agree = [r["delta_agreement_rel"] for r in frozen["per_checkpoint"]]
        add("derivative agreement rel median",
            derivative["endpoints"]["agreement"]["delta_rel"]["median"],
            float(np.median(frozen_agree)))
    else:
        checks.append({"check": "derivative summary exists", "pass": False})

    return {
        "all_pass": all(c["pass"] for c in checks if "pass" in c),
        "n_checks": len(checks),
        "n_pass": sum(1 for c in checks if c.get("pass")),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fieldnames})


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_outputs(families: dict, derivative: dict, derivative_n5: dict,
                  validation: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    record = {
        "stage": "r15_6_endpoint_rerun",
        "amendment": "docs/r15_6_field_endpoint_amendment.md",
        "decision": "direct-source agreement is the primary field endpoint; reference error is a secondary accuracy diagnostic",
        "frozen_inputs": [
            "runs/r14_replication",
            "runs/r14_replication/r14_6_derivative",
        ],
        "families": families,
        "derivative": derivative,
        "derivative_n5": derivative_n5,
        "validation": validation,
    }
    (OUT / "endpoint_results.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n")

    # Per-checkpoint primary
    rows = []
    for fam in FAMILIES:
        for label in ("n6", "n5"):
            for r in families[fam][label]["primary"]["per_checkpoint"]:
                rows.append({
                    "family": fam,
                    "n_checkpoints": label,
                    "seed": r["seed"],
                    "n_inits": r["n_inits"],
                    "delta_reference_abs": r["reference_abs"],
                    "delta_agreement_abs": r["agreement_abs"],
                    "delta_agreement_rel": r["agreement_rel"],
                    "delta_pde_rel": r["pde_rel"],
                    "delta_pde_ex_rel": r["pde_ex_rel"],
                    "delta_uxx_rel": r["uxx_rel"],
                })
    _write_csv(OUT / "per_checkpoint_primary.csv", rows, [
        "family", "n_checkpoints", "seed", "n_inits",
        "delta_reference_abs", "delta_agreement_abs", "delta_agreement_rel",
        "delta_pde_rel", "delta_pde_ex_rel", "delta_uxx_rel",
    ])

    # Per-checkpoint derivative
    rows = []
    for r in derivative["per_checkpoint"]:
        rows.append({
            "seed": r["seed"],
            "n_inits": r["n_inits"],
            "delta_reference_abs": r["reference_abs"],
            "delta_agreement_abs": r["agreement_abs"],
            "delta_agreement_rel": r["agreement_rel"],
            "delta_pde_rel": r["pde_rel"],
            "delta_uxx_rel": r["uxx_rel"],
        })
    _write_csv(OUT / "per_checkpoint_derivative.csv", rows, [
        "seed", "n_inits", "delta_reference_abs", "delta_agreement_abs",
        "delta_agreement_rel", "delta_pde_rel", "delta_uxx_rel",
    ])

    # Endpoint summary
    rows = []
    for fam in FAMILIES:
        for label in ("n6", "n5"):
            s = families[fam][label]["primary"]
            for endpoint in ("reference", "agreement"):
                e = s["endpoints"][endpoint]["delta_abs"]
                rows.append({
                    "family": fam,
                    "n_checkpoints": label,
                    "endpoint": endpoint,
                    "median": e["median"],
                    "ci90_lower": e["bootstrap"]["ci90_lower"],
                    "ci90_upper": e["bootstrap"]["ci90_upper"],
                    "n_better": e["n_better"],
                    "n_worse": e["n_worse"],
                    "n_zero": e["n_zero"],
                    "sign_p": e["sign_test"]["p_two_sided"],
                    "H1": s["H1"]["pass"],
                    "H2": (s["H2_reference"]["pass"] if endpoint == "reference"
                           else s["H2_agreement"]["pass"]),
                    "overall": (s["overall_reference"] if endpoint == "reference"
                                else s["overall_agreement"]),
                })
    _write_csv(OUT / "endpoint_summary.csv", rows, [
        "family", "n_checkpoints", "endpoint", "median", "ci90_lower",
        "ci90_upper", "n_better", "n_worse", "n_zero", "sign_p",
        "H1", "H2", "overall",
    ])

    # Margin sensitivity
    rows = []
    for fam in FAMILIES:
        for label in ("n6", "n5"):
            s = families[fam][label]["primary"]
            for name, h in s["H2_agreement_margins"].items():
                rows.append({
                    "family": fam,
                    "n_checkpoints": label,
                    "endpoint": "agreement",
                    "margin": name,
                    "median": h["median"],
                    "ci90_upper": h["ci90_upper"],
                    "median_margin": h["median_margin"],
                    "ci_margin": h["ci_margin"],
                    "pass": h["pass"],
                })
            h = s["H2_reference"]
            rows.append({
                "family": fam,
                "n_checkpoints": label,
                "endpoint": "reference",
                "margin": "primary_0p003_0p006",
                "median": h["median"],
                "ci90_upper": h["ci90_upper"],
                "median_margin": h["median_margin"],
                "ci_margin": h["ci_margin"],
                "pass": h["pass"],
            })
    _write_csv(OUT / "margin_sensitivity.csv", rows, [
        "family", "n_checkpoints", "endpoint", "margin", "median",
        "ci90_upper", "median_margin", "ci_margin", "pass",
    ])

    # Leave-one-out intervals
    rows = []
    for fam in FAMILIES:
        for label in ("n6", "n5"):
            s = families[fam][label]["primary"]
            for endpoint in ("reference", "agreement", "pde", "uxx"):
                for r in (s["leave_one_out"].get(endpoint) or []):
                    rows.append({
                        "family": fam,
                        "n_checkpoints": label,
                        "endpoint": endpoint,
                        "dropped_seed": r["dropped_seed"],
                        "n": r["n"],
                        "median": r["median"],
                        "ci90_lower": r["ci90_lower"],
                        "ci90_upper": r["ci90_upper"],
                    })
    for cohort, rec in (("n6", derivative), ("n5", derivative_n5)):
        for endpoint in ("reference", "agreement", "pde", "uxx"):
            for r in (rec["leave_one_out"].get(endpoint) or []):
                rows.append({
                    "family": "burgers_derivative",
                    "n_checkpoints": cohort,
                    "endpoint": endpoint,
                    "dropped_seed": r["dropped_seed"],
                    "n": r["n"],
                    "median": r["median"],
                    "ci90_lower": r["ci90_lower"],
                    "ci90_upper": r["ci90_upper"],
                })
    _write_csv(OUT / "leave_one_out.csv", rows, [
        "family", "n_checkpoints", "endpoint", "dropped_seed", "n",
        "median", "ci90_lower", "ci90_upper",
    ])

    # Derivative summary (N=6 primary, N=5 sensitivity)
    rows = []
    for cohort, rec in (("n6", derivative), ("n5", derivative_n5)):
        for name, h in (
            ("D2_reference", rec["D2_reference"]),
            ("D2_agreement", rec["D2_agreement"]),
        ):
            rows.append({
                "cohort": cohort,
                "decision": name,
                "median": h["median"],
                "ci90_upper": h["ci90_upper"],
                "median_margin": h["median_margin"],
                "ci_margin": h["ci_margin"],
                "pass": h["pass"],
            })
        for name, h in rec["D2_agreement_margins"].items():
            rows.append({
                "cohort": cohort,
                "decision": f"D2_agreement_{name}",
                "median": h["median"],
                "ci90_upper": h["ci90_upper"],
                "median_margin": h["median_margin"],
                "ci_margin": h["ci_margin"],
                "pass": h["pass"],
            })
    _write_csv(OUT / "derivative_summary.csv", rows, [
        "cohort", "decision", "median", "ci90_upper", "median_margin",
        "ci_margin", "pass",
    ])

    # README
    lines = [
        "# R15.6 endpoint rerun",
        "",
        "Generated by `analysis/r15_revision/recompute_endpoints.py`.",
        "The amendment is `docs/r15_6_field_endpoint_amendment.md`.",
        "Frozen inputs under `runs/` were read only.",
        "",
        "## Validation against the frozen reference-endpoint summaries",
        "",
        f"- checks: {validation['n_pass']}/{validation['n_checks']} pass",
        f"- all pass: {validation['all_pass']}",
        "",
        "## Primary verdicts (N=6)",
        "",
        "| Family | H1 PDE | H2 reference | H2 agreement | Overall agreement |",
        "| --- | --- | --- | --- | --- |",
    ]
    for fam in FAMILIES:
        s = families[fam]["n6"]["primary"]
        lines.append(
            f"| {fam} | {s['H1']['pass']} | {s['H2_reference']['pass']} | "
            f"{s['H2_agreement']['pass']} | {s['overall_agreement']} |")
    lines += [
        "",
        "## Field effects (N=6, median [90% CI])",
        "",
        "| Family | Reference | Agreement |",
        "| --- | --- | --- |",
    ]
    for fam in FAMILIES:
        s = families[fam]["n6"]["primary"]
        r = s["endpoints"]["reference"]["delta_abs"]
        a = s["endpoints"]["agreement"]["delta_abs"]
        lines.append(
            f"| {fam} | {r['median']:+.5f} "
            f"[{r['bootstrap']['ci90_lower']:+.5f}, {r['bootstrap']['ci90_upper']:+.5f}] | "
            f"{a['median']:+.5f} "
            f"[{a['bootstrap']['ci90_lower']:+.5f}, {a['bootstrap']['ci90_upper']:+.5f}] |")
    lines += [
        "",
        "## Derivative-aware Burgers",
        "",
        "| Cohort | D1 | D2 reference | D2 agreement | D3 | Overall ref | Overall agree |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cohort, rec in (("N=6", derivative), ("N=5", derivative_n5)):
        lines.append(
            f"| {cohort} | {rec['D1_differential']['pass']} | "
            f"{rec['D2_reference']['pass']} | {rec['D2_agreement']['pass']} | "
            f"{rec['D3_physical']['pass']} | {rec['overall_reference']} | "
            f"{rec['overall_agreement']} |")
    lines += [
        "",
        "D2 agreement is the amended endpoint; D2 reference is the original",
        "accuracy endpoint. The N=5 row is a sensitivity analysis, not the",
        "primary derivative cohort.",
        "",
        "See `endpoint_results.json` for per-checkpoint values and all margins.",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines))

    # Manifest is generated by make_manifest.py after the diagnostics and
    # table scripts have run; keeping it out of this step avoids recording a
    # partial evidence set.


def main() -> None:
    families = {fam: summarize_family(fam) for fam in FAMILIES}
    derivative = summarize_derivative(SEEDS6, "n6")
    derivative_n5 = summarize_derivative(SEEDS5, "n5")
    validation = validate(families, derivative)
    write_outputs(families, derivative, derivative_n5, validation)

    print(f"validation: {validation['n_pass']}/{validation['n_checks']} checks pass")
    for fam in FAMILIES:
        for label in ("n6", "n5"):
            s = families[fam][label]["primary"]
            a = s["endpoints"]["agreement"]["delta_abs"]
            r = s["endpoints"]["reference"]["delta_abs"]
            print(
                f"{fam:10s} {label}: "
                f"ref {r['median']:+.5f} [{r['bootstrap']['ci90_lower']:+.5f},"
                f"{r['bootstrap']['ci90_upper']:+.5f}] "
                f"agree {a['median']:+.5f} [{a['bootstrap']['ci90_lower']:+.5f},"
                f"{a['bootstrap']['ci90_upper']:+.5f}] "
                f"H1={s['H1']['pass']} H2ref={s['H2_reference']['pass']} "
                f"H2agree={s['H2_agreement']['pass']}")
    d = derivative
    print(
        f"derivative N=6: D1={d['D1_differential']['pass']} "
        f"D2ref={d['D2_reference']['pass']} D2agree={d['D2_agreement']['pass']} "
        f"D3={d['D3_physical']['pass']} overall_ref={d['overall_reference']} "
        f"overall_agree={d['overall_agreement']}")
    d5 = derivative_n5
    print(
        f"derivative N=5: D1={d5['D1_differential']['pass']} "
        f"D2ref={d5['D2_reference']['pass']} D2agree={d5['D2_agreement']['pass']} "
        f"D3={d5['D3_physical']['pass']} overall_ref={d5['overall_reference']} "
        f"overall_agree={d5['overall_agreement']}")
    if not validation["all_pass"]:
        print("VALIDATION FAILED")
        for c in validation["checks"]:
            if not c.get("pass"):
                print(" ", c)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
