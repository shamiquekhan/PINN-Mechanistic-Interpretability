#!/usr/bin/env python3
"""R15.5.2 -- numerical and statistical claim audit (read-only).

Every numeric claim in the R15 manuscript is checked against the frozen result
artifact that is supposed to support it.  The point is reproducibility: these
are the checks a reviewer would run by hand, made executable so drift is caught
mechanically.

Exit code is non-zero if any claim fails.  Writes a JSON report; touches
nothing under ``runs/``.

Usage::

    python scripts/audit_r15_5_2_claims.py --out docs/r15_5_2_audit.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT_DEFAULT = ROOT / "docs" / "r15_5_2_audit.json"


class Audit:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def check(self, item: str, claim: str, actual, expected, tol: float,
              source: str) -> None:
        if actual is None:
            ok = False
            delta = None
        else:
            delta = float(actual) - float(expected)
            ok = abs(delta) <= tol
        self.rows.append({
            "item": item, "claim": claim, "expected": expected,
            "actual": None if actual is None else float(actual),
            "abs_delta": None if delta is None else abs(delta),
            "tolerance": tol, "pass": bool(ok), "source": source,
        })

    def check_bool(self, item: str, claim: str, actual: bool, expected: bool,
                   source: str) -> None:
        self.rows.append({
            "item": item, "claim": claim, "expected": expected,
            "actual": bool(actual), "abs_delta": None, "tolerance": 0,
            "pass": bool(actual) == bool(expected), "source": source,
        })

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["pass"]]


def _load(rel: str) -> dict:
    return json.loads((BASE / rel).read_text())


def _pct(x: float) -> float:
    return 100.0 * x


def audit_results(a: Audit) -> None:
    cross = _load("statistics/cross_pde_summary_n6.json")["families"]

    b, p, ac = cross["burgers"], cross["poisson"], cross["allen_cahn"]
    src = "statistics/cross_pde_summary_n6.json"

    a.check("burgers", "median dPDE -11.45%", _pct(b["delta_pde_rel"]["median"]), -11.45, 0.01, src)
    a.check("burgers", "dPDE CI low -17.21%", _pct(b["delta_pde_rel"]["ci90"][0]), -17.21, 0.01, src)
    a.check("burgers", "dPDE CI high -6.98%", _pct(b["delta_pde_rel"]["ci90"][1]), -6.98, 0.01, src)
    a.check("burgers", "6/6 checkpoints improve", b["delta_pde_rel"]["n_improving"], 6, 0, src)
    a.check("burgers", "median field -0.0003", b["delta_field"]["median"], -0.0003, 1e-4, src)
    a.check("burgers", "field CI high +0.00067 <= 0.0015", b["delta_field"]["ci90"][1], 0.00067, 1e-5, src)
    a.check("burgers", "median uxx -7.79%", _pct(b["delta_uxx_rel_median"]), -7.79, 0.01, src)
    a.check("burgers", "sign test p=0.03125", b["delta_pde_rel"]["sign_p"], 0.03125, 1e-6, src)

    a.check("poisson", "median dPDE -7.74%", _pct(p["delta_pde_rel"]["median"]), -7.74, 0.01, src)
    a.check("poisson", "dPDE CI [-11.79,-4.41]", _pct(p["delta_pde_rel"]["ci90"][0]), -11.79, 0.01, src)
    a.check("poisson", "median field +0.0018", p["delta_field"]["median"], 0.0018, 1e-4, src)
    a.check("poisson", "field CI upper +0.0076", p["delta_field"]["ci90"][1], 0.0076, 1e-4, src)

    a.check("allen_cahn", "median dPDE -0.54%", _pct(ac["delta_pde_rel"]["median"]), -0.54, 0.01, src)
    a.check("allen_cahn", "dPDE CI high -0.20%", _pct(ac["delta_pde_rel"]["ci90"][1]), -0.20, 0.01, src)
    a.check("allen_cahn", "field CI upper +0.00005", ac["delta_field"]["ci90"][1], 0.00005, 1e-5, src)
    a.check("allen_cahn", "median uxx -0.12%", _pct(ac["delta_uxx_rel_median"]), -0.12, 0.01, src)


def audit_loo(a: Audit) -> None:
    """Poisson leave-one-out dropping seed 123 (retained in the primary)."""
    d = _load("poisson/analysis_n6/summary.json")
    loo = {row["dropped_seed"]: row for row in d["sensitivity_leave_one_checkpoint_out"]}
    row = loo[123]
    src = "poisson/analysis_n6/summary.json"
    a.check("poisson_loo", "drop seed 123 -> field +0.00136",
            row["median_delta_field"], 0.00136, 1e-5, src)
    a.check("poisson_loo", "drop seed 123 -> PDE -8.00%",
            _pct(row["median_delta_pde_rel"]), -8.00, 0.01, src)
    a.check_bool("poisson_loo", "primary retains seed 123",
                 123 in d["seeds"], True, src)


def audit_fixed_budget(a: Audit) -> None:
    cross = _load("statistics/cross_pde_summary_n6.json")["families"]
    a.check("fixed_budget", "poisson fixed-budget -7.12%",
            _pct(cross["poisson"]["fixed_budget"]["delta_pde_rel"]["median"]), -7.12, 0.01,
            "statistics/cross_pde_summary_n6.json")
    a.check("fixed_budget", "allen_cahn fixed-budget -1.07%",
            _pct(cross["allen_cahn"]["fixed_budget"]["delta_pde_rel"]["median"]), -1.07, 0.01,
            "statistics/cross_pde_summary_n6.json")

    fb = _load("burgers_fixed_budget/burgers/analysis/summary.json")["fixed_budget"]["primary"]
    src = "burgers_fixed_budget/burgers/analysis/summary.json"
    a.check("fixed_budget", "burgers fixed-budget N=5", fb["n_checkpoints"], 5, 0, src)
    a.check("fixed_budget", "burgers fixed-budget -13.33%",
            _pct(fb["delta_pde_rel"]["median"]), -13.33, 0.01, src)
    a.check("fixed_budget", "burgers fixed-budget field -0.0002",
            fb["delta_field"]["median"], -0.0002, 1e-4, src)


def audit_derivative(a: Audit) -> None:
    d = _load("r14_6_derivative/burgers/analysis/summary.json")
    src = "r14_6_derivative/burgers/analysis/summary.json"
    a.check("derivative", "median uxx -43.19%", _pct(d["delta_uxx_rel"]["median"]), -43.19, 0.01, src)
    a.check("derivative", "uxx CI low -51.02%", _pct(d["delta_uxx_rel"]["bootstrap"]["lo"]), -51.02, 0.01, src)
    a.check("derivative", "uxx CI high -35.49%", _pct(d["delta_uxx_rel"]["bootstrap"]["hi"]), -35.49, 0.01, src)
    a.check("derivative", "median PDE -21.18%", _pct(d["delta_pde_rel"]["median"]), -21.18, 0.01, src)
    a.check("derivative", "median field +0.0047", d["delta_field"]["median"], 0.0047, 1e-4, src)
    a.check_bool("derivative", "violates field non-inferiority (D2 fails)",
                 d["D2_field_non_inferiority"]["pass"], False, src)


def audit_architecture(a: Audit) -> None:
    d = _load("r14_7_arch/poisson_fourier/poisson/analysis/summary.json")["primary"]
    src = "r14_7_arch/poisson_fourier/poisson/analysis/summary.json"
    a.check("architecture", "Poisson/Fourier N=3", d["n_checkpoints"], 3, 0, src)
    a.check("architecture", "median PDE -6.43%", _pct(d["delta_pde_rel"]["median"]), -6.43, 0.01, src)
    a.check("architecture", "median field +0.0021", d["delta_field"]["median"], 0.0021, 1e-4, src)
    a.check_bool("architecture", "H2 passes", d["H2_field_non_inferiority"]["pass"], True, src)
    a.check_bool("architecture", "H1 fails", d["H1_physical_consistency"]["pass"], False, src)


def audit_layers(a: Audit) -> None:
    """Layers 0/1/2 must share the same matched seed subset."""
    subset = (7, 33, 123)
    for layer in (0, 2):
        d = _load(f"r14_7_layers/layer{layer}/burgers/analysis/summary.json")
        seeds = tuple(sorted(r["seed"] for r in d["per_checkpoint_primary"]))
        a.check_bool("layers", f"layer{layer} uses matched seeds {subset}",
                     seeds == subset, True,
                     f"r14_7_layers/layer{layer}/burgers/analysis/summary.json")
    a.check("layers", "layer0 median PDE -15.10%",
            _pct(_load("r14_7_layers/layer0/burgers/analysis/summary.json")["primary"]["delta_pde_rel"]["median"]),
            -15.10, 0.01, "r14_7_layers/layer0/burgers/analysis/summary.json")
    a.check("layers", "layer2 median PDE -25.03%",
            _pct(_load("r14_7_layers/layer2/burgers/analysis/summary.json")["primary"]["delta_pde_rel"]["median"]),
            -25.03, 0.01, "r14_7_layers/layer2/burgers/analysis/summary.json")

    # Layer 1 has no directory of its own: it is the matched seed subset of the
    # primary N=6 result, so recompute it rather than trusting the table.
    sys.path.insert(0, str(ROOT / "scripts"))
    from analyze_r14_family import summarize  # noqa: E402

    prim = _load("burgers/analysis_n6/summary.json")
    layer1 = summarize([r for r in prim["per_checkpoint_primary"]
                        if r["seed"] in subset])
    a.check("layers", "layer1 matched subset median PDE -6.98%",
            _pct(layer1["delta_pde_rel"]["median"]), -6.98, 0.01,
            "burgers/analysis_n6/summary.json (seeds 7,33,123)")
    a.check("layers", "layer1 matched subset median field -0.0001",
            layer1["delta_field"]["median"], -0.0001, 1e-4,
            "burgers/analysis_n6/summary.json (seeds 7,33,123)")


def audit_sampled_residual(a: Audit) -> None:
    """PDE endpoint is evaluated on the 96 locked test coordinates."""
    files = sorted(glob.glob(str(BASE / "*" / "seed*" / "*_init*.json")))
    n_tests = []
    for f in files:
        d = json.loads(Path(f).read_text())
        n_tests.append(d.get("coordinates", {}).get("n_test"))
    n_ok = sum(1 for n in n_tests if n == 96)
    a.check("sampled_residual", "all primary runs use n_test=96",
            n_ok, len(n_tests), 0, "*/seed*/*_init*.json (coordinates.n_test)")
    a.check("sampled_residual", "runs scanned", len(n_tests), 162, 0,
            "*/seed*/*_init*.json")


def audit_validation_selection(a: Audit) -> None:
    """Selected validation step per family/method, and step-0 counts.

    The manuscript originally asserted a Burgers-only N=5 result ("no run
    selected step 0") as if it held for the whole three-family N=6 study.
    These are the artifact-derived N=6 values, plus a provenance check that
    the old 1000/1250/1000 trio is indeed the earlier N=5 Burgers replication.
    """
    seeds = (7, 11, 22, 33, 42, 123)
    tab: dict[tuple[str, str], list[int]] = {}
    for f in sorted(glob.glob(str(BASE / "*" / "seed*" / "*_init*.json"))):
        d = json.loads(Path(f).read_text())
        if d["pinn_seed"] not in seeds:
            continue
        tab.setdefault((d["family"], d["mode"]), []).append(
            d["selection"]["selected_step"])

    expected = {
        ("burgers", "standard_raw"): 1250, ("burgers", "pde_norm"): 1375,
        ("burgers", "pde_off"): 1250,
        ("poisson", "standard_raw"): 1250, ("poisson", "pde_norm"): 1250,
        ("poisson", "pde_off"): 1250,
        ("allen_cahn", "standard_raw"): 750, ("allen_cahn", "pde_norm"): 750,
        ("allen_cahn", "pde_off"): 750,
    }
    for key, med in expected.items():
        actual = float(np.median(tab[key]))
        a.check("validation_selection",
                f"{key[0]}/{key[1]} median selected step {med}",
                actual, med, 0, "*/seed*/*_init*.json (selection.selected_step)")
    zeros_total = sum(1 for v in tab.values() for x in v if x == 0)
    a.check("validation_selection", "step-0 runs overall = 12 (Allen-Cahn)",
            zeros_total, 12, 0, "*/seed*/*_init*.json")
    zeros_ac = sum(1 for m in ("standard_raw", "pde_norm", "pde_off")
                   for x in tab[("allen_cahn", m)] if x == 0)
    a.check("validation_selection", "step-0 runs in Allen-Cahn = 12",
            zeros_ac, 12, 0, "*/seed*/*_init*.json")
    zeros_bp = sum(1 for fam in ("burgers", "poisson")
                   for m in ("standard_raw", "pde_norm", "pde_off")
                   for x in tab[(fam, m)] if x == 0)
    a.check("validation_selection", "step-0 runs in Burgers+Poisson = 0",
            zeros_bp, 0, 0, "*/seed*/*_init*.json")

    # Provenance check: the manuscript's 1000/1250/1000 medians and its "no
    # step-0" sentence are the Burgers-only N=5 replication, not N=6.
    b5: dict[str, list[int]] = {}
    for f in sorted(glob.glob(str(BASE / "burgers" / "seed*" / "*_init*.json"))):
        d = json.loads(Path(f).read_text())
        if d["pinn_seed"] == 33:  # the checkpoint added for N=6
            continue
        b5.setdefault(d["mode"], []).append(d["selection"]["selected_step"])
    for mode, med in (("standard_raw", 1000), ("pde_norm", 1250),
                      ("pde_off", 1000)):
        a.check("validation_selection",
                f"Burgers N=5 {mode} median {med} (manuscript provenance)",
                float(np.median(b5[mode])), med, 0,
                "burgers/seed*/** (seeds 7,11,22,42,123)")
    a.check("validation_selection", "Burgers N=5 step-0 runs = 0",
            sum(1 for v in b5.values() for x in v if x == 0), 0, 0,
            "burgers/seed*/** (seeds 7,11,22,42,123)")

    zeros_ac_each = [sum(1 for x in tab[("allen_cahn", m)] if x == 0)
                     for m in ("standard_raw", "pde_norm", "pde_off")]
    a.check("validation_selection", "step-0 runs per Allen-Cahn method = 4",
            float(min(zeros_ac_each)), 4, 0, "*/seed*/*_init*.json")


FINDINGS = [
    {
        "id": "R15.5.2-F1",
        "severity": "moderate",
        "status": "corrected",
        "location": "paper/r15_fidelity/sections/independent_replication.tex:47-54",
        "resolution": ("Corrected in this branch: the paragraph now reports the "
                       "N=6 medians and the 12 Allen-Cahn step-0 runs. The "
                       "validation-only selection rule and every result are "
                       "unchanged."),
        "claim": ("Validation-based selection chose a non-trivial step in every "
                  "run: median 1000 (Standard), 1250 (PDE-reweighted), 1000 "
                  "(PDE-off), and no run selected step 0."),
        "artifact": ("N=6 medians are 1250/1375/1250 (Burgers), 1250/1250/1250 "
                     "(Poisson) and 750/750/750 (Allen-Cahn). Twelve of 162 "
                     "runs selected step 0, all Allen-Cahn (four of 18 per "
                     "method, at seeds 11 and 123). The manuscript's "
                     "1000/1250/1000 trio and its zero step-0 count are the "
                     "earlier Burgers-only N=5 replication."),
        "impact": ("No H1/H2 decision changes: selection was validation-only, "
                   "frozen and applied uniformly; the fixed-budget check is "
                   "unaffected. The sentence is a scope error about which "
                   "cohort the numbers describe."),
        "proposed_correction": ("Validation selected a non-trivial step in "
                                "every Burgers and Poisson run (median 1250; "
                                "1375 for Burgers/PDE-reweighted) and in 42 of "
                                "54 Allen-Cahn runs (median 750). The other 12 "
                                "Allen-Cahn runs (four of 18 per method, at "
                                "seeds 11 and 123) selected step 0, the identity "
                                "alignment. The test set was never used for "
                                "selection."),
    },
    {
        "id": "R15.5.2-F2",
        "severity": "minor",
        "status": "documentation-note",
        "location": "paper/r15_fidelity/sections/independent_replication.tex:40-45",
        "claim": ("The multiplicity paragraph describes family-level "
                  "gatekeeping but not the protocol's Holm adjustment for "
                  "secondary endpoints."),
        "artifact": ("docs/r14_protocol.md:196-197 requires Holm adjustment "
                     "for secondary endpoints. The manuscript reports no "
                     "secondary-endpoint p-values, so no uncorrected secondary "
                     "inference is made."),
        "impact": "No numeric or inferential error; protocol-to-text gap only.",
        "proposed_correction": ("Optional clause: secondary endpoints are not "
                                "tested with reported p-values; any such test "
                                "would use Holm adjustment and be labelled "
                                "exploratory."),
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    a = Audit()
    audit_results(a)
    audit_loo(a)
    audit_fixed_budget(a)
    audit_derivative(a)
    audit_architecture(a)
    audit_layers(a)
    audit_sampled_residual(a)
    audit_validation_selection(a)

    report = {
        "stage": "r15_5_2_numerical_statistical_audit",
        "n_checks": len(a.rows),
        "n_failed": len(a.failed),
        "all_pass": not a.failed,
        "findings": FINDINGS,
        "checks": a.rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    for r in a.rows:
        mark = "PASS" if r["pass"] else "FAIL"
        print(f"  {mark}  [{r['item']}] {r['claim']}")
    print(f"\n{len(a.rows) - len(a.failed)}/{len(a.rows)} checks passed -> {args.out}")
    sys.exit(0 if not a.failed else 1)


if __name__ == "__main__":
    main()
