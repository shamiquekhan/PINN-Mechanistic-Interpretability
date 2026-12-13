#!/usr/bin/env python3
"""Generate the R15.6 amendment tables from the endpoint analysis.

The original reference-error tables are not touched.  This script writes:

* ``cross_pde_agreement.tex`` -- the amended primary endpoint;
* ``margin_sensitivity.tex`` -- the pre-declared margin-transfer grid;
* ``architecture_results.tex`` / ``layer_results.tex`` -- both field targets;
* ``metrics.tex`` -- corrected metric definitions.

Run after ``recompute_endpoints.py`` and ``summarize_diagnostics.py``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "analysis" / "r15_revision"
SRC_TABLES = ROOT / "paper" / "r15_fidelity" / "tables"
SUB_TABLES = ROOT / "paper" / "r15_tai_submission" / "tables"

LABELS = {"burgers": "Burgers", "poisson": "Poisson",
          "allen_cahn": "Allen--Cahn"}


def _f(x: float, digits: int = 5) -> str:
    return f"{x:+.{digits}f}"


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}\\%"


def _ci(lo: float, hi: float, digits: int = 5) -> str:
    return f"[{_f(lo, digits)}, {_f(hi, digits)}]"


def _write(name: str, lines: list[str]) -> None:
    text = "\n".join(lines).rstrip("\n") + "\n"
    for d in (SRC_TABLES, SUB_TABLES):
        (d / name).write_text(text)


def cross_pde_agreement() -> None:
    d = json.loads((AN / "endpoint_results.json").read_text())
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Amended primary field endpoint: direct-source agreement "
        r"(N=6 per family; checkpoint-level paired effects; negative is "
        r"better). H2 uses the original absolute $0.003/0.006$ margins. "
        r"$^{*}$ Passes the absolute rule but fails the strict $0.0015$ and "
        r"the $2.5\%$ and $5\%$ relative rules; it also fails at N=5 and "
        r"under leave-one-out (Section~\ref{sec:replication}). The original "
        r"reference-error analysis is Table~\ref{tab:cross_pde}.}",
        r"\label{tab:agreement}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"PDE & $N$ & Median $\Delta A$ & 90\% CI & Improving & Rel. $\Delta A$ & H2 ($A$) & H2 (ref.) \\",
        r"\midrule",
    ]
    for fam in ("burgers", "poisson", "allen_cahn"):
        s = d["families"][fam]["n6"]["primary"]
        e = s["endpoints"]["agreement"]["delta_abs"]
        rel = s["H2_agreement_margins"]["relative_5p0"]["median"]
        ci = e["bootstrap"]
        h2a = "pass" if s["H2_agreement"]["pass"] else "fail"
        h2r = "pass" if s["H2_reference"]["pass"] else "fail"
        if fam == "poisson":
            h2a += r"$^{*}$"
        lines.append(
            f"{LABELS[fam]} & 6 & {_f(e['median'])} & "
            f"{_ci(ci['ci90_lower'], ci['ci90_upper'])} & "
            f"{e['n_better']}/6 & {_pct(rel)} & {h2a} & {h2r} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    _write("cross_pde_agreement.tex", lines)


def margin_sensitivity() -> None:
    rows = {}
    with (AN / "margin_sensitivity.csv").open() as fh:
        for row in csv.DictReader(fh):
            if row["n_checkpoints"] != "n6" or row["endpoint"] != "agreement":
                continue
            rows[(row["family"], row["margin"])] = row["pass"] == "True"
    with (AN / "derivative_summary.csv").open() as fh:
        for row in csv.DictReader(fh):
            if row["cohort"] != "n6" or not row["decision"].startswith(
                    "D2_agreement"):
                continue
            rule = row["decision"].replace("D2_agreement_", "")
            if rule == "strict_0p0015":
                key = "strict_0p0015"
            elif rule == "primary_0p003_0p006":
                key = "primary_0p003_0p006"
            elif rule == "loose_0p006":
                key = "loose_0p006"
            elif rule == "relative_2p5":
                key = "relative_2p5"
            elif rule == "relative_5p0":
                key = "relative_5p0"
            elif rule == "relative_5p0_ci10":
                key = "relative_5p0_ci10"
            elif rule == "relative_7p5":
                key = "relative_7p5"
            else:
                continue
            rows[("derivative", key)] = row["pass"] == "True"
    cols = [
        ("primary_0p003_0p006", r"$0.003/0.006$"),
        ("strict_0p0015", r"$0.0015$"),
        ("relative_2p5", r"$2.5\%$"),
        ("relative_5p0", r"$5\%$"),
        ("relative_7p5", r"$7.5\%$"),
        ("relative_5p0_ci10", r"$5\%/10\%$"),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Transfer of the H2 field margin to the agreement scale. "
        r"Each cell asks whether both the median and the 90\% CI upper bound "
        r"satisfy the bound. The original absolute rule is $0.003/0.006$; "
        r"the relative rule divides by the paired Standard agreement. "
        r"All rules are reported; no rule is selected after seeing the "
        r"results.}",
        r"\label{tab:margins}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Cohort & \multicolumn{2}{c}{Absolute} & \multicolumn{3}{c}{Relative} & CI guard \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r" & $0.003/0.006$ & $0.0015$ & $2.5\%$ & $5\%$ & $7.5\%$ & $5\%/10\%$ \\",
        r"\midrule",
    ]
    for fam in ("burgers", "poisson", "allen_cahn"):
        cells = [("pass" if rows[(fam, key)] else "fail") for key, _ in cols]
        lines.append(f"{LABELS[fam]} & " + " & ".join(cells) + r" \\")
    cells = [("pass" if rows[("derivative", key)] else "fail")
             for key, _ in cols]
    lines.append(r"\midrule")
    lines.append(r"Burgers, deriv. & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    _write("margin_sensitivity.tex", lines)


def _secondary() -> dict:
    d = json.loads((AN / "diagnostics" / "summary.json").read_text())
    out = {}
    for row in d["secondary_cohorts"]:
        out[(row["cohort"], row["endpoint"])] = row
    return out


def architecture() -> None:
    sec = _secondary()
    a = sec[("poisson_fourier", "agreement")]
    r = sec[("poisson_fourier", "reference")]
    h2a = "pass" if a["median_delta"] <= 0.003 and a["ci90_upper"] <= 0.006 else "fail"
    h2r = "pass" if r["median_delta"] <= 0.003 and r["ci90_upper"] <= 0.006 else "fail"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Architecture variant: Poisson/Fourier (primary Poisson is "
        r"tanh). $\Delta A$ is the amended agreement endpoint; "
        r"$\Delta$ref is the numerical-reference diagnostic.}",
        r"\label{tab:architecture}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Variant & $N$ & $\Delta$PDE & $\Delta A$ & $\Delta$ref & H1 & H2 ($A$) & H2 (ref.) \\",
        r"\midrule",
        f"Poisson/Fourier & 3 & -6.43\\% & {_f(a['median_delta'], 4)} & "
        f"{_f(r['median_delta'], 4)} & fail & {h2a} & {h2r} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]
    _write("architecture_results.tex", lines)


def layers() -> None:
    sec = _secondary()
    pde = {0: "-15.10\\%", 1: "-6.98\\%", 2: "-25.03\\%"}
    h1 = {0: "pass", 1: "fail", 2: "pass"}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Intervention-layer sensitivity (Burgers/Fourier; layers 0 "
        r"and 2 are separate cohorts; layer 1 is the primary result). "
        r"$\Delta A$ is the amended agreement endpoint; $\Delta$ref is the "
        r"reference diagnostic.}",
        r"\label{tab:layers}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Layer & $N$ & $\Delta$PDE & $\Delta A$ & $\Delta$ref & H1 & H2 ($A$) & H2 (ref.) \\",
        r"\midrule",
    ]
    for layer in (0, 1, 2):
        a = sec[(f"burgers_layer{layer}", "agreement")]
        r = sec[(f"burgers_layer{layer}", "reference")]
        h2a = ("pass" if a["median_delta"] <= 0.003
               and a["ci90_upper"] <= 0.006 else "fail")
        h2r = ("pass" if r["median_delta"] <= 0.003
               and r["ci90_upper"] <= 0.006 else "fail")
        lines.append(
            f"{layer} & 3 & {pde[layer]} & {_f(a['median_delta'], 4)} & "
            f"{_f(r['median_delta'], 4)} & {h1[layer]} & {h2a} & {h2r} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    _write("layer_results.tex", lines)


def metrics() -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Fidelity metrics (all oriented so lower is better). The "
        r"field endpoint is agreement with the direct source; reference error "
        r"is a secondary accuracy diagnostic.}",
        r"\label{tab:metrics}",
        r"\begin{tabular}{p{0.22\columnwidth}p{0.68\columnwidth}}",
        r"\toprule",
        r"Metric & Definition \\",
        r"\midrule",
        r"Field ($A$) & $\frac{1}{n}\sum_i \|\hat u_{cf,i}-u_{src,i}\|_2/\mathrm{RMS}(u_{src})$ (primary) \\",
        r"Reference & $\frac{1}{n}\sum_i \|\hat u_{cf,i}-y_{ref,i}\|_2/\mathrm{RMS}(y_{ref})$ (secondary) \\",
        r"Differential & $\frac{1}{n}\sum_i \|\partial\hat u_{cf,i}-\partial u_{src,i}\|_2 / \overline{\|\partial u_{src}\|_2}$ \\",
        r"Physical & $\|\mathcal{N}_{\mu_{src}}[\hat u_{cf}]\|_2/\|\hat u_{cf}\|_2$ (global) \\",
        r"Distribution & excess Mahalanobis; conditional target distance \\",
        r"BC/IC & mean and maximum violation at source inputs (diagnostic) \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]
    _write("metrics.tex", lines)


if __name__ == "__main__":
    cross_pde_agreement()
    margin_sensitivity()
    architecture()
    layers()
    metrics()
    print("wrote R15.6 tables to both manuscript copies")
