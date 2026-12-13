#!/usr/bin/env python3
"""R15.0/R15.1: generate LaTeX tables from raw R14 artifacts.

Rule: raw JSON -> this script -> paper/r15_fidelity/tables/*.tex.
Fails if a study is incomplete or has the wrong checkpoint count.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_r14_family as fam

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT = ROOT / "paper" / "r15_fidelity" / "tables"


def _load(rel):
    p = ROOT / rel
    if not p.exists():
        raise SystemExit(f"missing artifact: {rel}")
    return json.loads(p.read_text())


def _pct(x):
    return f"{x*100:+.2f}\\%"


def _f(x, d=4):
    return f"{x:+.{d}f}"


def _require(rec, n, name):
    got = rec.get("primary", {}).get("n_checkpoints") if "primary" in rec else rec.get("n_checkpoints")
    if got != n:
        raise SystemExit(f"{name}: expected {n} checkpoints, got {got}")


def cross_pde():
    d = _load("runs/r14_replication/statistics/cross_pde_summary_n6.json")
    fams = d["families"]
    for f, v in fams.items():
        if v.get("n_checkpoints") != 6:
            raise SystemExit(f"cross-pde {f}: expected 6 checkpoints")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Independent-checkpoint PDE-reweighting results (N=6 per family; checkpoint-level paired effects). $\Delta$ref is the numerical-reference diagnostic; the amended direct-source endpoint is Table~\ref{tab:agreement}.}",
        r"\label{tab:cross_pde}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"PDE & $N$ & Median $\Delta$PDE & 90\% CI & Improving & Median $\Delta$ref & Verdict \\",
        r"\midrule",
    ]
    verdict = {"burgers": "success", "poisson": "fragile", "allen_cahn": "neutral"}
    for f in ("burgers", "poisson", "allen_cahn"):
        v = fams[f]
        ci = v["delta_pde_rel"]["ci90"]
        label = {"burgers": "Burgers", "poisson": "Poisson",
                 "allen_cahn": "Allen-Cahn"}[f]
        lines.append(
            f"{label} & {v['n_checkpoints']} & "
            f"{_pct(v['delta_pde_rel']['median'])} & "
            f"[{_pct(ci[0])}, {_pct(ci[1])}] & "
            f"{v['delta_pde_rel']['n_improving']}/{v['n_checkpoints']} & "
            f"{_f(v['delta_field']['median'])} & {verdict[f]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (OUT / "cross_pde_main.tex").write_text("\n".join(lines))


def ablation():
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{PDE-off ablation (candidate $-$ standard; PDE-off removes the PDE term).}",
        r"\label{tab:ablation}", r"\begin{tabular}{lccc}", r"\toprule",
        r"PDE & Median $\Delta$PDE & Improving & Median $\Delta$ref \\", r"\midrule"]
    for f in ("burgers", "poisson", "allen_cahn"):
        d = _load(f"runs/r14_replication/{f}/analysis_n6/summary.json")
        a = d["ablation_pde_off"]
        label = {"burgers": "Burgers", "poisson": "Poisson",
                 "allen_cahn": "Allen-Cahn"}[f]
        lines.append(f"{label} & {_pct(a['delta_pde_rel']['median'])} & "
                     f"{a['delta_pde_rel']['n_checkpoints_improving']}/{a['n_checkpoints']} & "
                     f"{_f(a['delta_field']['median'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "objective_ablation.tex").write_text("\n".join(lines))


def architecture():
    d = _load("runs/r14_replication/r14_7_arch/poisson_fourier/poisson/analysis/summary.json")
    _require(d, 3, "architecture")
    s = d["primary"]
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Architecture variant: Poisson/Fourier (primary Poisson is tanh).}",
        r"\label{tab:architecture}", r"\begin{tabular}{lccccc}", r"\toprule",
        r"Variant & $N$ & Median $\Delta$PDE & Median $\Delta$field & H1 & H2 \\", r"\midrule",
        f"Poisson/Fourier & {s['n_checkpoints']} & {_pct(s['delta_pde_rel']['median'])} & "
        f"{_f(s['delta_field']['median'])} & "
        f"{'pass' if s['H1_physical_consistency']['pass'] else 'fail'} & "
        f"{'pass' if s['H2_field_non_inferiority']['pass'] else 'fail'} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "architecture_results.tex").write_text("\n".join(lines))


def layers():
    rows = []
    for layer, rel in ((0, "runs/r14_replication/r14_7_layers/layer0/burgers/analysis/summary.json"),
                       (2, "runs/r14_replication/r14_7_layers/layer2/burgers/analysis/summary.json")):
        d = _load(rel)
        _require(d, 3, f"layer{layer}")
        rows.append((layer, d["primary"]))
    prim = _load("runs/r14_replication/burgers/analysis_n6/summary.json")
    subset = [r for r in prim["per_checkpoint_primary"] if r["seed"] in (7, 33, 123)]
    rows.insert(1, (1, fam.summarize(subset)))
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Intervention-layer sensitivity (Burgers/Fourier; layers 0 and 2; layer 1 is the primary result).}",
        r"\label{tab:layers}", r"\begin{tabular}{lcccc}", r"\toprule",
        r"Layer & $N$ & Median $\Delta$PDE & Median $\Delta$field & H1/H2 \\", r"\midrule"]
    for layer, s in rows:
        lines.append(f"{layer} & {s['n_checkpoints']} & {_pct(s['delta_pde_rel']['median'])} & "
                     f"{_f(s['delta_field']['median'])} & "
                     f"{'pass' if s['H1_physical_consistency']['pass'] else 'fail'}/"
                     f"{'pass' if s['H2_field_non_inferiority']['pass'] else 'fail'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "layer_results.tex").write_text("\n".join(lines))


def derivative():
    d = _load("runs/r14_replication/r14_6_derivative/burgers/analysis/summary.json")
    if len(d["per_checkpoint"]) != 6:
        raise SystemExit("derivative: expected 6 checkpoints")
    import csv
    import numpy as np
    with (ROOT / "analysis" / "r15_revision" / "derivative_summary.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    amended = next(r for r in rows
                   if r["cohort"] == "n6" and r["decision"] == "D2_agreement")
    with (ROOT / "analysis" / "r15_revision" / "per_checkpoint_derivative.csv").open() as fh:
        per = [float(row["delta_agreement_abs"]) for row in csv.DictReader(fh)]
    rng = np.random.default_rng(0)
    boot = [float(np.median(rng.choice(per, size=len(per), replace=True)))
            for _ in range(10000)]
    lo, hi = float(np.percentile(boot, 5)), float(np.percentile(boot, 95))
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Derivative-aware DAS versus Standard (Burgers; $N=6$). "
        r"D1: median relative $u_{xx}$ change $\le-5\%$. D2: median field "
        r"change $\le+0.003$ and 90\% CI upper $\le+0.006$; the closed form "
        r"uses reference error ($\Delta$ref), the amended row uses "
        r"direct-source agreement ($\Delta A$). D3: median relative PDE "
        r"change $\le0$.}", r"\label{tab:derivative}",
        r"\begin{tabular}{lccc}", r"\toprule",
        r"Endpoint & Median & 90\% CI & Decision \\", r"\midrule",
        f"$\\Delta$PDE & {_pct(d['delta_pde_rel']['median'])} & "
        f"[{_pct(d['delta_pde_rel']['bootstrap']['lo'])}, {_pct(d['delta_pde_rel']['bootstrap']['hi'])}] & "
        f"D3: {'pass' if d['D3_physical_not_worse']['pass'] else 'fail'} \\\\",
        f"$\\Delta u_{{xx}}$ & {_pct(d['delta_uxx_rel']['median'])} & "
        f"[{_pct(d['delta_uxx_rel']['bootstrap']['lo'])}, {_pct(d['delta_uxx_rel']['bootstrap']['hi'])}] & "
        f"D1: {'pass' if d['D1_differential']['pass'] else 'fail'} \\\\",
        f"$\\Delta$ref & {_f(d['delta_field']['median'])} & "
        f"[{_f(d['delta_field']['bootstrap']['lo'])}, {_f(d['delta_field']['bootstrap']['hi'])}] & "
        f"D2: {'pass' if d['D2_field_non_inferiority']['pass'] else 'fail'} \\\\",
        f"$\\Delta A$ (amended) & {float(amended['median']):+.4f} & "
        f"[${lo:+.4f}$, ${hi:+.4f}$] & "
        f"D2: {'pass' if amended['pass'] == 'True' else 'fail'} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "derivative_results.tex").write_text("\n".join(lines))


def configurations():
    import torch
    rows = []
    specs = {"burgers": ("fourier", 6), "poisson": ("tanh", 6),
             "allen_cahn": ("fourier", 6)}
    for family, (arch, n) in specs.items():
        ckpt = ROOT / "runs" / "r11_causal_alignment" / "pinn" / f"{family}_{arch}_seed7" / "checkpoint.pt"
        cfg = torch.load(ckpt, map_location="cpu", weights_only=True)["config"]
        hidden = cfg["hidden_layers"]
        rows.append((family.replace("_", "-"), arch, n,
                     f"{len(hidden)}$\\times${hidden[0]}",
                     "yes" if cfg["fourier_embed"] else "no",
                     cfg["steps"], cfg["batch_size"], cfg["lr"]))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{PINN checkpoint configurations (six checkpoints per family).}",
             r"\label{tab:config}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r"PDE & arch & $N$ & hidden & Fourier & steps & batch & lr \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(str(x) for x in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "configurations.tex").write_text("\n".join(lines))


def metrics_table():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Fidelity metrics (all oriented so lower is better).}",
             r"\label{tab:metrics}", r"\begin{tabular}{p{0.22\columnwidth}p{0.68\columnwidth}}",
             r"\toprule", r"Metric & Definition \\", r"\midrule",
             r"Field & $\frac{1}{n}\sum_i \|\hat u_{cf,i}-u_{src,i}\|_2/\mathrm{RMS}(u_{src})$ \\",
             r"Differential & $\frac{1}{n}\sum_i \|\partial\hat u_{cf,i}-\partial u_{src,i}\|_2 / \overline{\|\partial u_{src}\|_2}$ \\",
             r"Physical & $\|\mathcal{N}_{\mu_{src}}[\hat u_{cf}]\|_2/\|\hat u_{cf}\|_2$ (global) \\",
             r"Agreement & scaled field error against the direct source output \\",
             r"Distribution & excess Mahalanobis; conditional target distance \\",
             r"BC/IC & mean-squared and maximum absolute violation (diagnostic) \\",
             r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "metrics.tex").write_text("\n".join(lines))


def _sci(x):
    mant, exp = f"{x:.2e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def solver_validation():
    d = _load("runs/r12_fidelity/metrics/solver_validation.json")
    fams = d["families"]
    for name in ("burgers", "allen_cahn"):
        if name not in fams:
            raise SystemExit(f"solver validation missing {name}")
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Reference-solver resolution check ($64/96/192$ Chebyshev "
        r"modes). Relative $L_2$ difference between successive resolutions; "
        r"lower is better. Poisson uses its closed-form solution.}",
        r"\label{tab:solver}", r"\begin{tabular}{lcc}", r"\toprule",
        r"Family & Coarse vs medium & Medium vs fine \\", r"\midrule",
        f"Burgers ($\\nu=0.03$) & {_sci(fams['burgers']['coarse_vs_medium'])} & "
        f"{_sci(fams['burgers']['medium_vs_fine'])} \\\\",
        f"Allen--Cahn ($\\varepsilon=0.05$) & "
        f"{_sci(fams['allen_cahn']['coarse_vs_medium'])} & "
        f"{_sci(fams['allen_cahn']['medium_vs_fine'])} \\\\",
        r"Poisson ($a=1.0$) & exact & exact \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "solver_validation.tex").write_text("\n".join(lines))


def controls():
    rows = []
    for family, label in (("poisson_tanh", "Poisson"),
                       ("burgers_fourier", "Burgers"),
                       ("allen_cahn_fourier", "Allen--Cahn")):
        d = _load(f"runs/r12_fidelity/reports/{family}_seed7.json")
        c = d["controls"]
        if c["full_donor"]["agreement_with_direct"] > 1e-6:
            raise SystemExit(f"{fam}: full-donor control is not exact")
        if c["no_swap"]["agreement_with_target"] > 1e-6:
            raise SystemExit(f"{fam}: no-swap control is not exact")
        rows.append((label, d["direct_vs_reference"]["mean"],
                     d["das_vs_reference"]["mean"],
                     c["no_swap"]["agreement_with_target"],
                     c["full_donor"]["agreement_with_direct"],
                     c["random"]["mean"], c["shuffled_donor"]["mean"]))
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Intervention controls at the R12 validation checkpoint "
        r"(seed 7; 12 pairs per family). $^\dagger$ Scaled field error against "
        r"the reference (lower is better). $^\ddagger$ Identity agreement: "
        r"no-swap against the target, full donor against the direct output; "
        r"both are exact by construction.}",
        r"\label{tab:controls}", r"\begin{tabular}{lcccccc}", r"\toprule",
        r"PDE & Direct$^\dagger$ & DAS$^\dagger$ & No-swap$^\ddagger$ & "
        r"Full donor$^\ddagger$ & Random$^\dagger$ & Shuffled$^\dagger$ \\",
        r"\midrule"]
    for r in rows:
        lines.append(f"{r[0]} & {r[1]:.4f} & {r[2]:.4f} & {r[3]:.4f} & "
                     f"{r[4]:.4f} & {r[5]:.4f} & {r[6]:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "controls.tex").write_text("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configurations()
    metrics_table()
    cross_pde()
    ablation()
    architecture()
    layers()
    derivative()
    solver_validation()
    controls()
    print(f"wrote 9 tables to {OUT}")


if __name__ == "__main__":
    main()
