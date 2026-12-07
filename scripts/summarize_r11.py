#!/usr/bin/env python3
"""Render the R11 campaign summary from committed JSON artifacts.

The output is machine-generated; do not hand-edit it.  Manuscript prose
should cite the artifact paths, not copy numbers from this file without the
R11 grounding check passing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.r11_paths import confirmatory_reports
RUNS = ROOT / "runs" / "r11_causal_alignment"


def fmt(x, digits=3):
    if x is None:
        return "--"
    try:
        if not (x == x):
            return "--"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def main() -> None:
    reports = [json.loads(p.read_text()) for p in confirmatory_reports(RUNS)]
    agg_path = RUNS / "aggregate.json"
    agg = json.loads(agg_path.read_text()) if agg_path.exists() else {}
    cell_path = RUNS / "cell_table.json"
    cells = json.loads(cell_path.read_text()) if cell_path.exists() else {}

    lines = ["# R11 causal-alignment results", ""]
    lines.append(f"Reports: {len(reports)}. Aggregate: `{agg_path.relative_to(ROOT)}`.")
    lines.append("")
    lines.append("## Per-cell primary endpoint")
    lines.append("")
    lines.append("| Cell | Seeds | DAS | PCA | SAE | Probe | Random | DAS-random | p (Holm) | Verdicts |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for cell, row in cells.items():
        m = row["methods"]
        comp = row["comparisons"].get("random", {})
        verdicts = row.get("verdicts", {})
        vtxt = ", ".join(f"{k}={v}" for k, v in verdicts.items() if v)
        lines.append(
            "| " + " | ".join([
                cell,
                str(row.get("n_seeds", "")),
                fmt(m.get("das", {}).get("mean")),
                fmt(m.get("pca", {}).get("mean")),
                fmt(m.get("sae", {}).get("mean")),
                fmt(m.get("probe", {}).get("mean")),
                fmt(m.get("random", {}).get("mean")),
                fmt(comp.get("mean_advantage")),
                fmt(comp.get("p_holm")),
                vtxt,
            ]) + " |"
        )
    lines.append("")
    lines.append("## Physics consistency")
    lines.append("")
    lines.append("| Cell | DAS residual | PCA | SAE | Random |")
    lines.append("| --- | --- | --- | --- | --- |")
    for cell, row in cells.items():
        r = row.get("residuals", {})
        lines.append("| " + " | ".join([
            cell, fmt(r.get("das")), fmt(r.get("pca")),
            fmt(r.get("sae")), fmt(r.get("random")),
        ]) + " |")
    lines.append("")
    if agg:
        lines.append("## Pooled comparisons")
        lines.append("")
        lines.append("| Comparison | Mean advantage | 95% CI | p (raw) | p (Holm) | Seeds positive |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for name, c in agg.get("pooled_comparisons", {}).items():
            lines.append("| " + " | ".join([
                name, fmt(c.get("mean_advantage")),
                f"[{fmt(c.get('ci_lower'))}, {fmt(c.get('ci_upper'))}]",
                fmt(c.get("p_sign_flip")), fmt(c.get("p_holm")),
                fmt(c.get("frac_seeds_positive"), 2),
            ]) + " |")
        lines.append("")
        lines.append(f"Overall verdict: **{agg.get('verdict', {}).get('code', '--')}** "
                     f"({agg.get('verdict', {}).get('label', '')}).")
        lines.append("")
        lines.append("Per-run verdicts: " + json.dumps(agg.get("per_run_verdicts", {})))
        lines.append("")
    diag_path = RUNS / "reconstruction_diagnostics.json"
    if diag_path.exists():
        diag = json.loads(diag_path.read_text())
        lines.append("## Reconstruction versus causal interchange")
        lines.append("")
        lines.append("| Run | SAE reconstruction | PCA(k=1) reconstruction | Probe R^2 |")
        lines.append("| --- | --- | --- | --- |")
        for key, d in sorted(diag.items()):
            lines.append("| " + " | ".join([
                key,
                fmt(d.get("sae_reconstruction_rel"), 4),
                fmt(d.get("pca_reconstruction_rel"), 4),
                fmt(d.get("probe_r2"), 4),
            ]) + " |")
        lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("These results apply to the tested PDE families, parameter ranges, "
                 "architectures, layer and subspace dimension. A null cell is evidence "
                 "about the tested abstraction, not proof that no physical representation exists.")
    lines.append("")
    (RUNS / "RESULTS.md").write_text("\n".join(lines))
    print(f"wrote {RUNS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
