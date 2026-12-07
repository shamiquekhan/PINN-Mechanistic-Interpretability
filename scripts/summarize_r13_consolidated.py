#!/usr/bin/env python3
"""Consolidated R13.5.3.2 comparison across families.

Burgers and Allen-Cahn use the matched independent split protocol
(R13.5.3.2b/c).  Poisson is included as the earlier pilot and is explicitly
labelled "pilot protocol" because it did not use locked validation/test sets.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"
OUT = BASE / "consolidated"

METRICS = (
    "field_error_vs_reference",
    "agreement_with_direct",
    "pde_per_example_relative_mean",
    "pde_global_relative_l2",
    "bc_loss",
    "ic_loss",
)


def _fmt(x, d=4):
    try:
        if x is None or x != x:
            return "--"
        return f"{float(x):.{d}f}"
    except Exception:
        return "--"


def _get(d, key):
    if key in d:
        return d[key]
    return d.get("derivative_relative_errors", {}).get(key)


def _replication_rows(family: str):
    d = BASE / f"{family}_replication"
    rows = []
    for p in sorted(d.glob("*_init*.json")):
        if "equivalent" in p.name:
            continue
        rec = json.loads(p.read_text())
        rows.append({
            "family": family,
            "init": rec["init"],
            "mode": rec["mode"],
            "protocol": "matched independent split",
            "validation": rec["validation"],
            "test": rec["test"],
        })
    return rows


def _poisson_rows():
    rows = []
    d = BASE
    for p in sorted(d.glob("poisson_*_init*.json")):
        rec = json.loads(p.read_text())
        mode = rec.get("mode")
        lam = rec.get("lambda_pde")
        rows.append({
            "family": "poisson",
            "init": rec.get("init_seed"),
            "mode": mode,
            "lambda_pde": lam,
            "protocol": "pilot protocol (no locked split)",
            "validation": None,
            "test": rec.get("metrics", {}),
        })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for family in ("burgers", "allen_cahn", "poisson"):
        rows.extend(_replication_rows(family))
    rows.extend(_poisson_rows())
    (OUT / "consolidated.json").write_text(
        json.dumps(rows, indent=2, default=float))

    lines = ["# R13.5.3.2 consolidated comparison", ""]
    lines.append(
        "Burgers, Allen-Cahn and the matched Poisson run use locked "
        "training/validation/test splits, a coupled source path and three "
        "alignment initializations (not independent PINN seeds). The Poisson "
        "pilot at the end is the earlier single-draw run and is not pooled "
        "with the matched results.")
    lines.append("")
    lines.append("## Matched families: locked test set")
    lines.append("")
    lines.append("| Family | Init | Mode | Field | Agreement | PDE/ex | PDE/global | u_xx | BC | IC |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        if r["test"] is None:
            continue
        t = r["test"]
        lines.append("| " + " | ".join([
            r["family"], str(r["init"]), r["mode"],
            _fmt(t.get("field_error_vs_reference")),
            _fmt(t.get("agreement_with_direct")),
            _fmt(t.get("pde_per_example_relative_mean")),
            _fmt(t.get("pde_global_relative_l2")),
            _fmt(_get(t, "u_xx")),
            _fmt(t.get("bc_loss")),
            _fmt(t.get("ic_loss")),
        ]) + " |")

    lines += ["", "## Paired test deltas (standard - candidate)", ""]
    lines.append("| Family | Init | Field delta | PDE/ex delta | u_xx delta |")
    lines.append("| --- | --- | --- | --- | --- |")
    for family in ("burgers", "allen_cahn", "poisson"):
        fam = [r for r in rows if r["family"] == family and r["test"] is not None
               and r["protocol"].startswith("matched")]
        for init in sorted({r["init"] for r in fam}):
            s = next((r for r in fam if r["init"] == init and r["mode"] == "standard_raw"), None)
            c = next((r for r in fam if r["init"] == init and r["mode"] == "pde_norm"), None)
            if not s or not c:
                continue
            st, ct = s["test"], c["test"]
            lines.append("| " + " | ".join([
                family, str(init),
                _fmt(st["field_error_vs_reference"] - ct["field_error_vs_reference"]),
                _fmt(st["pde_per_example_relative_mean"] - ct["pde_per_example_relative_mean"]),
                _fmt((_get(st, "u_xx") or 0.0) - (_get(ct, "u_xx") or 0.0)),
            ]) + " |")

    lines += ["", "## Poisson pilot (not matched split)", ""]
    lines.append("| Init | Mode | lambda_pde | Field | PDE/ex | PDE/global | u_xx |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        if r["family"] != "poisson":
            continue
        t = r["test"]
        lines.append("| " + " | ".join([
            str(r["init"]), r["mode"], _fmt(r.get("lambda_pde"), 6),
            _fmt(t.get("field_error_vs_reference")),
            _fmt(t.get("pde_per_example_relative_mean")),
            _fmt(t.get("pde_global_relative_l2")),
            _fmt(_get(t, "u_xx")),
        ]) + " |")

    lines += ["", "Positive delta means the candidate has lower error.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
