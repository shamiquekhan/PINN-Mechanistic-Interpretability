#!/usr/bin/env python3
"""R14.6a analysis: derivative-aware DAS vs Standard on Burgers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
DERIV = BASE / "r14_6_derivative" / "burgers"
OUT = DERIV / "analysis"
SEEDS = (7, 11, 22, 33, 42, 123)
N_BOOT = 10000


def _load(seed, mode, root):
    out = {}
    for k in range(3):
        p = root / f"seed{seed}" / f"{mode}_init{k}.json"
        if p.exists():
            out[k] = json.loads(p.read_text())
    return out


def _m(rec):
    d = rec["test"]
    return {
        "field": d["field_error_vs_reference"],
        "pde": d["pde_global_relative_l2"],
        "uxx": d["derivative_relative_errors"].get("u_xx"),
        "agree": d["agreement_with_direct"],
    }


def _boot(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(x, len(x), replace=True)) for _ in range(N_BOOT)]
    return {"median": float(np.median(x)),
            "lo": float(np.percentile(meds, 5)),
            "hi": float(np.percentile(meds, 95))}


def _sign(x):
    x = np.asarray(x, float)
    neg, pos = int((x < 0).sum()), int((x > 0).sum())
    n = neg + pos
    if n == 0:
        return None
    p = 2 * sum(math.comb(n, i) for i in range(min(neg, pos) + 1)) / 2 ** n
    return {"better": neg, "worse": pos, "p": min(1.0, p)}


def main():
    rows = []
    for seed in SEEDS:
        std = _load(seed, "standard_raw", BASE / "burgers")
        der = _load(seed, "derivative", DERIV)
        pde = _load(seed, "pde_norm", BASE / "burgers")
        if len(std) != 3 or len(der) != 3:
            continue
        d_field, d_pde, d_uxx, d_agree = [], [], [], []
        r_field_pde, r_pde_pde, r_uxx_pde = [], [], []
        for k in range(3):
            s, c = _m(std[k]), _m(der[k])
            d_field.append(c["field"] - s["field"])
            d_pde.append((c["pde"] - s["pde"]) / s["pde"])
            d_uxx.append((c["uxx"] - s["uxx"]) / s["uxx"])
            d_agree.append((c["agree"] - s["agree"]) / s["agree"])
            if k in pde:
                p = _m(pde[k])
                r_field_pde.append(p["field"] - c["field"])
                r_pde_pde.append((p["pde"] - c["pde"]) / c["pde"])
                r_uxx_pde.append((p["uxx"] - c["uxx"]) / c["uxx"])
        rows.append({
            "seed": seed,
            "delta_field": float(np.mean(d_field)),
            "delta_pde_rel": float(np.mean(d_pde)),
            "delta_uxx_rel": float(np.mean(d_uxx)),
            "delta_agreement_rel": float(np.mean(d_agree)),
            "per_init": {"field": d_field, "pde": d_pde, "uxx": d_uxx},
            "pde_norm_minus_deriv": {
                "field": float(np.mean(r_field_pde)) if r_field_pde else None,
                "pde_rel": float(np.mean(r_pde_pde)) if r_pde_pde else None,
                "uxx_rel": float(np.mean(r_uxx_pde)) if r_uxx_pde else None,
            },
        })
    if not rows:
        print("no complete checkpoints")
        return
    fields = [r["delta_field"] for r in rows]
    pdes = [r["delta_pde_rel"] for r in rows]
    uxxs = [r["delta_uxx_rel"] for r in rows]
    med_field = float(np.median(fields))
    med_pde = float(np.median(pdes))
    med_uxx = float(np.median(uxxs))
    ci_field, ci_pde, ci_uxx = _boot(fields), _boot(pdes), _boot(uxxs)
    n_uxx_improve = int(sum(u < 0 for u in uxxs))
    d1 = med_uxx <= -0.05 and n_uxx_improve >= 5
    d2 = med_field <= 0.003 and ci_field["hi"] <= 0.006
    d3 = med_pde <= 0.0
    rec = {
        "stage": "r14_6_derivative",
        "seeds": list(SEEDS),
        "per_checkpoint": rows,
        "delta_field": {"median": med_field, "min": float(min(fields)),
                        "max": float(max(fields)), "bootstrap": ci_field},
        "delta_pde_rel": {"median": med_pde, "min": float(min(pdes)),
                          "max": float(max(pdes)), "bootstrap": ci_pde},
        "delta_uxx_rel": {"median": med_uxx, "min": float(min(uxxs)),
                          "max": float(max(uxxs)), "bootstrap": ci_uxx,
                          "n_improving": n_uxx_improve},
        "D1_differential": {"pass": bool(d1), "name": "derivative-aware u_xx",
            "rule": "median delta uxx <= -0.05 and >=5/6 improve"},
        "D2_field_non_inferiority": {"pass": bool(d2),
            "rule": "median delta field <= 0.003 and CI upper <= 0.006"},
        "D3_physical_not_worse": {"pass": bool(d3),
            "rule": "median delta PDE <= 0"},
        "overall_success": bool(d1 and d2 and d3),
        "sign_uxx": _sign(uxxs),
        "sign_pde": _sign(pdes),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rec, indent=2, default=float))
    L = ["# R14.6a derivative-aware DAS replication", "",
         "| Seed | Δ field | Δ PDE rel | Δ u_xx rel |", "| --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['seed']} | {r['delta_field']:+.4f} | "
                 f"{r['delta_pde_rel']*100:+.2f}% | {r['delta_uxx_rel']*100:+.2f}% |")
    L += ["", "| Endpoint | Median | Min | Max | 90% CI |", "| --- | --- | --- | --- | --- |",
          f"| Δ field | {med_field:+.4f} | {min(fields):+.4f} | {max(fields):+.4f} | "
          f"[{ci_field['lo']:+.4f}, {ci_field['hi']:+.4f}] |",
          f"| Δ PDE rel | {med_pde*100:+.2f}% | {min(pdes)*100:+.2f}% | {max(pdes)*100:+.2f}% | "
          f"[{ci_pde['lo']*100:+.2f}%, {ci_pde['hi']*100:+.2f}%] |",
          f"| Δ u_xx rel | {med_uxx*100:+.2f}% | {min(uxxs)*100:+.2f}% | {max(uxxs)*100:+.2f}% | "
          f"[{ci_uxx['lo']*100:+.2f}%, {ci_uxx['hi']*100:+.2f}%] |",
          "", f"- **D1 differential:** {'PASS' if d1 else 'FAIL'} "
          f"(median Δu_xx {med_uxx*100:+.2f}%, {n_uxx_improve}/{len(rows)} improve).",
          f"- **D2 field non-inferiority:** {'PASS' if d2 else 'FAIL'} "
          f"(median Δfield {med_field:+.4f}, CI upper {ci_field['hi']:+.4f}).",
          f"- **D3 physical not worse:** {'PASS' if d3 else 'FAIL'} "
          f"(median ΔPDE {med_pde*100:+.2f}%).",
          f"- **Overall:** {'SUCCESS' if rec['overall_success'] else 'NOT ESTABLISHED'}.",
          "", "Negative ΔPDE/Δu_xx = improvement; positive Δfield = worse field.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(L))
    print(json.dumps({"n": len(rows), "D1": d1, "D2": d2, "D3": d3,
                      "overall": rec["overall_success"]}, indent=2))


if __name__ == "__main__":
    main()
