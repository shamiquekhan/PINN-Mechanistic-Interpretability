#!/usr/bin/env python3
"""R14.2 checkpoint-level analysis for the Burgers replication.

The inferential unit is the PINN checkpoint.  Three alignment initializations
per checkpoint are averaged before inference; they are not independent
replicates.  Confidence intervals bootstrap whole checkpoints.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication" / "burgers"
OUT = BASE / "analysis"
SEEDS = (7, 11, 22, 42, 123)
MODES = ("standard_raw", "pde_norm", "pde_off")
DELTA_U = 0.003
DELTA_U_CI = 0.006
H1_REL = -0.10
N_BOOT = 10000


def _get(rec):
    t = rec["test"]
    return {
        "field": t["field_error_vs_reference"],
        "pde_global": t["pde_global_relative_l2"],
        "pde_ex": t["pde_per_example_relative_mean"],
        "uxx": t["derivative_relative_errors"]["u_xx"],
        "agreement": t["agreement_with_direct"],
    }


def load():
    runs = {}
    missing = []
    for seed in SEEDS:
        for mode in MODES:
            for init in range(3):
                p = BASE / f"seed{seed}" / f"{mode}_init{init}.json"
                if p.exists():
                    runs[(seed, mode, init)] = json.loads(p.read_text())
                else:
                    missing.append(f"seed{seed}/{mode}_init{init}")
    return runs, missing


def delta(a, b, key, relative=False):
    va, vb = a[key], b[key]
    return (va - vb) / vb if relative else va - vb


def checkpoint_effects(runs, candidate="pde_norm", reference="standard_raw",
                       agg=np.mean):
    rows = []
    for seed in SEEDS:
        inits = [k for k in range(3) if (seed, candidate, k) in runs
                 and (seed, reference, k) in runs]
        if len(inits) != 3:
            continue
        d_field, d_pde, d_uxx, d_pde_ex, d_agree = [], [], [], [], []
        for k in inits:
            c = _get(runs[(seed, candidate, k)])
            r = _get(runs[(seed, reference, k)])
            d_field.append(c["field"] - r["field"])
            d_pde.append((c["pde_global"] - r["pde_global"]) / r["pde_global"])
            d_uxx.append((c["uxx"] - r["uxx"]) / r["uxx"])
            d_pde_ex.append((c["pde_ex"] - r["pde_ex"]) / r["pde_ex"])
            d_agree.append((c["agreement"] - r["agreement"]) / r["agreement"])
        rows.append({
            "seed": seed,
            "n_inits": len(inits),
            "delta_field": float(agg(d_field)),
            "delta_pde_rel": float(agg(d_pde)),
            "delta_uxx_rel": float(agg(d_uxx)),
            "delta_pde_ex_rel": float(agg(d_pde_ex)),
            "delta_agreement_rel": float(agg(d_agree)),
            "per_init": [
                {"init": k, "delta_field": float(d_field[i]),
                 "delta_pde_rel": float(d_pde[i]),
                 "delta_uxx_rel": float(d_uxx[i])}
                for i, k in enumerate(inits)],
            "delta_field_init_range": [float(min(d_field)), float(max(d_field))],
            "delta_pde_rel_init_range": [float(min(d_pde)), float(max(d_pde))],
            "delta_uxx_rel_init_range": [float(min(d_uxx)), float(max(d_uxx))],
        })
    return rows


def bootstrap_median(x, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.array([np.median(rng.choice(x, size=len(x), replace=True))
                     for _ in range(N_BOOT)])
    return {
        "point": float(np.median(x)),
        "ci90_lower": float(np.percentile(meds, 5)),
        "ci90_upper": float(np.percentile(meds, 95)),
        "n_boot": N_BOOT,
    }


def sign_test(x):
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


def summarize(rows):
    fields = [r["delta_field"] for r in rows]
    pdes = [r["delta_pde_rel"] for r in rows]
    uxxs = [r["delta_uxx_rel"] for r in rows]
    pde_exs = [r["delta_pde_ex_rel"] for r in rows]
    agrees = [r["delta_agreement_rel"] for r in rows]
    med_pde = float(np.median(pdes))
    med_field = float(np.median(fields))
    ci_pde = bootstrap_median(pdes)
    ci_field = bootstrap_median(fields)
    n_improve = int(sum(p < 0 for p in pdes))
    h1 = (med_pde <= H1_REL and n_improve >= 4)
    h2 = (med_field <= DELTA_U and ci_field["ci90_upper"] <= DELTA_U_CI)
    return {
        "n_checkpoints": len(rows),
        "delta_field": {
            "median": med_field, "min": float(min(fields)),
            "max": float(max(fields)), "bootstrap": ci_field,
        },
        "delta_pde_rel": {
            "median": med_pde, "min": float(min(pdes)),
            "max": float(max(pdes)), "bootstrap": ci_pde,
            "n_checkpoints_improving": n_improve,
            "sign_test": sign_test(pdes),
        },
        "delta_uxx_rel": {
            "median": float(np.median(uxxs)), "min": float(min(uxxs)),
            "max": float(max(uxxs)),
        },
        "delta_pde_ex_rel": {
            "median": float(np.median(pde_exs)),
            "min": float(min(pde_exs)), "max": float(max(pde_exs)),
        },
        "delta_agreement_rel": {
            "median": float(np.median(agrees)),
            "min": float(min(agrees)), "max": float(max(agrees)),
        },
        "H1_physical_consistency": {
            "pass": bool(h1),
            "rule": "median delta_pde_rel <= -0.10 and >=4/5 checkpoints improve",
        },
        "H2_field_non_inferiority": {
            "pass": bool(h2),
            "rule": "median delta_field <= 0.003 and 90% CI upper <= 0.006",
            "delta_u": DELTA_U, "delta_u_ci": DELTA_U_CI,
        },
        "H3_differential": {
            "support": bool(float(np.median(uxxs)) <= 0.0),
            "role": "secondary; does not establish success",
        },
        "overall_success": bool(h1 and h2),
    }


def distribution_effects():
    """Per-checkpoint (candidate - standard) for secondary distribution metrics."""
    rows = []
    for seed in SEEDS:
        files = [BASE / f"seed{seed}" / f"{m}_init{k}.json" for m in MODES for k in range(3)]
        if not all(f.exists() for f in files):
            continue
        dist_path = BASE / f"seed{seed}" / "distribution_secondary.json"
        if not dist_path.exists():
            continue
        dist = json.loads(dist_path.read_text())
        try:
            dm = float(np.mean([
                dist[f"pde_norm_init{k}"]["excess_mahalanobis"] -
                dist[f"standard_raw_init{k}"]["excess_mahalanobis"]
                for k in range(3)]))
            dt = float(np.mean([
                dist[f"pde_norm_init{k}"]["conditional_distance_to_target_mean"] -
                dist[f"standard_raw_init{k}"]["conditional_distance_to_target_mean"]
                for k in range(3)]))
        except KeyError:
            continue
        rows.append({"seed": seed,
                     "delta_excess_mahalanobis": dm,
                     "delta_conditional_target": dt})
    return rows


def selection_summary(runs):
    out = {}
    for mode in MODES:
        steps = [runs[(s, mode, k)]["selection"]["selected_step"]
                 for s in SEEDS for k in range(3) if (s, mode, k) in runs]
        if steps:
            out[mode] = {
                "n": len(steps),
                "selected_step_median": float(np.median(steps)),
                "selected_step_min": int(min(steps)),
                "selected_step_max": int(max(steps)),
                "selected_at_step0": int(sum(s == 0 for s in steps)),
            }
    return out


def leave_one_checkpoint_out(rows):
    out = []
    seeds = [r["seed"] for r in rows]
    for drop in seeds:
        sub = [r for r in rows if r["seed"] != drop]
        if not sub:
            continue
        out.append({
            "dropped_seed": drop,
            "median_delta_field": float(np.median([r["delta_field"] for r in sub])),
            "median_delta_pde_rel": float(np.median([r["delta_pde_rel"] for r in sub])),
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs, missing = load()
    primary = checkpoint_effects(runs, "pde_norm", "standard_raw")
    ablation = checkpoint_effects(runs, "pde_off", "standard_raw")
    result = {
        "stage": "r14_burgers_analysis",
        "family": "burgers",
        "seeds": list(SEEDS),
        "methods": list(MODES),
        "missing_runs": missing,
        "per_checkpoint_primary": primary,
        "per_checkpoint_ablation_pde_off": ablation,
        "primary": summarize(primary) if primary else None,
        "ablation_pde_off": summarize(ablation) if ablation else None,
        "distribution_secondary": distribution_effects(),
        "selection": selection_summary(runs),
        "sensitivity_init_median": (
            summarize(checkpoint_effects(runs, "pde_norm", "standard_raw",
                                         agg=np.median)) if primary else None),
        "sensitivity_leave_one_checkpoint_out": leave_one_checkpoint_out(primary),
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, default=float))

    with open(OUT / "per_checkpoint.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "seed", "n_inits", "delta_field", "delta_pde_rel", "delta_uxx_rel",
            "delta_pde_ex_rel", "delta_agreement_rel"])
        w.writeheader()
        for r in primary:
            w.writerow({k: r[k] for k in w.fieldnames})

    if not primary:
        (OUT / "SUMMARY.md").write_text("# R14.2 Burgers analysis\n\nNo complete checkpoints.\n")
        print("no complete checkpoints")
        return

    s = result["primary"]
    a = result["ablation_pde_off"]
    L = ["# R14.2 Burgers independent-checkpoint analysis", ""]
    L.append(f"Checkpoints: {s['n_checkpoints']} · alignment inits per checkpoint: 3 "
             "(averaged before inference) · missing runs: "
             f"{len(missing)}")
    L += ["", "## Per-checkpoint paired effects (PDE-reweighted − Standard)", "",
          "| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) | Δ PDE/ex (rel) |",
          "| --- | --- | --- | --- | --- |"]
    for r in primary:
        L.append(f"| {r['seed']} | {r['delta_field']:+.4f} | "
                 f"{r['delta_pde_rel']*100:+.2f}% | {r['delta_uxx_rel']*100:+.2f}% | "
                 f"{r['delta_pde_ex_rel']*100:+.2f}% |")
    L += ["", "## Checkpoint-level summary", "",
          "| Endpoint | Median | Min | Max | 90% CI (bootstrap) |",
          "| --- | --- | --- | --- | --- |",
          f"| Δ field (absolute) | {s['delta_field']['median']:+.4f} | "
          f"{s['delta_field']['min']:+.4f} | {s['delta_field']['max']:+.4f} | "
          f"[{s['delta_field']['bootstrap']['ci90_lower']:+.4f}, "
          f"{s['delta_field']['bootstrap']['ci90_upper']:+.4f}] |",
          f"| Δ PDE (relative) | {s['delta_pde_rel']['median']*100:+.2f}% | "
          f"{s['delta_pde_rel']['min']*100:+.2f}% | {s['delta_pde_rel']['max']*100:+.2f}% | "
          f"[{s['delta_pde_rel']['bootstrap']['ci90_lower']*100:+.2f}%, "
          f"{s['delta_pde_rel']['bootstrap']['ci90_upper']*100:+.2f}%] |",
          f"| Δ u_xx (relative) | {s['delta_uxx_rel']['median']*100:+.2f}% | "
          f"{s['delta_uxx_rel']['min']*100:+.2f}% | {s['delta_uxx_rel']['max']*100:+.2f}% | — |"]
    L += ["", "## Hypothesis outcomes", "",
          f"- **H1 physical consistency:** {'PASS' if s['H1_physical_consistency']['pass'] else 'FAIL'} "
          f"— median ΔPDE {s['delta_pde_rel']['median']*100:+.2f}%, "
          f"{s['delta_pde_rel']['n_checkpoints_improving']}/{s['n_checkpoints']} checkpoints improve; "
          f"sign-test p = {s['delta_pde_rel']['sign_test']['p_two_sided']}.",
          f"- **H2 field non-inferiority:** {'PASS' if s['H2_field_non_inferiority']['pass'] else 'FAIL'} "
          f"— median Δfield {s['delta_field']['median']:+.4f}, "
          f"90% CI upper {s['delta_field']['bootstrap']['ci90_upper']:+.4f} "
          f"(margin {DELTA_U:+.4f}, CI guard {DELTA_U_CI:+.4f}).",
          f"- **H3 differential (secondary):** "
          f"{'supported' if s['H3_differential']['support'] else 'not supported'} — "
          f"median Δu_xx {s['delta_uxx_rel']['median']*100:+.2f}%.",
          f"- **Overall (H1 ∧ H2):** {'SUCCESS' if s['overall_success'] else 'NOT ESTABLISHED'}."]
    if a:
        L += ["", "## PDE-off ablation (candidate = pde_off)", "",
              f"- Median ΔPDE {a['delta_pde_rel']['median']*100:+.2f}%, "
              f"median Δfield {a['delta_field']['median']:+.4f}, "
              f"{a['delta_pde_rel']['n_checkpoints_improving']}/{a['n_checkpoints']} improve PDE."]
    dist = result["distribution_secondary"]
    if dist:
        dm = float(np.median([r["delta_excess_mahalanobis"] for r in dist]))
        dt = float(np.median([r["delta_conditional_target"] for r in dist]))
        L += ["", "## Secondary distribution endpoints (candidate − standard)", "",
              f"- Median Δexcess Mahalanobis: {dm:+.4f} (positive = further from the natural manifold).",
              f"- Median Δconditional distance to target: {dt:+.4f} (positive = further from the target distribution).",
              "- Reported for transparency; not part of the H1/H2 decision."]
    sel = result["selection"]
    if sel:
        L += ["", "## Validation selection", "",
              "| Mode | Median selected step | Range | Selected at step 0 |",
              "| --- | --- | --- | --- |"]
        for mode, v in sel.items():
            L.append(f"| {mode} | {v['selected_step_median']:.0f} | "
                     f"{v['selected_step_min']}–{v['selected_step_max']} | "
                     f"{v['selected_at_step0']} |")
    sens = result.get("sensitivity_init_median")
    if sens:
        L += ["", "## Robustness sensitivity (post hoc; not the pre-registered primary)", "",
              f"- Init-median aggregation: median ΔPDE "
              f"{sens['delta_pde_rel']['median']*100:+.2f}%, median Δfield "
              f"{sens['delta_field']['median']:+.4f}; H1 "
              f"{'pass' if sens['H1_physical_consistency']['pass'] else 'fail'}, H2 "
              f"{'pass' if sens['H2_field_non_inferiority']['pass'] else 'fail'}.",
              "- Leave-one-checkpoint-out (init-mean primary aggregation):"]
        for r in result["sensitivity_leave_one_checkpoint_out"]:
            L.append(f"  - drop seed {r['dropped_seed']}: median ΔPDE "
                     f"{r['median_delta_pde_rel']*100:+.2f}%, median Δfield "
                     f"{r['median_delta_field']:+.4f}.")
    L += ["", "Positive Δfield = worse field fidelity. "
          "Negative ΔPDE/Δu_xx = improvement. "
          "Three alignment initializations are nested, not independent PINN seeds.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(L))
    print(json.dumps({
        "n_checkpoints": s["n_checkpoints"],
        "H1": s["H1_physical_consistency"]["pass"],
        "H2": s["H2_field_non_inferiority"]["pass"],
        "overall": s["overall_success"],
    }, indent=2))


if __name__ == "__main__":
    main()
