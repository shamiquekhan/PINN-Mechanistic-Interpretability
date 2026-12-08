#!/usr/bin/env python3
"""Checkpoint-level analysis for any R14.4 family (Poisson / Allen-Cahn).

The inferential unit is the PINN checkpoint; three alignment initializations
are averaged before inference.  Confidence intervals bootstrap whole
checkpoints.  Includes a fixed-budget sensitivity using ``test_final_budget``
when present.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
SEEDS = (7, 11, 22, 42, 123)
MODES = ("standard_raw", "pde_norm", "pde_off")
DELTA_U = 0.003
DELTA_U_CI = 0.006
H1_REL = -0.10
N_BOOT = 10000


def _get(rec, which="test"):
    t = rec[which]
    der = t.get("derivative_relative_errors", {})
    return {
        "field": t["field_error_vs_reference"],
        "pde_global": t["pde_global_relative_l2"],
        "pde_ex": t["pde_per_example_relative_mean"],
        "uxx": der.get("u_xx"),
        "ux": der.get("u_x"),
        "ut": der.get("u_t"),
        "agreement": t["agreement_with_direct"],
    }


def load(family):
    base = BASE / family
    runs, missing = {}, []
    for seed in SEEDS:
        for mode in MODES:
            for init in range(3):
                p = base / f"seed{seed}" / f"{mode}_init{init}.json"
                if p.exists():
                    runs[(seed, mode, init)] = json.loads(p.read_text())
                else:
                    missing.append(f"seed{seed}/{mode}_init{init}")
    return base, runs, missing


def checkpoint_effects(runs, candidate="pde_norm", reference="standard_raw",
                       agg=np.mean, which="test"):
    rows = []
    for seed in SEEDS:
        inits = [k for k in range(3) if (seed, candidate, k) in runs
                 and (seed, reference, k) in runs]
        if len(inits) != 3:
            continue
        d = {k: [] for k in ("field", "pde", "uxx", "pde_ex", "agree")}
        for k in inits:
            c = _get(runs[(seed, candidate, k)], which)
            r = _get(runs[(seed, reference, k)], which)
            d["field"].append(c["field"] - r["field"])
            d["pde"].append((c["pde_global"] - r["pde_global"]) / r["pde_global"])
            d["pde_ex"].append((c["pde_ex"] - r["pde_ex"]) / r["pde_ex"])
            d["agree"].append((c["agreement"] - r["agreement"]) / r["agreement"])
            if c["uxx"] is not None and r["uxx"]:
                d["uxx"].append((c["uxx"] - r["uxx"]) / r["uxx"])
        rows.append({
            "seed": seed, "n_inits": len(inits),
            "delta_field": float(agg(d["field"])),
            "delta_pde_rel": float(agg(d["pde"])),
            "delta_pde_ex_rel": float(agg(d["pde_ex"])),
            "delta_agreement_rel": float(agg(d["agree"])),
            "delta_uxx_rel": (float(agg(d["uxx"])) if d["uxx"] else None),
            "per_init": [
                {"init": k, "delta_field": float(d["field"][i]),
                 "delta_pde_rel": float(d["pde"][i]),
                 "delta_uxx_rel": (float(d["uxx"][i]) if d["uxx"] else None)}
                for i, k in enumerate(inits)],
        })
    return rows


def bootstrap_median(x, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.array([np.median(rng.choice(x, size=len(x), replace=True))
                     for _ in range(N_BOOT)])
    return {"point": float(np.median(x)),
            "ci90_lower": float(np.percentile(meds, 5)),
            "ci90_upper": float(np.percentile(meds, 95)),
            "n_boot": N_BOOT}


def sign_test(x):
    x = np.asarray(x, dtype=float)
    neg, pos = int((x < 0).sum()), int((x > 0).sum())
    n = neg + pos
    if n == 0:
        return {"n": 0, "better": 0, "worse": 0, "p_two_sided": None}
    k = min(neg, pos)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"n": n, "better": neg, "worse": pos,
            "p_two_sided": float(min(1.0, p))}


def summarize(rows):
    if not rows:
        return None
    fields = [r["delta_field"] for r in rows]
    pdes = [r["delta_pde_rel"] for r in rows]
    uxxs = [r["delta_uxx_rel"] for r in rows if r["delta_uxx_rel"] is not None]
    pde_exs = [r["delta_pde_ex_rel"] for r in rows]
    agrees = [r["delta_agreement_rel"] for r in rows]
    med_pde, med_field = float(np.median(pdes)), float(np.median(fields))
    ci_pde, ci_field = bootstrap_median(pdes), bootstrap_median(fields)
    n_improve = int(sum(p < 0 for p in pdes))
    required = max(1, len(rows) - 1)
    h1 = med_pde <= H1_REL and n_improve >= required
    h2 = med_field <= DELTA_U and ci_field["ci90_upper"] <= DELTA_U_CI
    return {
        "n_checkpoints": len(rows),
        "delta_field": {"median": med_field, "min": float(min(fields)),
                        "max": float(max(fields)), "bootstrap": ci_field},
        "delta_pde_rel": {"median": med_pde, "min": float(min(pdes)),
                          "max": float(max(pdes)), "bootstrap": ci_pde,
                          "n_checkpoints_improving": n_improve,
                          "sign_test": sign_test(pdes)},
        "delta_uxx_rel": ({"median": float(np.median(uxxs)),
                           "min": float(min(uxxs)), "max": float(max(uxxs))}
                          if uxxs else None),
        "delta_pde_ex_rel": {"median": float(np.median(pde_exs)),
                             "min": float(min(pde_exs)),
                             "max": float(max(pde_exs))},
        "delta_agreement_rel": {"median": float(np.median(agrees)),
                                "min": float(min(agrees)),
                                "max": float(max(agrees))},
        "H1_physical_consistency": {"pass": bool(h1),
            "rule": (f"median delta_pde_rel <= -0.10 and >={required}/"
                     f"{len(rows)} checkpoints improve")},
        "H2_field_non_inferiority": {"pass": bool(h2),
            "rule": "median delta_field <= 0.003 and 90% CI upper <= 0.006",
            "delta_u": DELTA_U, "delta_u_ci": DELTA_U_CI},
        "H3_differential": ({"support": bool(float(np.median(uxxs)) <= 0.0),
                             "role": "secondary; does not establish success"}
                            if uxxs else None),
        "overall_success": bool(h1 and h2),
    }


def leave_one_checkpoint_out(rows):
    out = []
    for drop in [r["seed"] for r in rows]:
        sub = [r for r in rows if r["seed"] != drop]
        if sub:
            out.append({"dropped_seed": drop,
                        "median_delta_field": float(np.median(
                            [r["delta_field"] for r in sub])),
                        "median_delta_pde_rel": float(np.median(
                            [r["delta_pde_rel"] for r in sub]))})
    return out


def distribution_effects(base):
    rows = []
    for seed in SEEDS:
        dist_path = base / f"seed{seed}" / "distribution_secondary.json"
        if not dist_path.exists():
            continue
        dist = json.loads(dist_path.read_text())
        try:
            dm = float(np.mean([dist[f"pde_norm_init{k}"]["excess_mahalanobis"] -
                                dist[f"standard_raw_init{k}"]["excess_mahalanobis"]
                                for k in range(3)]))
            dt = float(np.mean([
                dist[f"pde_norm_init{k}"]["conditional_distance_to_target_mean"] -
                dist[f"standard_raw_init{k}"]["conditional_distance_to_target_mean"]
                for k in range(3)]))
        except KeyError:
            continue
        rows.append({"seed": seed, "delta_excess_mahalanobis": dm,
                     "delta_conditional_target": dt})
    return rows


def selection_summary(runs):
    out = {}
    for mode in MODES:
        steps = [runs[(s, mode, k)]["selection"]["selected_step"]
                 for s in SEEDS for k in range(3) if (s, mode, k) in runs]
        if steps:
            out[mode] = {"n": len(steps),
                         "selected_step_median": float(np.median(steps)),
                         "selected_step_min": int(min(steps)),
                         "selected_step_max": int(max(steps)),
                         "selected_at_step0": int(sum(s == 0 for s in steps))}
    return out


def fixed_budget_available(runs):
    return all("test_final_budget" in r for r in runs.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True,
                    choices=["poisson", "allen_cahn", "burgers"])
    ap.add_argument("--base", default=None)
    ap.add_argument("--seeds", default="7,11,22,42,123")
    ap.add_argument("--out-name", default="analysis")
    args = ap.parse_args()
    global BASE, SEEDS
    if args.base:
        BASE = ROOT / args.base
    SEEDS = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    family = args.family
    base, runs, missing = load(family)
    out_dir = base / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = checkpoint_effects(runs)
    ablation = checkpoint_effects(runs, "pde_off", "standard_raw")
    result = {
        "stage": f"r14_{family}_analysis",
        "family": family, "seeds": list(SEEDS), "methods": list(MODES),
        "missing_runs": missing,
        "per_checkpoint_primary": primary,
        "per_checkpoint_ablation_pde_off": ablation,
        "primary": summarize(primary),
        "ablation_pde_off": summarize(ablation),
        "distribution_secondary": distribution_effects(base),
        "selection": selection_summary(runs),
        "sensitivity_init_median": summarize(
            checkpoint_effects(runs, agg=np.median)),
        "sensitivity_leave_one_checkpoint_out": leave_one_checkpoint_out(primary),
    }
    if fixed_budget_available(runs):
        fb = checkpoint_effects(runs, which="test_final_budget")
        result["fixed_budget"] = {
            "available": True,
            "per_checkpoint_primary": fb,
            "primary": summarize(fb),
            "ablation_pde_off": summarize(
                checkpoint_effects(runs, "pde_off", "standard_raw",
                                   which="test_final_budget")),
        }
    else:
        result["fixed_budget"] = {"available": False,
                                  "reason": "test_final_budget missing in some runs"}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, default=float))
    with open(out_dir / "per_checkpoint.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "seed", "n_inits", "delta_field", "delta_pde_rel", "delta_uxx_rel",
            "delta_pde_ex_rel", "delta_agreement_rel"])
        w.writeheader()
        for r in primary:
            w.writerow({k: r[k] for k in w.fieldnames})
    _write_markdown(result, out_dir)
    if result["primary"]:
        s = result["primary"]
        print(json.dumps({"family": family, "n": s["n_checkpoints"],
                          "H1": s["H1_physical_consistency"]["pass"],
                          "H2": s["H2_field_non_inferiority"]["pass"],
                          "overall": s["overall_success"]}, indent=2))
    else:
        print(f"{family}: no complete checkpoints")


def _write_markdown(result, out_dir):
    s = result["primary"]
    if not s:
        (out_dir / "SUMMARY.md").write_text(
            f"# R14.4 {result['family']} analysis\n\nNo complete checkpoints.\n")
        return
    L = [f"# R14.4 {result['family']} independent-checkpoint analysis", "",
         f"Checkpoints: {s['n_checkpoints']} · alignment inits: 3 (averaged) · "
         f"missing runs: {len(result['missing_runs'])}", "",
         "## Per-checkpoint paired effects (PDE-reweighted − Standard)", "",
         "| Seed | Δ field | Δ PDE (rel) | Δ u_xx (rel) |", "| --- | --- | --- | --- |"]
    for r in result["per_checkpoint_primary"]:
        ux = "--" if r["delta_uxx_rel"] is None else f"{r['delta_uxx_rel']*100:+.2f}%"
        L.append(f"| {r['seed']} | {r['delta_field']:+.4f} | "
                 f"{r['delta_pde_rel']*100:+.2f}% | {ux} |")
    L += ["", "## Checkpoint-level summary", "",
          "| Endpoint | Median | Min | Max | 90% bootstrap CI |",
          "| --- | --- | --- | --- | --- |",
          f"| Δ field | {s['delta_field']['median']:+.4f} | "
          f"{s['delta_field']['min']:+.4f} | {s['delta_field']['max']:+.4f} | "
          f"[{s['delta_field']['bootstrap']['ci90_lower']:+.4f}, "
          f"{s['delta_field']['bootstrap']['ci90_upper']:+.4f}] |",
          f"| Δ PDE rel | {s['delta_pde_rel']['median']*100:+.2f}% | "
          f"{s['delta_pde_rel']['min']*100:+.2f}% | {s['delta_pde_rel']['max']*100:+.2f}% | "
          f"[{s['delta_pde_rel']['bootstrap']['ci90_lower']*100:+.2f}%, "
          f"{s['delta_pde_rel']['bootstrap']['ci90_upper']*100:+.2f}%] |"]
    if s["delta_uxx_rel"]:
        u = s["delta_uxx_rel"]
        L.append(f"| Δ u_xx rel | {u['median']*100:+.2f}% | {u['min']*100:+.2f}% | "
                 f"{u['max']*100:+.2f}% | — |")
    L += ["", "## Hypothesis outcomes", "",
          f"- **H1:** {'PASS' if s['H1_physical_consistency']['pass'] else 'FAIL'} "
          f"(median ΔPDE {s['delta_pde_rel']['median']*100:+.2f}%, "
          f"{s['delta_pde_rel']['n_checkpoints_improving']}/{s['n_checkpoints']} improve; "
          f"sign p={s['delta_pde_rel']['sign_test']['p_two_sided']}).",
          f"- **H2:** {'PASS' if s['H2_field_non_inferiority']['pass'] else 'FAIL'} "
          f"(median Δfield {s['delta_field']['median']:+.4f}, CI upper "
          f"{s['delta_field']['bootstrap']['ci90_upper']:+.4f}).",
          f"- **H3:** {'supported' if (s['H3_differential'] and s['H3_differential']['support']) else 'not supported'}.",
          f"- **Overall:** {'SUCCESS' if s['overall_success'] else 'NOT ESTABLISHED'}."]
    a = result["ablation_pde_off"]
    if a:
        L += ["", "## PDE-off ablation", "",
              f"- median ΔPDE {a['delta_pde_rel']['median']*100:+.2f}%, "
              f"median Δfield {a['delta_field']['median']:+.4f}, "
              f"{a['delta_pde_rel']['n_checkpoints_improving']}/{a['n_checkpoints']} improve PDE."]
    if result["fixed_budget"]["available"]:
        fb = result["fixed_budget"]["primary"]
        L += ["", "## Fixed-budget sensitivity (2000 steps)", "",
              f"- median ΔPDE {fb['delta_pde_rel']['median']*100:+.2f}%, "
              f"median Δfield {fb['delta_field']['median']:+.4f}, "
              f"H1 {'pass' if fb['H1_physical_consistency']['pass'] else 'fail'}, "
              f"H2 {'pass' if fb['H2_field_non_inferiority']['pass'] else 'fail'}."]
    dist = result["distribution_secondary"]
    if dist:
        L += ["", "## Secondary distribution endpoints", "",
              f"- median Δexcess Mahalanobis {np.median([r['delta_excess_mahalanobis'] for r in dist]):+.4f}",
              f"- median Δconditional target distance {np.median([r['delta_conditional_target'] for r in dist]):+.4f}"]
    L += ["", "Positive Δfield = worse field fidelity; negative ΔPDE = improvement.", ""]
    (out_dir / "SUMMARY.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
