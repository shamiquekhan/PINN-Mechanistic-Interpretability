#!/usr/bin/env python3
"""Summarize R15.6 evaluation-only diagnostics.

Reads the per-run records written by ``evaluate_diagnostics.py`` plus the
frozen R14 JSONs and writes the tables used by the manuscript.  No model is
executed here.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs" / "r14_replication"
DIAG = ROOT / "analysis" / "r15_revision" / "diagnostics"
RUNS = DIAG / "runs"
OUT = ROOT / "analysis" / "r15_revision"

FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS = (7, 11, 22, 33, 42, 123)
MODES = ("standard_raw", "pde_norm")
INITS = (0, 1, 2)
N_BOOT = 10000


def _load_runs() -> List[dict]:
    rows = []
    for p in sorted(RUNS.glob("*.json")):
        rows.append(json.loads(p.read_text()))
    return rows


def _key(r: dict) -> tuple:
    return (r["family"], r["seed"], r["mode"], r["init"])


def _by_seed(rows: Iterable[dict]) -> Dict[tuple, dict]:
    out: Dict[tuple, dict] = {}
    for r in rows:
        out[_key(r)] = r
    return out


def bootstrap_median(x: Sequence[float], seed: int = 0) -> dict:
    x = np.asarray(list(x), dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.array([np.median(rng.choice(x, size=len(x), replace=True))
                     for _ in range(N_BOOT)])
    return {
        "median": float(np.median(x)),
        "ci90_lower": float(np.percentile(meds, 5)),
        "ci90_upper": float(np.percentile(meds, 95)),
    }


def sign_test(x: Sequence[float]) -> dict:
    x = np.asarray(list(x), dtype=float)
    neg, pos = int((x < 0).sum()), int((x > 0).sum())
    n = neg + pos
    if n == 0:
        return {"n": 0, "better": 0, "worse": 0, "p_two_sided": None}
    p = 2 * sum(math.comb(n, i) for i in range(min(neg, pos) + 1)) / (2 ** n)
    return {"n": n, "better": neg, "worse": pos,
            "p_two_sided": float(min(1.0, p))}


def _checkpoint_values(rows: List[dict], field: str, mask: str = "all") -> List[dict]:
    """Average per-init pair errors within a checkpoint, then average pairs."""
    by = _by_seed(rows)
    out = []
    for fam in FAMILIES:
        for seed in SEEDS:
            vals = {"standard_raw": [], "pde_norm": []}
            counts = None
            for mode in MODES:
                for init in INITS:
                    r = by.get((fam, seed, mode, init))
                    if r is None:
                        continue
                    pairs = r["frozen_test"]["per_pair"]
                    lo, hi = r["train_range"]
                    if mask == "all":
                        sel = pairs
                    elif mask == "source_in_range":
                        sel = [p for p in pairs if lo <= p["param_src"] <= hi]
                    elif mask == "base_in_range":
                        sel = [p for p in pairs if lo <= p["param_base"] <= hi]
                    elif mask == "both_in_range":
                        sel = [p for p in pairs
                               if lo <= p["param_base"] <= hi
                               and lo <= p["param_src"] <= hi]
                    else:
                        raise ValueError(mask)
                    vals[mode].append(float(np.mean([p[field] for p in sel])))
                    counts = len(sel)
            if len(vals["standard_raw"]) == 3 and len(vals["pde_norm"]) == 3:
                out.append({
                    "family": fam, "seed": seed, "mask": mask,
                    "n_pairs": counts,
                    "standard": float(np.mean(vals["standard_raw"])),
                    "pde_norm": float(np.mean(vals["pde_norm"])),
                    "delta": float(np.mean(vals["pde_norm"]) -
                                   np.mean(vals["standard_raw"])),
                })
    return out


def _effect(rows: List[dict]) -> dict:
    deltas = [r["delta"] for r in rows]
    ci = bootstrap_median(deltas)
    return {
        "n_checkpoints": len(rows),
        "median_delta": ci["median"],
        "ci90_lower": ci["ci90_lower"],
        "ci90_upper": ci["ci90_upper"],
        "sign_test": sign_test(deltas),
        "per_checkpoint": rows,
    }


def summarize_in_range() -> dict:
    out = {}
    for mask in ("all", "source_in_range", "base_in_range", "both_in_range"):
        for field in ("agreement", "reference"):
            rows = _checkpoint_values(_load_runs(), field, mask)
            for fam in FAMILIES:
                sub = [r for r in rows if r["family"] == fam]
                out[f"{fam}/{mask}/{field}"] = _effect(sub)
    return out


def summarize_no_intervention() -> dict:
    by = _by_seed(_load_runs())
    out = {}
    for fam in FAMILIES:
        for mode in MODES:
            agree, ref, recovery_a, recovery_r = [], [], [], []
            for seed in SEEDS:
                a_vals, r_vals, na_vals, nr_vals = [], [], [], []
                for init in INITS:
                    rec = by[(fam, seed, mode, init)]["frozen_test"]
                    a_vals.append(rec["agreement"])
                    r_vals.append(rec["reference"])
                    na_vals.append(rec["no_intervention_agreement"])
                    nr_vals.append(rec["no_intervention_reference"])
                agree.append(float(np.mean(a_vals)))
                ref.append(float(np.mean(r_vals)))
                na = float(np.mean(na_vals))
                nr = float(np.mean(nr_vals))
                recovery_a.append((na - float(np.mean(a_vals))) / na)
                recovery_r.append((nr - float(np.mean(r_vals))) / nr)
            out[f"{fam}/{mode}"] = {
                "agreement": float(np.median(agree)),
                "reference": float(np.median(ref)),
                "no_intervention_agreement": float(np.median(
                    [float(np.mean([by[(fam, s, mode, i)]["frozen_test"]
                                    ["no_intervention_agreement"] for i in INITS]))
                     for s in SEEDS])),
                "no_intervention_reference": float(np.median(
                    [float(np.mean([by[(fam, s, mode, i)]["frozen_test"]
                                    ["no_intervention_reference"] for i in INITS]))
                     for s in SEEDS])),
                "recovery_agreement_median": float(np.median(recovery_a)),
                "recovery_reference_median": float(np.median(recovery_r)),
            }
    # Seed-level deltas for the no-intervention contrast.
    for fam in FAMILIES:
        for mode in MODES:
            da, dr = [], []
            for seed in SEEDS:
                a = np.mean([by[(fam, seed, mode, i)]["frozen_test"]["agreement"]
                             for i in INITS])
                na = np.mean([by[(fam, seed, mode, i)]["frozen_test"]
                              ["no_intervention_agreement"] for i in INITS])
                r = np.mean([by[(fam, seed, mode, i)]["frozen_test"]["reference"]
                             for i in INITS])
                nr = np.mean([by[(fam, seed, mode, i)]["frozen_test"]
                              ["no_intervention_reference"] for i in INITS])
                da.append(float(a - na))
                dr.append(float(r - nr))
            out[f"{fam}/{mode}"]["delta_vs_no_intervention_agreement"] = {
                **bootstrap_median(da), **sign_test(da)}
            out[f"{fam}/{mode}"]["delta_vs_no_intervention_reference"] = {
                **bootstrap_median(dr), **sign_test(dr)}
    return out


def summarize_direct_vs_reference() -> dict:
    by = _by_seed(_load_runs())
    out = {}
    for fam in FAMILIES:
        vals = []
        for seed in SEEDS:
            vals.append(float(np.mean([
                by[(fam, seed, "standard_raw", i)]["frozen_test"]
                ["direct_vs_reference"] for i in INITS])))
        out[fam] = {
            "median": float(np.median(vals)),
            "min": float(min(vals)),
            "max": float(max(vals)),
        }
    return out


def summarize_dense() -> dict:
    by = _by_seed(_load_runs())
    out = {}
    rows = []
    for fam in FAMILIES:
        for field in ("agreement", "reference", "pde_global"):
            deltas, std, pde = [], [], []
            for seed in SEEDS:
                s = float(np.mean([by[(fam, seed, "standard_raw", i)]["dense"][field]
                                   for i in INITS]))
                p = float(np.mean([by[(fam, seed, "pde_norm", i)]["dense"][field]
                                   for i in INITS]))
                std.append(s)
                pde.append(p)
                deltas.append(p - s)
                rows.append({
                    "family": fam, "seed": seed, "field": field,
                    "standard": s, "pde_norm": p, "delta": p - s,
                })
            out[f"{fam}/{field}"] = {
                "standard_median": float(np.median(std)),
                "pde_norm_median": float(np.median(pde)),
                "delta": {**bootstrap_median(deltas), **sign_test(deltas)},
            }
    return out, rows


def summarize_bc_ic() -> List[dict]:
    rows = []
    for fam in FAMILIES:
        for mode in MODES:
            for metric in ("bc_max_abs", "bc_mean_abs", "ic_max_abs", "ic_mean_abs"):
                vals = []
                for seed in SEEDS:
                    for init in INITS:
                        js = json.loads(
                            (BASE / fam / f"seed{seed}" /
                             f"{mode}_init{init}.json").read_text())
                        v = js["test"].get(metric)
                        if v is not None:
                            vals.append(float(v))
                if vals:
                    rows.append({
                        "family": fam, "mode": mode, "metric": metric,
                        "n": len(vals), "median": float(np.median(vals)),
                        "min": float(min(vals)), "max": float(max(vals)),
                    })
    return rows


def summarize_counterfactual_bc_ic() -> List[dict]:
    """BC/IC error of the intervened field at base-parameter inputs."""
    by = _by_seed(_load_runs())
    rows = []
    for fam in FAMILIES:
        for mode in MODES:
            for kind, prefix in (("bc", "bc"), ("ic", "ic")):
                metrics = ["mean_abs", "max_abs"]
                if kind == "ic":
                    metrics.append("mean_abs_over_target_rms")
                for metric in metrics:
                    vals = []
                    for seed in SEEDS:
                        for init in INITS:
                            rec = by[(fam, seed, mode, init)]["frozen_test"]
                            block = rec.get(f"counterfactual_{kind}")
                            if block is not None and metric in block:
                                vals.append(float(block[metric]))
                    if vals:
                        rows.append({
                            "family": fam, "mode": mode,
                            "metric": f"cf_{prefix}_{metric}",
                            "n": len(vals),
                            "median": float(np.median(vals)),
                            "min": float(min(vals)), "max": float(max(vals)),
                        })
    return rows


def summarize_counterfactual_contrast() -> List[dict]:
    """Paired pde_norm - standard contrast for counterfactual BC/IC."""
    by = _by_seed(_load_runs())
    rows = []
    for fam in FAMILIES:
        for kind, prefix in (("bc", "bc"), ("ic", "ic")):
            metrics = ["mean_abs", "max_abs"]
            if kind == "ic":
                metrics.append("mean_abs_over_target_rms")
            for metric in metrics:
                std, pde, deltas = [], [], []
                for seed in SEEDS:
                    s_vals, p_vals = [], []
                    for init in INITS:
                        sb = by[(fam, seed, "standard_raw", init)]["frozen_test"].get(
                            f"counterfactual_{kind}")
                        pb = by[(fam, seed, "pde_norm", init)]["frozen_test"].get(
                            f"counterfactual_{kind}")
                        if sb is not None and pb is not None and metric in sb:
                            s_vals.append(float(sb[metric]))
                            p_vals.append(float(pb[metric]))
                    if s_vals:
                        s = float(np.mean(s_vals))
                        p = float(np.mean(p_vals))
                        std.append(s)
                        pde.append(p)
                        deltas.append(p - s)
                if deltas:
                    rows.append({
                        "family": fam, "metric": f"cf_{prefix}_{metric}",
                        "n_checkpoints": len(deltas),
                        "standard_median": float(np.median(std)),
                        "pde_norm_median": float(np.median(pde)),
                        "median_delta": float(np.median(deltas)),
                        "ci90_lower": bootstrap_median(deltas)["ci90_lower"],
                        "ci90_upper": bootstrap_median(deltas)["ci90_upper"],
                        "sign_test": sign_test(deltas),
                    })
    return rows


def summarize_correlation() -> List[dict]:
    endpoint = json.loads((OUT / "endpoint_results.json").read_text())
    rows = []
    series = []
    for fam in FAMILIES:
        per = endpoint["families"][fam]["n6"]["primary"]["per_checkpoint"]
        series.append((fam, per))
    series.append(("pooled", [r for _, per in series for r in per]))
    pairs = (
        ("agreement_abs", "reference_abs"),
        ("agreement_abs", "pde_rel"),
        ("agreement_abs", "uxx_rel"),
        ("reference_abs", "pde_rel"),
    )
    for name, per in series:
        for xk, yk in pairs:
            xs = [r[xk] for r in per if r.get(yk) is not None]
            ys = [r[yk] for r in per if r.get(yk) is not None]
            if len(xs) < 3:
                continue
            pr = pearsonr(xs, ys)
            sr = spearmanr(xs, ys)
            rows.append({
                "group": name, "x": xk, "y": yk, "n": len(xs),
                "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
                "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue),
            })
    return rows


def summarize_secondary_cohorts() -> List[dict]:
    """Amended agreement endpoint for the architecture/layer checks.

    These cohorts are generalization checks, not the primary N=6 analysis.
    The frozen summaries store only the relative agreement change, so the
    absolute endpoint is recomputed from the per-run JSON records.
    """
    cohorts = {
        "poisson_fourier": {
            "family": "poisson",
            "seeds": (7, 11, 22),
            "root": BASE / "r14_7_arch" / "poisson_fourier" / "poisson",
        },
        "burgers_layer0": {
            "family": "burgers",
            "seeds": (7, 33, 123),
            "root": BASE / "r14_7_layers" / "layer0" / "burgers",
        },
        "burgers_layer2": {
            "family": "burgers",
            "seeds": (7, 33, 123),
            "root": BASE / "r14_7_layers" / "layer2" / "burgers",
        },
    }
    primary_root = BASE / "burgers"
    rows: List[dict] = []
    for name, spec in cohorts.items():
        for field in ("agreement", "reference"):
            deltas, std, pde = [], [], []
            for seed in spec["seeds"]:
                s_vals, p_vals = [], []
                for init in INITS:
                    sp = (spec["root"] / f"seed{seed}" /
                          f"standard_raw_init{init}.json")
                    pp = (spec["root"] / f"seed{seed}" /
                          f"pde_norm_init{init}.json")
                    sr = json.loads(sp.read_text())
                    pr = json.loads(pp.read_text())
                    key = ("agreement_with_direct" if field == "agreement"
                           else "field_error_vs_reference")
                    s_vals.append(float(sr["test"][key]))
                    p_vals.append(float(pr["test"][key]))
                s = float(np.mean(s_vals))
                p = float(np.mean(p_vals))
                std.append(s)
                pde.append(p)
                deltas.append(p - s)
            ci = bootstrap_median(deltas)
            rows.append({
                "cohort": name,
                "family": spec["family"],
                "endpoint": field,
                "n_checkpoints": len(deltas),
                "standard_median": float(np.median(std)),
                "pde_norm_median": float(np.median(pde)),
                "median_delta": ci["median"],
                "ci90_lower": ci["ci90_lower"],
                "ci90_upper": ci["ci90_upper"],
                "sign_test": sign_test(deltas),
            })
    # Layer 1 is the three-checkpoint subset of the primary Burgers result.
    for field in ("agreement", "reference"):
        deltas, std, pde = [], [], []
        for seed in (7, 33, 123):
            s_vals, p_vals = [], []
            for init in INITS:
                sp = (primary_root / f"seed{seed}" /
                      f"standard_raw_init{init}.json")
                pp = (primary_root / f"seed{seed}" /
                      f"pde_norm_init{init}.json")
                sr = json.loads(sp.read_text())
                pr = json.loads(pp.read_text())
                key = ("agreement_with_direct" if field == "agreement"
                       else "field_error_vs_reference")
                s_vals.append(float(sr["test"][key]))
                p_vals.append(float(pr["test"][key]))
            s = float(np.mean(s_vals))
            p = float(np.mean(p_vals))
            std.append(s)
            pde.append(p)
            deltas.append(p - s)
        ci = bootstrap_median(deltas)
        rows.append({
            "cohort": "burgers_layer1",
            "family": "burgers",
            "endpoint": field,
            "n_checkpoints": len(deltas),
            "standard_median": float(np.median(std)),
            "pde_norm_median": float(np.median(pde)),
            "median_delta": ci["median"],
            "ci90_lower": ci["ci90_lower"],
            "ci90_upper": ci["ci90_upper"],
            "sign_test": sign_test(deltas),
        })
    return rows


def _write_csv(path: Path, rows: List[dict], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})


def main() -> None:
    runs = _load_runs()
    in_range = summarize_in_range()
    no_int = summarize_no_intervention()
    direct = summarize_direct_vs_reference()
    dense, dense_rows = summarize_dense()
    bc_ic = summarize_bc_ic()
    bc_ic_cf = summarize_counterfactual_bc_ic()
    bc_ic_contrast = summarize_counterfactual_contrast()
    secondary = summarize_secondary_cohorts()
    corr = summarize_correlation()

    record = {
        "stage": "r15_6_evaluation_diagnostics",
        "n_run_records": len(runs),
        "in_range": in_range,
        "no_intervention": no_int,
        "direct_vs_reference": direct,
        "dense": dense,
        "bc_ic": bc_ic,
        "bc_ic_counterfactual": bc_ic_cf,
        "bc_ic_counterfactual_contrast": bc_ic_contrast,
        "secondary_cohorts": secondary,
        "correlation": corr,
    }
    (DIAG / "summary.json").write_text(
        json.dumps(record, indent=2, default=float) + "\n")

    ir_rows = []
    for key, rec in in_range.items():
        fam, mask, field = key.split("/")
        ir_rows.append({
            "family": fam, "mask": mask, "field": field,
            "n_checkpoints": rec["n_checkpoints"],
            "median_delta": rec["median_delta"],
            "ci90_lower": rec["ci90_lower"], "ci90_upper": rec["ci90_upper"],
            "n_better": rec["sign_test"]["better"],
            "n_worse": rec["sign_test"]["worse"],
            "sign_p": rec["sign_test"]["p_two_sided"],
        })
    _write_csv(DIAG / "in_range.csv", ir_rows,
               ["family", "mask", "field", "n_checkpoints", "median_delta",
                "ci90_lower", "ci90_upper", "n_better", "n_worse", "sign_p"])
    _write_csv(DIAG / "dense_grid.csv", dense_rows,
               ["family", "seed", "field", "standard", "pde_norm", "delta"])
    _write_csv(DIAG / "bc_ic.csv", bc_ic,
               ["family", "mode", "metric", "n", "median", "min", "max"])
    _write_csv(DIAG / "bc_ic_counterfactual.csv", bc_ic_cf,
               ["family", "mode", "metric", "n", "median", "min", "max"])
    cf_rows = []
    for r in bc_ic_contrast:
        cf_rows.append({
            "family": r["family"], "metric": r["metric"],
            "n_checkpoints": r["n_checkpoints"],
            "standard_median": r["standard_median"],
            "pde_norm_median": r["pde_norm_median"],
            "median_delta": r["median_delta"],
            "ci90_lower": r["ci90_lower"], "ci90_upper": r["ci90_upper"],
            "n_better": r["sign_test"]["better"],
            "n_worse": r["sign_test"]["worse"],
            "sign_p": r["sign_test"]["p_two_sided"],
        })
    _write_csv(DIAG / "bc_ic_counterfactual_contrast.csv", cf_rows,
               ["family", "metric", "n_checkpoints", "standard_median",
                "pde_norm_median", "median_delta", "ci90_lower", "ci90_upper",
                "n_better", "n_worse", "sign_p"])
    sec_rows = []
    for r in secondary:
        sec_rows.append({
            "cohort": r["cohort"], "family": r["family"],
            "endpoint": r["endpoint"], "n_checkpoints": r["n_checkpoints"],
            "standard_median": r["standard_median"],
            "pde_norm_median": r["pde_norm_median"],
            "median_delta": r["median_delta"],
            "ci90_lower": r["ci90_lower"], "ci90_upper": r["ci90_upper"],
            "n_better": r["sign_test"]["better"],
            "n_worse": r["sign_test"]["worse"],
            "sign_p": r["sign_test"]["p_two_sided"],
        })
    _write_csv(DIAG / "secondary_cohorts.csv", sec_rows,
               ["cohort", "family", "endpoint", "n_checkpoints",
                "standard_median", "pde_norm_median", "median_delta",
                "ci90_lower", "ci90_upper", "n_better", "n_worse", "sign_p"])
    _write_csv(DIAG / "correlation.csv", corr,
               ["group", "x", "y", "n", "pearson_r", "pearson_p",
                "spearman_rho", "spearman_p"])

    print(f"run records: {len(runs)}")
    for fam in FAMILIES:
        a = in_range[f"{fam}/all/agreement"]
        r = in_range[f"{fam}/all/reference"]
        print(f"{fam}: all-pair agreement {a['median_delta']:+.6f} "
              f"[{a['ci90_lower']:+.6f},{a['ci90_upper']:+.6f}], "
              f"reference {r['median_delta']:+.6f} "
              f"[{r['ci90_lower']:+.6f},{r['ci90_upper']:+.6f}]")
        for mask in ("source_in_range", "both_in_range"):
            x = in_range[f"{fam}/{mask}/agreement"]
            print(f"  {mask}: n={x['per_checkpoint'][0]['n_pairs']} pairs, "
                  f"agreement {x['median_delta']:+.6f} "
                  f"[{x['ci90_lower']:+.6f},{x['ci90_upper']:+.6f}]")
        d = dense[f"{fam}/pde_global"]["delta"]
        print(f"  dense PDE {d['median']:+.6f} "
              f"[{d['ci90_lower']:+.6f},{d['ci90_upper']:+.6f}] "
              f"{d['better']}/{d['n']} improve")


if __name__ == "__main__":
    main()
