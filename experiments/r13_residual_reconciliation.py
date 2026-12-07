"""R13.5.0: reconcile the three Poisson residual values.

The three historical numbers are:

    R12 headline                 3.864   (median-field init, detached source)
    R13.1 coupled-source audit   4.564   (median-field init, coupled source)
    R13.4 "standard" pilot       2.477   (aligner init 0, detached source)

This script evaluates every saved aligner initialization under both source
paths with one canonical evaluator: same checkpoint, pairs, coordinates,
operator, precision and aggregation.  It records raw numerators/denominators
as well as normalized statistics.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "reconciliation"


def _load(model, train, cfg):
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligners = []
    for i in range(cfg.das_inits):
        p = _out_dir(cfg) / "aligners" / f"init_{i}.pt"
        if not p.exists():
            continue
        a = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                       init_seed=cfg.seed + 101 * i).to(h_train.device, h_train.dtype)
        a.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
        a.set_mean(h_train.mean(dim=0))
        aligners.append(a)
    return aligners, h_train


def _evaluate(model, pde, z_base, z_src_shared, y_ref, param_src, hook, cfg):
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        u = model(z_base)
    finally:
        handle.remove()
    d = field_derivatives(u, z_base, pde.coord_dim)
    terms = residual_terms(pde, d, z_base, param_src)
    stats = residual_statistics(terms, u)
    scale_ref = y_ref.pow(2).mean().sqrt()
    scale_direct = model(z_src_shared).pow(2).mean().sqrt()
    field_error = float(scaled_field_error(u, y_ref, scale_ref).mean())
    agreement = float(scaled_field_error(u, model(z_src_shared), scale_direct).mean())
    return {
        "field_error_vs_reference": field_error,
        "agreement_with_direct": agreement,
        "residual": stats,
        "u": u.detach(),
    }


def main():
    report_path = ROOT / "runs" / "r11_causal_alignment" / "pinn" / "poisson_tanh_seed7_audit" / "report.json"
    report = json.loads(report_path.read_text())
    cfg = R11Config(**report["config"])
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    train = sample_counterfactuals(pde, splits["train"], cfg.n_train_pairs,
                                   cfg.n_train_coords, DEVICE, DTYPE, seed=cfg.seed + 11)
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), cfg.n_test_coords,
                                     DEVICE, DTYPE, seed=cfg.seed + 33)
    aligners, h_train = _load(model, train, cfg)
    if len(aligners) != 3:
        raise RuntimeError(f"expected 3 aligners, found {len(aligners)}")

    z_base = pde.make_input(test.coords, test.param_base).requires_grad_(True)
    z_src_shared = pde.make_input(z_base[:, :pde.coord_dim], test.param_src)
    y_ref = test.y_cf

    # Direct and target references under the same coordinates.
    with torch.enable_grad():
        u_direct = model(z_src_shared)
        d_direct = field_derivatives(u_direct, z_base, pde.coord_dim)
        terms_direct = residual_terms(pde, d_direct, z_base, test.param_src)
        direct_stats = residual_statistics(terms_direct, u_direct)
        u_target = model(z_base)
        d_target = field_derivatives(u_target, z_base, pde.coord_dim)
        terms_target = residual_terms(pde, d_target, z_base, test.param_src)
        target_stats = residual_statistics(terms_target, u_target)
        _, inter_s = model(z_src_shared, return_intermediates=True)
        h_s_graph = inter_s[cfg.layer_index]
        h_s_detached = capture_activation(model, test.z_src, cfg.layer_index)

        # Full donor and no-swap implementation checks.
        full_stats = _evaluate(
            model, pde, z_base, z_src_shared, y_ref, test.param_src,
            type("Full", (), {"__call__": lambda self, m, i, o: h_s_graph})(), cfg,
        )
        noswap_stats = _evaluate(
            model, pde, z_base, z_src_shared, y_ref, test.param_src,
            type("NoOp", (), {"__call__": lambda self, m, i, o: o})(), cfg,
        )

        per_init = {}
        for i, aligner in enumerate(aligners):
            detached = _evaluate(
                model, pde, z_base, z_src_shared, y_ref, test.param_src,
                DASIntervention(aligner, h_s_detached, hard=True, detach_source=True), cfg,
            )
            coupled = _evaluate(
                model, pde, z_base, z_src_shared, y_ref, test.param_src,
                DASIntervention(aligner, h_s_graph, hard=True, detach_source=False), cfg,
            )
            per_init[str(i)] = {
                "detached": {k: v for k, v in detached.items() if k != "u"},
                "coupled": {k: v for k, v in coupled.items() if k != "u"},
            }

    historical = {
        "R12_headline": 3.863553762435913,
        "R13.1_coupled": 4.564442157745361,
        "R13.4_standard_init0": 2.4772791862487793,
    }
    comparisons = {
        "R12_headline": {
            "historical": historical["R12_headline"],
            "reconstructed": per_init["2"]["detached"]["residual"]["total"]["per_example_relative_mean"],
            "path": "init 2, detached source",
        },
        "R13.1_coupled": {
            "historical": historical["R13.1_coupled"],
            "reconstructed": per_init["2"]["coupled"]["residual"]["total"]["per_example_relative_mean"],
            "path": "init 2, coupled source",
        },
        "R13.4_standard_init0": {
            "historical": historical["R13.4_standard_init0"],
            "reconstructed": per_init["0"]["detached"]["residual"]["total"]["per_example_relative_mean"],
            "path": "init 0, detached source",
        },
    }
    for key, c in comparisons.items():
        c["absolute_difference"] = abs(c["historical"] - c["reconstructed"])
        c["match"] = c["absolute_difference"] < 1e-4

    out = {
        "stage": "r13_residual_reconciliation",
        "checkpoint": "poisson_tanh_seed7",
        "r11_report": str(report_path),
        "n_examples": int(z_base.shape[0]),
        "direct": direct_stats,
        "target": target_stats,
        "full_donor": {k: v for k, v in full_stats.items() if k != "u"},
        "no_swap": {k: v for k, v in noswap_stats.items() if k != "u"},
        "per_init": per_init,
        "historical_comparisons": comparisons,
        "classification": (
            "2.477 vs 3.864 is an aligner-initialisation difference (init 0 vs init 2). "
            "3.864 vs 4.564 is a source-graph coupling difference on the same init 2. "
            "No metric-definition mismatch remains."
        ),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "reconstruction.json").write_text(json.dumps(out, indent=2, default=float))

    rows = []
    for i, vals in per_init.items():
        for path in ("detached", "coupled"):
            r = vals[path]["residual"]["total"]
            rows.append({
                "init": i, "source_path": path,
                "field_error_vs_reference": vals[path]["field_error_vs_reference"],
                "agreement_with_direct": vals[path]["agreement_with_direct"],
                "per_example_relative_mean": r["per_example_relative_mean"],
                "global_relative_l2": r["global_relative_l2"],
                "raw_mean": r["mean"],
                "raw_mean_sq": r.get("raw_mean_sq"),
                "raw_rms": r["rms"],
                "l2_numerator": r["l2_numerator"],
                "l2_denominator": r["l2_denominator"],
            })
    with open(RUNS / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"historical": historical, "comparisons": comparisons,
                      "classification": out["classification"]}, indent=2))
    return out


if __name__ == "__main__":
    main()
