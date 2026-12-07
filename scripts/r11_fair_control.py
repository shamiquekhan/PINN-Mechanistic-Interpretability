#!/usr/bin/env python3
"""Re-evaluate the no-swap negative control with matched initialisations.

A single random no-swap initialisation can accidentally align with the
parameter; that would make the specificity gate noisy rather than
conservative.  DAS itself is reported as the median of three
initialisations, so the no-swap control must be matched: evaluate three
independent initialisations and take the median, exactly as for DAS.

This script does not retrain any PINN or DAS alignment.  It reloads each
frozen checkpoint and test split, evaluates the untrained no-swap aligners,
updates ``methods.das_no_swap`` and recomputes the per-run verdict with the
same pre-written rule.
"""
from __future__ import annotations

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
from causal_alignment.das import DASAligner, capture_activation  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde,
    _evaluate_aligner, _train_dir, _verdict,
)

RUNS = ROOT / "runs" / "r11_causal_alignment"


def main() -> None:
    reports = sorted((RUNS / "pinn").glob("*/report.json"))
    for path in reports:
        report = json.loads(path.read_text())
        cfg = R11Config(**report["config"])
        pde = _build_pde(cfg)
        model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        train_set = sample_counterfactuals(
            pde, splits["train"], cfg.n_train_pairs, cfg.n_train_coords,
            DEVICE, DTYPE, seed=cfg.seed + 11,
        )
        test_set = enumerate_counterfactuals(
            pde, splits["test"].tolist(), cfg.n_test_coords,
            DEVICE, DTYPE, seed=cfg.seed + 33,
        )
        h_train = capture_activation(model, train_set.z_base, cfg.layer_index)
        d = h_train.shape[1]
        values = []
        for i in range(3):
            aligner = DASAligner(
                d, k=cfg.k, boundless=cfg.boundless,
                init_seed=cfg.seed + 808 + 17 * i,
            ).to(h_train.device, h_train.dtype)
            aligner.set_mean(h_train.mean(dim=0))
            res = _evaluate_aligner(model, pde, aligner, test_set, cfg, hard=True)
            values.append(res["field_error_mean"])
        median = float(np.median(values))
        report["methods"]["das_no_swap"] = {
            "field_error_mean": median,
            "field_error_median": float(np.median(values)),
            "all_init_field_errors": values,
        }
        report["verdict"] = _verdict(
            report["comparisons"], report["methods"], report.get("stability", [])
        )
        path.write_text(json.dumps(report, indent=2, default=float))
        print(f"{path.parent.name}: no-swap median {median:.4f}  "
              f"verdict {report['verdict']['code']}  "
              f"control_ok {report['verdict'].get('control_ok')}")


if __name__ == "__main__":
    main()
