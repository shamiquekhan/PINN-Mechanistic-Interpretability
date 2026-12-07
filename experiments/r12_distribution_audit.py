"""R12.2: activation-distribution audit for R11 DAS interventions.

A causal intervention can change the output while entering an activation
region the network rarely visits.  This script measures whether the
DAS-intervened state is distributionally plausible relative to natural
activations:

* relative norm change from the natural target;
* Mahalanobis distance to the training activation distribution;
* nearest-neighbour distance to training activations;
* a grouped natural-vs-intervened classifier (pair-level splits).

The audit is a diagnostic.  A small distance does not prove faithfulness; a
large distance is evidence that the intervention is off-manifold and requires
an explicit caveat.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.baselines import FixedBasisIntervention  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from causal_alignment.orthogonal import random_orthogonal  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r12_fidelity"


def _mahalanobis(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv = np.linalg.pinv(cov)
    delta = x - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", delta, inv, delta))


def _nn_distance(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    # Euclidean nearest-neighbour distance in standardized activation space.
    d2 = ((x[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(d2.min(axis=1))


def _load_aligners(model, train_set, cfg):
    h_train = capture_activation(model, train_set.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligners = []
    for i in range(cfg.das_inits):
        path = _out_dir(cfg) / "aligners" / f"init_{i}.pt"
        if not path.exists():
            continue
        a = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                       init_seed=cfg.seed + 101 * i).to(h_train.device, h_train.dtype)
        a.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        a.set_mean(h_train.mean(dim=0))
        aligners.append(a)
    return aligners, h_train


def _classifier_scores(natural: np.ndarray, intervened: np.ndarray,
                       groups: np.ndarray) -> Dict[str, float]:
    X = np.concatenate([natural, intervened], axis=0)
    y = np.concatenate([np.zeros(len(natural)), np.ones(len(intervened))])
    g = np.concatenate([groups, groups])
    n_splits = min(5, len(np.unique(groups)))
    cv = GroupKFold(n_splits=max(2, n_splits))
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    prob = cross_val_predict(clf, X, y, groups=g, cv=cv, method="predict_proba")[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "n_natural": int(len(natural)),
        "n_intervened": int(len(intervened)),
    }


def run_one(pde_name: str, arch: str, seed: int, tag: str = "audit") -> Dict:
    report_path = ROOT / "runs" / "r11_causal_alignment" / "pinn" / f"{pde_name}_{arch}_seed{seed}_{tag}" / "report.json"
    report = json.loads(report_path.read_text())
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
    test = enumerate_counterfactuals(
        pde, splits["test"].tolist(), cfg.n_test_coords,
        DEVICE, DTYPE, seed=cfg.seed + 33,
    )
    aligners, h_train = _load_aligners(model, train_set, cfg)
    d = h_train.shape[1]
    mean = h_train.mean(dim=0)

    h_t = capture_activation(model, test.z_base, cfg.layer_index)
    h_s = capture_activation(model, test.z_src, cfg.layer_index)
    h_train_np = h_train.detach().cpu().numpy()
    mu = h_train_np.mean(axis=0)
    cov = np.cov(h_train_np.T)
    cov = (1 - 0.1) * cov + 0.1 * np.trace(cov) / d * np.eye(d)
    std = h_train_np.std(axis=0) + 1e-8
    ref = (h_train_np - mu) / std

    # Main DAS initialisation: median by field error from the R11 report.
    order = np.argsort([r["field_error_mean"] for r in report["das_per_init"]])
    main_i = int(order[len(order) // 2])
    das_hook = DASIntervention(aligners[main_i], h_s, hard=True)
    handle = model.acts[cfg.layer_index].register_forward_hook(das_hook)
    try:
        with torch.no_grad():
            _ = model(test.z_base)
    finally:
        handle.remove()
    h_das = das_hook.last_hidden.detach()

    q = random_orthogonal(d, seed=seed + 301, device=DEVICE, dtype=DTYPE)
    rand_hook = FixedBasisIntervention(q, mean, cfg.k, h_s)
    handle = model.acts[cfg.layer_index].register_forward_hook(rand_hook)
    try:
        with torch.no_grad():
            _ = model(test.z_base)
    finally:
        handle.remove()
    h_rand = rand_hook.last_hidden.detach()

    groups = test.pair_id.cpu().numpy()
    out = {
        "stage": "r12_distribution_audit",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "r11_report": str(report_path),
        "main_das_init": main_i,
        "n_examples": int(h_t.shape[0]),
        "methods": {},
    }

    for name, h in (("natural", h_t), ("source", h_s), ("das", h_das),
                    ("random", h_rand)):
        x = h.detach().cpu().numpy()
        xn = (x - mu) / std
        out["methods"][name] = {
            "norm_mean": float(np.linalg.norm(x, axis=1).mean()),
            "relative_norm_change_from_target": float(
                np.mean(np.abs(np.linalg.norm(x, axis=1) -
                               np.linalg.norm(h_t.detach().cpu().numpy(), axis=1)) /
                        (np.linalg.norm(h_t.detach().cpu().numpy(), axis=1) + 1e-8))
            ),
            "mahalanobis_mean": float(_mahalanobis(x, mu, cov).mean()),
            "mahalanobis_median": float(np.median(_mahalanobis(x, mu, cov))),
            "nearest_neighbour_mean": float(_nn_distance(xn, ref).mean()),
            "nearest_neighbour_median": float(np.median(_nn_distance(xn, ref))),
        }

    out["classifier_natural_vs_das"] = _classifier_scores(
        h_t.detach().cpu().numpy(), h_das.detach().cpu().numpy(), groups
    )
    out["classifier_natural_vs_random"] = _classifier_scores(
        h_t.detach().cpu().numpy(), h_rand.detach().cpu().numpy(), groups
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag)
    (RUNS / "metrics").mkdir(parents=True, exist_ok=True)
    path = RUNS / "metrics" / f"distribution_{args.pde}_{args.arch}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
