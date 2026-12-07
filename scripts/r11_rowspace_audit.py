#!/usr/bin/env python3
"""Rowspace / nullspace audit for R11 DAS subspaces.

Makelov et al. (2023) and Wu et al. (2024) show that a subspace intervention
can look causal while acting entirely through directions that the downstream
readout cannot see.  For a linear readout, decompose the learned subspace
into the rowspace and nullspace of the next linear layer and check whether
the counterfactual effect survives rowspace projection.

R11's downstream map is a nonlinear MLP, so this is a *linearised local*
audit, not a complete account of the network's computation.  It is reported
as a diagnostic, not as a causal proof.

The script expects tagged runs produced with ``--tag audit`` so that the
learned aligners were saved under ``<run>/aligners/init_i.pt``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.baselines import FixedBasisIntervention  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, capture_activation  # noqa: E402
from causal_alignment.orthogonal import complete_orthonormal_basis  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde,
    _evaluate_fixed, _out_dir, _train_dir,
)

RUNS = ROOT / "runs" / "r11_causal_alignment"


def _projector(basis_columns: torch.Tensor) -> torch.Tensor:
    return basis_columns @ basis_columns.transpose(0, 1)


def _overlap_fraction(p_sub: torch.Tensor, p_target: torch.Tensor, k: int) -> float:
    return float(torch.trace(p_sub @ p_target) / k)


def audit_run(path: Path) -> dict:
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
    h_src_test = capture_activation(model, test_set.z_src, cfg.layer_index)
    d = h_train.shape[1]

    # Linearised downstream rowspace: mean Jacobian of the output with
    # respect to the hooked activation.  This is the local analogue of the
    # linear readout rowspace; its rank is one for a scalar output.
    def downstream(hv: torch.Tensor) -> torch.Tensor:
        h = hv
        for i in range(cfg.layer_index + 1, len(model.layers)):
            h = model.layers[i](h)
            if i < len(model.acts):
                h = model.acts[i](h)
        return h

    def scalar_output(hv: torch.Tensor) -> torch.Tensor:
        return downstream(hv.unsqueeze(0)).reshape(-1)[0]

    z_jac = train_set.z_base[:32]
    with torch.enable_grad():
        _, inter = model(z_jac, return_intermediates=True)
        h_jac = inter[cfg.layer_index]
        jac = torch.func.vmap(torch.func.jacrev(scalar_output))(h_jac)
    jmean = jac.mean(dim=0).reshape(-1)
    jnorm = float(torch.linalg.vector_norm(jmean))
    row = (jmean / jmean.norm().clamp(min=1e-8)).reshape(-1, 1)
    p_row = _projector(row)
    p_null = torch.eye(d, device=row.device, dtype=row.dtype) - p_row

    # Stacked per-example Jacobian rowspace: the union of first-order
    # sensitive directions at the sampled training points.
    _u, _s, vh = torch.linalg.svd(jac, full_matrices=False)
    rank_stack = int((_s > max(1e-8, 1e-6 * float(_s.max()))).sum())
    row_stack = vh[:rank_stack].transpose(0, 1)
    p_row_stack = _projector(row_stack)
    p_null_stack = torch.eye(d, device=row_stack.device, dtype=row_stack.dtype) - p_row_stack

    # Data-induced submanifold: top-k PCA directions of the training bank.
    mean = h_train.mean(dim=0)
    _, _, vh_data = torch.linalg.svd(h_train - mean, full_matrices=False)
    p_data = _projector(vh_data[: cfg.k].transpose(0, 1))

    out = {
        "run": path.parent.name,
        "pde": cfg.pde,
        "arch": cfg.arch,
        "seed": cfg.seed,
        "layer_index": cfg.layer_index,
        "k": cfg.k,
        "downstream_mean_jacobian_rank": 1,
        "downstream_mean_jacobian_norm": jnorm,
        "downstream_stacked_jacobian_rank": rank_stack,
        "initializations": [],
    }
    aligner_dir = _out_dir(cfg) / "aligners"
    for i in range(cfg.das_inits):
        state_path = aligner_dir / f"init_{i}.pt"
        if not state_path.exists():
            continue
        aligner = DASAligner(
            d, k=cfg.k, boundless=cfg.boundless, init_seed=cfg.seed + 101 * i
        ).to(h_train.device, h_train.dtype)
        aligner.load_state_dict(torch.load(state_path, map_location=DEVICE,
                                           weights_only=True))
        aligner.set_mean(mean)
        b = aligner.basis()
        p = _projector(b)
        f_row = _overlap_fraction(p, p_row, cfg.k)
        f_null = _overlap_fraction(p, p_null, cfg.k)
        f_data = _overlap_fraction(p, p_data, cfg.k)

        def eval_basis(basis_cols: torch.Tensor) -> float:
            if float(torch.linalg.vector_norm(basis_cols)) < 1e-8:
                return float("nan")
            q = complete_orthonormal_basis(
                basis_cols.transpose(0, 1), d, seed=cfg.seed + i
            )
            res = _evaluate_fixed(
                model, pde, q, aligner.mean, test_set, cfg, cfg.k
            )
            return float(res["field_error_mean"])

        out["initializations"].append({
            "init": i,
            "fraction_in_downstream_rowspace": f_row,
            "fraction_in_downstream_nullspace": f_null,
            "fraction_in_data_submanifold": f_data,
            "fraction_in_stacked_rowspace": _overlap_fraction(p, p_row_stack, cfg.k),
            "fraction_in_stacked_nullspace": _overlap_fraction(p, p_null_stack, cfg.k),
            "field_error_original": eval_basis(b),
            "field_error_rowspace_projected": eval_basis(p_row @ b),
            "field_error_nullspace_projected": eval_basis(p_null @ b),
            "field_error_stacked_rowspace_projected": eval_basis(p_row_stack @ b),
        })
    if out["initializations"]:
        out["median"] = {
            key: float(np.nanmedian([r[key] for r in out["initializations"]]))
            for key in (
                "fraction_in_downstream_rowspace",
                "fraction_in_downstream_nullspace",
                "fraction_in_data_submanifold",
                "field_error_original",
                "field_error_rowspace_projected",
                "field_error_nullspace_projected",
                "field_error_stacked_rowspace_projected",
                "fraction_in_stacked_rowspace",
                "fraction_in_stacked_nullspace",
            )
        }
    return out


def main() -> None:
    tagged = sorted(RUNS.glob("pinn/*_audit/report.json"))
    if not tagged:
        raise SystemExit("no tagged *_audit runs found; run with --tag audit first")
    results = [audit_run(p) for p in tagged]
    out = RUNS / "rowspace_audit.json"
    out.write_text(json.dumps(results, indent=2, default=float))
    for r in results:
        m = r.get("median", {})
        print(f"{r['run']}: row={m.get('fraction_in_downstream_rowspace')} "
              f"null={m.get('fraction_in_downstream_nullspace')} "
              f"err={m.get('field_error_original')} "
              f"err_row={m.get('field_error_rowspace_projected')}")


if __name__ == "__main__":
    main()
