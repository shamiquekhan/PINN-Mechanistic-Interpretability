"""R12.1: direct input-side counterfactual baseline for R11 DAS interventions.

For a parameter-conditioned PINN, the natural counterfactual is a forward
pass with the source parameter at the target coordinates.  DAS is a
hidden-state intervention; its output must be compared with that natural
forward pass, not only with the reference solution.

Three errors are reported separately:

    E_direct    = ||u_direct - u_ref|| / RMS(u_ref)
    E_DAS       = ||u_DAS    - u_ref|| / RMS(u_ref)
    E_agreement = ||u_DAS    - u_direct|| / RMS(u_direct)

The first asks whether the PINN can represent the counterfactual at all, the
second whether the intervention recovers it, and the third whether the
intervention reproduces the model's own parameter-dependent computation.

Controls: full donor replacement, random orthogonal interchange, shuffled
donor parameter, and no-swap.  The full-donor and no-swap controls are
implementation checks; random and shuffled are chance/specificity controls.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.baselines import FixedBasisIntervention  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import (  # noqa: E402
    DASAligner, DASIntervention, capture_activation,
)
from causal_alignment.metrics import (  # noqa: E402
    bootstrap_mean_ci, paired_comparison, scaled_field_error,
)
from causal_alignment.orthogonal import random_orthogonal  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde,
    _out_dir, _train_dir,
)

RUNS = ROOT / "runs" / "r12_fidelity"


class FullDonorHook:
    """Replace the entire hooked activation with the donor activation."""

    def __init__(self, donor: torch.Tensor):
        self.donor = donor

    def __call__(self, _module, _inputs, _output):
        return self.donor


class NoOpHook:
    """Return the natural activation (no-swap control)."""

    def __call__(self, _module, _inputs, output):
        return output


@dataclass
class EvalResult:
    field_error: torch.Tensor
    agreement: torch.Tensor
    residual: torch.Tensor
    bc_error: float


def _load_aligners(report: dict, model, train_set, cfg: R11Config):
    h_train = capture_activation(model, train_set.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligners = []
    aligner_dir = _out_dir(cfg) / "aligners"
    for i in range(cfg.das_inits):
        path = aligner_dir / f"init_{i}.pt"
        if not path.exists():
            continue
        aligner = DASAligner(
            d, k=cfg.k, boundless=cfg.boundless,
            init_seed=cfg.seed + 101 * i,
        ).to(h_train.device, h_train.dtype)
        aligner.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        aligner.set_mean(h_train.mean(dim=0))
        aligners.append(aligner)
    if not aligners:
        raise FileNotFoundError(f"no aligners found in {aligner_dir}")
    return aligners, h_train


def _forward_with_hook(model, z, hook, layer_index):
    handle = model.acts[layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(z)
    finally:
        handle.remove()


def _residual_norm(model, pde, z, param_src, hook=None, layer_index=1):
    z = z.detach().clone().requires_grad_(True)
    handle = None
    if hook is not None:
        handle = model.acts[layer_index].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            u = model(z)
            r = pde.residual_from_output(u, z, param_src)
    finally:
        if handle is not None:
            handle.remove()
    r = r.detach()
    return torch.linalg.vector_norm(r, dim=1) / torch.linalg.vector_norm(u.detach(), dim=1).clamp(min=1e-8)


def _bc_error(model, pde, param_src, hook=None, layer_index=1):
    """Boundary/IC error at a fixed source parameter."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    if isinstance(param_src, torch.Tensor):
        param_src = float(param_src.mean())
    handle = None
    if hook is not None:
        handle = model.acts[layer_index].register_forward_hook(hook)
    try:
        if pde.name == "parametric_poisson_1d":
            x = torch.tensor([[-1.0], [1.0]], device=device, dtype=dtype)
            p = torch.full((2, 1), float(param_src), device=device, dtype=dtype)
            z = pde.make_input(x, p)
            with torch.no_grad():
                return float((model(z) ** 2).mean())
        if pde.name == "parametric_burgers_1d":
            t = torch.linspace(0.0, 1.0, 33, device=device, dtype=dtype).reshape(-1, 1)
            p = torch.full_like(t, float(param_src))
            zl = torch.cat([t, torch.full_like(t, -1.0), p], dim=1)
            zr = torch.cat([t, torch.full_like(t, 1.0), p], dim=1)
            x = torch.linspace(-1.0, 1.0, 33, device=device, dtype=dtype).reshape(-1, 1)
            zic = torch.cat([torch.zeros_like(x), x, torch.full_like(x, float(param_src))], dim=1)
            with torch.no_grad():
                return float(((model(zl) ** 2).mean() + (model(zr) ** 2).mean() +
                              ((model(zic) + torch.sin(np.pi * x)) ** 2).mean()) / 3.0)
        return float("nan")
    finally:
        if handle is not None:
            handle.remove()


def _per_pair(values: torch.Tensor, pair_id: torch.Tensor) -> np.ndarray:
    out = []
    for pid in torch.unique(pair_id.cpu()).tolist():
        mask = pair_id.cpu() == pid
        out.append(float(values[mask].mean()))
    return np.asarray(out)


def run_one(pde_name: str, arch: str, seed: int, tag: str = "audit") -> Dict:
    report_path = ROOT / "runs" / "r11_causal_alignment" / "pinn" / f"{pde_name}_{arch}_seed{seed}_{tag}" / "report.json"
    if not report_path.exists():
        raise FileNotFoundError(report_path)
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
    aligners, h_train = _load_aligners(report, model, train_set, cfg)
    d = h_train.shape[1]
    mean = h_train.mean(dim=0)

    z_base, z_src = test.z_base, test.z_src
    y_ref = test.y_cf
    scale_ref = y_ref.pow(2).mean().sqrt()
    h_src = capture_activation(model, z_src, cfg.layer_index)
    h_base = capture_activation(model, z_base, cfg.layer_index)

    with torch.no_grad():
        u_target = model(z_base)
        u_direct = model(z_src)
    scale_direct = u_direct.pow(2).mean().sqrt()

    out = {
        "stage": "r12_input_counterfactuals",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "r11_report": str(report_path),
        "n_examples": int(z_base.shape[0]),
        "n_pairs": int(test.pair_id.unique().numel()),
        "direct_vs_reference": {},
        "das_vs_reference": {},
        "das_vs_direct": {},
        "controls": {},
    }

    def summarise(values: torch.Tensor, pair_id: torch.Tensor) -> Dict:
        per_pair = _per_pair(values, pair_id)
        ci = bootstrap_mean_ci(per_pair, seed=seed)
        return {"mean": ci["mean"], "ci_lower": ci["ci_lower"],
                "ci_upper": ci["ci_upper"], "n_pairs": ci["n"]}

    direct_field = scaled_field_error(u_direct, y_ref, scale_ref)
    direct_resid = _residual_norm(model, pde, z_src, test.param_src)
    out["direct_vs_reference"] = {
        **summarise(direct_field, test.pair_id),
        "residual_mean": float(direct_resid.mean()),
        "bc_error": _bc_error(model, pde, test.param_src),
    }
    out["natural_target_vs_reference"] = summarise(
        scaled_field_error(u_target, y_ref, scale_ref), test.pair_id
    )

    das_rows = []
    for i, aligner in enumerate(aligners):
        hook = DASIntervention(aligner, h_src, hard=True)
        field = scaled_field_error(
            _forward_with_hook(model, z_base, hook, cfg.layer_index),
            y_ref, scale_ref,
        )
        agree = scaled_field_error(
            _forward_with_hook(model, z_base, DASIntervention(aligner, h_src, hard=True), cfg.layer_index),
            u_direct, scale_direct,
        )
        resid = _residual_norm(model, pde, z_base, test.param_src,
                               DASIntervention(aligner, h_src, hard=True), cfg.layer_index)
        das_rows.append({
            "init": i,
            "field": summarise(field, test.pair_id),
            "agreement": summarise(agree, test.pair_id),
            "residual_mean": float(resid.mean()),
            "bc_error": None,
            "_field_per_example": field.detach().cpu(),
            "_agree_per_example": agree.detach().cpu(),
        })
    # Headline DAS is the median-by-field initialisation.
    das_sorted = sorted(das_rows, key=lambda r: r["field"]["mean"])
    das_main = das_sorted[len(das_sorted) // 2]
    out["das_vs_reference"] = das_main["field"]
    out["das_vs_direct"] = das_main["agreement"]
    out["das_residual_mean"] = das_main["residual_mean"]
    out["das_bc_error"] = None
    out["das_per_init"] = [{k: v for k, v in r.items() if not k.startswith("_")}
                           for r in das_rows]

    # Full donor: should exactly reproduce the direct output.
    full_hook = FullDonorHook(h_src)
    full_field = scaled_field_error(
        _forward_with_hook(model, z_base, full_hook, cfg.layer_index), y_ref, scale_ref
    )
    out["controls"]["full_donor"] = {
        **summarise(full_field, test.pair_id),
        "agreement_with_direct": float(
            scaled_field_error(
                _forward_with_hook(model, z_base, FullDonorHook(h_src), cfg.layer_index),
                u_direct, scale_direct,
            ).mean()
        ),
    }

    # No-swap: should exactly reproduce the target.
    no_swap_field = scaled_field_error(
        _forward_with_hook(model, z_base, NoOpHook(), cfg.layer_index), y_ref, scale_ref
    )
    out["controls"]["no_swap"] = {
        **summarise(no_swap_field, test.pair_id),
        "agreement_with_target": float(
            scaled_field_error(
                _forward_with_hook(model, z_base, NoOpHook(), cfg.layer_index),
                u_target, u_target.pow(2).mean().sqrt(),
            ).mean()
        ),
    }

    # Random orthogonal interchange, median of three seeds.
    rand_rows = []
    for j in range(3):
        q = random_orthogonal(d, seed=seed + 301 + 17 * j, device=DEVICE, dtype=DTYPE)
        hook = FixedBasisIntervention(q, mean, cfg.k, h_src)
        pred = _forward_with_hook(model, z_base, hook, cfg.layer_index)
        field = scaled_field_error(pred, y_ref, scale_ref)
        agree = scaled_field_error(pred, u_direct, scale_direct)
        rand_rows.append({
            "seed": seed + 301 + 17 * j,
            "field": summarise(field, test.pair_id),
            "agreement": summarise(agree, test.pair_id),
            "residual_mean": float(_residual_norm(
                model, pde, z_base, test.param_src,
                FixedBasisIntervention(q, mean, cfg.k, h_src), cfg.layer_index
            ).mean()),
            "_field_per_example": field.detach().cpu(),
        })
    rand_sorted = sorted(rand_rows, key=lambda r: r["field"]["mean"])
    rand_main = rand_sorted[len(rand_sorted) // 2]
    out["controls"]["random"] = {
        **rand_main["field"],
        "agreement_with_direct": rand_main["agreement"],
        "residual_mean": rand_main["residual_mean"],
        "all": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rand_rows],
    }

    # Shuffled donor parameter, true reference target.
    perm = torch.randperm(z_src.shape[0], device=z_src.device)
    param_shuf = test.param_src[perm]
    z_src_shuf = pde.make_input(test.coords, param_shuf)
    h_src_shuf = capture_activation(model, z_src_shuf, cfg.layer_index)
    hook = DASIntervention(aligners[das_main["init"]], h_src_shuf, hard=True)
    shuf_field = scaled_field_error(
        _forward_with_hook(model, z_base, hook, cfg.layer_index), y_ref, scale_ref
    )
    out["controls"]["shuffled_donor"] = summarise(shuf_field, test.pair_id)

    # Paired comparisons on per-pair means.
    das_pair = _per_pair(das_main["_field_per_example"], test.pair_id)
    out["comparisons"] = {
        "das_minus_direct": {
            "mean_field_difference": float(np.mean(das_pair - _per_pair(direct_field, test.pair_id))),
            "paired": paired_comparison(das_pair, _per_pair(direct_field, test.pair_id), seed=seed),
        },
        "das_minus_random": {
            "mean_field_difference": float(np.mean(das_pair - _per_pair(rand_main["_field_per_example"], test.pair_id))),
            "paired": paired_comparison(das_pair, _per_pair(rand_main["_field_per_example"], test.pair_id), seed=seed),
        },
        "das_minus_no_swap": {
            "mean_field_difference": float(np.mean(das_pair - _per_pair(no_swap_field, test.pair_id))),
            "paired": paired_comparison(das_pair, _per_pair(no_swap_field, test.pair_id), seed=seed),
        },
    }

    # Store compact per-pair arrays for later re-analysis.
    out["_pair_errors"] = {
        "direct": _per_pair(direct_field, test.pair_id).tolist(),
        "das": das_pair.tolist(),
        "random": _per_pair(rand_main["_field_per_example"], test.pair_id).tolist(),
        "no_swap": _per_pair(no_swap_field, test.pair_id).tolist(),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "reports").mkdir(parents=True, exist_ok=True)
    path = RUNS / "reports" / f"{args.pde}_{args.arch}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({
        "pde": out["pde"], "arch": out["arch"],
        "direct": out["direct_vs_reference"],
        "das": out["das_vs_reference"],
        "agreement": out["das_vs_direct"],
        "controls": {k: (v if k not in ("random",) else {kk: vv for kk, vv in v.items() if kk != "all"})
                     for k, v in out["controls"].items()},
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
