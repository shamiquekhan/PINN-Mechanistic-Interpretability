"""R14.2 matched alignment replication across independent PINN checkpoints.

Runs Standard DAS (raw PDE coefficient), PDE-reweighted DAS (normalized 0.01)
and the PDE-off ablation on frozen PINN checkpoints.  Uses locked
train/validation/test coordinates, validation-based step selection and a
locked test set.  No new objective is defined: the PDE term is the existing
counterfactual residual, reweighted with the R13 fixed field-scale
normalization.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import (  # noqa: E402
    make_coordinate_sets_deterministic,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals,
)
from causal_alignment.das import (  # noqa: E402
    DASAligner, DASIntervention, capture_activation,
)
from causal_alignment.losses import (  # noqa: E402
    counterfactual_latent_loss, relative_field_loss,
)
from causal_alignment.physics_losses import (  # noqa: E402
    compute_scales, physics_loss, pde_raw_loss, standard_loss,
)
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    assert_disjoint_splits, split_parameter_values,
)
from causal_alignment.das import freeze_module  # noqa: E402
from causal_alignment.train_pinn import PINNTrainConfig, build_model  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)
from experiments.r13_physics_das import _eval  # noqa: E402

OUT_BASE = ROOT / "runs" / "r14_replication"
ARCH = {"burgers": "fourier", "poisson": "tanh", "allen_cahn": "fourier"}
METHODS = ("standard_raw", "pde_norm", "pde_off", "derivative")
STEPS = 2000
VAL_EVERY = 250
LAMBDA_NORM = 0.01
LAMBDA_DERIV = 1.0
DERIV_WEIGHTS = {"u": 1.0, "u_x": 1.0, "u_t": 1.0, "u_xx": 1.0}


def _derivative_scales(model, pde, train, n=256):
    zb = train.z_base[:n].detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], train.param_src[:n])
    with torch.enable_grad():
        u = model(zs)
        d = field_derivatives(u, zb, pde.coord_dim)
    return {k: float((v ** 2).mean()) + 1e-8 for k, v in d.items()}


def _deriv_loss(pred, direct, zb, pde, scales):
    dp = field_derivatives(pred, zb, pde.coord_dim)
    dd = field_derivatives(direct, zb, pde.coord_dim)
    total = pred.new_tensor(0.0)
    terms = {}
    for key, weight in DERIV_WEIGHTS.items():
        if key not in dp or key not in dd:
            continue
        val = ((dp[key] - dd[key]) ** 2).mean() / scales[key]
        terms[key] = float(val.detach())
        total = total + weight * val
    return total, terms


def _components(model, pde, aligner, cfg, zb, ps, y, scale, mode, preserve,
                compute_global=False, dscales=None):
    zs = pde.make_input(zb[:, :pde.coord_dim], ps)
    h_s = capture_activation(model, zs, cfg.layer_index, preserve_graph=preserve)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=not preserve)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        pred = model(zb)
        h_cf = hook.last_hidden
    finally:
        handle.remove()
    field = relative_field_loss(pred, y)
    pde_raw = pde_raw_loss(pde, pred, zb, ps)
    cl = counterfactual_latent_loss(h_cf, h_s.mean(dim=0, keepdim=True).detach())
    if mode == "derivative":
        with torch.enable_grad():
            direct = model(pde.make_input(zb[:, :pde.coord_dim], ps))
            deriv, dterms = _deriv_loss(pred, direct, zb, pde, dscales)
        terms = standard_loss(field, pde_raw, cl, cfg.lambda_pde, cfg.epsilon_cl)
        terms["total"] = terms["total"] + LAMBDA_DERIV * deriv
        terms["derivative"] = deriv
        terms["derivative_terms"] = dterms
    elif mode == "standard_raw":
        terms = standard_loss(field, pde_raw, cl, cfg.lambda_pde, cfg.epsilon_cl)
    elif mode == "pde_norm":
        terms = physics_loss(field, pde_raw, scale, None, None, None, None, cl,
                             lambda_pde=LAMBDA_NORM, lambda_bc=0.0,
                             lambda_ic=0.0, epsilon_cl=cfg.epsilon_cl)
    elif mode == "pde_off":
        terms = physics_loss(field, pde_raw, scale, None, None, None, None, cl,
                             lambda_pde=0.0, lambda_bc=0.0, lambda_ic=0.0,
                             epsilon_cl=cfg.epsilon_cl)
    else:
        raise ValueError(mode)
    if compute_global:
        with torch.enable_grad():
            deriv = field_derivatives(pred, zb, pde.coord_dim)
            rstats = residual_statistics(residual_terms(pde, deriv, zb, ps), pred)
        terms["pde_global"] = float(rstats["total"]["global_relative_l2"])
    terms["field_value"] = float(field)
    return terms


@torch.no_grad()
def _val_metrics(model, pde, aligner, cfg, val, scale, mode, dscales=None):
    aligner.eval()
    zb = val.z_base.detach().clone().requires_grad_(True)
    # Gradients w.r.t. alignment parameters are not needed; keep the input graph
    # so the PDE residual can be differentiated w.r.t. coordinates.
    with torch.enable_grad():
        terms = _components(model, pde, aligner, cfg, zb, val.param_src,
                            val.y_cf, scale, mode, preserve=True,
                            compute_global=True, dscales=dscales)
    return {
        "val_total": float(terms["total"].detach()),
        "val_field": terms["field_value"],
        "val_pde_global": terms["pde_global"],
        "val_pde_raw": float(terms["pde_raw"].detach()),
    }


def train_one(model, pde, cfg, seed, mode, init, coords, train, val, scale,
              dscales=None):
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    width = h_train.shape[1]
    init_seed = seed + 101 * init
    aligner = DASAligner(width, k=cfg.k, boundless=cfg.boundless,
                         init_seed=init_seed).to(h_train.device, h_train.dtype)
    aligner.set_mean(h_train.mean(dim=0))
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    n = train.z_base.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(init_seed + 881)
    best = None
    best_step = -1
    history = []
    for step in range(STEPS):
        aligner.train()
        idx = torch.randint(0, n, (min(cfg.das_batch, n),),
                            generator=gen).to(train.z_base.device)
        zb = train.z_base[idx].detach().clone().requires_grad_(True)
        ps = train.param_src[idx]
        y = train.y_cf[idx]
        terms = _components(model, pde, aligner, cfg, zb, ps, y, scale, mode,
                            preserve=True, dscales=dscales)
        loss = terms["total"]
        if not torch.isfinite(loss):
            history.append({"step": step, "non_finite": True})
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % VAL_EVERY == 0 or step == STEPS - 1:
            vm = _val_metrics(model, pde, aligner, cfg, val, scale, mode,
                              dscales=dscales)
            vm["step"] = step
            history.append(vm)
            if best is None or vm["val_total"] < best["val_total"]:
                best = vm
                best_step = step
                best_state = copy.deepcopy(
                    {k: v.detach().cpu().clone()
                     for k, v in aligner.state_dict().items()})
    final_state = {k: v.detach().cpu().clone()
                   for k, v in aligner.state_dict().items()}
    if best is not None:
        aligner.load_state_dict(best_state)
    aligner.eval()
    return aligner, {
        "selected_step": best_step,
        "selected_val_total": None if best is None else best["val_total"],
        "selected_val_field": None if best is None else best["val_field"],
        "selected_val_pde_global": None if best is None else best["val_pde_global"],
        "val_history": history,
    }, final_state


def _load_custom_pinn(family, arch, seed, checkpoint_dir, layer=1):
    cfg = R11Config(pde=family, arch=arch, seed=seed, layer_index=layer)
    pde = _build_pde(cfg)
    state = torch.load(Path(checkpoint_dir) / "checkpoint.pt",
                       map_location=DEVICE, weights_only=True)
    train_cfg = PINNTrainConfig(**state["config"])
    model = build_model(pde, train_cfg, seed, DEVICE, DTYPE)
    model.load_state_dict(state["model"])
    model.eval()
    freeze_module(model)
    splits = split_parameter_values(pde, n_values=17)
    assert_disjoint_splits(splits)
    return cfg, pde, model, splits, state


def run_seed(family: str, seed: int, methods, inits, force: bool = False,
             checkpoint_dir=None, out_base=None, arch=None, layer=1,
             out_name=None):
    arch = arch or ARCH[family]
    if checkpoint_dir is not None:
        cfg, pde, model, splits, ckpt_state = _load_custom_pinn(
            family, arch, seed, checkpoint_dir, layer=layer)
        ckpt_path = Path(checkpoint_dir) / "checkpoint.pt"
    else:
        cfg = R11Config(pde=family, arch=arch, seed=seed, layer_index=layer)
        pde = _build_pde(cfg)
        model, splits, train_info = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
        ckpt_path = _train_dir(cfg) / "checkpoint.pt"
        ckpt_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    coords = make_coordinate_sets_deterministic(pde, 256 * 8, 64 * 8, 12 * 8,
                                                DEVICE, DTYPE, seed=seed + 600)
    train = sample_counterfactuals(pde, splits["train"], 256, 8, DEVICE, DTYPE,
                                   seed=seed + 11, coords=coords["train"])
    val = sample_counterfactuals(pde, splits["val"], 64, 8, DEVICE, DTYPE,
                                 seed=seed + 22, coords=coords["val"])
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                     DEVICE, DTYPE, seed=seed + 33,
                                     coords=coords["test"])
    scale = compute_scales(model, pde, train.param_src[:128]).pde
    dscales = _derivative_scales(model, pde, train) if "derivative" in methods else None
    out = (Path(out_base) if out_base else OUT_BASE) / family / (
        out_name or f"seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    state = ckpt_state
    rec_manifest = {
        "family": family, "arch": arch, "pinn_seed": seed,
        "layer_index": layer,
        "checkpoint_sha256": __import__("hashlib").sha256(
            ckpt_path.read_bytes()).hexdigest(),
        "checkpoint_train_config": state.get("config"),
        "field_scale": scale,
        "effective_raw_lambda": LAMBDA_NORM / scale,
        "steps": STEPS, "val_every": VAL_EVERY,
        "optimizer": {"name": "Adam", "lr": cfg.das_lr,
                      "scheduler": "CosineAnnealingLR", "clip": 1.0},
        "coordinates": {"train": coords["train_hash"],
                        "val": coords["val_hash"],
                        "test": coords["test_hash"],
                        "n_train": int(coords["train"].shape[0]),
                        "n_val": int(coords["val"].shape[0]),
                        "n_test": int(coords["test"].shape[0])},
        "selected_by": "minimum validation objective of the same method",
        "runs": [],
    }
    for mode in methods:
        for init in inits:
            path = out / f"{mode}_init{init}.json"
            if path.exists() and not force:
                rec_manifest["runs"].append(path.stem)
                continue
            before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            aligner, sel, final_state = train_one(model, pde, cfg, seed, mode,
                                                  init, coords, train, val, scale,
                                                  dscales)
            test_metrics = _eval(model, pde, test, aligner, cfg, "coupled",
                                 bc_ic_seed=20261208)
            final_aligner = DASAligner(aligner.width, k=cfg.k,
                                       boundless=cfg.boundless,
                                       init_seed=seed + 101 * init)
            final_aligner.load_state_dict(final_state)
            final_aligner.eval()
            test_final = _eval(model, pde, test, final_aligner, cfg, "coupled",
                               bc_ic_seed=20261208)
            frozen = all(torch.equal(before[k], model.state_dict()[k])
                         for k in before)
            rec = {
                "stage": "r14_replication",
                "family": family, "arch": arch, "pinn_seed": seed,
        "layer_index": layer,
                "mode": mode, "init": init, "init_seed": seed + 101 * init,
                "layer_index": layer,
                "source_path": "coupled",
                "lambda_pde": (cfg.lambda_pde if mode in ("standard_raw", "derivative")
                               else (LAMBDA_NORM if mode == "pde_norm" else 0.0)),
                "lambda_deriv": LAMBDA_DERIV if mode == "derivative" else 0.0,
                "field_scale": scale,
                "effective_raw_lambda_pde": (
                    0.0 if mode == "pde_off" else
                    (cfg.lambda_pde if mode in ("standard_raw", "derivative")
                     else LAMBDA_NORM / scale)),
                "selection": sel,
                "validation": {k: sel[k] for k in sel if k != "val_history"},
                "test": test_metrics,
                "test_final_budget": test_final,
                "frozen_pinn_unchanged": bool(frozen),
                "coordinates": rec_manifest["coordinates"],
            }
            path.write_text(json.dumps(rec, indent=2, default=float))
            torch.save(aligner.state_dict(), out / f"{mode}_init{init}.pt")
            rec_manifest["runs"].append(path.stem)
            print(f"{family} seed{seed} {mode} init{init} "
                  f"val_total={sel['selected_val_total']:.4f} "
                  f"test_field={test_metrics['field_error_vs_reference']:.4f} "
                  f"test_pde={test_metrics['pde_global_relative_l2']:.4f}")
    (out / "manifest.json").write_text(json.dumps(rec_manifest, indent=2))
    return rec_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="burgers")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--method", choices=METHODS + ("all",), default="all")
    ap.add_argument("--init", type=int, default=-1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--out-base", default=None)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()
    methods = METHODS if args.method == "all" else (args.method,)
    inits = (0, 1, 2) if args.init < 0 else (args.init,)
    run_seed(args.family, args.seed, methods, inits, args.force,
             args.checkpoint_dir, args.out_base, args.arch, args.layer,
             args.out_name)


if __name__ == "__main__":
    main()
