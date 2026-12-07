"""R11: causal-subspace recovery in frozen, parameter-conditioned PINNs.

This is the constructive counterpart to the repository's negative SAE/PCA
causal batteries.  It asks whether an intervention-trained orthogonal
subspace (DAS) finds a physical variable that reconstruction-trained SAE and
PCA dictionaries miss.

Design summary
--------------
* Substrate: a PINN trained on a *family* of PDE solutions with a physical
  parameter in its input (Poisson forcing amplitude; Burgers viscosity).
  The family makes the counterfactual well posed: the network has actually
  seen the parameter vary.
* Split: parameter instances, not spatial points.  Train/validation/test
  parameter values are disjoint.
* Counterfactual: same coordinates, source parameter; target is the
  independent reference field under the source parameter.
* Methods: DAS vs PCA, SAE, ridge probe, matched random orthogonal bases,
  and a shuffled-label DAS negative control.
* Endpoints: held-out counterfactual field error (primary), PDE residual
  under the counterfactual operator, boundary/initial-condition error,
  subspace stability across alignment seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from causal_alignment.baselines import (
    FixedBasisIntervention, build_method_bases,
)
from causal_alignment.counterfactual_dataset import (
    CounterfactualSet, assert_disjoint_splits, enumerate_counterfactuals,
    sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import (
    DASAligner, DASIntervention, capture_activation, freeze_module,
)
from causal_alignment.losses import (
    counterfactual_latent_loss, normalized_residual_loss, relative_field_loss,
)
from causal_alignment.metrics import (
    bootstrap_mean_ci, paired_comparison, paired_sign_flip_pvalue,
    relative_field_error, residual_magnitude, scaled_field_error,
    summarize_errors,
)
from causal_alignment.orthogonal import subspace_distance
from causal_alignment.parametric_pdes import make_parametric_pde
from causal_alignment.train_pinn import (
    PINNTrainConfig, build_model, train_parametric_pinn,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS = PROJECT_ROOT / "runs" / "r11_causal_alignment"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32


@dataclass
class R11Config:
    pde: str = "poisson"          # poisson | burgers | allen_cahn
    arch: str = "tanh"            # tanh | fourier
    seed: int = 7
    layer_index: int = 1
    k: int = 1
    pinn_steps: int = 3500
    pinn_batch: int = 256
    pinn_lr: float = 1e-3
    fourier_n_freq: int = 16
    fourier_scale: float = 0.25
    n_train_pairs: int = 256
    n_train_coords: int = 8
    n_val_pairs: int = 64
    n_val_coords: int = 8
    n_test_coords: int = 8
    das_steps: int = 3000
    das_batch: int = 256
    das_lr: float = 3e-3
    das_inits: int = 3
    boundless: bool = False
    lambda_pde: float = 1e-3
    epsilon_cl: float = 0.05
    sae_steps: int = 1200
    reuse_checkpoint: bool = True
    tag: str = ""


def _train_dir(cfg: R11Config) -> Path:
    return RUNS / "pinn" / f"{cfg.pde}_{cfg.arch}_seed{cfg.seed}"


def _out_dir(cfg: R11Config) -> Path:
    name = f"{cfg.pde}_{cfg.arch}_seed{cfg.seed}"
    if cfg.k != 1:
        name += f"_k{cfg.k}"
    if cfg.layer_index != 1:
        name += f"_layer{cfg.layer_index}"
    if cfg.boundless:
        name += "_boundless"
    if cfg.tag:
        name += f"_{cfg.tag}"
    return RUNS / "pinn" / name


def _build_pde(cfg: R11Config):
    if cfg.pde == "poisson":
        return make_parametric_pde("poisson")
    if cfg.pde == "burgers":
        return make_parametric_pde("burgers")
    if cfg.pde == "allen_cahn":
        return make_parametric_pde("allen_cahn")
    raise ValueError(f"unknown pde {cfg.pde}")


def _build_or_load_pinn(cfg: R11Config, pde, out_dir: Path):
    # The PINN checkpoint is shared across k/layer ablations of the same
    # PDE/architecture/seed; only the report directory is suffixed.
    ckpt_path = _train_dir(cfg) / "checkpoint.pt"
    train_cfg = PINNTrainConfig(
        steps=cfg.pinn_steps,
        batch_size=cfg.pinn_batch,
        lr=cfg.pinn_lr,
        fourier_embed=(cfg.arch == "fourier"),
        fourier_n_freq=cfg.fourier_n_freq,
        fourier_scale=cfg.fourier_scale,
        val_every=500,
        log_every=250,
        val_points=400,
    )
    model = build_model(pde, train_cfg, cfg.seed, DEVICE, DTYPE)
    splits = split_parameter_values(pde, n_values=17)
    assert_disjoint_splits(splits)
    if cfg.reuse_checkpoint and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()
        freeze_module(model)
        return model, splits, {"reused": True, "best_val_error": state.get("best_val_error")}
    out_dir.mkdir(parents=True, exist_ok=True)
    result = train_parametric_pinn(
        pde, train_cfg, cfg.seed, DEVICE, DTYPE,
        val_params=splits["val"].tolist(), out_dir=out_dir,
    )
    model = result.model
    model.eval()
    freeze_module(model)
    return model, splits, {
        "reused": False,
        "best_val_error": result.best_val_error,
        "best_step": result.best_step,
        "wall_time": result.wall_time,
    }


def _activation_bank(model, ds: CounterfactualSet) -> torch.Tensor:
    return capture_activation(model, ds.z_base.to(DEVICE, DTYPE), 1)


def _train_das(
    model,
    pde,
    train: CounterfactualSet,
    val: CounterfactualSet,
    cfg: R11Config,
    init_seed: int,
    h_src_train: torch.Tensor,
    h_cl: torch.Tensor,
    center: torch.Tensor,
    shuffle_targets: bool = False,
    no_swap: bool = False,
) -> DASAligner:
    """Train one alignment on the counterfactual interchange objective."""
    width = train.z_base.shape[1]
    # The hidden width, not the input width, is the alignment dimension.
    d = h_src_train.shape[1]
    aligner = DASAligner(d, k=cfg.k, boundless=cfg.boundless, init_seed=init_seed).to(
        h_src_train.device, h_src_train.dtype
    )
    aligner.set_mean(center)
    if no_swap:
        # The interchange is the identity; there is no counterfactual
        # gradient.  Return the initial alignment so the control can be
        # evaluated with matched initialisations (see scripts/r11_fair_control.py).
        return aligner
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.das_steps)
    n = train.z_base.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(init_seed + 4242)
    best_state = {k: v.detach().clone() for k, v in aligner.state_dict().items()}
    best_val = float("inf")

    for step in range(cfg.das_steps):
        idx = torch.randint(0, n, (min(cfg.das_batch, n),), generator=gen)
        idx = idx.to(train.z_base.device)
        zb = train.z_base[idx].detach().clone().requires_grad_(True)
        ps = train.param_src[idx]
        y = train.y_cf[idx]
        hs = h_src_train[idx]
        if no_swap:
            hs = capture_activation(model, zb.detach(), cfg.layer_index)
        if shuffle_targets:
            perm = torch.randperm(idx.numel(), device=idx.device)
            y = y[perm]
        temp = max(0.1, 1.0 - 0.9 * step / max(1, cfg.das_steps - 1))
        hook = DASIntervention(aligner, hs, temperature=temp, hard=not cfg.boundless)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
            h_cf = hook.last_hidden
            res = pde.residual_from_output(pred, zb, ps)
        finally:
            handle.remove()
        field = relative_field_loss(pred, y)
        pde_loss = normalized_residual_loss(res, pred)
        cl = counterfactual_latent_loss(h_cf, h_cl)
        loss = field + cfg.lambda_pde * pde_loss + cfg.epsilon_cl * cl
        if not torch.isfinite(loss):
            aligner.load_state_dict(best_state)
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 250 == 0 or step == cfg.das_steps - 1:
            val_err = _evaluate_aligner(
                model, pde, aligner, val, cfg, h_cl=None, hard=True
            )["field_error_mean"]
            if val_err < best_val:
                best_val = val_err
                best_state = {k: v.detach().clone() for k, v in aligner.state_dict().items()}
    aligner.load_state_dict(best_state)
    aligner.eval()
    return aligner


def _evaluate_aligner(
    model, pde, aligner, ds: CounterfactualSet, cfg: R11Config,
    h_cl=None, hard: bool = True,
) -> Dict:
    h_src = capture_activation(model, ds.z_src.to(DEVICE, DTYPE), cfg.layer_index)
    hook = DASIntervention(aligner, h_src, hard=hard)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            pred = model(ds.z_base.to(DEVICE, DTYPE))
    finally:
        handle.remove()
    target = ds.y_cf.to(DEVICE, DTYPE)
    scale = target.pow(2).mean().sqrt()
    err = scaled_field_error(pred, target, scale)
    rel = relative_field_error(pred, target)
    return {
        "field_error_mean": float(err.mean()),
        "field_error_median": float(err.median()),
        "field_error_relative_mean": float(rel.mean()),
        "per_example": err.detach().cpu(),
    }


def _evaluate_fixed(
    model, pde, basis, mean, ds: CounterfactualSet, cfg: R11Config,
    k: int,
) -> Dict:
    h_src = capture_activation(model, ds.z_src.to(DEVICE, DTYPE), cfg.layer_index)
    hook = FixedBasisIntervention(basis, mean, k, h_src)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            pred = model(ds.z_base.to(DEVICE, DTYPE))
    finally:
        handle.remove()
    target = ds.y_cf.to(DEVICE, DTYPE)
    scale = target.pow(2).mean().sqrt()
    err = scaled_field_error(pred, target, scale)
    rel = relative_field_error(pred, target)
    return {
        "field_error_mean": float(err.mean()),
        "field_error_median": float(err.median()),
        "field_error_relative_mean": float(rel.mean()),
        "per_example": err.detach().cpu(),
    }


def _residual_for_hook(
    model, pde, ds: CounterfactualSet, hook, cfg: R11Config,
) -> torch.Tensor:
    z = ds.z_base.to(DEVICE, DTYPE).detach().clone().requires_grad_(True)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            u = model(z)
            r = pde.residual_from_output(u, z, ds.param_src.to(DEVICE, DTYPE))
    finally:
        handle.remove()
    r = r.detach()
    denom = torch.linalg.vector_norm(u.detach(), dim=1).clamp(min=1e-8)
    return torch.linalg.vector_norm(r, dim=1) / denom


def run_r11(cfg: R11Config) -> Dict:
    out_dir = _out_dir(cfg)
    train_dir = _train_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    pde = _build_pde(cfg)
    model, splits, train_info = _build_or_load_pinn(cfg, pde, train_dir)
    model.eval()
    freeze_module(model)

    train_set = sample_counterfactuals(
        pde, splits["train"], cfg.n_train_pairs, cfg.n_train_coords,
        DEVICE, DTYPE, seed=cfg.seed + 11,
    )
    val_set = sample_counterfactuals(
        pde, splits["val"], cfg.n_val_pairs, cfg.n_val_coords,
        DEVICE, DTYPE, seed=cfg.seed + 22,
    )
    test_set = enumerate_counterfactuals(
        pde, splits["test"].tolist(), cfg.n_test_coords,
        DEVICE, DTYPE, seed=cfg.seed + 33,
    )

    h_train = capture_activation(model, train_set.z_base, cfg.layer_index)
    h_src_train = capture_activation(model, train_set.z_src, cfg.layer_index)
    h_cl = h_src_train.mean(dim=0, keepdim=True)
    h_src_test = capture_activation(model, test_set.z_src, cfg.layer_index)

    # ---- DAS over multiple initialisations ---------------------------
    das_results = []
    das_aligners = []
    t0 = time.perf_counter()
    for i in range(cfg.das_inits):
        aligner = _train_das(
            model, pde, train_set, val_set, cfg, init_seed=cfg.seed + 101 * i,
            h_src_train=h_src_train, h_cl=h_cl, center=h_train.mean(dim=0),
        )
        eval_res = _evaluate_aligner(model, pde, aligner, test_set, cfg, hard=True)
        eval_res["init"] = i
        eval_res["orthogonality_error"] = aligner.orthogonality_error()
        eval_res["effective_dim"] = aligner.effective_dim()
        das_results.append(eval_res)
        das_aligners.append(aligner)
        aligner_dir = out_dir / "aligners"
        aligner_dir.mkdir(parents=True, exist_ok=True)
        torch.save(aligner.state_dict(), aligner_dir / f"init_{i}.pt")
    das_wall = time.perf_counter() - t0

    # Median-init DAS is the preregistered headline number.
    das_order = np.argsort([r["field_error_mean"] for r in das_results])
    das_main = das_results[int(das_order[len(das_order) // 2])]

    # ---- Fixed-basis baselines --------------------------------------
    bases = build_method_bases(
        h_train, train_set.param_base, k=cfg.k, device=DEVICE, dtype=DTYPE,
        seed=cfg.seed, sae_steps=cfg.sae_steps,
    )
    methods: Dict[str, Dict] = {"das": das_main}
    for name, spec in bases.items():
        if name.startswith("random_"):
            continue
        methods[name] = _evaluate_fixed(
            model, pde, spec["basis"], spec["mean"], test_set, cfg, cfg.k
        )
    random_results = []
    for name, spec in bases.items():
        if not name.startswith("random_"):
            continue
        r = _evaluate_fixed(model, pde, spec["basis"], spec["mean"], test_set, cfg, cfg.k)
        r["name"] = name
        random_results.append(r)
    # Use the median random basis as the matched control, and keep every
    # random seed in the report.  The mean and the per-example curve must
    # come from the same basis, otherwise the paired test is mismatched.
    rand_sorted = sorted(random_results, key=lambda r: r["field_error_mean"])
    rand_mid = rand_sorted[len(rand_sorted) // 2]
    methods["random"] = {
        "field_error_mean": rand_mid["field_error_mean"],
        "field_error_median": rand_mid["field_error_median"],
        "per_example": rand_mid["per_example"],
        "all": [
            {"name": r["name"], "field_error_mean": r["field_error_mean"]}
            for r in random_results
        ],
    }
    rand_spec = bases[rand_mid["name"]]
    rand_hook = FixedBasisIntervention(
        rand_spec["basis"], rand_spec["mean"], cfg.k, h_src_test
    )
    methods["random"]["residual_norm"] = float(
        _residual_for_hook(model, pde, test_set, rand_hook, cfg).mean()
    )

    # ---- Shuffled-target DAS negative control -----------------------
    shuffled = _train_das(
        model, pde, train_set, val_set, cfg, init_seed=cfg.seed + 909,
        h_src_train=h_src_train, h_cl=h_cl, center=h_train.mean(dim=0),
        shuffle_targets=True,
    )
    methods["das_shuffled"] = _evaluate_aligner(
        model, pde, shuffled, test_set, cfg, hard=True
    )
    # Match the no-swap control to DAS's three initialisations; a single
    # random initialisation can accidentally align with the parameter.
    no_swap_results = []
    for i in range(3):
        ns = _train_das(
            model, pde, train_set, val_set, cfg,
            init_seed=cfg.seed + 808 + 17 * i,
            h_src_train=h_src_train, h_cl=h_cl, center=h_train.mean(dim=0),
            no_swap=True,
        )
        no_swap_results.append(_evaluate_aligner(
            model, pde, ns, test_set, cfg, hard=True
        ))
    no_swap_sorted = sorted(no_swap_results, key=lambda r: r["field_error_mean"])
    methods["das_no_swap"] = no_swap_sorted[len(no_swap_sorted) // 2]
    methods["das_no_swap"]["all_init_field_errors"] = [
        r["field_error_mean"] for r in no_swap_results
    ]

    # ---- Physics-consistency endpoints for the main methods ---------
    das_hook = DASIntervention(das_aligners[int(das_order[len(das_order) // 2])],
                               h_src_test, hard=True)
    methods["das"]["residual_norm"] = float(
        _residual_for_hook(model, pde, test_set, das_hook, cfg).mean()
    )
    for name, spec in bases.items():
        if name.startswith("random_"):
            continue
        hook = FixedBasisIntervention(spec["basis"], spec["mean"], cfg.k, h_src_test)
        methods[name]["residual_norm"] = float(
            _residual_for_hook(model, pde, test_set, hook, cfg).mean()
        )

    # ---- Paired statistical comparisons -----------------------------
    def per_pair(errors: torch.Tensor) -> np.ndarray:
        vals = []
        for pid in torch.unique(test_set.pair_id.cpu()).tolist():
            mask = test_set.pair_id.cpu() == pid
            vals.append(float(errors[mask].mean()))
        return np.asarray(vals)

    pair_errors = {name: per_pair(m["per_example"]) for name, m in methods.items()}
    comparisons = {}
    for control in ("random", "pca", "sae", "probe"):
        if control not in pair_errors:
            continue
        comparisons[f"das_vs_{control}"] = paired_comparison(
            pair_errors["das"], pair_errors[control], seed=cfg.seed
        )

    # ---- Alignment stability across initialisations -----------------
    stability = []
    if len(das_aligners) >= 2:
        for i in range(len(das_aligners)):
            for j in range(i + 1, len(das_aligners)):
                p1 = das_aligners[i].projection()
                p2 = das_aligners[j].projection()
                stability.append({
                    "pair": [i, j],
                    "subspace_distance": subspace_distance(p1, p2, cfg.k),
                })

    report = {
        "stage": "r11_das_pinn",
        "config": asdict(cfg),
        "pde": pde.name,
        "param_name": pde.param_name,
        "param_range": [pde.param_min, pde.param_max],
        "splits": {k: v.tolist() for k, v in splits.items()
                   if k in ("train", "val", "test")},
        "train_info": train_info,
        "n_train_examples": len(train_set),
        "n_val_examples": len(val_set),
        "n_test_examples": len(test_set),
        "methods": {
            name: {
                "field_error_mean": float(m["field_error_mean"]),
                "field_error_median": float(m["field_error_median"]),
                "residual_norm": float(m.get("residual_norm", float("nan"))),
            }
            for name, m in methods.items()
        },
        "das_per_init": [
            {
                "init": r["init"],
                "field_error_mean": r["field_error_mean"],
                "field_error_median": r["field_error_median"],
                "orthogonality_error": r["orthogonality_error"],
                "effective_dim": r["effective_dim"],
            }
            for r in das_results
        ],
        "random_all": methods["random"]["all"],
        "comparisons": comparisons,
        "pair_errors": {name: vals.tolist() for name, vals in pair_errors.items()},
        "stability": stability,
        "das_wall_time": das_wall,
        "verdict": _verdict(comparisons, methods, stability),
    }
    out_path = out_dir / "report.json"
    out_path.write_text(json.dumps(report, indent=2, default=float))
    return report


def holm_adjust(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjustment for a named family of p-values."""
    names = [k for k, v in pvalues.items() if np.isfinite(v)]
    ordered = sorted(names, key=lambda k: pvalues[k])
    adjusted = {}
    m = len(ordered)
    running = 0.0
    for i, k in enumerate(ordered):
        val = min(1.0, (m - i) * pvalues[k])
        running = max(running, val)
        adjusted[k] = running
    for k in pvalues:
        adjusted.setdefault(k, float("nan"))
    return adjusted


def _verdict(comparisons: Dict, methods: Dict, stability: List[Dict] | None = None) -> Dict:
    """Pre-written decision rule (R11a/R11b/R11c).

    The confirmatory cell verdict uses the Holm-adjusted DAS-vs-random
    comparison, requires the learned subspace to be stable across
    initialisations, and requires the no-swap negative control to fail.
    A per-run verdict is provisional; the cell verdict is aggregated across
    seeds.
    """
    raw = {
        "random": comparisons.get("das_vs_random", {}).get("p_sign_flip", float("nan")),
        "pca": comparisons.get("das_vs_pca", {}).get("p_sign_flip", float("nan")),
        "sae": comparisons.get("das_vs_sae", {}).get("p_sign_flip", float("nan")),
        "probe": comparisons.get("das_vs_probe", {}).get("p_sign_flip", float("nan")),
    }
    adj = holm_adjust(raw)
    d = comparisons.get("das_vs_random", {})
    adv = d.get("mean_advantage", float("nan"))
    stability_ok = True
    if stability:
        stability_ok = max(s["subspace_distance"] for s in stability) < 0.25
    control_ok = True
    if "das_no_swap" in methods and "das" in methods:
        control_ok = (
            methods["das_no_swap"]["field_error_mean"]
            > 1.25 * methods["das"]["field_error_mean"]
        )
    significant = bool(
        np.isfinite(adj.get("random", float("nan")))
        and adj["random"] < 0.05 and adv > 0
    )
    if significant and stability_ok and control_ok:
        return {
            "code": "R11a",
            "label": "causal subspace recovered",
            "detail": "DAS beats matched random after Holm correction; subspace stable; no-swap control fails",
            "p_raw": raw,
            "p_holm": adj,
            "stability_ok": stability_ok,
            "control_ok": control_ok,
        }
    if np.isfinite(adj.get("random", float("nan"))):
        return {
            "code": "R11b",
            "label": "no causal-subspace advantage detected",
            "detail": "DAS does not beat matched random at the registered bar; estimator confound reduced",
            "p_raw": raw,
            "p_holm": adj,
            "stability_ok": stability_ok,
            "control_ok": control_ok,
        }
    return {
        "code": "R11c",
        "label": "inconclusive",
        "detail": "insufficient or non-finite paired comparison",
        "p_raw": raw,
        "p_holm": adj,
        "stability_ok": stability_ok,
        "control_ok": control_ok,
    }


def aggregate_reports(paths: Sequence[Path], out_path: Path) -> Dict:
    """Aggregate the preregistered cells across PINN seeds.

    The unit is the seed-averaged paired advantage; per-pair differences are
    pooled across seeds for a descriptive bootstrap interval and a sign-flip
    p-value.  The cell verdict is conservative: the pooled DAS-vs-random
    comparison must survive Holm correction, and every seed must pass the
    stability and no-swap-control gates.
    """
    reports = [json.loads(p.read_text()) for p in paths]
    methods = sorted({m for r in reports for m in r["methods"]})
    summary = {}
    for m in methods:
        vals = [r["methods"][m]["field_error_mean"] for r in reports
                if m in r["methods"]]
        ci = bootstrap_mean_ci(vals)
        summary[m] = {"mean": ci["mean"], "ci_lower": ci["ci_lower"],
                      "ci_upper": ci["ci_upper"], "n_runs": ci["n"]}

    controls = ["random", "pca", "sae", "probe"]
    pooled = {}
    raw_p = {}
    for control in controls:
        diffs = []
        seed_adv = []
        for r in reports:
            pe = r.get("pair_errors", {})
            if "das" not in pe or control not in pe:
                continue
            a = np.asarray(pe["das"], dtype=float)
            b = np.asarray(pe[control], dtype=float)
            diffs.extend((b - a).tolist())
            seed_adv.append(float((b - a).mean()))
        if not diffs:
            continue
        ci = bootstrap_mean_ci(diffs)
        p = paired_sign_flip_pvalue(diffs)
        raw_p[control] = p
        pooled[f"das_vs_{control}"] = {
            "mean_advantage": ci["mean"],
            "ci_lower": ci["ci_lower"],
            "ci_upper": ci["ci_upper"],
            "p_sign_flip": p,
            "n_pair_observations": int(ci["n"]),
            "n_seeds": len(seed_adv),
            "seed_mean_advantages": seed_adv,
            "frac_seeds_positive": float(np.mean(np.asarray(seed_adv) > 0))
            if seed_adv else float("nan"),
        }
    holm = holm_adjust(raw_p)
    for control, p in raw_p.items():
        pooled[f"das_vs_{control}"]["p_holm"] = holm.get(control, float("nan"))

    stability_ok = all(
        r.get("verdict", {}).get("stability_ok", True) for r in reports
    )
    control_ok = all(
        r.get("verdict", {}).get("control_ok", True) for r in reports
    )
    random_res = pooled.get("das_vs_random", {})
    significant = bool(
        np.isfinite(random_res.get("p_holm", float("nan")))
        and random_res["p_holm"] < 0.05
        and random_res.get("mean_advantage", 0) > 0
    )
    if significant and stability_ok and control_ok:
        verdict = {"code": "R11a", "label": "causal subspace recovered"}
    elif np.isfinite(random_res.get("p_holm", float("nan"))):
        verdict = {"code": "R11b", "label": "no causal-subspace advantage detected"}
    else:
        verdict = {"code": "R11c", "label": "inconclusive"}

    out = {
        "stage": "r11_das_pinn_aggregate",
        "n_reports": len(reports),
        "reports": [str(Path(p).resolve()) for p in paths],
        "methods": summary,
        "pooled_comparisons": pooled,
        "stability_ok": stability_ok,
        "control_ok": control_ok,
        "verdict": verdict,
        "per_run_verdicts": {
            v: sum(1 for r in reports if r["verdict"]["code"] == v)
            for v in sorted({r["verdict"]["code"] for r in reports})
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson", choices=["poisson", "burgers", "allen_cahn"])
    parser.add_argument("--arch", default="tanh", choices=["tanh", "fourier"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pinn-steps", type=int, default=3500)
    parser.add_argument("--das-steps", type=int, default=3000)
    parser.add_argument("--das-inits", type=int, default=3)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--boundless", action="store_true")
    parser.add_argument("--no-reuse", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--aggregate", nargs="*", default=None)
    args = parser.parse_args()

    if args.aggregate is not None:
        paths = [Path(p) for p in args.aggregate]
        out = aggregate_reports(paths, RUNS / "aggregate.json")
        print(json.dumps(out, indent=2))
        return

    cfg = R11Config(
        pde=args.pde, arch=args.arch, seed=args.seed,
        pinn_steps=args.pinn_steps, das_steps=args.das_steps,
        das_inits=args.das_inits, k=args.k, layer_index=args.layer,
        boundless=args.boundless, reuse_checkpoint=not args.no_reuse,
        tag=args.tag,
    )
    report = run_r11(cfg)
    print(json.dumps(report["methods"], indent=2))
    print(json.dumps(report["comparisons"], indent=2))
    print(json.dumps(report["verdict"], indent=2))


if __name__ == "__main__":
    main()
