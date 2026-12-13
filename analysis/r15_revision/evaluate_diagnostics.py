#!/usr/bin/env python3
"""Evaluation-only diagnostics for R15.6.

No training, no changes under ``runs/``.  For every frozen checkpoint and
alignment initialization this script re-evaluates the *same* locked test set
that produced the R14 JSONs, checks that the aggregate metrics reproduce,
and records:

* per-pair direct-source agreement and numerical-reference errors, so the
  test pairs can be split by whether the parameter is inside the training
  range;
* a no-intervention baseline (the base-parameter prediction), which asks how
  much of the intervention any method recovers;
* the direct source field's own error against the numerical reference;
* an optional dense-grid evaluation of the counterfactual PDE residual.

The dense grid is a diagnostic, not a new endpoint.  It uses a fixed tensor
grid per family and the same frozen checkpoint/aligner pair.

Run:
    python analysis/r15_revision/evaluate_diagnostics.py --dense-side 64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import (  # noqa: E402
    make_coordinate_sets_deterministic,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    CounterfactualSet, enumerate_counterfactuals, split_parameter_values,
)
from causal_alignment.das import (  # noqa: E402
    DASAligner, DASIntervention, capture_activation,
)
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from causal_alignment.physics_losses import (  # noqa: E402
    boundary_data, condition_loss, initial_data,
)
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)
from experiments.r14_replicate_alignment import (  # noqa: E402
    ARCH, _load_custom_pinn,
)


BASE = ROOT / "runs" / "r14_replication"
OUT = ROOT / "analysis" / "r15_revision" / "diagnostics"
FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS = (7, 11, 22, 33, 42, 123)
MODES = ("standard_raw", "pde_norm")
INITS = (0, 1, 2)
N_TEST_COORDS = 8
N_VALUES = 17
BC_IC_SEED = 20261208


# ---------------------------------------------------------------------------
# Test-set reconstruction
# ---------------------------------------------------------------------------

def _test_set(pde, seed: int, expected_test_hash: Optional[str] = None):
    splits = split_parameter_values(pde, n_values=N_VALUES)
    coords = make_coordinate_sets_deterministic(
        pde, 256 * 8, 64 * 8, 12 * 8, DEVICE, DTYPE, seed=seed + 600)
    if expected_test_hash is not None and coords["test_hash"] != expected_test_hash:
        raise AssertionError(
            f"test coordinate hash mismatch: {coords['test_hash']} != {expected_test_hash}")
    test = enumerate_counterfactuals(
        pde, splits["test"].tolist(), N_TEST_COORDS, DEVICE, DTYPE,
        seed=seed + 33, coords=coords["test"])
    return splits, test


def _dense_coords(pde, n_side: int) -> torch.Tensor:
    if pde.coord_dim == 1:
        x = torch.linspace(-1.0, 1.0, n_side, device=DEVICE, dtype=DTYPE)
        return x.reshape(-1, 1)
    t = torch.linspace(0.0, 1.0, n_side, device=DEVICE, dtype=DTYPE)
    x = torch.linspace(-1.0, 1.0, n_side, device=DEVICE, dtype=DTYPE)
    tt, xx = torch.meshgrid(t, x, indexing="ij")
    return torch.stack([tt.reshape(-1), xx.reshape(-1)], dim=1)


def _dense_test(pde, test, n_side: int):
    coords = _dense_coords(pde, n_side)
    n_pairs = int(test.pair_id.max().item()) + 1
    per_pair = coords.shape[0]
    tiled = coords.repeat(n_pairs, 1)
    base_params = test.param_base.reshape(n_pairs, N_TEST_COORDS)[:, 0]
    src_params = test.param_src.reshape(n_pairs, N_TEST_COORDS)[:, 0]
    param_base = base_params.repeat_interleave(per_pair).reshape(-1, 1)
    param_src = src_params.repeat_interleave(per_pair).reshape(-1, 1)
    z_base = pde.make_input(tiled, param_base)
    z_src = pde.make_input(tiled, param_src)
    y_cf = pde.counterfactual_field(tiled, param_src)
    pair_id = torch.arange(n_pairs, device=DEVICE).repeat_interleave(per_pair)
    return CounterfactualSet(
        z_base=z_base, z_src=z_src, coords=tiled,
        param_base=param_base, param_src=param_src, y_cf=y_cf,
        pair_id=pair_id,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _load_aligner(cfg, seed: int, init: int, path: Path) -> DASAligner:
    # Width is recovered from the saved state's mean buffer.
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    width = int(state["mean"].numel())
    aligner = DASAligner(width, k=cfg.k, boundless=cfg.boundless,
                         init_seed=seed + 101 * init).to(DEVICE, DTYPE)
    aligner.load_state_dict(state)
    aligner.eval()
    return aligner


def _forward(model, pde, test, aligner, cfg) -> Dict[str, torch.Tensor]:
    zb = test.z_base.detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], test.param_src)
    h_s = capture_activation(model, zs, cfg.layer_index, preserve_graph=True)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            pred = model(zb)
            direct = model(zs)
    finally:
        handle.remove()
    return {"pred": pred, "direct": direct, "zb": zb}


def _pair_means(values: torch.Tensor, pair_id: torch.Tensor, n_pairs: int) -> List[float]:
    return [float(values[pair_id == p].mean()) for p in range(n_pairs)]


def _scaled(pred, target) -> torch.Tensor:
    return scaled_field_error(pred, target, target.pow(2).mean().sqrt())


def _condition_metrics(model, pde, aligner, cfg, base_params, src_params,
                       kind: str) -> Optional[dict]:
    """BC/IC error of the *intervened* field at base-parameter inputs.

    The frozen R14 ``bc_*``/``ic_*`` metrics evaluate the model at
    source-parameter inputs, where the interchange is the identity.  This
    function instead uses base-parameter inputs, so the hook actually
    replaces the aligned coordinates, and compares against the source
    boundary/initial target.
    """
    if kind == "bc":
        g_base = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED)
        g_src = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED)
        zb, y = boundary_data(pde, base_params, generator=g_base)
        zs, _ = boundary_data(pde, src_params, generator=g_src)
    else:
        g_base = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED + 1)
        g_src = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED + 1)
        out_b = initial_data(pde, base_params, generator=g_base)
        out_s = initial_data(pde, src_params, generator=g_src)
        if out_b is None or out_s is None:
            return None
        zb, y = out_b
        zs, _ = out_s

    h_s = capture_activation(model, zs, cfg.layer_index, preserve_graph=False)
    with torch.no_grad():
        base_pred = model(zb)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=True)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            pred = model(zb)
    finally:
        handle.remove()
    diff = (pred - y).abs()
    base_diff = (base_pred - y).abs()
    y_rms = float(y.pow(2).mean().sqrt().clamp(min=1e-12))
    return {
        "n": int(y.shape[0]),
        "loss": float(condition_loss(pred, y)),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "mean_abs_over_target_rms": float(diff.mean()) / y_rms,
        "no_intervention_max_abs": float(base_diff.max()),
        "no_intervention_mean_abs": float(base_diff.mean()),
    }


def _summarize_test(model, pde, test, aligner, cfg, js: dict) -> dict:
    fwd = _forward(model, pde, test, aligner, cfg)
    pred, direct = fwd["pred"], fwd["direct"]
    y = test.y_cf
    ref_rows = _scaled(pred, y)
    agr_rows = _scaled(pred, direct)
    direct_ref_rows = _scaled(direct, y)
    n_pairs = int(test.pair_id.max().item()) + 1
    pair_id = test.pair_id

    with torch.no_grad():
        base_pred = model(test.z_base)
    no_agr_rows = _scaled(base_pred, direct)
    no_ref_rows = _scaled(base_pred, y)

    deriv = field_derivatives(pred, fwd["zb"], pde.coord_dim)
    rstats = residual_statistics(
        residual_terms(pde, deriv, fwd["zb"], test.param_src), pred)

    pair_base = test.param_base.reshape(n_pairs, N_TEST_COORDS)[:, 0]
    pair_src = test.param_src.reshape(n_pairs, N_TEST_COORDS)[:, 0]
    per_pair = []
    for i in range(n_pairs):
        per_pair.append({
            "pair": i,
            "param_base": float(pair_base[i]),
            "param_src": float(pair_src[i]),
            "reference": float(ref_rows[pair_id == i].mean()),
            "agreement": float(agr_rows[pair_id == i].mean()),
            "no_intervention_reference": float(no_ref_rows[pair_id == i].mean()),
            "no_intervention_agreement": float(no_agr_rows[pair_id == i].mean()),
            "direct_vs_reference": float(direct_ref_rows[pair_id == i].mean()),
        })

    got = {
        "reference": float(ref_rows.mean()),
        "agreement": float(agr_rows.mean()),
        "pde_global": float(rstats["total"]["global_relative_l2"]),
        "no_intervention_reference": float(no_ref_rows.mean()),
        "no_intervention_agreement": float(no_agr_rows.mean()),
        "direct_vs_reference": float(direct_ref_rows.mean()),
    }
    checks = {}
    for key, frozen_key, tol in (("reference", "field_error_vs_reference", 1e-6),
                                 ("agreement", "agreement_with_direct", 1e-6),
                                 ("pde_global", "pde_global_relative_l2", 1e-4)):
        want = float(js["test"][frozen_key])
        checks[key] = {
            "got": got[key], "want": want,
            "abs_diff": abs(got[key] - want),
            "pass": abs(got[key] - want) <= tol,
        }
    got["per_pair"] = per_pair
    got["counterfactual_bc"] = _condition_metrics(
        model, pde, aligner, cfg, pair_base.reshape(-1, 1),
        pair_src.reshape(-1, 1), "bc")
    got["counterfactual_ic"] = _condition_metrics(
        model, pde, aligner, cfg, pair_base.reshape(-1, 1),
        pair_src.reshape(-1, 1), "ic")
    got["reproduction"] = checks
    return got


def _summarize_dense(model, pde, test, aligner, cfg, n_side: int) -> dict:
    dense = _dense_test(pde, test, n_side)
    fwd = _forward(model, pde, dense, aligner, cfg)
    pred, direct = fwd["pred"], fwd["direct"]
    y = dense.y_cf
    ref_rows = _scaled(pred, y)
    agr_rows = _scaled(pred, direct)
    deriv = field_derivatives(pred, fwd["zb"], pde.coord_dim)
    rstats = residual_statistics(
        residual_terms(pde, deriv, fwd["zb"], dense.param_src), pred)

    n_pairs = int(dense.pair_id.max().item()) + 1
    per_pair = []
    for i in range(n_pairs):
        per_pair.append({
            "pair": i,
            "reference": float(ref_rows[dense.pair_id == i].mean()),
            "agreement": float(agr_rows[dense.pair_id == i].mean()),
        })
    return {
        "n_side": n_side,
        "n_coords_per_pair": int(dense.z_base.shape[0] // n_pairs),
        "reference": float(ref_rows.mean()),
        "agreement": float(agr_rows.mean()),
        "pde_global": float(rstats["total"]["global_relative_l2"]),
        "pde_per_example": float(rstats["total"]["per_example_relative_mean"]),
        "per_pair": per_pair,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_one(family: str, seed: int, mode: str, init: int,
            n_side: Optional[int]) -> dict:
    arch = ARCH[family]
    ckpt_dir = BASE / family / "checkpoints" / f"{family}_{arch}_seed{seed}"
    cfg = R11Config(pde=family, arch=arch, seed=seed, layer_index=1)
    pde = _build_pde(cfg)
    if (ckpt_dir / "checkpoint.pt").exists():
        cfg, pde, model, _, _ = _load_custom_pinn(family, arch, seed, ckpt_dir)
        ckpt_path = ckpt_dir / "checkpoint.pt"
    else:
        model, _, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
        ckpt_path = _train_dir(cfg) / "checkpoint.pt"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    aligner = _load_aligner(
        cfg, seed, init,
        BASE / family / f"seed{seed}" / f"{mode}_init{init}.pt")
    js = json.loads(
        (BASE / family / f"seed{seed}" / f"{mode}_init{init}.json").read_text())

    splits, test = _test_set(pde, seed, js["coordinates"]["test"])
    frozen = _summarize_test(model, pde, test, aligner, cfg, js)
    train_min = float(splits["train"].min())
    train_max = float(splits["train"].max())
    dense = _summarize_dense(model, pde, test, aligner, cfg, n_side) if n_side else None

    rec = {
        "family": family,
        "seed": seed,
        "mode": mode,
        "init": init,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(ckpt_path),
        "train_range": [train_min, train_max],
        "test_params": [float(v) for v in splits["test"]],
        "frozen_test": frozen,
        "dense": dense,
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--inits", default=",".join(str(i) for i in INITS))
    ap.add_argument("--dense-side", type=int, default=64,
                    help="grid side for the dense PDE diagnostic; 0 disables")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    families = tuple(x for x in args.families.split(",") if x)
    seeds = tuple(int(x) for x in args.seeds.split(",") if x)
    modes = tuple(x for x in args.modes.split(",") if x)
    inits = tuple(int(x) for x in args.inits.split(",") if x)
    n_side = args.dense_side or None

    OUT.mkdir(parents=True, exist_ok=True)
    runs_dir = OUT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    n_done = 0
    for family in families:
        for seed in seeds:
            for mode in modes:
                for init in inits:
                    path = runs_dir / f"{family}_seed{seed}_{mode}_init{init}.json"
                    if path.exists() and not args.force:
                        continue
                    rec = run_one(family, seed, mode, init, n_side)
                    path.write_text(json.dumps(rec, indent=2, default=float) + "\n")
                    f = rec["frozen_test"]
                    ok = all(c["pass"] for c in f["reproduction"].values())
                    print(f"{family} seed{seed} {mode} init{init}: "
                          f"repro={ok} agree={f['agreement']:.6f} "
                          f"ref={f['reference']:.6f} "
                          f"pde={f['pde_global']:.6f}"
                          + (f" dense_pde={rec['dense']['pde_global']:.6f}"
                             if rec["dense"] else ""))
                    n_done += 1
    print(f"wrote {n_done} run records under {runs_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
