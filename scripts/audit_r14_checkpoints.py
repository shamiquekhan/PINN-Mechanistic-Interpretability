#!/usr/bin/env python3
"""R14.0 audit of existing R11 PINN checkpoints.

Trains nothing and optimizes nothing.  For each candidate checkpoint it
records provenance, configuration compatibility, checkpoint hash and
independent direct-source field/PDE/BC/IC quality on a deterministic held-out
coordinate set.

Read-only by default: the inventory is printed to stdout.  Use
``--output PATH`` for an explicit candidate file.  Frozen audit files are
never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from audit_io import ProtectedPathError, write_json

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import (  # noqa: E402
    make_coordinate_sets_deterministic,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, split_parameter_values,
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

PINN = ROOT / "runs" / "r11_causal_alignment" / "pinn"

FAMILIES = {
    "burgers": ("fourier", (7, 11, 22, 42, 123)),
    "poisson": ("tanh", (7, 11, 22, 42, 123)),
    "allen_cahn": ("fourier", (7, 11, 22, 42, 123)),
}
REQUIRED_KEYS = ("pde", "arch", "seed", "k", "layer_index", "boundless")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _report_for(name: str) -> Path | None:
    base = PINN / name / "report.json"
    if base.exists():
        return base
    repl = PINN / f"{name}_repl" / "report.json"
    if repl.exists():
        return repl
    return None


def _param_count(state) -> int:
    return int(sum(v.numel() for v in state.values() if torch.is_tensor(v)))


def _evaluate(cfg, pde, model, splits, report):
    coords = make_coordinate_sets_deterministic(pde, 256 * 8, 64 * 8, 12 * 8,
                                                DEVICE, DTYPE, seed=cfg.seed + 600)
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                     DEVICE, DTYPE, seed=cfg.seed + 33,
                                     coords=coords["test"])
    z = test.z_src.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        pred = model(z)
        deriv = field_derivatives(pred, z, pde.coord_dim)
        rstats = residual_statistics(
            residual_terms(pde, deriv, z, test.param_src), pred)
    field = scaled_field_error(pred.detach(), test.y_cf,
                               test.y_cf.pow(2).mean().sqrt()).mean()
    gen = torch.Generator(device=test.param_src.device).manual_seed(20261208)
    z_bc, y_bc = boundary_data(pde, test.param_src, generator=gen)
    with torch.no_grad():
        bc = condition_loss(model(z_bc), y_bc)
        bc_max = float((model(z_bc) - y_bc).abs().max())
    ic = initial_data(pde, test.param_src, generator=gen)
    ic_loss = ic_max = None
    if ic is not None:
        z_ic, y_ic = ic
        with torch.no_grad():
            pic = model(z_ic)
            ic_loss = float(condition_loss(pic, y_ic))
            ic_max = float((pic - y_ic).abs().max())
    return {
        "field_error_scaled_mean": float(field),
        "pde_per_example_relative_mean": rstats["total"]["per_example_relative_mean"],
        "pde_global_relative_l2": rstats["total"]["global_relative_l2"],
        "pde_raw_mean_sq": rstats["total"]["raw_mean_sq"],
        "bc_loss": float(bc),
        "bc_max_abs": bc_max,
        "ic_loss": ic_loss,
        "ic_max_abs": ic_max,
        "n_test_examples": int(test.z_base.shape[0]),
        "coordinate_hashes": {
            "test": coords["test_hash"],
            "train": coords["train_hash"],
            "val": coords["val_hash"],
        },
    }


def collect_inventory() -> list:
    inventory = []
    for family, (arch, seeds) in FAMILIES.items():
        for seed in seeds:
            name = f"{family}_{arch}_seed{seed}"
            d = PINN / name
            ckpt = d / "checkpoint.pt"
            rec = {
                "pde": family,
                "arch": arch,
                "seed": seed,
                "directory": str(d.relative_to(ROOT)),
                "checkpoint_present": ckpt.exists(),
                "checkpoint_sha256": _sha(ckpt) if ckpt.exists() else None,
                "metrics_present": (d / "metrics.json").exists(),
                "aligners_present": (d / "aligners").exists(),
            }
            report_path = _report_for(name)
            rec["report_path"] = None if report_path is None else str(
                report_path.relative_to(ROOT))
            if not ckpt.exists():
                rec["classification"] = "missing"
                inventory.append(rec)
                continue

            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model_state = state.get("model", state) if isinstance(state, dict) else state
            rec["parameter_count"] = _param_count(model_state)
            if isinstance(state, dict):
                rec["checkpoint_fields"] = {
                    "seed": state.get("seed"),
                    "pde": state.get("pde"),
                    "best_val_error": state.get("best_val_error"),
                    "best_step": state.get("best_step"),
                }
                rec["checkpoint_train_config"] = state.get("config")
            metrics_path = d / "metrics.json"
            met = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            rec["training"] = {
                "best_val_error": met.get("best_val_error"),
                "best_step": met.get("best_step"),
                "wall_time_s": met.get("wall_time"),
                "final_val_rel_l2": (met.get("history") or [{}])[-1].get("val_rel_l2"),
            } if met else None

            cfg = R11Config(pde=family, arch=arch, seed=seed)
            pde = _build_pde(cfg)
            rec["config_from_defaults"] = {
                "param_name": pde.param_name,
                "param_min": float(pde.param_min),
                "param_max": float(pde.param_max),
                "input_dim": pde.input_dim,
                "coord_dim": pde.coord_dim,
            }
            if report_path is not None:
                rep = json.loads(report_path.read_text())
                rcfg = rep.get("config", {})
                rec["report_config"] = {k: rcfg.get(k) for k in REQUIRED_KEYS}
                rec["report_param_range"] = rep.get("param_range")
                rec["report_train_info"] = rep.get("train_info")
                rec["config_matches_defaults"] = all(
                    rcfg.get(k) == getattr(cfg, k) for k in REQUIRED_KEYS
                )
                # Verify the report split matches the deterministic split.
                expected = split_parameter_values(pde, n_values=17)
                rep_test = rep.get("splits", {}).get("test")
                if rep_test is not None:
                    rec["report_split_matches_recomputed"] = bool(
                        torch.allclose(torch.as_tensor(rep_test, dtype=DTYPE),
                                       expected["test"].reshape(-1).to(DTYPE))
                    )

            model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            rec["quality"] = _evaluate(cfg, pde, model, splits, report_path)

            if (report_path is not None and rec.get("config_matches_defaults")
                    and rec.get("report_split_matches_recomputed", True)):
                rec["classification"] = "reusable"
            elif report_path is not None:
                rec["classification"] = "reusable_with_documented_caveat"
            else:
                rec["classification"] = "reusable_with_documented_caveat"
                rec["caveat"] = "no R11 DAS report; checkpoint+metrics only"
            inventory.append(rec)
            print(f"{name}: {rec['classification']} "
                  f"field={rec['quality']['field_error_scaled_mean']:.4f} "
                  f"pde={rec['quality']['pde_global_relative_l2']:.4f}",
                  file=sys.stderr)
    return inventory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write the inventory JSON to this path")
    parser.add_argument("--force", action="store_true",
                        help="allow overwriting an existing non-protected output")
    args = parser.parse_args(argv)

    inventory = collect_inventory()
    if args.output:
        try:
            path = write_json(ROOT, args.output, inventory, force=args.force)
        except (ProtectedPathError, FileExistsError) as exc:
            print(f"ERROR {exc}", file=sys.stderr)
            return 2
        print(f"wrote {path}")
    else:
        print(json.dumps(inventory, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
