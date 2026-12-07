"""R12.6: reference parameter sensitivity and curvature.

Descriptive analysis of why some families may be easier to align: how
strongly the reference solution changes with the parameter, and how curved
the parameter-to-solution map is.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.parametric_pdes import make_parametric_pde  # noqa: E402
RUNS = ROOT / "runs" / "r12_fidelity"


def main():
    out = {"stage": "r12_parameter_sensitivity", "families": {}}
    for name in ("poisson", "burgers", "allen_cahn"):
        pde = make_parametric_pde(name)
        p0 = pde.param_center
        delta = 0.05 * pde.param_half
        g = torch.Generator().manual_seed(0)
        coords = pde._sample_coords(256, torch.device("cpu"), torch.float32, g)
        def field(p):
            return pde.counterfactual_field(
                coords, torch.full((coords.shape[0], 1), float(p))
            ).reshape(-1)
        u0 = field(p0)
        up = field(p0 + delta)
        um = field(p0 - delta)
        rms = torch.linalg.vector_norm(u0).clamp(min=1e-12)
        # Make the derivatives dimensionless with respect to the parameter
        # range, so families with different units are comparable.
        sens = torch.linalg.vector_norm(up - um) / (2 * delta) / rms * pde.param_half
        curv = torch.linalg.vector_norm(up - 2 * u0 + um) / (delta ** 2) / rms * (pde.param_half ** 2)
        out["families"][name] = {
            "param_center": float(p0),
            "delta": float(delta),
            "relative_sensitivity": float(sens),
            "relative_curvature": float(curv),
        }
    (RUNS / "metrics").mkdir(parents=True, exist_ok=True)
    (RUNS / "metrics" / "parameter_sensitivity.json").write_text(
        json.dumps(out, indent=2, default=float)
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
