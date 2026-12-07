"""R12.4: reference-solver convergence check.

Compare the Chebyshev reference at two resolutions.  The reference error must
be substantially smaller than the model differences being interpreted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.parametric_pdes import (  # noqa: E402
    AllenCahnReferenceFamily, BurgersReferenceFamily,
)
RUNS = ROOT / "runs" / "r12_fidelity"


def _compare(ref_a, ref_b, param, n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, generator=g)
    x = torch.rand(n, generator=g) * 1.6 - 0.8
    ua = ref_a.field(t, x, torch.full_like(t, param)).reshape(-1)
    ub = ref_b.field(t, x, torch.full_like(t, param)).reshape(-1)
    return float(torch.linalg.vector_norm(ua - ub) /
                 torch.linalg.vector_norm(ub).clamp(min=1e-12))


def main():
    out = {"stage": "r12_solver_validation", "families": {}}
    for name, cls, param in (
        ("burgers", BurgersReferenceFamily, 0.03),
        ("allen_cahn", AllenCahnReferenceFamily, 0.05),
    ):
        coarse = cls([param], n_cheb=64, n_timesteps=200, dt=2e-3)
        medium = cls([param], n_cheb=96, n_timesteps=200, dt=1e-3)
        fine = cls([param], n_cheb=192, n_timesteps=200, dt=5e-4)
        out["families"][name] = {
            "param": param,
            "coarse_vs_medium": _compare(coarse, medium, param),
            "medium_vs_fine": _compare(medium, fine, param),
        }
    (RUNS / "metrics").mkdir(parents=True, exist_ok=True)
    (RUNS / "metrics" / "solver_validation.json").write_text(
        json.dumps(out, indent=2, default=float)
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
