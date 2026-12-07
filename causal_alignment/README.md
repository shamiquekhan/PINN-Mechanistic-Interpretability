# causal_alignment

R11's continuous-physics Distributed Alignment Search (DAS) package.

## Modules

| File | Purpose |
|---|---|
| `orthogonal.py` | `OrthogonalAlignment` (`Q = expm(A - A.T)`), random orthogonal bases, subspace completion, projection distance. |
| `das.py` | `DASAligner` (fixed-k or Boundless soft mask), differentiable interchange hook, activation capture. |
| `parametric_pdes.py` | Parameter-conditioned Poisson (forcing amplitude) and Burgers (viscosity), with an independent Chebyshev Dirichlet reference. |
| `parametric_model.py` | MLP with a coordinate-only Fourier embedding and a raw parameter column. |
| `train_pinn.py` | Small family trainer (Adam, PDE residual + boundary/IC loss, cosine schedule, early stopping). |
| `counterfactual_dataset.py` | Instance-level parameter splits and base/source counterfactual pairs. |
| `losses.py` | Field, normalized residual, and Counterfactual Latent losses. |
| `metrics.py` | Scaled field error, residual magnitude, bootstrap CI, paired sign-flip test. |
| `baselines.py` | PCA, SAE, ridge probe, random orthogonal, and fixed-basis interchange. |

## Conventions

Activations are row vectors `h` of shape `(N, d)`. An orthogonal `Q` maps
`z = h @ Q`; the first `k` columns of `Q` span the candidate causal
subspace. The interchange operator is

```text
z_cf = (1 - m) * (h_base @ Q) + m * (h_src @ Q)
h_cf = z_cf @ Q.T
```

with `h_src` detached. The source is never differentiated through.

## Quick check

```bash
python -m pytest tests/unit/test_causal_alignment.py -q
python -m experiments.r11_das_synthetic --steps 2500 --inits 2 --seed 0
```

The synthetic gate must pass before any PINN result is interpreted. See
`docs/r11_preregistration.md`.
