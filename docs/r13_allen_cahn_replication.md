# R13.5.3.2c — matched Allen-Cahn replication

**Baseline:** `9cb6c49` (with the R13.5.3.2b protocol).
**Scope:** Allen-Cahn Fourier seed 7; alignment initializations 0, 1, 2;
coupled source path; identical protocol to the Burgers replication.

## 1. Protocol

Same as `docs/r13_burgers_replication.md`: disjoint deterministic
train/validation/test coordinates from `causal_alignment/coordinate_sets.py`,
graph-attached source activations, frozen PINN, 2000 steps, `λ_PDE = 0.01`
normalized by the direct-source field mean square. Alignment init `i` uses
`init_seed = 7 + 101*i`. Coordinate manifest:
`allen_cahn_replication/coordinate_manifest.json`.

## 2. BC/IC gradient audit

Same audit procedure as Burgers, run on the training constraint coordinates.

| Init | Component | G_i | ρ_i (`G_i/G_interchange`) | Class |
| --- | --- | --- | --- | --- |
| 0 | interchange | 5.00e-04 | 1.0 | active |
| 0 | PDE | 1.03e-03 | 2.05 | active |
| 0 | BC | 1.04e-08 | 2.1e-05 | weak |
| 0 | IC | 2.28e-08 | 4.6e-05 | weak |
| 1 | interchange | 3.07e-04 | 1.0 | active |
| 1 | PDE | 1.27e-03 | 4.15 | active |
| 1 | BC | 1.19e-08 | 3.9e-05 | weak |
| 1 | IC | 3.06e-08 | 1.0e-04 | weak |
| 2 | interchange | 3.96e-04 | 1.0 | active |
| 2 | PDE | 1.11e-03 | 2.81 | active |
| 2 | BC | 1.03e-08 | 2.6e-05 | weak |
| 2 | IC | 2.80e-08 | 7.1e-05 | weak |

Classification:

```
BC: weak_gradient
IC: weak_gradient
```

As for Burgers, the BC/IC gradients are finite and reach the alignment
parameters but are 4–5 orders of magnitude smaller than the interchange
gradient. BC/IC training variants are therefore omitted.

## 3. Matched replication (locked test set)

| Init | Standard field | PDE λ=0.01 field | Standard PDE/ex | PDE λ=0.01 PDE/ex | Standard u_xx | PDE λ=0.01 u_xx |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0378 | 0.0379 | 0.1027 | 0.1033 | 0.0602 | 0.0600 |
| 1 | 0.0375 | 0.0376 | 0.1101 | 0.1107 | 0.0591 | 0.0590 |
| 2 | 0.0378 | 0.0378 | 0.1183 | 0.1194 | 0.0588 | 0.0586 |

Paired test differences (`standard - candidate`; positive = candidate better):

| Init | Field | PDE/ex | u_xx |
| --- | --- | --- | --- |
| 0 | −0.0000 | −0.0006 | +0.0001 |
| 1 | −0.0000 | −0.0006 | +0.0001 |
| 2 | −0.0000 | −0.0011 | +0.0001 |
| median | −0.0000 | −0.0006 | +0.0001 |

Exact normalized equivalence reproduces `standard_raw_init0` to `< 1e-6`.

Secondary activation-distribution endpoints (`distribution_secondary.json`,
mean over inits) are unchanged between modes: excess Mahalanobis 0.426 vs
0.424, conditional distance to target 0.0880 vs 0.0880. The neutral field/PDE
result therefore has no distributional cost.

Deterministic BC/IC (seed 20261208, invariant across modes to 1e-8):

| `bc_max_abs` | `bc_mean_abs` | `ic_max_abs` | `ic_mean_abs` |
| --- | --- | --- | --- |
| 0.0699 | 0.0177 | 0.0702 | 0.0371 |

## 4. Interpretation

Allen-Cahn is **neutral**: the field is unchanged, the PDE residual is very
slightly worse (by ≈ 0.6–1%), and `u_xx` is slightly better (by < 1%). None of
these differences is material. Unlike Burgers, the PDE term already carries
little error at this weight, so adding it to the objective has nothing to fix.

There is also notable initialization variance in the validation PDE residual
(`standard_raw` validation `pde_per_example_relative_mean` ≈ 0.119, 0.158,
0.394 for inits 0/1/2), even though locked-test metrics are close. This is an
alignment-stability observation, not a coefficient-selection signal.

## 5. Decision

The Allen-Cahn replication does **not** support a universal physics-aware
claim. Together with Burgers (clear improvement) and Poisson (trade-off), the
evidence supports a **family-dependent, PDE-reweighting** conclusion only.
