# R14.4a — Poisson independent-checkpoint replication

**Status:** executed. 5 Poisson/tanh checkpoints × 3 nested alignment inits ×
3 methods = 45 runs (0 missing, 0 non-finite, 0 PINN changes).
**Protocol:** `docs/r14_4_cross_pde_protocol.md` (frozen before execution).
**Artifacts:** `runs/r14_replication/poisson/`.

## 1. Protocol compliance

- Checkpoints: seeds 7, 11, 22, 42, 123 (all audited reusable, stored config).
- Coupled source path; frozen PINN; deterministic CPU-drawn disjoint
  train/validation/test coordinates (`seed = pinn_seed + 600`).
- Same coordinates for all methods on a checkpoint.
- Validation-based selection (method-specific objective); locked test.
- Normalized `λ_PDE = 0.01`; direct-source field scale; effective raw λ logged.
- No BC/IC, derivative, CL, MMD or combined objective; no coefficient tuning.

## 2. Per-checkpoint paired effects (PDE-reweighted − Standard)

| Seed | Δ field | Δ PDE rel | Δ u_xx rel | Init ΔPDE |
| --- | --- | --- | --- | --- |
| 7 | +0.00272 | −16.06% | −16.48% | −17.75 / −15.56 / −14.88% |
| 11 | −0.00317 | −2.79% | −2.62% | −3.11 / −2.65 / −2.62% |
| 22 | +0.00233 | −11.79% | −12.48% | −11.97 / −12.07 / −11.32% |
| 42 | −0.00045 | −4.41% | −2.62% | −6.41 / −5.92 / −0.89% |
| 123 | +0.01297 | −7.47% | −7.18% | −7.86 / −6.42 / −8.14% |

## 3. Checkpoint-level summary

| Endpoint | Median | Min | Max | 90% bootstrap CI |
| --- | --- | --- | --- | --- |
| Δ field | +0.0023 | −0.0032 | +0.0130 | [−0.0032, +0.0130] |
| Δ PDE rel | −7.47% | −16.06% | −2.79% | [−16.06%, −2.79%] |
| Δ u_xx rel | −7.18% | −16.48% | −2.62% | — |

Sign test on ΔPDE: 5/5 improve, two-sided `p = 0.0625` (descriptive only).

## 4. Hypothesis outcomes

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| **H1** physical consistency | **FAIL** | median ΔPDE −7.47% is below the pre-registered −10% threshold, although 5/5 improve |
| **H2** field non-inferiority | **FAIL** | median Δfield +0.0023 ≤ 0.003, but the 90% CI upper +0.0130 exceeds the 0.006 guard (driven by seed 123) |
| **H3** differential (secondary) | supported | median Δu_xx −7.18%; 5/5 negative |
| **Overall** | **NOT ESTABLISHED** | H1 and H2 both fail |

This is the **trade-off** pattern: physical consistency improves consistently,
but the magnitude is below the pre-registered meaningful effect and the field
cost is heterogeneous.

## 5. PDE-off ablation and fixed budget

- `pde_off` vs Standard: median ΔPDE **+1.51%**, 0/5 improve → the PDE term
  drives the effect.
- Fixed 2000-step budget (not validation-selected): median ΔPDE **−7.01%**,
  median Δfield **+0.0018**, H1/H2 fail. The selected and fixed-budget results
  agree in direction and magnitude.

## 6. Secondary endpoints

- Distribution (candidate − Standard): median Δexcess Mahalanobis **−0.0191**
  (candidate slightly closer to the natural manifold), median Δconditional
  target distance **+0.0024** (slightly farther from the target). Mixed.
- BC diagnostics: unchanged within numerical noise across modes.
- The per-example relative PDE metric is ill-conditioned for Poisson and is
  reported only as secondary; the global metric is the physical endpoint.

## 7. Interpretation

Poisson reproduces the R13.5.3 pilot's **trade-off**, now across five
independently trained checkpoints: the PDE residual and `u_xx` improve in every
checkpoint, but the improvement is smaller than the pre-registered 10%
threshold and field fidelity degrades on the checkpoint-level mean. The field
degradation is concentrated in seed 123 (`+0.0130`); the other four are near
zero or slightly negative.

This is a publishable mixed/negative result: PDE reweighting is not a
fidelity-preserving improvement for Poisson at this coefficient, even though
it consistently reduces the physical residual.

## 8. Limitations

- `N=5`; three alignment inits are nested, not independent PINN seeds.
- The Poisson per-example relative metric is ill-conditioned; global metrics
  are used.
- Fixed-budget sensitivity is available for Poisson (both results reported);
  the primary remains the validation-selected result.
- No claim about other coefficients; `λ=0.01` was frozen.
