# R13.5.3.2d — consolidated matched comparison

**Baseline:** `9cb6c49`.
**Families:** Poisson (tanh), Burgers (Fourier), Allen-Cahn (Fourier); seed 7.
**Protocol:** locked disjoint train/validation/test coordinates, coupled
source path, alignment initializations 0/1/2, `λ_PDE = 0.01` normalized, no
BC/IC in the objective (see below).

Artifacts: `runs/r13_physics_fidelity/objectives/physics_das/consolidated/`
plus the per-family `*_replication/` directories.

## 1. Co-primary endpoints (locked test)

| Family | Field std → λ=0.01 | PDE global std → λ=0.01 | u_xx std → λ=0.01 |
| --- | --- | --- | --- |
| Burgers | 0.0612 → **0.0593** (−3.0%) | 0.4888 → **0.3834** (−21.6%) | 0.2484 → **0.2280** (−8.2%) |
| Allen-Cahn | 0.0378 → 0.0379 (+0.1%) | 0.0443 → 0.0439 (−1.0%) | 0.0602 → 0.0600 (−0.2%) |
| Poisson | 0.0462 → 0.0584 (+26.4%) | 1.271 → **1.042** (−18.0%) | 0.1128 → **0.0933** (−17.3%) |

(Init-0 values; the three-initialization medians and ranges are in the
per-family docs and `SUMMARY.md`. Percent changes are computed from the
unrounded artifacts.)

## 2. Paired per-initialization direction

| Family | Field | PDE | u_xx | Consistency |
| --- | --- | --- | --- | --- |
| Burgers | improves (+) | improves (+) | improves (+) | 3/3 on all three |
| Allen-Cahn | flat (−0.0000) | slightly worse (−) | flat (+) | 3/3, all marginal |
| Poisson | worse (−) | global improves (+), per-example mixed | improves (+) | 3/3 direction |

Positive delta = candidate has lower error. No initialization reverses the
Burgers result; no initialization reverses the Poisson field cost.

### Secondary activation-distribution endpoints

Mean over the three initializations (`distribution_secondary.json` per family;
not used for selection):

| Family | Mode | Excess Mahalanobis | Conditional distance to target |
| --- | --- | --- | --- |
| Burgers | standard | 1.091 | 0.1247 |
| Burgers | PDE λ=0.01 | 1.104 | 0.1350 |
| Allen-Cahn | standard | 0.426 | 0.0880 |
| Allen-Cahn | PDE λ=0.01 | 0.424 | 0.0880 |
| Poisson | standard | 4.413 | 0.2565 |
| Poisson | PDE λ=0.01 | 4.277 | 0.2654 |

The distribution endpoints show a small on-manifold/target-distance cost for
Burgers despite its field/PDE gain, no change for Allen-Cahn, and a mixed
(slightly better Mahalanobis, slightly worse target distance) result for
Poisson. This is a genuine trade-off worth reporting, not a hidden win.

## 3. BC/IC gradient classification

| Family | BC `ρ = G_BC/G_interchange` | IC `ρ` | Classification |
| --- | --- | --- | --- |
| Burgers | 1.1–1.9 × 10⁻⁶ | 3.7–5.7 × 10⁻⁶ | BC `weak_gradient`, IC `weak_gradient` |
| Allen-Cahn | 2.1–3.9 × 10⁻⁵ | 4.6–10.0 × 10⁻⁵ | BC `weak_gradient`, IC `weak_gradient` |
| Poisson | 1.3–1.4 × 10⁻⁶ | n/a (no IC) | BC `weak_gradient` |

Gradients are finite, nonzero and reach the alignment parameters (not
disconnected, not structural zero), but are 4–6 orders of magnitude below the
interchange gradient. Directional finite-difference checks confirm the
interchange/PDE gradients to ≤ 0.6%; the BC/IC finite differences are
noise-dominated. Deterministic re-evaluation (fixed BC/IC generator seed
20261208) shows BC/IC satisfaction is invariant across objective modes to
`1e-8`. **BC/IC penalties are therefore excluded from the empirical
objective.** They remain available in the implementation but are not part of
the evidence.

## 4. Exact baseline equivalence

The normalized coefficient that is exactly equivalent to the raw R11
`1e-3` (`λ_eq = 1e-3 × field_scale`) reproduces `standard_raw` on every family:

| Family | Field relative diff | PDE relative diff |
| --- | --- | --- |
| Burgers | < 1 × 10⁻⁷ | < 1 × 10⁻⁷ |
| Allen-Cahn | < 1 × 10⁻⁶ | < 1 × 10⁻⁶ |
| Poisson | < 1 × 10⁻⁶ | < 1 × 10⁻⁵ |

This confirms the R11 PDE term is the same single term being reweighted, not a
duplicate.

## 5. Family verdicts

| Family | Verdict | Evidence |
| --- | --- | --- |
| Burgers | **Replicates; Pareto improvement** | field, PDE residual and `u_xx` all improve on 3/3 inits and on locked test |
| Allen-Cahn | **Neutral** | changes ≤ 1%, PDE slightly worse |
| Poisson | **Trade-off** | global PDE and `u_xx` improve, field degrades ~27% |

## 6. Naming and scientific position

The improvement comes entirely from **reweighting the PDE residual already
present in Standard DAS**. BC/IC terms do not contribute. The accurate name
for the empirical finding is therefore:

> **PDE-reweighted DAS** — not a general "physics-aware DAS" win.

The implementation may still be called physics-aware because it supports
BC/IC terms, but the empirical claim should be scoped to PDE reweighting.

## 7. What this does and does not show

Does show:

- A reproducible, family-dependent PDE-reweighting effect on one frozen
  Burgers PINN checkpoint, robust to three alignment initializations and to
  locked test coordinates.
- That the raw `1e-3` PDE coefficient is effectively inert on these cells, so
  the normalized coefficient is a genuine intervention.
- That BC/IC penalties are weak-gradient in this architecture and should not
  be credited with improvements.

Does **not** show:

- Generalization across PINN training seeds or architectures (R14).
- A combined derivative + physics objective (R13.5.4, not run).
- Statistical significance from three alignment initializations.
- That Poisson or Allen-Cahn benefit.

## 8. Decision

- Burgers satisfied the predeclared outcome A (replicated improvement), so the
  Allen-Cahn replication was run; it is neutral.
- Poisson is a trade-off, so it is not a candidate for a fidelity claim.
- No combined objective is implemented or claimed.
- The next justified experiment is **R13.5.4 restricted to Burgers** (derivative
  + PDE reweighting) only if it is framed as a Burgers-specific follow-up, and
  **R14** for independent PINN seeds / architecture replication. Neither is
  started here.
