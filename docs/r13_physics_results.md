# R13.5.3.2 — physics-aware DAS pilot results

**Status:** pilot complete for Poisson, Burgers and Allen-Cahn; no combined
objective was tested.
**Baseline:** R13.5.3.1 implementation.
**Artifacts:** `runs/r13_physics_fidelity/objectives/physics_das/`.

## 1. Poisson pilot

Coupled source path; `standard_raw` is the exact R11 objective. The
normalized coefficient `3.953e-4` is the exact equivalent of the raw
`1e-3` (`effective_raw_lambda_pde = 0.00099996`), and it reproduces the raw
baseline to numerical precision.

| Method | Field | Agreement | u_xx | PDE/ex | PDE/global | BC |
| --- | --- | --- | --- | --- | --- | --- |
| standard_raw | 0.0589 | 0.0576 | 0.1210 | 4.127 | 1.298 | 0.00863 |
| pde_off | 0.0588 | 0.0585 | 0.1235 | 3.832 | 1.323 | 0.00863 |
| pde_norm 3.953e-4 | 0.0589 | 0.0576 | 0.1210 | 4.127 | 1.298 | 0.00863 |
| pde_norm 0.01 | 0.0700 | 0.0551 | 0.1007 | 2.319 | 1.084 | 0.00863 |
| pde_norm 0.1 | 0.1411 | 0.0961 | 0.0723 | 1.848 | 0.789 | 0.00863 |
| pde_norm 1.0 | 0.1684 | 0.1238 | 0.0665 | 1.374 | 0.751 | 0.00863 |
| pde_norm 10.0 | 0.1740 | 0.1380 | 0.0676 | 2.014 | 0.759 | 0.00863 |
| bc_only | 0.0588 | 0.0585 | 0.1235 | 3.832 | 1.323 | 0.00863 |
| pde_bc 0.01/1.0 (3 inits) | 0.0698 | 0.0546 | 0.0997 | 2.281 | 1.071 | 0.00863 |

The PDE residual improves as the weight rises, but field error degrades.
The sweep is not monotonic (weight 1.0 has a lower residual than 10.0). The
BC term has **no measurable effect**; boundary values are already satisfied
and the alignment does not change them. The 3-initialization PDE+BC result is
stable (field 0.0697–0.0700, `u_xx` 0.0992–0.1007).

## 2. Cross-family pilot (one initialization)

| Cell | Method | Field | Agreement | u_xx | PDE/ex | PDE/global | BC | IC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers | standard_raw | 0.0488 | 0.0446 | 0.1852 | 0.609 | 0.287 | 0.00131 | 0.00341 |
| Burgers | pde_norm 0.01 | 0.0499 | 0.0404 | 0.1636 | 0.520 | 0.236 | 0.00122 | 0.00384 |
| Burgers | physics 0.01/1/1 | 0.0499 | 0.0404 | 0.1636 | 0.520 | 0.236 | 0.00123 | 0.00366 |
| Allen-Cahn | standard_raw | 0.0321 | 0.0119 | 0.0495 | 0.0533 | 0.0504 | 0.00030 | 0.00147 |
| Allen-Cahn | pde_norm 0.01 | 0.0320 | 0.0118 | 0.0495 | 0.0526 | 0.0498 | 0.00039 | 0.00169 |
| Allen-Cahn | physics 0.01/1/1 | 0.0320 | 0.0118 | 0.0495 | 0.0526 | 0.0498 | 0.00032 | 0.00159 |

- **Burgers:** the physics objective is promising. It improves agreement,
  `u_xx`, PDE residual and global residual at a small field cost (0.0488 to
  0.0499) and a small IC cost. BC/IC terms do not change the field result.
- **Allen-Cahn:** essentially neutral. Field/derivative/PDE differences are
  tiny; BC/IC terms are redundant.
- **Poisson:** a genuine trade-off. PDE improves substantially, field
  degrades; BC is redundant.
- **All three:** the BC/IC penalties are inactive at the current alignment
  scale. They should not be advertised as useful components without a case
  where they have nonzero gradient.

## 3. Decision

The physics-aware method is **not a universal improvement**:

- Poisson: residual improvement at a field/agreement cost.
- Burgers: promising but single-initialization; needs matched 3-init
  replication before any claim.
- Allen-Cahn: neutral at the tested weight.

No combined objective is justified yet. The next step is a matched
three-initialization Burgers replication with a validation split, and an
explicit BC/IC gradient audit. The current result is a trade-off study, not a
new winning method.

**Follow-up (R13.5.3.2b/c/d) completed.** The matched replications in
`docs/r13_burgers_replication.md`, `docs/r13_allen_cahn_replication.md` and
`docs/r13_matched_comparison.md` supersede this exploratory section:
Burgers replicates a PDE/field/PDE-derivative improvement across all three
alignment initializations; Allen-Cahn is neutral; Poisson's pilot trade-off is
reproduced under the matched split. BC and IC are classified
`weak_gradient`, so those penalties are excluded from the empirical objective.

## 4. Controls and integrity

- PINN weights remained frozen (`frozen_pinn_unchanged=true` in every run).
- Source path was coupled for the physics method; historical detached results
  are labelled separately.
- The exact R11 raw objective is reproduced by the normalized equivalent.
- No PDE term is duplicated.
- Every run reports canonical per-example and global residual definitions.
- Failed/unstable runs: none observed; all completed runs are retained.
