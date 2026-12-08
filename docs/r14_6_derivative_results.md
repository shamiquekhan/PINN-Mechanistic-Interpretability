# R14.6a — derivative-aware DAS replication (Burgers)

**Status:** executed. Pre-registered in `docs/r14_6_protocol.md`.
**Cohort:** Burgers/Fourier checkpoints 7, 11, 22, 33, 42, 123; 3 alignment
inits each; 18 derivative runs. Standard and PDE-reweighted comparators are the
existing R14.2/R14.5 runs.
**Artifacts:** `runs/r14_replication/r14_6_derivative/burgers/`.

## 1. Treatment

Standard R11 objective plus the R13.5.1 derivative loss:

```
L = L_field + 1e-3·L_PDE + 0.05·L_CL + 1.0·L_deriv
L_deriv = mean_{u,u_x,u_t,u_xx} MSE(∂pred, ∂direct) / scale_∂
```

Frozen PINN, coupled source, device-independent coordinates, validation-based
selection, locked test, 2000 steps. No combined objective.

## 2. Per-checkpoint effects (derivative − Standard)

| Seed | Δ field | Δ PDE rel | Δ u_xx rel |
| --- | --- | --- | --- |
| 7 | +0.0115 | −17.79% | −33.23% |
| 11 | +0.0004 | −17.16% | −49.69% |
| 22 | −0.0060 | −40.90% | −35.49% |
| 33 | +0.0364 | −19.73% | −56.05% |
| 42 | +0.0021 | −38.19% | −40.40% |
| 123 | +0.0073 | −22.62% | −45.99% |
| **Median** | **+0.0047** | **−21.18%** | **−43.19%** |

90% bootstrap CI: field [−0.0019, +0.0218]; PDE [−38.19, −17.79]%;
`u_xx` [−51.02, −35.49]%.

## 3. Pre-registered hypothesis outcomes

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| **D1** differential | **PASS** | median Δu_xx −43.19% ≤ −5%; 6/6 improve |
| **D2** field non-inferiority | **FAIL** | median Δfield +0.0047 > 0.003; CI upper +0.0218 > 0.006 |
| **D3** physical not worse | **PASS** | median ΔPDE −21.18% ≤ 0 |
| **Overall** | **NOT ESTABLISHED** | D2 fails |

## 4. Comparison with PDE-reweighted DAS

Relative to the PDE-reweighted comparator (median of paired differences
`PDE-reweighted − derivative`):

- field: −0.0041 (PDE-reweighted is **better** on field by 0.0041);
- PDE: +24.8% (PDE-reweighted is **worse** on PDE);
- `u_xx`: +64.9% (PDE-reweighted is **worse** on `u_xx`).

Derivative-aware DAS is the strongest differential/physical intervention but
pays the largest field cost.

## 5. Interpretation

- The derivative objective replicates strongly: every checkpoint improves
  `u_xx` by 33–56%, and the PDE residual by 17–41%.
- It is **not field-fidelity preserving**: the median field error worsens by
  +0.0047, and two checkpoints (7, 33) drive the tail; seed 33 is the worst
  (+0.0364).
- This is exactly the trade-off the combined-objective question needed to
  resolve. Under the pre-registered rule, the derivative method does **not**
  pass non-inferiority, so a combined derivative+physics objective is **not
  justified** by these data.

## 6. Decision

- Do **not** implement the combined derivative+physics objective.
- Report derivative-aware DAS as a replicated but field-costly method; it is a
  useful trade-off endpoint, not a candidate replacement for PDE reweighting.
- The Burgers PDE-reweighting result remains the only fidelity-preserving
  positive result in the programme.

## 7. Limitations

- One family (Burgers/Fourier), one derivative weight (`λ_D=1.0`), one
  architecture/layer.
- `N=6` checkpoints; three alignment inits nested.
- Fixed-budget comparison to Standard is unavailable because the R14.2
  Standard runs predate `test_final_budget`; the derivative runs do record it.
- No MMD or combined objective was run.
