# R12 fidelity completion checklist

**R11 frozen at:** `fe0ce84` (tag `r11-completed-fe0ce84`).
**R12 status:** first fidelity block complete; broader replication outstanding.

## Completed

| Item | Artifact | Status |
| --- | --- | --- |
| Freeze R11 and tag it | `r11-completed-fe0ce84` | complete |
| R12 protocol / causal-fidelity definitions / statistical plan | `docs/r12_*.md` | complete |
| Direct input-side counterfactual baseline | `runs/r12_fidelity/reports/*.json` | complete, 3 families |
| Full-donor / no-swap / random / shuffled controls | per-report `controls` | complete |
| Activation-distribution audit | `runs/r12_fidelity/metrics/distribution_*.json` | complete, 3 families |
| Intervention-strength path | `runs/r12_fidelity/metrics/path_*.json` | complete, 3 families |
| Reference-solver convergence | `runs/r12_fidelity/metrics/solver_validation.json` | complete |
| Parameter sensitivity/curvature | `runs/r12_fidelity/metrics/parameter_sensitivity.json` | complete |
| Machine summary | `runs/r12_fidelity/RESULTS.md` | complete |
| Grounding check | `scripts/check_r12_grounded.py` | PASS |
| Focused manuscript fidelity section | `paper/r11_focused/main.tex` | compiled |

## Main outcome

- Field-level DAS is close to the natural direct source-parameter forward pass
  in all three families.
- Derivative-level fidelity fails in Poisson and Burgers: the DAS PDE
  residual is about 92x and 3.6x the direct-input residual. Allen-Cahn is
  about 1.15x and is a causal null.
- The intervention moves off the natural activation manifold, most strongly
  in Poisson (Mahalanobis 6.56 vs 2.84; NN 2.91 vs 1.80).
- The defensible claim is a **field-level parameter counterfactual**, not a
  fully faithful physical mechanism.

## Not done

- R12 across all seeds and layers.
- A distribution-aware DAS objective.
- A third-party independent reproduction of the fidelity block.
- A powered multi-PDE statistical analysis.
- Expansion of the focused draft to the final journal length.
