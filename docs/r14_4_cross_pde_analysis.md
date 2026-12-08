# R14.4c — cross-PDE analysis

**Status:** executed. Burgers (R14.2), Poisson and Allen-Cahn each replicated
across five independently trained PINN checkpoints with the same treatment.
**Protocols:** `docs/r14_protocol.md`, `docs/r14_4_cross_pde_protocol.md`.
**Artifacts:** `runs/r14_replication/statistics/cross_pde_summary.json`.

Families are **not pooled**. The family-specific results are the primary
evidence; the interaction pattern is exploratory.

## 1. Family-specific outcomes

| Family | Median ΔPDE | 90% CI | Checkpoints improving | Median Δfield | H1 | H2 | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burgers | **−12.71%** | [−18.15, −3.80]% | 5/5 | −0.0005 | PASS | PASS | **SUCCESS** |
| Poisson | −7.47% | [−16.06, −2.79]% | 5/5 | +0.0023 | FAIL | FAIL | NOT ESTABLISHED |
| Allen-Cahn | −0.53% | [−0.94, −0.01]% | 5/5 | −0.0000 | FAIL | PASS | NOT ESTABLISHED |

The sign of the PDE change is the same in every family (improvement), but the
magnitude and the field response differ sharply.

## 2. Pattern

| Family | Pattern | Reading |
| --- | --- | --- |
| Burgers | **positive within field margin** | physical and differential gains without field loss |
| Poisson | **trade-off** | physical gains consistent but below the 10% threshold; field non-inferiority fails (seed 123 tail) |
| Allen-Cahn | **neutral** | sub-1% PDE change; field and distribution unchanged |

This matches the pre-registered decision table entry:

> trade-off (Poisson) + neutral (Allen-Cahn) → **PDE-dependent method effect;
> not a universal improvement.**

## 3. Exploratory family-by-method interaction

No pooled average is computed because the physical problems differ. The
observable interaction is:

- The PDE effect size ranges from −12.7% (Burgers) to −0.5% (Allen-Cahn), more
  than an order of magnitude.
- The field response changes sign: slightly negative (Burgers), positive but
  tail-driven (Poisson), and zero (Allen-Cahn).
- The PDE-off ablation removes the PDE gain in all three families
  (+0.63%, +1.51%, +0.03%), confirming the treatment is the PDE term rather
  than the alignment machinery.

Interpreting this as a formal interaction estimate would require a
hierarchical model with family as a factor and more checkpoints; that is left
as exploratory evidence.

## 4. Fixed-budget sensitivity

| Family | Selected ΔPDE | Fixed-budget ΔPDE | Selected Δfield | Fixed-budget Δfield |
| --- | --- | --- | --- | --- |
| Poisson | −7.47% | −7.01% | +0.0023 | +0.0018 |
| Allen-Cahn | −0.53% | −0.95% | −0.0000 | +0.0000 |
| Burgers | −12.71% | −13.33% | −0.0005 | −0.0002 |

All three families are unchanged at the common 2000-step budget. The Burgers
fixed-budget replication was run in a separate artifact tree
(`runs/r14_replication/burgers_fixed_budget/`) so the validated R14.2 artifacts
were not overwritten; its selected-checkpoint rerun reproduces the original
R14.2 medians exactly (ΔPDE −12.71%, Δfield −0.00052).

## 5. Scientific conclusion

1. **PDE reweighting is family-dependent.** It is a clear success only for
   Burgers at the frozen coefficient.
2. **Physical consistency and counterfactual fidelity are related but
   distinct.** Burgers improves both; Poisson improves the physical residual
   while paying a field cost; Allen-Cahn changes neither materially.
3. **The R13 single-family result was not a universal mechanism.** The
   cross-checkpoint replication confirms the Burgers effect and simultaneously
   shows that the same treatment is a trade-off or a null elsewhere.
4. **BC/IC penalties remain excluded.** Their R13.5.3 gradients were orders of
   magnitude weaker than the interchange gradient and are not part of this
   comparison.

This is a defensible publication result even without a universally winning
objective: it establishes the separability of physical and counterfactual
fidelity and the family dependence of PDE reweighting.

## 6. Limitations and threats to validity

- Five checkpoints per family, one architecture per family, one intervention
  layer, one coefficient (`λ=0.01`).
- Three alignment inits are nested; no independent-seed claim beyond the five
  PINN checkpoints.
- The Poisson field failure is driven by one checkpoint (123); with `N=5` the
  bootstrap interval is wide.
- Burgers passes the pre-registered `δ_u=0.003` field margin but would fail a
  stricter 0.0015 margin (CI upper +0.00186); see `docs/r14_5_robustness.md`.
- The Allen-Cahn null is at one weight; a larger coefficient could change it,
  but that would be a new pre-registered experiment.
- All families report fixed-budget sensitivity; the primary remains the
  validation-selected result.

## 7. Recommended next phase

- **R14.5 robustness:** field-margin sensitivity, correlation of the effect
  with the source PINN's baseline residual, fixed-budget Burgers replication,
  and at least one additional checkpoint per family (`N=6`) to allow a
  conventional sign-test threshold.
- **R14.6 matched objectives:** only after R14.5; derivative-aware DAS and
  conditional MMD require coupled-source re-evaluation before ranking.
- **R14.7 architecture/layer replication** as a separate, predeclared study.
- **R15 publication:** frame the contribution as a fidelity study, not a
  universal method win.
