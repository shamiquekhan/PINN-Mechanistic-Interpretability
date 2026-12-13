# R15.6 field-endpoint amendment (post hoc)

**Status:** post hoc amendment to the R14 field-fidelity endpoint, recorded
before any R15 revision table is regenerated. It is **not** a preregistered
endpoint and must not be described as one.

**Date:** 2026-12-13

**Scope:** R15 manuscript; all primary field-fidelity comparisons and the
derivative-aware field comparison.

**Frozen inputs (unchanged):** `runs/r14_replication/` and
`runs/r14_replication/r14_6_derivative/`; seeds 7, 11, 22, 33, 42, 123;
three nested alignment initializations per checkpoint; treatment arms
`standard_raw`, `pde_norm`, `pde_off`; Burgers derivative cohort.

---

## 1. What the original protocol says

`docs/r14_protocol.md` (introduced in `0b75253`, before the R14.2 results)
states the H2 hypothesis as:

> **H2 — counterfactual fidelity (primary, non-inferiority).**
> The PDE reduction in H1 does not degrade direct-source field-counterfactual
> error beyond the pre-specified margin `δ_u`.

The same protocol's endpoint table defines:

> Field counterfactual error | `E` | lower better | co-primary
> (non-inferiority)

and, in the endpoint definitions, sets `E = field_error_vs_reference`.

`docs/r14_5_protocol.md` (introduced in `200a3c5`, the same commit as the
R14.5 results) says the addendum does not change "the treatment, coefficient,
metric definitions, field margin or decision rules."

`docs/r14_6_protocol.md` (introduced in `64ded03`, the same commit as the
R14.6 results) defines D2 with the same field margin.

The protocol is therefore internally inconsistent: the hypothesis prose names
the **direct-source** field-counterfactual error, while the operational
endpoint is the **numerical-reference** error.

## 2. What the implementation actually computes

`experiments/r13_physics_das.py::_eval` returns two different field metrics
for the same counterfactual:

| Quantity | Code | Target | Question answered |
| --- | --- | --- | --- |
| Direct-source agreement | `agreement_with_direct` | `direct = model(source parameters)` | Did the intervention recover the source computation? |
| Numerical-reference error | `field_error_vs_reference` | `y_cf = reference/solver field` | How accurate is the counterfactual against the physical solution? |

Both use `scaled_field_error(pred, target, RMS(target))`, so they differ in
the target and in the normalization scale.

The R14 analysis scripts, the H2 rule, the manuscript tables and the abstract
use `field_error_vs_reference`. The manuscript's Eq. 6 and Table II define
field fidelity as agreement with the direct source. Table II additionally
lists "Agreement" as a separate row with the same definition as "Field", so
the table currently duplicates the field row while the results column reports
a third quantity.

## 3. Decision

**Primary field endpoint (amended): direct-source agreement.**

For checkpoint `j` and alignment initialization `k`, with
`A = agreement_with_direct`:

```
ΔA_{j,k} = A_{j,k}^{PDE} − A_{j,k}^{Standard}      (positive = worse agreement)
Ā_j      = (1/3) Σ_k ΔA_{j,k}
```

The amended H2 rule is unchanged in form and margins:

- median over the six checkpoints `Ā_j ≤ +0.003`;
- 90% bootstrap CI upper bound `≤ +0.006`;
- strict sensitivity at `0.0015` applies the same bound to the median and the
  CI upper;
- the relative sensitivity uses the paired relative change
  `(A^{PDE} − A^{Standard}) / A^{Standard}`.

**Secondary endpoint: numerical-reference error.** The original
`field_error_vs_reference` analysis is retained unchanged and reported next
to the amended analysis. It is an accuracy diagnostic, not the field-fidelity
endpoint.

**D2 (derivative-aware):** recomputed on direct-source agreement. D1 and D3
are unchanged. D2 is reported both ways.

## 4. Why this is the right estimand

The R15 question is whether a distributed intervention transfers the
parameter-dependent computation of the source network. The direct source
output is the target computation. Reference error mixes two things:

1. the effect of the intervention; and
2. the accuracy of the underlying PINN against the numerical reference.

A counterfactual can become more faithful to the source computation while
moving away from the reference, or vice versa. That distinction is the
paper's subject. Using reference error as the field-fidelity endpoint would
make the field dimension measure solver accuracy rather than intervention
fidelity.

This is a **post hoc** correction. It is recorded here, with the original
analysis preserved, rather than presented as the original preregistration.

## 5. Margin transfer

The absolute margins were calibrated on the reference-error scale. The
baseline scales are close for Burgers and Poisson but not for Allen–Cahn:

| Family | Standard reference error, median (range), n=18 | Standard agreement error, median (range), n=18 | `0.003` as % of agreement median | `0.006` as % |
| --- | --- | --- | --- | --- |
| Burgers | 0.0834 (0.0440–0.0893) | 0.0633 (0.0353–0.0876) | 4.7% | 9.5% |
| Poisson | 0.0649 (0.0461–0.0946) | 0.0629 (0.0437–0.1028) | 4.8% | 9.5% |
| Allen–Cahn | 0.0551 (0.0342–0.0603) | 0.0155 (0.0079–0.0199) | 19.4% | 38.7% |

The absolute `0.003/0.006` rule is therefore comparable for Burgers and
Poisson, but loose for Allen–Cahn on the agreement scale. The revision will
report:

- the original absolute rule (`0.003/0.006`) for continuity;
- the strict `0.0015` sensitivity;
- a paired relative rule: median relative change `≤ +5%` and 90% CI upper
  `≤ +5%`, with sensitivity at 2.5% and 7.5%;
- a 2× CI-guard analogue: median `≤ +5%`, CI upper `≤ +10%`.

A verdict is reported only after all of these are visible. If the absolute
and relative rules disagree, the disagreement is reported rather than
resolved by choosing the more favorable rule.

## 6. Aggregation and inference (unchanged)

- Inferential unit: the independently trained PINN checkpoint.
- Three nested alignment initializations are averaged within a checkpoint
  before inference.
- Median over six checkpoints; 90% percentile bootstrap with 10,000
  resamples over checkpoints; seed recorded.
- Exact two-sided sign test reported descriptively.
- N=5 and N=6 results are both reported. The N=6 extension was added in
  R14.5; the R14.5 protocol states that it was intended to cross the
  conventional sign-test threshold. The N=5 result was 5/5, `p=0.0625`;
  the N=6 result is 6/6, `p=0.03125`.
- Families are not pooled.

## 7. What is preserved

- Frozen checkpoints, aligners, coordinates, seeds, cohort and treatment.
- `runs/` and `data/` are not modified.
- The original reference-error H2 analysis and table are retained in the
  paper or supplement, unchanged.
- The PDE endpoint, derivative endpoint, distributional endpoint and all
  decision rules other than the field target are unchanged.
- No new training is performed for the amended H2; the endpoint is already
  logged in every R14 JSON.

## 8. What changes

- H2 verdicts for Burgers, Poisson and Allen–Cahn.
- D2 for the derivative-aware comparison.
- The abstract, results, discussion and conclusion where they describe a
  "field trade-off" or a "field failure."
- Table II and the field columns of the results tables.

The revised thesis is:

> Fidelity to the source computation, accuracy against the numerical
> reference, derivative fidelity and physical consistency can move
> separately. A single field or residual number cannot stand for a faithful
> causal intervention.

The old thesis, "improving physical consistency damages counterfactual
fidelity," is not supported once field fidelity is measured against the
direct source. The reference-error results become supporting evidence for
the separability claim, not the headline conflict.

## 9. Circularity disclosure

The derivative-aware objective includes a direct field-matching term
(`DERIV_WEIGHTS["u"] = 1.0`). Improved direct-source agreement under that
objective is therefore partly by construction. It is not independent
evidence that derivative matching has no field cost. The revision states
this explicitly and interprets D2 accordingly.

## 10. Analysis record

- New analysis code and outputs: `analysis/r15_revision/`.
- Output manifest: `analysis/r15_revision/manifest.csv` (SHA-256).
- Original analysis receipt: `runs/r14_replication/*/analysis*/summary.json`
  and `runs/r14_replication/r14_6_derivative/burgers/analysis/summary.json`.
- This file is the amendment record. The original protocol files are not
  edited.

**Stop condition:** no push, PR, merge or submission until the amended
analysis and the manuscript diff have been reviewed.
