# R15.3 independent review audit

**Manuscript:** `paper/r15_fidelity/main.tex` (working draft).
**Review mode:** three structured passes over the committed evidence and
manuscript. This is a self-audit, not an external peer review.

## Review A — PINN and numerical methods

| # | Concern | Severity | Evidence / resolution | Status |
| --- | --- | --- | --- | --- |
| A1 | Reference-solver accuracy is not tabulated in the paper | Medium | R12 resolution sweep now tabulated: coarse--medium 8.1\% (Burgers) and 2.2\% (Allen--Cahn); medium--fine 0.21\% and 0.07\%; Poisson uses its closed form. See `tables/solver_validation.tex` | Resolved |
| A2 | PDE residual is evaluated on 96 locked test points, not the full domain | Medium | Methods now state that the endpoint is evaluated on the 96 locked test coordinates and is a sample-based estimator, not a continuum norm; coordinates are fixed and hashed | Resolved |
| A3 | Poisson per-example relative residual is ill-conditioned | Low | Global relative $L_2$ is the primary physical endpoint; per-example is secondary | Resolved |
| A4 | Field scale depends on training parameters | Low | Scale is estimated from direct-source training fields only; effective raw coefficient is logged per checkpoint | Resolved |
| A5 | Allen-Cahn/Poisson boundary and initial conditions | Low | Operators and IC/BC are defined from the frozen PDE classes; canonical evaluator used | Resolved |
| A6 | Coordinate-draw device dependence | High (fixed) | CPU/CUDA RNG mismatch invalidated one pass; device-independent CPU draw adopted and all runs regenerated | Resolved |
| A7 | Frozen PINN weights | High | Hash unchanged; optimizer groups contain only alignment parameters; verified per run | Resolved |

## Review B — causal and mechanistic interpretability

| # | Concern | Severity | Evidence / resolution | Status |
| --- | --- | --- | --- | --- |
| B1 | Source/target semantics can be ambiguous | High | Base=target, source=donor is defined explicitly; counterfactual target is the direct source field | Resolved |
| B2 | No-swap/full-donor controls are not repeated for every R14 run | Medium | R12 identity/damage controls are tabulated for all three families; full-donor vs direct and no-swap vs target are both 0.0000. R15.5.0 later evaluated all 108 primary aligners (108/108 pass), but the manuscript control table remains deliberately R12-scoped seed-7 evidence. | Mitigated |
| B3 | DAS subspace size is fixed at $k=1$ | Medium | Stated limitation; no claim about larger subspaces | Open (limitation) |
| B4 | Historical MMD used a detached source path | High | Explicitly labelled exploratory; no head-to-head ranking claimed | Resolved |
| B5 | Distribution metrics could be interpreted as causal | Medium | Reported as secondary; natural-to-natural calibration and excess distance used | Mitigated |
| B6 | Novelty relative to DAS and PhysSAE | High | Related work states DAS is established and PhysSAE is prior work; contribution is the fidelity evaluation | Resolved |
| B7 | Baseline-residual association could be over-read | Medium | Reported as exploratory, $N=6$, observational; no causal claim | Resolved |

## Review C — statistics and experimental design

| # | Concern | Severity | Evidence / resolution | Status |
| --- | --- | --- | --- | --- |
| C1 | Alignment initializations treated as replicates | High | Checkpoint is the inferential unit; inits are averaged within checkpoint | Resolved |
| C2 | Multiple family-specific tests | High | Families pre-registered separately and not pooled; sign tests descriptive; no three-discovery claim | Resolved |
| C3 | Field non-inferiority margin chosen post hoc | High | Margin fixed in R14 protocol before test results (0.003; guard 0.006); sensitivity 0.0015/0.006 reported | Resolved |
| C4 | Sign test $p=0.03125$ over-interpreted | Medium | Reported as descriptive; H1/H2 effect/margin rules decide success | Resolved |
| C5 | Poisson seed 123 drives the field tail | Medium | Retained in primary; leave-one-out sensitivity reported | Resolved |
| C6 | Burgers fixed-budget uses N=5, not N=6 | Low | Stated explicitly; N=6 selected analysis is primary | Resolved |
| C7 | Architecture cohort N=3 | Medium | Bounded claim only; no architecture-independence claim | Resolved |
| C8 | Bootstrap CI with N=6 is wide | Medium | CIs reported; no definitive power claim; power update included | Mitigated |
| C9 | Layer magnitudes vary by an order of magnitude | Medium | Reported; no layer selected post hoc | Resolved |

## Residual risks for the camera-ready

1. ~~Repeat the no-swap/full-donor controls for every R14 checkpoint; the
   current table is the R12 validation cohort.~~ **Resolved (R15.5.0):** all
   108 primary aligners passed no-swap, full-donor and DAS-mediated no-swap
   controls; the manuscript validation paragraph reports this tier.
2. ~~Consider a larger checkpoint cohort for the Poisson field interval.~~
   **Resolved (R15.5.1): no expansion.** See
   `docs/r15_5_1_poisson_power.md`.
3. Confirm IEEE template redistribution terms before a public release
   announcement.
4. Expand the related-work comparison with the final PhysSAE reference and any
   PINN evaluation benchmark cited in the introduction.

## Camera-ready additions (R15.4)

- `tables/solver_validation.tex`: reference-solver resolution check from
  `runs/r12_fidelity/metrics/solver_validation.json`.
- `tables/controls.tex`: full-donor, no-swap, random and shuffled controls
  from `runs/r12_fidelity/reports/*_seed7.json`.
- Methods: sampled-residual wording for the 96 locked test coordinates.
- `publication/dependency_licences.md` and
  `publication/dependency_versions.csv`: dependency and licence provenance.
- Manuscript recompiled at 9 pages with no overfull boxes.

## Verdict

The manuscript's main claims are supported by the committed evidence at the
stated scope. No critical (blocking) inconsistency was found in the audited
numbers. The open items are limitations and camera-ready improvements, not
changes to the central conclusions.
