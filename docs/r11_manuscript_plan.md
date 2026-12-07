# R11 manuscript plan — focused IEEE TNNLS submission

**Current draft:** `paper/r11_focused/main.pdf` (4 pages, IEEEtran, compiles).
It reports the confirmatory matrix, reconstruction diagnostic, Allen-Cahn
null extension, ablations, rowspace audit and clean-room reproduction. It is
a focused draft, not the final 10-page submission.

This plan narrows the repository's 19-stage campaign to the one scientific
question that the R11 experiment can answer. It is a writing and submission
plan, not a results claim. Every number in the eventual manuscript must come
from a committed artifact in `runs/`.

## 1. The single thesis

Reconstruction quality is not causal evidence. A physical variable can be
linearly decodable, sparse, or high-variance without being implemented in a
causally interchangeable subspace. In parameter-conditioned PINNs, an
intervention-trained alignment can recover such a subspace when PCA and SAE
cannot — and if it cannot, the negative result is about the tested
abstraction, not about all possible physical representations.

## 2. Claim hierarchy

**Primary claim.** Reconstruction-trained representations (PCA, SAE) do not
reliably recover the causal subspace that supports a physical parameter in a
PINN, even when they reconstruct the activations well.

**Secondary claim.** Intervention-trained DAS recovers a causally
interchangeable subspace when the physical variable is actually identifiable
from the network input; the advantage is cell-dependent and must be reported
with matched controls.

**Methodological contribution.** A continuous-physics adaptation of DAS with
counterfactual field and PDE-residual endpoints, disjoint parameter-instance
splits, and a no-swap negative control.

**Practical contribution.** A reproducible protocol for deciding whether a
scientific neural network encodes a physical variable causally, rather than
merely correlatively.

Avoid: "PINNs do not encode physical mechanisms." The evidence is limited to
the tested PDEs, parameter ranges, architectures, layers, subspace dimensions
and intervention family.

## 3. Narrative arc

1. PINNs are used across scientific computing, but their internal
   representations are poorly understood.
2. SAE work has identified physically aligned features. Alignment,
   reconstruction and spatial concentration do not establish causal use.
3. The repository's matched-deletion and direction-reversal batteries show
   that unsupervised SAE/PCA features fail direction-specific causal criteria.
4. That null has an estimator confound: failure of an unsupervised basis does
   not prove the absence of a distributed causal subspace.
5. R11 closes the confound with an intervention-trained alignment and a
   parameter-conditioned family that makes the counterfactual well posed.
6. Report the cell pattern honestly: where DAS wins, where it does not, and
   what the pattern implies for scientific interpretability.

## 4. Figures

| Figure | Content | Source |
|---|---|---|
| 1 | Framework: PINN -> frozen activation -> PCA/SAE/probe/random/DAS -> interchange -> field + PDE residual | schematic |
| 2 | Representation geometry: covariance spectrum / participation ratio across tanh and Fourier PINNs | frozen Stage 10/18/R5/R9 artifacts |
| 3 | DAS intervention schematic: base, source, aligned subspace, intervened field | schematic + one R11 example |
| 4 | Main comparison: counterfactual field error by method and PDE/architecture cell | `runs/r11_causal_alignment/pinn/*/report.json` |
| 5 | Physics validation: reference counterfactual, intervened field, error map, residual map | one R11 run |
| 6 | Robustness: k sweep, alignment-initialisation stability, matched random controls, no-swap control | R11 artifacts |

Do not add figures for the controller, monitoring, or unrelated PDEs.

## 5. Tables

1. PDE families, architectures, parameter ranges, seeds, split sizes.
2. Methods and matched-control configuration.
3. Primary cell results with paired effect sizes, bootstrap CIs and
   Holm-adjusted p-values.
4. Physics-consistency endpoints (PDE residual, boundary/IC error).
5. Ablations: k, layer, alignment initialisation.
6. Relation to PhysSAE and to the frozen Stage 5/8/9 nulls.

## 6. Section budget (IEEE two-column, 10-page target)

| Section | Pages | Content |
|---|---|---|
| Title, abstract, index terms | 0.4 | problem, gap, design, findings, limits; max 5 keywords |
| I. Introduction | 1.1 | motivation, causal vs correlational evidence, contributions |
| II. Related work | 1.2 | PINNs, SAEs/PhysSAE, causal abstraction, DAS, interpretability illusions |
| III. Problem formulation | 1.2 | high-level causal models, counterfactuals, residual operator |
| IV. Methods | 1.6 | parametric PINN, PCA/SAE/probe/random, DAS, CL loss, controls |
| V. Experimental protocol | 1.0 | PDEs, splits, seeds, endpoints, preregistration, statistics |
| VI. Results | 2.0 | main comparison, physics validation, robustness, cell pattern |
| VII. Discussion and limitations | 1.0 | what the pattern means, scope, falsifiability |
| VIII. Conclusion | 0.3 | precise contribution |
| References | 0.2 | only cited work |

If the final evidence needs more than 15 pages including references and
appendices, move extended derivations and per-seed diagnostics to
supplementary material. IEEE TNNLS regular papers have a 10-page standard
limit and a hard ceiling of 15 pages; over-length pages incur a fee. Verify
the current fee and the anonymisation policy on the live IEEE CIS /
TNNLS Information for Authors page and the submission portal at submission
time; third-party summaries conflict on single- vs double-anonymous review.

## 7. What to cut from the main paper

- Adaptive controller and closed-loop rescue (Stages 6, 7, 12, 17).
- Early-warning monitor provenance (Stage 19), except as a one-sentence
  example of a secondary engineering track.
- NTK/SAE bridge (Stage 15) beyond a limitations sentence.
- PDE families that do not enter the R11 causal matrix.
- Extra SAE architectures added only to increase the run count.

The paper should be judged by the strength of the R11 evidence, not by the
size of the repository.

## 8. Evidence discipline

- Every manuscript number maps to `publication/claim_to_artifact.csv`.
- Frozen v4.3 numbers and R11 numbers are labeled by campaign; R11 does not
  silently replace Stage 5/8/R7 artifacts.
- Report all seeds and all preregistered cells.
- Negative and null R11 cells appear in the main table, not only in the
  supplement.
- The no-swap control is reported next to DAS; a DAS win without a failing
  negative control is not interpreted.

## 9. Submission checklist

- [ ] Synthetic gate PASS artifact committed.
- [ ] Confirmatory matrix complete for every registered cell.
- [ ] Aggregate artifact committed.
- [ ] Paired CIs and Holm-adjusted p-values regenerated from JSON.
- [ ] Figures generated from artifacts, not hand-edited.
- [ ] IEEEtran two-column composite PDF, fonts embedded, pages numbered.
- [ ] Keywords <= 5.
- [ ] ORCID and AI-use disclosure checked against current IEEE policy.
- [ ] Anonymisation policy checked live; anonymised code archive if required.
- [ ] Code, configs, checkpoints and raw JSON released with checksums.
- [ ] Cover letter states the estimator-confound contribution and the
      cell-dependent result.
