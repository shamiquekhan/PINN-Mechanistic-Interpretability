# R11 preregistration — causal physical subspaces in parameter-conditioned PINNs

**Status:** registered before the confirmatory matrix; engineering pilots are
recorded separately and are not used for the confirmatory verdict.
**Date:** 2026-12-07
**Base commit:** `8717efe` (frozen v4.3.2 campaign)
**R11 registration code:** `d865d43` (first complete pipeline)
**Confirmatory code:** `978a650`
**Final audit code:** `1b1bd2c`
**Experiment code:** `causal_alignment/`, `experiments/r11_das_synthetic.py`,
`experiments/r11_das_pinn.py`
**Name note:** the roadmap that motivated this study called it "R8". That
identifier is already occupied by the hierarchical statistical analysis in
`docs/preregistration.md` §R8; R9 and R10 are also occupied. This study is
therefore registered as **R11**, and its decision codes are `R11a`/`R11b`/
`R11c`.

---

## 1. Question

The frozen causal batteries (Stages 5, 8, 9, R2, R6, R16) test *unsupervised*
reconstruction bases: PCA components and SAE decoder directions. Their null
results establish that those bases do not satisfy the registered
direction-specific causal criteria. They do not establish whether the PINN
lacks a causal physical representation altogether, because a representation
can live in a rotated subspace that neither PCA nor an SAE recovers.

R11 asks the constructive question:

> Do parameter-conditioned PINNs contain a causally interchangeable subspace
> for a physical parameter, and does an intervention-trained alignment (DAS)
> recover it when reconstruction-trained PCA/SAE bases do not?

## 2. Hypotheses

- **H11.1 (estimator limitation).** On held-out parameter instances, DAS
  reduces counterfactual field error relative to a matched-dimension random
  orthogonal basis and relative to PCA/SAE bases trained on the same frozen
  activations.
- **H11.2 (physics consistency).** The DAS-intervened field has a lower
  governing-equation residual under the *counterfactual* operator than the
  matched random control, and does not achieve its field advantage by leaving
  the natural activation manifold.
- **H11.3 (specificity).** The advantage disappears when the intervention is
  trained without a real source interchange (no-swap control), and the
  learned subspace is stable across independent alignment initialisations.

All three can fail. A failure of H11.1/H11.2 is a scientifically useful
result: it removes the estimator confound from the negative thesis.

## 3. High-level causal models

The full definitions, including the counterfactual operator, are in
`docs/r11_causal_model.md`.

### 3.1 Poisson forcing amplitude

$$
-u_{xx} = a\pi^2\sin(\pi x),\qquad u(\pm1)=0,\qquad u(x;a)=a\sin(\pi x).
$$

The high-level variable is the forcing amplitude \(a\in[0.5,1.5]\). A valid
counterfactual holds \((x)\) fixed and changes \(a\). The counterfactual
operator is \(-u_{xx}=a_s\pi^2\sin(\pi x)\).

### 3.2 Burgers viscosity

$$
u_t + uu_x = \nu u_{xx},\qquad u(0,x)=-\sin(\pi x),\qquad u(t,\pm1)=0,
$$

with \(\nu\in[0.01,0.05]\). The high-level variable is the viscosity. A valid
counterfactual holds \((t,x)\) fixed and changes \(\nu\). The counterfactual
operator is the Burgers operator with \(\nu_s\), not the base viscosity.

Reference fields are computed by an independent Chebyshev collocation solver
that enforces the same zero-Dirichlet data as the PINN (IMEX Crank–Nicolson:
implicit diffusion, explicit advection). The older periodic spectral solver
is not used for R11 because the reference and the network would solve
different boundary-value problems.

## 4. Substrate and splits

- **Architectures:** conventional \(\tanh\) MLP and coordinate-only Fourier
  feature MLP, both width 64, depth 3, Adam, matched training budget.
- **Parameter conditioning:** the last model input is the normalised physical
  parameter. A checkpoint trained on one fixed PDE instance is not eligible;
  it cannot support a counterfactual it never saw.
- **Split unit:** physical parameter instance, never a spatial point.
  Train/validation/test parameter values are disjoint and interleaved so each
  split covers the range.
- **Counterfactual pairs:** same coordinates, base parameter \(p_b\), source
  parameter \(p_s\). The target is the independent reference field under
  \(p_s\). Test pairs enumerate all ordered pairs of held-out test parameters.
- **Layer:** the post-activation state at `layers.1` (index 1), plus a
  preregistered secondary check at an earlier layer where compute permits.
  The penultimate layer is not the only site because it acts linearly through
  the readout.

## 5. Methods and matched controls

All methods use the same frozen network, layer, source-target pairs, test
examples, activation centring, and a full orthogonal rotation interchange
operator. They differ only in how the leading \(k\) directions are obtained.

| Method | Leading subspace | Training signal |
|---|---|---|
| DAS | learned orthogonal rotation | counterfactual field + PDE residual + CL |
| PCA | top-k principal components | reconstruction variance only |
| SAE | top-k decoder directions ranked by training-split correlation with the parameter | reconstruction + sparsity only |
| Probe | ridge direction for the parameter | supervised prediction, not causal |
| Random | random orthonormal basis (three independent seeds) | none |
| DAS no-swap | DAS objective with source replaced by base | negative control, median of three initialisations |
| DAS shuffled | DAS with shuffled targets | secondary negative control |

The SAE feature ranking uses only training-split activations and parameters.
The test set is never used to select layer, \(k\), intervention strength,
initialisation, stopping epoch or PDE.

## 6. Endpoints

Primary:

1. Held-out counterfactual field error, normalised by the RMS of the held-out
   reference field:
   \[
   E_{cf}=\frac{1}{N}\sum_i\frac{\lVert \hat u_{cf}^{(i)}-u_{cf}^{(i)}\rVert_2}{\mathrm{RMS}(u_{cf})}.
   \]
2. Paired advantage over the matched random basis:
   \[
   A = E_{random}-E_{method}.
   \]

Secondary:

3. Normalised PDE residual under the counterfactual operator,
   \(\lVert\mathcal F_{cf}[\hat u_{cf}]\rVert/\lVert\hat u_{cf}\rVert\).
4. Boundary/initial-condition residual of the intervened field.
5. Subspace stability across alignment seeds (projection-matrix distance).
6. Pointwise relative error (diagnostic; ill-conditioned near field zeros).
7. SAE/PCA reconstruction error (descriptive only; not the primary endpoint).

## 7. Statistical analysis

- Unit of replication: parameter instance / checkpoint, not grid point.
- For each run, aggregate per-example errors within each counterfactual pair,
  then form paired differences across pairs.
- Report paired bootstrap confidence intervals and the two-sided sign-flip
  randomisation p-value (the calibrated test from the 2026-10-25 statistical
  audit, not the conservative max-control sign test).
- Confirmatory matrix: Poisson and Burgers, \(\tanh\) and Fourier, at least
  three PINN seeds per cell where compute permits. All seeds and all
  preregistered conditions appear in the results ledger; no winner selection.
- Multiple comparisons: Holm–Bonferroni across the four primary paired
  comparisons (random, PCA, SAE, probe) within each PDE/architecture cell;
  report both raw and adjusted p-values.

## 8. Decision rules

- **R11a — causal subspace recovered.** For a PDE/architecture cell, the
  paired DAS-vs-random advantage is positive, its sign-flip p-value survives
  Holm correction, and the median learned subspace is stable across
  initialisations (projection distance below 0.25). Interpretation: a
  causal physical subspace exists in the tested PINN and is missed by
  reconstruction-trained bases.
- **R11b — no advantage detected.** DAS does not beat the matched random
  control at the registered bar. Interpretation: the estimator confound is
  reduced, not that PINNs have no physical representations of any kind.
- **R11c — inconclusive.** Non-finite or underpowered comparison, or the
  positive control fails. No scientific claim.

A **cell** is one PDE family and architecture. The overall verdict is the
pattern across cells, not the best cell.

## 8a. Power and cell aggregation

The confirmatory matrix is pilot-scale: three PINN seeds per PDE/architecture
cell, twelve counterfactual test pairs per seed. Cell inference pools pairs
across seeds and reports seed-level mean advantages separately. A full-power
replication (more seeds and parameter instances) is a registered extension,
not a precondition for reading the cell pattern. The overall pooled number
is descriptive; the scientific unit is the cell.

## 9. Mandatory gates

1. **Synthetic planted-subspace gate.** DAS must recover a known orthogonal
   causal direction (cosine \(\ge 0.9\)), beat random/PCA/SAE by at least
   2× on counterfactual error, and fail under a no-swap control. If this
   gate fails, no PINN result is interpreted.
2. **Orthogonality gate.** \(\lVert Q^\top Q-I\rVert_F<10^{-4}\) at
   evaluation.
3. **Leakage gate.** Train/validation/test parameter values are disjoint;
   the test set is not touched during alignment training or model selection.
4. **Autograd gate.** The intervened field remains finite and its PDE
   residual is differentiable at zero intervention.

## 10. Scope and limitations registered in advance

- Only \(k=1\) is confirmatory in this campaign; \(k\in\{2,4,8\}\) is an
  exploratory sweep.
- The result is architecture-, layer-, PDE- and parameter-range-specific.
  A null does not establish the absence of all physical abstractions.
- The Burgers family is low-dimensional in parameter space; a linear
  subspace may be sufficient for viscosity even if the full physical
  mechanism is not linearly organised.
- A successful linear probe is a diagnostic, not causal evidence.
- A successful DAS is evidence for the tested causal abstraction, not proof
  that the network implements the physicist's mechanism in general.

## 11. Deviations log

Deviations are recorded here before the confirmatory analysis, with the
reason and the affected runs.

| Date | Deviation | Reason | Affected runs |
|---|---|---|---|
| 2026-12-07 | Engineering pilots used fewer PINN/DAS steps and one seed | pipeline bring-up only; not confirmatory | `poisson_tanh_seed7` pilot, `burgers_tanh_seed7` pilot (overwritten by confirmatory runs where applicable) |
| 2026-12-07 | Switched Burgers reference from periodic spectral to Chebyshev Dirichlet | reference and PINN must solve the same boundary-value problem | all Burgers runs after the switch |
| 2026-12-07 | Added Allen-Cahn as a post-confirmatory third family | test whether the Poisson result generalises; the tanh arm did not fit the family in pilot, so Fourier only | `allen_cahn_fourier_seed*` |
| 2026-12-07 | Ran exploratory k and layer sweeps on Poisson tanh seed 7 | bound the causal subspace and check layer dependence; one seed, not confirmatory | `*_k2`, `*_k4`, `*_k8`, `*_layer0`, `*_layer2` |
| 2026-12-07 | Ran representative rowspace audits on two tagged cells | address the linear-readout illusion critique; nonlinear local diagnostic | `*_audit` |
| 2026-12-07 | Added a two-seed post-confirmatory replication | robustness check; confirmatory 12-run verdict is unchanged | `*_repl` |

A rowspace/nullspace audit against a linear readout is registered as future
work. The R11 downstream map is a nonlinear MLP, so the linear-readout
illusion critique does not apply directly, but it is not ruled out.
