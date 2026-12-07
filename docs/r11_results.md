# R11 results — causal physical subspaces in parameter-conditioned PINNs

> **Post-R12 fidelity note (2026-12-07).** R12 compares DAS with the natural
> source-parameter forward pass and audits activation distribution. The
> field-level result is close to direct input, but the DAS field has a much
> larger PDE residual (Poisson 3.864 vs 0.042; Burgers 0.889 vs 0.244) and the
> activation moves off the natural manifold. The defensible R11 claim is a
> field-level parameter counterfactual, not a fully faithful physical
> mechanism. See `docs/r12_results.md`.


**Status:** confirmatory matrix complete (12 runs: 2 PDEs x 2 architectures x
3 PINN seeds).
**Registration:** `docs/r11_preregistration.md` (registered 2026-12-07,
before the confirmatory matrix).
**Artifacts:** `runs/r11_causal_alignment/`; machine-generated summary
`runs/r11_causal_alignment/RESULTS.md`; cell table
`runs/r11_causal_alignment/cell_table.json`.
**Grounding check:** `python scripts/check_r11_grounded.py` (12/12 reports).

## 1. Synthetic gate (must pass before PINN interpretation)

The planted-causal-variable benchmark recovered the known orthogonal
direction at cosine 0.9999 and reduced counterfactual error by about 37x
relative to random/PCA/SAE bases. The no-swap control failed, and the
reconstruction-control gate passed. The shuffled-target control did **not**
fail: in a strongly linearly encoded synthetic world, permuting targets
still leaves the parameter direction learnable. The operative negative
control is therefore no-swap, not shuffled-target; this is recorded in the
preregistration and the gate.

Artifact: `runs/r11_causal_alignment/synthetic_gate.json`.

## 2. Confirmatory cell table

Values are held-out counterfactual field error (lower is better), averaged
over three PINN seeds. `p(Holm)` is the cell-level DAS-vs-random paired
sign-flip p-value after Holm correction across the four controls; it does not
by itself establish specificity (see the per-seed verdicts).

| Cell | Seeds | DAS | PCA | SAE | Probe | Random | DAS-random | p(Holm) | Per-seed verdicts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poisson_tanh | 3 | 0.065 | 0.319 | 0.526 | 0.239 | 0.333 | 0.268 | 0.001 | R11a = 3 |
| poisson_fourier | 3 | 0.104 | 0.299 | 0.332 | 0.229 | 0.304 | 0.201 | 0.001 | R11a = 3 |
| burgers_tanh | 3 | 0.131 | 0.156 | 0.231 | 0.172 | 0.154 | 0.023 | 0.001 | R11b = 3 |
| burgers_fourier | 3 | 0.066 | 0.087 | 0.113 | 0.098 | 0.083 | 0.018 | 0.001 | R11a = 1, R11b = 2 |

## 3. What the cells show

### Poisson (forcing amplitude)

Both architectures show a large, stable, specific DAS advantage:

- DAS is 2.9x to 5.1x better than the matched random basis.
- DAS beats PCA, SAE and the supervised linear probe on every seed.
- Cross-initialisation subspace distances are 0.01 to 0.06, far below the
  preregistered 0.25 stability bar.
- The no-swap control is much worse (0.28 to 0.33 vs 0.06 to 0.15), so the
  learned alignment is doing real work beyond its near-identity
  initialisation.

This is the constructive result the study was designed to test: a physical
parameter can be recovered by an intervention-trained subspace when
reconstruction-trained bases fail.

### Burgers (viscosity)

The reconstruction comparison is favourable but the specificity comparison
is not consistently established:

- DAS beats PCA, SAE and the probe on the cell averages, and beats the
  random basis on average.
- The no-swap control is close to DAS in most seeds (for example, 0.156 vs
  0.151 in `burgers_tanh_seed123`), so the advantage over random is not
  demonstrably due to the source-specific alignment.
- One `burgers_tanh` seed has cross-initialisation subspace distances near
  1.0, i.e. the alignment is not identifiable across restarts.
- The strict per-seed conjunction therefore records R11b in 5 of 6 Burgers
  runs and R11a in one (`burgers_fourier_seed7`).

This is the honest boundary of the result. The Burgers family is nonlinear
and only one-dimensional in parameter space; a single hidden coordinate or a
near-identity direction can already carry a useful amount of viscosity
information. The experiment does not establish a stable, specific
distributed subspace for viscosity at this scale.

## 4. Physics consistency

PDE residual under the counterfactual operator (lower is better):

| Cell | DAS | PCA | SAE | Probe | Random |
| --- | --- | --- | --- | --- | --- |
| poisson_tanh | 5.095 | 7.776 | 6.906 | 4.008 | 6.682 |
| poisson_fourier | 4.339 | 37.871 | 7.772 | 3.744 | 6.298 |
| burgers_tanh | 0.512 | 0.494 | 2.154 | 0.489 | 0.925 |
| burgers_fourier | 1.057 | 1.770 | 2.249 | 0.629 | 0.913 |

The field advantage does not always translate into a residual advantage.
In Poisson, DAS is better than random and SAE; the probe is slightly better
on residual. In Burgers, DAS is not the residual leader. The paper must
therefore report field and residual endpoints separately rather than
combining them into one score.

## 4a. Reconstruction and decodability do not imply causal interchange

Post-hoc diagnostics on the same training-split activation banks
(`runs/r11_causal_alignment/reconstruction_diagnostics.json`):

| Cell (range over seeds) | SAE reconstruction rel. | PCA(k=1) reconstruction rel. | Probe R^2 (in-sample) |
| --- | --- | --- | --- |
| poisson_tanh | 0.018 to 0.019 | 0.311 to 0.327 | 0.998 to 0.999 |
| poisson_fourier | 0.018 to 0.033 | 0.482 to 0.530 | 0.999 to 1.000 |
| burgers_tanh | 0.029 to 0.036 | 0.393 to 0.482 | 0.999 |
| burgers_fourier | 0.040 to 0.042 | 0.448 to 0.489 | 0.996 to 0.998 |

The SAE reconstructs the activation bank almost perfectly, and a linear probe
predicts the parameter almost perfectly, yet neither yields the DAS
counterfactual field. In Poisson, the probe direction gives 0.239 (tanh) and
0.229 (Fourier) field error versus DAS 0.065 and 0.104; the SAE gives 0.526
and 0.332. This dissociation is the paper's central empirical point:
high reconstruction quality and high linear decodability are not causal
evidence.

## 4b. Exploratory ablations (Poisson tanh seed 7)

These are exploratory, one-seed sweeps, not confirmatory.

| Setting | DAS field error | Random | Verdict | Stability |
| --- | --- | --- | --- | --- |
| k=1 (confirmatory) | 0.065 | 0.333 | R11a | 0.01 to 0.06 |
| k=2 | 0.047 | 0.312 | R11a | 0.139 |
| k=4 | 0.047 | 0.312 | R11b | 0.380 |
| k=8 | 0.048 | 0.299 | R11b | 0.282 |
| layer 0 | 0.047 | 0.324 | R11a | stable |
| layer 2 | 0.044 | 0.321 | R11a | stable |

The causal signal is not tied to a single layer, but larger subspaces are
less identifiable across initialisations. `k=1` and `k=2` remain stable;
`k=4` and `k=8` fail the preregistered stability bar.

## 4c. Post-confirmatory Allen-Cahn extension

A third family was added after the confirmatory matrix to test whether the
Poisson result generalises to a nonlinear reaction-diffusion equation:
$u_t=\epsilon^2u_{xx}+u-u^3$ on $[-1,1]^2$ with $u(0,x)=\sin(\pi x)$ and
zero Dirichlet data, parameter $\epsilon\in[0.03,0.08]$. The reference is a
Chebyshev Dirichlet IMEX solve. The Fourier PINN reaches validation error
4.6--8.2% across three seeds.

| Method (3 seeds) | Counterfactual field error |
| --- | --- |
| DAS | 0.052 |
| PCA | 0.055 |
| SAE | 0.070 |
| Probe | 0.061 |
| Random | 0.054 |
| No-swap DAS | 0.055 |

All three seeds record R11b: DAS is not meaningfully better than the matched
random basis or PCA, and the no-swap control is close. This is a useful null:
the Poisson positive result is not universal, and the reconstruction-trained
bases are not uniquely bad. The Allen-Cahn arm is post-confirmatory and does
not change the strict 12-run verdict.

## 4d. Rowspace / nullspace audit (representative)

Two tagged runs were audited: Poisson tanh seed 7 and Burgers Fourier seed 7.
The audit uses the mean output Jacobian (the linear-readout analogue) and the
stacked per-example Jacobian (the union of local sensitive directions).

| Run | Mean-Jacobian rowspace | Stacked rowspace | Error original | Error stacked-rowspace | Error nullspace |
| --- | --- | --- | --- | --- | --- |
| poisson_tanh_seed7 | 0.000002 | 0.869 | 0.057 | 0.068 | 0.057 |
| burgers_fourier_seed7 | 0.000062 | 0.758 | 0.048 | 0.051 | 0.048 |

The learned subspace is almost orthogonal to the *mean* output gradient, but
it lies mostly in the union of per-example local sensitive directions. The
counterfactual effect survives stacked-rowspace projection and is not
explained by the linear-readout nullspace. This is a diagnostic, not a proof:
the downstream map is nonlinear, and a mean-gradient audit alone would
misclassify a legitimate distributed direction as an illusion.

Artifact: `runs/r11_causal_alignment/rowspace_audit.json`.

## 4e. Clean-room reproduction

A detached git worktree was created from the committed source, its R11
artifacts were removed, and the synthetic gate plus the Poisson tanh seed 7
cell were rerun from scratch (`scripts/r11_cleanroom_repro.sh`). All five
method errors matched the confirmatory report exactly (relative difference
0.0) and the verdict remained R11a; the synthetic gate passed. Artifact:
`runs/r11_causal_alignment/cleanroom/check.json`.

This is a code-level clean room on the same pinned interpreter, not a
different operating system or CUDA stack. It verifies that the reported
Poisson result is reproducible from the committed source without relying on
pre-existing `runs/` state.

## 4f. Post-confirmatory replication (seeds 11 and 22)

Two new PINN seeds per cell were run through the identical protocol. The
confirmatory verdicts replicate exactly:

| Cell | Confirmatory DAS / random | Replication DAS / random | Replication verdicts |
| --- | --- | --- | --- |
| poisson_tanh | 0.065 / 0.333 | 0.075 / 0.312 | R11a = 2 |
| poisson_fourier | 0.104 / 0.304 | 0.091 / 0.301 | R11a = 2 |
| burgers_tanh | 0.131 / 0.154 | 0.129 / 0.149 | R11b = 2 |
| burgers_fourier | 0.066 / 0.083 | 0.080 / 0.097 | R11b = 2 |

The Poisson positive and Burgers negative-specificity pattern is therefore
not a seed accident. Artifact: `runs/r11_causal_alignment/replication_report.json`.

## 5. Overall verdict

The preregistered strict conjunction (DAS-vs-random survives Holm, subspace
stable, no-swap control fails) records **R11b overall**, with **7 R11a and
5 R11b per-run verdicts**. The overall label is conservative and should not
be read as "DAS failed everywhere":

- The Poisson cells are a clear positive result.
- The Burgers cells are a mixed/negative specificity result.
- The scientific unit is the cell, not the pooled average.

This pattern is exactly the kind of cell-dependent answer the preregistration
was designed to allow. It supports the methodological claim (reconstruction
is not causal evidence) more strongly than a universal constructive claim
(intervention-trained subspaces always recover the physical variable).

## 6. Limitations

- Pilot-scale: three PINN seeds per cell, twelve counterfactual pairs per
  seed. This is not a full-power replication.
- The confirmatory matrix has two PDE families; Allen-Cahn was added post-confirmatorily as a null extension.
- One confirmatory layer (`layers.1`) and `k = 1`; layer and `k` sweeps are
  exploratory scripts, not part of the confirmatory claim.
- The Poisson family is linear in the parameter; it is a clean baseline, not
  a nonlinear mechanism.
- The Burgers PINN validation error is 10% to 22%; causal claims are
  conditional on the learned family.
- The shuffled-target control is weak in a linearly identifiable family;
  no-swap is the operative control.
- No rowspace/nullspace audit against a linear readout; the downstream map
  is nonlinear, but the critique is not ruled out.
- A code-level clean-room worktree reproduces the Poisson tanh seed 7 result
  exactly; a different OS/CUDA-stack reproduction is not done. The frozen
  v4.3 campaign remains the historical baseline.

## 7. Reproduction

```bash
PYTHON=python bash scripts/run_r11_campaign.sh
python scripts/r11_fair_control.py
python -m experiments.r11_das_pinn --aggregate runs/r11_causal_alignment/pinn/*/report.json
python scripts/generate_r11_tables.py
python scripts/summarize_r11.py
python scripts/check_r11_grounded.py
python -m pytest tests/unit/test_causal_alignment.py -q
```

The campaign driver is restartable and skips cells with an existing report.
The fair-control script re-evaluates the no-swap control with three matched
initialisations; it does not retrain any PINN or DAS alignment.
