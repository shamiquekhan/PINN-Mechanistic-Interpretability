# R12 results — intervention fidelity and direct-input counterfactuals

**Status:** first fidelity block complete (Poisson tanh seed 7, Burgers
Fourier seed 7, Allen-Cahn Fourier seed 7).
**Protocol:** `docs/r12_protocol.md`.
**Artifacts:** `runs/r12_fidelity/`; machine summary
`runs/r12_fidelity/RESULTS.md`.
**Grounding:** `python scripts/check_r12_grounded.py` (PASS).

## 1. Direct-input counterfactual baseline

For identical coordinates, the natural counterfactual is a forward pass with
the source parameter. The DAS hidden-state intervention should reproduce it.

| Run | E_direct | E_DAS | E_agreement | Direct PDE residual | DAS PDE residual |
| --- | --- | --- | --- | --- | --- |
| Poisson tanh seed 7 | 0.053 | 0.057 | 0.051 | 0.042 | 3.864 |
| Burgers Fourier seed 7 | 0.063 | 0.048 | 0.047 | 0.244 | 0.889 |
| Allen-Cahn Fourier seed 7 | 0.032 | 0.032 | 0.010 | 0.045 | 0.052 |

The field-level result is close to the direct input swap:

- Poisson: DAS is 0.004 worse than direct on the reference field; paired
  sign-flip `p = 0.616`. The difference is not significant.
- Burgers: DAS is 0.015 better than direct on the reference field; paired
  `p = 0.132`. The difference is not significant.

**The derivative-level result is not close.** In Poisson the DAS field has a
counterfactual PDE residual of 3.864 versus 0.042 for the direct input swap —
about 92x worse. In Burgers the DAS residual is 0.889 versus 0.244 — about
3.6x worse. Allen-Cahn is the counterexample: DAS residual 0.052 versus
0.045 for direct (about 1.15x worse), with no field advantage over random. A
field can match the reference at sampled points while failing the governing
equation; this is why field and residual endpoints must be reported
separately.

Controls behave as implementation checks:

- Full donor replacement reproduces the direct input output exactly
  (`agreement = 0`).
- No-swap reproduces the natural target exactly (`agreement = 0`).
- Random and shuffled donors are much worse than DAS.

## 2. Activation-distribution audit

| Run | Mahalanobis natural | Mahalanobis DAS | NN natural | NN DAS | Natural-vs-DAS classifier AUC |
| --- | --- | --- | --- | --- | --- |
| Poisson tanh | 2.84 | 6.56 | 1.80 | 2.91 | 0.445 |
| Burgers Fourier | 3.67 | 4.21 | 1.01 | 1.37 | 0.407 |
| Allen-Cahn Fourier | 3.68 | 3.93 | 0.95 | 1.13 | 0.414 |

The distance diagnostics show a real shift:

- Poisson DAS activations are substantially farther from the training
  activation distribution than natural activations (Mahalanobis 6.56 vs
  2.84; nearest-neighbour 2.91 vs 1.80).
- Burgers shows a smaller but visible shift (4.21 vs 3.67; 1.37 vs 1.01).
Allen-Cahn is mild (3.93 vs 3.68; 1.13 vs 0.95).

The natural-vs-intervened classifier is uninformative here (AUC below 0.5 in
all three families), which is why the distance diagnostics, not the
classifier alone, carry the interpretation. The classifier result does
**not** establish on-manifold fidelity.

The relative norm change is small (0.038 Poisson, 0.024 Burgers), so a norm
check alone would have missed the shift.

## 3. Intervention-strength path

| Run | alpha | Field error | PDE residual | Activation distance from target |
| --- | --- | --- | --- | --- |
| Poisson | 0.00 | 0.049 | 0.080 | 0.000 |
| Poisson | 0.25 | 0.043 | 0.591 | 0.065 |
| Poisson | 0.50 | 0.045 | 0.990 | 0.130 |
| Poisson | 0.75 | 0.049 | 1.465 | 0.196 |
| Poisson | 1.00 | 0.057 | 3.864 | 0.261 |
| Burgers | 0.00 | 0.060 | 0.780 | 0.000 |
| Burgers | 0.25 | 0.057 | 0.405 | 0.028 |
| Burgers | 0.50 | 0.052 | 0.618 | 0.057 |
| Burgers | 0.75 | 0.049 | 1.141 | 0.085 |
| Burgers | 1.00 | 0.048 | 0.889 | 0.113 |

The activation path is smooth in all three families, with no abrupt jump at
a single alpha. Field error improves toward the source reference (or stays
flat in Allen-Cahn). But the PDE residual is not flat: in Poisson it rises
monotonically by an order of magnitude between alpha=0 and alpha=1, in
Burgers it rises after an initial dip, and in Allen-Cahn it rises mildly from
0.029 to 0.052. The intervention is field-faithful along the path but not
physics-faithful at the Poisson/Burgers endpoints.

## 4. What this changes

The R11 interpretation must be revised. The three-family pattern is:

- **Supported:** DAS recovers a field-level parameter counterfactual that is
  close to the model's natural direct-input computation in all three families.
- **Not supported:** DAS recovers a fully faithful physical mechanism. The
  intervened field violates the governing equation far more than the direct
  input swap in Poisson and Burgers, and the activation moves off the natural
  manifold; Allen-Cahn is faithful but shows no advantage over random.
- **Not supported:** the positive Poisson result is automatically
  physically valid because the field matches. The field agreement masks a
  large residual increase.
- **Refined:** Allen-Cahn is the cleanest fidelity case (DAS close to direct,
  residual only 1.15x worse) but also the clearest null (no random/PCA
  advantage). Fidelity and causal specificity are separate axes.

This is a genuine falsification pressure on the R11 narrative. The strongest
defensible R11/R12 claim is:

> Reconstruction-trained bases do not recover the parameter subspace, and an
> intervention-trained subspace can recover a field-level counterfactual;
> however, the intervention is not yet physically or distributionally
> faithful. Field agreement alone is insufficient evidence for a causal
> physical mechanism.

The next step is not more PDEs. It is either (a) a distribution-aware DAS
objective that reduces the residual and activation shift, or (b) a narrower
paper that reports the field-level dissociation and explicitly withholds the
physical-mechanism claim.

## 4b. Reference-solver convergence and parameter sensitivity

### Solver convergence

| Family | Coarse vs medium | Medium vs fine |
| --- | --- | --- |
| Burgers | 0.081 | 0.0021 |
| Allen-Cahn | 0.022 | 0.00073 |

The medium/fine comparison is the relevant one: R11 used 128 Chebyshev points
for Burgers and 96 for Allen-Cahn, so the reference discretization error is
about 0.2% and 0.07% respectively, well below the model differences being
interpreted. The coarse 64-point Burgers solve is not adequate.

### Parameter sensitivity

Dimensionless sensitivity is \(\lVert\partial u/\partial p\rVert p_{\mathrm{half}}/\mathrm{RMS}(u)\); curvature uses the second derivative and
\(p_{\mathrm{half}}^2\).

| Family | Relative sensitivity | Relative curvature |
| --- | --- | --- |
| Poisson | 0.500 | 0.000008 |
| Burgers | 0.107 | 0.170 |
| Allen-Cahn | 0.014 | 0.014 |

Poisson is almost exactly linear in its parameter, which is consistent with
its clean field-level result. Burgers has the largest normalized curvature,
which is consistent with its residual and specificity failures. Allen-Cahn
has low sensitivity and curvature yet is a causal null; geometry alone does
not explain the pattern. These are descriptive, three-family observations,
not a predictive theory.

## 5. Scope

Two cells, one seed each, using the tagged R11 `audit` aligners. The direct
input comparison is exact and deterministic; the distribution and path
diagnostics are descriptive. No claim is made about all seeds, all layers, or
all PDE families. R11 remains frozen at `fe0ce84`.
