# Supplementary methods: distributional diagnostics, estimators and aggregation

This note transcribes the implemented distributional diagnostics in
`scripts/distribution_r14.py` and `scripts/generate_r15_supplementary.py`. It
documents the code as written; it does not propose an idealized estimator and
does not change any reported value. The diagnostic is secondary and exploratory
and is not part of the H1/H2 decision (Section VII of the manuscript).

## 1. Activation split and covariance estimator

For each checkpoint the frozen PINN is evaluated on the training
counterfactual set, giving activations $h \in \mathbb{R}^{n \times d}$ at the
single audited layer $\ell$ (`cfg.layer_index`), with $n = 2048$ rows
(256 parameter pairs $\times$ 8 coordinates each) and $d$ the layer width. A
permutation of the $n$ rows is drawn with
`numpy.random.default_rng(seed)`, where `seed` is the PINN seed, and the rows
are split into two disjoint halves $a$ and $b$ of size $c = n/2 = 1024$.

The mean and covariance are estimated on half $a$ only:

$$
\hat\mu = \frac{1}{c}\sum_{i \in a} h_i, \qquad
\hat\Sigma = \operatorname{Cov}(a) \quad (\text{unbiased sample covariance, } d \times d).
$$

The covariance is then shrunk toward an isotropic diagonal:

$$
\tilde\Sigma = 0.9\,\hat\Sigma + 0.1\,\frac{\operatorname{tr}\hat\Sigma}{d}\,I_d .
$$

The shrinkage intensity (0.9) and diagonal target weight (0.1) are fixed
constants in the code, not tuned. Half $b$ is held out and is used only as the
natural-to-natural reference sample.

## 2. Mahalanobis distance and singular handling

The inverse covariance is computed with the Moore-Penrose pseudo-inverse,

$$
\tilde\Sigma^{+} = \operatorname{pinv}(\tilde\Sigma),
$$

so a rank-deficient or ill-conditioned $\tilde\Sigma$ yields the
minimum-norm solution instead of a failure. The squared distance and its
square root are

$$
D_M(h) = \sqrt{(h-\hat\mu)^{\top}\,\tilde\Sigma^{+}\,(h-\hat\mu)},
$$

and `mahalanobis_mean` is the arithmetic mean of $D_M$ over the evaluated
activations. Because the pseudo-inverse is used rather than a strict inverse,
no explicit eigenvalue floor is applied.

## 3. Natural-to-natural baseline

The baseline is not an absolute number; it is computed by applying the same
metric to the held-out natural half $b$:

$$
D_M^{\mathrm{nat}} = \operatorname{mean}_{h \in b} D_M(h).
$$

The same $\hat\mu$, $\tilde\Sigma^{+}$ and reference half are reused for the
intervened activations, so any intervened-vs-natural excess is measured against
an identically-computed natural reference.

## 4. Nearest-neighbour metric

Nearest-neighbour distance is computed in a standardised space built from half
$a$:

$$
s = \operatorname{std}(a) + 10^{-8}, \qquad
z(h) = (h - \hat\mu)/s, \qquad
r_i = (a_i - \hat\mu)/s .
$$

For each evaluated activation $z(h)$,

$$
D_{\mathrm{NN}}(h) = \min_{i} \lVert z(h) - r_i \rVert_2 ,
$$

that is, the Euclidean distance to the closest point of the standardised
reference set $a$. The additive $10^{-8}$ guards against a zero standard
deviation. `nearest_neighbour_mean` averages $D_{\mathrm{NN}}$ over the
evaluated activations.

## 5. Conditional distances

Conditional distances are *relative* distances to the two natural activation
sets, computed per example and averaged:

$$
C_{\mathrm{src}}(h) = \frac{\lVert h - h_{\mathrm{src}} \rVert_2}{\lVert h_{\mathrm{src}} \rVert_2 + 10^{-8}}, \qquad
C_{\mathrm{tgt}}(h) = \frac{\lVert h - h_{\mathrm{base}} \rVert_2}{\lVert h_{\mathrm{base}} \rVert_2 + 10^{-8}},
$$

where $h_{\mathrm{src}}$ and $h_{\mathrm{base}}$ are the source and base
activations at the same coordinates. `conditional_distance_to_source_mean` and
`conditional_distance_to_target_mean` are the means of these two quantities.

## 6. Three-alignment aggregation within a checkpoint

Each checkpoint has three nested alignment initializations
(`init = 0, 1, 2`), each trained with `init_seed = seed + 101 * init`. They are
**not** treated as independent observations.

Per initialization $k$ and per objective mode $m \in
\{\texttt{standard\_raw}, \texttt{pde\_norm}\}$ the raw file records
`excess_mahalanobis`, `excess_nearest_neighbour` and the two conditional
distances. The natural baseline is identical across modes, so the excess
difference reduces exactly to a difference of intervened distances; this was
verified numerically (agreement to machine precision) but the code keeps the
explicit form.

The reported per-checkpoint quantity is the **within-checkpoint mean over the
three initializations** of the mode difference:

$$
\Delta_M^{\mathrm{ckpt}} = \frac{1}{3}\sum_{k=0}^{2}\Big(
  \mathrm{excess\_Mahalanobis}^{\texttt{pde\_norm}}_k
  - \mathrm{excess\_Mahalanobis}^{\texttt{standard\_raw}}_k \Big),
$$

and analogously

$$
\Delta_C^{\mathrm{ckpt}} = \frac{1}{3}\sum_{k=0}^{2}\Big(
  C^{\mathrm{pde\_norm}}_{\mathrm{tgt},k} - C^{\mathrm{standard\_raw}}_{\mathrm{tgt},k} \Big).
$$

An initialization is included only if both mode files exist; with the committed
artifacts all three are present for all six checkpoints in all three families,
so the divisor is 3 throughout.

**Worked description.** Taking Burgers seed 7, the three per-initialization
excess differences are $-0.003518$, $+0.001212$ and $+0.053861$. Their mean,
$+0.017185$, is that checkpoint's single value in
`supplementary/distribution.csv`. That one number, not the three components, is
what enters the across-checkpoint summary.

## 7. Six-checkpoint descriptive aggregation

The cross-checkpoint summary is the **median of the six checkpoint means** per
family:

$$
\overline{\Delta}_M^{\mathrm{fam}} = \operatorname{median}\big\{
  \Delta_M^{\mathrm{ckpt}}(\text{seed}) : \text{seed} \in \{7,11,22,33,42,123\}
\big\}.
$$

The committed values are:

| Family | Median $\Delta$ excess Mahalanobis | Median $\Delta$ conditional target | Checkpoints |
| --- | ---: | ---: | ---: |
| Burgers | $-0.001634$ | $+0.000882$ | 6 |
| Poisson | $-0.046179$ | $+0.002855$ | 6 |
| Allen--Cahn | $+0.000080$ | $-0.000034$ | 6 |

No confidence interval, $p$-value or hypothesis test is attached. The
diagnostic is descriptive: six checkpoint-level values per family, three nested
initializations collapsed within each. `supplementary/distribution.csv`
contains exactly 18 rows (6 checkpoints $\times$ 3 families); the three nested
initializations are not exposed as separate rows.

## 8. Interpretation limits

- The diagnostic is secondary and exploratory. It is not used for model
  selection, for the H1/H2 decision, or to rank objectives.
- The covariance is estimated from 1024 training activations per checkpoint
  after the half split, which is small relative to the layer width and to the
  number of free covariance parameters, so $\tilde\Sigma$ is expected to be
  poorly conditioned. That is why the pseudo-inverse and the 0.9 shrinkage are
  used; the resulting distances should be read as a regularized descriptive
  summary, not as a calibrated likelihood ratio.
- Only the single audited layer $\ell$ is measured. The diagnostic makes no
  claim about other layers or about the full network.
- The three initializations are optimization replicates of the same alignment
  problem, not independent samples from a population.
