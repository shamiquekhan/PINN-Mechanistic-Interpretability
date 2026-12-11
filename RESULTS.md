# Comprehensive Research Results & Benchmark Report (v4.3 publication record + 2026-10-25 validation)

> **External-review fix campaign (2026-09-08):** a 29-issue external review
> (`GUIDE.md`) was executed end-to-end; the three critical issues (stale
> headline gate, degenerate time-dependent validation, no-op-prone causal
> controls) were fixed, all affected stages **re-run**, and the verdict
> drift recorded in
> [`docs/external_review_response.md`](docs/external_review_response.md).
> All numbers below are from the post-fix artifacts; where a verdict
> changed strength, both the old and new readings are recorded.

This document reports the quantitative empirical findings of the **PINN Mechanistic Interpretability** research campaign: the v2.1 hardened negative SAE result (stages 1–7) plus the **v3 regime-boundary campaign** (stages 8–14): PCA causal battery, causal-abstraction interchange battery, dimensional-boundary expansion (2D + time-dependent PDEs), the FNO operator positive control, SOTA optimization baselines, statistical hardening, and the operator causal battery. Hypotheses and decision rules for all v3 stages were preregistered in `docs/preregistration.md` before running.

The frozen publication headline remains a *hardened negative mechanistic result* with a mechanistic explanation and a validated pipeline. The current local validation rerun is recorded separately because it regenerated the authoritative `runs/` artifacts under the repaired protocol.

> **Fresh full-campaign rerun (2026-09-07):** all 13 stages were re-executed from scratch; 18/19 headline checks reproduce within tolerance, and the single drift (pooled mean PR 1.34 → 1.78) is an *explained correction* — the reaction-diffusion baseline was previously a degenerate u≡0 configuration whose trivial activations biased the pooled mean downward. See [`docs/fresh_campaign_record.md`](docs/fresh_campaign_record.md) for the complete drift table, the two bugs fixed during the rerun (stage-1 diagnostics crash on non-Poisson PDEs; the degenerate RD forcing), and the fresh checksums (`data/checksums.sha256`, manifest v3.2.0). The fresh artifacts in `runs/` are the authoritative ones for the v3.2 record.

> **Current artifact validation (October 25, 2026):** stages 1–15 were
> rerun on CPU, followed by the registered architecture-boundary, R2, R6,
> equivalence, and R7+ follow-ups. The current artifact ledger is
> [`docs/fresh_pipeline_rerun_2026-10-25.md`](docs/fresh_pipeline_rerun_2026-10-25.md).
> It records stage 14 as **3/8, 3/8** with H14b still recorded, R2b on both
> Fourier and tanh arms, and R7+c for the current R7+ replication. Historical
> tables below remain labeled as the frozen publication record.

---

## 1. Experimental Matrix & Qualification Gate (10 seeds per regime)

Seed block `[7, 42, 123, 555, 777, 888, 999, 2024, 2025, 2026]` per regime; per-seed statistics and 95% bootstrap CIs in `runs/failure_atlas/seed_matrix_stats.json`.

| Regime | n seeds | Mean rel $L_2$ ± std | 95% CI | Label consistency |
| :--- | :--- | :--- | :--- | :--- |
| **success baseline** | 10 | 0.0358 ± 0.0515 | [0.005, 0.069] | 6 success / 3 unlabeled / 1 collocation label |
| **boundary starvation** ($\lambda_{\text{pde}}{=}100$, $\lambda_{\text{bc}}{=}0.01$) | 10 | 2.31 ± 1.59 | [1.310, 3.399] | **10/10 boundary-starvation** (reproducible failure) |
| **gradient conflict** ($\eta{=}0.1$) | 10 | 0.598 ± 0.374 | [0.349, 0.804] | 8 spectral / 1 unlabeled / 1 success — excluded from final causal battery |
| **spectral suppression** (W=16, source=50) | 10 | 0.395 ± 0.114 | [0.324, 0.471] | **10/10 spectral-suppression** (reproducible failure) |
| **collocation starvation** ($N_i{=}4$, boundary bias 0.8) | 10 | 0.0098 ± 0.0116 | [0.004, 0.017] | 7 success / 3 unlabeled — excluded from failure-class claims |

---

## 2. SAE Discovery with Mandatory Baselines

Three TopK SAEs (expansion 4×, k=8) trained on 20,000 activation vectors (5 fully-logged runs, run-level splits). Baselines evaluated alongside, per the v2 protocol.

| Model | Recon MSE | Dead features |
| :--- | :--- | :--- |
| TopK SAE replicas (×3) | 2.17–2.64 | 47–62% |
| **PCA, k-matched (8 components)** | **4.37 × 10⁻²** | — |
| PCA, full (64 components) | 6.6 × 10⁻¹¹ | — |
| Random-encoder SAE (frozen) | 3.05 | — |

**The SAE loses to k-matched PCA ≈50×** (fresh-campaign scale; was 12× on the
v3.0 pool — the corrected reaction-diffusion forcing changed the activation
scale; see `docs/fresh_campaign_record.md` §2–3). Section 5 explains *why*.

---

## 3. Physics-Feature Dictionary (multi-view, with random-direction control)

Associations against seven metric views simultaneously, with a random-direction control through the identical pipeline (`runs/feature_dictionary/random_baseline_report.json`):

| Metric view | Max real $|r|$ | Max random $|r|$ | Real beats random? |
| :--- | :--- | :--- | :--- |
| `data_std` | 0.930 | 0.016 | Yes (57×) — **run-type confound, not physics** |
| `loss_pde` | 0.288 | 0.014 | **Yes** (21×) |
| `rel_l2` | 0.261 | 0.014 | **Yes** (18×) |
| `high_freq_power` | 0.241 | 0.012 | **Yes** (21×) |
| `loss_bc` | 0.228 | 0.015 | **Yes** (15×) |
| `grad_cosine` | 0.226 | 0.013 | **Yes** (17×) |
| `boundary_dist` | 0.119 | 0.017 | **Yes** (7×) |

---

## 4. Causal Validation — the make-or-break result (v2.1 hardened)

88 feature evaluations (8 candidate features × 11 held-out boundary-starvation checkpoints), each against three controls: unrelated-feature ablation, norm-matched random-direction perturbation (per-row magnitude matched, 5-seed median in the positive control), and a **supervised linear-probe direction** (AXBench-style). Full probe coverage verified (the v2.0 run had a coverage bug where some features fell back to a random control; fixed and re-run).

### 4.1 Primary endpoint

| Quantity | Estimate | 95% bootstrap CI |
| :--- | :--- | :--- |
| **Causal strength $E_T$** | **−0.0173** | **[−0.0329, −0.0037]** |
| Specificity $S_{\text{spec}}$ | 0.65 | [0.58, 0.74] |
| Raw "beats all 3 controls" evaluations | 9/88 (10.2%) | — |
| Matched-deletion controls: no-op rate | 0/88 | (`control_was_noop` diagnostic) |
| **Bonferroni survivors** ($\alpha/m$, $m{=}8$) | **0/8** | threshold $p \le 0.00625$ |
| **BH-FDR survivors** ($q{=}0.05$) | **0/8** | chance expectation: 0.4 hits |

**Zero features survived multiple-comparison-corrected causal testing.** Under the matched-deletion controls (external-review C3 fix: the control ablates another *active* latent, so the arms are perturbation-matched) the $E_T$ CI excludes zero on the **negative** side: ablating the target feature moves the loss *less* than ablating any other active latent — the representational (non-causal) signature, now measured against honest controls. The 9 raw wins at 10.2% are chance-level; after Bonferroni or BH-FDR correction across the 8 features, nothing survives.

### 4.2 Sign diagnostic

All 88 target deltas are positive (ablation always *increases* PDE loss): the features encode activation energy required by the reconstruction, and *any* perturbation that degrades reconstruction shifts the loss comparably. This is the signature of features that are *representational*, not *causal* — ablating any active latent damages the decode; nothing direction-specific is present.

### 4.3 Probe-control comparison

The supervised linear-probe direction beats the SAE feature's causal effect outright in **8.0%** of evaluations and matches it elsewhere — AXBench-consistent (simple linear baselines ≈ SAEs), now as a measured comparison rather than an inference.

### 4.4 Positive control — the pipeline works (planted-feature experiment)

Before trusting a null, we verified the machinery can detect a *known* causal feature. Synthetic activations with planted sparse ground-truth (128 features in 64 dims, superposition regime) were run through the **exact** SAE + hook + intervention + scoring battery (`experiments/positive_control.py`, artifact `runs/positive_control.json`):

| Measurement | Value |
| :--- | :--- |
| SAE recovery of planted feature (decoder cosine) | **0.989** |
| Targeted ablation Δ target loss | **+0.026** |
| Random-direction control Δ (median of 5 trials) | 0.0028 |
| Unrelated-feature control Δ | 0.006 |
| Probe-direction control Δ | 0.015 |
| **Pipeline verdict** | **PASS** — targeted effect **9.2×** the random control under matched deletion (was 68× under the old injection control — a harder control narrows the margin; that is the fix working, not the gate weakening) |

The pipeline recovers and causally validates a planted feature when one exists. The PINN null is therefore attributable to **the PINN activations**, not to a machinery bug.

---

## 5. Why PCA wins: the activations are not in superposition (effective-rank analysis)

The most informative number in this study (`analysis/effective_rank.py`, artifact `runs/effective_rank_analysis/effective_rank_report.json`):

| Statistic (64-unit hidden layer, all runs) | Value |
| :--- | :--- |
| **Participation ratio of activation covariance** | **1.78 mean (range 1.14–2.51)** |
| PCA components for 95% energy | 2.17 mean |
| PCA components for 99% energy | ≤ 5 |
| Superposition ratio (PR / 64 dims) | **0.028** |

**The 64-dimensional hidden activations live on an effectively ~1.8-dimensional manifold.** A 1D-input PINN evaluated on a 1D probe grid produces a 1-parameter family of activation vectors — a smooth curve through activation space. There is no superposition because there is nothing to superpose: the network encodes far fewer effective features than it has neurons.

This single measurement explains every negative SAE result simultaneously:
- **Why k-matched PCA beats the SAE ≈50×** (fresh scale) — the data is (sub)linear and low-rank; PCA is the *correct* tool.
- **Why 51–70% of SAE latents are dead and only 1/256 features are seed-stable** — an overcomplete sparse dictionary has no genuine features to find on a rank-1.5 manifold; what it recovers is arbitrary partitions of a curve, which differ run to run (consistent with Leask et al. 2025).
- **Why causal interventions show no specificity** — latents carve up a curve; ablating any segment damages the decode without direction-specific loss effects.
- **Why `data_std` (run identity) is the strongest correlate** — the activation curve's *thickness* separates regimes, and everything else is geometry along one dimension.

**Implication for the field:** interpretability tools validated on LLM residual streams (where superposition is abundant) may not transfer to small scientific networks trained on narrow, low-dimensional objectives. We state this as a **scoped negative result**: nothing here rules out SAEs on wide PINN ensembles, higher-dimensional PDE parameterizations, or operator-learning models (FNOs, DeepONets) where the effective rank of representations is plausibly much higher. Testing that boundary is the natural follow-up.

### 5.1 Width-scaling follow-up

To test whether raw width alone creates superposition, the fixed 1D Poisson task was trained for 1,000 steps at widths 16, 32, 64, 128, 256, and 512. The local tangent rank was 1 at every width, while covariance PR stayed between 1.74 and 2.00:

| Width | PR | Stable rank | Local tangent rank | PCA components (95% / 99%) |
| :---: | ---: | ---: | ---: | ---: |
| 16 | 2.000 | 1.349 | 1 | 2 / 3 |
| 32 | 1.895 | 1.278 | 1 | 2 / 3 |
| 64 | 1.823 | 1.217 | 1 | 2 / 3 |
| 128 | 1.740 | 1.175 | 1 | 2 / 2 |
| 256 | 1.965 | 1.432 | 1 | 2 / 3 |
| 512 | 1.795 | 1.119 | 1 | 3 / 4 |

This supports the narrower claim that increasing width without increasing task or input complexity did not produce observed superposition in this benchmark. It is a single-seed follow-up and does not establish a universal width law. Artifact: `runs/width_scaling/width_scaling_report.json`.

### 5.2 Two-dimensional boundary pilot

The manufactured 2D Poisson prototype was run for five seeds with the same 32-wide, three-hidden-layer architecture and 1,000 training steps. The corrected forcing term was required to prevent the trivial zero solution. Across seeds, local tangent rank was 2 and participation ratio was 2.89–3.17 (mean 3.03), compared with 1.74–2.00 in the 1D width study:

| Dimension | Seeds | Mean PR | PR range | Tangent ranks | Mean final rel $L_2$ |
| :---: | ---: | ---: | ---: | :---: | ---: |
| 1D width study | 6 | — | 1.74–2.00 | 1 | — |
| 2D Poisson | 5 | 3.03 | 2.89–3.17 | 2 | 0.211 |

This is evidence that increasing domain dimension raises the observed covariance effective rank while preserving the expected local tangent-dimension distinction. It is a boundary-mapping pilot, not evidence that SAEs are causally useful in 2D; no 2D SAE or intervention battery has been run. Artifact: `runs/dimensional_boundary_2d/dimensional_boundary_report.json`.

---

## 5A. v3 Campaign Results (Stages 8–14)

### 5A.1 PCA causal battery — the negative result is basis-independent (Stage 8)

The identical 3-control causal protocol (unrelated-component, random-coefficient-direction, supervised-probe controls; per-feature exact sign tests; Bonferroni + BH-FDR corrections; same 11 boundary-starvation checkpoints; same scoring code) was run on the **leading 8 PCA components** of the activation manifold — the "linear methods are the right tool" candidate (`experiments/pca_causal.py`, artifact `runs/pca_causal_results.json`):

| Quantity | SAE features (v2.1) | PCA components (v3) |
| :--- | :--- | :--- |
| Causal strength $E_T$ (mean) | −0.0173 [−0.0329, −0.0037] | **−0.0131 [−0.0268, −0.0006]** |
| Specificity $S_{\text{spec}}$ | 0.65 [0.58, 0.74] | 2.58 [0.87, 5.30] (CI straddles 1 — chance-level specificity) |
| Sign diagnostic | 88/88 positive | **88/88 positive** |
| Bonferroni / BH-FDR survivors | 0/8 | **0/8** |
| Raw beats-all | 9/88 | 36/88 |
| Probe control beats target | 8.0% | 45.5% |
| Paired PCA−SAE $E_T$ diff | — | **+0.0042 [−0.0139, +0.0232]** (spans zero) |

**Interpretation.** The guide's Phase-10 hypothesis ("PCA components are the causal features; SAEs merely fragmented them") is **falsified**. Under matched-deletion controls both bases sit at 0/8 survivors with all-positive target deltas, and the paired PCA−SAE $E_T$ difference now **spans zero** (+0.0042 [−0.0139, +0.0232]) — the two bases are statistically indistinguishable under honest controls. **No feature basis — linear or sparse — provides direction-specific causal interpretability for these PINN activations.** The positive control still passes, so this is attributable to the activations, not the machinery. Preregistered as H8a vs H8b in `docs/preregistration.md`; H8a confirmed.

> **R7 equivalence record (v4.2, analysis-only):** a preregistered TOST
> equivalence test (§R7, δ=0.01 in $E_T$ units, 88 checkpoint-matched
> pairs) on this head-to-head records **R7b — inconclusive**: the
> point difference (+0.0042) lies inside the margin but the 90% CI
> [−0.0124, +0.0209] straddles the boundary, so formal equivalence is
> *not established* at this n (underpowered for δ; ~4× the checkpoints
> would close it — consistent with the stage-13 power analysis). The
> claim is recorded at its honest strength: statistically
> indistinguishable, formal equivalence undemonstrated — neither
> conflating "no difference detected" with "equivalence shown," nor
> over-reading a sub-margin point estimate (`runs/equivalence_test/equivalence_report.json`).

### 5A.2 Causal abstraction — no candidate alignment satisfies the interchange criterion (Stage 9)

Region-level **partial interchange interventions** (Geiger et al. 2021/2022 formalism) test whether an aligned subspace causally abstracts the high-level model $H_{\text{boundary}}$: *{region ∈ interior, boundary-proximal} → PDE loss*. Swapping the aligned-subspace coefficients of an interior batch with a boundary-proximal batch's region-mean should move the source loss toward the donor loss if the alignment carries region identity. Movement fraction = $(\log L_{\text{swap}} - \log L_{\text{src}})/(\log L_{\text{don}} - \log L_{\text{src}})$; the gate is *beating the random orthonormal basis on every run* (`experiments/causal_abstraction.py`, artifact `runs/causal_abstraction_results.json`):

| Alignment basis | Mean movement | Diff vs random | Runs positive | Passes? |
| :--- | ---: | ---: | :---: | :---: |
| PCA (top-8) | +7.47 | −0.08 | 1–2/11 | **No** |
| SAE decoder (top-8 by activity) | +7.45 | −0.10 | 1/11 | **No** |
| Random orthonormal | +7.55 | — | — | (control) |

The movement is large and positive for **every** basis — because swapping 8 of 64 coefficients injects donor-region energy through the shared low-rank geometry — but no candidate basis exceeds the random control with run-level consistency. **Neither linear nor sparse alignments are causal abstractions of the region-identity variable.** The interchange criterion converts "features are representational" into a formal statement: the activation manifold's coordinates do not align with the high-level causal variable in any basis tested.

### 5A.3 Dimensional boundary — expanded PDE suite (Stage 10)

New PDE families (manufactured-solution 2D suite + time-dependent Burgers/Allen-Cahn with enforced initial conditions and stable integrating-factor reference solvers) measure the same geometry statistics (3 seeds each; `experiments/dimensional_boundary_expanded.py`, artifact `runs/dimensional_boundary_expanded/`):

| PDE family | Input dim | Mean PR | PR range | Tangent rank | Final rel $L_2$ (space-time) |
| :--- | :---: | ---: | ---: | :---: | ---: |
| Poisson 1D (width study, ref) | 1 | 1.87 | 1.74–2.00 | 1 | — |
| Poisson 2D (pilot, ref) | 2 | 3.03 | 2.89–3.17 | 2 | 0.211 |
| **Advection-Diffusion 2D** | 2 | **2.47** | 2.39–2.53 | **2** | 0.025 |
| **Reaction-Diffusion 2D** | 2 | **2.29** | 2.07–2.67 | **2** | 1.93 |
| **Burgers 1D (t,x)** | 2 | **1.42** | 1.28–1.59 | **2** | **0.111** |
| **Allen-Cahn 1D (t,x)** | 2 | **1.92** | 1.80–2.09 | **2** | **0.550** |

> **C2 correction (external review):** the v3.2/v3.3 table reported Burgers
> 6.1 and Allen-Cahn 6.0. Those values were artifacts of a degenerate
> validation: `exact()` returned the reference only at final time and
> literal zeros for all $t < t_T$ while the validation grid spans the full
> $(t,x)$ domain, so the metric measured distance-from-zero, not error.
> The corrected space-time references give **0.111 / 0.550** — the PINNs
> were training acceptably all along. Geometry conclusions (tangent rank,
> PR bands) are unaffected. Failure labels derived from these runs in
> monitor training are inherited from the same trajectories; the monitor
> stage was re-run post-fix regardless.

Two findings: (i) **local tangent rank exactly saturates the input-dimension bound in every family** — the provable statement in `docs/theory_activation_rank.md` — while covariance PR stays in the 1.14–3.2 band (no superposition onset from dimension alone at these widths); (ii) time-dependent inputs (t,x) show PR *below* steady 2D: training explores an effectively one-parameter family of solution states on the (t,x) domain at these schedules. The theory document also records an explicit correction: covariance rank is **not** bounded by input dimension (the v2 planning guide's "Whitney" sketch is false; moment-curve counterexample), so PR remains an empirical diagnostic and the tangent rank is the only rigorous bound.

### 5A.4 The operator regime boundary — SAEs work where representations are high-rank (Stage 11)

A dependency-free **FNO1d** (width 64, 4 spectral layers, 12 modes) trained on parametric **Green's-function regression** (Gaussian-mixture forcing functions → nonlinear spectral response; 2,048 training functions; the linear-only variant is solved exactly by one spectral layer, so a mode-mixing nonlinearity is required to make the task non-trivial). Representations = per-(sample, grid-position) block states — the analogue of token-level residual activations (`experiments/operator_boundary.py`, artifact `runs/operator_boundary/operator_boundary_report.json`):

| Representation | PR | W | PR/W | PCA comps (95%/99% energy) | Recon: TopK SAE vs PCA(k=8) |
| :--- | ---: | ---: | ---: | :---: | :--- |
| PINN hidden acts (1D suite) | 1.14–2.51 (mean 1.78) | 64 | **0.028** | 2 / 3 | **PCA wins ≈50×** (fresh scale) |
| 2D + time-dependent PINNs | 1.4–3.2 | 32–64 | 0.02–0.10 | 2–3 / 3–5 | PCA wins (2D pilot) |
| **FNO block states (Green's)** | **6.80** | 64 | **0.106** | **19 / 38** | **SAE wins 4.7×** (7.0e-4 vs 3.3e-3) |

This is the **regime boundary, measured on both sides with the same SAE and the same protocol**: function-space representations are genuinely higher-rank (PR 5× the PINNs, 19 PCA components for 95% energy), and there the TopK SAE *beats* k-matched PCA on reconstruction — the superposition-regime signature (Elhage et al. 2022) that is absent from every PINN layer measured. The claim was scoped to reconstruction quality when preregistered; the causal side was completed by stage 14 (see §5A.7: a suggestive, not confirmed, causal asymmetry). Preregistered as H4a vs H4b; H4a confirmed.

### 5A.5 SOTA optimization baselines vs the controller (Stage 12)

Three literature-standard adaptive-training baselines on the same boundary-starvation configuration as the stage-7 controller demo (`experiments/sota_baselines.py`, artifact `runs/sota_baselines/sota_baseline_report.json`):

| Method | Final rel $L_2$ | vs controller (0.00016) |
| :--- | ---: | :--- |
| GradNorm (gradient equalization) | 2.0134 | loses (worse than no-action 0.421 — actively harmful here) |
| NTK-adaptive weighting (Wang 2021) | 0.0064 | **loses to the controller on the config-faithful protocol** (was recorded as beating the controller under the non-faithful loop — see below) |
| RBA (residual-based attention) | 2.1918 | loses (actively harmful) |
| Closed-loop controller (ours) | 0.00016 | — |
| No-action | 0.4208 | reference |
| Oracle static reweight | 0.00023 | reference |

Honest positioning (revised post external-review fix): the v3.3 record —
"NTK-adaptive (0.0064) beats the controller (0.0166)" — was an artifact of
the stage-7 hand-rolled loop violating `resample_every: 0` (fresh
collocation every step), which handicapped the controller's reference arms.
On the config-faithful protocol the controller (0.0002) beats all three
SOTA reweighting baselines on this failure, landing at oracle level. The
controller's distinct claims remain: failure-agnostic machinery with
rollback, a measured monitor-source ablation, and no requirement to know
the correct reweighting in advance. GradNorm and RBA actively harm in this
regime — equalization and residual-attention do not address starvation of
a boundary term. A single-failure comparison is not optimization-SOTA
evidence in either direction; both protocol readings are recorded.

### 5A.6 Statistical hardening (Stage 13)

From `analysis/statistical_hardening.py` (artifact `runs/statistical_hardening/analysis_report.json`):

- **Power analysis (both causal batteries):** with 11 runs per feature, the minimum detectable sign-agreement for 80% power at α=0.05 is **85.7%**. Observed per-feature positive-difference rates are 27–55% (SAE) and 9–55% (PCA) — nowhere near detectability. The null is not an artifact of an underpowered design *for the effects that could exist at this sample size*; detecting subtler causal features would require ~4× the checkpoints (stated as the honest limitation, not hidden).
- **Bayesian posterior (monitor comparison):** P(SAE-augmented monitor better than conventional) = **0.53** — no evidence of an SAE advantage; consistent with the overlapping-CIs reading.
- **Failure-label threshold sensitivity:** boundary-starvation and spectral-suppression label fractions are invariant across thresholds 0.02–0.20 (1.00 at every threshold); the excluded `success` regime is threshold-sensitive (0.3→0.0), confirming its exclusion from class-level claims; gradient-conflict is mildly sensitive (0.9→0.7).

### 5A.7 Operator causal battery (Stage 14) — the causal side of the regime boundary

Hypotheses H14a/H14b were preregistered and committed (`f6eedf9`) **before** the run; decision rules and the outcome nuance are in [`docs/preregistration.md` §H7](docs/preregistration.md). The battery ran the identical 3-control protocol (unrelated latent / median-of-5 random directions / ridge probe on dominant Fourier-mode magnitude) on FNO block states, replicated across 8 held-out function batches, Bonferroni + BH-FDR across 8 candidates (`experiments/operator_causal.py`, artifact `runs/operator_causal/operator_causal_report.json`):

> **Current artifact update (October 25, 2026):** the complete CPU pipeline
> regenerated this stage under the repaired controls. The current artifact is
> summarized in the table below; the earlier 2/8 table is retained only as the
> frozen publication record.

| Quantity | SAE on PINNs (stage 5) | PCA on PINNs (stage 8) | **SAE on FNO (stage 14)** |
| :--- | :--- | :--- | :--- |
| Bonferroni / BH-FDR survivors | 0/8, 0/8 | 0/8, 0/8 | **3/8, 3/8** (features 83, 211, 251; each at 8/8 batch consistency, p = 0.0039) |
| $E_T$ bootstrap CI | [−0.0329, −0.0037] (historical frozen run) | [−0.0268, −0.0006] (historical frozen run) | **[+1.38e-5, +4.12e-5]** (current rerun; excludes 0, positive) |
| Target beats all 3 controls | 9/88 (historical frozen run) | 36/88 (historical frozen run) | **31/64 (48.4%)** |
| Median target/control ratio | <1× | <1× | **0.86×** (current rerun) |
| Machinery gate (planted feature) | PASS | — | PASS (targeted 0.0253 vs random 0.0162) |
| Interchange beats random basis | No | No | **Yes** (SAE −6.166 vs random −6.338) |

> **C3 correction (external review):** the v3.2 record's 6/8 survivors were
> measured against a `random_direction` control that **injected noise**
> while the target **ablated** — arms not matched in kind — and an
> `unrelated_control` that on this ~79%-dead dictionary frequently zeroed
> an already-inactive latent (a literal no-op). With matched-deletion
> controls the frozen publication run reported **2/8** (features 173 and 225
> at 8/8 batch consistency) and beats-all was 66%. The October 25, 2026 CPU
> validation rerun reports **3/8** (features 83, 211, and 251) and 31/64
> beats-all evaluations. The count changed across reruns, so it is not used
> to upgrade the preregistered verdict.

**Verdict (as preregistered):** the conjunctive H14a rule fires **H14b**, because condition (iii) — a mixed sign diagnostic — failed (all 64 target deltas positive). Conditions (i) and (ii) were met. The all-positive sign diagnostic was a carry-over from the PINN batteries and is **not diagnostic for an ablation battery on a reconstruction readout** (removing an active feature always increases the loss; target-vs-controls is the discriminative statistic) — recorded as a post-hoc design observation, explicitly NOT used to overturn the preregistered verdict (see preregistration §H7 for the full reasoning).

**Honest reading of the current evidence:** the current artifact's preregistered verdict remains **H14b**: the mixed-sign condition failed, and the report explicitly does **not** treat the 3/8 survivors as causal specificity. The positive $E_T$ CI and 31/64 beats-all evaluations are current descriptive outputs, not a mechanistic claim; the absolute effect is tiny, the survivor count is sensitive to the rerun, and the test remains a reconstruction-readout battery. The historical 2/8 reading and the current 3/8 reading therefore both remain below a confirmed causal-boundary claim. Future preregistrations should use the direction-reversal criterion rather than the non-diagnostic mixed-sign condition.

### 5A.8 NTK conflict ↔ SAE activity bridge (Stage 15) — closing revision Gap 2

The four-gap revision review of the original proposal identified one genuinely unconstructed object: the bridge between NTK eigenstructure (function/parameter space) and SAE features (activation space). Hypotheses H15a/H15b were preregistered (guide Option A — the correlational bridge) and committed (`747f82d`) **before** the run: does *feature-specific* SAE activity on the fixed probe grid coincide with high-conflict training steps (negative pde-vs-bc gradient cosine — Wang et al.'s pathology criterion, logged in `gradients.jsonl`)? (`experiments/ntk_bridge.py`, artifact `runs/ntk_bridge/ntk_bridge_report.json`):

| Quantity | Value |
| :--- | :--- |
| Machinery gate (planted conflict-locked feature) | PASS (ρ 0.94 raw / 0.99 specific, p = 0.001) |
| Runs passing the label-balance guard | 2/11 (9 skipped: conflict is *chronic*, 75–100% of steps) |
| Best feature max \|ρ\| | 0.578 (permutation p = 0.070 **uncorrected**; Bonferroni p = 0.56) |
| Random-direction 95th percentile \|ρ\| | 0.494 |
| Bonferroni / BH-FDR survivors | **0/8** |
| Preregistered verdict | **H15b — no feature-specific conflict↔activity bridge** |

**Machinery incident (transparent record):** the first implementation joined the activation logs' duplicated step records — inflating n past the exact permutation floor and producing degenerate ρ = ±1 single-point artifacts (condition (i) initially "passed" at ρ = 1.000). The fix (step dedup + a ≥3-steps-in-both-classes guard, skipped runs recorded with reasons) was made **before** any verdict was read; the numbers above are post-fix. This is the same discipline as the stage-1/fresh-campaign fixes: a statistical bug is a machinery failure, not a result.

**Honest reading:** no SAE feature carries a feature-specific conflict signature at the preregistered bar — consistent with (and not independent of) the stage-5 causal null. Design observation: the binary conflict label is structurally low-sensitivity in this regime precisely because boundary starvation is chronically conflicted; a redesign using the continuous conflict magnitude (or cross-regime sampling) is registered as future work, not run post-hoc. The one unconstructed bridge the revision review identified is now constructed and measured: it is null.

### 5A.9 Controller failure battery — generalization across failure classes (Stage 17, H17)

Thread T2: v3.4's controller claim rested on one failure (boundary starvation) — exactly the fragility H3 exposed. H17a/H17b were preregistered (v3.5 section, `docs/preregistration.md` §H17) and run on the full matrix {controller, no-action, oracle, NTK-adaptive, GradNorm} × {boundary starvation, spectral suppression, RD-2D pilot} × 3 seeds, on the config-faithful protocol (`experiments/controller_failure_battery.py`, artifact `runs/controller_failure_battery/controller_failure_battery_report.json`):

| Failure class | no-action | **controller** | NTK-adaptive | GradNorm | Winner |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Boundary starvation | 0.221 | **0.000119** | 0.00436 | 3.82 | controller |
| Spectral suppression | 0.509 | 0.335 | **0.00363** | 0.635 | NTK-adaptive |
| RD-2D pilot | 1.961 | 1.980 | **1.674** | 1.973 | NTK-adaptive |

*(mean final rel $L_2$ over seeds 7/42/123; per-seed values in the artifact.)*

**Machinery gate:** PASS — the controller reproduces the v3.4 rescue on the reference seed 7 (0.421 → 0.000162; all three seeds 5.7e-05–1.6e-04), so F2/F3 results are valid to read.

**Machinery incident (transparent record):** the v3.4.2 driver had five implementation defects (NTK/GradNorm arms routed through a no-NTK/no-GradNorm code path — silent no-action clones; `failure_class` hard-coded to `boundary_starvation`; the preregistered machinery gate unimplemented; aggregation a "pending" placeholder; controller arms hand-rolling a second training loop — the H3 anti-pattern). All five were fixed at `fc77850` and smoke-tested **before** the battery ran and before any verdict was read. The registered matrix, arms, seeds, and no-oracle protocol were not modified.

**Preregistered verdict: H17a.** The controller wins where its trigger condition applies (F1: 0.00012, beating NTK-adaptive 0.0044) and loses to the specialized method elsewhere (F2/F3: NTK-adaptive wins both). It never loses catastrophically to no-action (worst mean delta +0.019, RD-2D), but its spectral cell is high-variance (per-seed 0.0054 / 0.995 / 0.0041) — the bounded λ_bc rebalance is unreliable on spectral suppression. GradNorm actively harms on F1 (3.82 vs 0.221), consistent with stage 12. On the RD-2D pilot **every** arm including the oracle ends ~1.96 (best mid-run ≈ 0.70–1.04): the task is unlearned at 2500 steps in this regime, so F3 measures that no method rescues it — not that any method wins it.

**Honest reading:** positioning per the pre-written H17a language — *robustness across unknown failures, not per-failure SOTA* — with the sharpened caveat that "robustness" means never-catastrophic plus home-class dominance, not cross-class improvement. NTK-adaptive is the best generalist across the tested set (wins 2/3 classes, second on the third); the controller is the only method that both rescues F1 to oracle level and never harms any class. No SAE features are involved in any arm (the monitor-source ablation of stage 7 stands separately).

### 5A.10 Architecture boundary probe — superposition arrives *within PINNs* under Fourier features (Stage 18, H18)

The strongest reviewer attack on the low-rank null was: "width-16–512 tanh MLPs — of course no superposition." H18a/H18b were preregistered (v3.5 section, `docs/preregistration.md` §H18) and run as registered: fixed 1D Poisson, width 64; (a) Fourier-feature PINN (n_freq=32), 3 seeds; (b) depth sweep 2–6, 3 seeds each; rank diagnostic per run; SAE-vs-k-matched-PCA reconstruction wherever PR moves (`experiments/architecture_boundary.py`, artifact `runs/architecture_boundary/architecture_boundary_report.json`):

| Arm | PR (per seed / mean) | PR/W | Tangent rank | PCA-95 | SAE vs k-matched PCA |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Fourier-feature PINN | 4.00 / 4.81 / 5.63 (mean 4.81) | 0.075 | 1 | 7 | **SAE beats PCA 3/3, by 25–56×** (mean PCA/SAE 40.7) |
| Depth 2 (tanh) | mean 2.05 | 0.032 | 1 | 2 | — (PR within envelope) |
| Depth 3 (tanh) | mean 1.44 | 0.023 | 1 | 2 | — (PR within envelope) |
| Depth 4–6 (tanh) | mean 1.29 → 1.15 | 0.020 → 0.018 | 1 | 2–3 | — (PR within envelope) |

**Preregistered verdict: H18a, in its strongest form.** The Fourier-feature PINN's activation PR rises above the width-scaling envelope (1.14–2.51) into the FNO's neighborhood (4.0–5.6 vs 6.8) — and wherever PR moved, the *same* TopK SAE that is null on tanh PINNs beats k-matched PCA by 25–56×. This is the within-PINN demonstration the regime-boundary thesis needed: the boundary is not PINN-vs-operator, it is low-rank-vs-high-rank, and the rank diagnostic predicted exactly which runs would flip. The depth arm sharpens the attack's inversion: depth does not rescue superposition — PR falls monotonically (2.05 → 1.15 from depth 2 to 6), so adding parameters makes representations *more* degenerate on this task.

**Geometry dissociation (recorded):** tangent rank = 1 in every run including Fourier. Fourier features change the *covariance* rank (energy spread across frequency channels), not the manifold dimension — the input curve stays a 1D manifold. Covariance PR, not tangent rank, is the regime discriminator; the two measures dissociate exactly as `docs/theory_activation_rank.md` distinguishes them.

**Machinery note (pre-run):** the `fourier_embed` config field existed in the schema but was dead in `experiments/train.py` (never passed to `MLP`) — wired through at `f647dca` before the run, design otherwise unchanged.

### 5A.11 Monitor label provenance audit — the threshold floor was a straw man (Stage 19, H19)

The v3.5 registration asked two questions: are failure labels themselves generated correctly, and is the threshold floor baseline unnecessarily weak? Both answered (`experiments/monitor_label_audit.py`, artifact `runs/monitor_audit/monitor_audit_report.json`):

**Label provenance (per-run trace in the artifact):**
- The stage-10 RD2D runs (rel L2 1.92–1.94) **never entered monitor training** — they live in a subdirectory the stage-6 pool does not scan. The registered mislabeling concern is structurally moot for them.
- Two pool runs carried artifact labels and were **excluded from re-training** per the registered rule: `reaction_diffusion_baseline` (init-transient fs=0, converges 0.0015) and `gradient_conflict_seed2026` (fs=0, final 0.0006 — recovers). Pool 57 → 55.
- Collocation-starvation runs (10/10) derive no failure step under the operational labeler — the monitor never tests collocation failures (consistent with the known label-reproducibility exclusion).

**Loss-only trajectory floor (b):**

| Monitor | AUROC | 95% CI |
| :--- | ---: | :--- |
| Loss-only *threshold* (published floor) | 0.468 | [0.406, 0.511] |
| **Loss-only *trajectory* logistic (H19 floor)** | **0.786** | **[0.615, 0.898]** |
| Conventional logistic (gradients + losses) | 0.875 | [0.814, 0.960] |
| SAE + conventional | 0.877 | [0.817, 0.960] |

**Reading (registered acceptance met):** the trajectory floor closes **78.2%** of the threshold→conventional gap. Most of the conventional arm's apparent superiority over "loss-only" monitoring was the *rule* (single threshold vs trajectory history), not the *features* — the gradient channels add 0.786 → 0.875 with overlapping CIs. The monitor section is repositioned: the conventional arm's value is real but thin over an honest loss-history baseline, and the no-SA-advantage conclusion (P = 0.51) is unchanged.

--- (run-level splits, leakage-audited, with CIs)

Trained on 40 runs, evaluated on **18 held-out runs**, failure steps derived from each run's own trajectory. Leakage audit: 0 violations. **Run-level bootstrap CIs** on AUROC (2,000 resamples of held-out runs — the independent unit):

| Monitor | AUROC | AUROC 95% CI | AUPRC |
| :--- | :--- | :--- | :--- |
| Loss-only threshold | 0.468 | [0.406, 0.511] | 0.233 |
| Conventional logistic | 0.875 | [0.814, 0.960] | 0.721 |
| SAE + conventional | **0.877** | **[0.817, 0.960]** | 0.723 |

> **H1 correction (external review):** the "gradients" arm of the
> conventional monitor was a no-op stub in v3.2/v3.3 — the reported
> monitor never actually consumed gradient features. It now joins real
> per-window pde-vs-bc cosine statistics from `gradients.jsonl`; the
> AUROC moved 0.859 → 0.875. The "no SAE advantage" conclusion is
> unchanged (CIs overlap; P(SAE better) = 0.51). The leakage audit was
> also vacuous (`failure_step=10**9` can never fail); it is now the real
> feature-window invariant and passes on all 12 auditable held-out runs.

The conventional and SAE-augmented monitors are clearly above the loss-only threshold on this held-out split; their CIs overlap, so the small SAE increment is not established. The loss-only monitor remains compatible with chance. These results support predictive monitoring of the configuration-determined failure mixture, but do not establish that SAE features add predictive value beyond conventional signals.

---

## 7. Closed-Loop Controller — rescue, baselines, and the monitor-source ablation

The v1 controller demo reported a "recovery" to $L_2 = 0.579$ (worse than its 0.279 start). Root causes (no-op rollback, untracked rel_l2, underpowered rebalancing) were fixed in v2; v2.1 adds the **monitor-source ablation** that measures — rather than asserts — what drives the rescue.

### 7.1 Three-arm rescue comparison

| Arm | Final rel $L_2$ | Interventions | Rollbacks |
| :--- | :--- | :--- | :--- |
| **Closed-loop controller** (conventional signals) | **0.00016** | 8 | 1 |
| No-action | 0.4208 | 0 | 0 |
| Oracle reweight ($\lambda{=}$1,1 from step 0) | 0.00023 | 0 | 0 |

> **H3 correction (external review):** stage 7's v3.2/v3.3 numbers were
> produced by a hand-rolled loop that resampled collocation points EVERY
> step — violating the run config's `resample_every: 0` — and never
> exercised the documented `PINNTrainer` integration. The demo now runs
> through the trainer (one loop), obeys the config, and the controller
> observes/decides via the `post_step_fn`/`get_lambdas` seams. On the
> config-faithful protocol the rescue is far larger (0.42 → 0.0002) and
> the controller reaches oracle territory; the v3.3-era numbers (0.295 →
> 0.0166) are retained above in the historical drift tables. The
> monitor-source ablation verdict is unchanged: SAE and random feature
> monitors drive **bit-identical** trajectories (0.000129 both).

### 7.2 Monitor-source ablation (v2.1)

Identical controller and actions; only the alarm source differs — SAE feature activity vs a **matched-dimensionality random-feature monitor** (fixed random projection, same top-8 sparsity budget):

| Arm | Final rel $L_2$ | Interventions |
| :--- | :--- | :--- |
| SAE-feature monitor | 0.000129 | 10 |
| Random-feature monitor | 0.000129 | 10 |
| Conventional (loss/$L_2$) monitor | **0.00016** | 8 |

The SAE- and random-feature arms produce **bit-identical rescue trajectories** (verified equal at every step, `controller_comparison.json: trajectories_bit_identical=true`). Both activity signals rise with training instability, and the bounded rebalancing action is rate-limited by cooldown and confirmation — not by the monitor's fine structure.

**Measured conclusion:** the SAE features are inert cargo in the closed loop. The rescue is attributable to the controller machinery driven by any instability-correlated signal — with the conventional signal best. This ablation converts "driven by conventional signals" from an inference into a citable measurement.

### 7.3 Honest scope

This validates the *controller engineering* (bounded actions, genuine rollback, verifiable per-step logging, rescue vs no-action/oracle baselines). It is **not** evidence for SAE features, and the two claims are kept structurally separate throughout.

---

## 8. Claim ladder — where the evidence lands (v3)

1. **Representational claim — WEAKENED TO EXPLAINED-NULL.** Strong directional associations with physics quantities exist (r = 0.12–0.29, beating random controls 7–57×), but the effective-rank analysis shows the activation manifold is a ~1.8-dimensional curve: the "features" are coordinates along geometry, not superposed concepts. The strongest association (`data_std`, r = 0.930) is a labeled run-type confound.
2. **Causal claim — REJECTED (hardened negative, honest controls).** Under matched-deletion controls (external-review C3 fix) the $E_T$ CIs exclude zero on the NEGATIVE side for SAE (−0.0173 [−0.0329, −0.0037]; cluster-robust: [−0.034, −0.003] under checkpoint-clustered resampling, R8) and for PCA at the row level (−0.0131 [−0.0268, −0.0006]) — ablating a candidate feature moves the loss LESS than ablating another active latent, the representational signature. **Hierarchy note (R8):** the SAE negative-side exclusion survives checkpoint-clustered uncertainty; the PCA exclusion is a row-level reading whose cluster CI spans zero ([−0.039, +0.008]) — recorded at that strength, and the two bases' E_T signatures are not formally distinguishable at the cluster level (consistent with R7b's inconclusive equivalence). 0/8 features survive Bonferroni *or* BH-FDR on either basis (survivor counts are per-feature sign tests — unaffected by the clustering); 0/88 controls were no-ops (diagnostic recorded). The planted-feature positive control PASSES at 9.2× its matched control, so the null is attributable to the PINN activations, not the pipeline.
3. **Causal claim v3 — GENERALIZED BEYOND SAEs.** The same battery on PCA components: 0/8 survive, same all-positive representational signature, and under matched deletion the paired PCA−SAE difference spans zero (+0.0042 [−0.0139, +0.0232]) — the bases are indistinguishable. **No feature basis (linear or sparse) carries direction-specific causal information in these activations.** The causal-abstraction interchange test independently confirms: neither PCA nor SAE alignments beat a random basis for region identity.
4. **Geometry claim — MEASURED ACROSS THE DIMENSIONAL, ARCHITECTURE, AND FEATURE-EMBEDDING BOUNDARY (H18a: the boundary is within-PINN, not PINN-vs-operator).** Local tangent rank exactly equals input dimension in all six PDE families and all widths (the provable bound, saturated); covariance PR stays low (1.14–2.51, mean 1.78 after the fresh rerun) for every tanh PINN including time-dependent (t,x) inputs and at every depth 2–6 (PR falls monotonically with depth — 2.05 → 1.15); the FNO's function-space representations have PR 6.8 (PR/W 0.106) and **there the SAE beats k-matched PCA 4.7×** — and under Fourier features a width-64 PINN's PR rises to 4.0–5.6 (PR/W 0.075) where **the same SAE beats k-matched PCA 25–56×** (mean 40.7, 3/3 seeds, H18 §5A.10). The superposition regime exists *within PINNs* exactly where the rank diagnostic predicts it; the boundary is measured on both sides, within the same task, code, and protocol. Tangent rank dissociates from covariance PR (Fourier: tangent 1, PR 5.6) — covariance rank is the regime discriminator, not manifold dimension.
5. **Operator causal claim (v3.4→3.5) — SUGGESTIVE, WEAKENED, NOT CONFIRMED; HIGH-N RESOLUTION CLOSED (H16b).** By the preregistered conjunctive rule, stage 14 fires H14b (the mixed-sign condition failed). Under matched-deletion controls, 2/8 FNO features survive Bonferroni (at 8/8 batch consistency) where every PINN basis had 0/8, with a positive $E_T$ CI. The asymmetry is real but recorded at this weaker strength (was 6/8 under the asymmetric v3.2 controls) — 2/8 vs 0/8, beats-all 66%, interchange null (§5A.7). **Stage 16 (H16) closes the causal-asymmetry thread:** the preregistered high-n battery (n=20, top-16 candidates, direction-reversal criterion) fires H16b --- 6/16 features survive Bonferroni but 0/16 satisfy the direction-reversal crossover criterion; the operator causal asymmetry thread T1 is closed (§H16 in `docs/preregistration.md`).
6. **Predictive claim — SUPPORTED WITH SCOPE, FLOOR REPOSITIONED (H19).** Conventional and SAE-augmented monitors discriminate the held-out failure mixture (AUROC 0.875 and 0.877, CIs [0.814, 0.960] / [0.817, 0.960] — the gradient arm is real since the H1 fix), while the loss-only *threshold* is near chance; overlapping CIs and P(SAE better)=0.51 do not show an SAE advantage. **Stage 19 (H19) replaces the threshold straw man with an honest loss-trajectory floor:** a loss-only trajectory logistic scores 0.786 [0.615, 0.898], closing 78.2% of the threshold→conventional gap — most of the conventional arm's apparent value was the rule, not the features (§5A.11). Label provenance is now audited per-run (2 artifact-labeled pool runs excluded; the stage-10 RD2D runs never entered training).
8. **NTK-bridge claim (v3.3) — NULL, AS PREREGISTERED.** The gradient-conflict ↔ feature-activity bridge (revision Gap 2) was preregistered (H15a/H15b) and fired H15b: 0/8 features survive Bonferroni; the best association (|ρ| = 0.578) exceeds the random-direction 95th percentile (0.494) but fails the preregistered Bonferroni criterion (p = 0.56), so no bridge exists at the registered bar; a machinery bug (duplicated step records → degenerate ρ = ±1) was caught and fixed before the verdict was read (§5A.8).
9. **Prevention claim — SUPPORTED FOR CONTROLLER MACHINERY, REVISED POSITIONING (H17a, GENERALIZATION MEASURED).** On the config-faithful protocol (H3 fix) the closed-loop controller rescues boundary starvation 0.421 → 0.0002, matching oracle (0.00023) and beating all three SOTA reweighting baselines (NTK-adaptive 0.0064; GradNorm/RBA actively harm); the monitor-source ablation proves the SAE features contribute nothing — SAE and random monitors are bit-identical. The v3.3 reading ("controller not optimization SOTA") was measured under a loop that violated the run config; both readings are recorded with their protocols. **Stage 17 (H17) generalizes the claim across the reproducible failure set:** the preregistered battery fires **H17a** — the controller wins its home class (0.00012, beating NTK 0.0044) and loses to NTK-adaptive on spectral suppression (0.335 vs 0.0036) and the RD-2D pilot (1.98 vs 1.67), never catastrophically below no-action, with a high-variance spectral cell (0.005/0.995/0.004 per seed). The controller's durable value is never-catastrophic robustness + home-class dominance + rollback + no foreknowledge of the correct reweighting — **not** per-failure SOTA (§5A.9).

**The paper this evidence supports:** *"We built and preregistered a full mechanistic-interpretability pipeline for PINN failure diagnosis — failure atlas, TopK SAEs with mandatory PCA/random/probe controls, planted-feature positive control, multi-view feature dictionary, multiple-comparison-corrected causal battery, causal-abstraction interchange battery, leakage-audited monitors with run-level CIs, and a rollback-capable closed-loop controller — and found that SAE-derived features provide no causal information beyond matched controls in this benchmark. The null is basis-independent: PCA components fail the identical battery and no candidate alignment satisfies the interchange criterion for region identity. Effective-rank analysis explains why: these activations are not in superposition (participation ratio ≈ 1.8 of 64 dimensions; local tangent rank exactly equals input dimension across eight PDE families), so sparse dictionary learning solves a problem that does not exist — and in a Fourier neural operator trained on function-space regression, where PR/W reaches 0.106, the same SAE beats k-matched PCA 4.7×. The regime boundary is measured on both sides. A conventional-signal-driven controller meaningfully reduces failure rate independently of interpretability, with NTK-adaptive weighting the stronger specialized alternative for known misweighting failures."*

**Limitations (scoped, explicit):** this does not rule out SAEs on wider PINNs, ensembles, or higher-dimensional parameterizations; the operator causal battery (stage 14) is suggestive at weakened strength — 2/8 survivors under matched-deletion controls (preregistered rule fired H14b); the operator/2D/time-dependent geometry runs are 1–5 seed pilots; the causal batteries at 11 runs/feature can only detect ≥85.7% sign-agreement effects at 80% power; the monitor result is specific to this held-out failure mixture and window protocol; gradient-conflict and collocation-starvation were stress-tested but excluded from final failure-class claims because their operational labels did not reproduce cleanly; covariance participation ratio is an empirical diagnostic, not a theorem (the tangent-rank bound is the provable statement — see `docs/theory_activation_rank.md`); the time-dependent validation values were corrected in this release (the v3.2-era 6.1/6.0 were distance-from-zero artifacts — see §5A.3) and the stage-7/12 controller comparison is protocol-dependent (both readings recorded — §7, §5A.5).

---

## Reproduction

```bash
python -m pytest tests/                                   # 171 tests, all passing
python -m experiments.run_pipeline --stages 2            # failure atlas + 10-seed stats
python -m experiments.run_pipeline --stages 3            # TopK SAEs + PCA/random baselines
python -m experiments.run_pipeline --stages 4            # multi-view dictionary + random control
python -m experiments.run_pipeline --stages 5            # causal battery: 3 controls + MC corrections + positive control
python -m experiments.run_pipeline --stages 6            # monitor suite + run-level AUROC CIs
python -m experiments.run_pipeline --stages 7            # controller + monitor-source ablation
python -m experiments.run_pipeline --stages 8            # PCA causal battery (head-to-head vs SAE)
python -m experiments.run_pipeline --stages 9            # causal abstraction (partial interchange)
python -m experiments.run_pipeline --stages 10           # 2D suite + time-dependent geometry
python -m experiments.run_pipeline --stages 11           # FNO operator regime boundary
python -m experiments.run_pipeline --stages 12           # SOTA baselines vs controller
python -m experiments.run_pipeline --stages 13           # statistical hardening
python -m experiments.run_pipeline --stages 14           # operator causal battery
```

Key artifacts: `runs/failure_atlas/seed_matrix_stats.json` · `runs/sae_models_v2/sae_stage3_summary.json` · `runs/feature_dictionary/` · `runs/causal_intervention_results.json` (incl. `multiple_comparisons`, `sign_diagnostic`, `probe_control`) · `runs/positive_control.json` · `runs/effective_rank_analysis/effective_rank_report.json` · `runs/monitor_report.json` · `runs/controller_demo/controller_comparison.json` · `runs/pca_causal_results.json` · `runs/causal_abstraction_results.json` · `runs/dimensional_boundary_expanded/dimensional_boundary_expanded_report.json` · `runs/operator_boundary/operator_boundary_report.json` · `runs/sota_baselines/sota_baseline_report.json` · `runs/statistical_hardening/analysis_report.json` · `runs/operator_causal/operator_causal_report.json`.
### 5A.12 R1 — PhysSAE head-to-head on matched checkpoints (v4.1, R1b)

Concurrent work (PhysSAE, arXiv:2609.07061) reports positive SAE-PINN alignment and spatially concentrated causal footprints. The reconciliation analysis (`docs/physSAE_reconciliation.md`) found no numerical contradiction — different layers, dictionaries, PDE regimes, and causal criteria — and preregistered R1 (v4.1, §R1) to measure which confound explains the apparent conflict. Machinery gates (penultimate extraction exactness; ReLU+L1 orthogonal-atom recovery, mean |cos| 0.977; ESF80 sanity) all passed pre-verdict.

**Design.** Burgers + Allen–Cahn retrained to the PhysSAE spec (5×128 tanh, Adam 8000 + L-BFGS, w_BC=w_IC=100, 3 seeds; converged 0.010–0.016 and 0.257–0.285 space-time rel L2 respectively), penultimate activations on the 200×100 grid, five dictionaries (their ReLU+L1 D=512 × 3 SAE seeds, our TopK, PCA, ICA, random unit directions), both metric families on the same frozen checkpoints (`experiments/r1_physSAE_head_to_head.py`, artifact `runs/r1_physSAE/r1_report.json`):

| Metric family | Finding |
|---|---|
| Concept alignment (PhysSAE-style) | max \|r\| 0.77–0.99, Z > 16 — **every basis incl. random (0.85–0.96)** |
| ESF80 concentration (vs PCA/ICA) | SAE 2.0–2.5× more concentrated — **replicates their headline** |
| ESF80 concentration (vs random) | SAE 2.0–2.3× more concentrated than random too — **generic** |
| Matched-atom negative controls | near zero everywhere (pre-registered convention) |
| E_T effect-magnitude battery | random 0/8 on all 6 runs (calibrated floor); survivors scatter without basis-specificity (ReLU+L1 0–1/8, TopK 0–2/8, PCA 1–2/8, ICA 1–2/8) |

**Preregistered verdict: R1b** — the two causal criteria dissociate. PhysSAE-style evidence replicates on matched checkpoints but is achieved equally by random bases: alignment and spatial concentration live on the geometry rungs of the level ladder (concept fields live in the activation row space; selective codes of any origin have concentrated ablation footprints at this layer). Effect-magnitude specificity is null for every basis. Both papers' claims stand at different ladder levels; the rank-collapse-with-convergence regularity was discovered independently by both programs (their §4.8 from the failure side, our width/depth sweeps from the success side). Registered caveats: our Burgers converged where theirs plateaued; our Allen–Cahn regime is milder (ε=0.05 vs 10⁻⁴). R2 (causal battery on the high-rank Fourier PINN) is the registered next step — the one regime where specificity could still emerge.

### 5A.13 R2 — the causal battery on the Fourier PINN: the compression advantage does not carry direction-specific causal specificity (v4.1, R2b)

The H18 chain measured rank → SAE-reconstruction advantage (25–56×); the third arrow — reconstruction advantage → effect-magnitude causal specificity — was untested within PINNs. R2 (preregistered §R2) ran the H16-protocol battery (top-16 candidates by activity, n=20 held-out collocation batches, matched-deletion + probe controls, one-sided amplify-vs-ablate crossover at ≥15/20) through the standard PINN SAE hook at layers.1 — the exact H18 measurement site — on the H18 Fourier checkpoints (3 seeds) with the tanh depth-3 twin as the registered low-rank control (`experiments/r2_fourier_causal.py`, artifact `runs/r2_fourier_causal/r2_report.json`). Machinery gate: the stage-5 planted world through the same hook at battery scale — PASS (cosine 0.989, 20/20). Analysis correction pre-verdict: the crossover rule applied one-sided as registered (a two-sided binomial spuriously certifies never-crossing features).

| Arm | PR (layers.1, per seed) | E_T [95% CI] | Bonferroni | Crossover ≥15/20 | Verdict |
|---|---|---|---|---|---|
| Fourier PINN (current H18 rerun; mean SAE/PCA ratio 31.3×) | 4.12 / 4.80 / 5.63 | **−30.51** [−33.22, −27.88] | **0/45** | **0/45** | **R2b** |
| Tanh control (current depth-3 twin) | 1.68–1.88 | **−0.0360** [−0.0405, −0.0315] | **9/40**, negative-side | **0/40** | **R2b** |

**The boundary remains measured on both sides with both criteria.** The current H18 rerun reaches PR 4.12–5.63 (mean 4.85) with a mean SAE/PCA reconstruction ratio of 31.3×, but the repaired R2 battery still records R2b: 0/45 Fourier Bonferroni survivors and 0/45 crossover survivors. The tanh control is also R2b, with 9/40 survivors on the negative side and 0/40 crossovers. The chain rank → reconstruction → causality therefore still has its third arrow absent: higher-rank representations improve compression without establishing direction-specific causal interpretability. The current result is a validation rerun with matched controls, not an upgrade to the causal claim.

### 5A.14 R3 — the Fourier frequency sweep: a saturating rank response with a continuously-improving compression ratio (v4.1)

R3 (preregistered §R3) ran n_freq ∈ {2,4,8,16,32,64} × 3 seeds on the fixed 1D Poisson / width-64 protocol, with PR/PCA-95/tangent per run and reconstruction vs k-matched PCA(k=8) under **both** SAE families (`experiments/r3_frequency_sweep.py`, artifact `runs/r3_frequency_sweep/r3_report.json`). Gate: PASS.

| n_freq | mean PR | ρ | PCA-95 | tangent | TopK PCA/SAE | ReLU+L1 PCA/SAE |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 2.05 | 0.032 | 3.0 | 1 | 1.2× | 3.3× |
| 4 | 1.95 | 0.031 | 3.0 | 1 | 1.7× | 6.3× |
| 8 | 4.04 | 0.063 | 6.0 | 1 | 6.0× | 23.7× |
| 16 | 4.78 | 0.075 | 6.7 | 1 | 21.0× | 63.1× |
| 32 | 4.81 | 0.075 | 7.0 | 1 | 40.7× | 125.1× |
| 64 | 4.79 | 0.075 | 7.3 | 1 | 37.1× | 136.9× |

**Reading (recorded exactly as measured).** The shape classifier fired the pre-written "non-monotone" branch (nf64's mean TopK ratio 37.1 dips below nf32's 40.7 within seed noise), but the measured structure is sharper than any pre-written extreme: (1) **rank saturates** at the width's representable ceiling — PR plateaus at ~4.8 (ρ ≈ 0.075) for n_freq ≥ 16; more frequencies than the layer can express add no covariance rank; (2) **the SAE advantage keeps climbing past the plateau** — the ratio rises 6→21→41→37× (TopK) and 24→63→125→137× (ReLU+L1) at fixed ρ, so the advantage is not a function of ρ alone: geometry is the gate, embedding richness drives the compression; (3) per-run coherence is strong (Spearman +0.87/+0.88, 18 runs); (4) tangent rank 1 at every frequency — the covariance/tangent dissociation holds across the whole sweep. Combined with R2b (causality absent at every point of the curve): the phase diagram's y-axis is a *compression* axis, not an interpretability axis.

### 5A.15 R4 — SAE-seed robustness: dictionary non-uniqueness, regime-verdict stability (v4.1)

R4 (preregistered §R4): 3 PINN seeds × 3 SAE seeds × {TopK, ReLU+L1} on the H18 n_freq=32 Fourier checkpoints, Hungarian-matched cross-seed cosine (`experiments/r4_sae_seed_robustness.py`, artifact `runs/r4_sae_seed_robustness/r4_report.json`):

| Family | PCA/SAE ratio (per PINN seed) | cross-SAE-seed cosine | verdict |
|---|---|---|---|
| TopK (k=8) | 28.7 / 28.7 / 47.1 | **0.410** | SAE > PCA in 18/18 seed-combos |
| ReLU+L1 (D=512) | 79.1 / 114.7 / 167.2 | **0.406** | SAE > PCA in 18/18 seed-combos |

**The registered dissociation is measured:** dictionaries are genuinely non-unique (matched cosine ~0.41, independently replicating PhysSAE's §4.7 ≈ 0.35 on our substrates) while the regime-level verdict is completely stable. Dictionary identity is not the unit of scientific claim; the regime is — and the H18/R3 reconstruction advantage is not a one-dictionary artifact.

### 5A.16 R5 — the within-PINN boundary replicates on Burgers (R5a, v4.1)

R5 (preregistered §R5): tanh vs Fourier (n_freq=32) on the time-dependent Burgers family, width 64/depth 3, 3 seeds, spectral-reference validation (`experiments/r5_burgers_boundary.py`, artifact `runs/r5_burgers_boundary/r5_report.json`):

| Arm | PR (per seed) | ρ | PCA-95 | tangent | PCA/SAE | rel L2 |
|---|---|---:|---:|---:|---:|---:|
| Fourier (t,x) | 15.77 / 13.99 / 15.34 | 0.22–0.25 | 22–24 | 1 | 32.7 / 30.5 / 37.8 | 0.42–0.52 |
| tanh twin | 1.62 / 1.92 / 1.97 | ~0.03 | 2 | 1 | 3.7 / 4.0 / 2.1 | 0.33–0.39 |

**R5a:** the boundary replicates on a second PDE family — and more strongly than on Poisson: the 2-d-input Fourier embedding raises the rank ceiling to PR ~15 (ρ 0.25, above the FNO's 6.8/0.106 and the 1D Fourier ceiling of ~4.8 from R3), with the SAE beating PCA 31–38× on every seed while the tanh twin stays in the low-rank envelope. Tangent rank 1 everywhere; rel L2 comparable across arms — the contrast is architectural. Honest observation recorded: the tanh-Burgers arm shows a mild advantage (2–4×) at PR ~1.8, the (t,x) structure giving even the tanh regime more exploitable structure than 1D Poisson did; recorded as-is.

### 5A.17 R6 — intervention dose-response: no signed causal channel in any regime; the reconstructive signature is dose-symmetric and control-matched (v4.2)

R6 (preregistered §R6, registered 2026-09-11 before implementation) converts the two-point causal criteria (ablate α=0 / amplify α=1.5) into full dose-response curves: α ∈ {−2, −1, 0, 0.5, 1.5, 2} — including feature inversion (α<0) — with **dose-matched matched-deletion controls** (the closest-mean-activity non-target atom at the same dose; two pre-verdict corrections are recorded in the preregistration: the control-matching fix and the inert-curve guard, both made before any verdict was read). Substrates: the R2/H18 frozen checkpoints (Fourier 3 seeds + tanh depth-3 twins), both bases (TopK SAE k=8 exp=4 and PCA k=8), plus the FNO stage-14 substrate (deterministic retrain, PR 6.8) (`experiments/r6_dose_response.py`, artifact `runs/r6_dose_response/r6_report.json`).

**Machinery gate (the planted feature in its dose-response form): PASS** — planted cosine 0.989; |Δ| monotone in |α−1| (0.045 → 0.043 → 0.020 → 0.005 → 0.005 → 0.020); target above the corrected control at every dose; anchor-dose sensitivity 4.6×/5.5× the control floor at α=0/α=2. The gate's own correction is recorded pre-verdict: the planted readout is a *quadratic* channel, so a causal-by-construction feature has same-sign endpoints — the sign-flip subcriterion tested a property of signed-linear readouts, not of causality, and was corrected to anchor-dose sensitivity before any real-substrate verdict.

| Arm / basis | R6a (signed channel) | R6b-ctrl-flat (quadratic channel) | R6b-ctrl-matched (reconstructive) | R6c (null / inert) | same-sign(0 vs 2) |
|---|---:|---:|---:|---:|---:|
| Fourier SAE (PR 4.0–5.6) | **0/24** | 6 | 18 | 0 | 1.00 |
| Fourier PCA | **0/24** | 6 | 18 | 0 | 1.00 |
| Tanh control SAE (PR ~1.4) | **0/24** | 2 | 22 | 0 | 1.00 |
| Tanh control PCA | 2/24* | 11 | 11 | 0 | 0.75 |
| FNO SAE (PR 6.8) | **0/8** | 3 | 5 | 0 | 1.00 |

**Recorded reading (pre-written outcome 2, with a registered scope annotation).** No feature in any high-rank regime — where the SAE reconstruction advantage lives (Fourier SAE/PCA, FNO) — shows a signed causal channel: R6a = 0 everywhere, same-sign fraction 1.00; the intervention response is dose-symmetric (positive at both α=0 and α=2, the equal-displacement anchors), the reconstructive signature, and the corrected control curves match it where spectra are non-degenerate. The two-point criteria's null (R2b, H16b) is confirmed at curve level, and the earlier explanation of *why* the two-point crossover returned null is now measured: the response curve has no mechanistic (signed) shape to detect. The control-matched dominance of ctrl-flat features in the Fourier arm (margins 1.5–3.6×, vs the planted control's 67×) confirms these are not planted-like channels. *\*Scope annotation (recorded as-measured): the two tanh-PCA R6a verdicts are shape-only classifications on inert-scale components (max |Δ| ≈ 1e-6 against the arm's O(1) leading effects — a linear small-signal response any nonzero component exhibits near α=1); the R6a class is shape-only by registration; nowhere, at any magnitude, does a signed channel co-occur with the high-rank regime.*

**Notable convergent observation:** the FNO dose-response's ctrl-flat (quadratic-channel) features are 173 and 225 — the *same two features* that survived the stage-14 Bonferroni battery (2/8). The two-point criterion and the curve criterion agree on which operator features carry the strongest target-vs-control effect; what the curves add is that their channel is quadratic (dose-symmetric), not signed — consistent with the H16b finding that they fail the direction-reversal criterion.

### 5A.18 R8 — hierarchical analysis: the core nulls are cluster-robust; one row-level reading does not survive (v4.2, R8b)

R8 (preregistered §R8 before implementation) measures the pseudoreplication structure the review flagged: the stage-5/8 batteries' 88 evaluations nest as 8 candidate features within each of 11 trained models — they are not 88 independent observations (`scripts/hierarchical_analysis.py`, artifact `runs/hierarchical_analysis/hierarchical_report.json`).

| Statistic | Value |
|---|---|
| ICC (within-checkpoint clustering) | 0.192 → design effect 2.34 → n_eff = 37.6 of 88 rows |
| Paired SAE−PCA difference, cluster 95% CI | +0.0042 [−0.0261, +0.0309] (naive [−0.0154, +0.0239]; SE inflation 1.46×) |
| SAE mean E_T, cluster 95% CI | **[−0.0342, −0.0031] — negative-side survives** |
| PCA mean E_T, cluster 95% CI | [−0.0393, +0.0080] — **spans zero** (row-level CI did not) |
| MixedLM intercept, 95% CI | +0.0042 [−0.0261, +0.0345] |
| R7+ power at δ=0.01 (80% / 90%) | **163 / 226 checkpoints** (s_c = 0.0513) |

**Recorded verdict: R8b** — the pre-written outcome-2 rule fired. The core nulls are **hierarchy-robust**: the paired SAE−PCA difference remains indistinguishable from zero (cluster CI and mixed-model CI agree), and the SAE basis's negative-side E_T signature survives checkpoint-clustered resampling. What does not survive: **the PCA battery's negative-side exclusion** — a row-level reading (CI [−0.0268, −0.0006]) whose cluster CI spans zero. Per the pre-written no-silent-absorption rule, the affected claim is reworded everywhere (§8 claim 2 carries the hierarchy note); the two bases' E_T signatures are consequently not formally distinguishable from each other at the cluster level — consistent with R7b's inconclusive equivalence. The primary endpoint — 0/8 MC-corrected survivors on both bases — is unaffected (per-feature sign tests, not mean-CI readings). The review's pseudoreplication objection is now answered with measurement rather than argument: naive CIs are annotated with the 1.46× inflation factor wherever the row-level reading is cited, and the R7+ replication's preregistered N is exact: 163 checkpoints for 80% power at δ=0.01.

### 5A.19 R9 — the within-PINN boundary replicates on reaction–diffusion: three-family external validity (v4.2, R9a)

R9 (preregistered §R9 before implementation; one pre-run machinery fix recorded — the first smoke hit the degenerate exact≡0 configuration, the same bug class the fresh campaign fixed, corrected to the non-degenerate `forcing=1` spec before any full run) transplanted the R5 protocol to the steady-stiff 1D reaction–diffusion family (ε=0.01, μ=1, manufactured reference): tanh vs Fourier (n_freq=32), width 64/depth 3, 3 seeds (`experiments/r9_rd_boundary.py`, artifact `runs/r9_rd_boundary/r9_report.json`):

| Arm | PR (per seed) | ρ | PCA-95 | tangent | PCA/SAE | rel L2 |
|---|---|---:|---:|---:|---:|---:|
| Fourier | 6.01 / 4.26 / 5.04 | 0.067–0.094 | 8 | 1 | 32.8 / 28.5 / 32.8 | ≤0.001 |
| tanh twin | 2.03 / 1.80 / 1.71 | 0.027–0.032 | 2 | 1 | 0.9 / 0.7 / 0.5 | 0.001–0.002 |

**R9a:** the boundary replicates on the third family — the Fourier arm crosses the registered move-bar (mean PR 5.10 > 3.0) above the tanh twin (1.85), and the SAE beats k-matched PCA on every seed (28.5–32.8×) while the tanh twin stays low-rank with PCA ahead. Tangent rank 1 everywhere; the tanh arm converges (rel L2 ~0.001), so the contrast is architectural. **The within-PINN boundary now has three-family external validity: steady-linear (Poisson, R3/H18), time-dependent-nonlinear (Burgers, R5), and steady-stiff (reaction–diffusion, R9).**

### 5A.20 R10 — geometry statistics gate but do not continuously predict the compression advantage (v4.2, R10c-with-refinement)

R10 (preregistered §R10 before implementation; analysis-only over committed H18/R3/R5/R9 artifacts, 33 runs across 11 arms; one pre-run machinery fix recorded — the first collection dropped R3's nested reconstruction field and was corrected before analysis) asked whether the participation ratio is a *predictive* variable for the SAE-over-PCA advantage or merely descriptive (`scripts/geometry_predictors.py`, artifact `runs/geometry_predictors/geometry_predictors_report.json`):

| Statistic | Spearman ρ (arm-clustered 95% CI) | leave-one-arm-out CV R² |
|---|---|---:|
| Participation ratio | **+0.826 [+0.531, +0.906]** | −2.60 |
| Stable rank | +0.656 [+0.368, +0.789] | −0.17 |
| PCA-95 components | +0.820 [+0.446, +0.889] | −2.64 |
| PR/width (ρ) | +0.826 [+0.549, +0.903] | −2.60 |

**R10c, refined:** every rank-family statistic correlates strongly (all cluster CIs exclude zero) — the geometry association is real and statistic-robust. But no single second-moment statistic *continuously* predicts the advantage's magnitude (every univariate model fails leave-one-arm-out CV; the R3 plateau spans 6–137× at fixed ρ). The honest synthesis: **the PR family is a validated GATE — the binary low/high-rank boundary predicts where the SAE advantage appears — but not a sufficient continuous predictor; the residual is embedding structure beyond the covariance spectrum.** The paper's ρ>3 operational bar stands as a regime gate; no claim that the advantage is a continuous function of PR alone is supported or made. This refines R3's record and sharpens the review's "what explains the residual" question into registered future work (non-second-moment geometry statistics).

### 5A.21 R7+ — current power-upgraded equivalence validation (R7+c)

R7+ (preregistered §R7+ after R8's power calculation) was rerun after the intervention-protocol changes: 20 new boundary-starvation seeds were evaluated through the stage-5/8 batteries with reconstruction-only baselines, and the current report contains 21 combined checkpoints (`experiments/r7plus_equivalence.py`, artifact `runs/r7plus_equivalence/r7plus_report.json`):

| Quantity | Current baseline | Combined 21 (R7+) |
|---|---:|---:|
| Grand mean paired difference | −0.01012 | **−0.02281** |
| Cluster SD | — | **0.02693** |
| Cluster 90% CI | — | **[−0.03235, −0.01374]** |
| TOST p (δ=0.01) | — | **0.9793** |
| Achieved power | — | **0.52** |

**R7+c (current validation):** the combined cluster 90% CI lies entirely below the −δ boundary, so the preregistered outcome-3 rule establishes **non-equivalence** at the stated margin. This supersedes the earlier intermediate R7+b record for the current artifact set. It does not establish that either basis is mechanistically causal; it only says that the current SAE−PCA causal-strength difference is distinguishable from the registered equivalence band under this rerun.
