# Mechanistic Interpretability for Physics-Informed Neural Networks (PINNs)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-orange.svg)](https://pytorch.org/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Tests: see workflow runs](https://img.shields.io/badge/tests-see%20workflow%20runs-lightgrey.svg)](tests/)
[![Software quality](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/software-quality.yml/badge.svg)](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/software-quality.yml)
[![Scientific regression](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/scientific-regression.yml/badge.svg)](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/scientific-regression.yml)
[![Evidence integrity](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/evidence-integrity.yml/badge.svg)](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/evidence-integrity.yml)
[![Publication](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/publication.yml/badge.svg)](https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability/actions/workflows/publication.yml)

A GPU-accelerated research framework for analyzing, monitoring, and intervening on optimization failure modes in Physics-Informed Neural Networks (PINNs) via Sparse Autoencoders (SAEs), causal counterfactuals, causal-abstraction interchange interventions, early-warning monitors, and closed-loop adaptive control, plus a Fourier Neural Operator (FNO) positive control that locates the regime where SAE methodology does work.

> **R15.6 submission branch.** This branch (`submission/ieee-tai-ready`) prepares the IEEE
> Transactions on Artificial Intelligence submission. The corrected manuscript source is
> [`paper/submission_candidate/`](paper/submission_candidate/); the frozen research candidate is
> commit `5ee2390`; the technical-review distributions are archived under `R15_release/` outside
> this repository. Supported reproduction is **P0–P3 only** (see
> [`docs/R15_6_submission_release.md`](docs/R15_6_submission_release.md)).

---

## Manuscripts and reproduction entry points

This repository supports two separate studies. They share code and
infrastructure, but they have different protocols, evidence tiers and
manuscript sources; neither is the evidence base for the other.

| Manuscript | Status | Source | Evidence map | Verify / regenerate |
| --- | --- | --- | --- | --- |
| **R15 fidelity/DAS** — *Physical and Counterfactual Fidelity of Distributed Causal Interventions in Physics-Informed Neural Networks* | Current journal draft (R15.4); R15.5.3 audit complete; **R15.5.4 complete** — IEEE TAI selected, anonymized master at [`paper/r15_tai_submission/`](paper/r15_tai_submission/) (10 pages, 31 verified references; PRs #6, #11, #12); repo-wide prose humanization merged at `57bf10b` (PR #8); 9-page variants archived at `6dbcae9` (PR #13); R15.5.5 external review not started; not submitted | [`paper/r15_fidelity/`](paper/r15_fidelity/) | [`evidence_matrix.csv`](paper/r15_fidelity/evidence_matrix.csv), [`run_inventory.json`](paper/r15_fidelity/run_inventory.json) | `python scripts/inventory_r15_runs.py`; `python scripts/generate_r15_tables.py`; build steps in the [R15 README](paper/r15_fidelity/README.md) |
| **v4.3 SAE/PCA** — *When Sparse Features Become Mechanistic: Representation Geometry and Causal Interpretability in Physics-Informed Neural Networks* | Frozen publication campaign | [`paper/main.tex`](paper/main.tex) | [`RESULTS.md`](RESULTS.md), [`docs/experiment_matrix.md`](docs/experiment_matrix.md) | `bash scripts/reproduce_main_results.sh` |

The R15 manuscript is the fidelity/DAS study. The v4.3 SAE/PCA campaign
described below is a separate paper; it is not the evidence base for the R15
claims and should not be read as one. The full claim-to-artifact mapping,
frozen commits and known exclusions are in
[`docs/paper_repository_map.md`](docs/paper_repository_map.md). The last
verified public merge is `6dbcae9` (PR #13; the citation-correction merge
`7593bc9` was its base); run `git rev-parse origin/main` for the live tip. The
R15 evidence snapshot is `aa2c62f`, and the reviewed release-identity candidate
was `ddf4c28`.

---

## Key Features

- **GPU-Native Core Architecture (`pinn/`)**: Reusable `PINNTrainer`, named layer activations, parameter count utilities, Xavier/Kaiming initializations, and Random Fourier Feature Embeddings ($x \mapsto [\sin(Bx), \cos(Bx)]$).
- **Unified PDE Specification Engine (`pinn/pdes.py`)**: **Poisson 1D**, **Advection 1D**, **Reaction-Diffusion 1D**, **Poisson 2D**, **Advection-Diffusion 2D**, **Reaction-Diffusion 2D**, **viscous Burgers (t,x)**, and **Allen-Cahn (t,x)**, with manufactured solutions, stable integrating-factor reference solvers, enforced initial conditions, and boundary residual computations.
- **Neural Operator Module (`operators/`)**: Dependency-free **FNO1d** (spectral convolutions, named block states) and a parametric **Green's-function regression** dataset, the high-rank positive control for the regime-boundary experiment.
- **Sparse Autoencoder Feature Discovery (`sae/`)**: TopK and legacy ReLU+L1 SAEs with activation normalization, decoder unit-norm enforcement, dead-feature tracking, run-level splits, PCA/random baselines, and cross-seed feature matching.
- **Leakage-Free Causal Interventions (`interventions/`)**: Forward-hook intervention engine with targeted, reconstruction-only, activity-matched, matched-deletion, random-direction, and supervised probe controls; explicit projection/intervention/total loss decomposition; quantitative Causal Strength ($E_T$) and Specificity ($S_{\text{spec}}$) metrics; **PCA causal battery** (`pca_battery.py`) mirroring the SAE protocol component-for-component; and **partial interchange interventions** (`interchange.py`) implementing the causal-abstraction criterion of Geiger et al. 2021/2022.
- **Early-Warning Failure Monitoring (`monitoring/`)**: Past-only sliding window trajectory feature extractors with strict `leakage_audit` verification, threshold degradation alarms, and logistic early-warning classifiers.
- **Closed-Loop Adaptive PINN Controller (`controller/`)**: Deterministic state-machine controller ($\text{IDLE} \rightarrow \text{WARNING} \rightarrow \text{CONFIRMED} \rightarrow \text{COOLDOWN} \rightarrow \text{IDLE}$; the bounded action fires on CONFIRMED entry) with 4 corrective action handlers (lambda rebalance and gradnorm rebalance act on the loss; the resample/fourier triggers are signals consumed by the training loop), rollback, and a measured monitor-source ablation.
- **Failure Atlas & Physics-Feature Dictionary (`analysis/`)**: Automated taxonomy indexing, annotated physics latent features, effective rank / participation ratio / local tangent rank analysis, statistical hardening (power analysis, Bayesian posteriors, threshold sensitivity), and activation-manifold visualizations.
- **SOTA Optimization Baselines (`experiments/sota_baselines.py`)**: GradNorm, NTK-adaptive weighting, and RBA residual attention for comparison against the controller.

## Fresh validation rerun (2026-10-25)

The full stages 1–15 pipeline and the protocol-dependent R2, R6, equivalence,
and R7+ follow-ups were regenerated on the CPU-only checkout. The current
artifact ledger is [`docs/fresh_pipeline_rerun_2026-10-25.md`](docs/fresh_pipeline_rerun_2026-10-25.md).
The rerun is a validation record, not a silent replacement of the frozen
publication campaign.

- Stage 5 SAE causal battery: 0/8 Bonferroni and 0/8 BH-FDR survivors; the
  current $E_T$ CI spans zero.
- Stage 8 PCA causal battery: 0/8 Bonferroni and 0/8 BH-FDR survivors; the
  current $E_T$ CI spans zero.
- Stage 14 operator battery: 3/8 Bonferroni and 3/8 BH-FDR survivors, but the
  artifact still records H14b rather than a confirmed causal mechanism.
- R2 Fourier follow-up: R2b with 0/45 Bonferroni survivors and 0 crossover
  survivors; the tanh control is also R2b.
- R7+ replication: current artifact records R7+c (non-equivalence at the
  registered margin), replacing the earlier intermediate R7+b record for the
  regenerated artifact set.
- Prospective statistical/control audit: the frozen campaign is unchanged;
  synthetic calibration records the max-control sign test as conservative
  under an exchangeable target-vs-three-controls null (0.0% rejection in
  2,000 trials), while sign-flip randomization is used only for a
  sign-exchangeable null (5.4% rejection). See
  [`docs/preregistration_statistical_audit_2026-10-25.md`](docs/preregistration_statistical_audit_2026-10-25.md)
  and the separate report under `runs/statistical_calibration/`.
- Verification: the rerun receipt records **201 tests passed**; the checkout at
  that rerun had **208 tests passing**, with results grounding still passing and
  the frozen manifest/checksum metadata unchanged.

## Published Evidence (v4.3 frozen campaign)

The claim is that **when** sparse feature representations support mechanistic interpretation is a measurable function of representational geometry, and that the boundary runs *inside* the PINN family, not between PINNs and operators. All numbers are read from committed artifacts (regenerate with `scripts/reproduce_main_results.sh`; machine-checked by `scripts/check_results_grounded.py` in CI):

1. **SAE causal criterion null (stage 5, honest controls):** no tested feature satisfied the preregistered direction-specific causal criterion: $E_T$ = −0.0173, 95% CI [−0.0329, −0.0037]; ablating a candidate feature moves the loss *less* than ablating another active latent (matched-deletion controls); 0/8 features survive Bonferroni or BH-FDR; planted-feature positive control passes (cosine 0.989, 9.2× its matched control).
2. **PCA causal criterion null (stage 8):** the identical battery on PCA components: 0/8 survive, paired PCA−SAE difference spans zero. No feature basis, linear or sparse, satisfies the direction-specific causal criterion in the low-rank regime.
3. **Causal abstraction null (stage 9):** neither PCA nor SAE alignments beat a random basis in partial interchange interventions for region identity.
4. **Geometry (stages 3/10 + H18):** local tangent rank exactly equals input dimension across all eight PDE families and widths 16–512 (the provable bound, saturated); covariance PR 1.14–2.51, and **depth lowers it further** (2.05 → 1.15, depths 2–6). PINN activations are not in superposition.
5. **The boundary is WITHIN PINNs (stage 18, H18a):** a Fourier-feature PINN (width 64, n_freq=32) on the same 1D Poisson task reaches activation PR 4.0–5.6 (FNO neighborhood: 6.8) and there **the same TopK SAE beats k-matched PCA 25–56×** (3/3 seeds). Tangent rank stays 1 everywhere; covariance rank is the regime discriminator, dissociated from manifold dimension. The preregistered rank diagnostic predicted which runs would flip.
6. **Operator regime (stages 11/14/16):** FNO PR 6.8, SAE beats k-matched PCA 4.7× (reconstruction); the operator causal-asymmetry thread is closed at H16b (6/16 Bonferroni, 0/16 direction-reversal); the boundary's causal side rests on R2.
7. **PhysSAE reconciliation (v4.1, R1 — R1b):** on matched-architecture checkpoints (5×128, their training spec, 3 seeds), PhysSAE-style evidence replicates but is *generic*: concept alignment appears for every basis including random directions (max |r| 0.85–0.96); SAE ablation footprints are 2.0–2.5× more concentrated than PCA/ICA, and equally more concentrated than random directions; no basis satisfied our preregistered direction-specific causal criterion (random at the 0/8 chance floor on all 6 runs, so the battery is calibrated). The causal criteria dissociate; both programs independently discovered the rank-collapse-with-convergence regularity. The side-by-side basis × criteria matrix is `runs/r1_physSAE/reconciliation_table.json` (regenerate with `python scripts/r1_reconciliation_table.py`). See `docs/physSAE_reconciliation.md`.
8. **Dose-response null (v4.2, R6):** across the full intervention grid α ∈ {−2…2} with dose-matched closest-activity controls, **no feature in any high-rank regime shows a signed causal channel** (Fourier SAE/PCA 0/24; FNO 0/8): the response is dose-symmetric (the reconstructive signature) and the controls match it; the planted-feature gate (whose own quadratic-channel correction is part of the record) separates at 67× where real features reach 1.5–3.6×. The two-point criteria's null is confirmed at curve level and the reason the crossover test returned null is now measured: the curve has no signed shape to detect.
9. **Statistical closure (v4.3, R7/R8/R7+):** preregistered TOST equivalence testing records the SAE−PCA difference as **inconclusive at δ=0.01** (point estimate inside the margin, CI straddling; equivalence formally *not* established; never conflated with "no difference detected"); hierarchical analysis answers the pseudoreplication objection with measurement: ICC 0.19, effective n 37.6/88, SE inflation 1.46×; **the core nulls are cluster-robust, one row-level reading (PCA's negative-side CI) does not survive clustering and is reworded everywhere**. The power-upgraded replication (R7+, 20 new seeds through the identical batteries, 31 combined checkpoints) stays inconclusive at 0.38 achieved power, **and shows the difference's sign is not stable across replication** (both readings sub-margin). Formal equivalence remains unestablished at this n; the R7+ full-power extension (163 checkpoints) is a registered statistical follow-up, not required for the core experimental conclusions.
10. **Three-family external validity (v4.3, R9 + R5):** the within-PINN boundary replicates on reaction–diffusion (Fourier PR 4.3–6.0 vs tanh twin ~1.8; SAE beats PCA 28.5–32.8× every seed) as it did on Burgers and Poisson: steady-linear, time-dependent-nonlinear, and steady-stiff families all show the same geometry→compression boundary.
11. **Geometry gates but does not continuously predict (v4.3, R10):** every rank statistic correlates with the SAE-over-PCA advantage (Spearman 0.66–0.83, cluster CIs exclude zero) but none predicts its magnitude continuously (leave-one-arm-out CV R² all negative); **the PR family is a validated gate, not a continuous predictor**; the residual is embedding structure beyond the covariance spectrum.
12. **Engineering results (stages 6/7/12 + H17/H19):** conventional monitor AUROC 0.875, but the honest loss-trajectory floor reaches 0.786 (H19: much of the apparent margin was the rule, not the features); controller rescues boundary starvation to oracle level, **wins its home class** (0.00012 vs NTK 0.0044), never degrades catastrophically across the three-failure battery, and loses to NTK-adaptive elsewhere (H17: robustness, not per-failure SOTA). SAE features are inert cargo throughout.

See [RESULTS.md](RESULTS.md) for the complete evidence, preregistered hypotheses (`docs/preregistration.md`), and limitations. For what is verified end-to-end right now versus in-flight, see [PROJECT_STATUS.md](PROJECT_STATUS.md). For the executed 29-issue external review (every fix, re-run, and the errata for numbers that moved), see [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md).

### The whole project in two minutes

```
PINNs
  ↓  RQ1: What geometry do their hidden representations develop?
Low-rank tanh: PR 1.14–2.51, tangent rank = input dim, depth lowers PR
High-rank Fourier: PR 4.0–5.6 within the same task (H18); Burgers 14–16 (R5)
  ↓  RQ2: When does sparse decomposition beat linear baselines?
Low-rank → SAE ≈ PCA (≈1×; the SAE loses ~50× at the tanh extreme)
High-rank → SAE ≫ PCA (25–56× on Fourier PINNs; 31–38× on Burgers; 4.7× on FNO)
  ↓  RQ3: Does better sparse decomposition imply a causal mechanism?
No: matched-deletion E_T batteries are null in every regime (stages 5/8,
H16b, R2b) — 0 features pass Bonferroni + direction-reversal anywhere
  ↓  RQ4: What happens when the causal hypothesis fails? (R6)
Dose-response curves α ∈ {−2..2}: the response is dose-symmetric
(energetic/reconstructive), controls match it, no signed channel exists
in any regime at any magnitude — the null's *shape* is now measured
  ↓
CONCLUSION: representation geometry gates sparse COMPRESSION (rank →
SAE-over-PCA), but compression and physical alignment do not by
themselves establish direction-specific causal mechanisms under the
preregistered criteria. "When sparse features become mechanistic"
remains an open boundary — mapped on both sides, closed nowhere.
```

The supporting results (H17 controller robustness, H19 monitoring floor)
show the engineering payoff of failure-aware control. The SAE-feature
claims stay separate; they are secondary contributions and not part of
the causal chain above.

---

## Research status (v4.3.1 — frozen publication campaign; validation rerun 2026-10-25)

**Core findings:**

1. PINN representation geometry separates low- and high-rank regimes across three PDE families.
2. High-rank regimes show large SAE-over-PCA reconstruction advantages (25–56× on Fourier PINNs, 31–38× on Burgers, 28.5–32.8× on reaction–diffusion).
3. Rank statistics identify the compression regime but do not continuously predict compression advantage (validated gate, not a continuous predictor).
4. No tested feature satisfied the preregistered direction-specific causal criterion in any evaluated regime.
5. SAE–PCA causal-strength equivalence is formally unestablished at the current sample size; the observed difference is statistically indistinguishable from zero and changes sign across replication.
6. The principal causal null survives checkpoint-clustered resampling; the PCA negative-side exclusion does not; reworded per pre-written rule.

**Verification (current checkout):** 345 tests passed CPU-only (344 passed + 1 skipped with CUDA) · 33/33 checksums · grounding check passed. The 201-test receipt in the validation-rerun section above is the historical 2026-10-25 record, not the current tree's count. The test denominator is in [`publication/test_denominator.md`](publication/test_denominator.md).

---

## Framework Architecture

```
                               ┌─────────────────────────┐
                               │   PINN Trainer (CUDA)   │
                               └────────────┬────────────┘
                                            │ Forward Pass
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                                 Intervention Engine                                  │
│  ┌────────────────────┐      ┌─────────────────────────┐     ┌────────────────────┐  │
│  │   Layer Activation │ ───► │  Sparse Autoencoder     │ ──► │ Modified Activation│  │
│  │   h_l = σ(W_l x)   │      │  z = ReLU(W_e h + b_e)  │     │ h' = W_d z' + b_d  │  │
│  └────────────────────┘      └─────────────────────────┘     └────────────────────┘  │
└───────────────────────────────────────────┬──────────────────────────────────────────┘
                                            │ Log Metrics & Trajectories
                                            ▼
                               ┌─────────────────────────┐
                               │  Past-Only Monitor      │
                               │  (Leakage Audit Passed) │
                               └────────────┬────────────┘
                                            │ Alarm Score
                                            ▼
                               ┌─────────────────────────┐
                               │  Closed-Loop Controller │
                               │  State Machine          │
                               └────────────┬────────────┘
                                            │ Bounded Corrective Action
                                            ▼
                               ┌─────────────────────────┐
                               │  Adaptive PINN Rescue   │
                               └─────────────────────────┘
```

---

## Experimental Qualification Summary

All core modules have been validated across a matrix of baseline and failure-inducing configurations on CUDA GPU (fresh-campaign values from `runs/<config>/metrics.jsonl`; 10-seed statistics with CIs in `runs/failure_atlas/seed_matrix_stats.json`):

| Configuration | PDE Family | Key Parameters | Rel $L_2$ Error | Status / Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **`poisson_baseline`** | Poisson 1D | Standard weights, Xavier init | **0.00069** | **Converged** Clean solution |
| **`advection_baseline`** | Advection 1D | Standard weights | **0.0011** | **Converged** |
| **`reaction_diffusion_baseline`** | Reaction-Diffusion 1D | $\mu{=}1, f{=}1, \varepsilon{=}0.01$ | **0.0015** | **Converged** (stiff BL) |
| **`failure_boundary_starvation`** | Poisson 1D | $\lambda_{\text{pde}}=100, \lambda_{\text{bc}}=0.01$ | **0.70** (seed matrix: 2.31 ± 1.59) | **Failed** BC error dominates |
| **`failure_gradient_conflict`** | Poisson 1D | High LR ($\eta = 0.1$) | **1.0** (labels not seed-reproducible → excluded from class claims) | **Failed** Severe gradient oscillation |
| **`failure_spectral_suppression`** | Poisson 1D | Narrow net, source $= 50$ | **0.108** (seed matrix: 0.395 ± 0.114) | **Failed** High-frequency aliasing |
| **`failure_collocation_starvation`**| Poisson 1D | $N_i = 8$ interior points | **0.036** | **Stalled** Insufficient sampling |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/shamiquekhan/PINN-Mechanistic-Interpretability.git
cd PINN-Mechanistic-Interpretability
pip install -r requirements.txt
```

### 2. Run Test Suite

```bash
CUDA_VISIBLE_DEVICES="" pytest tests/ -q
```
*(The current suite contains 345 tests CPU-only; with CUDA available, 344 pass and one CUDA-specific test skips. The 196-test figure in older campaign notes is historical. See [publication/test_denominator.md](publication/test_denominator.md).)*

### 3. Launch End-to-End Master Research Pipeline

```bash
python -m experiments.run_pipeline              # all 15 stages
python -m experiments.run_pipeline --stages 5   # any subset, e.g. the causal battery
```

Reproducibility wrappers (see [docs/reproducibility.md](docs/reproducibility.md)):

```bash
bash scripts/run_smoke_test.sh           # CPU sanity: tests + short train + geometry (< 5 min)
bash scripts/reproduce_main_results.sh   # stages 2–15 from committed artifacts + headline verification
bash scripts/generate_figures.sh         # all publication figures from runs/ JSONs
bash scripts/generate_tables.sh          # LaTeX tables into paper/tables/
```
This automatically executes:
1. Training PINNs across all baseline & failure configurations.
2. Indexing the Failure Atlas (`runs/failure_atlas/failure_atlas_index.json`).
3. Training TopK Sparse Autoencoders with PCA, random, and seed-replica baselines (`runs/sae_models_v2/`).
4. Building the Physics-Feature Dictionary (`runs/feature_dictionary/physics_feature_dictionary.md`).
5. Computing Causal Intervention & Specificity scores + planted-feature positive control.
6. Training & evaluating Early-Warning Monitors.
7. Demonstrating Closed-Loop Controller rescue + monitor-source ablation.
8. **PCA causal battery** — head-to-head vs SAE (`runs/pca_causal_results.json`).
9. **Causal-abstraction partial interchanges** — PCA/SAE/random alignments (`runs/causal_abstraction_results.json`).
10. **Dimensional boundary** — 2D + time-dependent PDE geometry (`runs/dimensional_boundary_expanded/`).
11. **Operator regime boundary** — FNO on Green's-function regression (`runs/operator_boundary/`).
12. **SOTA baselines** — GradNorm / NTK-adaptive / RBA vs controller (`runs/sota_baselines/`).
13. **Statistical hardening** — power, Bayesian posterior, threshold sensitivity (`runs/statistical_hardening/`).
14. **Operator causal battery** — the 3-control causal protocol + interchange on FNO block states, completing the regime-boundary claim at reconstruction level (`runs/operator_causal/`). **Stage 16 (H16)** closes the causal-asymmetry thread: high-n battery (n=20, direction-reversal criterion) fires H16b: 6/16 Bonferroni survivors, 0/16 direction-reversal survivors (`runs/operator_highn/`).
15. **NTK conflict↔SAE bridge** — the preregistered correlational bridge between Wang-et-al. gradient conflict and feature-specific SAE activity (revision Gap 2; recorded null) (`runs/ntk_bridge/`).
16. **Operator causal asymmetry, high n** — the direction-reversal battery on FNO block states; H16b closed thread T1 (`runs/operator_highn/`).
17. **Controller failure battery** — H17a: robustness across three failure classes, not per-failure SOTA (`runs/controller_failure_battery/`).
18. **Architecture boundary** — H18a: Fourier PINN PR 4.0–5.6, SAE beats PCA 25–56×, superposition *within PINNs* (`runs/architecture_boundary/`).
19. **Monitor label provenance audit** — H19: honest trajectory floor 0.786; threshold floor was a straw man (`runs/monitor_audit/`).
20. **R1 — PhysSAE head-to-head**: preregistered reconciliation on matched checkpoints; their evidence is generic (R1b) (`runs/r1_physSAE/`).
21. **R2 — causal battery on the Fourier PINN**: the third arrow does not close; superposition necessary but not sufficient (R2b) (`runs/r2_fourier_causal/`).
22. **R3 — frequency sweep**: the dose-response curve; rank saturates, compression keeps climbing (`runs/r3_frequency_sweep/`).
23. **R4 — SAE-seed robustness**: dictionaries non-unique (cosine 0.41), verdicts stable 18/18 (`runs/r4_sae_seed_robustness/`).
24. **R5 — Burgers boundary**: R5a, the boundary replicates on a time-dependent family (`runs/r5_burgers_boundary/`).
25. **R6 — intervention dose-response**: the causal criteria at curve level, no signed channel in any regime; dose-symmetric reconstructive signature, controls matched (`runs/r6_dose_response/`).
26. **R7 — equivalence test**: preregistered TOST on the SAE−PCA head-to-head, inconclusive at δ=0.01 (point estimate inside the margin, CI straddling; equivalence formally *not* established at this n; recorded so "no difference detected" is never conflated with "equivalence shown") (`runs/equivalence_test/`).

Stages 1–15 run through `experiments/run_pipeline.py`; stages 16–19 and R1–R5 have dedicated preregistered drivers (see the experiments tree below).

---

## Repository Structure

```
.
├── pinn/                     # GPU-Native PINN Core
│   ├── model.py              # MLP, FourierEmbedding, named layers
│   ├── pdes.py               # Poisson 1D/2D, Advection, RD 1D, AD-2D, RD-2D, Burgers, Allen-Cahn
│   ├── trainer.py            # Reusable PINNTrainer with hooks & per-loss gradients
│   ├── config.py             # Validated Pydantic v2 configuration schemas
│   ├── activations.py        # ActivationLogger & probe point recorder
│   ├── diagnostics.py        # Residual & spectral diagnostic utilities
│   └── gradients.py          # Gradient norm & cosine similarity trackers
├── operators/                # Neural Operator Module (v3)
│   └── fno.py                # FNO1d (spectral conv) + Green's-function dataset
├── sae/                      # Sparse Autoencoder Module
│   ├── model.py              # Overcomplete SparseAutoencoder with L1 & dead-feature tracking
│   ├── dataset.py            # Run-partitioned ActivationDataset
│   ├── train.py              # Training loop, PCA baseline, & hyperparameter sweep
│   └── features.py           # Feature statistics, metric association, & Hungarian matching
├── interventions/            # Causal Intervention Engine
│   ├── engine.py             # SAEInterventionHook implementing 8 causal modes
│   ├── causal.py             # Counterfactual runner, causal scoring (E_T, S_spec), MC corrections
│   ├── pca_battery.py        # PCA-component causal battery (mirrors SAE protocol)
│   ├── interchange.py        # Partial interchange interventions (causal abstraction)
│   └── causal_abstraction.py # CausalModel container + alignment primitives
├── monitoring/               # Early-Warning Failure Monitoring
│   ├── features.py           # Past-only sliding window trajectory features & leakage audit
│   └── models.py             # ThresholdMonitor & LogisticMonitor early warning classifiers
├── controller/               # Closed-Loop Adaptive PINN Controller
│   ├── state_machine.py      # Deterministic state machine controller
│   └── actions.py            # 4 corrective action handlers (BC reweight, GradNorm, Resample, Fourier)
├── analysis/                 # Diagnostic & Reporting Tools
│   ├── activation_manifold.py # Tangent-rank and PCA manifold diagnostics
│   ├── effective_rank.py     # Participation-ratio / stable-rank analysis
│   ├── pca_interpretability.py # PCA basis + component interventions
│   ├── statistical_hardening.py # Power analysis, Bayesian posterior, threshold sensitivity
│   ├── failure_atlas.py      # Quantitative Failure Atlas aggregator & indexer
│   ├── feature_dictionary.py # Physics-Feature Dictionary markdown reporter
│   └── evaluate.py           # Evaluation script for completed runs
├── configs/                  # Experiment Config Files (YAML)
├── experiments/              # Execution Scripts
│   ├── train.py              # Single experiment trainer
│   ├── qualification.py      # Seed matrix qualification gate runner
│   ├── width_scaling.py      # PR/tangent-rank width follow-up
│   ├── dimensional_boundary_expanded.py # 2D suite + time-dependent geometry (v3)
│   ├── operator_boundary.py  # FNO regime-boundary experiment (v3)
│   ├── sota_baselines.py     # GradNorm / NTK-adaptive / RBA baselines (v3)
│   ├── pca_causal.py         # PCA causal battery driver (v3)
│   ├── causal_abstraction.py # Interchange battery driver (v3)
│   ├── positive_control.py   # Planted-feature pipeline sanity
│   ├── operator_causal.py    # Operator causal battery (stage 14)
│   ├── ntk_bridge.py        # NTK conflict ↔ SAE activity bridge (stage 15)
│   ├── operator_highn.py    # High-n direction-reversal battery (stage 16 / H16)
│   ├── controller_failure_battery.py # Controller generalization battery (stage 17 / H17)
│   ├── architecture_boundary.py # Fourier/depth rank probe (stage 18 / H18)
│   ├── monitor_label_audit.py # Monitor label provenance audit (stage 19 / H19)
│   ├── r1_physSAE_head_to_head.py # PhysSAE reconciliation head-to-head (R1)
│   ├── r2_fourier_causal.py # Causal battery on the Fourier PINN (R2)
│   ├── r3_frequency_sweep.py # Fourier frequency dose-response (R3)
│   ├── r4_sae_seed_robustness.py # SAE-seed robustness, Hungarian matching (R4)
│   ├── r5_burgers_boundary.py # Within-PINN boundary on Burgers (R5)
│   └── run_pipeline.py       # Master end-to-end research campaign (stages 1–15)
├── tests/                    # Unit-test suite (345 tests)
│   └── unit/
├── docs/
│   ├── theory_activation_rank.md # Tangent-rank bound + corrected covariance discussion
│   ├── preregistration.md    # Preregistered hypotheses & outcomes (H1–H19, R1–R5)
│   ├── physSAE_reconciliation.md # Concurrent-work reconciliation + the level ladder
│   ├── final_claim_ladder_v4.md # The binding claim wording + evidence chains
│   ├── paper_draft.md        # Historical v3 draft skeleton (superseded by paper/)
│   └── data_card.md          # Benchmark data card
├── figures/                  # Publication figure scripts (read runs/ JSONs only)
│   ├── _common.py            #   shared artifact-loading + style helpers
│   ├── figure_01..10_*.py    #   one script per paper figure
│   └── generated/            #   PNG output (git-ignored)
├── scripts/                  # User-facing reproducibility commands
│   ├── setup_env.sh          #   pinned venv setup (requirements.lock)
│   ├── run_smoke_test.sh     #   CPU smoke: tests + 60-step train + geometry
│   ├── run_full_pipeline.sh  #   full 15-stage campaign (~6 GPU-hours)
│   ├── reproduce_main_results.sh  # stages 2–15 + headline verification
│   ├── generate_figures.sh   #   all publication figures
│   └── generate_tables.{sh,py}  # LaTeX tables from artifacts
├── paper/                    # Submission artifact (LaTeX)
│   ├── main.tex, references.bib, README.md
│   ├── tables/               #   GENERATED — do not hand-edit
│   ├── figures/, supplementary/
├── data/
│   ├── README.md, manifest.json, checksums.sha256   # artifact provenance + SHA256
├── .github/workflows/        # CI: software-quality, scientific-regression, evidence-integrity, publication
├── Dockerfile                # Pinned reproducible environment
├── LICENSE                   # CC BY 4.0
├── CITATION.cff              # Machine-readable citation metadata
├── CHANGELOG.md              # Research + code evolution (v1 → v4)
├── ROADMAP.md                # Completed / Planned / Future
├── CONTRIBUTING.md, SECURITY.md, CODE_OF_CONDUCT.md
├── ARCHITECTURE.md           # In-depth architectural design specifications
├── DOCUMENTATION.md          # API & pipeline documentation
├── requirements.txt          # Minimum Python dependencies
└── requirements.lock         # Fully pinned reference environment
```

### Key documentation

| Document | Purpose |
|---|---|
| [RESULTS.md](RESULTS.md) | The evidence: every claim with numbers, CIs, and limitations |
| [docs/preregistration.md](docs/preregistration.md) | All hypotheses + decision rules (H1–H19, R1–R5), written before running |
| [docs/physSAE_reconciliation.md](docs/physSAE_reconciliation.md) | Concurrent-work reconciliation, confound decomposition, level ladder |
| [docs/final_claim_ladder_v4.md](docs/final_claim_ladder_v4.md) | Binding claim wording + evidence chains + the L1–L5 interpretability ladder |
| [docs/experiment_matrix.md](docs/experiment_matrix.md) | Claim → hypothesis → command → artifact → figure map |
| [docs/reproducibility.md](docs/reproducibility.md) | Environment, seeds, nondeterminism, expected outputs |
| [docs/reproducibility_checklist.md](docs/reproducibility_checklist.md) | Fresh-environment verification protocol |
| [docs/theory_activation_rank.md](docs/theory_activation_rank.md) | Provable tangent-rank bound + corrected covariance discussion |
| [docs/failure_taxonomy.md](docs/failure_taxonomy.md) | Operational failure-mode definitions |
| [docs/glossary.md](docs/glossary.md) | Terminology used throughout |
| [docs/data_card.md](docs/data_card.md) | Benchmark provenance, intended use, limitations |
| [docs/paper_draft.md](docs/paper_draft.md) | Working manuscript draft |
| [runs/README.md](runs/README.md) | Artifact layout: raw vs derived vs authoritative |

---

## License

This project is licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**. See the [LICENSE](LICENSE) file for details. Citation metadata: [CITATION.cff](CITATION.cff).

---

## R11 extension — causal physical subspaces (registered 2026-12-07)

The frozen v4.3 claim set above tests *unsupervised* causal bases (PCA, SAE).
R11 is a separately registered extension that asks the constructive question
left open by those nulls: does a parameter-conditioned PINN contain a
causally interchangeable subspace for a physical parameter, and can an
intervention-trained alignment recover it when reconstruction-trained bases
do not?

- Protocol: `docs/r11_preregistration.md`
- Causal model: `docs/r11_causal_model.md`
- Data card: `docs/r11_data_card.md`
- Code: `causal_alignment/`, `experiments/r11_das_pinn.py`,
  `experiments/r11_das_synthetic.py`
- Artifacts: `runs/r11_causal_alignment/`
- Manuscript plan: `docs/r11_manuscript_plan.md`
- Evidence ledger: `publication/`
- Completion checklist: `docs/r11_completion.md`
- R12 fidelity: `docs/r12_results.md`, `docs/r12_completion.md`

R11 does not silently replace any stage-5/8/R7 artifact. Its results are
reported as a separate campaign with their own parameter-instance splits,
matched random controls, and a matched no-swap negative control.

**Confirmatory pattern (12 runs: 2 PDEs x 2 architectures x 3 seeds).** The
intervention-trained subspace is strongly recoverable in the clean Poisson
family: across all six Poisson runs DAS beats the matched random basis, PCA,
SAE and the linear probe, with low cross-initialisation subspace distance and
a failing no-swap control. In the viscous Burgers family the pattern is
cell-dependent: DAS usually beats the reconstruction bases, but the advantage
over the matched random basis and the no-swap specificity gate is not
consistently established, and one tanh seed shows high alignment instability.
The strict overall conjunction therefore records R11b; the scientific unit is
the cell, and the full table is in `runs/r11_causal_alignment/RESULTS.md`.
For the reconstruction diagnostic, SAE reconstruction error is about
0.02 to 0.04 and the linear probe reaches
$R^2$ about 0.996 to 0.9998, yet their counterfactual field errors remain
2x to 8x DAS in the Poisson cells.

A post-confirmatory Allen-Cahn extension (three Fourier seeds, validation
error 4.6-8.2%) is a null family (DAS 0.052 vs random 0.054; all three R11b),
so the Poisson positive result is not universal. A representative
rowspace/nullspace audit finds the learned subspace mostly inside the stacked
per-example Jacobian rowspace and the effect survives rowspace projection;
the linear-nullspace illusion does not explain the result. Exploratory
$k$ and layer sweeps are stable at $k=1,2$ and layers 0/1/2, and fail the
stability bar at $k=4,8$. A post-confirmatory replication with two new seeds
per cell reproduces the cell pattern (Poisson 4/4 R11a, Burgers 4/4 R11b),
and a clean-room worktree reproduces the Poisson tanh seed 7 result exactly.
These are pilot-scale results, not a full-power replication.

R12 fidelity follow-up: a direct source-parameter forward pass and an
activation-distribution audit show that DAS matches the field-level
counterfactual but not the derivative-level physics. The DAS field residual
is 3.864 vs 0.042 for the direct swap in Poisson and 0.889 vs 0.244 in
Burgers, and the intervention moves off the natural activation manifold. The
defensible claim is a field-level parameter counterfactual, not a fully
faithful physical mechanism. See `docs/r12_results.md`.

R13 autograd/fidelity audit: the derivative path passes full-donor, no-swap,
synthetic-analytic and finite-difference checks in all three families. The
R12 PDE-residual gap is therefore genuine, not an autograd artifact: with a
coupled source branch the Poisson residual is 4.564 vs 0.042 direct,
Burgers 0.736 vs 0.244, and Allen-Cahn 0.054 vs 0.045. Field agreement is
1-7%, but derivative agreement degrades with order (u_xx 6-24%); Burgers is
the worst. Calibrated distribution excess is largest in Poisson. A
distribution-regularized DAS pilot shows a field/residual/distribution
trade-off but is not yet a selected method. See `docs/r13_results.md`.

R14.4 cross-PDE replication complete: Burgers positive (H1+H2), Poisson
trade-off (PDE improves 5/5 but below the 10% threshold; field non-inferiority
fails), Allen-Cahn neutral (sub-1% PDE change, field unchanged). Families are
not pooled and no universal winner is claimed. See
`docs/r14_4_cross_pde_analysis.md`. R15.4 release-readiness package complete:
9-page manuscript, six figures, nine generated tables, supplementary data,
evidence/data maps, review audit, solver/control tables and dependency/licence
provenance. Post-review release-identity consolidation merged at `ccd18c01`
(PR #3); the release-record consistency update merged at `4cad501` (PR #4);
the post-PR-#4 record merged at `83ff04c` (PR #5); R15.5.4 selected IEEE TAI
and added the anonymized master at
[`paper/r15_tai_submission/`](paper/r15_tai_submission/) (PR #6, `d286f1a`).
A repo-wide prose humanization pass merged at `57bf10b` (PR #8). The TAI
bibliography was audited and expanded to 31 verified references (PRs #11–#12),
and the three supplied 9-page variants were archived with hashes (PR #13).
Draft not yet submitted; R15.5.5 external review remains.

R15.2/R15.3 full manuscript draft and structured review complete: 8-page IEEE
TAI draft with six generated figures and seven tables; review audit lists
camera-ready items only. See `paper/r15_fidelity/` and
`docs/r15_reviewer_audit.md`.

R15.1 results/figures pipeline complete: 6 figures, 7 generated tables and 6
supplementary CSVs produced from raw artifacts; manuscript compiles (8 pages).
See `paper/r15_fidelity/`.

R15.0 evidence audit and separate IEEE TAI manuscript setup:
`paper/r15_fidelity/` (306 runs verified, 20-claim evidence matrix, generated
tables, compiles). The frozen v4.3 paper is untouched.

R15 evidence synthesis for a new fidelity manuscript is available in
`docs/r15_publication_synthesis.md` (the frozen v4.3 SAE/PINN paper is not
modified).

R14.6a derivative-aware DAS replication: strong differential gain (median
u_xx -43.2%, 6/6) and PDE gain (-21.2%), but field non-inferiority fails
(median +0.0047); the combined derivative+physics objective is not justified.
See `docs/r14_6_derivative_results.md`.

R14.7 architecture/layer generalization: the Poisson trade-off is
architecture-robust (Fourier vs tanh); the Burgers PDE benefit appears at
layers 0/1/2 with field within margin; Burgers/tanh checkpoints were excluded
by the quality gate. See `docs/r14_7_architecture_layer.md`.

R14.5 N=6 replication: Burgers remains a success (median PDE -11.45%, sign p=0.03125, strict 0.0015 field margin now passes), Poisson remains a trade-off, Allen-Cahn remains neutral. See `docs/r14_5_results.md`.

R14.2 Burgers independent-checkpoint replication (5 frozen PINN checkpoints,
3 nested alignment inits): PDE reweighting passes physical-consistency H1
(median PDE -12.7%, 5/5 checkpoints), field non-inferiority H2 (median
field -0.0005, CI upper +0.0019 <= 0.003) and secondary differential H3
(u_xx -9.6%); the PDE-off ablation removes the gain. Overall SUCCESS. See
`docs/r14_burgers_replication.md`.

R14.0 independent-replication protocol: pre-registered, audit-only. Reuses
locked coordinate sets and the R13 normalization; the inferential unit is the
independently trained PINN checkpoint, with three nested alignment
initializations. 13 existing checkpoints audited (all reusable; Allen-Cahn
seeds 11/22 missing). No training or alignment run was executed. Burgers pilot
vs matched results reconciled (not pooled). See `docs/r14_protocol.md`,
`docs/r14_checkpoint_quality_protocol.md` and
`docs/r13_burgers_result_reconciliation.md`.

R13.5.3.2b/c matched replications: Burgers PDE reweighting (lambda_P=0.01)
improves locked-test field, PDE residual and u_xx on all three alignment
initializations; Allen-Cahn is neutral. BC/IC alignment gradients are ~6 orders
of magnitude weaker than the field gradient, so those penalties are omitted.
Poisson (pilot protocol) remains a PDE/field trade-off. The empirical effect is
PDE reweighting, not a universal physics-aware win.

R13.5.3.2 physics-aware DAS pilot: Poisson shows a PDE/field trade-off;
Burgers is promising at lambda_P=0.01 but single-initialization; Allen-Cahn is
neutral; BC/IC penalties are inactive at the tested scale.

R13.5.3.1 physics-aware DAS implementation: separate PDE/BC/IC components,
exact Standard reproduction, fixed normalization, explicit graph-preserving
source capture, and tests. No pilot or weight sweep was launched.

R13.5.2 distribution-aware DAS pilot: a conditional MMD penalty reduces
distribution distance and the Poisson PDE residual at modest field cost, but
in Burgers and Allen-Cahn it collapses derivative fidelity (u_xx about 0.73
versus 0.23 and 0.07). Distribution and differential fidelity trade off.

R13.5.1 derivative-aware DAS pilot: derivative fidelity improves in all three
families across three alignment initializations, but field error rises
modestly in Poisson/Burgers and the per-example PDE residual worsens in
Burgers/Allen-Cahn. It is a trade-off, not a universal win.

R13.5.0 residual reconciliation: the three Poisson values (2.477, 3.864,
4.564) are reproduced exactly under one canonical evaluator. The difference
is aligner initialization (init 0 vs init 2) plus detached vs coupled source,
not a metric error. Future comparisons use the median initialization and state
the source path. See `docs/r13_residual_reconciliation.md`.
