# Script and experiment inventory

**Baseline:** `689ca28` (R15.4 camera-ready validation)
**Post-WP1 review:** `6bd50b7` (submission branch `research/r15-submission`)
**Audit branch:** `research/repository-audit`
**Mode:** read-only static inventory. No script was executed, edited or moved
for this document.

The baseline inventory below is frozen at `689ca28`. Post-WP1 additions are
listed separately in §3.1 and are not folded into the baseline counts.

## 1. Scope and method

This inventory covers the two executable composition layers:

- `scripts/` — operator-facing drivers, generators, gates, audits and campaign
  analyses (75 files, 8,124 lines).
- `experiments/` — the v3 stage pipeline, framework batteries and R1-R14
  campaign runners (47 files, 13,916 lines).

Reference counts (`D/T/S/CI`) were computed by scanning every tracked text
file at the baseline for the module stem or, for generic names such as
`train.py`, the exact filename. `D` = docs and root status documents,
`T` = `tests/`, `S` = other files under `scripts/`, `CI` = `.github/`.
Manuscript references were also checked but are not shown separately. The
four audit documents are excluded from the counts so that they do not cite
themselves.

`Writes` is a static heuristic: the file contains a write primitive
(`write_text`, `json.dump`, `torch.save`, `to_csv`, `open(..., "w")`,
`shutil.copy/move`, or `subprocess`). It means “can write”, not “always
writes”. `Status` is assigned from the filename prefix and an explicit
canonical list; `campaign/R14` means campaign-specific tooling, not
necessarily frozen evidence.

## 2. Summary

| Metric | `scripts/` | `experiments/` |
| --- | ---: | ---: |
| Files | 75 | 47 |
| Lines | 8,124 | 13,916 |
| Write-capable | 54 | 46 |
| No reference anywhere | 33 | 7 |
| Referenced only by other scripts | 4 | 4 |
| Referenced from tests | 6 | 9 |
| Referenced from CI | 2 | 0 |

The test layer contains 38 files, 4,237 lines and 290 test functions at the
baseline. It collects 297 tests: 296 pass and one is skipped on a CUDA-capable
host (`test_external_review_fixes.py`, silent-downgrade path not reachable).
At `6bd50b7` the submission branch has 39 files and 305 test functions,
collecting 312 tests: **311 passed, 1 skipped**. The 15 added tests cover
R15.5.0 integrity and device handling.

**Canonical entry points**

| Entry point | Purpose |
| --- | --- |
| `scripts/run_full_pipeline.sh` | Full 15-stage retraining campaign (~6 GPU-hours) |
| `scripts/reproduce_main_results.sh` | Re-run stages 2-15 from committed artifacts |
| `scripts/run_smoke_test.sh` | CPU smoke test: unit tests + short training + geometry |
| `scripts/setup_env.sh` | Reproducible environment setup |
| `scripts/check_research_env.sh` | Non-destructive environment check |
| `scripts/generate_figures.sh` | Regenerate all v4.3 publication figures |
| `scripts/generate_tables.sh` | Regenerate all v4.3 publication tables |
| `scripts/check_results_grounded.py` | Results-to-artifact integrity gate |
| `scripts/final_repo_audit.py` | Repository integrity audit (33 checks) |
| `scripts/check_r{11,12,13,14,15}_grounded.py` | Per-campaign grounding gates |
| `scripts/run_r15_identity_controls.py` | Evaluation-only 108-control R15.5.0 runner (post-WP1) |
| `scripts/check_r15_identity_controls.py` | Read-only R15.5.0 integrity verifier (post-WP1) |

## 3. Complete inventory

`Role` is the first non-empty line of the module docstring (or the first
comment line for shell scripts), truncated for the table. `Status` groups are
defined in §1.

### Scripts (`scripts/`)

| Script | Lines | Role | D/T/S/CI | Writes | Status |
| --- | ---: | --- | --- | --- | --- |
| `scripts/aggregate_prospective_pilot.py` | 65 | Aggregate raw direct-arm pilot rows into checkpoint-level rho rows. | 1/0/0/0 | yes | analysis |
| `scripts/analyze_r14_6.py` | 154 | R14.6a analysis: derivative-aware DAS vs Standard on Burgers. | 0/1/0/0 | yes | campaign/R14 |
| `scripts/analyze_r14_7.py` | 77 | R14.7 analysis: architecture variant and intervention-layer sensitivity. | 0/1/0/0 | yes | campaign/R14 |
| `scripts/analyze_r14_burgers.py` | 358 | R14.2 checkpoint-level analysis for the Burgers replication. | 0/1/0/0 | yes | campaign/R14 |
| `scripts/analyze_r14_cross_pde.py` | 177 | Consolidate R14 family analyses and update the prospective power analysis. | 0/1/0/0 | yes | campaign/R14 |
| `scripts/analyze_r14_family.py` | 338 | Checkpoint-level analysis for any R14.4 family (Poisson / Allen-Cahn). | 0/1/1/0 | yes | campaign/R14 |
| `scripts/analyze_r14_robustness.py` | 110 | R14.4 robustness summary: baseline-residual correlation, field-margin | 0/0/0/0 | yes | campaign/R14 |
| `scripts/audit_r14_4_readiness.py` | 163 | R14.4.0 read-only cross-PDE readiness audit. | 0/0/0/0 | yes | gate/R14 |
| `scripts/audit_r14_7_readiness.py` | 101 | R14.7 readiness audit: architecture variants and intervention layers. | 0/0/0/0 | yes | gate/R14 |
| `scripts/audit_r14_checkpoints.py` | 211 | R14.0 read-only audit of existing R11 PINN checkpoints. | 1/0/0/0 | yes | gate/R14 |
| `scripts/audit_r14_repository_state.py` | 109 | R14.0 read-only repository-state audit. | 0/0/0/0 | yes | gate/R14 |
| `scripts/build_prospective_power_plan.py` | 67 | Build the registered pilot-to-confirmatory power-plan artifact. | 1/0/0/0 | yes | analysis |
| `scripts/calibrate_causal_statistic.py` | 32 | Run the separately preregistered synthetic causal-statistic audit. | 2/0/0/0 | yes | analysis |
| `scripts/capture_environment.py` | 57 | Capture the experiment environment as machine-readable JSON. | 1/0/0/0 | yes | tooling |
| `scripts/check_dependency_licences.py` | 50 | Record the runtime dependency versions used for the R15 package. | 0/0/0/0 | yes | gate |
| `scripts/check_r11_grounded.py` | 117 | Grounding checks for the R11 causal-alignment campaign. | 3/0/0/0 | no | gate/R11 |
| `scripts/check_r12_grounded.py` | 59 | Grounding checks for the R12 fidelity block. | 3/0/0/0 | no | gate/R12 |
| `scripts/check_r13_grounded.py` | 139 | Grounding checks for the R13 physics-fidelity audit. | 2/0/0/0 | no | gate/R13 |
| `scripts/check_r14_grounded.py` | 169 | Grounding gate for the R14.2/R14.4 replications. | 1/0/0/0 | no | gate/R14 |
| `scripts/check_r15_grounded.py` | 66 | Grounding gate for the R15.1 results/figures package. | 0/0/0/0 | no | gate/R15 |
| `scripts/check_research_env.sh` | 38 | Non-destructive research-environment check. | 1/0/0/0 | no | canonical |
| `scripts/check_results_grounded.py` | 304 | Results-integrity check: every quantitative claim in the results-bearing | 7/0/2/2 | no | canonical |
| `scripts/distribution_r13_replication.py` | 136 | Activation-distribution secondary endpoints for the R13.5.3.2 replications. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/distribution_r14.py` | 145 | Secondary activation-distribution endpoints for the R14.2 replications. | 0/0/0/0 | yes | campaign/R14 |
| `scripts/equivalence_test.py` | 260 | R7: TOST equivalence testing of the basis-independence null (v4.2). | 9/1/1/0 | yes | analysis |
| `scripts/final_repo_audit.py` | 254 | Repository integrity audit for the PINN Mechanistic Interpretability project. | 4/0/0/1 | yes | canonical |
| `scripts/generate_expected_headlines.py` | 58 | C1 fix companion: regenerate runs/expected_headlines.json from the | 2/0/0/0 | yes | generator |
| `scripts/generate_figures.sh` | 15 | Generate all publication figures from the committed runs/ artifacts. | 7/0/1/0 | no | canonical |
| `scripts/generate_r11_figures.py` | 59 | Generate R11 figures from committed cell-table JSON. | 0/0/0/0 | no | generator/R11 |
| `scripts/generate_r11_tables.py` | 145 | Generate the R11 manuscript tables directly from committed JSON artifacts. | 1/0/0/0 | yes | generator/R11 |
| `scripts/generate_r12_tables.py` | 67 | Generate R12 fidelity tables from committed JSON artifacts. | 0/0/0/0 | yes | generator/R12 |
| `scripts/generate_r13_tables.py` | 51 | Generate R13 derivative-fidelity and autograd tables. | 0/0/0/0 | yes | generator/R13 |
| `scripts/generate_r15_supplementary.py` | 160 | R15.1: generate supplementary CSVs from raw R14 artifacts. | 0/0/0/0 | yes | generator/R15 |
| `scripts/generate_r15_tables.py` | 272 | R15.0/R15.1: generate LaTeX tables from raw R14 artifacts. | 1/0/0/0 | yes | generator/R15 |
| `scripts/generate_tables.py` | 250 | Generate LaTeX publication tables directly from runs/ artifacts. | 9/0/2/0 | yes | canonical |
| `scripts/generate_tables.sh` | 12 | Generate LaTeX publication tables from the committed runs/ artifacts. | 9/0/1/0 | no | canonical |
| `scripts/geometry_predictors.py` | 221 | R10: geometry predictors of the sparse-compression advantage (v4.2). | 7/0/1/0 | yes | analysis |
| `scripts/hierarchical_analysis.py` | 229 | R8: hierarchical statistical analysis of the causal nulls (v4.2). | 7/0/1/0 | yes | analysis |
| `scripts/inventory_r15_runs.py` | 100 | R15.0: derive the manuscript run inventory from raw R14 artifacts. | 1/0/0/0 | yes | campaign/R15 |
| `scripts/make_r15_figures.py` | 261 | R15.1: generate the six main figures from committed artifacts. | 0/0/0/0 | no | generator/R15 |
| `scripts/r11_allen_cahn_report.py` | 42 | Summarize the post-confirmatory Allen-Cahn extension. | 0/0/0/0 | yes | campaign/R11 |
| `scripts/r11_cleanroom_repro.sh` | 30 | Clean-checkout reproduction of one R11 cell and the synthetic gate. | 1/0/0/0 | no | campaign/R11 |
| `scripts/r11_compare_reports.py` | 43 | Compare a clean-room R11 report with the committed confirmatory report. | 0/0/1/0 | yes | campaign/R11 |
| `scripts/r11_fair_control.py` | 84 | Re-evaluate the no-swap negative control with matched initialisations. | 1/0/0/0 | yes | campaign/R11 |
| `scripts/r11_paths.py` | 27 | Shared path filters for R11 artifacts. | 0/0/5/0 | no | campaign/R11 |
| `scripts/r11_reconstruction_diagnostics.py` | 117 | Post-hoc reconstruction diagnostics for the R11 activation banks. | 0/0/0/0 | yes | campaign/R11 |
| `scripts/r11_replication_report.py` | 55 | Compare confirmatory and tagged replication cells. | 0/0/0/0 | yes | campaign/R11 |
| `scripts/r11_rowspace_audit.py` | 196 | Rowspace / nullspace audit for R11 DAS subspaces. | 0/0/0/0 | yes | campaign/R11 |
| `scripts/r1_reconciliation_table.py` | 192 | R1b reconciliation table — the watertight basis x criteria matrix. | 5/0/0/0 | yes | campaign/R1-R9 |
| `scripts/reconstruct_r13_pilot_coords.py` | 70 | Reconstruct and hash the coordinate draws used by the R13.5.3.2 Burgers pilot. | 1/0/0/0 | yes | campaign/R13 |
| `scripts/reeval_r13_bc_ic.py` | 84 | Deterministic BC/IC re-evaluation of the R13.5.3.2b/c saved aligners. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/refresh_r13_checksums.py` | 31 | Refresh the R13 physics-fidelity checksums and manifest file list. | 0/0/0/0 | yes | maintenance/R13 |
| `scripts/refresh_r14_checksums.py` | 34 | Refresh checksums and manifest for runs/r14_replication. | 0/0/0/0 | yes | maintenance/R14 |
| `scripts/reproduce_main_results.sh` | 90 | Reproduce the main published results (stages 2-15) from the committed | 5/0/1/0 | no | canonical |
| `scripts/run_full_pipeline.sh` | 19 | Full 15-stage research campaign. Heavy: ~6 GPU-hours on a 4 GB GPU | 3/0/0/0 | no | canonical |
| `scripts/run_r11_ablation.sh` | 23 | R11 exploratory ablations: subspace dimension k and alignment layer. | 0/0/0/0 | no | driver/R11 |
| `scripts/run_r11_allen_cahn.sh` | 21 | R11 post-confirmatory Allen-Cahn extension. | 0/0/0/0 | no | driver/R11 |
| `scripts/run_r11_campaign.sh` | 50 | R11 confirmatory campaign driver. | 1/0/0/0 | no | driver/R11 |
| `scripts/run_r11_replication.sh` | 24 | Post-confirmatory replication: two new PINN seeds per cell, tagged _repl. | 0/0/0/0 | no | driver/R11 |
| `scripts/run_r12_fidelity.sh` | 13 | R12 fidelity block: direct-input baseline, distribution audit, path sweep. | 0/0/0/0 | no | driver/R12 |
| `scripts/run_smoke_test.sh` | 47 | Fast CPU smoke test: unit tests + short training run + geometry analysis. | 5/0/0/0 | yes | canonical |
| `scripts/setup_env.sh` | 48 | Create a reproducible environment for the PINN-MI framework. | 1/0/0/0 | no | canonical |
| `scripts/summarize_r11.py` | 120 | Render the R11 campaign summary from committed JSON artifacts. | 1/0/0/0 | yes | campaign/R11 |
| `scripts/summarize_r12.py` | 84 | Render the R12 fidelity summary from committed JSON artifacts. | 0/0/1/0 | yes | campaign/R12 |
| `scripts/summarize_r13.py` | 89 | Render the R13 audit summary from committed JSON artifacts. | 0/0/2/0 | yes | campaign/R13 |
| `scripts/summarize_r13_allen.py` | 79 | Summarize the R13.5.3.2c Allen-Cahn replication. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/summarize_r13_burgers.py` | 79 | Summarize the R13.5.3.2b Burgers replication. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/summarize_r13_consolidated.py` | 155 | Consolidated R13.5.3.2 comparison across families. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/summarize_r13_derivative.py` | 71 | Summarize the R13.5.1 derivative-DAS pilot across initializations. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/summarize_r13_distribution.py` | 86 | Summarize the R13.5.2 distribution-DAS pilot. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/summarize_r13_physics.py` | 70 | Summarize the R13.5.3.2 physics-aware DAS pilot. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/summarize_r13_poisson.py` | 79 | Summarize the R13.5.3.2d Poisson replication. | 0/0/0/0 | yes | campaign/R13 |
| `scripts/verify_r13_replication_frozen.py` | 72 | Direct evidence that the R13.5.3.2b/c replication kept the PINN frozen. | 0/0/0/0 | yes | gate/R13 |
| `scripts/write_experiment_manifest.py` | 69 | Write a provenance manifest for one experiment artifact. | 1/0/0/0 | yes | provenance |
| `scripts/write_r13_replication_manifest.py` | 75 | Write a shared per-family manifest for the R13.5.3.2b/c/d replications. | 0/0/0/0 | yes | provenance/R13 |

### Experiments (`experiments/`)

| Experiment | Lines | Role | D/T/S/CI | Writes | Status |
| --- | ---: | --- | --- | --- | --- |
| `experiments/__init__.py` | 0 |  | 0/0/0/0 | no | package |
| `experiments/architecture_boundary.py` | 378 | Stage 18: Scope boundary probe — Fourier-feature PINN + depth (H18). | 12/0/1/0 | yes | framework |
| `experiments/causal_abstraction.py` | 206 | Stage 9: Causal-abstraction battery — do ANY candidate alignments satisfy | 3/1/0/0 | yes | framework |
| `experiments/controller_failure_battery.py` | 500 | Stage 17: Controller Failure Battery — generalization across failure classes (H17). | 8/0/0/0 | yes | framework |
| `experiments/dimensional_boundary.py` | 116 | Run a small 2D Poisson effective-rank boundary matrix. | 2/0/0/0 | yes | framework |
| `experiments/dimensional_boundary_expanded.py` | 197 | Dimensional boundary experiments for the expanded PDE suite (Phase 9A/9B). | 10/0/1/0 | yes | framework |
| `experiments/monitor_label_audit.py` | 327 | Stage 19: Monitor label provenance audit (H19). | 7/0/0/0 | yes | framework |
| `experiments/ntk_bridge.py` | 366 | Stage 15: NTK gradient-conflict <-> SAE feature-activity bridge. | 10/1/3/0 | yes | framework |
| `experiments/operator_boundary.py` | 274 | Regime-boundary experiment: does the FNO live in the superposition regime? | 10/0/4/0 | yes | framework |
| `experiments/operator_causal.py` | 322 | Stage 14: Operator causal battery — complete the regime boundary. | 13/0/4/0 | yes | framework |
| `experiments/operator_highn.py` | 229 | Stage 16: H16 — operator causal asymmetry at high n (v3.5). | 6/0/0/0 | yes | framework |
| `experiments/pca_causal.py` | 181 | Stage 8: PCA causal battery — the 'what works instead' head-to-head. | 3/0/0/0 | yes | framework |
| `experiments/positive_control.py` | 341 | Positive control for the causal-intervention pipeline (v2.1 hardening). | 10/1/2/0 | yes | framework |
| `experiments/qualification.py` | 216 | Run 10-seed matrix for qualification gate and benchmark reporting. | 11/0/0/0 | yes | framework |
| `experiments/r11_das_pinn.py` | 721 | R11: causal-subspace recovery in frozen, parameter-conditioned PINNs. | 4/1/16/0 | yes | campaign/R11 |
| `experiments/r11_das_synthetic.py` | 350 | R11 synthetic validation: can DAS recover a planted causal subspace? | 2/0/1/0 | yes | campaign/R11 |
| `experiments/r12_distribution_audit.py` | 205 | R12.2: activation-distribution audit for R11 DAS interventions. | 1/0/1/0 | yes | campaign/R12 |
| `experiments/r12_input_counterfactuals.py` | 382 | R12.1: direct input-side counterfactual baseline for R11 DAS interventions. | 1/0/1/0 | yes | campaign/R12 |
| `experiments/r12_intervention_path.py` | 162 | R12.3: intervention-strength path for a DAS subspace. | 1/0/1/0 | yes | campaign/R12 |
| `experiments/r12_parameter_sensitivity.py` | 57 | R12.6: reference parameter sensitivity and curvature. | 0/0/0/0 | yes | campaign/R12 |
| `experiments/r12_solver_validation.py` | 56 | R12.4: reference-solver convergence check. | 0/0/0/0 | yes | campaign/R12 |
| `experiments/r13_allen_cahn_replication.py` | 94 | R13.5.3.2c matched Allen-Cahn replication with disjoint coordinate sets. | 3/0/0/0 | yes | campaign/R13 |
| `experiments/r13_autograd_audit.py` | 331 | R13.1: autograd and derivative-integrity audit. | 0/0/1/0 | yes | campaign/R13 |
| `experiments/r13_bc_ic_gradient_audit.py` | 180 | R13.5.3.2b BC/IC gradient audit for Burgers. | 0/0/0/0 | yes | campaign/R13 |
| `experiments/r13_burgers_replication.py` | 94 | R13.5.3.2b matched Burgers replication with disjoint coordinate sets. | 3/0/0/0 | yes | campaign/R13 |
| `experiments/r13_cl_das.py` | 219 | R13.4 PILOT: distribution-regularized DAS. | 0/0/0/0 | yes | campaign/R13 |
| `experiments/r13_derivative_das.py` | 219 | R13.5.1: derivative-aware DAS. | 3/1/0/0 | yes | campaign/R13 |
| `experiments/r13_distribution_calibration.py` | 154 | R13.2: calibrated activation-distribution audit. | 0/0/1/0 | yes | campaign/R13 |
| `experiments/r13_distribution_das.py` | 231 | R13.5.2: distribution-aware DAS. | 3/1/0/0 | yes | campaign/R13 |
| `experiments/r13_physics_das.py` | 318 | R13.5.3.1 physics-aware DAS runner (implementation; no training executed). | 2/0/2/0 | yes | campaign/R13 |
| `experiments/r13_poisson_replication.py` | 94 | R13.5.3.2d matched Poisson replication with disjoint coordinate sets. | 0/0/0/0 | yes | campaign/R13 |
| `experiments/r13_random_control.py` | 99 | Matched random-alignment control for R13.5.1 derivative metrics. | 0/0/0/0 | yes | campaign/R13 |
| `experiments/r13_residual_reconciliation.py` | 212 | R13.5.0: reconcile the three Poisson residual values. | 4/1/0/0 | yes | campaign/R13 |
| `experiments/r14_replicate_alignment.py` | 345 | R14.2 matched alignment replication across independent PINN checkpoints. | 0/0/1/0 | yes | campaign/R14 |
| `experiments/r14_train_pinn_checkpoints.py` | 150 | R14.5: train additional PINN checkpoints with the frozen family recipes. | 0/0/1/0 | yes | campaign/R14 |
| `experiments/r1_physSAE_head_to_head.py` | 1079 | R1: PhysSAE head-to-head on frozen checkpoints (v4.1 reconciliation campaign). | 6/0/0/0 | yes | campaign/R1-R9 |
| `experiments/r2_fourier_causal.py` | 486 | R2: Causal battery on the Fourier-feature PINN (v4.1, the third arrow). | 11/0/0/0 | yes | campaign/R1-R9 |
| `experiments/r3_frequency_sweep.py` | 303 | R3: Fourier frequency sweep — the rank dose-response (v4.1). | 7/0/1/0 | yes | campaign/R1-R9 |
| `experiments/r4_sae_seed_robustness.py` | 211 | R4: SAE-seed robustness on the core Fourier condition (v4.1). | 8/0/0/0 | yes | campaign/R1-R9 |
| `experiments/r5_burgers_boundary.py` | 233 | R5: Within-PINN boundary on a second PDE — Burgers tanh vs Fourier (v4.1). | 8/0/1/0 | yes | campaign/R1-R9 |
| `experiments/r6_dose_response.py` | 704 | R6: Intervention dose-response on frozen checkpoints (v4.1). | 11/1/1/0 | yes | campaign/R1-R9 |
| `experiments/r7plus_equivalence.py` | 390 | R7+: power-upgraded SAE/PCA equivalence replication (v4.2). | 9/0/1/0 | yes | campaign/R1-R9 |
| `experiments/r9_rd_boundary.py` | 248 | R9: Cross-PDE replication of the within-PINN boundary — steady 1D | 7/0/2/0 | yes | campaign/R1-R9 |
| `experiments/run_pipeline.py` | 1350 | End-to-End Experimental Execution Pipeline for PINN Mechanistic Interpretability | 2/0/0/0 | yes | canonical |
| `experiments/sota_baselines.py` | 274 | PINN optimization SOTA baselines for the controller comparison (Phase 14). | 9/1/4/0 | yes | framework |
| `experiments/train.py` | 153 |  | 9/0/0/0 | yes | canonical |
| `experiments/width_scaling.py` | 159 | Measure activation geometry as 1D Poisson width changes. | 6/0/1/0 | yes | framework |

### Post-WP1 additions (`6bd50b7`)

The submission branch adds two scripts and one test file beyond the baseline
inventory:

| File | Lines | Role | Classification | Writes |
| --- | ---: | --- | --- | --- |
| `scripts/run_r15_identity_controls.py` | 309 | Evaluation-only 108-control R15.5.0 runner; loads frozen checkpoints and aligners, writes no training state | `run_*` / R15.5 | new evidence only when explicitly run |
| `scripts/check_r15_identity_controls.py` | 307 | Read-only integrity verifier: coverage, uniqueness, tolerances, finiteness and frozen-manifest hashes | `check_*` / R15.5 | no |
| `tests/unit/test_r15_identity_controls.py` | 200 | 15 focused tests for the runner and verifier | test | temp files only |

These additions raise the submission-branch totals to 77 scripts and 39 test
files. The baseline `scripts/` table in §3 remains the `689ca28` snapshot.

## 4. Findings

### 4.1 The canonical path is short and well-defined

The v4.3 workflow is reproducible from committed artifacts through four
commands: `reproduce_main_results.sh`, `generate_figures.sh`,
`generate_tables.sh`, and `check_results_grounded.py`. CI runs the last one
plus `final_repo_audit.py` and the v4.3 checksum manifest. This is the
best-maintained path in the repository.

The R11-R15 path has no equivalent single driver. Each campaign has its own
runner, analysis and gate, and several are only discoverable by reading
`docs/r1*_*.md` or the script itself. The R15 manuscript is generated from
R14 artifacts, but the R14 entry points (`experiments/r14_replicate_alignment.py`,
`experiments/r14_train_pinn_checkpoints.py`) are not named in any campaign
document; they are referenced only by two analysis scripts and by the R15.5
control runner. That remains the largest documentation gap in the executable
layer.

WP1 improved the R15.5 side: the runner and verifier are documented in
`docs/r15_identity_controls.md` and `docs/r15_5_submission_plan.md`, and the
108-control evidence is committed. It did not add an R14 runner guide or a
campaign entry-point registry.

### 4.2 Unreferenced scripts are mostly campaign history, not dead code

33 of 75 scripts have no reference in docs, tests, CI, the manuscript or
other scripts. They cluster by campaign:

| Cluster | Unreferenced scripts | Interpretation |
| --- | --- | --- |
| R11 diagnostics and drivers (7) | `r11_allen_cahn_report.py`, `r11_reconstruction_diagnostics.py`, `r11_replication_report.py`, `r11_rowspace_audit.py`, `run_r11_ablation.sh`, `run_r11_allen_cahn.sh`, `run_r11_replication.sh` | Post-confirmatory and diagnostic runs; results are committed but the commands are not documented |
| R13 summaries and verification (12) | `summarize_r13_{allen,burgers,consolidated,derivative,distribution,physics,poisson}.py`, `distribution_r13_replication.py`, `reeval_r13_bc_ic.py`, `verify_r13_replication_frozen.py`, `write_r13_replication_manifest.py`, `refresh_r13_checksums.py` | One summariser per sub-campaign; the consolidated summariser does not replace the per-family ones |
| R14 analysis and readiness (6) | `analyze_r14_robustness.py`, `distribution_r14.py`, `audit_r14_4_readiness.py`, `audit_r14_7_readiness.py`, `audit_r14_repository_state.py`, `refresh_r14_checksums.py` | Readiness audits and secondary endpoints; the main R14 analysis scripts are documented |
| R15 and publication generators (6) | `check_r15_grounded.py`, `generate_r15_supplementary.py`, `make_r15_figures.py`, `generate_r11_figures.py`, `generate_r12_tables.py`, `generate_r13_tables.py` | R15 figures are produced by `make_r15_figures.py`, but the R15 README points at the committed outputs; R11/R12/R13 table generators are superseded by committed tables |
| Drivers and licences (2) | `run_r12_fidelity.sh`, `check_dependency_licences.py` | R12 driver is replaced by the documented R12 readiness sequence; licence check is run manually for the release |

Four more scripts are referenced only by other scripts
(`r11_compare_reports.py`, `r11_paths.py`, `summarize_r12.py`,
`summarize_r13.py`), and four experiment modules are referenced only by a
script (`r13_autograd_audit.py`, `r13_distribution_calibration.py`,
`r14_replicate_alignment.py`, `r14_train_pinn_checkpoints.py`). Zero
references is evidence of an undocumented workflow, not proof of dead code;
none of these files should be deleted before a dependency check.

These are baseline counts. At `6bd50b7` the two R15.5 additions are referenced
by docs and tests, so the 33/75 and 7/47 figures must not be presented as
current dead-code totals. WP3 should recompute them on the submission tip
before any classification or cleanup.

### 4.3 Unreferenced experiment modules

7 of 47 experiment modules have no static reference: `__init__.py`,
`r12_parameter_sensitivity.py`, `r12_solver_validation.py`,
`r13_bc_ic_gradient_audit.py`, `r13_cl_das.py`, `r13_poisson_replication.py`
and `r13_random_control.py`. The two R14 production runners are named only by
scripts that import them; the R13 modules are pilot or audit code whose
outputs are committed. This is again a documentation gap, not an orphan-code
verdict.

### 4.4 Write-capable scripts and frozen-evidence hazards

54 of 75 scripts and 46 of 47 experiments contain write primitives. Most
write only new files under `runs/` or `paper/`. The `audit_` and `check_`
prefixes are not a safety boundary:

| Script | Hazard | Mitigation |
| --- | --- | --- |
| `scripts/audit_r14_repository_state.py` | Rewrites frozen `runs/r14_replication/audits/repository_state.json` despite its “read-only” docstring; no CLI mode | Restore the committed hash (`0c79910a…`) or run only in a disposable copy |
| `scripts/audit_r14_checkpoints.py` | Rewrites frozen `runs/r14_replication/audits/checkpoint_inventory.json` | Run only in a copy; verify the inventory hash after any run |
| `scripts/audit_r14_4_readiness.py` | Rewrites frozen `r14_4_checkpoint_readiness.json` and two tracked R14 training-config JSON files | Add `--check`/`--output`; never run write mode on the frozen tree |
| `scripts/audit_r14_7_readiness.py` | Rewrites frozen `r14_7_readiness.json` | Same |
| `scripts/refresh_r14_checksums.py` | Rewrites `runs/r14_replication/checksums.sha256` and the manifest file list | Never run on frozen evidence; disposable copy only |
| `scripts/refresh_r13_checksums.py` | Same for R13 | Same |
| `scripts/check_dependency_licences.py` | `check_` prefix but writes `publication/dependency_versions.csv` | Treat as a provenance generator; add `--output` or rename in WP2 |
| `scripts/final_repo_audit.py` | Read-only; prints its report and requires a clean `main` checkout | Run on `main`; no file-write hazard (correcting the initial inventory heuristic) |

All four R14 audit outputs (`repository_state.json`, `checkpoint_inventory.json`,
`r14_4_checkpoint_readiness.json`, `r14_7_readiness.json`) and the two Allen–
Cahn training-config JSON files are listed in the 737-entry R14 manifest. Their
current hashes match, but rerunning any audit without review can rewrite frozen
evidence. This is the expanded H3 finding in the health audit.

Not every write is a problem: `summarize_*`, `generate_*`, `analyze_*` and
`run_*` are expected to produce outputs. The unsafe class is a read/check/audit
tool that silently mutates the evidence or configuration it is checking.

### 4.5 Duplicated generators and gates

The publication layer reimplements similar JSON-loading, path-filtering and
formatting logic in several places:

| Family | Files | Lines | Overlap |
| --- | ---: | ---: | --- |
| Grounding gates | 7 (`check_results_grounded`, `final_repo_audit`, `check_r11`…`check_r15`) | 1,108 | JSON/path assertions and threshold checks |
| R13 summaries | 8 | 708 | Per-family wrappers around the same summary schema |
| R14 analyses | 6 | 1,214 | Shared checkpoint-level paired statistics |
| Table generators | 6 | 945 | LaTeX escaping, column specs, JSON readers |
| Figure generators | 3 | 335 | Matplotlib style, output paths |
| Checksum/manifest writers | 4 | 209 | SHA-256 walking and manifest schema |

This is acceptable for frozen campaign history but should not be copied into
new work. The R15.5 runner already duplicates the checkpoint loader from R14
(§4.6).

### 4.6 Private cross-layer imports

Three files import private helpers from campaign modules at `6bd50b7`:

- `scripts/run_r15_identity_controls.py` → `_load_custom_pinn` from
  `experiments/r14_replicate_alignment.py` (committed WP1 evidence runner).
- `scripts/distribution_r14.py` → the same helper.
- `scripts/audit_r14_7_readiness.py` → `_quality` from
  `experiments/r14_train_pinn_checkpoints.py`.

Private functions have no compatibility contract and are easy to change
during a refactor. The loader is also the point where frozen-weight and
optimizer-inactivity checks should be enforced. Promoting it to
`causal_alignment/checkpoint_loading.py` with tests is a high-value, low-risk
refactor once the audit is accepted.

### 4.7 Test coverage is concentrated in the core

The 38 test files cover the core framework and the R13/R14 statistics well,
but the campaign drivers and publication generators are mostly untested.
Six scripts (`analyze_r14_{6,7,burgers,cross_pde,family}.py` and
`equivalence_test.py`) and nine experiment modules are imported by unit
tests. Artifact tests skip when evidence is absent:

- `tests/unit/test_r13_replication_artifacts.py` skips if R13 artifacts or
  the gradient audit are missing.
- `tests/unit/test_r14_protocol.py` skips if the protocol config or
  checkpoint inventory is missing.

At the baseline, a fresh checkout without ignored checkpoints could pass the
suite while being unable to reproduce R14/R15.5. WP1 fixes that for the
required R14/R15.5 set: at `6bd50b7` the 13 R11 checkpoints, 43 R14 logs and
R15.5.0 evidence are tracked, the R15.5 verifier checks 108 controls against
18 checkpoints, and the full suite runs 311 passed / 1 skipped in a clean
clone. R13 artifact tests remain evidence-gated, and no test proves the
complete 166-entry R11 historical collection is present.

### 4.8 Test inventory

| Test file | Lines | Test functions | Primary target |
| --- | ---: | ---: | --- |
| `tests/unit/test_causal_alignment.py` | 247 | 19 | `causal_alignment/das.py`, `orthogonal.py` |
| `tests/unit/test_causal_calibration.py` | 36 | 4 | causal statistic calibration |
| `tests/unit/test_config.py` | 70 | 6 | `pinn/config.py` |
| `tests/unit/test_coordinate_sets.py` | 43 | 3 | `causal_alignment/coordinate_sets.py` |
| `tests/unit/test_derivative_das.py` | 36 | 2 | `causal_alignment/das.py` + R13.5.1 |
| `tests/unit/test_distribution_das.py` | 21 | 3 | `causal_alignment/das.py` + R13.5.2 |
| `tests/unit/test_external_review_fixes.py` | 352 | 15 | `analysis/`, `interventions/` fixes |
| `tests/unit/test_fno.py` | 73 | 7 | `operators/fno.py` |
| `tests/unit/test_gradients.py` | 57 | 5 | `pinn/gradients.py` |
| `tests/unit/test_interchange.py` | 94 | 7 | `interventions/interchange.py` |
| `tests/unit/test_interventions.py` | 121 | 7 | `interventions/` |
| `tests/unit/test_model.py` | 98 | 11 | `pinn/model.py` |
| `tests/unit/test_monitoring.py` | 56 | 5 | `monitoring/` |
| `tests/unit/test_ntk_bridge.py` | 112 | 9 | `experiments/ntk_bridge.py` |
| `tests/unit/test_operator_battery.py` | 131 | 7 | `operators/` + experiments |
| `tests/unit/test_pca_battery.py` | 217 | 13 | `interventions/` + PCA |
| `tests/unit/test_pde.py` | 182 | 19 | `pinn/pdes.py` |
| `tests/unit/test_pde_families_v3.py` | 107 | 8 | `pinn/pdes.py` |
| `tests/unit/test_physics_das.py` | 121 | 6 | `causal_alignment/physics_losses.py` + R13.5.3 |
| `tests/unit/test_physics_losses.py` | 85 | 7 | `causal_alignment/physics_losses.py` |
| `tests/unit/test_poisson.py` | 11 | 2 | Poisson PDE |
| `tests/unit/test_prospective_protocol.py` | 283 | 13 | prospective power protocol |
| `tests/unit/test_r13_replication_artifacts.py` | 81 | 5 | R13.5.3.2 evidence |
| `tests/unit/test_r14_6.py` | 21 | 2 | R14.6 derivative-aware evidence |
| `tests/unit/test_r14_7.py` | 27 | 2 | R14.7 architecture/layer evidence |
| `tests/unit/test_r14_analysis.py` | 100 | 9 | `scripts/analyze_r14*.py` |
| `tests/unit/test_r14_cross_pde.py` | 61 | 4 | R14.4 cross-PDE evidence |
| `tests/unit/test_r14_protocol.py` | 86 | 6 | R14 protocol + inventory |
| `tests/unit/test_r15_identity_controls.py` | 200 | 15 | R15.5.0 controls + verifier (post-WP1) |
| `tests/unit/test_r6_dose_response.py` | 245 | 18 | `experiments/r6_dose_response.py` |
| `tests/unit/test_r7_equivalence.py` | 63 | 6 | `experiments/r7plus_equivalence.py` |
| `tests/unit/test_reproducibility.py` | 44 | 3 | determinism/reproducibility |
| `tests/unit/test_residual_metrics.py` | 47 | 3 | `causal_alignment/residual_metrics.py` |
| `tests/unit/test_residual_reconciliation.py` | 16 | 1 | R13.5.0 reconciliation |
| `tests/unit/test_sae.py` | 103 | 9 | `sae/` |
| `tests/unit/test_sota_baselines.py` | 43 | 3 | `experiments/sota_baselines.py` |
| `tests/unit/test_statistical_hardening.py` | 43 | 4 | `analysis/statistics.py` |
| `tests/unit/test_v21_hardening.py` | 302 | 17 | `controller/` + hardening |
| `tests/unit/test_v2_regression.py` | 402 | 20 | v2 regression surface |

### 4.9 Recommendations

1. Add a single “campaign entry points” table naming the R11-R15 runners,
   analyses and gates. Include the two R14 production runners; the R15.5
   runner and verifier are now documented in `docs/r15_identity_controls.md`
   and `docs/r15_5_submission_plan.md`. No code change.
2. Promote `_load_custom_pinn` and `_quality` to a tested shared helper before
   any refactor.
3. Give all four `audit_r14_*` scripts, both refresh scripts and
   `check_dependency_licences.py` a read-only default and an explicit
   `--output`/`--write` path. Never run write mode on the frozen tree.
4. Add a CI job that verifies the R14 737-entry manifest, the R11 checkpoint
   inventory and the R15.5.0 verifier, instead of relying on artifact tests
   that can skip.
5. Do not delete unreferenced scripts based on this inventory alone; classify
   them as canonical, historical or one-off in the roadmap first.
6. Recompute the static reference counts at `6bd50b7` (77 scripts, 39 test
   files) before WP3 closes the registry. Baseline counts are descriptions,
   not dead-code conclusions.

The staged remediation plan is in `docs/repository_refactor_roadmap.md`.
