# Repository architecture map

**Baseline:** `689ca28` (R15.4 camera-ready validation)
**Post-WP1 review:** `6bd50b7` (submission branch `research/r15-submission`)
**Audit branch:** `research/repository-audit`
**Worktree:** `../pinn-repository-audit`
**Mode:** read-only. No code, evidence, frozen path or manuscript file was
changed. This document and its three companions are the only outputs.

Baseline counts and paths below remain anchored at `689ca28`. The WP1
distribution fix was reviewed separately at `6bd50b7`; those deltas are called
out explicitly rather than folded into the baseline inventory.

## 1. Executive summary

The repository is a layered research codebase wrapped around a large,
committed evidence corpus:

1. **Core framework** (`pinn/`, `sae/`, `interventions/`, `analysis/`,
   `operators/`, `monitoring/`, `controller/`, `pinn_logging/`) implements the
   v3/v4.3 PINN, SAE, causal-intervention, monitoring and control stack.
2. **Causal-alignment extension** (`causal_alignment/`) implements the
   R11-R15 DAS machinery, parametric PDEs, counterfactual datasets,
   deterministic coordinate sets, physics losses and metrics.
3. **Campaign runners** (`experiments/`) contain the v3 1-15 stage pipeline,
   the R1-R9 follow-ups and the R11-R14 replication runners.
4. **Evidence** (`runs/`, 1,940 tracked files, about 758 MB) is the primary
   scientific artifact. It contains raw runs, derived analyses and aggregate
   reports, with four baseline campaign checksum manifests plus the R15.5.0
   evidence manifest.
5. **Publication layer** (`scripts/generate_*`, `figures/`, `paper/`,
   `publication/`) turns committed JSON into tables, figures, claim maps and
   manuscripts.

The main architectural strength is a mostly clean dependency direction from
core modules to campaign code to artifact generators. WP1 has resolved the
R14/R15 distribution gap: 43 R14 logs and 13 R11 checkpoints are now tracked,
the R14 manifest verifies 737/737 in a clean clone, and the R15.5.0 identity
evidence verifies 5/5 with 108/108 controls.

The remaining architectural risk is narrower but still material. The broader
R11 manifest is now complete at 166/166: the 83 entries that were local-only in
a post-WP1 clean clone (39 historical aligners, 13 pilot/alternate-architecture
checkpoints and 31 logs) were recovered and hash-verified under WP9. R13 still
has 37 missing historical logs.
Baseline metadata is also spread across four campaign checksum manifests plus
the R15.5.0 manifest, multiple "frozen" commits, three paper trees and static
test counts that no longer match the suite. Tooling can still rewrite frozen R14 evidence, and the production
runners and CI grounding boundary remain under-specified.

## 2. Repository at a glance

Counts are tracked files at `689ca28`; sizes are working-tree sizes. `runs/`
dominates the checkout.

| Path | Tracked files | Size | Role | State |
| --- | ---: | ---: | --- | --- |
| `runs/` | 1,940 | 758 MB | Raw, derived and aggregate evidence | Frozen campaigns + active R15.5 |
| `paper/` | 118 | 9.4 MB | Manuscripts, generated tables/figures, arXiv bundle | Frozen v4.3 + historical R11 + active R15 |
| `docs/` | 80 | 816 KB | Protocols, preregistration, results, audits | Mixed current/historical |
| `scripts/` | 75 | 476 KB | User-facing drivers, generators, gates, audits | Mixed canonical/one-off |
| `experiments/` | 47 | 676 KB | v3 stages, R1-R9 follow-ups, R11-R14 runners | Campaign code |
| `tests/` | 38 | 248 KB | Unit and artifact-gated tests | Active |
| `.agents/` | 30 | — | Agent skills/tooling | Tooling, not research |
| `configs/` | 14 | 64 KB | YAML experiment configs (v3 + R11) | Mixed |
| `causal_alignment/` | 14 | 116 KB | DAS, PDEs, coordinates, losses, metrics | Canonical R11-R15 |
| `figures/` | 13 | 56 KB | v3/v4.3 figure scripts | Canonical for v4.3 |
| `analysis/` | 13 | 108 KB | Geometry, rank, statistics, reporting | Canonical |
| `publication/` | 12 | 68 KB | Claim maps, release readiness, licences | Active |
| `ieee/` | 10 | 1.3 MB | Vendored IEEE templates and web assets | Unreferenced; review |
| `pinn/` | 9 | 108 KB | PINN core: model, PDEs, trainer, config | Canonical |
| `interventions/` | 8 | 128 KB | SAE/PCA/interchange causal engine | Canonical |
| `sae/` | 5 | 48 KB | Sparse autoencoder and features | Canonical |
| `data/` | 4 | 20 KB | v4.3 authoritative artifact manifest | Frozen v4.3 |
| `.github/` | 4 | — | CI workflows | Active |
| `monitoring/` | 3 | 24 KB | Early-warning features/models | Canonical |
| `controller/` | 3 | 24 KB | Closed-loop state machine/actions | Canonical |
| `operators/` | 2 | 12 KB | FNO baseline | Canonical |
| `pinn_logging/` | 2 | — | Shared logging utilities | Canonical |

Total: **2,466 tracked files** at the baseline. The Git pack is about
**232 MiB**; the working tree is larger because of the evidence corpus.

At the post-WP1 submission tip `6bd50b7`, the tracked count is **2,533**: 67
new files (13 R11 checkpoints, 43 R14 logs, six R15.5.0 evidence files, two
scripts, one test file and two documents) plus two modified publication CSVs.
The R15.5.0 evidence is now part of the committed tree rather than a pending
worktree delta.

## 3. Layered architecture

```
                 governance: README, PROJECT_STATUS, ROADMAP, AGENTS, docs/, publication/
                                              |
                 manuscripts: paper/main.tex (v4.3), paper/r15_fidelity (R15), paper/r11_focused
                                              ^
                 generators: scripts/generate_*, figures/*.py, scripts/make_r15_figures.py
                                              ^
                 evidence: runs/ (raw -> derived -> aggregate), data/ (v4.3 slim set)
                                              ^
                 campaign runners: experiments/ (v3 stages 1-15, R1-R9, R11-R14 replication runners)
                                              ^
                 causal alignment: causal_alignment/ (DAS, PDEs, coordinates, losses, metrics)
                                              ^
                 core: pinn/, sae/, interventions/, analysis/, operators/, monitoring/, controller/, pinn_logging/
```

The intended dependency direction is bottom-up. A lower layer must not import
a campaign runner or a manuscript generator. `experiments/` is the composition
layer; `scripts/` is the operator-facing composition layer; `figures/` reads
committed JSON rather than importing experiment code.

## 4. Dependency map

| Layer | Modules | Observed internal dependencies | Notes |
| --- | --- | --- | --- |
| Logging leaf | `pinn_logging/` | none | Shared by core and campaign code |
| PINN core | `pinn/` | `pinn`, `pinn_logging` | Model, PDEs, trainer, config, diagnostics |
| SAE core | `sae/` | `pinn_logging`, `sae` | Model, dataset, training, features |
| Operators | `operators/` | none | FNO baseline |
| Analysis | `analysis/` | `pinn`, `pinn_logging`, `analysis` | Rank, geometry, statistics, atlas |
| Monitoring | `monitoring/` | `pinn_logging`, `monitoring` | Past-only features and classifiers |
| Controller | `controller/` | `pinn`, `pinn_logging`, `controller` | State machine and bounded actions |
| Interventions | `interventions/` | `pinn`, `sae`, `analysis`, `operators`, `pinn_logging`, `interventions` | Causal engine and batteries |
| Causal alignment | `causal_alignment/` | `pinn`, `sae`, `causal_alignment` | DAS and R11-R15 machinery |
| Campaigns | `experiments/` | all of the above + `experiments` | Composition layer |
| Publication | `scripts/`, `figures/` | `experiments`, `analysis`, `causal_alignment`; JSON reads | Operator layer |

**Dependency violations and leaks**

- No core module imports `experiments/` or `scripts/`. The layering is sound
  at that boundary.
- The committed R15.5.0 control runner imports the private
  `_load_custom_pinn` helper from `experiments/r14_replicate_alignment.py`.
  Two older scripts do the same or import `_quality` from
  `experiments/r14_train_pinn_checkpoints.py`. Cross-layer use of private
  functions is fragile. The import remains a documented exception for the
  R15.5.0 evidence commit; a tested
  `causal_alignment/checkpoint_loading.py` helper is Phase 3 of the roadmap
  and must preserve the private names as aliases.
- Several scripts import campaign modules directly and reimplement path
  filters (`r11_paths.py`, repeated `RUNS` roots). This is acceptable for
  one-off analysis but should not spread to new canonical tooling.
- `causal_alignment/das.py` defaults to `detach_source=True`. Derivative
  evaluation must opt out and share the coordinate tensor. The default is
  correct for training but easy to misuse in evaluation; see the health
  audit.

## 5. Core subsystem map

| Module | Files / lines | Canonical responsibilities | Tests |
| --- | ---: | --- | --- |
| `pinn/` | 9 / 2,308 | MLP/Fourier model, PDE definitions, trainer, config, activation logging, diagnostics, gradient tracking | `test_model`, `test_pde`, `test_config`, `test_gradients`, `test_poisson`, `test_pde_families_v3`, `test_v2_regression` |
| `sae/` | 5 / 892 | Overcomplete SAE, activation dataset, training, feature statistics | `test_sae`, `test_v2_regression` |
| `interventions/` | 8 / 2,775 | SAE/PCA intervention engine, causal scoring, interchange, causal abstraction | `test_interventions`, `test_interchange`, `test_pca_battery`, `test_causal_calibration`, `test_external_review_fixes` |
| `analysis/` | 13 / 2,217 | Effective rank, activation manifold, PCA interpretability, statistical hardening, failure atlas, feature dictionary | `test_statistical_hardening`, `test_external_review_fixes`, `test_prospective_protocol` |
| `operators/` | 2 / 191 | FNO1d and Green's-function dataset | `test_fno`, `test_operator_battery` |
| `monitoring/` | 3 / 404 | Past-only window features, threshold/logistic monitors | `test_monitoring`, `test_v2_regression` |
| `controller/` | 3 / 423 | Deterministic state machine, bounded actions | `test_v21_hardening`, `test_v2_regression` |
| `pinn_logging/` | 2 / 116 | Shared logging helpers | Exercised indirectly |

## 6. Causal-alignment extension

`causal_alignment/` is the scientific bridge between the v3 framework and the
R11-R15 fidelity programme.

| File | Lines | Responsibility |
| --- | ---: | --- |
| `das.py` | 251 | `DASAligner`, `DASIntervention`, activation capture, hook installation |
| `orthogonal.py` | 168 | Orthogonal rotation parameterisations and error diagnostics |
| `parametric_pdes.py` | 668 | Poisson, Burgers and Allen-Cahn families plus reference solvers |
| `parametric_model.py` | 82 | Coordinate-only Fourier MLP |
| `train_pinn.py` | 190 | Self-contained parametric PINN trainer |
| `coordinate_sets.py` | 81 | Deterministic, device-independent coordinate draws and hashes |
| `counterfactual_dataset.py` | 205 | Parameter splits, enumerate/sample counterfactual pairs |
| `losses.py` | 67 | Counterfactual-latent and relative-field losses |
| `metrics.py` | 181 | Field-scale error, residual magnitude, paired statistics |
| `physics_losses.py` | 173 | PDE residual, scales, reweighted objective |
| `residual_metrics.py` | 87 | Canonical residual and derivative metrics |
| `baselines.py` | 217 | PCA/SAE/random matched baselines |
| `__init__.py` | 23 | Public exports |

**R11-R15 data flow**

```
PINN checkpoint
  -> deterministic coordinate sets (CPU draw, hashed)
  -> parameter splits (train/val/test)
  -> counterfactual pairs (base=target, source=donor)
  -> DAS aligner training (Standard or PDE-reweighted; k=1)
  -> evaluation: field error, PDE residual, derivative error, distribution
  -> per-run JSON -> R14 replication analysis -> R15 tables/figures
```

The key invariants are: frozen PINN weights; source activation detached during
alignment training; R14 locked test coordinates reproduced from a hash; and
checkpoint-level inference (alignment initializations are not independent
replicates). These invariants are implemented but not all are enforced by
types or assertions at module boundaries; see the health audit.

## 7. Campaign architecture

| Era | Code | Evidence | Manuscript / docs | State |
| --- | --- | --- | --- | --- |
| v1-v3 core | `pinn/`, `sae/`, `interventions/`, `analysis/`, `monitoring/`, `controller/`, `experiments/run_pipeline.py` | `runs/*`, `data/` | `paper/main.tex`, `RESULTS.md`, v3 docs | Frozen v4.3 |
| v4.1-v4.2 follow-ups | `experiments/r1_*` ... `r9_*`, `scripts/equivalence_test.py`, `hierarchical_analysis.py`, `geometry_predictors.py` | `runs/r1_*` ... `runs/r9_*` | `paper/main.tex`, `RESULTS.md` | Frozen v4.3 |
| R11 causal alignment | `causal_alignment/`, `experiments/r11_*` | `runs/r11_causal_alignment/` | `docs/r11_*`, `paper/r11_focused` | Frozen tag `r11-completed-fe0ce84` |
| R12 fidelity | `experiments/r12_*` | `runs/r12_fidelity/` | `docs/r12_*` | Frozen tag `r12-fidelity-completed-83e54e5` |
| R13 physics/derivative | `experiments/r13_*`, `causal_alignment/physics_losses.py` | `runs/r13_physics_fidelity/` | `docs/r13_*` | Frozen extension |
| R14 replication | `experiments/r14_replicate_alignment.py`, `r14_train_pinn_checkpoints.py`, analysis scripts | `runs/r14_replication/` | `docs/r14_*` | Frozen |
| R15 manuscript | R15 generators | `runs/r14_replication/` | `paper/r15_fidelity/`, `docs/r15_*` | Active |
| R15.5 validation | `run_r15_identity_controls.py`, `check_r15_identity_controls.py` | `runs/r15_submission/` | `docs/r15_5_submission_plan.md`, `docs/r15_identity_controls.md` | Committed `6bd50b7`; 108/108 controls |

**Entry points**

- v3/v4.3 analysis from committed artifacts: `scripts/reproduce_main_results.sh`.
- Full retraining: `scripts/run_full_pipeline.sh` (about 6 GPU-hours).
- v3/v4.3 figures and tables: `scripts/generate_figures.sh`,
  `scripts/generate_tables.sh`.
- R11: `scripts/run_r11_campaign.sh`, `scripts/check_r11_grounded.py`.
- R12: `scripts/run_r12_fidelity.sh`, `scripts/check_r12_grounded.py`.
- R13: `scripts/check_r13_grounded.py`; summaries under `scripts/summarize_r13*`.
- R14: `experiments/r14_replicate_alignment.py`,
  `experiments/r14_train_pinn_checkpoints.py`,
  `scripts/analyze_r14_cross_pde.py`, `scripts/check_r14_grounded.py`.
- R15: `scripts/inventory_r15_runs.py`, `scripts/generate_r15_tables.py`,
  `scripts/generate_r15_supplementary.py`, `scripts/make_r15_figures.py`,
  `scripts/check_r15_grounded.py`.
- R15.5: `scripts/run_r15_identity_controls.py`,
  `scripts/check_r15_identity_controls.py`.

There is **no single campaign driver** covering R11-R15. Each campaign has its
own runners, analyses and gates. This is a reproducibility gap for a reader who
does not already know the filenames.

## 8. Evidence architecture

`runs/` currently has 111 top-level directories, 217 depth-2 directories, 45
`manifest.json` files, four campaign checksum files and 63 report JSONs.

| Layer | Examples | Meaning |
| --- | --- | --- |
| Raw | `runs/<config>/metrics.jsonl`, `checkpoint_*.pt` | Produced directly by training; source of truth for per-step behavior |
| Derived | `runs/effective_rank_analysis/`, `runs/r14_replication/*/analysis_*` | Deterministic analyses of raw runs |
| Aggregate | `runs/causal_intervention_results.json`, `runs/r14_replication/*/analysis_n6/summary.json` | Single authoritative summary for a claim |
| Checksums | `data/checksums.sha256`, `runs/r{11,12,13,14}_*/checksums.sha256` | Per-campaign integrity manifests |
| Claim maps | `publication/evidence_ledger.csv`, `publication/claim_to_artifact.csv`, `paper/r15_fidelity/evidence_matrix.csv` | Claim-to-artifact traceability |

`data/manifest.json` covers the 33 authoritative **v4.3** aggregate artifacts,
not R11-R15. The R11-R14 campaigns have their own checksum manifests; R15.5.0
adds `runs/r15_submission/identity_controls/checksums.sha256`. This is a
federated provenance model, not a single repository-wide manifest.

At `6bd50b7` the R14 manifest verifies **737/737** and the R15.5.0 manifest
**5/5**. The R11 manifest verified **83/166** at that baseline; WP9 (`168cf7f`)
recovered the 83 local-only entries (39 historical aligners, 13
pilot/alternate-architecture checkpoints and 31 logs) after hash verification,
so R11 now verifies **166/166**. The R11 grounding gate is report-level and
remains a separate claim from manifest completeness.

## 9. Frozen and active boundaries

| Path | State | Rule |
| --- | --- | --- |
| `runs/r11_causal_alignment/` | Frozen R11 | No file moves, rewrites or checksum refreshes |
| `runs/r12_fidelity/` | Frozen R12 | Same |
| `runs/r13_physics_fidelity/` | Frozen R13 | Same |
| `runs/r14_replication/` | Frozen R14 | Same; checksum manifest covers 737 files |
| `data/` | Frozen v4.3 | No rewrite of manifest/checksums |
| `paper/main.tex`, `paper/sections/`, `paper/references.bib` | Frozen v4.3 | No edits |
| `paper/r11_focused/` | Historical | Keep for provenance; not a current submission target |
| `paper/r15_fidelity/` | Active R15 | Generated tables/figures only; no hand-entered numbers |
| `runs/r15_submission/` | Active R15.5 | Committed at `6bd50b7`; keep separate from R12 controls |
| `publication/` | Append-only traceability | Add rows; do not rewrite historical rows |
| `docs/r11_*` ... `docs/r14_*` | Frozen campaign records | Corrections via new deviation/audit notes, not silent edits |
| `docs/r15_*` | Active | Update as R15.5 tasks complete |
| `AGENTS.md` | Governance | Currently describes R13 as active; stale for R15.5 |

## 10. Path and naming conventions

The repository uses several conventions rather than one schema:

- Campaign evidence: `runs/<campaign>/<family>/seed<seed>/`.
- R14 checkpoints: `runs/r14_replication/<family>/checkpoints/<name>/checkpoint.pt`.
- R14 aligners: `runs/r14_replication/<family>/seed<seed>/<mode>_init<init>.pt`.
- R14 analysis: `runs/r14_replication/<family>/analysis_n6/summary.json`.
- Manuscript tables: `paper/<manuscript>/tables/*.tex` (generated).
- Figures: `figures/generated/` (ignored) then copied to `paper/<manuscript>/figures/`.
- Checksums: `checksums.sha256` at campaign root; `manifest.json` per run or campaign.
- Docs: `docs/r<campaign>_<topic>.md`, with protocol/results/deviations variants.

New code should follow the campaign prefix (`r15_...`) and should not invent a
new evidence root. The R15.5.0 output under `runs/r15_submission/` is the
correct pattern for a new validation tier.

## 11. Architectural risks

1. ~~**Residual historical R11 evidence outside version control.**~~ **Resolved
   in WP9 (`168cf7f`).** WP1 fixed the 13 checkpoints required by R14/R15.5 and
   the 43 R14 logs; WP9 then recovered the remaining 83 entries (39 aligners, 13
   pilot/alternate-architecture checkpoints and 31 logs) after verifying every
   file against the frozen manifest. R11 now verifies 166/166. The adjacent
   open risk is R13, whose 37 historical logs remain absent.
2. **Frozen R14 evidence can be rewritten by audit tools.** Four
   `audit_r14_*` scripts write files listed in the 737-entry R14 manifest.
   `audit_r14_repository_state.py` rewrote `repository_state.json` once and
   was restored by hash; none of the four has a check-only default.
3. **Private cross-layer import.** The committed R15.5.0 runner imports
   `_load_custom_pinn` from a campaign script instead of a tested shared
   helper; two older scripts import the same helper or `_quality`.
4. **No unified R11-R15 driver.** Reproduction depends on knowing individual
   filenames; many analyses are unreferenced in docs.
5. **Baseline and version drift.** `7579162`, `689ca28`, `8717efe`, R11/R12
   tags, `pyproject` 3.0.0 and `CITATION` 4.3.0 coexist without one registry.
6. **Duplicated publication plumbing.** Seven grounding/audit scripts and
   several table/figure generators reimplement similar checks and path logic.
7. **Large evidence corpus.** 758 MB under `runs/`, 232 MiB pack, with
   32 MB JSONL files; future growth needs a storage policy.

These are maintenance and provenance risks, not evidence of a wrong scientific
claim. The detailed severity and remediation plan are in
`docs/repository_health_audit.md` and `docs/repository_refactor_roadmap.md`.

## 12. How to navigate the repository

1. **Current status:** `PROJECT_STATUS.md` (most current top-level status),
   then `README.md` for the framework overview.
2. **Frozen v4.3 claims:** `RESULTS.md`, `docs/final_claim_ladder_v4.md`,
   `docs/experiment_matrix.md`, `paper/main.tex`.
3. **R15 manuscript and R15.5 validation:** `paper/r15_fidelity/README.md`,
   `paper/r15_fidelity/evidence_matrix.csv`, `docs/r15_evidence_audit.md`,
   `docs/r15_reviewer_audit.md`, `docs/r15_identity_controls.md`,
   `docs/r15_5_submission_plan.md`.
4. **R14 protocol/results:** `docs/r14_protocol.md`, `docs/r14_5_results.md`,
   `docs/r14_burgers_replication.md`, `docs/r14_4_cross_pde_analysis.md`.
5. **Core code:** `pinn/` → `sae/` → `interventions/`; R11-R15:
   `causal_alignment/` → `experiments/r11_*` ... `r14_*`.
6. **Verification:** `pytest`, `scripts/check_results_grounded.py`,
   `scripts/check_r{11,12,13,14,15}_grounded.py`, `scripts/final_repo_audit.py`.

## 13. Relationship to existing architecture documents

`ARCHITECTURE.md` (repository root) documents the **v3 core subsystem
design**: module boundaries, zero-temporal-leakage and autograd guarantees,
deterministic reproducibility, and the closed-loop controller state machine.
Those claims remain accurate for `pinn/`, `sae/`, `interventions/`,
`monitoring/` and `controller/`. The document is silent on the R11-R15
campaign layer, the evidence corpus and the publication pipeline, so it is not
a repository-wide map. This audit supplements it; it does not replace or edit
it.

`README.md` describes the same v3/v4.3 framework and gives a repository tree
that stops at the campaign level. `PROJECT_STATUS.md` is the best current
status pointer for the release history, but it also stops before R15.5. The
campaign registry proposed in the roadmap is intended to close that gap
without rewriting the historical architecture document.

## 14. Appendix: package size profile

| Package | Python files | Lines |
| --- | ---: | ---: |
| `experiments/` | 47 | 13,916 |
| `interventions/` | 8 | 2,775 |
| `causal_alignment/` | 13 | 2,393 |
| `pinn/` | 9 | 2,308 |
| `analysis/` | 13 | 2,217 |
| `figures/` | 12 | 909 |
| `sae/` | 5 | 892 |
| `controller/` | 3 | 423 |
| `monitoring/` | 3 | 404 |
| `operators/` | 2 | 191 |
| `pinn_logging/` | 2 | 116 |

At the baseline the test suite has 38 files and 290 test functions, collecting
297 tests (296 passed, 1 skipped). At `6bd50b7` it has 39 files and 305 test
functions, collecting 312 tests (311 passed, 1 skipped); the 15 added tests
cover R15.5.0 integrity and device handling. The campaign layer remains the
largest and least uniformly tested part of the codebase; the core and R13/R14
analysis layers have the strongest direct coverage.
