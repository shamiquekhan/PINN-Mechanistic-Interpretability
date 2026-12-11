# Experiments

Operational map of the `experiments/` package: what each experiment family
does, which scripts are real entry points, what they read and write, and
whether running them can change frozen research evidence.

This document is descriptive. It records behaviour verified against the source
at the R14/R15 baseline and does not redesign, rename or standardise anything.
See §10 for the authoritative protocol documents.

**Baseline:** `research/wp2-integration` (`ad49720`), which carries WP1
evidence (`6bd50b7`) and the WP2 audit-safety contracts.
**Mode:** documentation only. No experiment was run, regenerated or retrained
to produce this document.

---

## 1. Research overview

The repository studies causal parameter representations and intervention
fidelity in physics-informed neural networks (PINNs). Two layers coexist:

**A. The v3 stage pipeline (stages 1–19).** Single-PDE training and discovery
batteries: qualification, SAE discovery, causal batteries, geometry, operator
regime, monitoring, controller, statistics. Driven by
`experiments/run_pipeline.py`.

**B. The R11–R15 campaign series.** Parameter-conditioned PINNs plus
distributed alignment search (DAS), where the inferential unit is a *trained
checkpoint*, not an alignment seed:

| Campaign | Question | Entry points |
| --- | --- | --- |
| R11 | Can DAS recover a planted/real causal subspace in a frozen PINN? | `experiments/r11_das_pinn.py`, `experiments/r11_das_synthetic.py` |
| R12 | Are those interventions specific? | `experiments/r12_*.py` |
| R13 | Are the derivatives/autograd/objectives correct? | `experiments/r13_*.py` |
| R14 | Does PDE reweighting replicate across independent checkpoints? | `experiments/r14_train_pinn_checkpoints.py`, `experiments/r14_replicate_alignment.py` |
| R15 | Is the submission evidence grounded and reproducible? | `scripts/run_r15_identity_controls.py`, `scripts/check_r15_identity_controls.py`, `scripts/generate_r15_*.py`, `scripts/make_r15_figures.py` |

R14 and R15.5.0 are the two workflows with complete operational guides:
[`docs/r14_runner_guide.md`](../docs/r14_runner_guide.md) and
[`docs/r15_identity_control_runner.md`](../docs/r15_identity_control_runner.md).

## 2. Repository structure

```text
experiments/            campaign and stage runners (this package)
  r11_*.py              R11 DAS campaign + synthetic gate
  r12_*.py              R12 specificity / counterfactual block
  r13_*.py              R13 autograd, distribution, physics objectives
  r14_*.py              R14 checkpoint training + alignment replication
  r1_*.py … r9_*.py     v4.1 reconciliation campaign (PhysSAE, Fourier, RD)
  run_pipeline.py       15-stage orchestrator
  train.py              single-config trainer for the v2 core (`pinn/`)

causal_alignment/       shared DAS/PINN machinery used by R11–R15
  coordinate_sets.py    deterministic, disjoint, CPU-drawn, hashed coordinates
  counterfactual_dataset.py  parameter splits and counterfactual pairs
  das.py                DASAligner, DASIntervention, capture_activation
  train_pinn.py         small PINN trainer + build_model
  physics_losses.py     scales, PDE residual, BC/IC, standard/physics objectives
  residual_metrics.py   canonical residual + derivative statistics
  metrics.py            scaled field error, bootstrap CI, sign-flip test
  parametric_pdes.py    Poisson/Burgers/Allen–Cahn + Chebyshev reference

scripts/                operator-facing drivers, analyses, gates, audits
runs/                   frozen evidence, one directory per campaign
paper/r15_fidelity/     R15 manuscript inputs generated from `runs/`
docs/                   protocols, results, audits, these guides
tests/                  behavioural and artifact-gated tests
```

`runs/` is evidence, not scratch space. Two of its subdirectories are
protected by the WP2 guard: `runs/r11_causal_alignment/` and
`runs/r14_replication/`.

## 3. Experiment lifecycle

The lifecycle verified for R11–R15:

```text
Protocol / preregistration            docs/r14_protocol.md, docs/preregistration.md
        |
        v
PINN training (or reuse)              experiments/r14_train_pinn_checkpoints.py
        |                             causal_alignment.train_pinn.train_parametric_pinn
        v
Checkpoint quality gate               docs/r14_checkpoint_quality_protocol.md
        |                             scripts/audit_r14_checkpoints.py (read-only)
        v
Causal alignment / intervention       experiments/r14_replicate_alignment.py
        |
        v
Held-out evaluation + analysis        scripts/analyze_r14_*.py, scripts/distribution_r14.py
        |
        v
Evidence generation                   *.json / *.pt / *.log under runs/r14_replication/
        |
        v
Integrity and grounding verification   scripts/check_r14_grounded.py,
        |                             scripts/refresh_r14_checksums.py --check,
        |                             scripts/check_r15_identity_controls.py
        v
Reporting                             paper/r15_fidelity/*, docs/r14_*.md
```

The v3 stage pipeline has a shorter path: `run_pipeline.py --stages N` writes
to `runs/<stage>/…`; `generate_tables.sh` / `generate_figures.sh` rebuild
`paper/`; `check_results_grounded.py` verifies that every reported number is
still backed by an artifact.

Not every campaign uses every stage. R11 traverses protocol → PINN → DAS →
reports; R13 adds autograd audits before any objective comparison; R15.5.0 is
evaluation-only and has no training stage at all.

## 4. Experiment modules

Grouped by role. Counts are from `docs/script_inventory.md` §3.

**Shared machinery (used by more than one campaign):**
`causal_alignment/` (all modules), `experiments/r11_das_pinn.py`
(`R11Config`, `DEVICE`, `DTYPE`, `_build_or_load_pinn`, `_build_pde`,
`_train_dir`, `_out_dir`), `experiments/r12_input_counterfactuals.py`
(`NoOpHook`, `FullDonorHook`), `experiments/r13_physics_das.py` (`_eval`).

**R14 production runners:** `r14_train_pinn_checkpoints.py` (training),
`r14_replicate_alignment.py` (alignment; also the source of the private
`_load_custom_pinn` loader that three other files import).

**v3 stage batteries:** `qualification.py`, `causal_abstraction.py`,
`pca_causal.py`, `dimensional_boundary.py`, `width_scaling.py`,
`operator_boundary.py`, `operator_causal.py`, `operator_highn.py`,
`ntk_bridge.py`, `architecture_boundary.py`, `sota_baselines.py`,
`controller_failure_battery.py`, `monitor_label_audit.py`,
`positive_control.py`.

**v4.1 reconciliation campaign:** `r1_physSAE_head_to_head.py`,
`r2_fourier_causal.py`, `r3_frequency_sweep.py`, `r4_sae_seed_robustness.py`,
`r5_burgers_boundary.py`, `r6_dose_response.py`, `r7plus_equivalence.py`,
`r9_rd_boundary.py`.

**R11–R13 campaign/tooling modules:** `r11_das_synthetic.py`, the `r12_*`
block, the `r13_*` block (autograd, BC/IC, distribution calibration, physics
objectives, random control, residual reconciliation, per-family replications).

**Committed output, not on a current entry path:** `r13_cl_das.py` and the
other R13 pilots, superseded by R14. These are `historical` in §5.1: their
artefacts are committed and they are not part of any documented current
sequence.

Absence of a Python import is not evidence of disuse. Several campaign scripts
are invoked only from a shell or from
[`publication/reproduction_instructions.md`](../publication/reproduction_instructions.md),
and the two R12 scripts without a parser are steps in that canonical sequence —
they are `active` in §5.1 for that reason. Status in §5.1 is decided by
committed artefacts plus documented invocation, never by the import graph. See
`docs/script_inventory.md` §4.3.

## 5. Production runners

Purpose and operational safety are separate columns on purpose: a script can
be an "analysis" and still overwrite frozen evidence.

| Runner | Purpose | Inputs | Outputs | Safety class |
| --- | --- | --- | --- | --- |
| `experiments/r14_train_pinn_checkpoints.py` | Training | seed-7 recipe checkpoint, R11 configs | `runs/r14_replication/<family>/checkpoints/<family>_<arch>_seed<N>/{checkpoint.pt,metrics.json,provenance.json}` | **Scientific execution** — trains and overwrites in place |
| `experiments/r14_replicate_alignment.py` | Alignment | frozen PINN checkpoint, parameter splits | `<out>/<mode>_init<k>.{json,pt}`, `<out>/manifest.json` | **Scientific execution** — optimises aligners |
| `scripts/run_r15_identity_controls.py` | Evaluation | 18 checkpoints, 108 aligners, R14 run JSON | `runs/r15_submission/identity_controls/{summary.json,summary.csv,<family>/controls.json,checksums.sha256}` | **Scientific execution** (evaluation-only; rewrites evidence) |
| `scripts/distribution_r14.py` | Analysis | saved aligners, checkpoints | `<seed>/distribution_secondary.json` | **Scientific execution** — no CLI; rewrites frozen files |
| `scripts/analyze_r14_burgers.py` | Analysis | `burgers/seed*/` runs | `burgers/analysis/{summary.json,per_checkpoint.csv,SUMMARY.md}` | Scientific execution, fixed output path |
| `scripts/analyze_r14_family.py` | Analysis | Poisson/Allen–Cahn runs | `<base>/<family>/<out-name>/…` | Scientific execution, redirectable |
| `scripts/analyze_r14_cross_pde.py` | Analysis | family `analysis/` summaries | `statistics/{cross_pde_summary,bootstrap_results,power_update}*.json` | Scientific execution |
| `scripts/analyze_r14_robustness.py` | Analysis | family `analysis/` summaries | `statistics/robustness*.json` | Scientific execution |
| `scripts/analyze_r14_6.py` | Analysis | `r14_6_derivative/burgers/seed*/` | `…/analysis/{summary.json,SUMMARY.md}` | Scientific execution |
| `scripts/analyze_r14_7.py` | Analysis | `r14_7_arch/`, `r14_7_layers/`, `burgers/analysis_n6/` | `statistics/r14_7_summary.json` | Scientific execution |
| `scripts/check_r14_grounded.py` | Verification | committed R14 artifacts + manifests | stdout | **Read-only verification** |
| `scripts/refresh_r14_checksums.py` | Verification | `runs/r14_replication/` tree | stdout; `--check` writes nothing | **Read-only verification** (`--write --output` writes a candidate) |
| `scripts/audit_r14_checkpoints.py` | Audit | R11/R14 checkpoints | stdout | **Read-only verification** |
| `scripts/audit_r14_4_readiness.py` | Audit | freeze markers, configs | stdout | **Read-only verification** |
| `scripts/audit_r14_7_readiness.py` | Audit | architecture/layer checkpoints | stdout | **Read-only verification** |
| `scripts/audit_r14_repository_state.py` | Audit | git state, R13 coverage | stdout | **Read-only verification** |
| `scripts/run_r15_identity_controls.py` verifier: `scripts/check_r15_identity_controls.py` | Verification | R15.5.0 evidence + frozen manifests | stdout | **Read-only verification** |
| `experiments/r11_das_pinn.py` | Alignment (R11) | R11 configs | `runs/r11_causal_alignment/pinn/…` | Scientific execution |
| `experiments/run_pipeline.py` | Orchestration | stage selection | `runs/<stage>/…` | Scientific execution |
| `experiments/train.py` | Training (v2 core) | `--config` file | run logs + checkpoints | Scientific execution |

The WP2 contracts for the audit/checksum/dependency utilities are binding:
[`docs/audit_script_contracts.md`](../docs/audit_script_contracts.md) and
[`docs/audit_script_side_effects.json`](../docs/audit_script_side_effects.json).

### 5.1 Classification of the campaign layer

Every campaign script carries two independent labels: **role** (why it exists)
and **status** (whether it is a live entry point). Roles are not exclusive — a
reporting script can also be write-capable.

Role codes: `EXP` production experiment runner · `AN` analysis/reporting ·
`VER` evidence verifier · `CKPT` checkpoint/aligner utility · `LEG` legacy/exploratory ·
`WR` write-capable utility.

Status codes: `active` (confirmed, documented entry point) · `historical`
(committed output, not on a current entry path) · `uncertain` (no committed
output found and no documented invocation; cannot be confirmed either way).

`LEG` is retained in the vocabulary but currently has no members: the legacy
v4.1 modules are still shaped as runnable experiment runners, so they are
`EXP, WR` + `historical` rather than `LEG`. Use `LEG` only if a module is
discovered that is genuinely exploratory scaffolding rather than an experiment
with committed artifacts.

| Script | Role | Status | Why the status |
| --- | --- | --- | --- |
| `experiments/r14_train_pinn_checkpoints.py` | EXP, WR | active | Named in the R14 guide; used to train seeds 11/22/33 |
| `experiments/r14_replicate_alignment.py` | EXP, WR, CKPT | active | Produced all 306 alignments; source of `_load_custom_pinn` |
| `scripts/run_r15_identity_controls.py` | EXP (evaluation), WR | active | Produced the 108 controls; fully documented |
| `scripts/check_r15_identity_controls.py` | VER | active | Read-only gate; runs in the acceptance sequence |
| `scripts/check_r{11,12,13,14,15}_grounded.py` | VER | active | All five pass on this baseline |
| `scripts/check_results_grounded.py` | VER | active | CI `evidence-integrity.yml` entry point |
| `scripts/final_repo_audit.py` | VER | active | CI `software-quality.yml` entry point |
| `scripts/refresh_r14_checksums.py` | VER, WR | active | `--check` is the manifest gate; `--write` is opt-in |
| `scripts/refresh_r13_checksums.py` | VER, WR | active | Same contract; reports the 37-missing gap |
| `scripts/audit_r14_checkpoints.py` | VER, CKPT | active | Checkpoint inventory, read-only |
| `scripts/audit_r14_4_readiness.py` | VER | active | Cross-PDE readiness, read-only |
| `scripts/audit_r14_7_readiness.py` | VER | active | Architecture/layer readiness, read-only |
| `scripts/audit_r14_repository_state.py` | VER | active | Repository-state audit, read-only |
| `scripts/check_dependency_licences.py` | VER, WR | active | Dependency provenance, `--check` default |
| `scripts/analyze_r14_burgers.py` | AN, WR | active | Produces `burgers/analysis/` |
| `scripts/analyze_r14_family.py` | AN, WR | active | Produces Poisson/Allen–Cahn/alt-arm analysis |
| `scripts/analyze_r14_cross_pde.py` | AN, WR | active | Produces `statistics/cross_pde_*`, `power_update*` |
| `scripts/analyze_r14_robustness.py` | AN, WR | active | Produces `statistics/robustness*` |
| `scripts/analyze_r14_6.py` | AN, WR | active | Derivative arm analysis |
| `scripts/analyze_r14_7.py` | AN, WR | active | Architecture/layer consolidation |
| `scripts/distribution_r14.py` | AN, WR | active | Secondary distribution endpoints (no CLI — see §9) |
| `scripts/inventory_r15_runs.py` | AN, WR | active | `paper/r15_fidelity/run_inventory.json`; asserts 306 |
| `scripts/generate_r15_tables.py` | AN, WR | active | 9 LaTeX tables |
| `scripts/generate_r15_supplementary.py` | AN, WR | active | 6 supplementary CSVs |
| `scripts/make_r15_figures.py` | AN, WR | active | 6 PDF figures |
| `experiments/r11_das_pinn.py` | EXP, WR | active | Produced the 13 R11 checkpoints |
| `experiments/r11_das_synthetic.py` | EXP | historical | Planted-feature gate; passed, not re-run |
| `experiments/r12_input_counterfactuals.py` | EXP, CKPT | active | Source of `NoOpHook`/`FullDonorHook` |
| `experiments/r12_distribution_audit.py` | EXP, WR | historical | R12 evidence committed |
| `experiments/r12_intervention_path.py` | EXP, WR | historical | R12 evidence committed |
| `experiments/r12_parameter_sensitivity.py` | AN, WR | active | No parser; writes `metrics/parameter_sensitivity.json`; step 9 of `publication/reproduction_instructions.md` |
| `experiments/r12_solver_validation.py` | AN, WR | active | No parser; writes `metrics/solver_validation.json`; step 9 of `publication/reproduction_instructions.md` |
| `experiments/r13_physics_das.py` | EXP, CKPT | active | Source of `_eval` used by R14 |
| `experiments/r13_autograd_audit.py` | EXP, WR | historical | R13 evidence committed |
| `experiments/r13_distribution_calibration.py` | EXP, WR | historical | R13 evidence committed |
| `experiments/r13_{burgers,poisson,allen_cahn}_replication.py` | EXP, WR | historical | R13.5.3.2 evidence committed |
| `experiments/r13_{derivative,distribution,cl}_das.py` | EXP, WR | historical | R13 pilots, superseded by R14 |
| `experiments/r13_random_control.py` | EXP, WR | historical | Has a parser (`--pde/--arch/--seed`); wrote `objectives/derivative_das/random_control_burgers_fourier_seed7.json` |
| `experiments/r13_bc_ic_gradient_audit.py` | EXP, WR | historical | Has a parser; wrote `bc_ic_gradient_audit.{json,csv}` under all three `*_replication/` dirs |
| `experiments/r13_residual_reconciliation.py` | AN | historical | R13.5.0 reconciliation |
| `scripts/r11_*.py`, `scripts/run_r11_*.sh` | AN, WR / driver | historical | Report-level R11 evidence committed |
| `scripts/summarize_r13*.py` | AN, WR | historical | Report-level R13 evidence committed |
| `scripts/distribution_r13_replication.py` | AN, WR | historical | R13.5.3.2 secondary endpoints |
| `scripts/reeval_r13_bc_ic.py`, `scripts/reconstruct_r13_pilot_coords.py` | AN, WR | historical | Re-evaluation utilities for committed aligners |
| `scripts/verify_r13_replication_frozen.py` | VER, WR | historical | Frozen-weight evidence for R13.5.3.2 |
| `scripts/run_r12_fidelity.sh` | driver | active | R12 block driver; step 9 of `publication/reproduction_instructions.md` |
| `experiments/run_pipeline.py` | EXP, WR | active | 15-stage orchestrator for stages 1–15 |
| `experiments/train.py` | EXP, WR | active | v2-core single-config trainer |
| `scripts/reproduce_main_results.sh` | driver | active | Rebuilds stages 2–15 from committed artifacts |
| `scripts/run_smoke_test.sh` | driver | active | CPU smoke test |
| `scripts/generate_tables.sh`, `scripts/generate_figures.sh` | driver | active | Publication rebuild |

Status is decided by **committed artefacts and documented invocations**, not by
Python import graph. CLI tools and shell-invoked scripts leave no static
reference by design, so "no importer" is not evidence of disuse. The four
modules first marked `uncertain` here were reclassified once their outputs were
located under `runs/` and their invocations found in
`publication/reproduction_instructions.md`. After that pass **no script in this
table is left as `uncertain`** — every listed script could be placed by its
committed output. The status remains in the vocabulary because new scripts, or scripts
whose outputs have not yet been identified, must be recorded as uncertain rather
than guessed active or dead. Per the roadmap, anything uncertain is classified
before deletion.

The v4.1 reconciliation modules (`r1_…`–`r9_…`, `architecture_boundary`,
`operator_*`, `ntk_bridge`, `sota_baselines`, `controller_failure_battery`,
`monitor_label_audit`, `positive_control`, `qualification`, `pca_causal`,
`causal_abstraction`, `dimensional_boundary*`, `width_scaling`) are all
`EXP, WR` and `historical`: their outputs are committed under `runs/` and they
are catalogued in [`docs/experiment_matrix.md`](../docs/experiment_matrix.md).

### 5.2 Source/documentation discrepancies (recorded, not fixed)

Found while writing these guides. Each is a documentation or tooling defect
that was deliberately **not** repaired in WP3, per the documentation-only
scope. Treat them as follow-up items.

| # | Discrepancy | Evidence | Suggested owner |
| --- | --- | --- | --- |
| D1 | Method is named `pde_reweighted` in the preregistration but `pde_norm` in code and every artifact | `docs/r14_protocol.md` §2 vs `MODES` in both R14 runners | Documentation fix |
| D2 | `distribution_r14.py` has no argument parser, so any flag — including `--help` — runs the full analysis and rewrites 18 frozen JSON files | `scripts/distribution_r14.py` (no `argparse`) | WP4/WP6 (shared guard) |
| D3 | `analyze_r14_{burgers,6,7}.py`, `inventory_r15_runs.py`, `generate_r15_*.py`, `make_r15_figures.py` also have no parser and write on execution | same pattern | WP4/WP6 |
| D4 | Analysis and R15 generator scripts write directly into frozen roots, bypassing `scripts/audit_io.py` entirely | `prepare_output` is imported only by the seven WP2 utilities | WP4/WP6 |
| D5 | `r14_replicate_alignment.py` trains a PINN when a checkpoint is missing, rather than failing | `_build_or_load_pinn` with `reuse_checkpoint=True` | WP4/WP6 (explicit failure) |
| D6 | `r14_train_pinn_checkpoints.py` has no `--force` and no skip check, so a re-run silently overwrites a committed checkpoint | runner body | WP4/WP6 |
| D7 | `analyze_r14_burgers.py` hard-codes Burgers paths and a fixed output directory, unlike `analyze_r14_family.py` | `BASE`/`OUT` module constants | WP4/WP6 (consolidation) |
| D8 | `script_inventory.md` still reports baseline `689ca28` counts (33 unreferenced scripts, 7 modules) that no longer describe this tree | `docs/script_inventory.md` §2 | WP3 follow-up |
| D9 | The roadmap names `docs/campaign_entry_points.md` and `docs/baselines.md` as WP3 deliverables; this guide covers that need in `experiments/README.md` §5.1 instead | `docs/repository_refactor_roadmap.md` §WP3 | Roadmap reconciliation |
| D10 | `summary.json` in the R15.5.0 evidence embeds a wall-clock timestamp, so the file is not byte-reproducible even with identical controls | `generated_utc` field | Documented, not changed |

D1, D9 and D10 are documentation-level. D2–D8 are behaviour-level and belong to
the refactor work packages; changing them here would have violated the WP3
scope.

## 6. Analysis and evaluation utilities

`scripts/` holds the operator-facing layer. Relevant groups:

| Group | Files | Writes |
| --- | --- | --- |
| R14 analyses | `analyze_r14_{6,7,burgers,cross_pde,family,robustness}.py`, `distribution_r14.py` | yes, into frozen R14 paths |
| Grounding gates | `check_r11_grounded.py` … `check_r15_grounded.py`, `check_results_grounded.py`, `final_repo_audit.py` | no |
| Checksum/audit utilities | `refresh_r{13,14}_checksums.py`, `audit_r14_*.py`, `check_dependency_licences.py` | only with explicit `--output` / `--write` |
| R15 generators | `inventory_r15_runs.py`, `generate_r15_tables.py`, `generate_r15_supplementary.py`, `make_r15_figures.py` | `paper/r15_fidelity/…` |
| Publication generators | `generate_tables.py`, `generate_figures.sh`, `generate_r11_*.py`, `generate_r12_tables.py`, `generate_r13_tables.py` | `paper/…` |
| Campaign drivers | `run_r11_*.sh`, `run_r12_fidelity.sh`, `run_full_pipeline.sh`, `reproduce_main_results.sh`, `run_smoke_test.sh` | shell drivers |

Several of these are *not* guarded and have no CLI at all; the
consequence is documented in §9 and in the R14 guide.

## 7. Evidence and artifact organization

```text
runs/r11_causal_alignment/     R11 PINNs, aligners, reports; checksums.sha256 (166)
runs/r12_fidelity/             R12 block
runs/r13_physics_fidelity/     R13 objectives, audits, replications
runs/r14_replication/          R14 campaign; checksums.sha256 (737)
  burgers|poisson|allen_cahn/  seed<k>/{<mode>_init<k>.{json,pt},manifest.json}
                               analysis/, analysis_n6/, checkpoints/, logs/
  burgers_fixed_budget/        Burgers N=5 fixed-budget sensitivity
  r14_6_derivative/            derivative-aware Burgers arm
  r14_7_arch/                  Poisson/Fourier architecture variant
  r14_7_layers/                Burgers intervention-layer sweep
  configs/                     preregistered protocol + training configs
  audits/                      frozen audit reports
  statistics/                  consolidated summaries, bootstrap, power
runs/r15_submission/           R15.5.0 identity controls + publication evidence
```

Rules that the evidence layout encodes:

- One directory per campaign; one directory per checkpoint per campaign arm.
- A run is identified by `(<family>, <seed>, <mode>, <init>)`.
- Every run directory carries a `manifest.json` with the checkpoint SHA-256,
  the resolved `field_scale`, the coordinate hashes and the run list.
- Both campaign roots have a `checksums.sha256` that is the freeze boundary.

## 8. Reproducibility requirements

- **Coordinates** are drawn on CPU and then moved to the target device
  (`causal_alignment/coordinate_sets.py::make_coordinate_sets_deterministic`),
  so hashes are identical on CPU and CUDA. Do not "re-draw on the device".
- **Parameter splits** are deterministic and disjoint: `n_values=17` gives
  9 train / 4 validation / 4 test parameter values
  (`counterfactual_dataset.split_parameter_values`), and the 4 test values
  enumerate 12 ordered pairs × 8 coordinates = **96 held-out rows**.
- **Seeds**: R14 aligner init `k` uses `init_seed = pinn_seed + 101·k`;
  coordinates use `pinn_seed + 600`; the test enumeration uses
  `pinn_seed + 33`. The seed-123 checkpoint is retained, not replaced.
- **Selection** is by each method's own validation objective every 250 steps of
  a 2000-step budget; the test set is locked and never used for selection.
- **Field scale** comes from training parameters only (`compute_scales`).
- **Environment**: record device, torch version, thread count and wall time
  (`docs/reproducibility.md`, `scripts/capture_environment.py`).

The reported PDE residual is a **sample-based estimator over the 96 held-out
coordinate rows** (`causal_alignment/residual_metrics.py`), not an exact
continuum norm.

## 9. Safe execution policy

Three classes, applied to this package:

**A. Read-only verification — safe on a frozen tree.**
`check_r{11,12,13,14,15}_grounded.py`, `check_results_grounded.py`,
`final_repo_audit.py`, `check_r15_identity_controls.py`,
`audit_r14_*.py` (default), `refresh_r{13,14}_checksums.py --check`,
`check_dependency_licences.py --check`.

**B. Candidate-output generation — safe if the output path is explicit and new.**
`refresh_r{13,14}_checksums.py --write --output <new path>`,
`check_dependency_licences.py --write --output <new path>`,
`audit_r14_*.py --output <new path>`.

**C. Scientific execution — never on a frozen tree without intent.**
Both `r14_*` experiments, `run_r15_identity_controls.py`, every
`analyze_r14_*`, `distribution_r14.py`, `generate_r15_*`,
`make_r15_figures.py`, `inventory_r15_runs.py`, and the shell drivers.

Rules:

1. Do not run class C against `runs/` unless you intend to produce new
   evidence in a scratch copy. `runs/r11_causal_alignment/` and
   `runs/r14_replication/` are protected by the WP2 guard, but the guard is
   only wired into the audit/checksum utilities — the analysis scripts write
   directly and bypass it.
2. Seven scripts have no argument parser and write on import-free `main()`
   execution: `analyze_r14_burgers.py`, `analyze_r14_6.py`, `analyze_r14_7.py`,
   `distribution_r14.py`, `inventory_r15_runs.py`, `generate_r15_tables.py`,
   `generate_r15_supplementary.py`, `make_r15_figures.py`. Running any of them
   — even with `--help` — executes the work. Verify with a dry run in a copy.
3. Do not present a class C command as a verification command. The grounding
   gates exist for that purpose.
4. Verification of a manifest is `sha256sum -c <manifest>`, not a refresh.

## 10. Related documentation

- [`docs/audit_script_contracts.md`](../docs/audit_script_contracts.md) — binding CLI contracts for the audit/checksum utilities
- [`docs/audit_script_side_effects.json`](../docs/audit_script_side_effects.json) — machine-readable side-effect inventory
- [`docs/repository_architecture.md`](../docs/repository_architecture.md) — module and dependency map
- [`docs/script_inventory.md`](../docs/script_inventory.md) — complete file inventory and reference counts
- [`docs/repository_health_audit.md`](../docs/repository_health_audit.md) — H1–H6 findings and status
- [`docs/repository_refactor_roadmap.md`](../docs/repository_refactor_roadmap.md) — WP1–WP10 plan and gates
- [`docs/r14_protocol.md`](../docs/r14_protocol.md) — R14 preregistration
- [`docs/r14_checkpoint_quality_protocol.md`](../docs/r14_checkpoint_quality_protocol.md) — checkpoint admission gate
- [`docs/r14_4_cross_pde_protocol.md`](../docs/r14_4_cross_pde_protocol.md), [`docs/r14_7_protocol.md`](../docs/r14_7_protocol.md) — cross-PDE / architecture pre-registrations
- [`docs/r14_runner_guide.md`](../docs/r14_runner_guide.md) — R14 operational guide
- [`docs/r15_identity_control_runner.md`](../docs/r15_identity_control_runner.md) — R15.5.0 runner and verifier
- [`docs/r15_5_submission_plan.md`](../docs/r15_5_submission_plan.md) — submission tracker
- [`docs/experiment_matrix.md`](../docs/experiment_matrix.md) — claim → experiment → command → artifact map for the v3 stages
- [`causal_alignment/README.md`](../causal_alignment/README.md) — DAS conventions
- [`ARCHITECTURE.md`](../ARCHITECTURE.md) — v2 core (pinn/sae/interventions/monitoring/controller)
