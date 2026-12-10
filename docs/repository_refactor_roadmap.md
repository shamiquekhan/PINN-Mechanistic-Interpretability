# Repository refactor roadmap

**Baseline:** `689ca28` (R15.4 camera-ready validation)
**Post-WP1 review:** `6bd50b7` (submission branch `research/r15-submission`)
**Audit branch:** `research/repository-audit`
**Status:** Phase 0 review completed 2026-12-09; Phase 1 completed at
`6bd50b7`. No refactor, move or deletion is authorised by this document.
Phase 2 starts only after explicit approval of this roadmap. Phase 3 needs a
separate refactor approval; Phase 4 is release work, not routine cleanup.

## 1. Constraints

1. **Evidence before code.** Fix distribution and traceability before
   restructuring anything.
2. **Frozen paths are immutable.** `runs/r11_causal_alignment/`,
   `runs/r12_fidelity/`, `runs/r13_physics_fidelity/`,
   `runs/r14_replication/`, `data/`, `paper/main.tex`, `paper/sections/` and
   `paper/references.bib` are not moved or rewritten. A correction is a new
   documented deviation, never a silent edit.
3. **Behaviour-preserving refactors only.** Numerical changes, new
   tolerances, new seeds or new endpoints are research changes and need their
   own protocol.
4. **No deletion from a static inventory.** “Unreferenced” is a documentation
   finding, not an orphan-code verdict.
5. **One work package per branch and commit.** Each package has a pre/post
   verification record and a rollback.
6. **No migration without parity.** Any moved path is copied, hash-verified,
   shimmed at the old location, and only then retired.
7. **Review gates are real.** Phase 3 needs a separate approval after
   Phases 1-2 are green.
8. **Read/check/audit tools do not mutate evidence.** They default to stdout
   or a check-only result. Mutation requires an explicit output path outside
   the frozen roots.
9. **CI protects the scientific boundary.** A green build must include the
   relevant grounding gates, not only the unit suite.

## 2. Component classification

The audit distinguishes four classes. This classification authorises no move;
it defines what may be changed later.

| Class | Components | Rule |
| --- | --- | --- |
| Canonical active | `pinn/`, `sae/`, `interventions/`, `analysis/`, `operators/`, `monitoring/`, `controller/`, `pinn_logging/`, `causal_alignment/`, `scripts/run_r15_identity_controls.py`, `scripts/check_r15_identity_controls.py`, publication generators | May be fixed and tested; public interfaces kept stable |
| Canonical frozen | `runs/r11_*` … `runs/r14_*`, `data/`, `paper/main.tex` + sections + references, R11-R14 scientific runners and numerical code, `docs/r11_*` … `docs/r14_*` | Read-only; additions only through a documented evidence package. Maintenance/audit tools may be hardened in WP2 without changing numerical outputs or frozen artifacts. |
| Historical but reproducible | v4.3 `experiments/run_pipeline.py`, `experiments/r1_*` … `r9_*`, `paper/arxiv_package/`, `paper/r11_focused/`, `docs/paper_draft.md`, `ieee/` | Keep runnable or clearly marked historical; no silent removal |
| Exploratory / one-off | R13 per-family summaries, R14 secondary analyses, unreferenced readiness scripts | Classify before any consolidation; keep until a replacement is proven |

`paper/r15_fidelity/` is active manuscript output. Its tables and figures are
generated; the `.tex` sections are hand-edited and are not part of the
refactor scope.

## 3. Target state

The top-level layout stays. Moving packages would break frozen paths, docs
and reviewer instructions for little benefit. The target state adds five
things:

1. **A campaign entry-point registry** — one table naming every R11-R15
   runner, analysis and gate, with the command, input, output and freeze
   status.
2. **A shared frozen-checkpoint loader** — `causal_alignment/checkpoint_loading.py`
   with hash, dtype, device, frozen-parameter and optimizer-inactivity
   checks. Existing private names remain as aliases.
3. **Check-by-default maintenance tools** — all four `audit_r14_*` scripts,
   both checksum refreshers and the misnamed dependency-licence recorder
   cannot write without an explicit `--output`/`--write` path outside the
   frozen roots.
4. **A single provenance index** — generated from the existing manifests,
   covering v4.3, R11-R15 and R15.5, with claim-ID and path uniqueness checks.
5. **A storage policy** — large raw evidence stays local or in an external
   archive; small frozen evidence required for reproduction is committed.
   The threshold is evidence role, not file size alone.

No module is renamed in the target state. New shared code lives beside the
old code and is adopted incrementally.

## 4. Phases and gates

| Phase | Scope | Entry gate | Exit gate | Approval | Status |
| --- | --- | --- | --- | --- | --- |
| 0. Audit | Four read-only documents | Baseline `689ca28` | Documents reviewed; findings accepted or amended | Human review | **Complete 2026-12-09** |
| 1. Evidence completeness | WP1 | Phase 0 accepted | Clean clone: 737/737 R14 checksums, 13/13 checkpoints, R14 gate passes; R15.5.0 controls reproducible | R15.5 owner | **Complete `6bd50b7`** |
| 2. Safety and documentation | WP2, WP3, WP5 | Phase 0 accepted; Phase 1 green | Check-mode tests pass; registry covers all canonical entry points; R14 runner guides exist; campaign gates run in CI; frozen diff empty | Maintainer | **Complete** (PR #1, `03001f3`) |
| 3. Behaviour-preserving consolidation | WP4, WP6 | Phase 2 green; separate refactor approval | Byte-identical generated outputs; 345 passed CPU-only; all gates; frozen diff empty | Refactor reviewer | Ready, awaiting separate refactor approval |
| 4. Storage, R11 provenance and release hygiene | WP7, WP8, WP9, WP10 | Phase 3 green; R15.5 evidence complete | Provenance index parity; R11 availability decision recorded; archive verified; licences reviewed; no broken links | Release owner | Blocked |

Phases 2-4 do not block the R15.5 scientific work. R15.5.0 needs only WP1.
R15.5.1 (Poisson power) and R15.5.2-R15.5.5 proceed independently; do not start
a Poisson expansion before the R15.5.1 protocol is reviewed.

**Phase 2 delivered.** WP2 `269461b` (with integration `ad49720`), WP3
`7bf0011` and WP5 `d5702a8` are in `main` via PR #1 (`03001f3`). The four CI
workflows and `scripts/verify_all.sh` are the current acceptance path; the
roadmap's Phase 2 prerequisite notes are retained as the original plan.

## 5. Work packages

### WP1 — Evidence completeness (Phase 1) — **COMPLETE**

**Status:** completed on `research/r15-submission`; evidence commit `5389f1b`,
counts correction `8116a15`, final clean-clone record `6bd50b7`.

**Objective:** make the frozen R14/R15.5 evidence reproducible from a clean
checkout without changing any frozen bytes.

**Prerequisites:** Phase 0 accepted; clean baseline `689ca28`; R11 checkpoint
inventory available.

**Files affected:** 13 R11 checkpoints under
`runs/r11_causal_alignment/pinn/`, 43 R14 logs under
`runs/r14_replication/`, six R15.5.0 evidence files under
`runs/r15_submission/identity_controls/`, `scripts/run_r15_identity_controls.py`,
`scripts/check_r15_identity_controls.py`,
`tests/unit/test_r15_identity_controls.py`, two R15.5 documents and two
publication CSVs.

**Scope:** force-add the exact R14/R15.5 evidence without changing bytes; add
the read-only verifier and focused tests; remove the runner’s import-time CUDA
environment mutation; keep the R12 and R15.5.0 tiers separate.

**Outcome**

- Force-added the 13 inventory checkpoints and 43 logs **unchanged**, using
  explicit per-file staging rather than `git add -f runs/`.
- Did **not** weaken `.gitignore`; the exact evidence paths were force-added.
  This resolves the present manifest but does not remove the recurrence risk
  tracked as L5.
- Added the read-only R15.5.0 verifier and 15 focused tests.
- Removed the runner’s import-time `CUDA_VISIBLE_DEVICES` mutation; the stored
  108 records were not regenerated.
- Kept R12 controls and the R15.5.0 tier separate.

**Frozen-artifact protection:** no checkpoint, log, aligner, manifest or
manuscript byte was edited. Checkpoint and aligner hashes were checked before
and after evaluation.

**Tests:**

```bash
sha256sum -c runs/r14_replication/checksums.sha256          # 737/737 OK
sha256sum -c runs/r15_submission/identity_controls/checksums.sha256  # 5/5 OK
python scripts/check_r15_identity_controls.py               # 108/108
python -m pytest tests/unit/test_r15_identity_controls.py -q # 15 passed
python -m pytest tests/ -q                                  # 311 passed, 1 skipped
```

A tracked-file clean clone at `6bd50b7` passed all six grounding gates, the
R15.5 verifier and the full suite. R14 is 737/737 and R15.5.0 is 5/5.

**Acceptance gate:** met. R11 is **not** complete: 83/166 entries remain
unavailable (39 aligners, 13 pilot/alternate-architecture checkpoints, 31
logs). This is H6 and is owned by WP9; do not claim 166/166 historical
coverage.

> *At `6bd50b7`.* WP9 (`168cf7f`) subsequently resolved H6: the 83 originals
> were recovered and verified, and R11 now verifies 166/166. This paragraph
> records the WP1 gate, not current state.

**Rollback:** `git rm --cached` the added evidence and revert the additive
scripts/docs; keep the local copies. Do not rewrite the frozen manifests.

**Actual effort:** one bounded WP1 work package.

### WP2 — Freeze safety (Phase 2) — **COMPLETE**

**Delivered:** audit and refresh tools are read-only by default with explicit
output paths (`269461b`), integration verified in `ad49720`; the audit-safety
contract is 13 tests and runs in `evidence-integrity.yml`.

**Objective:** make it impossible for an audit/check tool to rewrite frozen
evidence or tracked R14 configuration by accident.

**Prerequisites:** Phase 0 accepted; WP1 committed; explicit approval to start
Phase 2. Do not run any write mode on the frozen tree during development.

**Files affected:** `scripts/audit_r14_repository_state.py`,
`scripts/audit_r14_checkpoints.py`, `scripts/audit_r14_4_readiness.py`,
`scripts/audit_r14_7_readiness.py`, `scripts/refresh_r13_checksums.py`,
`scripts/refresh_r14_checksums.py`, `scripts/check_dependency_licences.py`,
`scripts/final_repo_audit.py` (documentation only), a new shared frozen-root
guard and `tests/unit/test_audit_safety.py`.

**Scope:**

- Make read-only the default for all four `audit_r14_*` scripts. Print the
  report to stdout; write only with an explicit `--output PATH`.
- Do not let `audit_r14_4_readiness.py` recreate or overwrite tracked training
  configs. Missing configs are a finding, not a silent repair.
- Give both checksum refreshers a `--check` default and require `--write` for
  mutation, with an expected-root hash guard.
- Treat `check_dependency_licences.py` as a provenance generator: require an
  explicit output path (or rename it in a separate compatibility change).
- Keep `final_repo_audit.py` read-only; document that it requires a clean
  `main` checkout and fails in feature worktrees by design.
- Add a shared guard that refuses writes under `runs/r11_*` … `runs/r14_*`,
  `data/` and the frozen manuscript paths unless an explicit override is
  supplied and recorded.

**Frozen-artifact protection:** four audit outputs and two configs are in the
R14 manifest. `repository_state.json` must remain
`0c79910a11b4482e00c21d9a913f6bb4cd16c2d035b5a4ae7e92617a98febe16`. Tests
must use temporary copies, never the live frozen tree.

**Tests:**

- Frozen hash unchanged after a default audit/check run.
- Explicit `--output` writes only to the requested path.
- An existing frozen output is never silently overwritten.
- Missing evidence is reported as a finding.
- Exit status distinguishes success from an audit finding.
- A negative test proves the frozen-root guard rejects a forbidden write.

**Acceptance gate:** all audit/check/refresh tools are read-only by default;
the four R14 hashes and `.gitignore` state are unchanged after a check run;
tests pass; `git diff` against frozen paths is empty.

**Rollback:** revert the commit. Check mode makes no data changes; write-mode
tests are confined to temporary directories.

**Indicative effort:** 0.5-1 day.

### WP3 — Documentation and registry (Phase 2) — **COMPLETE**

**Delivered:** campaign registry, R14 runner guides, script inventory and
current-status corrections (`7bf0011`); the registry is the basis for the
current README and CI references.

**Objective:** make the repository navigable and the production runners
reproducible without reading source filenames.

**Prerequisites:** Phase 0 accepted. Can run in parallel with WP2; must finish
before Phase 3. Use the post-WP1 tip `6bd50b7`, not the stale baseline counts.

**Files affected:** `docs/campaign_entry_points.md`, `docs/baselines.md`,
`experiments/README.md`,
`docs/experiments/r14_checkpoint_training.md`,
`docs/experiments/r14_replicate_alignment.md`,
`docs/experiments/r15_identity_controls.md`, `docs/experiment_matrix.md`,
`AGENTS.md`, `PROJECT_STATUS.md`, `README.md` and the CI test-count comment.

**Scope:**

- Add one campaign registry naming every R11-R15 runner, analysis, verifier
  and gate, with command, inputs, outputs, freeze status and one example.
- Document both R14 production runners: training versus evaluation, required
  checkpoints, configuration, coordinate generation, source-path behaviour,
  manifest outputs, failure/resume semantics and example commands.
- Document the R15.5.0 evaluation-only path and the read-only verifier.
- Add a baseline registry: v4.3 commit, R11/R12 tags, R13/R14 freeze commits,
  R15 baseline `689ca28`, R15.5 branch `6bd50b7`.
- Update governance/status documents that still describe R13 as the active
  extension or stop before R15.5.
- Correct test counts to 312 collected / 311 passed / 1 skipped and the
  post-WP1 script/test counts.
- Classify the baseline 33 unreferenced scripts and 7 modules as canonical,
  historical or one-off in the inventory. Do not delete.
- Record `ieee/` provenance and redistribution caveats; do not silently move
  the assets.

**Frozen-artifact protection:** docs-only changes. Do not edit
`docs/r11_*` … `docs/r14_*`; corrections go in a new note. Do not edit
`paper/main.tex`, sections, references or any run artifact.

**Tests:** link check; `git grep` for stale counts and “pending R15.5”; all
grounding gates unchanged; `git diff --name-only` contains no source, test,
run or manuscript path.

**Acceptance gate:** registry covers every canonical R11-R15 entry point;
both R14 runners have runnable examples; R15.5 is described as committed at
`6bd50b7`; no stale test-count claim remains; no code behaviour changes.

**Rollback:** docs-only revert.

**Indicative effort:** 1-1.5 days.

### WP4 — Shared checkpoint loader (Phase 3)

**Objective:** replace private cross-layer imports with one tested, read-only
checkpoint contract while preserving numerical behaviour.

**Prerequisites:** WP3 complete; Phase 2 green; **separate Phase 3 refactor
approval**. Do not change R15.5.0 evidence or tolerances.

**Files affected:** new `causal_alignment/checkpoint_loading.py`;
`experiments/r14_replicate_alignment.py` and
`experiments/r14_train_pinn_checkpoints.py` (compatibility aliases only);
`scripts/distribution_r14.py`, `scripts/audit_r14_7_readiness.py`,
`scripts/run_r15_identity_controls.py`; new
`tests/unit/test_checkpoint_loading.py`.

**Scope**

- Add `load_frozen_pinn`, `assert_frozen_parameters`,
  `assert_optimizer_inactive` and `quality_gate`.
- Keep `_load_custom_pinn` and `_quality` as aliases so old callers do not
  break during migration.
- Update the three private importers; do not merge DAS variants, change
  detach semantics or alter the evaluation objective.
- Check checkpoint hash, dtype/device placement, frozen weights and absence of
  optimizer state.

**Frozen-artifact protection:** loaders open checkpoints read-only; no
checkpoint, aligner, coordinate or manifest is rewritten. Numerical parity is
required on a sampled checkpoint before adoption.

**Tests:** missing checkpoint; hash mismatch; dtype/device placement; frozen
weights; optimizer with no state; quality-gate parity; one numerical
equivalence check against the old loader; R15.5 control test suite.

**Acceptance gate:** no private cross-layer imports remain; focused tests and
full suite pass (311 passed / 1 skipped); R15.5 controls remain 108/108;
generated outputs and checkpoint/aligner hashes are unchanged.

**Rollback:** delete the new module and revert the three callers; the R14
aliases preserve the old surface. No evidence rollback is needed.

**Indicative effort:** 1-2 days.

### WP5 — CI hardening (Phase 2) — **COMPLETE**

**Delivered:** the four-workflow CI (`software-quality.yml`,
`scientific-regression.yml`, `evidence-integrity.yml`, `publication.yml`), a
blocking Ruff E9/F ratchet, separate integrity/coverage verdicts and
`scripts/verify_all.sh` (`d5702a8`); merged in PR #1 (`03001f3`). The original
workflow file list below is retained as the pre-implementation plan.

**Objective:** make scientific traceability and lint regressions fail CI, while
keeping pull-request jobs practical.

**Prerequisites:** WP1 complete (met: evidence is tracked); WP2 tests available
so check-mode tools are CI-safe. Do not weaken `final_repo_audit.py` because a
development branch is intentionally dirty.

**Files affected:** `.github/workflows/tests.yml`,
`.github/workflows/lint.yml`, `.github/workflows/repository-check.yml`,
`.github/workflows/results_check.yml`, a new grounding/publication workflow
if needed, and documentation of the full local verification command.

**Scope**

- **Fast unit job (every push/PR):** imports, Ruff E9/F, CPU unit tests,
  synthetic gradients and basic configuration validation.
- **Scientific correctness job:** PDE operators, coordinate determinism,
  graph preservation, residual metrics and loss-function regressions.
- **Research grounding job:** R11-R15 grounding gates, R14 737-entry
  manifest, 13-checkpoint inventory, R15.5 5/5 evidence and the read-only
  verifier. Run on scientific-code/evidence changes and always on `main`.
- **Publication job:** evidence matrix, figure/table generation, bibliography
  and LaTeX/PDF checks when paper or generator paths change.
- Add path filters so unit tests run broadly, while full evidence verification
  runs on merges to the protected branch and before release.
- Make Ruff E9/F blocking; keep formatting advisory until the codebase is
  clean. Remove the duplicate `results_check.yml` step or make it the single
  source.
- Document one full verification command that works in a clean clone.
- Protect `main`: unit tests, Ruff, scientific regressions, relevant grounding
  checks and no uncommitted/untracked evidence at release time.

**Frozen-artifact protection:** CI never rewrites evidence; all audit/check
tools run in default read-only mode. The R15 verifier and manifest checks are
read-only.

**Tests:** run every job command locally; validate workflow YAML; in a
temporary copy remove one manifest entry and confirm the grounding job fails;
confirm a clean clone passes the full command.

**Acceptance gate:** a broken R11-R15 gate, missing checkpoint/log or R15
verifier failure fails CI; lint E9/F is blocking; the duplicate results job is
resolved; protected-branch requirements are documented.

**Rollback:** workflow-only revert; no research artifact changes.

**Indicative effort:** 0.5-1 day.

### WP6 — Consolidation of gates and generators (Phase 3)

**Objective:** remove duplicated plumbing without changing any output,
threshold, rounding rule or sample size.

**Prerequisites:** Phase 2 green; WP4 accepted; **separate Phase 3 refactor
approval**. Consolidation starts only after the registry identifies the
canonical implementation.

**Files affected:** the seven grounding/audit scripts, R13/R14 summary
families, checksum/manifest writers, table/figure generators and new snapshot
tests. No frozen run, manuscript or data path.

**Scope**

- One checksum/manifest utility used by R13, R14 and R15.5 wrappers.
- One parameterised grounding-gate core; per-campaign scripts remain thin
  entry points with their existing thresholds.
- Shared LaTeX/JSON helpers for table generators; shared Matplotlib style for
  figure generators.
- Snapshot tests that compare generated tables/figures byte-for-byte before
  and after.
- Do not merge Standard DAS, derivative-aware DAS, distribution-aware DAS,
  MMD and PDE-reweighted DAS into a generic `universal_das.py`. Their
  scientific meanings differ and must remain explicit.

**Frozen-artifact protection:** no frozen artifact is touched; generators
write to temporary or generated-output paths during parity tests. Thresholds,
rounding, seeds and sample sizes are copied exactly.

**Tests:** byte-identical output hashes; all grounding gates; full suite
(311 passed / 1 skipped); snapshot tests; frozen diff empty.

**Acceptance gate:** every consolidated path is byte-identical on sampled
outputs; per-campaign entry points and thresholds still exist; no frozen path
changes; rollback is per-wrapper.

**Rollback:** revert each wrapper independently; old scripts remain until
parity is proven.

**Indicative effort:** 3-5 days.

### WP7 — Provenance index and storage (Phase 4)

**Objective:** make provenance queryable and storage sustainable without
turning an incomplete collection into a false completeness claim.

**Prerequisites:** Phase 3 green; WP9 has recorded the R11 availability
decision; WP3 registry accepted.

**Files affected:** new `publication/artifact_index.json`, storage-policy and
restore documentation, optional `.gitattributes`/LFS configuration only after
a restore drill. No frozen evidence is moved.

**Scope**

- Generate `publication/artifact_index.json` from the existing manifests:
  campaign, path, SHA-256, claim IDs, presence/missing status and freeze
  status.
- Include the R11 availability manifest from WP9; distinguish present,
  verified and intentionally local-only entries.
- Check uniqueness of claim IDs and paths; flag unindexed artifacts.
- Storage policy: commit small frozen evidence required for reproduction;
  keep raw/large evidence local or in a DOI-bearing archive; document the
  threshold and restore procedure.
- Optional: migrate large raw runs to Git LFS only after a restore drill.
- `git gc`/worktree prune for the 232 MiB pack is maintenance, not a
  provenance change.

**Frozen-artifact protection:** index generation is additive and read-only
over `runs/`, `data/` and `paper/`. LFS migration is prohibited until a tested
reverse migration and restore drill exist.

**Tests:** index covers v4.3 (33), R14 (737), R11 present/missing entries,
R12/R13 manifests and R15.5 (5/5); no duplicate claim IDs or paths; a restore
drill reproduces three sampled hashes; missing R11 entries are reported as
missing, never as verified.

**Acceptance gate:** the index agrees with every source manifest; no false
166/166 claim; storage policy has a documented restore path; no frozen diff.

**Rollback:** index and policy are additive; LFS migration must have a tested
reverse migration before adoption.

**Indicative effort:** 2-3 days.

### WP8 — Historical separation (Phase 4)

**Objective:** reduce ambiguity between current, historical and vendored
material without moving frozen evidence.

**Prerequisites:** Phase 3 green; WP7 index available; release-owner approval.

**Files affected:** historical paper trees, documentation indexes,
`paper/arxiv_package/`, `paper/r11_focused/`, `ieee/` (or a documented
decision to keep it), and redirect/index documents. No `runs/` path.

**Scope**

- Mark historical paper trees and docs consistently (a header or an
  `archive/` index, not a silent move).
- If moved, use the migration protocol in §6 and keep redirects.
- Move vendored `ieee/` assets to `third_party/ieee/` with a licence note, or
  document why they stay.
- Never move frozen evidence or the frozen v4.3 manuscript paths.

**Frozen-artifact protection:** `runs/r11_*` … `runs/r14_*`, `data/`,
`paper/main.tex`, sections and references remain in place. Migration uses
copy → hash → shim → verify → retire.

**Tests:** all links resolve; `git grep` finds no stale paths; frozen diff
empty; a sample of moved assets hash-matches its source.

**Acceptance gate:** historical/current boundaries are explicit; redirects
work; no frozen path moved or rewritten; licence note exists for vendored
assets.

**Rollback:** redirects and the index make this reversible; restore the
original path from the recorded hash manifest.

**Indicative effort:** 1-2 days.

### WP9 — R11 historical evidence decision (Phase 4) — **COMPLETE (Option A)**

**Status:** completed on `research/wp9-r11-availability`; commit `168cf7f`.
**Result:** all 83 missing artifacts were recovered, hash-verified and
committed. R11 verifies **166/166** with **0 mismatches**. The availability
report is [`docs/r11_availability.md`](r11_availability.md).

**Objective:** resolve or precisely bound the 83 missing entries in the
166-entry R11 manifest without rewriting history.

**Prerequisites:** Phase 0 accepted; R14/R15.5 evidence remains green; access
to the original local campaign collection; no retraining.

**Outcome (Option A):** the 83 originals were found on the local `main`
worktree, verified against the frozen manifest (sha256 83/83, torch.load 52/52,
31 non-empty logs), and force-added unchanged. No checkpoint was retrained, no
manifest regenerated. The CI coverage floor for R11 was raised 83 -> 166 so a
future regression fails. See [`docs/r11_availability.md`](r11_availability.md).

**Method note — why Option A applied.** Option B (formally limit the claim)
was the fallback if the originals could not be hash-verified. It did not apply:
the 83 files survived only because the `main` worktree's disk was never
cleaned. The decision is therefore explicitly contingent — the recovery is a
one-time recovery from a single disk, not evidence that the ignore-pattern
defect is fixed. `.gitignore` still excludes `*.pt`/`*.log` repo-wide; WP9
added R11-scoped negations only.

**Files affected:** a new `docs/r11_artifact_availability.md` (and/or
`runs/r11_causal_alignment/availability.json`), the R15.5 provenance note,
publication limitations and claim maps. Exact missing artifacts may be
force-added only under Option A. The original
`runs/r11_causal_alignment/checksums.sha256` is never edited.

**Scope**

- Reconcile the 83 missing entries: 39 historical aligners, 13
  pilot/alternate-architecture checkpoints and 31 logs.
- **Option A:** if the originals exist, hash-match the frozen manifest and are
  redistributable, force-add them unchanged and verify 166/166.
- **Option B:** if they do not exist or are not needed for the manuscript
  claims, preserve the original manifest and add an availability manifest
  that names every missing path and reason. State that report-level
  reproduction is supported but complete historical-run reproduction is not.
- Update publication limitations and claim wording; do not describe the R11
  gate as a full-collection check.

**Frozen-artifact protection:** never retrain an old checkpoint and label it
historical; never regenerate the R11 manifest; never alter R14/R15 evidence.
Option A uses explicit per-file staging and hash verification.

**Tests:** inventory covers all 83 missing entries; every restored entry
hash-matches; missing entries have a recorded reason; the exact
`sha256sum -c` result is documented; R11/R14/R15 grounding remains green.

**Acceptance gate:** either Option A verifies 166/166 with zero mismatches, or
Option B records a bounded availability manifest and an explicit publication
limitation. No document claims 166/166 unless every entry is present and
verified.

**Rollback:** `git rm --cached` any Option A additions; keep local copies.
The availability note is additive and reversible.

**Indicative effort:** 1-2 days.

### WP10 — Licence and artifact provenance (Phase 4)

**Objective:** make public-release licensing and provenance explicit for code,
dependencies, data and third-party assets.

**Prerequisites:** WP7 index; release-owner approval. This is a documentation
and verification package, not a legal opinion.

**Files affected:** `publication/dependency_licences.md` (new or expanded),
`publication/dependency_versions.csv`, `docs/development_environment.md`,
`ieee/` provenance notes and a release checklist. No frozen artifact rewrite.

**Scope**

- Record exact version, licence, source and redistribution treatment for
  Python packages and transitive dependencies, external solver/reference code,
  datasets, checkpoints, LaTeX classes, vendored IEEE assets and included
  agent/skill licences.
- Check that the repository’s CC BY 4.0 licence is not assumed to cover
  third-party components automatically.
- Review the five R14 logs with absolute local paths as a disclosure decision;
  do not add new local paths to generated logs.
- Keep `check_dependency_licences.py` output reproducible and explicitly
  scoped.

**Frozen-artifact protection:** metadata only; no dependency upgrade, no
artifact rewrite, no checkpoint redistribution change without a separate
decision.

**Tests:** dependency-version check passes; every listed component has
version/licence/source/treatment; link and path checks pass; no secret or new
absolute path is introduced.

**Acceptance gate:** the public-release checklist has no unclassified
component; vendored assets have a licence decision; the repository licence and
third-party licences are distinguished; no frozen diff.

**Rollback:** docs-only revert.

**Indicative effort:** 1-2 days.

## 6. Migration protocol for any moved path

1. Record a SHA-256 manifest of the source tree.
2. Copy to the destination; do not delete the source.
3. Verify byte parity for every file.
4. Add a compatibility shim or redirect at the old path.
5. Update docs, scripts and tests; run all gates.
6. Remove the old path only after parity and review.
7. Record the migration commit and the restore command.

This protocol does not apply to `runs/r11_*` … `runs/r14_*`, `data/` or the
frozen v4.3 manuscript files. Those are never moved by this roadmap.

## 7. Success metrics

- A clean clone reproduces 33/33 v4.3 checksums, 737/737 R14 checksums,
  13/13 inventory checkpoints, R15.5.0 5/5 evidence and 108/108 controls.
- The full suite is stable at 311 passed / 1 skipped on CPU in a clean clone.
- CI runs R11-R15 grounding, manifest and verifier checks and fails on a
  missing or altered artifact.
- No required R14/R15.5 artifact remains untracked; the R11 availability
  decision is recorded and no document claims 166/166 without verification.
- Every canonical entry point appears in the registry, including both R14
  production runners.
- Frozen hashes are unchanged from `689ca28` except approved evidence
  additions.
- Consolidated generators produce byte-identical outputs and keep DAS variants
  scientifically distinct.
- Test counts agree across README, CI comments and docs.
- No secret is present; absolute-path disclosures are documented and no new
  local machine paths are added.
- Storage policy is documented and a restore drill has passed.

## 8. Non-goals

- No changes to hypotheses, endpoints, margins (`0.0015/0.003/0.006`), seeds,
  N=6 or the Poisson primary analysis.
- No retraining, re-alignment or new MMD/tolerance work.
- No retraining old checkpoints to fill the R11 historical manifest.
- No deletion of unreferenced scripts before classification.
- No moves of frozen evidence or frozen manuscript files.
- No relabelling of R12 controls as per-checkpoint R14 evidence.
- No generic `universal_das.py` that erases the distinction between Standard,
  derivative-aware, distribution-aware, MMD and PDE-reweighted DAS.
- No claim of 166/166 R11 completeness unless WP9 Option A verifies every
  entry.
- No expansion cohort chosen for a favourable result.
- No weakening `final_repo_audit.py` because a feature worktree is dirty.
- No venue selection, reviewer contact or submission action.
- No rewrite of the R15 manuscript as part of the refactor.

## 9. First actions after approval

1. Commit the reviewed four audit documents on
   `research/repository-audit`; do not include source-code changes.
2. ~~Approve Phase 2 and start **WP2 only**: make the four `audit_r14_*` scripts,
   both refresh scripts and the dependency recorder read-only by default.~~
   **Done:** WP2 `269461b`; integration `ad49720`.
3. ~~Run **WP3** (registry and R14 runner documentation) in parallel if needed,
   then **WP5** (CI grounding) after WP2's check-mode tests exist.~~
   **Done:** WP3 `7bf0011`; WP5 `d5702a8`; all three merged in PR #1.
4. ~~Start **WP9** as a read-only inventory of the 83 missing R11 entries; do not
   train or regenerate anything. Decide Option A/B only after the inventory.~~
   **Done** (`168cf7f`): Option A — all 83 recovered, hash-verified, 166/166.
5. Proceed with R15.5.1 (Poisson power update) independently of Phases 2-4.
6. Do not start WP4 or WP6 without a separate Phase 3 refactor approval; do
   not start WP7/WP8/WP10 before the Phase 4 entry gate.
