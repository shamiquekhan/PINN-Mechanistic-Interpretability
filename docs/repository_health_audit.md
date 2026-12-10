# Repository health audit

**Baseline:** `689ca28` (R15.4 camera-ready validation)
**Post-WP1 review:** `6bd50b7` (submission branch `research/r15-submission`)
**Audit branch:** `research/repository-audit`
**Mode:** read-only. Only this document and its three companions were created.
No code, evidence, frozen path or manuscript file was modified.

> **Status note (WP9, `168cf7f`).** This audit is a point-in-time record at
> `689ca28`/`6bd50b7` and is **not** rewritten. Its central R11 finding (H6,
> 83/166) has since been resolved: all 83 missing artifacts were recovered,
> hash-verified and committed. R11 now verifies **166/166** with 0 mismatches.
> See [`docs/r11_availability.md`](r11_availability.md). Read every 83/166 figure
> below as the state at the audit baseline, not as current state.

The findings below preserve the baseline evidence and add a post-WP1 status
review. The side-effectful repository-state audit was **not** executed during
the review; its source and the frozen hash were inspected instead.

## 1. Scope and method

The audit covers the whole repository at the baseline: core packages,
campaign code, tests, evidence, documentation, publication tooling, CI and
storage. It combines:

- static dependency and reference analysis (`docs/repository_architecture.md`,
  `docs/script_inventory.md`);
- fresh read-only verification in a clean worktree (unit tests, v4.3 and R14
  checksums, R11-R15 grounding gates, secret scan);
- checks of the frozen-artifact policy against what a fresh checkout actually
  contains;
- review of CI workflows, dependency/licence records and release documents;
- a post-WP1 review of the committed submission branch at `6bd50b7`, using the
  recorded clean-clone result and read-only manifest/inventory checks.

It is **not** a scientific peer review and does not re-derive any R11-R15
result. Claims are checked only for traceability and artifact presence.

## 2. Overall verdict

The repository is scientifically organised and unusually well documented for
a research codebase. Core code, campaign evidence, manuscript generation and
claim traceability are separated, and the v4.3 path is reproducible from a
clean checkout. No evidence was found that a reported claim is unsupported,
that a frozen result was altered, or that a credential is committed.

WP1 closed the distribution defect that dominated the initial audit. In the
clean clone at `6bd50b7`, 13 R11 checkpoints and 43 R14 logs are tracked, the
R14 manifest verifies **737/737**, the R15.5.0 evidence **5/5**, the identity
verifier **108/108**, and the full suite **311 passed, 1 skipped**. H1 and H2
are therefore resolved, not merely recorded.

The remaining high findings are **frozen-evidence safety**, **undocumented
production runners/private imports** and **CI grounding gaps**. The frozen
safety finding is broader than first reported: four `audit_r14_*` scripts,
not one, write files listed in the R14 manifest. A separate provenance finding
remains for the **broader R11 historical collection**: the manifest is
**83/166** in a clean clone, with 39 historical aligners, 13
pilot/alternate-architecture checkpoints and 31 logs unavailable. R11
report-level grounding is supported; complete historical-run reproduction is
not.

A second weakness is **frozen-evidence safety at the tooling level**: two
“refresh” scripts and four “audit” scripts can rewrite frozen files. One such
rewrite has already occurred and was restored by hash. Filenames and
docstrings are not a reliable safety boundary.

## 3. Verification evidence

Baseline commands were run in the clean audit worktree on 2026-12-09.
Post-WP1 results are from the clean clone of `6bd50b7` recorded in
`docs/r15_5_submission_plan.md`; they were rechecked read-only for this review.

| Check | Context | Result |
| --- | --- | --- |
| Unit suite | baseline `689ca28` | **296 passed, 1 skipped**, 23 warnings, 43.30 s |
| v4.3 checksums | baseline | **33/33 OK** |
| R14 checksums | baseline | **694 OK, 43 missing**, exit 1 |
| R14 grounding | baseline | **FAIL: 43 missing logs** |
| R11 checksums | baseline | **70/166 OK, 96 missing** |
| R11 checksums | post-WP1 `6bd50b7` | **83/166 OK, 83 missing**, 0 hash failures |
| R12 grounding | baseline | OK: 3 reports, 8 metric files |
| R13 grounding | baseline | OK: 3 autograd, 3 distribution audits |
| R15 grounding | baseline | OK: figures, tables, supplementary, matrix |
| Results grounding | baseline | OK: every registered claim grounded |
| Secret scan | baseline | no matches |
| Frozen v4.3 diff | baseline | empty |
| R14 checksums | post-WP1 `6bd50b7` | **737/737 OK** |
| R14 grounding | post-WP1 | OK |
| R15.5 evidence checksums | post-WP1 | **5/5 OK** |
| R15.5 verifier | post-WP1 | **108 controls, 18 checkpoints, 108 aligners OK** |
| R11-R15 + results gates | post-WP1 | all OK |
| R15.5 focused tests | post-WP1 | **15 passed** |
| Full suite | post-WP1 | **311 passed, 1 skipped** in 45.19 s |
| Working tree | audit branch | only the four audit documents untracked; no tracked file modified |

The baseline R14 failures were all missing logs: no non-log entry failed. The
13 WP1 checkpoints are not in the R14 checksum manifest; they are listed in
`runs/r14_replication/audits/checkpoint_inventory.json` and are required by the
R15.5.0 runner. In the post-WP1 clean clone, all 13 are tracked and the R14
manifest verifies completely.

The R11 manifest tells two different stories. At baseline, 70 entries were
present and 96 absent (39 aligners, 26 `.pt` checkpoints including the 13 WP1
set, and 31 logs). At `6bd50b7`, the 13 WP1 checkpoints are present, leaving
**83/166**: 39 aligners, 13 pilot/alternate-architecture checkpoints and 31
logs. Zero present entries fail their hash. The R11 grounding gate passes
because it validates the preserved report JSON, not because the missing
historical collection has been restored.

## 4. Findings

Severity reflects risk to scientific traceability or to the ability of an
independent reader to reproduce the submitted evidence. It does not reflect
the validity of any scientific claim.

### 4.1 Critical

**None.** No unsupported manuscript claim, no altered frozen artifact and no
committed secret was found. The defects below are packaging, tooling and
documentation risks.

### 4.2 Resolved by WP1

#### H1 — Resolved: forty-three frozen R14 logs are now tracked

- **Original evidence:** `.gitignore` excluded `*.log`; a clean worktree had
  694/737 R14 entries and `check_r14_grounded.py` failed on the 43 missing
  logs.
- **Resolution:** WP1 force-added all 43 logs **unchanged** at `5389f1b`.
  The clean clone at `6bd50b7` verifies **737/737**, and R14 grounding passes.
- **Residual disclosure:** five logs contain absolute `/home/shamique/...`
  paths (four CUDA warnings and one audit path). No credentials or secrets
  were found. The unchanged distribution is recorded in
  `docs/r15_identity_controls.md`; redaction would require a new manifest.
- **Roadmap:** WP1 complete. A future privacy migration is not silently folded
  into this audit.

#### H2 — Resolved: thirteen R11 checkpoints required by R14/R15.5 are tracked

- **Original evidence:** `runs/r14_replication/audits/checkpoint_inventory.json`
  listed 13 checkpoints under `runs/r11_causal_alignment/pinn/` that were
  absent from a clean checkout.
- **Resolution:** WP1 force-added all 13 at `5389f1b`; all match the inventory
  hashes. The post-WP1 verifier checks **18 checkpoints** (13 R11 + 5 R14) and
  **108/108** controls.
- **Roadmap:** WP1 complete.

### 4.3 Remaining high

#### H3 — Four “read-only” audit scripts rewrite frozen R14 artifacts

- **Evidence:** all four `audit_r14_*` scripts write files listed in the
  737-entry R14 manifest:
  - `scripts/audit_r14_repository_state.py` rewrites
    `runs/r14_replication/audits/repository_state.json`; the committed hash is
    `0c79910a11b4482e00c21d9a913f6bb4cd16c2d035b5a4ae7e92617a98febe16`.
  - `scripts/audit_r14_checkpoints.py` rewrites
    `runs/r14_replication/audits/checkpoint_inventory.json`.
  - `scripts/audit_r14_4_readiness.py` rewrites
    `runs/r14_replication/audits/r14_4_checkpoint_readiness.json` and the
    tracked Allen-Cahn seed 11/22 training-config JSON files.
  - `scripts/audit_r14_7_readiness.py` rewrites
    `runs/r14_replication/audits/r14_7_readiness.json`.

  None has a `--check`, `--output` or `--write` mode. `repository_state.json`
  was rewritten once and restored by hash.
- **Impact:** a routine audit can silently change frozen evidence or training
  configuration, invalidating the R14 manifest and the integrity model.
- **Remediation:** make read-only the default and require an explicit
  `--output`/`--write` path outside the frozen root; add a frozen-root guard
  and tests for unchanged hashes. Until then, run all four only in disposable
  copies.
- **Roadmap:** WP2.

#### H4 — The R14 production runners are undocumented and imported privately

- **Evidence:** `experiments/r14_replicate_alignment.py` and
  `experiments/r14_train_pinn_checkpoints.py` have no `experiments/README.md`
  or `docs/experiments/` entry. Three files import private helpers:
  `scripts/distribution_r14.py` and the committed
  `scripts/run_r15_identity_controls.py` import `_load_custom_pinn` from the
  first; `scripts/audit_r14_7_readiness.py` imports `_quality` from the
  second.
- **Impact:** the code that produced R14 and R15.5 evidence has no documented
  entry point or compatibility contract. A refactor can break reproduction
  without a test noticing.
- **Remediation:** document both runners and the R15.5 evaluation path, then
  promote the loader and quality gate to a tested shared module with the old
  private names kept as aliases. Do not change numerical behaviour.
- **Roadmap:** WP3 (documentation) and WP4 (code, after separate approval).

#### H5 — Campaign gates are not enforced in CI

- **Evidence:** CI runs the v4.3 checksum manifest,
  `check_results_grounded.py`, `final_repo_audit.py` and the unit suite. It
  does not run `check_r11_grounded.py` … `check_r15_grounded.py`, the R14
  737-entry manifest, or the R15.5 verifier. The lint job remains
  non-blocking (`--exit-zero`; formatting uses `|| true`), and
  `results_check.yml` duplicates a step in `repository-check.yml`.
- **Impact:** a change that breaks R11-R15 traceability can merge green. WP1
  proves the clean-clone path manually, but CI does not protect it.
- **Remediation:** add campaign-grounding and manifest jobs, make E9/F lint
  blocking, and consolidate the duplicate results job. Keep formatting
  advisory until the codebase is clean.
- **Roadmap:** WP5.

#### H6 — The broader R11 historical collection remains 83/166 incomplete

> **Resolved in WP9 (`168cf7f`).** All 83 entries were recovered, hash-verified
> and committed; R11 now verifies 166/166. The finding below is preserved as the
> audit-time record. See [`docs/r11_availability.md`](r11_availability.md).

- **Evidence:** in the clean clone at `6bd50b7`,
  `sha256sum -c runs/r11_causal_alignment/checksums.sha256` reports **83 OK,
  0 mismatched, 83 missing**. The missing entries are 39 historical aligners,
  13 pilot/alternate-architecture checkpoints and 31 logs. The 13 WP1
  checkpoints are present and hash-match.
- **Impact:** two claims must be kept separate. R11 **results** are grounded
  in the preserved report JSON and the R11 gate passes. The **complete
  original R11 collection** cannot be independently rerun from the repository.
  This does not invalidate R14/R15; it bounds historical provenance.
- **Remediation:** choose Option A (restore all 83 unchanged after hash
  verification) or Option B (a bounded availability manifest plus an explicit
  publication limitation). Preserve the original manifest. Never retrain old
  checkpoints and label them historical.
- **Roadmap:** WP9.

### 4.4 Medium

| ID | Finding | Evidence | Impact | Roadmap |
| --- | --- | --- | --- | --- |
| M1 | No single baseline/version registry | `7579162`, `689ca28`, `8717efe`, R11/R12 tags, `pyproject` 3.0.0, `CITATION` 4.3.0, `PROJECT_STATUS` v4.3.2 coexist | Readers cannot tell which commit/version a claim belongs to without reading several files | WP3 |
| M2 | Static test counts are stale | README badge 296/297 and text 196 remain; post-WP1 actual is 311 passed + 1 skipped | Minor credibility and maintenance noise | WP3 |
| M3 | Duplicated gates and generators | 7 grounding gates (1,108 lines); 8 R13 summaries (708); 6 R14 analyses (1,214); 6 table generators (945); 4 checksum/manifest writers (209) | Fixes must be replicated; thresholds can drift between gates | WP6 |
| M4 | Campaign and publication code is thinly tested | Six scripts (`analyze_r14_*`, `equivalence_test.py`) and nine experiment modules are imported by unit tests; artifact tests skip when evidence is absent | A green suite can coexist with an unreproducible campaign | WP5 |
| M5 | Evidence corpus is large for Git | `runs/` is 758 MB; pack is 232 MiB; several JSONL files are 16-32 MB | Clone/fetch cost and host limits; review packages need selective export | WP7 |
| M6 | Provenance is federated, not indexed | v4.3 `data/manifest.json` plus four campaign checksum files plus R15.5; no repository-wide index or uniqueness check on claim maps | Cross-campaign coverage gaps are hard to detect | WP7 |
| M7 | Governance documents are stale | `AGENTS.md` describes R13 as the active extension; R15.5 is not mentioned; `PROJECT_STATUS` stops at v4.3.2 + R11 | Contributors can follow the wrong freeze rules | WP3 |
| M8 | Generated and ignored artifacts can diverge | WP1 tracks the required R14 logs, 13 checkpoints and R15.5 evidence; `figures/generated/` is still ignored while copies are tracked under `paper/` | Silent divergence between regenerated and committed outputs remains for generated publication assets | WP7 |

**Post-WP1 status.** M2 remains open: README and CI text still cite old
counts even though the submission documentation records 311 passed / 1
skipped. M8 is partially resolved for R14/R15.5 evidence, but the general
generated-versus-tracked divergence remains. M1, M3–M7 remain open; none is
made worse by WP1.

### 4.5 Low

| ID | Finding | Evidence | Impact | Roadmap |
| --- | --- | --- | --- | --- |
| L1 | Vendored IEEE assets are unreferenced | `ieee/` is 1.3 MB (HTML, JS licences, XLSX, PDFs); no repository reference; template redistribution terms unconfirmed | Licence/provenance ambiguity in a public release | WP3 |
| L2 | Many scripts have no documentation trail | 33/75 scripts and 7/47 modules have no static reference; four scripts are referenced only by other scripts | Maintenance cost and discoverability, not proof of dead code | WP3 |
| L3 | Lint is advisory | `ruff check ... --exit-zero`; format check swallows failures | Style regressions accumulate | WP5 |
| L4 | Path leakage in logs | Five restored R14 logs contain absolute `/home/...` paths; no secrets found; unchanged distribution is documented | Minor privacy/portability issue before redistribution | WP10 |
| L5 | Blanket ignore rules hide evidence | `.gitignore` still ignores `*.pt` and `*.log`; WP1 used `git add -f` without negations | The exact failure in H1/H2 can recur for future campaigns | WP7 |
| L6 | Duplicate CI results job | `results_check.yml` repeats a step already in `repository-check.yml` | Wasted CI minutes, two places to update | WP5 |
| L7 | Worktree metadata warning | `git count-objects` reports garbage under the primary worktree refs | No evidence impact; may confuse maintenance | WP7 |

**Post-WP1 status.** L4 remains a documented disclosure decision, not a
redaction or a proof of no disclosure impact. L5 remains open: WP1 used
`git add -f` for the exact frozen paths and did not add `.gitignore`
negations, so a future campaign can repeat the omission. L2’s 33/75 and 7/47
counts are baseline descriptions; the post-WP1 inventory has 77 scripts and 39
test files. L1, L3, L6 and L7 remain open.

## 5. What is healthy

These should be preserved, not refactored away:

1. **Clear layering.** Core packages do not import campaign runners or
   manuscript generators. The dependency direction is sound.
2. **Frozen campaigns are tagged and hash-manifested.** R11/R12 have tags;
   R13/R14 have campaign checksum files; v4.3 has a 33-entry manifest; R15.5.0
   has a verified 5-entry evidence manifest.
3. **Claim-to-artifact traceability exists.** `publication/evidence_ledger.csv`,
   `publication/claim_to_artifact.csv` and the R15 evidence matrix make the
   manuscript auditable.
4. **The v4.3 and R14/R15.5 paths are reproducible.** A clean clone at
   `6bd50b7` passes the v4.3 and R14 checksums, the R15.5 verifier, all
   campaign gates and the full suite (311 passed, 1 skipped).
5. **R15.5.0 controls are strong.** 108/108 identity controls pass, with
   checkpoint, aligner and coordinate hashes, frozen-weight checks and
   optimizer-inactivity evidence.
6. **No secrets or credentials were found.** The release scan is clean.
7. **WP1 is a bounded evidence commit.** The 13 checkpoints and 43 logs were
   force-added individually, not by weakening ignore rules or staging all of
   `runs/`.

## 6. Audit limitations

- The audit did not rerun R11-R15 training or alignment. It verifies
  artifacts and code paths, not numerical results.
- The secret scan was regex-based and excluded `runs/` and `.git/`; it is not
  a substitute for a dedicated scanner.
- Static reference counts can miss dynamically constructed command names.
  “Unreferenced” means no static citation, not unused. The 33/75 and 7/47
  figures are baseline descriptions, not dead-code conclusions.
- Baseline and post-WP1 states are intentionally separated. The audit worktree
  at `689ca28` omits ignored files; the submission clean clone at `6bd50b7`
  contains the WP1 package and is the authoritative distribution result.
- The post-WP1 review did not execute the side-effectful audit scripts. It
  inspected their source, the four frozen output hashes and the R14 manifest.
- R11’s report-level grounding and its complete historical collection are
  different claims. The gate supports the former; the 83/166 checksum result
  bounds the latter.
- Severity is a maintenance judgement, not a peer-review judgement.

The staged remediation plan, including entry/exit gates and rollback rules, is
in `docs/repository_refactor_roadmap.md`.
