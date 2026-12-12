# R15.5 submission plan

**Original baseline:** `689ca28`
**R15.5.3 baseline:** `03001f3` (public `main`)
**R15.5.3 branch:** `research/r15-5-3-provenance` (merged at `aa2c62f`, PR #2)
**R15.5.3 worktree:** `../pinn-r15-5-3-provenance`
**Post-review consolidation:** `research/r15-5-4-release`; reviewed candidate
`ddf4c28`, final PR head `72a6d91`, merged at `ccd18c01` (PR #3). Follow-up
release-record consistency merged at `4cad501` (PR #4); the post-PR-#4
test-denominator reconciliation merged at `83ff04c` (PR #5); the R15.5.4 IEEE
TAI master merged at `d286f1a` (PR #6); the record refresh merged at `03c70f6`
(PR #7); the repo-wide prose humanization merged at `57bf10b` (PR #8); the
humanization record sync merged at `0d4c5d8` (PR #9); the wheel and bibliography
gates merged at `2df38ad` (PR #10); the bibliography audit merged at `89c34d5`
(PR #11); the interchange/solver correction merged at `7593bc9` (PR #12); the
variant archive merged at `6dbcae9` (PR #13).
**State:** R15.4 manuscript and camera-ready additions frozen; no new
scientific method development. R15.5.0-R15.5.3 and the post-review
release-identity consolidation are complete. **R15.5.4 is complete:** IEEE TAI
was selected on 2026-12-12 and the anonymized conversion master is at
[`paper/r15_tai_submission/`](../paper/r15_tai_submission/); the comparison and
decision record is [`docs/r15_5_4_venue_matrix.md`](r15_5_4_venue_matrix.md).
No manuscript has been submitted. R15.5.5 external review remains not started.
The consolidation does not change a claim, endpoint or frozen artifact.

## Purpose

Close the remaining validation and submission-readiness gaps without changing
the pre-registered R14 analysis or the frozen v4.3 manuscript.

## Work items

| ID | Item | Evidence required | Status |
| --- | --- | --- | --- |
| R15.5.0 | Per-checkpoint no-swap and full-donor controls | 108 R14 primary aligners evaluated; hashes, coordinates, identity errors; failures retained | Complete; committed in WP1 |
| R15.5.1 | Poisson field-fidelity sample-size update | Checkpoint-level N=6 variance; margin sensitivity 0.0015/0.003/0.006; attrition; decision on expansion | Complete; see [`docs/r15_5_1_poisson_power.md`](r15_5_1_poisson_power.md) |
| R15.5.2 | Numerical and statistical audit | Sampled-residual wording; seed-123 primary/LOO; sign-test interpretation; multiple testing; bounded architecture claim | Complete; 60/60 checks pass; validation-selection paragraph corrected (F1); see [`docs/r15_5_2_statistical_audit.md`](r15_5_2_statistical_audit.md) |
| R15.5.3 | Licence and provenance audit | Dependency table; checkpoint provenance; secret scan; release terms | Complete as an audit; see [`docs/r15_5_3_provenance_audit.md`](r15_5_3_provenance_audit.md). Two release decisions remain **UNRESOLVED** (`ieee/` reference terms; R15 lock versus environment record) |
| R15.5.4 | Venue selection and conversion | Current official requirements; comparison; converted submission master | Complete; IEEE TAI selected 2026-12-12; anonymized master at [`paper/r15_tai_submission/`](../paper/r15_tai_submission/); decision record at [`docs/r15_5_4_venue_matrix.md`](r15_5_4_venue_matrix.md). No submission |
| R15.5.5 | External review package | Three reviewer briefs; protocol/evidence access; comment log | Not started; human action required |
| R15.6 | Final release | Regenerated artifacts; full verification; final commit/push | Not started |

**Numbering note.** The PR #3 branch name and commit messages use
`r15-5-4-release`, but formal R15.5.4 is **venue selection and
conversion**. PR #3, #4 and #5 are post-review release-identity and record
consolidation; they did not complete R15.5.4. The IEEE TAI conversion master
completed it on 2026-12-12 (PR #6, `d286f1a`).

A larger Poisson cohort is a conditional expansion (Task C), not a numbered
R15.5 task. The R15.5.1 power analysis reviewed it and recommends **no
expansion**; the N=6 result and seed 123 remain primary, and no expansion is
pending.

**R15.5.1 outcome.** The power analysis is complete
([`docs/r15_5_1_poisson_power.md`](r15_5_1_poisson_power.md)). It recommends
**no expansion**: at the observed effect the pre-registered 0.003 margin needs
~140 checkpoints (21 only if the true effect is near zero), the stricter 0.0015
margin is infeasible at any n because the observed median already exceeds it,
and H1 cannot be rescued by more checkpoints at all because it fails on
magnitude rather than width. The N=6 result and the current manuscript language
stand.

## R15.5.0 scope

- Evaluate only the existing `standard_raw` and `pde_norm` aligners.
- Three PDE families, six checkpoints per family, three alignment
  initializations: 108 aligners.
- Use the R14 locked test coordinates, source/target semantics and the R12
  `NoOpHook` / `FullDonorHook` controls.
- Add a DAS-mediated no-swap check that exercises each saved aligner with
  donor = target.
- No PINN training, no alignment optimization, no objective changes.
- Record checkpoint and aligner SHA-256, coordinate hash, per-control mean and
  maximum discrepancy, frozen-weight check and finiteness.
- Retain any failed or non-finite control.

### Provenance correction

The R14 aligners are tracked, but the older R11 PINN checkpoints were ignored
by `.gitignore` and existed only in the main worktree. The 13 required R11
checkpoints were copied, verified against their R14 manifest SHA-256 and the
frozen R11 checksum manifest, and force-added unchanged in the WP1 evidence
commit. They are now reproducible from the submission branch.

The R11 checksum manifest also lists 52 R11 `.pt` entries (39 aligners and 13
pilot/alternate-architecture checkpoints) and 31 R11 logs that are not required
by R14/R15. WP1 deliberately did not stage them because its explicit scope is
the 13 downstream checkpoints and 43 R14 logs.

**Resolved by WP9 (`168cf7f`).** Those 83 entries were located on the local
`main` worktree, verified against the frozen manifest (sha256 83/83,
`torch.load` 52/52, 31 non-empty logs) and committed unchanged. R11 now verifies
**166/166** with 0 mismatches, so `sha256sum -c
runs/r11_causal_alignment/checksums.sha256` does pass in a clean clone. This is
evidence completeness, not a re-run. See
[`docs/r11_availability.md`](r11_availability.md). The earlier assignment of
this decision to R15.5.3 is superseded; R15.5.3 keeps only the R13 log gap.
The R13 statement is now [`docs/r13_availability.md`](r13_availability.md):
**152/189 present, 37 missing logs, 0 mismatches; not complete.**

### R15.5.0 result

All 108 aligners passed the no-swap, full-donor and DAS-mediated no-swap
controls. The two hook controls were bit-identical; the worst DAS no-swap
discrepancy was `7.75e-6` mean / `1.94e-5` max, at the learned-rotation
orthogonality floor. All 18 checkpoints, 108 aligners and 108 coordinate
reconstructions passed the integrity checks. Full report:
`docs/r15_identity_controls.md`; evidence:
`runs/r15_submission/identity_controls/`.

The full-suite rerun exposed an import-time `CUDA_VISIBLE_DEVICES` mutation in
the runner: after PyTorch had initialised CUDA, the late environment change
made `device_count()` collapse to zero while `r11_das_pinn.DEVICE` was already
`cuda`. The mutation was removed and the loaded aligner is now moved to the
model device. The stored 108 records were not regenerated; their checksums
still verify.

### R14 log provenance (resolved in WP1)

The frozen R14 checksum manifest covers 737 files: 694 tracked files plus 43
ignored `.log` files. The fresh submission worktree initially lacked the 43
logs, so `check_r14_grounded.py` reported 44 failures. The logs were restored
from the main worktree, all 43 hashes verified, and they were force-added
unchanged; R14 grounding now passes with 737/737 entries.

Five R14 logs contain absolute `/home/shamique/...` paths: four PyTorch CUDA
warnings and one audit-output path. No credentials or secrets were found. The
repository is public, but the same path prefix appears in **49 tracked files**
at the R15.5.3 audit (45 evidence files and four docs), including
R11/R12/R13/R14 evidence and `docs/development_environment.md`. Redacting only
these five lines would break the frozen manifest without reducing disclosure,
so the approved treatment is to distribute the logs unchanged and record the
disclosure. The frozen checksum manifest was not rewritten. A future
public-redaction migration, if required, must cover all tracked absolute paths
in a separate documented change and must not claim the original hashes.

### Tooling caveat

`scripts/audit_r14_repository_state.py` writes
`runs/r14_replication/audits/repository_state.json`. Running it in a worktree
therefore modifies a frozen artifact. The file was restored to its committed
content (`0c7991...`) after the audit run. Future audits must either run this
script in a disposable copy or restore the file immediately; the architecture
audit should treat side-effectful audit scripts as a health finding.

### Verification (2026-12-09)

| Check | Result |
| --- | --- |
| Focused R15.5.0 tests | 15 passed |
| Full test suite | 311 passed, 1 skipped |
| Test-order isolation | R15 runner no longer mutates `CUDA_VISIBLE_DEVICES` at import |
| R15.5.0 read-only verifier | OK; 108 records, 18 checkpoints, 108 aligners |
| R14 checksum manifest | 737/737 OK |
| R11 downstream checkpoints | 13/13 present and hash-verified |
| `check_r15_grounded.py` | OK |
| `check_r14_grounded.py` | OK (737/737) |
| Claim grounding | OK; every registered claim grounded |
| Frozen v4.3 paper diff at `689ca28` | empty |
| `final_repo_audit.py` | 31/33; only `Git tree clean` and `Branch = main` fail, both expected in the submission worktree |
| Ruff on new scripts/tests | all checks passed |
| Evidence checksums | 5/5 verified |
| Clean-clone reproducibility | OK; 13 checkpoints + 43 logs, R14 737/737, R15 5/5, R11–R15 and results gates, verifier, 311 passed / 1 skipped |

## Acceptance gate for R15.5.0

- 108/108 expected aligners evaluated.
- Identity controls pass at the stated tolerance, or every failure is
  documented and investigated.
- No checkpoint or aligner bytes change during evaluation.
- Coordinates match the committed manifests.
- `summary.json`, `summary.csv`, family JSON files and `checksums.sha256`
  generated.
- Read-only verifier passes: full coverage, unique run IDs, exact hook
  identities, tolerance, finite records and frozen-manifest hashes.
- Grounding gate, focused tests, full tests and repository audit pass.
- A tracked-file clean clone (not the working tree) passes R14/R15 grounding,
  the R15.5.0 verifier and the test suite.

## R15.5.1 scope

- Recalculate Poisson checkpoint-level paired field variance from the final
  N=6 results, retaining seed 123.
- Report the sample-size requirement for the pre-registered margin 0.003 and
  sensitivity at 0.0015 and 0.006.
- Account for expected checkpoint attrition and nested alignment
  initializations; do not treat inits as independent.
- Recalculate PDE-endpoint power separately.
- Recommend whether a feasible expansion exists; do not train during this
  task.

**Delivered** ([`docs/r15_5_1_poisson_power.md`](r15_5_1_poisson_power.md)):

- Variance: within-init SD 0.001480, between-checkpoint SD 0.005441,
  checkpoint-mean SD 0.005507. Between-checkpoint variance is 97.6% of the
  total, so inits are reported as nested repeated measures and never counted
  as independent samples.
- Required checkpoints at 80% power: infeasible at 0.0015 (the observed median
  already exceeds it), 140 at 0.003, 11 at 0.006, at the observed effect.
- Attrition: 140/165/187 trained checkpoints at 100/85/75% acceptance. Not the
  binding constraint.
- PDE endpoint: reported separately; the median is on the wrong side of the
  −0.10 gate, so no cohort size resolves it.
- Recommendation: **no expansion**. The N=6 result and manuscript language
  stand.

## R15.5.2 scope

- Check the five named items against the frozen artifacts: sampled-residual
  wording, seed-123 primary/LOO, sign-test interpretation, multiple testing,
  bounded architecture claim.
- Re-derive every headline number from the summary that supports it.
- Do not train, align, change margins or edit the manuscript.
- Record any text/artifact disagreement with the exact correction rather than
  silently rewriting the claim.

**Delivered** ([`docs/r15_5_2_statistical_audit.md`](r15_5_2_statistical_audit.md)):

- `scripts/audit_r15_5_2_claims.py` performs **60/60** claim-to-artifact checks:
  family endpoints, CIs, sign tests, LOO, fixed budget, derivative, architecture,
  layers and sampled residual. Artifact: `docs/r15_5_2_audit.json`.
- The four statistical items pass. The sign test is correctly treated as
  descriptive at the $N=6$ minimum; seed 123 is retained with its LOO reported;
  families are not pooled; architecture independence is explicitly disclaimed.
- **F1 (moderate):** the validation-selection paragraph reported the
  Burgers-only **N=5** medians `1000/1250/1000` and "no run selected step 0" as
  if they described the three-family **N=6** study. The N=6 medians are
  `1250/1375/1250` (Burgers), `1250/1250/1250` (Poisson), `750/750/750`
  (Allen–Cahn), and 12 of 162 runs selected step 0 (four per method in
  Allen–Cahn, seeds 11 and 123). No H1/H2 verdict changes; selection was
  validation-only and frozen. The paragraph is **corrected in this branch**,
  with the audit text and a regression test pinning the replacement.
- **F2 (minor):** the manuscript omits the protocol's Holm clause for secondary
  endpoints. No secondary $p$-value is reported, so no inference is affected.

## R15.5.3 scope and result

**Scope:** licence/dependency inventory, checkpoint and synthetic-data
provenance, reproducible secret scan, third-party redistribution register,
absolute-path treatment and the R13 availability statement. Documentation and
metadata only; no frozen artifact, evidence, manuscript number, endpoint,
margin, seed or cohort changed.

**Delivered** ([`docs/r15_5_3_provenance_audit.md`](r15_5_3_provenance_audit.md)):

- Dependency record now covers all direct runtime packages: Python + nine
  packages (added pydantic and scikit-learn), and
  `scripts/check_dependency_licences.py --check` reports **10/10** recorded
  versions. The script is a version recorder, not a full legal audit.
- Checkpoint provenance: 31 tracked `checkpoint.pt`; 18/18 R14 primary
  manifest hashes match a tracked file; 108/108 R15.5.0 identity controls pass;
  no third-party pretrained weights.
- Synthetic data: `data/manifest.json` 4.3.0, 33 files, 33/33 SHA-256 checks
  pass; all data generated in-repo.
- Secret scan: no key/token/private-key pattern in the current tree or the 124
  audited commits; no key-like tracked filename. Pattern-based, not an entropy
  proof.
- Third-party register: [`publication/third_party_assets.md`](../publication/third_party_assets.md).
  IEEE class/bst and HOWTO are LPPL 1.3; the seven skills are verbatim AAS
  v21.12.0 (MIT/CC BY 4.0); `ieee754` is BSD-3-Clause.
- Absolute paths: 49 tracked files (45 evidence, four docs), disclosed and not
  redacted because the frozen hashes must stand.
- R13: **152/189, 37 missing logs, 0 mismatches; not complete**
  ([`docs/r13_availability.md`](r13_availability.md)).

**Open release decisions (not made in R15.5.3):**

1. Remove the unreferenced `ieee/` reference bundle from the public release, or
   obtain and record IEEE permission for `TAI_template.pdf` and the title-list
   XLSX. CC BY 4.0 does not cover them.
2. Keep `ieee/API.html` with its upstream MIT notice or remove it.
3. Add a verified R15 lock, or declare `publication/dependency_versions.csv`
   authoritative while `requirements.lock` remains the historical v3 lock.
4. Recover the 37 R13 logs or leave the gap documented.

### Post-review release-identity consolidation (PR #3)

A repository-plus-manuscript review (2026-12-11) identified the paper/repository
identity mismatch as the top blocking issue. The following documentation-only
changes address it and were merged at `ccd18c01` (PR #3) on 2026-12-11; all four
CI workflows passed on the merge commit. A follow-up documentation branch,
`research/post-r15-merge-consistency`, merged at `4cad501` (PR #4) and
reconciled the test denominator and post-merge release record; the post-PR-#4
record merged at `83ff04c` (PR #5). None of these is formal R15.5.4:

- Top-level README now has a **Manuscripts and reproduction entry points**
  table separating the R15 fidelity/DAS study from the frozen v4.3 SAE/PCA
  campaign.
- [`docs/paper_repository_map.md`](paper_repository_map.md) records the R15
  claim-to-artifact chain, the v4.3 map, frozen commits, version semantics and
  exclusions.
- [`publication/release_manifest.md`](../publication/release_manifest.md)
  records the canonical snapshot, environment, verification receipt and open
  release decisions.
- `paper/README.md` and `paper/r15_fidelity/README.md` now state which
  manuscript is which and how to regenerate each.
- The manuscript validation paragraph now reports the completed R15.5.0
  per-checkpoint identity controls (108/108), replacing the stale statement
  that only the R12 validation cohort was tested.

No claim, endpoint, margin, seed, cohort or frozen artifact changed. The
review's proposed new experiments (coefficient sweep, coupled-source MMD,
added checkpoints, 2D family, combined objective) are **not** part of this
change and require separate approval. The merge does not close the open release
decisions recorded above and does not constitute external scientific review.

## Guardrails

- Do not modify `paper/main.tex`, `paper/sections/`, `paper/references.bib` or
  frozen R11/R12/R13/R14 artifacts.
- Do not change the R14 primary analysis or remove seed 123.
- Do not create a combined derivative + physics objective.
- Do not claim architecture independence or universal method superiority.
- Do not submit the manuscript or contact reviewers from this environment.
