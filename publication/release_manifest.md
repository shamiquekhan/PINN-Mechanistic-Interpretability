# Release manifest

**Status:** verified public snapshot and verification receipt, 2026-12-12.
**Scope:** repository release identity, environment, evidence completeness and
open decisions. This is not a new scientific release and does not change any
frozen artifact or manuscript result.

## 1. Canonical identity

| Item | Value |
| --- | --- |
| Public branch | `main` |
| Last verified public commit | `57bf10b25c4c2329ef93795eed8886fb40aaff5b` |
| Last verified public merge | PR #8, `research/r15-humanize`, 2026-12-12 |
| PR #8 base | `03c70f6ee32b03d7baef22e24747984858c085a8` |
| PR #8 head | `907cc68f2ea72de812d6d799929ac094820f8d3b` |
| PR #7 merge | `03c70f6ee32b03d7baef22e24747984858c085a8`; head `bd720d8c588f7d0f11f1179f4da826f8f8a428bc` |
| PR #6 merge | `d286f1a224494fffb7183f22185acd927376d936`; head `efb36662acefa5dffdf06ffe861a3e0e18253daa` |
| PR #6 base | `83ff04c69ec2cf922d5b8dc0c5a3ed0651b738e8` |
| PR #5 merge | `83ff04c69ec2cf922d5b8dc0c5a3ed0651b738e8`; head `ea87e2af45b13ada94c5117a05c4e8a6a7baa53a` |
| PR #4 merge | `4cad501ea375279441fa4772fe2e9bc2037d8c09`; head `cfd955237676c9161bf918adf0ae9f9273084203` |
| PR #4 base | `ccd18c01c0558bf8aea94850bea52adc327b0851` |
| Prior public base (PR #3 base) | `aa2c62f0fe87bc4bbc960fb952ff22f8cd5f41c9` |
| PR #2 merge | `research/r15-5-3-provenance` at `aa2c62f` |
| PR #3 reviewed candidate | `ddf4c283cb5904e2a5b65ae5388f495fcc53e875` |
| PR #3 final head | `72a6d9139080d916771032c2aa5b56d15aa3d269` |
| R15 experimental freeze | `7579162` |
| R15 manuscript state | R15.4 draft + R15.5.3 provenance audit + R15.5.4 IEEE TAI conversion master + repo-wide prose humanization |
| v4.3 campaign | frozen; cited as version 4.3.0 |
| Release manifest | this file |

The last verified public commit contains PR #8, which merged the repo-wide
prose humanization pass from head `907cc68`; its base is the PR #7 merge at
`03c70f6`. PR #7 head `bd720d8` was merged at `03c70f6` and refreshed the
release record after R15.5.4; its base was the PR #6 merge at `d286f1a`.
PR #6 head `efb3666` was merged at `d286f1a` and added the R15.5.4 IEEE TAI
selection and anonymized submission master; its base was the PR #5 merge at
`83ff04c`. PR #5 head `ea87e2a` was merged at `83ff04c` and reconciled the
post-PR-#4 release record; its base was the PR #4 merge at `4cad501`. PR #4
contained the release-record consistency update at `cfd9552`; its base was
the PR #3 merge at `ccd18c01`. PR #3's base was the PR #2 merge at
`aa2c62f`; its release-identity candidate was reviewed at `ddf4c28`, and its
final head `72a6d91` added only documentation corrections.

PR #4, PR #5 and PR #7 were documentation-only. PR #6 added the anonymized
IEEE TAI submission master and its verification checker. PR #8 humanized
first-party prose and comments, rebuilt the affected PDFs, and did not change
any scientific claim, number, citation, table, figure, evidence artifact,
`runs/` or `data/` file. Public history advances `main` from `aa2c62f` to
`ccd18c01` to `4cad501` to `83ff04c` to `d286f1a` to `03c70f6` to `57bf10b`;
no history was rewritten.

**Receipt scope.** This manifest records the verified public state at
`57bf10b`. The manifest revision itself is documentation-only and is
re-verified on `research/post-r15-humanize-record` with
`scripts/verify_all.sh` before merge. The public tip may advance after this
verification; the authoritative release identity is the tagged commit and its
receipt, not this mutable row. A final release must regenerate the receipt on
the tag.

## 2. Canonical manuscripts

| Manuscript | Source | Status | Evidence entry point |
| --- | --- | --- | --- |
| **R15 fidelity/DAS** | `paper/r15_fidelity/` | IEEE TAI selected 2026-12-12; anonymized master at `paper/r15_tai_submission/`; not submitted | `paper/r15_fidelity/evidence_matrix.csv`; `runs/r14_replication/`; `runs/r15_submission/identity_controls/` |
| **v4.3 SAE/PCA** | `paper/main.tex` | Frozen publication campaign | `RESULTS.md`; `runs/`; `data/manifest.json` |

These are separate studies. The paper-to-repository map is
[`docs/paper_repository_map.md`](../docs/paper_repository_map.md).

The IEEE TAI master is a conversion of the R15 source manuscript. Its tables,
figures, supplementary CSVs, evidence matrix and run inventory are
byte-identical to `paper/r15_fidelity/`. Its prose was anonymized, rewritten
for accessibility and humanized for style; numeric tokens are unchanged and
every source citation remains. R15.5.5 external review is not started.

A repo-wide prose humanization pass merged at `57bf10b` (PR #8) changed
first-party prose and comments and rebuilt the affected PDFs. All evidence
files remain byte-identical.

## 3. Version semantics

Three identifiers currently coexist and must not be conflated:

| Identifier | Object | Authoritative file |
| --- | --- | --- |
| `pinn-mechanistic 3.0.0` | Installable Python package | `pyproject.toml` |
| `4.3.0` | Frozen v4.3 SAE/PCA paper | `CITATION.cff` |
| `v4.3.1` / `v4.3.2` | Historical validation/extension labels | README and `PROJECT_STATUS.md` receipts |

The R15 manuscript has no assigned semantic version. A single release version
has not been assigned, and this manifest does not invent one. Citation
metadata currently points at the v4.3 paper; adding an R15 citation entry is an
open release decision (section 6).

## 4. Environment

Recorded environment (see `publication/dependency_versions.csv`; verified by
`scripts/check_dependency_licences.py`):

| Component | Recorded version |
| --- | --- |
| Python | 3.13.9 |
| PyTorch | 2.6.0+cu124 |
| NumPy | 2.5.3 |
| SciPy | 1.18.1 |
| Matplotlib | 3.10.6 |
| pandas | 2.3.3 |
| pytest | 9.0.3 |
| PyYAML | 6.0.3 |
| pydantic | 2.13.4 |
| scikit-learn | 1.7.2 |

Run `python scripts/check_dependency_licences.py --check` to compare the
recorded versions with an installed environment; the R15.5.3 result was
`OK dependency versions: 10 recorded entries match`.

**Caveats.** `requirements.lock` is the historical v3 exact-reproduction lock,
not the R15 environment record; it differs from the versions above and omits
pandas. The recorded versions are a validation receipt, not a complete legal
audit: the checker does not inspect transitive dependencies, package source or
bundled notices. The lint baseline requires Ruff 0.12.0; a newer Ruff can
report different findings.

## 5. Verification receipt

Acceptance sequence:

```bash
bash scripts/verify_all.sh
```

Result at the post-review release-identity acceptance run on reviewed candidate
`ddf4c283cb5904e2a5b65ae5388f495fcc53e875`: **OVERALL: PASS**, with all four
layers (software, scientific, evidence, publication) passing. The same full gate
passed again at final PR head `72a6d9139080d916771032c2aa5b56d15aa3d269`. The
test run used CPU-only execution and the pinned Ruff 0.12.0 environment.

The full gate passed again at R15.5.4 conversion commit
`eaea223a4d6e2f1289d869931f160e4d98fd5c28`: **OVERALL: PASS**, 345 tests, with
the TAI submission check and build included. The follow-up
`efb36662acefa5dffdf06ffe861a3e0e18253daa` changed only the checker's
private-path token; the software-quality and publication workflows passed at
that head, and all four workflows passed at merge commit
`d286f1a224494fffb7183f22185acd927376d936`.

The full gate passed again at repo-wide humanization commit
`907cc68f2ea72de812d6d799929ac094820f8d3b`: **OVERALL: PASS**, 345 tests,
with the TAI check and all three LaTeX builds. All four workflows passed at
merge commit `57bf10b25c4c2329ef93795eed8886fb40aaff5b`.

| Check | Result |
| --- | --- |
| Unit/integration tests | 345 passed CPU-only; 344 passed + 1 skipped with CUDA |
| Code-quality ratchet | pass with pinned Ruff 0.12.0 |
| R11 checksums | 166/166 |
| R12 checksums | 12/12 |
| R13 checksums | 152/189 present, 37 missing logs, 0 mismatches; not complete |
| R14 checksums | 737/737 |
| R15.5.0 identity-control checksums | 5/5 |
| R15 alignment-run inventory | 306/306 |
| Checkpoint provenance | 31 tracked `checkpoint.pt`; 18/18 R14 primary manifest hashes match |
| R15.5.0 identity controls | 108/108 pass |
| Synthetic-data manifest | 4.3.0; 33/33 SHA-256 checks pass |
| Frozen repository-state artifact | `0c79910a11b4482e00c21d9a913f6bb4cd16c2d035b5a4ae7e92617a98febe16` unchanged |
| Frozen evidence diff | empty |
| Secret scan | no key/token/private-key pattern in the current tree or 124 audited commits; pattern-based only |
| Absolute paths | 49 tracked files (45 evidence, 4 docs); disclosed, not redacted |
| R15 TAI submission check | 10 pages; title 12/15, abstract 209/250, impact 122/150, keywords 6/6; 29 cited references; anonymized sources and PDF; evidence files byte-identical to `paper/r15_fidelity/`; numeric tokens and source citations preserved |
| R15 citation audit | 29 references verified against publisher, proceedings, JMLR or arXiv records; see `publication/citation_audit.csv` and `publication/citation_claim_map.md` |
| Clean-clone check | PASS on a fresh local `--no-hardlinks` clone at `ddf4c28`: all four layers, 345 tests (6 + 326 + 13), same pinned environment |
| CI on merged commit `ccd18c01` | All four workflows passed: software-quality, scientific-regression, evidence-integrity, publication |
| CI on merged commit `4cad501` | All four workflows passed: software-quality, scientific-regression, evidence-integrity, publication |
| CI on merged commit `83ff04c` | All four workflows passed: software-quality, scientific-regression, evidence-integrity, publication |
| CI on merged commit `d286f1a` | All four workflows passed: software-quality, scientific-regression, evidence-integrity, publication |
| CI on merged commit `03c70f6` | All four workflows passed: software-quality, scientific-regression, evidence-integrity, publication |
| CI on merged commit `57bf10b` | All four workflows passed: software-quality, scientific-regression, evidence-integrity, publication |

The test denominator is recorded in
[`test_denominator.md`](test_denominator.md): 345 = 326 scientific + 13
audit-safety + 6 config, with disjoint scopes and a verified union. CPU-only
gives 345 passed; with CUDA available, 344 pass and one CUDA-specific test
skips. The frozen `runs/release_test_receipt.txt` records 171 passed at
`4df7c0c` (dirty) and is historical, not the current count.

The clean-clone check is a fresh checkout on the same machine, not an
independent environment or an external replication. The final PR head `72a6d91`
added documentation-only corrections and was re-verified at the branch tip with
the same 345-test result; the merge commits `ccd18c01`, `4cad501`, `83ff04c`,
`d286f1a`, `03c70f6` and `57bf10b` then passed all four CI workflows. CI is
software and publication-build evidence, not external scientific review. The
publication layer builds `paper/main.tex`, `paper/r15_fidelity/main.tex` and
`paper/r15_tai_submission/main.tex` from a temporary copy, and runs
`scripts/check_r15_tai_submission.py`, so the frozen trees are not rewritten by
verification.

## 6. Open release decisions

These are recorded, not silently waived:

PR #3 through #8 were merged with these decisions still open; the merges do
not close them. No human scientific review was recorded on any of them; passing
CI is not external peer review.

1. **IEEE reference assets.** `ieee/TAI_template.pdf` and
   `ieee/IEEE-Title-List-August-2026-Hybrid.xlsx` have unresolved
   redistribution terms. Remove them or obtain and record IEEE permission.
   CC BY 4.0 does not cover them.
2. **bignumber.js notice.** `ieee/API.html` is upstream documentation; keep its
   MIT notice or remove the file.
3. **R15 environment lock.** Add a verified R15 lock, or declare
   `publication/dependency_versions.csv` authoritative while `requirements.lock`
   remains the historical v3 lock.
4. **Absolute paths.** 49 tracked files contain a home-directory prefix. They
   are unredacted because frozen hashes must stand; a future redaction requires
   a separately versioned migration and must not claim original hash identity.
5. **R13 logs.** 37 historical logs remain missing; the campaign is not
   complete.
6. **Citation metadata.** `CITATION.cff` cites the v4.3 paper. Add an R15
   citation entry or a separate citation file before an R15 release.
7. **Venue and external review.** R15.5.4 is complete: IEEE TAI was selected on
   2026-12-12 and the anonymized master is `paper/r15_tai_submission/`.
   R15.5.5 external review is not started; no reviewer was contacted. Portal
   submission remains open (ORCID, similarity check, open-access choice,
   AI-text disclosure and an anonymous artifact route).
8. **Submission status.** The R15 TAI master has not been submitted. Do not
   describe it as submitted, reviewed or accepted.

Closed since the R15.4 package: per-checkpoint identity controls are complete
(R15.5.0, 108/108), and formal R15.5.4 venue selection/conversion is complete
for IEEE TAI (2026-12-12). See `docs/r15_identity_controls.md` and
`docs/r15_5_4_venue_matrix.md`.

## 7. What a passing test proves

The acceptance sequence verifies software behaviour, claim-to-artifact
grounding, checksum integrity and manuscript builds. It does **not** establish
scientific truth, independent replication, or legal redistribution rights. A
clean clone must still obtain any missing large artifacts and must not be
described as a fresh re-run of a frozen campaign.
