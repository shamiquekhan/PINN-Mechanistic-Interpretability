# Release manifest

**Status:** current public snapshot and verification receipt, 2026-12-11.
**Scope:** repository release identity, environment, evidence completeness and
open decisions. This is not a new scientific release and does not change any
frozen artifact or manuscript result.

## 1. Canonical identity

| Item | Value |
| --- | --- |
| Public branch | `main` |
| Public base commit | `aa2c62f0fe87bc4bbc960fb952ff22f8cd5f41c9` |
| Public merge | PR #2, `research/r15-5-3-provenance` |
| Release candidate branch | `research/r15-5-4-release` |
| Reviewed candidate commit | `ddf4c283cb5904e2a5b65ae5388f495fcc53e875` |
| R15 experimental freeze | `7579162` |
| R15 manuscript state | R15.4 draft + R15.5.3 provenance audit + R15.5.4 validation-reporting update |
| v4.3 campaign | frozen; cited as version 4.3.0 |
| Release manifest | this file |

The public base contains the R15.5.3 audit merge. The R15.5.4 release
candidate is four commits ahead at `ddf4c28`; that is the commit reviewed for
this release-readiness pass. Later documentation-only commits do not change
code, evidence or manuscript results. Local `main` was fast-forwarded to the
public base; no history was rewritten.

## 2. Canonical manuscripts

| Manuscript | Source | Status | Evidence entry point |
| --- | --- | --- | --- |
| **R15 fidelity/DAS** | `paper/r15_fidelity/` | Current journal draft; not submitted | `paper/r15_fidelity/evidence_matrix.csv`; `runs/r14_replication/`; `runs/r15_submission/identity_controls/` |
| **v4.3 SAE/PCA** | `paper/main.tex` | Frozen publication campaign | `RESULTS.md`; `runs/`; `data/manifest.json` |

These are separate studies. The paper-to-repository map is
[`docs/paper_repository_map.md`](../docs/paper_repository_map.md).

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

Result at the R15.5.4 release-readiness acceptance run on reviewed candidate
`ddf4c283cb5904e2a5b65ae5388f495fcc53e875`: **OVERALL: PASS**, with all four
layers (software, scientific, evidence, publication) passing. The test run used
CPU-only execution and the pinned Ruff 0.12.0 environment.

| Check | Result |
| --- | --- |
| Unit/integration tests | 345 passed |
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
| Clean-clone check | PASS on a fresh local `--no-hardlinks` clone at `ddf4c28`: all four layers, 345 tests (326 + 13 + 6), same pinned environment |

The clean-clone check is a fresh checkout on the same machine, not an
independent environment or an external replication. A documentation-only
follow-up commit was re-verified at the branch tip with the same 345-test
result; it changes no code, evidence, manuscript numbers or builds. The
publication layer also builds `paper/main.tex` and
`paper/r15_fidelity/main.tex` from a temporary copy, so the frozen trees are
not rewritten by verification.

## 6. Open release decisions

These are recorded, not silently waived:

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
7. **Venue and external review.** R15.5.4 (venue conversion) and R15.5.5
   (external review package) require human decisions; no reviewer was contacted.

Closed since the R15.4 package: per-checkpoint identity controls are complete
(R15.5.0, 108/108). See `docs/r15_identity_controls.md`.

## 7. What a passing test proves

The acceptance sequence verifies software behaviour, claim-to-artifact
grounding, checksum integrity and manuscript builds. It does **not** establish
scientific truth, independent replication, or legal redistribution rights. A
clean clone must still obtain any missing large artifacts and must not be
described as a fresh re-run of a frozen campaign.
