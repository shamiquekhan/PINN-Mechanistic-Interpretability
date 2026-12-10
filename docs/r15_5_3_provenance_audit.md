# R15.5.3 licence and provenance audit

**Status:** complete as a documentation/metadata audit. Two release decisions
remain explicitly unresolved; they are recorded below, not silently waived.
**Baseline:** `03001f3` (public `main`).
**Branch:** `research/r15-5-3-provenance`.
**Date:** 2026-12-11.
**Scope:** dependency/licence inventory, checkpoint and synthetic-data
provenance, reproducible secret scan, third-party redistribution register,
absolute-path disclosure and the R13 availability statement. No PINN training,
alignment run, package upgrade, frozen-artifact rewrite or manuscript-number
change was performed. This is not legal advice and not a full legal audit.

## 1. Result summary

| Item | Result |
| --- | --- |
| Runtime dependency record | 10 recorded entries (Python + 9 packages); version check passes |
| Checkpoint provenance | 31 tracked `checkpoint.pt`; 18/18 R14 primary manifest hashes match a tracked file; 108/108 identity controls pass |
| Synthetic data | `data/manifest.json` 4.3.0, 33 files, 33/33 SHA-256 checks pass; no external dataset |
| Secret scan | No key/token/private-key pattern in the current tree or 124 audited commits; no key-like tracked filename |
| Third-party register | IEEE class/bst LPPL; skills MIT/CC BY 4.0; `ieee754` BSD-3-Clause; two IEEE reference assets **UNRESOLVED** |
| Absolute paths | 49 tracked files contain the home-directory prefix (45 evidence, 4 docs); disclosed, not redacted |
| R13 availability | **152/189**, 37 missing logs, 0 mismatches; not complete |

## 2. Dependency and licence inventory

Canonical record: [`publication/dependency_licences.md`](../publication/dependency_licences.md).
Machine-checked versions: [`publication/dependency_versions.csv`](../publication/dependency_versions.csv).

| Package | Version | Licence | Role |
| --- | --- | --- | --- |
| Python | 3.13.9 | PSF-2.0 | runtime |
| PyTorch | 2.6.0+cu124 | BSD-3-Clause | training, autograd, interventions |
| NumPy | 2.5.3 | BSD-3-Clause (declared expression also includes 0BSD, MIT, Zlib, CC0-1.0) | arrays and reference caching |
| SciPy | 1.18.1 | BSD-3-Clause | scientific utilities |
| Matplotlib | 3.10.6 | PSF-based (BSD-compatible) | figures |
| pandas | 2.3.3 | BSD-3-Clause | result tables |
| pytest | 9.0.3 | MIT | tests |
| PyYAML | 6.0.3 | MIT | configuration |
| pydantic | 2.13.4 | MIT | configuration schema validation |
| scikit-learn | 1.7.2 | BSD-3-Clause | calibration and baseline metrics |

Verification command and result:

```bash
python scripts/check_dependency_licences.py --check
# OK dependency versions: 10 recorded entries match
```

**Limitation.** `scripts/check_dependency_licences.py` compares recorded
package versions with the installed environment. It is **not** a full legal
audit: it does not inspect transitive dependencies, package source, bundled
notices or the complete licence text, and its licence column is hand-maintained.
All recorded runtime licences are permissive (BSD/MIT/PSF-style); no copyleft
runtime dependency is required.

**Lock-file finding.** `requirements.lock` is the historical v3
exact-reproduction lock, not the R15 environment record. It pins NumPy 2.3.5,
SciPy 1.16.3 and pytest 8.4.2 while the R15 record has 2.5.3, 1.18.1 and 9.0.3,
and it omits pandas. No package was changed. Whether to add a separate R15 lock
or declare the CSV authoritative is **UNRESOLVED** as a packaging decision.

## 3. Checkpoint provenance

### Inventory

- 31 tracked `checkpoint.pt` files: 26 R11 (13 primary, 10 alternate-architecture
  and 3 pilots) and 5 new R14 checkpoints.
- The R14 primary cohort is 18 checkpoints: 13 reused R11 primary checkpoints
  plus 5 R14-trained checkpoints (Allen--Cahn seeds 11 and 22; seed 33 for all
  three families).
- The R14 alignment tree contains 311 tracked `.pt` aligners; 108 primary
  aligners were evaluated by R15.5.0.

### Hash and manifest verification

Every R14 primary seed manifest records `checkpoint_sha256`, the training
config, the stored seed/family/architecture, coordinate hashes and
`selected_by: minimum validation objective of the same method`. The five new
checkpoints also have `provenance.json` with the source recipe, training-config
hash, quality gate, best step and wall time.

Result of matching every R14 seed manifest hash against a tracked checkpoint:

```text
R14 seed manifests: 18  hash->file matched: 18  missing: 0  distinct hashes: 18
```

Frozen-manifest checks:

| Check | Result |
| --- | --- |
| R11 checksums | 166/166 OK |
| R12 checksums | 12/12 OK |
| R14 checksums | 737/737 OK |
| R15.5.0 identity-control checksums | 5/5 OK |
| R14 primary checkpoint admission | 18/18 admitted by the pre-registered quality protocol |
| R15.5.0 identity controls | 108/108 pass; 0 fail, 0 error |
| Frozen repository-state artifact | `0c79910a11b4482e00c21d9a913f6bb4cd16c2d035b5a4ae7e92617a98febe16` |

No checkpoint or aligner bytes were changed by this audit. There are no
third-party pretrained weights; all checkpoints were trained from this
repository's code and synthetic reference solutions.

## 4. Synthetic-data provenance

`data/manifest.json` version 4.3.0 (2026-10-25) records 33 authoritative
aggregate artifacts; `sha256sum -c data/checksums.sha256` returns 33/33 OK.
The manifest states that all datasets are generated in-repo and that there is
no external data.

The generators are:

- `experiments/run_pipeline.py` stages 1-13 for the benchmark artifacts;
- `operators/fno.py::green_function_dataset` for the FNO dataset;
- `experiments/positive_control.py::PlantedFeatureWorld` for the
  planted-feature bank;
- the repository's own PDE/reference solvers for the Poisson, Burgers and
  Allen--Cahn fields.

The R14 manifests record per-checkpoint seeds and locked coordinate hashes;
R15.5.0 re-verified 108 coordinate reconstructions. The data card's version is
historical (v3); the authoritative version is the 4.3.0 manifest. `data/README.md`
still says 3.0.0. That is a documentation inconsistency, not a hash mismatch;
correcting it is deferred because it sits under the frozen `data/` root.

## 5. Reproducible secret scan

**Method:** pattern scan of every tracked text file and every commit's textual
diff; filename scan of all paths in history. No entropy scanner
(`gitleaks`, `trufflehog` or `detect-secrets`) was installed, so the result is
a pattern scan, not a proof that no secret exists.

**Revision:** R15.5.3 audit tree at `b495641` (124 commits in the repository at
scan time). The scan was rerun for the documentation commit; only documentation
changed.

Commands and results:

```bash
# 1. Key-like tracked filenames
git ls-files | grep -Ei \
  '(^|/)(\.env|\.env\..*|id_rsa|id_ed25519|.*\.pem|.*\.key|credentials|secrets?\.(json|ya?ml|txt))$'
# no output

# 2. Current tree: provider tokens and private-key headers
git grep -a -n -E \
  'AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|sk-[A-Za-z0-9]{32,}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN (RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----' -- .
# no matches

# 3. Full history: textual diffs of all 124 commits
git log --all -p --format= | grep -nE \
  'AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|sk-[A-Za-z0-9]{32,}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN (RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----'
# no matches

# 4. Key-like filenames anywhere in history
git log --all --name-only --pretty=format: | sort -u | grep -Ei \
  '(^|/)(\.env(\..*)?|id_rsa|id_ed25519|.*\.pem|.*\.key|credentials|secrets?\.(json|ya?ml|txt))$'
# no matches
```

The separate home-directory-path scan is a disclosure check, not a secret
check: 49 tracked files contain the local home prefix. They are enumerated in
§6. No credential, private key or provider token was found.

## 6. Absolute-path treatment

At this audit, the literal home-directory prefix appears in **49 tracked
files**:

| Area | Files |
| --- | ---: |
| `runs/r11_causal_alignment/` | 33 |
| `runs/r12_fidelity/` | 6 |
| `runs/r14_replication/` | 5 |
| `runs/r13_physics_fidelity/` | 1 |
| `docs/` (environment, health audit, identity controls, submission plan) | 4 |

The five R14 files are four PyTorch CUDA warnings and one audit-output path.
The other occurrences are historical run logs, JSON fields and documentation.
No password, token or private environment value is present.

**Treatment:** distribute the frozen logs and manifests unchanged and record
the disclosure. Redacting only some lines would break the frozen SHA-256
manifests without reducing disclosure, because the same prefix appears
elsewhere. A future public-redaction migration must cover all tracked absolute
paths in a separate documented change and must not claim the original hashes.
R15.5.3 does not rewrite any frozen log or manifest.

## 7. Third-party redistribution register

Full register: [`publication/third_party_assets.md`](../publication/third_party_assets.md).

- **CLEARED:** IEEEtai.cls, IEEEtran.cls and IEEEtran.bst (LPPL 1.3, notices
  retained); IEEEtran HOWTO (LPPL 1.3); `ieee754` (BSD-3-Clause); the seven
  `.agents/skills` folders (MIT tooling and CC BY 4.0 content, with
  `scientific-writing` declaring MIT and K-Dense Inc.); Python runtime packages
  (permissive, not vendored); LaTeX packages (not vendored).
- **UNRESOLVED:** `ieee/TAI_template.pdf` (IEEE sample manuscript) and
  `ieee/IEEE-Title-List-August-2026-Hybrid.xlsx` (IEEE title list) have no
  confirmed redistribution grant. They are reference material, not manuscript
  build inputs. Before a public release, remove them or obtain and record IEEE
  terms. CC BY 4.0 must not be described as covering them.
- **Notice action:** `ieee/API.html` is upstream bignumber.js documentation
  (MIT), but the bundle carries no version or licence text. Keep the upstream
  MIT notice or remove the file.

## 8. R13 availability

R13 is **152/189**: 152 present files hash-verified, 37 historical per-run
`.log` files absent, 0 mismatches. All missing entries are logs; no structured
result artifact is missing. R13 must not be described as complete. Full
statement and reproduction commands:
[`docs/r13_availability.md`](r13_availability.md).

## 9. Verification and limitations

| Check | Result |
| --- | --- |
| Dependency check in the pinned environment | 10/10 recorded versions match |
| `git diff --check` | clean |
| Frozen paths vs `03001f3` (`runs/`, `data/`, manuscript sources) | empty diff |
| R11/R12/R13/R14/R15.5.0 integrity | R11 166/166, R12 12/12, R13 152/189 with 0 mismatches, R14 737/737, R15 5/5 |
| Repository-state hash | unchanged (`0c79910a…`) |
| Link/path check | all relative links in the changed documents resolve |
| Full acceptance gate | `scripts/verify_all.sh` **PASS** from a clean committed tree, using the baseline Ruff 0.12.0 |
| Repository audit | 32/33; the only failure is the release-time `Branch = main` assertion, excused by `--allow-branch` |
| Test suite | 345 passed CPU-only (326 scientific + 6 config + 13 audit-safety) |

**Limitations.**

- The licence review is a provenance review, not legal advice; it does not
  evaluate every transitive package licence.
- The secret scan is pattern-based, not entropy-based; binary blobs are not
  decoded.
- The default conda Ruff is 0.17.7, while the committed lint baseline requires
  0.12.0. The acceptance gate was therefore run with a temporary
  `--system-site-packages` environment containing Ruff 0.12.0; the tree is not
  lint-clean under the newer Ruff either, so the pinned version is required for
  a comparable ratchet. This is an environment finding, not a new code finding.
- The R13 log gap remains open.
- The `ieee/` reference bundle and the v3-lock/R15-environment mismatch need a
  human release decision.
- `data/README.md` still states 3.0.0; the authoritative `data/manifest.json` is
  4.3.0 and all 33 hashes pass.

## 10. Decisions required (not made here)

1. Remove the `ieee/` reference bundle from the public release, or obtain and
   record IEEE permission for `TAI_template.pdf` and the title-list XLSX.
2. Keep the bignumber.js HTML with its upstream MIT notice, or remove it.
3. Add a verified R15 lock, or document `dependency_versions.csv` as the
   authoritative R15 environment record while `requirements.lock` remains
   historical.
4. Decide whether to recover the 37 R13 logs or leave the gap documented.

No publisher, reviewer or rights holder was contacted. No push, merge or
publication action was taken.
