# Audit and provenance script contracts (WP2)

**Base:** `f4b1ddd`

**Branch:** `research/wp2-audit-safety`
**Scope:** audit, checksum and dependency-provenance utilities only. No
scientific module, experiment runner, frozen artifact or manuscript is changed.

## 1. Contract

| Category | Default behaviour | Write behaviour |
| --- | --- | --- |
| `audit_*` | Inspect and print JSON to stdout | `--output PATH` |
| `check_*` | Verify and return an exit status | `--write --output PATH` where applicable |
| Checksum refresher | Verify existing checksums | `--write --output PATH` |
| Dependency recorder | Compare installed and recorded versions | `--write --output PATH` |
| `run_*` / `evaluate_*` / `summarize_*` / `generate_*` | Unchanged | Unchanged |

The shared guard is `scripts/audit_io.py`. It resolves the output path, refuses
to overwrite protected evidence, refuses to overwrite any existing output
without `--force`, and creates only the parent directory of an explicit output.

`--force` never overrides a protected frozen path. It only permits replacement
of an existing non-protected candidate.

## 2. Utility contracts

### 2.1 `audit_r14_repository_state.py`

Read-only default:

```bash
python scripts/audit_r14_repository_state.py
```

Explicit candidate report:

```bash
python scripts/audit_r14_repository_state.py \
  --output /tmp/r14_repository_state_audit.json
```

Legacy write: `runs/r14_replication/audits/repository_state.json`. That path is
protected and cannot be overwritten. Exit `1` means an audit finding; exit `2`
means a refused output.

### 2.2 `audit_r14_checkpoints.py`

Read-only default prints the inventory JSON. An explicit candidate is written
only with `--output PATH`; `checkpoint_inventory.json` is protected. The audit
still trains nothing and optimizes nothing.

### 2.3 `audit_r14_4_readiness.py`

Read-only default prints the readiness JSON. It no longer creates missing
Allen-Cahn training-config files. Missing configs are recorded under
`allen_cahn_train_configs.missing` and added to `blockers`. `--output PATH`
writes a candidate report only.

### 2.4 `audit_r14_7_readiness.py`

Read-only default prints the readiness JSON. `r14_7_readiness.json` is
protected; `--output PATH` writes a candidate only.

### 2.5 `refresh_r13_checksums.py`

Verify by default; writes nothing:

```bash
python scripts/refresh_r13_checksums.py --check
```

Write a candidate checksum manifest:

```bash
python scripts/refresh_r13_checksums.py --write \
  --output runs/r13_physics_fidelity/audits/new_checksum_manifest.sha256
```

An optional `--manifest-output PATH` writes a candidate JSON manifest. The
committed `checksums.sha256` and `manifest.json` are protected.

### 2.6 `refresh_r14_checksums.py`

Same contract as R13. The committed R14 checksum manifest and manifest.json
cannot be overwritten. A new candidate file under `runs/r14_replication/audits/`
is allowed because it does not replace frozen evidence.

### 2.7 `check_dependency_licences.py`

The filename is retained to avoid a compatibility rename; it is the dependency
recorder described in the roadmap.

Compare installed versions with the recorded release (default, no write):

```bash
python scripts/check_dependency_licences.py --check
```

Write a candidate record:

```bash
python scripts/check_dependency_licences.py --write \
  --output publication/dependency_versions_candidate.csv
```

`publication/dependency_versions.csv` is protected; the candidate must be
reviewed before adoption.

## 3. Protected paths

The guard refuses existing files under these frozen roots:

- `runs/r11_causal_alignment/`
- `runs/r12_fidelity/`
- `runs/r13_physics_fidelity/`
- `runs/r14_replication/`
- `data/`
- `paper/main.tex`, `paper/sections/`, `paper/references.bib`

It additionally protects every historical R14 audit JSON, both R13/R14
checksum and manifest files, the two Allen-Cahn seed 11/22 training configs, and
`publication/dependency_versions.csv`.

Newly created candidate files are allowed; existing protected files are not.
There is no `--force` override for protected evidence.

## 4. Tests

`tests/unit/test_audit_safety.py` contains 13 tests covering:

- frozen-file refusal for an existing audit JSON;
- new candidate creation under a frozen audit directory;
- explicit output creation and non-protected overwrite refusal;
- read-only behavior of all four audit scripts;
- checksum verification without rewriting the manifest;
- missing checksum evidence reported without creating it;
- deterministic dependency comparison;
- protected dependency-record refusal;
- nonzero exit status for failed audits and mismatches.

Every destructive test runs on `tmp_path`; no test writes to the real R14 tree.

## 5. Verification on this branch

- Focused tests: `13 passed`.
- Full suite on the WP2 branch: **309 passed, 1 skipped**.
- Ruff and `py_compile`: all checks passed.
- Frozen R14 hashes before and after the safe audit: unchanged.
- All four audit CLIs were exercised on this branch: checkpoint inventory exit
  `0`; readiness audits exit `1` because branch evidence is absent; repository
  state exit `1` (branch-specific finding). None wrote a file.
- `audit_r14_repository_state.py` default: exit `1` (branch-specific finding),
  no write.
- Explicit `--output /tmp/...` candidate: written; protected
  `repository_state.json`: exit `2`, unchanged.
- `refresh_r14_checksums.py --check`: `43 missing, 0 mismatched, 0 extra`.
- `refresh_r13_checksums.py --check`: `37 missing, 0 mismatched, 0 extra`.
- `check_dependency_licences.py --check`: `OK dependency versions: 10 recorded
  entries match`.
- A temporary 56-file WP1 overlay (43 R14 logs + 13 R11 checkpoints) gave
  R14 **737/737**, R11 **83/166 with 0 mismatches**, R14 grounding OK, and all
  13 inventory checkpoints hash-matching. The full suite remained **309
  passed, 1 skipped**. The overlay was removed and was never committed.
  *(R11 read 83/166 at the WP2 branch base `f4b1ddd`; WP9 later recovered the
  remaining 83 entries, so R11 is 166/166 on current branches. This line
  records the WP2 verification run, not current state.)*
- Submission worktree `6bd50b7` remains unchanged: R14 **737/737**, R15.5.0
  **5/5**, verifier **108/108**.

The R13/R14 missing entries are branch-specific: this worktree is based on
`f4b1ddd` and does not include the WP1 distribution commit `5389f1b`. WP2 did
not add or regenerate those logs.

## 6. Remaining risks

- The R13 checksum manifest has the same ignored-log distribution problem seen
  in R14 before WP1. It is outside WP2 scope and is not repaired here.
- R14 737/737 is verified with a temporary WP1 overlay and in the submission
  worktree; a clean clone of this branch alone remains 694/737 until the
  branches are integrated.
- A future policy should add narrow `.gitignore` negations or an explicit
  evidence manifest; WP2 only prevents the audit utilities from compounding the
  problem.
