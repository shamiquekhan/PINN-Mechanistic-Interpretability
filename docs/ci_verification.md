# CI verification — four independent layers

This document describes what CI actually enforces on this repository, why each
contract is shaped the way it is, and what it deliberately does **not** claim.

Run everything locally with one command:

```bash
scripts/verify_all.sh              # all four layers
scripts/verify_all.sh software     # layer 1
scripts/verify_all.sh scientific   # layer 2
scripts/verify_all.sh evidence     # layer 3
scripts/verify_all.sh publication  # layer 4
```

The script exits with the first failing layer's status and prints
`OVERALL: PASS` or `OVERALL: FAIL`. It is read-only with respect to evidence:
no step trains a model, runs an alignment campaign, or rewrites a manifest.

| Layer | Workflow | Purpose |
| --- | --- | --- |
| 1 | `software-quality.yml` | compilation, imports, wheel build/import, lint ratchet, config tests, repository audit |
| 2 | `scientific-regression.yml` | PDE, autograd/derivative, graph, residual, loss, R14/R15 protocol tests |
| 3 | `evidence-integrity.yml` | integrity **and** coverage as separate verdicts, grounding gates, identity verifier |
| 4 | `publication.yml` | run inventory, bibliography integrity, R15 grounding, both source manuscripts and the anonymized TAI submission master in a temporary copy |

Each test file runs in exactly **one** layer, so the totals still add up:

| Layer | Tests | Count |
| --- | --- | ---: |
| 1 | `tests/unit/test_config.py` | 6 |
| 2 | all others | 326 |
| 3 | `tests/unit/test_audit_safety.py` | 13 |
| — | **total** | **345** |

345 is the full-suite count under `CUDA_VISIBLE_DEVICES=""`. With CUDA
available, `test_external_review_fixes.py:242` skips and the total is 344
passed + 1 skipped; CI runs CPU-only, so it sees 345.

The files under `runs/release_*` are historical v3.5 receipts at `4df7c0c`
(dirty, 171 passed); they are frozen and are not the current denominator. See
[`publication/test_denominator.md`](../publication/test_denominator.md).

## 1. Integrity and coverage are never collapsed

Layer 3 keeps integrity and coverage separate, which is why it has three jobs.

| Verdict | Meaning | Failure class |
| --- | --- | --- |
| **integrity** | every file the manifest *lists* hashes to its recorded digest | a present file was altered |
| **coverage** | how many listed files *exist* | a listed file is absent |
| **truncation** | the manifest itself lists fewer entries than it should | an entry was deleted from the manifest |

A missing historical artifact is **not** a checksum mismatch and **not** a
successful complete verification. `scripts/check_evidence_coverage.py` reports
both and uses distinct exit codes so CI can contract on them independently:

| Exit | Meaning | Who fails |
| ---: | --- | --- |
| 0 | integrity clean, coverage at floor | nobody |
| 1 | a present file does not match its digest, **or** a manifest is truncated | `integrity` job |
| 2 | coverage below the floor | `coverage` job |
| 3 | a manifest is missing or unreadable | both |

### The truncation hole in the grounding gates

The `check_r*_grounded.py` gates iterate over the manifest and confirm each
listed entry exists and hashes correctly. That is a sound check, but it is
one-directional: it validates *listed* entries and cannot see an entry that was
deleted from the manifest. A manifest truncated from 737 to 727 entries, with
all 727 remaining files intact, passes every grounding gate.

Verified as a negative test on a throwaway clone:

| Mutation | `check_r14_grounded.py` | `check_evidence_coverage.py` |
| --- | --- | --- |
| delete one R14 artifact | fail (missing file) | fail (coverage) |
| corrupt one R14 artifact | fail (mismatch) | fail (integrity) |
| **delete 10 manifest lines only** | **pass** | **fail** |

This is why the coverage tool records `expected_total` per campaign and
cross-checks `runs/r14_replication/manifest.json`'s `n_files` against the
checksums list length. Truncation gets its own verdict, a third failure class
distinct from a gap and from a mismatch, because the files that remain are
intact.

Recorded state on this baseline:

| Campaign | Integrity | Coverage | Floor |
| --- | --- | --- | ---: |
| R11 | OK | 166/166 | 166 |
| R12 | OK | 12/12 | 12 |
| R13 | OK | 152/189 | 152 |
| R14 | OK | 737/737 | 737 |
| R15.5.0 | OK | 5/5 | 5 |
| data | OK | 33/33 | 33 |

R11 was 83/166 until WP9 recovered the missing artifacts; it is now complete
(see [`docs/r11_availability.md`](r11_availability.md)). R13 still has a known
coverage gap: **0 checksum mismatches**, 37 absent logs. The `coverage` job
emits a `::notice` for each gap rather than a silent pass, and the floor is a
recorded historical fact. Raising a floor requires recovering an artifact;
lowering one to make CI green is explicitly forbidden.

## 2. The lint gate is a ratchet, not a clean-tree assertion

`ruff check .` reports **289 findings** on this baseline (223 under the `E9,F`
selector CI uses). The tree is not clean and will not be until the refactor
work packages.

Two dishonest options were rejected:

- `--exit-zero`: proves nothing, and would stay in place forever.
- hard-fail on any finding: permanently red, so people stop reading it.

Instead `scripts/check_lint_ratchet.py` compares against
`docs/lint_baseline.json`, a set of fingerprints (`code path row:col`), and
fails only on findings **not** in the baseline:

```text
baseline findings : 223
current findings  : 223
newly introduced   : 0
removed            : 0
OK no new lint findings
```

Fixing a finding is always allowed and reported as `removed`. Introducing one
fails even if the total count is unchanged, which a count-based gate would miss.
The baseline is version-pinned: `ruff 0.12.0` is installed in CI and recorded in
the file, because a different ruff can report different findings.

## 3. `final_repo_audit.py` and the branch assertion

`scripts/final_repo_audit.py` contains a release-time gate:

```python
check("Branch = main", branch == "main", f"current: {branch}")
```

That is correct for a release and wrong for a pull request, where the checkout
is a feature branch or a detached HEAD by design. Run unmodified in CI it fails
**1/33 on every PR**, hiding the other 32 integrity checks.

`scripts/check_repo_audit.py` runs the audit unchanged and excuses *only* that
one assertion, and only when `--allow-branch` is passed:

| Situation | Result |
| --- | --- |
| clean `main` | `33/33` pass |
| clean detached HEAD, `--allow-branch` | `32/33`, branch assertion permitted |
| clean detached HEAD, no flag | fail |
| dirty tree | **fail** |
| missing required file | **fail** |

The audit is never patched or monkey-patched. Its branch assertion still runs
and still prints.

## 4. The R13 coverage gap is asserted, not tolerated

`audit_r14_repository_state.py` exits 1 on this branch because 37 R13 logs were
never committed. Accepting "exit 1 is expected" would also accept a real
mismatch, a rewritten manifest, or a spurious training run.

`scripts/check_state_contract.py` asserts the *shape* of the failure:

- R13 reports exactly **37** failures, every one prefixed `missing:`
- **no** failure mentions `mismatch`
- data checksums clean
- no training and no alignment performed
- the merge touched no R11/R12/R13 path

The check enforces that shape; any deviation fails.

## 5. The wheel is built and imported from an isolated install

`pyproject.toml` is the installable package surface. The v3.0.0 wheel was
missing `causal_alignment` because the setuptools include list did not name it;
`scripts/check_wheel.py` now builds a wheel from a temporary copy of every
top-level package, rejects evidence/tests/caches/generated output, installs the
wheel with `--no-deps` into a temporary target, and imports every package from
outside the repository. The check runs in layer 1 on both Python versions.

## 6. Bibliography integrity is checked against a fresh BibTeX run

Every `references.bib` under `paper/` with a sibling `main.tex` is an active
manuscript: the frozen v4.3 paper, the R15 draft, the R11 focused draft and the
anonymized TAI master. `scripts/check_bibliography.py` fails on placeholder
authors or titles, runs a fresh LaTeX + BibTeX pass in a temporary copy, fails
on BibTeX warnings, missing entries or an empty bibliography, and compares the
freshly generated `.bbl` with the committed one when the `.bbl` is tracked.
R11's `.bbl` is intentionally untracked, so its `.bib` and generated
bibliography are checked instead. The gate runs in the publication layer and
in CI.

## 7. Nothing writes into evidence

Every layer asserts that verification did not modify tracked evidence:

```bash
git status --porcelain -- runs data paper publication
```

Layers 2, 3 and 4 each run this check. CI never regenerates a manifest, never
trains, never rewrites a table. The publication job builds each PDF inside
`mktemp -d`, so a build cannot touch `paper/`.

All audit and check tools run in their default read-only mode. `--write` paths
exist on the checksum refreshers but are never invoked in CI.

The anonymized IEEE TAI submission master at `paper/r15_tai_submission/` is
checked by `scripts/check_r15_tai_submission.py`. It enforces:

- no author name, email, public repository URL or absolute path in the
  submission sources or the built PDF;
- title ≤15 words, abstract ≤250 words, impact statement 100–150 words,
  3–6 keywords and a PDF of at most 10 pages;
- tables, figures, supplementary CSVs, `evidence_matrix.csv` and
  `run_inventory.json` are byte-identical to `paper/r15_fidelity/`;
- prose sections may differ after the humanization pass, while numeric tokens
  and source citation coverage remains invariant.

The master's PDF is also built in `mktemp -d`, so the check cannot modify
`paper/`. Passing this check means the master is anonymized and within the
recorded format limits; it does not mean the manuscript was submitted.

## 8. What this CI does not claim

- It does not prove R11 is fully reproducible; the evidence inventory is now
  complete (166/166 after WP9), but no R11 experiment was re-run to demonstrate
  end-to-end reproducibility from scratch.
- It does not prove R13 log coverage is complete; 37 logs are absent.
- It does not run CUDA paths; committed evidence is a CPU run.
- It does not run training or alignment; a green build is not a new scientific
  result.
- It does not make the tree lint-clean; it prevents lint from getting worse.
- A passing `publication` job means the PDFs build, not that the manuscript is
  accepted.
- The TAI submission check verifies anonymity and format limits, not external
  similarity, ORCID linkage, fee payment or portal acceptance.

## 9. Removed workflows

| Removed | Replaced by | Reason |
| --- | --- | --- |
| `tests.yml` | layers 1 + 2 | split software from scientific; CPU smoke duplicated layer 2 |
| `lint.yml` | layer 1 | `--exit-zero` made it a no-op |
| `repository-check.yml` | layers 1 + 3 | grounding duplicated `results_check.yml`; audit now gated |
| `results_check.yml` | layer 3 | duplicate of the step inside `repository-check.yml` |

The roadmap required the duplicate results job to be resolved; it now runs in
exactly one place, `evidence-integrity.yml` → `grounding`.
