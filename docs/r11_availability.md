# WP9 — R11 historical evidence availability

**Status:** recovered. All 83 previously missing R11 artifacts were located,
hash-verified and committed. R11 manifest coverage is now **166/166**.

## 1. The question WP9 had to answer

R11's checksum manifest lists 166 artifacts. Only 83 were committed. WP9 was a
bounded, **read-only** investigation to determine whether the other 83 could be
recovered as hash-verifiable originals, or whether the historical
reproducibility claim had to be formally limited.

The rule was absolute: recover **only** files that hash-match the frozen
manifest. A regenerated or retrained substitute is not a recovery, and no
training or alignment was permitted.

## 2. What was missing

Measured from `sha256sum -c runs/r11_causal_alignment/checksums.sha256`:

| Kind | Count | Path pattern |
| --- | ---: | --- |
| Aligner state dicts | 39 | `pinn/*/aligners/init_{0,1,2}.pt` for 13 runs |
| PINN checkpoints | 13 | 10 `pinn/*/checkpoint.pt` + 3 `pilots/*/checkpoint.pt` |
| Run logs | 31 | `logs/*.log` |
| **Total** | **83** | |

All 83 were **absent files**, never checksum mismatches. That distinction
matters: nothing was corrupted, the files simply were not in the commit.

## 3. Root cause

`.gitignore` lines 34 and 45:

```gitignore
*.pt
*.log
```

Every missing artifact matched one of those patterns. They were produced
locally and never force-added, so `git add` silently skipped them. WP1 later
force-added 13 R11 checkpoints and 43 R14 logs individually
(`git add -f`), which is why those specific files are present — but the WP1
pass covered only what R14/R15.5.0 needed, not the full historical set.

This is recorded as a process defect, not an accident: a `.gitignore` that
excludes the primary evidence format will always drop evidence unless every
add is explicit.

## 4. Where the artifacts were found

Four independent searches, in order of authority:

| Source | Result |
| --- | --- |
| R11 completion commit `fe0ce84` | 0 of 83 present |
| All 116 commits, every ref | 0 of 83 ever committed |
| 4 dangling commits (incl. lost work) | 0 of 83 |
| Remote `origin` | only `main` @ `689ca28`; no R11 tag |
| **Working tree of `main`** | **83 of 83 present** |

The decisive check was that the 13 checkpoint directories present in git
history are exactly the 13 checkpoints that are *present* — the missing set
(`burgers_tanh_*`, `poisson_fourier_*`, `pilots/*`) is entirely disjoint from
history. So git history held a different subset, not a duplicate of the gap.

The files survived only on the local disk of the `main` worktree, where they
had been produced on 2026-12-07 and never deleted.

## 5. Verification before recovery

Nothing was copied until it passed all four gates:

| Gate | Check | Result |
| --- | --- | --- |
| 1 | SHA-256 equals the frozen manifest digest | **83/83 match, 0 mismatch** |
| 2 | `torch.load` succeeds | **52/52 load** (13 ckpt @ 6 entries, 39 aligners @ 2) |
| 3 | Logs are non-empty real output | **31/31 non-empty**, JSON run records |
| 4 | Total size is sane for a commit | 1.3 MB (548 KB ckpt, 705 KB aligners, 93 KB logs) |

A file that failed gate 1 would have been rejected and reported as
unrecoverable. None did.

## 6. What was done

The 83 files were force-added to the WP9 branch (`git add -f`, since
`.gitignore` still excludes the patterns) without modification. No file was
touched, rewritten, or regenerated.

`.gitignore` was **not** changed. Removing `*.pt`/`*.log` would immediately
start tracking every future training checkpoint and log, which is a storage
decision belonging to WP7, not WP9. Instead the negation patterns are added so
that R11 evidence specifically is trackable:

```gitignore
!runs/r11_causal_alignment/pinn/**/*.pt
!runs/r11_causal_alignment/pilots/**/*.pt
!runs/r11_causal_alignment/logs/*.log
```

## 7. Effect on the claims

| Claim | Before | After |
| --- | --- | --- |
| R11 manifest coverage | 83/166 | **166/166** |
| R11 checksum integrity | 0 mismatched | 0 mismatched |
| R11 report grounding | 12 reports | 12 reports |
| "The R11 evidence inventory is complete and unmodified" | **not claimable** | **now claimable** |
| "R11 is fully reproducible" | not claimable | **still not claimable** — no re-run |

The tag `r11-completed-fe0ce84` is an annotated tag: the tag object is
`d235e6a`, and it peels to commit `fe0ce84`, which is an ancestor of `main`. The
recovered bytes are consistent with the tagged state: the manifest listing them
was committed at that tag and the recovered files hash-match it exactly.

This is worth stating explicitly because plain `git rev-parse
r11-completed-fe0ce84` returns `d235e6a`, not `fe0ce84`. That is ordinary
annotated-tag behaviour, not an inconsistency: `scripts/audit_r14_repository_state.py`
peels with `^{commit}`, and the frozen `repository_state.json` records
`fe0ce8442235ac…`. Documentation and tooling agree; no fix is required. Anyone
verifying by hand should use `git rev-parse 'r11-completed-fe0ce84^{commit}'`.

## 8. What this does not establish

- **Not** a re-run. The recovered files are the original bytes; no experiment
  was repeated and no scientific result was recomputed.
- **Not** proof the R11 campaign is reproducible from scratch. It proves the
  evidence inventory is complete and unmodified, which is a weaker and
  different claim.
- **Not** a solution to the ignore-pattern problem in general. R13's 37 missing
  logs are the same class of gap and are handled separately.
- The recovery depends on one local disk. Had that worktree been deleted, the
  83 files would have been unrecoverable and the historical claim would have
  had to be limited permanently.

## 9. Reproduction

```bash
# confirm the gap (before recovery)
sha256sum -c runs/r11_causal_alignment/checksums.sha256 | grep -c 'FAILED open or read'

# confirm completeness (after recovery)
sha256sum -c runs/r11_causal_alignment/checksums.sha256 | grep -c ': OK$'
# 166

# confirm the CI coverage tool agrees
python scripts/check_evidence_coverage.py
```

R11's coverage floor in `scripts/check_evidence_coverage.py` was raised from
83 to 166, so a future regression that drops an R11 artifact fails CI.
