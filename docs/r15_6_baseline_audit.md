# R15.6 baseline audit (G0)

Read-only audit of the local checkout and the remote branch before release
archival. No repository file was modified by the audit.

## Checkout identity

| Field | Value |
| --- | --- |
| Primary checkout | repository root, branch `main`, HEAD `d775b18` |
| Candidate | branch `r15.6-referee-revision`, HEAD `5ee2390`, linked worktree |
| Remote | `origin` → `github.com/shamiquekhan/PINN-Mechanistic-Interpretability` |

The primary checkout does **not** contain the R15.6 commits as ancestors; the
candidate exists via the branch ref. Archival must therefore target
`refs/heads/r15.6-referee-revision`, never `main` HEAD.

## Remote reference state

Checked with `git ls-remote` (no fetch, no ref update):

| Ref | Remote SHA | Local |
| --- | --- | --- |
| `refs/heads/main` | `d775b18` | `d775b18` |
| `refs/heads/r15.6-referee-revision` | `5ee2390` | `5ee2390` |

Local and remote agree; the candidate is not behind.

## Commit graph

```
d775b18  base
   └── 16617f7  scientific referee revision
          └── 6d97f42  distributional methods documentation
                 └── 5ee2390  activation-split correction (tip)
```

`git rev-list --count d775b18..5ee2390` = **3**.

## Worktree classes

Primary checkout: 0 staged, 69 unstaged tracked, 68 untracked (expanded), 991
ignored entries. Candidate worktree: 0 staged, 0 unstaged, 0 untracked, 17
ignored cache entries.

The primary working tree is a **stale duplicate**: 62 of its 69 modified files
are byte-identical to `5ee2390`, and the remainder are older versions
superseded by commits 2 and 3. It must not be committed over the candidate.

Protected paths, present and untouched:

```
runs/r11_causal_alignment/logs/audit_allen_cahn.log
runs/r11_causal_alignment/pinn/allen_cahn_fourier_seed7_audit/aligners/
```

Ignored `*.log` files: 37 R13 artifacts exist in the primary checkout and none
in a clean checkout, which is the documented cause of the R14 state-contract
inversion. The historical assertion was not modified.

## Artifact verification

- `analysis/r15_revision/manifest.csv`: 146 entries, **0 missing, 0 mismatched**
  (verified read-only; `make_manifest.py` was not run).
- TAI contract checker passes at the tip.
- Anonymous PDF: 10 pages, 0 identity hits, empty metadata.

## Documentation discrepancies found

| ID | Finding | Treatment |
| --- | --- | --- |
| D1 | Candidate has three commits, not the earlier two | Recorded here; `6d97f42` remains recoverable |
| D2 | Primary HEAD is `main`, not the candidate | Archive by branch ref |
| D3 | Primary checkout dirty | Not committed over the candidate |
| D4 | `paper/r15_tai_submission/README.md` names source branch `research/r15-agreement-primary` | Stale; actual branch is `r15.6-referee-revision` |
| D5 | `publication/release_manifest.md` records `6dbcae9`, 31 references, R15.5.4 | Historical receipt; superseded by this addendum, not overwritten |
| D6 | `docs/paper_repository_map.md` describes an R15.4 draft with 31 references | Stale |
| D7 | Two citation audits coexist: 31 historical, 32 current | Both valid; the current manuscript uses the 32-entry audit |
| D8 | `docs/r15_reviewer_audit.md` is a self-audit | Does not count as external review |
| D9 | Branch public and unprotected; CI at tip unverified | Verify before claiming green |

## Result

PASS with documented differences. No critical artifact missing. The candidate is
intact, the remote matches local, and the analysis manifest verifies. The
outstanding items are documentation staleness (D4–D6) and unverified remote CI
(D9), neither of which blocks the scientific candidate.
