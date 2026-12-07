# R11 completion checklist

This is the execution record for the follow-up work after the confirmatory
12-run matrix. It is updated from artifacts, not from memory.

## Completed

| Item | Artifact | Status |
| --- | --- | --- |
| Confirmatory matrix (2 PDEs x 2 architectures x 3 seeds) | `runs/r11_causal_alignment/pinn/*/report.json` | complete |
| Synthetic DAS gate | `runs/r11_causal_alignment/synthetic_gate.json` | PASS |
| Matched no-swap control (three initialisations) | per-run reports | complete |
| Reconstruction / decodability diagnostics | `runs/r11_causal_alignment/reconstruction_diagnostics.json` | complete |
| Exploratory k sweep (k=2,4,8) | `runs/r11_causal_alignment/pinn/*_k*/report.json` | complete |
| Exploratory layer sweep (layers 0,2) | `runs/r11_causal_alignment/pinn/*_layer*/report.json` | complete |
| Allen-Cahn post-confirmatory family (3 Fourier seeds) | `runs/r11_causal_alignment/allen_cahn_report.json` | complete; all R11b |
| Rowspace/nullspace audit (two representative cells) | `runs/r11_causal_alignment/rowspace_audit.json` | complete |
| Clean-room reproduction (detached worktree) | `runs/r11_causal_alignment/cleanroom/check.json` | complete; exact match |
| Focused IEEEtran manuscript | `paper/r11_focused/main.pdf` | compiled, 4 pages |
| Artifact-driven tables and figures | `paper/tables/r11_*.tex`, `paper/figures/r11_*.png` | complete |
| Grounding and integrity checks | `scripts/check_r11_grounded.py` | PASS |
| Full test suite | `pytest tests/ -q` | 212 passed, 1 skipped |

## In progress / scheduled

| Item | Artifact | Status |
| --- | --- | --- |
| Post-confirmatory replication (2 extra seeds per cell) | `runs/r11_causal_alignment/replication_report.json` | complete; cell pattern replicated |

## Not done, and why

- **Full-power 163-checkpoint replication.** Compute-bound; the two-seed
  replication is the feasible robustness check in this session.
- **Different operating system / CUDA stack reproduction.** The clean-room
  check is a detached worktree on the same pinned interpreter, not a
  container-level environment reproduction.
- **Human-expert blinded validation.** Requires external participants.
- **Rowspace audit of every seed.** Two representative cells were audited;
  the audit requires saved aligners and is not part of the confirmatory
  protocol.
- **Manuscript expansion to 10 pages.** The current focused draft is 4 pages;
  the page budget and section plan are in `docs/r11_manuscript_plan.md`.

## R12 follow-up (2026-12-07)

R12 adds the direct input-side counterfactual baseline, activation-
distribution audit, intervention-strength path, solver convergence and
parameter sensitivity analysis. It narrows the R11 claim: DAS is field-level
faithful but not derivative-level or distributionally faithful in Poisson and
Burgers. See `docs/r12_results.md` and `docs/r12_completion.md`.
