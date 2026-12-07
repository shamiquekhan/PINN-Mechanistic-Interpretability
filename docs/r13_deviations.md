# R13 deviations log

R12 frozen at `83e54e5` (tag `r12-fidelity-completed-83e54e5`).

| Date | Deviation | Reason | Affected artifacts |
|---|---|---|---|
| 2026-12-07 | R13.1 uses frozen R11 checkpoints and tagged `audit` aligners | isolate derivative-path correctness from retraining variance | `runs/r13_physics_fidelity/autograd/` |
| 2026-12-07 | Added `detach_source=False` option to DAS evaluation | source and target must share differentiable coordinates for correct derivatives | `causal_alignment/das.py` |
| 2026-12-07 | R13 first block is pilot-scale (one seed per family) | gate before new objectives | `runs/r13_physics_fidelity/*` |

No new alignment objective is trained until the R13.1 gate passes.
