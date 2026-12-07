# R12 deviations log

Registered extension. R11 remains frozen at `fe0ce84`.

| Date | Deviation | Reason | Affected artifacts |
| --- | --- | --- | --- |
| 2026-12-07 | R12 uses the tagged R11 `audit` aligners rather than retraining DAS in the fidelity script | the aligners are the actual R11 objects under test; retraining would introduce a second source of variation | `runs/r12_fidelity/reports/*` |
| 2026-12-07 | First fidelity block limited to Poisson tanh seed 7 and Burgers Fourier seed 7 | bounded engineering gate before the full matrix | `runs/r12_fidelity/*` |
| 2026-12-07 | Direct-input comparison uses identical coordinates for target and source | isolates the parameter change, as required by the R11 causal model | all R12 reports |
| 2026-12-07 | Distribution audit uses training-split activations only for covariance/nearest-neighbour references | prevents test-set leakage | `runs/r12_fidelity/metrics/*` |
| 2026-12-07 | Added Allen-Cahn Fourier seed 7 to the fidelity block | the review asks for all three PDE families; the R11 Allen-Cahn null needed a fidelity check | `runs/r12_fidelity/*allen_cahn*` |

Future deviations must be appended before the affected verdict is read.
