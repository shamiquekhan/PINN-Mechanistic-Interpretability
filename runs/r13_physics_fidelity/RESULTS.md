# R13 physics-fidelity audit results

## R13.1 autograd gate

| Run | Full-donor deriv max | No-swap deriv max | Synthetic max | FD pass | Gate |
| --- | --- | --- | --- | --- | --- |
| allen_cahn_fourier | 0.000 | 0.000 | 0.000 | True | True |
| burgers_fourier | 0.000 | 0.000 | 0.000 | True | True |
| poisson_tanh | 0.000 | 0.000 | 0.000 | True | True |

## R13.3 derivative fidelity (coupled source vs direct)

| Run | Field | u_x | u_t | u_xx |
| --- | --- | --- | --- | --- |
| allen_cahn_fourier | 0.013 | 0.033 | 0.127 | 0.060 |
| burgers_fourier | 0.073 | 0.166 | 0.220 | 0.241 |
| poisson_tanh | 0.070 | 0.092 | -- | 0.122 |

## Residual (per-example normalized L2 mean)

| Run | Direct | DAS coupled | DAS detached |
| --- | --- | --- | --- |
| allen_cahn_fourier | 0.045 | 0.054 | 0.052 |
| burgers_fourier | 0.244 | 0.736 | 0.889 |
| poisson_tanh | 0.042 | 4.564 | 3.864 |

## R13.2 calibrated distribution

| Run | Natural-natural Mahalanobis | DAS Mahalanobis | Excess | Natural-natural NN | DAS NN | Cond. source | Cond. target |
| --- | --- | --- | --- | --- | --- | --- | --- |
| allen_cahn_fourier | 3.389 | 3.927 | 0.538 | 0.750 | 1.238 | 0.098 | 0.088 |
| burgers_fourier | 3.410 | 4.214 | 0.804 | 0.778 | 1.452 | 0.156 | 0.113 |
| poisson_tanh | 2.122 | 6.513 | 4.391 | 0.108 | 2.889 | 0.216 | 0.261 |

All values are generated from `runs/r13_physics_fidelity/`; do not hand-edit.