# R12 fidelity results

Reports: 3. Metrics: 8.

## Direct-input counterfactual baseline

| Run | E_direct | E_DAS | E_agreement | Direct residual | DAS residual |
| --- | --- | --- | --- | --- | --- |
| parametric_allen_cahn_1d fourier seed 7 | 0.032 | 0.032 | 0.010 | 0.045 | 0.052 |
| parametric_burgers_1d fourier seed 7 | 0.063 | 0.048 | 0.047 | 0.244 | 0.889 |
| parametric_poisson_1d tanh seed 7 | 0.053 | 0.057 | 0.051 | 0.042 | 3.864 |

## Distribution audit

| Run | Mahalanobis natural | Mahalanobis DAS | NN natural | NN DAS | DAS classifier AUC |
| --- | --- | --- | --- | --- | --- |
| parametric_allen_cahn_1d fourier | 3.680 | 3.926 | 0.951 | 1.134 | 0.414 |
| parametric_burgers_1d fourier | 3.670 | 4.206 | 1.010 | 1.373 | 0.407 |
| parametric_poisson_1d tanh | 2.841 | 6.555 | 1.797 | 2.913 | 0.445 |

## Intervention path

| Run | alpha | Field error | Residual | Activation distance from target |
| --- | --- | --- | --- | --- |
| parametric_allen_cahn_1d fourier | 0.00 | 0.032 | 0.029 | 0.000 |
| parametric_allen_cahn_1d fourier | 0.25 | 0.032 | 0.034 | 0.022 |
| parametric_allen_cahn_1d fourier | 0.50 | 0.032 | 0.040 | 0.044 |
| parametric_allen_cahn_1d fourier | 0.75 | 0.031 | 0.046 | 0.066 |
| parametric_allen_cahn_1d fourier | 1.00 | 0.032 | 0.052 | 0.088 |
| parametric_burgers_1d fourier | 0.00 | 0.060 | 0.780 | 0.000 |
| parametric_burgers_1d fourier | 0.25 | 0.057 | 0.405 | 0.028 |
| parametric_burgers_1d fourier | 0.50 | 0.052 | 0.618 | 0.057 |
| parametric_burgers_1d fourier | 0.75 | 0.049 | 1.141 | 0.085 |
| parametric_burgers_1d fourier | 1.00 | 0.048 | 0.889 | 0.113 |
| parametric_poisson_1d tanh | 0.00 | 0.049 | 0.080 | 0.000 |
| parametric_poisson_1d tanh | 0.25 | 0.043 | 0.591 | 0.065 |
| parametric_poisson_1d tanh | 0.50 | 0.045 | 0.990 | 0.130 |
| parametric_poisson_1d tanh | 0.75 | 0.049 | 1.465 | 0.196 |
| parametric_poisson_1d tanh | 1.00 | 0.057 | 3.864 | 0.261 |

All numbers are generated from `runs/r12_fidelity/`; do not hand-edit.