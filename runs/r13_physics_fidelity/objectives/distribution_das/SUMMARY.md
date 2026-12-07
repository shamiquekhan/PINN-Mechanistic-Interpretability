# R13.5.2 distribution-DAS summary

| Cell | Mode | lambda | inits | Field | Agreement | u_xx | PDE residual | Mahalanobis | Cond. source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parametric_allen_cahn_1d_fourier | cl | 0.05 | 1 | 0.0319 | 0.0085 | 0.7303 | 1.3615 | 3.6806 | 0.1315 |
| parametric_allen_cahn_1d_fourier | mmd | 0.1 | 1 | 0.0319 | 0.0085 | 0.7302 | 1.3700 | 3.6806 | 0.1315 |
| parametric_allen_cahn_1d_fourier | mmd | 0.5 | 2 | 0.0319 | 0.0086 | 0.7300 | 1.4409 | 3.6806 | 0.1315 |
| parametric_burgers_1d_fourier | cl | 0.05 | 1 | 0.0685 | 0.0508 | 0.7454 | 0.8325 | 3.6698 | 0.1881 |
| parametric_burgers_1d_fourier | mmd | 0.1 | 1 | 0.0685 | 0.0509 | 0.7453 | 0.8319 | 3.6698 | 0.1880 |
| parametric_burgers_1d_fourier | mmd | 0.5 | 2 | 0.0687 | 0.0510 | 0.7444 | 0.8296 | 3.6697 | 0.1879 |
| parametric_poisson_1d_tanh | cl | 0.05 | 1 | 0.0620 | 0.0497 | 0.0998 | 12.3176 | 5.9310 | 0.1748 |
| parametric_poisson_1d_tanh | cl | 0.1 | 1 | 0.2025 | 0.1993 | 0.3666 | 24.5423 | 4.2881 | 0.2903 |
| parametric_poisson_1d_tanh | cl | 0.5 | 1 | 0.3138 | 0.3413 | 0.6077 | 8.9928 | 2.8408 | 0.3382 |
| parametric_poisson_1d_tanh | mmd | 0.1 | 1 | 0.0638 | 0.0502 | 0.0970 | 3.0253 | 5.6166 | 0.1606 |
| parametric_poisson_1d_tanh | mmd | 0.5 | 2 | 0.0676 | 0.0505 | 0.0947 | 1.7114 | 4.7911 | 0.1302 |
| parametric_poisson_1d_tanh | mmd | 1.0 | 1 | 0.0726 | 0.0535 | 0.0963 | 1.6010 | 4.2425 | 0.1136 |

## Standard reference

| Cell | Field | Agreement | u_xx | PDE residual | Mahalanobis | Cond. source |
| --- | --- | --- | --- | --- | --- | --- |
| parametric_allen_cahn_1d_fourier | 0.0317 | 0.0098 | 0.0705 | 0.0522 | 3.9264 | 0.0976 |
| parametric_burgers_1d_fourier | 0.0481 | 0.0468 | 0.2314 | 0.8894 | 4.2057 | 0.1562 |
| parametric_poisson_1d_tanh | 0.0567 | 0.0508 | 0.1104 | 3.8636 | 6.5553 | 0.2155 |
