# R13.5.1 derivative-DAS summary

| Cell | lambda | inits | Method | Field | Agreement | u_x | u_t | u_xx | PDE residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parametric_allen_cahn_1d_fourier | 1.0 | 3 | Standard | 0.0317 | 0.0098 | 0.0249 | 0.1107 | 0.0465 | 0.0540 |
| parametric_allen_cahn_1d_fourier | 1.0 | 3 | Derivative (median) | 0.0321 | 0.0070 | 0.0183 | 0.0502 | 0.0386 | 0.1361 |
| parametric_burgers_1d_fourier | 1.0 | 3 | Standard | 0.0481 | 0.0468 | 0.1082 | 0.1537 | 0.1953 | 0.7364 |
| parametric_burgers_1d_fourier | 1.0 | 3 | Derivative (median) | 0.0594 | 0.0294 | 0.0752 | 0.0803 | 0.1419 | 1.1571 |
| parametric_poisson_1d_tanh | 0.1 | 1 | Standard | 0.0567 | 0.0508 | 0.0653 | nan | 0.1114 | 4.5644 |
| parametric_poisson_1d_tanh | 0.1 | 1 | Derivative (median) | 0.0603 | 0.0559 | 0.0642 | nan | 0.1132 | 11.1047 |
| parametric_poisson_1d_tanh | 1.0 | 3 | Standard | 0.0567 | 0.0508 | 0.0653 | nan | 0.1114 | 4.5644 |
| parametric_poisson_1d_tanh | 1.0 | 3 | Derivative (median) | 0.0679 | 0.0551 | 0.0641 | nan | 0.1025 | 2.3215 |
| parametric_poisson_1d_tanh | 10.0 | 1 | Standard | 0.0567 | 0.0508 | 0.0653 | nan | 0.1114 | 4.5644 |
| parametric_poisson_1d_tanh | 10.0 | 1 | Derivative (median) | 0.0753 | 0.0569 | 0.0655 | nan | 0.0969 | 2.0036 |
