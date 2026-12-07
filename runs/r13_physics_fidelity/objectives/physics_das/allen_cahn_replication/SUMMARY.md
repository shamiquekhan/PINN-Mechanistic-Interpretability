# R13.5.3.2c Allen-Cahn replication

| Init | Mode | Field (val) | PDE/val | Field (test) | PDE/test | u_xx/test |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | pde_norm | 0.0342 | 0.1219 | 0.0379 | 0.1033 | 0.0600 |
| 1 | pde_norm | 0.0340 | 0.1700 | 0.0376 | 0.1107 | 0.0590 |
| 2 | pde_norm | 0.0343 | 0.7022 | 0.0378 | 0.1194 | 0.0586 |
| 0 | pde_off | 0.0342 | 0.1192 | 0.0378 | 0.1027 | 0.0602 |
| 1 | pde_off | 0.0339 | 0.1571 | 0.0375 | 0.1101 | 0.0591 |
| 2 | pde_off | 0.0343 | 0.3849 | 0.0378 | 0.1183 | 0.0588 |
| 0 | standard_raw | 0.0342 | 0.1193 | 0.0378 | 0.1027 | 0.0602 |
| 1 | standard_raw | 0.0339 | 0.1577 | 0.0375 | 0.1101 | 0.0591 |
| 2 | standard_raw | 0.0343 | 0.3941 | 0.0378 | 0.1183 | 0.0588 |

## Paired test differences (standard - candidate)

| Init | Field delta | PDE delta | u_xx delta |
| --- | --- | --- | --- |
| 0 | -0.0000 | -0.0006 | 0.0001 |
| 1 | -0.0000 | -0.0006 | 0.0001 |
| 2 | -0.0000 | -0.0011 | 0.0001 |

| Statistic | Field delta | PDE delta | u_xx delta |
| --- | --- | --- | --- |
| median | -0.0000 | -0.0006 | 0.0001 |
| min | -0.0000 | -0.0011 | 0.0001 |
| max | -0.0000 | -0.0006 | 0.0001 |

Positive delta means candidate has lower error (standard minus candidate).
