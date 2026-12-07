# R13.5.3.2d Poisson replication

| Init | Mode | Field (val) | PDE/val | Field (test) | PDE/test | u_xx/test |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | pde_norm | 0.0605 | 2.6013 | 0.0584 | 2.8116 | 0.0933 |
| 1 | pde_norm | 0.0606 | 2.6818 | 0.0584 | 2.8191 | 0.0933 |
| 2 | pde_norm | 0.0607 | 2.6860 | 0.0588 | 2.7474 | 0.0930 |
| 0 | pde_off | 0.0515 | 2.8484 | 0.0460 | 2.7874 | 0.1151 |
| 1 | pde_off | 0.0516 | 3.2510 | 0.0459 | 2.7645 | 0.1152 |
| 2 | pde_off | 0.0511 | 4.9418 | 0.0456 | 2.7788 | 0.1143 |
| 0 | standard_raw | 0.0514 | 2.9047 | 0.0462 | 2.7809 | 0.1128 |
| 1 | standard_raw | 0.0515 | 3.3424 | 0.0461 | 2.7566 | 0.1128 |
| 2 | standard_raw | 0.0510 | 4.9496 | 0.0459 | 2.7747 | 0.1119 |

## Paired test differences (standard - candidate)

| Init | Field delta | PDE delta | u_xx delta |
| --- | --- | --- | --- |
| 0 | -0.0122 | -0.0307 | 0.0195 |
| 1 | -0.0123 | -0.0625 | 0.0195 |
| 2 | -0.0129 | 0.0273 | 0.0190 |

| Statistic | Field delta | PDE delta | u_xx delta |
| --- | --- | --- | --- |
| median | -0.0123 | -0.0307 | 0.0195 |
| min | -0.0129 | -0.0625 | 0.0190 |
| max | -0.0122 | 0.0273 | 0.0195 |

Positive delta means candidate has lower error (standard minus candidate).
