# R13.5.3.2b Burgers replication

| Init | Mode | Field (val) | PDE/val | Field (test) | PDE/test | u_xx/test |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | pde_norm | 0.0569 | 0.4799 | 0.0593 | 0.3351 | 0.2280 |
| 1 | pde_norm | 0.0571 | 0.4645 | 0.0591 | 0.3329 | 0.2286 |
| 2 | pde_norm | 0.0573 | 0.4607 | 0.0597 | 0.3420 | 0.2295 |
| 0 | pde_off | 0.0587 | 0.5147 | 0.0613 | 0.4394 | 0.2492 |
| 1 | pde_off | 0.0588 | 0.5071 | 0.0613 | 0.4358 | 0.2495 |
| 2 | pde_off | 0.0592 | 0.5049 | 0.0619 | 0.4465 | 0.2516 |
| 0 | standard_raw | 0.0586 | 0.5141 | 0.0612 | 0.4362 | 0.2484 |
| 1 | standard_raw | 0.0587 | 0.5070 | 0.0611 | 0.4329 | 0.2489 |
| 2 | standard_raw | 0.0591 | 0.5039 | 0.0618 | 0.4435 | 0.2504 |

## Paired test differences (standard - candidate)

| Init | Field delta | PDE delta | u_xx delta |
| --- | --- | --- | --- |
| 0 | 0.0018 | 0.1011 | 0.0205 |
| 1 | 0.0020 | 0.1000 | 0.0202 |
| 2 | 0.0021 | 0.1015 | 0.0209 |

| Statistic | Field delta | PDE delta | u_xx delta |
| --- | --- | --- | --- |
| median | 0.0020 | 0.1011 | 0.0205 |
| min | 0.0018 | 0.1000 | 0.0202 |
| max | 0.0021 | 0.1015 | 0.0209 |

Positive delta means candidate has lower error (standard minus candidate).
