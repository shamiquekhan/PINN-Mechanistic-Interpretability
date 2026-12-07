# R11 causal-alignment results

Reports: 12. Aggregate: `runs/r11_causal_alignment/aggregate.json`.

## Per-cell primary endpoint

| Cell | Seeds | DAS | PCA | SAE | Probe | Random | DAS-random | p (Holm) | Verdicts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burgers_fourier | 3 | 0.065 | 0.087 | 0.113 | 0.098 | 0.083 | 0.018 | 0.001 | R11a=1, R11b=2 |
| burgers_tanh | 3 | 0.131 | 0.156 | 0.231 | 0.172 | 0.154 | 0.023 | 0.001 | R11b=3 |
| poisson_fourier | 3 | 0.104 | 0.299 | 0.332 | 0.229 | 0.304 | 0.201 | 0.001 | R11a=3 |
| poisson_tanh | 3 | 0.065 | 0.319 | 0.526 | 0.239 | 0.333 | 0.268 | 0.001 | R11a=3 |

## Physics consistency

| Cell | DAS residual | PCA | SAE | Random |
| --- | --- | --- | --- | --- |
| burgers_fourier | 1.057 | 1.770 | 2.249 | 0.913 |
| burgers_tanh | 0.512 | 0.494 | 2.154 | 0.925 |
| poisson_fourier | 4.339 | 37.871 | 7.772 | 6.298 |
| poisson_tanh | 5.095 | 7.776 | 6.906 | 6.682 |

## Pooled comparisons

| Comparison | Mean advantage | 95% CI | p (raw) | p (Holm) | Seeds positive |
| --- | --- | --- | --- | --- | --- |
| das_vs_random | 0.127 | [0.103, 0.153] | 0.000 | 0.001 | 1.00 |
| das_vs_pca | 0.124 | [0.101, 0.148] | 0.000 | 0.001 | 1.00 |
| das_vs_sae | 0.209 | [0.165, 0.259] | 0.000 | 0.001 | 1.00 |
| das_vs_probe | 0.093 | [0.077, 0.111] | 0.000 | 0.001 | 1.00 |

Overall verdict: **R11b** (no causal-subspace advantage detected).

Per-run verdicts: {"R11a": 7, "R11b": 5}

## Scope

These results apply to the tested PDE families, parameter ranges, architectures, layer and subspace dimension. A null cell is evidence about the tested abstraction, not proof that no physical representation exists.
