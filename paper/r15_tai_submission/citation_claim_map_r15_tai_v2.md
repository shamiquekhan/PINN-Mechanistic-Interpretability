# R15 TAI citation claim map (v2, 32 references)

This map accompanies `citation_audit_r15_tai_v2.csv`. The frozen
`publication/citation_audit.csv` remains the historical 31-entry audit and is
not modified.

| Claim in the manuscript | Supporting keys |
| --- | --- |
| PINNs embed a PDE residual in the training objective | `raissi2019`, `karniadakis2021`, `cuomo2022` |
| PINN training is sensitive to loss balancing, gradient flow and spectral bias | `wang2021gradient`, `krishnapriyan2021`, `wang2022ntk`, `rahaman2019` |
| Collocation coverage matters; adaptive sampling addresses it | `gao2023failure`, `daw2023r3` |
| Adaptive/causal weighting changes the optimization balance | `mcclenny2023`, `wang2024causality` |
| PINNacle is a cross-PDE benchmark | `hao2024pinnacle` |
| Causal abstraction and interchange interventions test causal use | `geiger2021`, `geiger2022`, `geiger2025causal` |
| DAS learns a distributed subspace by gradient descent | `geiger2022`, `geiger2024das` |
| Activation-patching metric/corruption choices change interpretations | `zhang2024activationpatching` |
| Subspace patching can create an interpretability illusion unless validated causally | `makelov2023subspace` |
| SAEs extract interpretable language-model features; superposition motivates them | `bricken2023`, `templeton2024`, `cunningham2024sae`, `elhage2022` |
| PhysSAE applies SAEs to PINN activations | `physsae2026` (arXiv v3) |
| SAE features need not be canonical units of analysis | `leask2025canonical` |
| Loss weighting is a general multi-task problem, not a PINN-specific result | `kendall2018` |
| Distribution-regularized objectives are exploratory because historical MMD used a detached source | `gretton2012` |
| Bootstrap intervals and Chebyshev references | `efron1979`, `trefethen2000` |
| Implementation and architecture references | `paszke2019`, `tancik2020` |
| Causal tracing and factual association baselines | `meng2022`, `wu2023boundlessdas` |

## Metadata corrections in v2

- `cunningham2024sae`: official ICLR 2024 authors are Huben, Cunningham, Smith,
  Ewart and Sharkey; the earlier preprint author order is not mixed with the
  conference record.
- `makelov2023subspace`: added as a separately verified NeurIPS 2023 workshop
  reference (arXiv:2311.17030).
- `physsae2026`: identified as arXiv:2609.07061v3.
- `kendall2018`: positioned as general multi-task loss-weighting literature,
  not direct PINN evidence.
