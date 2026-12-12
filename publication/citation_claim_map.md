# R15 claim-to-citation map

**Manuscript:** `paper/r15_tai_submission/`  
**Audit file:** [`citation_audit.csv`](citation_audit.csv)  
**Verified:** 2026-12-12 against publisher, proceedings, JMLR or arXiv records.

| Section | Claim supported | Citations |
| --- | --- | --- |
| Introduction | PINNs solve forward and inverse problems by embedding a governing PDE in the training objective. | `raissi2019`, `karniadakis2021` |
| Introduction | PINN training is sensitive to loss balancing and gradient pathologies; spectral bias is a general neural-network property. | `krishnapriyan2021`, `wang2021gradient`, `rahaman2019` |
| Introduction | Interchange interventions provide a direct causal test. | `geiger2022` |
| Introduction | DAS learns a distributed subspace by gradient descent. | `geiger2024das` |
| Introduction | SAEs have recently been applied to PINN interpretability. | `physsae2026` |
| Related work: PINNs | PINNs minimize data/boundary losses plus a PDE residual; the field has a broad review. | `raissi2019`, `karniadakis2021`, `cuomo2022` |
| Related work: PINNs | Gradient-flow pathologies affect PINN training. | `wang2021gradient` |
| Related work: PINNs | Other configuration-dependent failure modes affect PINN training. | `krishnapriyan2021`, `wang2022ntk` |
| Related work: PINNs | Spectral bias is a general property of neural-network training. | `rahaman2019` |
| Related work: PINNs | Fixed or poorly allocated collocation points can fail to cover important solution regions. | `gao2023failure`, `daw2023r3` |
| Related work: PINNs | Adaptive weighting and causality-aware training alter the loss balance. | `mcclenny2023`, `wang2024causality` |
| Related work: PINNs | PINNacle benchmarks PINNs across PDEs and architectures. | `hao2024pinnacle` |
| Related work: causal abstraction | Causal abstraction and interchange interventions test causal use of high-level variables. | `geiger2021`, `geiger2022` |
| Related work: causal abstraction | Causal abstraction has a broader theoretical foundation. | `geiger2025causal` |
| Related work: causal abstraction | Boundless DAS scales causal mechanism identification to larger models. | `wu2023boundlessdas`, `meng2022` |
| Related work: causal abstraction | DAS learns an orthogonal basis and interchanges a candidate subspace. | `geiger2022`, `geiger2024das` |
| Related work: causal abstraction | Activation-patching metrics and corruption methods affect conclusions. | `zhang2024activationpatching` |
| Related work: SAEs | SAEs extract interpretable features in language models. | `bricken2023`, `templeton2024`, `cunningham2024sae` |
| Related work: SAEs | Superposition motivates sparse dictionary learning. | `elhage2022` |
| Related work: SAEs | PhysSAE applies SAEs to PINN activations and physical fields. | `physsae2026` |
| Related work: SAEs | SAE features are not canonical units of analysis. | `leask2025canonical` |
| Related work: multi-objective | Loss weighting and gradient balancing affect PINN training. | `kendall2018`, `wang2021gradient`, `mcclenny2023`, `wang2024causality` |
| Related work: multi-objective | Activation-patching metrics and corruption choices affect interpretability conclusions; the distributional question is measured separately in R15. | `zhang2024activationpatching` |
| Related work: multi-objective | MMD is the distributional two-sample method used in the historical runs. | `gretton2012` |
| Problem formulation | The orthogonal basis and interchange are the DAS construction. | `geiger2024das` |
| Methodology | Burgers and Allen-Cahn use Fourier input features motivated by spectral bias. | `rahaman2019`, `tancik2020` |
| Methodology | Models and interventions are implemented in PyTorch. | `paszke2019` |
| Methodology | The reported intervals are bootstrap confidence intervals. | `efron1979` |
| Distributional fidelity | The historical distribution objective uses MMD. | `gretton2012` |
| Validation | The reference solver uses a Chebyshev differentiation matrix. | `trefethen2000` |
| Limitations | Broader PINN benchmarks cover more PDE families and architectures. | `hao2024pinnacle` |

## Verification rules applied

- Every entry was checked against a publisher DOI, official proceedings page, JMLR page or arXiv record.
- The four incorrect original keys were replaced: `makelov2023` → `zhang2024activationpatching`, `wu2024` → `wu2023boundlessdas`, `cunningham2023` → `cunningham2024sae`, `anthropic2023` → `bricken2023`.
- The PhysSAE title was checked against arXiv: it is *PhysSAE: Mechanistic Interpretability of PINNs with Sparse Autoencoders*.
- The Huben/Cunningham ICLR 2024 author list was checked against arXiv and the ICLR proceedings: Cunningham, Ewart, Riggs, Huben, Sharkey. The suggested “Smith, Logan” author was not used because it does not match the verified record.
- The Chebyshev solver citation was corrected from Weideman–Reddy to Trefethen after line-by-line comparison with the `cheb.m` algorithm in *Spectral Methods in MATLAB*.
- Gao et al. (2023) and Daw et al. (2023) were added to support the collocation-coverage claim; “collocation starvation” was removed because it is not an established term in those sources.
- The Kendall 2018 entry is retained only for general loss weighting; PINN-specific optimization claims cite Wang et al. (2021, 2022), McClenny and Braga-Neto (2023), and Wang, Sankaran and Perdikaris (2024).
- No citation was added to the abstract, impact statement or conclusion.
- No numerical result, table, figure, evidence file, seed, cohort, endpoint or margin was changed.
