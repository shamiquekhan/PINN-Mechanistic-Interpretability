# R13.1 derivative-fidelity definitions and gates

## Construction

All coordinate-dependent branches must share one differentiable coordinate
tensor. For matched-coordinate counterfactuals:

```text
z_base = pde.make_input(coords, p_base)      # coords requires_grad
z_src  = pde.make_input(coords, p_src)       # same coords tensor
h_t    = forward_to_layer(z_base)
h_s    = forward_to_layer(z_src)             # NOT detached
h_int  = Q^T[(I-P_k)Qh_t + P_kQh_s]          # gradients flow through both
u_int  = forward_from_layer(h_int)
```

The frozen R11 `DASAligner.mix` detaches the source branch by default. That is
correct for alignment *training* (donor gradients are not optimized) but it
is not automatically correct for derivative *evaluation*. R13 adds a
`detach_source` flag: `False` for derivative-fidelity evaluation, `True` for
the original training path.

## Mandatory tests

| Test | Expected |
|---|---|
| No-swap vs natural target | values and all derivatives agree |
| Full donor vs direct source forward | values and all derivatives agree |
| Synthetic analytic function | autograd matches known derivatives |
| Autograd vs finite differences | convergence under step refinement |
| Repeated evaluation | numerically stable |

## Residual decomposition

For Burgers:

\[
r = u_t + uu_x - \nu u_{xx}
\]

report \(u_t\), \(uu_x\), \(-\nu u_{xx}\), and the total separately. For
Poisson report \(u_{xx}\) and the forcing term. For Allen-Cahn report \(u_t\),
\(-\epsilon^2u_{xx}\), \(-u+u^3\), and the total.

## Decision gate

**PASS:** full-donor and no-swap derivative equivalence, synthetic derivative
correctness, and finite-difference convergence all hold.

**FAIL:** any unexplained derivative mismatch. In that case R12's physical
fidelity conclusion is provisional and no new loss function is implemented
until the graph/hook/residual path is fixed.

## Metrics

For each pair:

\[
E_u=\frac{\lVert u_{DAS}-u_{direct}\rVert}{\lVert u_{direct}\rVert},\quad
E_x=\frac{\lVert u_{x,DAS}-u_{x,direct}\rVert}{\lVert u_{x,direct}\rVert},\quad
E_{xx}=\frac{\lVert u_{xx,DAS}-u_{xx,direct}\rVert}{\lVert u_{xx,direct}\rVert}.
\]

Also report pointwise correlation, mean/max absolute difference, and the
residual-component relative differences.
