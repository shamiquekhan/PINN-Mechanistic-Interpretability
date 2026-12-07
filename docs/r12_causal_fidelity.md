# R12 causal-fidelity definitions

## Direct input-side counterfactual

For a target query with coordinates \(z_t=(x,t)\) and target parameter \(p_t\),
and a source parameter \(p_s\), the parameter-conditioned PINN defines

\[
u_{\mathrm{direct}} = f_\theta(z_t,p_s).
\]

This is the model's natural parameter-dependent computation. It is not a
hidden-state intervention.

## DAS interchange

With alignment \(Q\), selector \(D_k\), and source activation \(h_s\),

\[
h_{\mathrm{int}} = Q^\top[(I-D_k)Qh_t + D_kQh_s],
\qquad
u_{\mathrm{DAS}} = f_\theta^{\mathrm{down}}(h_{\mathrm{int}}).
\]

## Three separate errors

\[
E_{\mathrm{direct}} =
\frac{\lVert u_{\mathrm{direct}}-u_{\mathrm{ref}}\rVert}
{\mathrm{RMS}(u_{\mathrm{ref}})},
\]

\[
E_{\mathrm{DAS}} =
\frac{\lVert u_{\mathrm{DAS}}-u_{\mathrm{ref}}\rVert}
{\mathrm{RMS}(u_{\mathrm{ref}})},
\]

\[
E_{\mathrm{agreement}} =
\frac{\lVert u_{\mathrm{DAS}}-u_{\mathrm{direct}}\rVert}
{\mathrm{RMS}(u_{\mathrm{direct}})}.
\]

The first asks whether the PINN can represent the physical counterfactual at
all. The second asks whether the hidden-state intervention recovers it. The
third asks whether the intervention reproduces the model's natural
parameter-dependent computation. They must not be combined into one score.

## Controls

| Control | Expected behaviour |
| --- | --- |
| Natural target forward pass | reproduces the target field |
| Direct source-parameter forward pass | the natural counterfactual |
| Full donor activation replacement | exactly reproduces the direct output when coordinates match |
| DAS interchange | the candidate causal subspace |
| Random orthogonal interchange | chance alignment |
| Shuffled donor parameter | should not reproduce the true source counterfactual |
| No-swap | should exactly reproduce the target |

The full-donor replacement is an implementation sanity check and an upper
bound, not evidence of a discovered abstraction.

## Physics

The counterfactual residual uses the source parameter:

- Poisson: \(\mathcal F_{\nu_s}[u]=u_{xx}+a_s\pi^2\sin(\pi x)\).
- Burgers: \(\mathcal F_{\nu_s}[u]=u_t+uu_x-\nu_su_{xx}\).
- Allen-Cahn: \(\mathcal F_{\epsilon_s}[u]=u_t-\epsilon_s^2u_{xx}-u+u^3\).

Boundary and initial-condition errors are reported separately where the
counterfactual changes them.
