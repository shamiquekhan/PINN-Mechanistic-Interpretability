# R11 data card

## Substrates

| Family | Equation | Parameter | Range | Reference |
|---|---|---|---|---|
| Poisson | \(-u_{xx}=a\pi^2\sin(\pi x)\), \(u(\pm1)=0\) | forcing amplitude \(a\) | 0.5 to 1.5 | analytic \(u=a\sin(\pi x)\) |
| Burgers | \(u_t+uu_x=\nu u_{xx}\), \(u(0,x)=-\sin(\pi x)\), \(u(t,\pm1)=0\) | viscosity \(\nu\) | 0.01 to 0.05 | Chebyshev collocation, IMEX Crank–Nicolson, 128 points, dt 1e-3, 201 snapshots |
| Allen-Cahn (post-confirmatory) | \(u_t=\epsilon^2u_{xx}+u-u^3\), \(u(0,x)=\sin(\pi x)\), \(u(t,\pm1)=0\) | \(\epsilon\) | 0.03 to 0.08 | Chebyshev collocation, IMEX Crank–Nicolson, 96 points, dt 1e-3, 201 snapshots |

Both families are trained with the parameter normalised to \([-1,1]\) and
appended as the last model input. The reference uses physical parameter
values; the model input uses the normalised value.

## Split values

Seventeen physical parameter values span each range. Train/validation/test
are disjoint and interleaved:

- Poisson: train 0.5000–1.2500 (9 values), validation 0.6875, 0.9375,
  1.3750, 1.5000 (4), test 0.8125, 1.0625, 1.3125, 1.4375 (4).
- Burgers: the same proportions over 0.01–0.05.

The test set is not used for model selection, layer selection, subspace
dimension, initialisation or early stopping.

## Counterfactual construction

- Base and source share coordinates; only the physical parameter changes.
- Each pair gets its own coordinate draw; coordinates are not repeated
  across the training pairs.
- The target is the independent reference field under the source parameter.
- The counterfactual operator uses the source parameter.
- Test pairs are all ordered pairs of the four held-out parameter values
  (12 pairs), with eight coordinates each.

## Models

- Width 64, three hidden layers, Xavier initialisation, Adam.
- `tanh` arm: standard MLP on `[coordinates, normalised parameter]`.
- `fourier` arm: coordinate-only Fourier embedding (16 frequencies, scale
  0.25), with the parameter concatenated after the embedding.
- Training: 4000 steps (Poisson) or 5000 steps (Burgers), batch 256,
  learning rate 1e-3, cosine schedule, PDE residual + boundary/IC loss.

## Artifacts

- `runs/r11_causal_alignment/pinn/<pde>_<arch>_seed<seed>/checkpoint.pt`
- `runs/r11_causal_alignment/pinn/<pde>_<arch>_seed<seed>/metrics.json`
- `runs/r11_causal_alignment/pinn/<pde>_<arch>_seed<seed>/report.json`
- `runs/r11_causal_alignment/aggregate.json`
- `runs/r11_causal_alignment/cell_table.json`
- `runs/r11_causal_alignment/RESULTS.md`
- `runs/r11_causal_alignment/synthetic_gate.json`

## Known limitations

- The Poisson family is linear in the parameter; it is a clean baseline, not
  a test of a nonlinear physical mechanism.
- The Burgers PINN family is harder to fit; report its validation error
  alongside every causal result. A causal advantage on a poorly fit family
  is not evidence of a well-learned mechanism.
- The Burgers reference is one-dimensional in parameter space; a linear
  subspace may suffice for viscosity even if the full mechanism is not
  linearly organised.
- Only one layer and \(k=1\) are confirmatory; layer and \(k\) sweeps are
  exploratory. Allen-Cahn is post-confirmatory.
- The result is specific to the tested architectures, parameter ranges and
  intervention family.
