#!/usr/bin/env bash
# R12 fidelity block: direct-input baseline, distribution audit, path sweep.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
for cell in "poisson tanh" "burgers fourier"; do
  set -- $cell
  pde="$1"; arch="$2"
  "$PY" -m experiments.r12_input_counterfactuals --pde "$pde" --arch "$arch" --seed 7
  "$PY" -m experiments.r12_distribution_audit --pde "$pde" --arch "$arch" --seed 7
  "$PY" -m experiments.r12_intervention_path --pde "$pde" --arch "$arch" --seed 7
done
