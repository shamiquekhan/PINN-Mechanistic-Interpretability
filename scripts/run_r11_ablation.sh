#!/usr/bin/env bash
# R11 exploratory ablations: subspace dimension k and alignment layer.
# These are explicitly exploratory in docs/r11_preregistration.md.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
LOG_DIR="runs/r11_causal_alignment/logs"
mkdir -p "$LOG_DIR"

for k in 1 2 4 8; do
  "$PY" -m experiments.r11_das_pinn \
    --pde poisson --arch tanh --seed 7 --pinn-steps 4000 \
    --das-steps 2000 --das-inits 2 --k "$k" \
    > "$LOG_DIR/ablation_poisson_tanh_k${k}.log" 2>&1
done

for layer in 0 1 2; do
  "$PY" -m experiments.r11_das_pinn \
    --pde poisson --arch tanh --seed 7 --pinn-steps 4000 \
    --das-steps 2000 --das-inits 2 --layer "$layer" \
    > "$LOG_DIR/ablation_poisson_tanh_layer${layer}.log" 2>&1
done
