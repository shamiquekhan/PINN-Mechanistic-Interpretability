#!/usr/bin/env bash
# R11 post-confirmatory Allen-Cahn extension.
# The tanh arm does not fit the family well in the pilot; the Fourier arm is
# the registered exploratory substrate for this third PDE family.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
LOG_DIR="runs/r11_causal_alignment/logs"
mkdir -p "$LOG_DIR"
for seed in 7 42 123; do
  report="runs/r11_causal_alignment/pinn/allen_cahn_fourier_seed${seed}/report.json"
  if [ -f "$report" ]; then
    echo "=== skip existing $report ==="
    continue
  fi
  "$PY" -m experiments.r11_das_pinn \
    --pde allen_cahn --arch fourier --seed "$seed" \
    --pinn-steps 4000 --das-steps 3000 --das-inits 3 \
    > "$LOG_DIR/allen_cahn_fourier_seed${seed}.log" 2>&1
done
