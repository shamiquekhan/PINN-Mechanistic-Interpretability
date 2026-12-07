#!/usr/bin/env bash
# Post-confirmatory replication: two new PINN seeds per cell, tagged _repl.
# The confirmatory artifacts are not overwritten.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
LOG_DIR="runs/r11_causal_alignment/logs"
mkdir -p "$LOG_DIR"
for seed in 11 22; do
  for cell in "poisson tanh 4000" "poisson fourier 4000" "burgers tanh 5000" "burgers fourier 4000"; do
    set -- $cell
    pde="$1"; arch="$2"; steps="$3"
    report="runs/r11_causal_alignment/pinn/${pde}_${arch}_seed${seed}_repl/report.json"
    if [ -f "$report" ]; then
      echo "=== skip $report ==="
      continue
    fi
    "$PY" -m experiments.r11_das_pinn \
      --pde "$pde" --arch "$arch" --seed "$seed" \
      --pinn-steps "$steps" --das-steps 3000 --das-inits 3 --tag repl \
      > "$LOG_DIR/${pde}_${arch}_seed${seed}_repl.log" 2>&1
  done
done
