#!/usr/bin/env bash
# R11 confirmatory campaign driver.
#
# Runs the preregistered parameter-conditioned PINN + DAS matrix:
#   PDEs: Poisson (forcing amplitude), Burgers (viscosity)
#   architectures: tanh, coordinate-only Fourier
#   seeds: 7, 42, 123
#
# Each run writes runs/r11_causal_alignment/pinn/<pde>_<arch>_seed<seed>/.
# The script is restartable: a run with an existing checkpoint reuses the
# PINN and only retrains the alignments.  Logs are appended, never
# overwritten.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
LOG_DIR="runs/r11_causal_alignment/logs"
mkdir -p "$LOG_DIR"

run_cell () {
  local pde="$1" arch="$2" seed="$3" steps="$4"
  local report="runs/r11_causal_alignment/pinn/${pde}_${arch}_seed${seed}/report.json"
  if [ -f "$report" ]; then
    echo "=== skip existing $report ===" | tee -a "$LOG_DIR/${pde}_${arch}_seed${seed}.log"
    return 0
  fi
  local log="$LOG_DIR/${pde}_${arch}_seed${seed}.log"
  echo "=== R11 ${pde} ${arch} seed=${seed} steps=${steps} $(date -Is) ===" | tee -a "$log"
  "$PY" -m experiments.r11_das_pinn \
      --pde "$pde" --arch "$arch" --seed "$seed" \
      --pinn-steps "$steps" --das-steps 3000 --das-inits 3 \
      >> "$log" 2>&1
  local rc=$?
  echo "=== exit ${rc} $(date -Is) ===" | tee -a "$log"
  return $rc
}

for seed in 7 42 123; do
  run_cell poisson tanh    "$seed" 4000
  run_cell poisson fourier "$seed" 4000
  run_cell burgers tanh    "$seed" 5000
  run_cell burgers fourier "$seed" 4000
done

echo "=== aggregating $(date -Is) ==="
mapfile -t REPORTS < <(find runs/r11_causal_alignment/pinn -name report.json | grep -vE "_(k[0-9]+|layer[0-9]+|repl|audit)/report.json$" | sort)
"$PY" -m experiments.r11_das_pinn --aggregate "${REPORTS[@]}" \
    > "$LOG_DIR/aggregate.log" 2>&1
echo "=== campaign complete $(date -Is) ==="
