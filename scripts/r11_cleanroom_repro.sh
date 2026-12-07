#!/usr/bin/env bash
# Clean-checkout reproduction of one R11 cell and the synthetic gate.
# This is a code-level clean room: a detached git worktree with no prior
# runs/ state, executed with the same pinned interpreter.
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-/tmp/opencode/r11-repro}"
PY="${PYTHON:-python}"
rm -rf "$DEST"
git -C "$ROOT" worktree add --detach "$DEST" HEAD >/dev/null
cd "$DEST"
rm -rf runs/r11_causal_alignment
mkdir -p runs/r11_causal_alignment
"$PY" -m experiments.r11_das_synthetic --steps 3000 --inits 2 --seed 0 \
    > runs/r11_causal_alignment/synthetic_cleanroom.log 2>&1
"$PY" -m experiments.r11_das_pinn \
    --pde poisson --arch tanh --seed 7 \
    --pinn-steps 4000 --das-steps 3000 --das-inits 3 --no-reuse \
    > runs/r11_causal_alignment/poisson_cleanroom.log 2>&1
mkdir -p "$ROOT/runs/r11_causal_alignment/cleanroom"
cp runs/r11_causal_alignment/synthetic_gate.json \
   "$ROOT/runs/r11_causal_alignment/cleanroom/synthetic_gate.json"
cp runs/r11_causal_alignment/pinn/poisson_tanh_seed7/report.json \
   "$ROOT/runs/r11_causal_alignment/cleanroom/poisson_tanh_seed7.json"
"$PY" "$ROOT/scripts/r11_compare_reports.py" \
   "$ROOT/runs/r11_causal_alignment/pinn/poisson_tanh_seed7/report.json" \
   "$ROOT/runs/r11_causal_alignment/cleanroom/poisson_tanh_seed7.json" \
   "$ROOT/runs/r11_causal_alignment/cleanroom/check.json"
git -C "$ROOT" worktree remove --force "$DEST"
echo "clean-room reproduction written to runs/r11_causal_alignment/cleanroom/"
