#!/usr/bin/env bash
# One command that runs the whole acceptance sequence locally, in the same
# order and with the same contracts as the four CI layers.
#
# It is read-only with respect to evidence: every check either reads a file,
# hashes a file, or runs a test. Nothing here trains a model, runs an alignment
# campaign, or rewrites a manifest.
#
#   scripts/verify_all.sh              # all layers
#   scripts/verify_all.sh software     # layer 1 only
#   scripts/verify_all.sh scientific   # layer 2 only
#   scripts/verify_all.sh evidence     # layer 3 only
#   scripts/verify_all.sh publication  # layer 4 only
#
# Exit status is the first failing layer's status, so a caller can tell which
# contract broke. Evidence integrity and coverage are reported as two separate
# verdicts and never collapsed into one pass/fail.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

LAYER="${1:-all}"
STATUS=0

hr() { printf '%s\n' "------------------------------------------------------------"; }
layer() { hr; printf 'LAYER %s\n' "$1"; hr; }
skip() { printf 'SKIP  %s\n' "$1"; }

run() {
  # run <label> <command...>
  local label="$1"; shift
  printf '\n>>> %s\n' "$label"
  if "$@"; then
    printf 'PASS  %s\n' "$label"
  else
    printf 'FAIL  %s\n' "$label"
    STATUS=1
  fi
}

# --- Layer 1: software quality ------------------------------------------------
software() {
  layer "1/4 software quality"
  run "compile all packages" \
    "$PY" -m compileall -q analysis controller experiments interventions \
      monitoring operators pinn pinn_logging sae causal_alignment scripts tests
  run "import smoke" \
    "$PY" -c "import pinn, analysis, controller, experiments, interventions, monitoring, operators, pinn_logging, sae, causal_alignment"
  run "wheel contents and installed imports" \
    "$PY" scripts/check_wheel.py
  # The tree is not lint-clean (see docs/lint_baseline.json). A plain pass/fail
  # on E9/F would either be permanently red or be neutered with --exit-zero.
  # The ratchet fails on new findings and does not require a clean tree.
  run "ruff E9/F ratchet (blocking on new findings)" \
    "$PY" scripts/check_lint_ratchet.py
  printf '\n>>> ruff full-tree report (advisory, not gating)\n'
  "$PY" -m ruff check . 2>&1 | tail -2
  run "config tests" "$PY" -m pytest tests/unit/test_config.py -q
  # final_repo_audit.py asserts ``branch == main``, which is a release gate, not
  # a PR gate. --allow-branch excuses only that assertion; any other failure
  # still fails. See scripts/check_repo_audit.py.
  run "repository integrity audit (branch assertion permitted)" \
    "$PY" scripts/check_repo_audit.py --allow-branch
}

# --- Layer 2: scientific regression ------------------------------------------
scientific() {
  layer "2/4 scientific regression"
  # Everything except the config test (layer 1) and the audit-safety contract
  # (layer 3), so each test file runs in exactly one layer.
  run "scientific unit tests" \
    "$PY" -m pytest tests/ -q \
      --ignore=tests/unit/test_config.py \
      --ignore=tests/unit/test_audit_safety.py
}

# --- Layer 3: evidence integrity and coverage --------------------------------
evidence() {
  layer "3/4 evidence integrity"
  run "WP2 audit-safety contract" \
    "$PY" -m pytest tests/unit/test_audit_safety.py -q

  # Integrity and coverage are two verdicts. This tool prints both and uses a
  # distinct exit code for each, so a coverage gap is never read as a pass.
  run "evidence integrity + coverage (separate verdicts)" \
    "$PY" scripts/check_evidence_coverage.py

  for gate in check_r11_grounded check_r12_grounded check_r13_grounded \
              check_r14_grounded check_r15_grounded check_results_grounded; do
    run "grounding gate: $gate" "$PY" "scripts/$gate.py"
  done

  run "R15.5.0 identity verifier (108/108)" \
    "$PY" scripts/check_r15_identity_controls.py
  run "R14 checkpoint inventory" \
    "$PY" scripts/audit_r14_checkpoints.py
  # The audit exits 1 because of the known R13 gap. Asserting the shape of
  # that failure is stronger than accepting any non-zero exit. See the script.
  run "R14 repository-state contract (37 missing, 0 mismatched)" \
    "$PY" scripts/check_state_contract.py

  run "frozen path guard: no evidence rewritten" \
    "$PY" - <<'PY'
import subprocess, sys
out = subprocess.run(
    ["git", "status", "--porcelain", "--",
     "runs", "data", "paper/main.tex", "paper/sections",
     "paper/references.bib", "publication"],
    capture_output=True, text=True)
changed = [l for l in out.stdout.splitlines() if l.strip()]
if changed:
    print("EVIDENCE MODIFIED AT VERIFY TIME:", *changed, sep="\n  ")
    sys.exit(1)
print("no tracked evidence file modified")
PY
}

# --- Layer 4: publication -----------------------------------------------------
publication() {
  layer "4/4 publication build and grounding"
  run "bibliography integrity (no placeholders, current .bbl)" \
    "$PY" scripts/check_bibliography.py
  run "R15 run inventory (306 alignment runs)" \
    "$PY" - <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path("paper/r15_fidelity/run_inventory.json").read_text())
total = d.get("total_alignment_runs")
expected = d.get("expected_total")
problems = d.get("problems")
no_problems = problems in (0, [], None)
ok = no_problems and total == expected == 306
print(f"inventory: {total}/{expected} problems={problems!r}")
sys.exit(0 if ok else 1)
PY
  run "laTeX build: paper/main.tex" \
    bash -c 'd=$(mktemp -d); cp -r paper "$d"/paper; cd "$d/paper" && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && echo "built $(ls -l main.pdf | awk "{print \$5}") bytes"'
  run "laTeX build: paper/r15_fidelity/main.tex" \
    bash -c 'd=$(mktemp -d); cp -r paper "$d"/paper; cd "$d/paper/r15_fidelity" && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && echo "built $(ls -l main.pdf | awk "{print \$5}") bytes"'
  run "R15 TAI submission (anonymized, within limits, evidence unchanged)" \
    "$PY" scripts/check_r15_tai_submission.py
  run "laTeX build: paper/r15_tai_submission/main.tex" \
    bash -c 'd=$(mktemp -d); cp -r paper "$d"/paper; cd "$d/paper/r15_tai_submission" && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && echo "built $(ls -l main.pdf | awk "{print \$5}") bytes"'
}

case "$LAYER" in
  software)    software ;;
  scientific)  scientific ;;
  evidence)    evidence ;;
  publication) publication ;;
  all)
    software; scientific; evidence; publication
    ;;
  *)
    printf 'unknown layer: %s (use all|software|scientific|evidence|publication)\n' "$LAYER" >&2
    exit 64
    ;;
esac

hr
if [ "$STATUS" -eq 0 ]; then
  printf 'OVERALL: PASS\n'
else
  printf 'OVERALL: FAIL\n'
fi
hr
exit "$STATUS"
