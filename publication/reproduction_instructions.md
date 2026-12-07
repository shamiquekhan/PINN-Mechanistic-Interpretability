# R11 reproduction

Environment: Python >= 3.10, torch >= 2.2, numpy, scipy, scikit-learn.
The repository's `requirements.lock` pins the frozen campaign; R11 uses the
same stack. CPU works; a CUDA device is used when available.

1. Synthetic gate (must pass before interpreting PINN results):

   python -m experiments.r11_das_synthetic --steps 2500 --inits 2 --seed 0

   Artifact: `runs/r11_causal_alignment/synthetic_gate.json`.

2. Full confirmatory matrix:

   PYTHON=python bash scripts/run_r11_campaign.sh

   Artifacts: `runs/r11_causal_alignment/pinn/<pde>_<arch>_seed<seed>/report.json`
   and `runs/r11_causal_alignment/aggregate.json`.

3. Aggregate an existing subset:

   python -m experiments.r11_das_pinn --aggregate \
     runs/r11_causal_alignment/pinn/*/report.json

4. Tests:

   python -m pytest tests/unit/test_causal_alignment.py -q

The checkpoint for each run is `runs/r11_causal_alignment/pinn/<cell>/checkpoint.pt`.
A rerun with the checkpoint present reuses the frozen PINN and retrains only
the alignments; pass `--no-reuse` to retrain from scratch.

5. Generate the machine-readable cell table, LaTeX tables and summary:

   python scripts/generate_r11_tables.py
   python scripts/summarize_r11.py

   Artifacts: `runs/r11_causal_alignment/cell_table.json`,
   `paper/tables/r11_main.tex`, `paper/tables/r11_physics.tex`,
   `runs/r11_causal_alignment/RESULTS.md`.

6. Integrity check:

   python scripts/check_r11_grounded.py

7. Optional exploratory ablations (not confirmatory):

   PYTHON=python bash scripts/run_r11_ablation.sh

8. Clean-room reproduction (detached worktree, no pre-existing runs):

   PYTHON=python bash scripts/r11_cleanroom_repro.sh /tmp/opencode/r11-repro

   Artifact: `runs/r11_causal_alignment/cleanroom/check.json`.

9. R12 fidelity block (direct input, distribution, path, solver, sensitivity):

   PYTHON=python bash scripts/run_r12_fidelity.sh
   python experiments/r12_solver_validation.py
   python experiments/r12_parameter_sensitivity.py
   python scripts/summarize_r12.py
   python scripts/generate_r12_tables.py
   python scripts/check_r12_grounded.py

   Artifacts: `runs/r12_fidelity/` and `paper/tables/r12_*.tex`.
   R11 remains frozen at `fe0ce84` (tag `r11-completed-fe0ce84`).
