"""Regression guard for the R13.5.0 reconciliation artifact."""
import json
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[2] / "runs" / "r13_physics_fidelity" / "reconciliation" / "reconstruction.json"


def test_historical_values_reconstruct_exactly():
    assert ARTIFACT.exists(), "run experiments/r13_residual_reconciliation.py"
    d = json.loads(ARTIFACT.read_text())
    comparisons = d["historical_comparisons"]
    assert comparisons["R12_headline"]["match"] is True
    assert comparisons["R13.1_coupled"]["match"] is True
    assert comparisons["R13.4_standard_init0"]["match"] is True
    for key in ("R12_headline", "R13.1_coupled", "R13.4_standard_init0"):
        assert comparisons[key]["absolute_difference"] < 1e-4
