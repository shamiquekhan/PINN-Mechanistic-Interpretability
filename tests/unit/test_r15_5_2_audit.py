"""Tests for the R15.5.2 numerical/statistical audit (read-only)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_r15_5_2_claims as audit  # noqa: E402


def _run_all() -> audit.Audit:
    a = audit.Audit()
    audit.audit_results(a)
    audit.audit_loo(a)
    audit.audit_fixed_budget(a)
    audit.audit_derivative(a)
    audit.audit_architecture(a)
    audit.audit_layers(a)
    audit.audit_sampled_residual(a)
    audit.audit_validation_selection(a)
    return a


def test_audit_passes_on_frozen_artifacts():
    a = _run_all()
    failed = [r["claim"] for r in a.failed]
    assert failed == []
    assert len(a.rows) == 60


def test_check_tolerance_semantics():
    a = audit.Audit()
    a.check("x", "inside", 1.004, 1.0, 0.01, "s")
    a.check("x", "outside", 1.02, 1.0, 0.01, "s")
    a.check_bool("x", "bool true", True, True, "s")
    a.check_bool("x", "bool false", False, True, "s")
    assert [r["pass"] for r in a.rows] == [True, False, True, False]


def test_validation_selection_pins_n5_provenance_and_n6_counts():
    a = audit.Audit()
    audit.audit_validation_selection(a)
    assert not a.failed

    by_claim = {r["claim"]: r for r in a.rows}
    # The manuscript's 1000/1250/1000 trio is the Burgers-only N=5 cohort ...
    for mode, med in (("standard_raw", 1000), ("pde_norm", 1250),
                      ("pde_off", 1000)):
        row = by_claim[
            f"Burgers N=5 {mode} median {med} (manuscript provenance)"]
        assert row["actual"] == med
    # ... while the three-family N=6 cohort has 12 step-0 runs, all Allen-Cahn.
    assert by_claim["step-0 runs overall = 12 (Allen-Cahn)"]["actual"] == 12
    assert by_claim["step-0 runs in Burgers+Poisson = 0"]["actual"] == 0
    assert by_claim["step-0 runs per Allen-Cahn method = 4"]["actual"] == 4


def test_findings_are_recorded_with_locations():
    ids = [f["id"] for f in audit.FINDINGS]
    assert ids == ["R15.5.2-F1", "R15.5.2-F2"]
    f1 = audit.FINDINGS[0]
    assert "independent_replication.tex" in f1["location"]
    assert f1["status"] == "corrected"
    assert "1000/1250/1000" in f1["artifact"]


def test_manuscript_selection_paragraph_reports_n6_values():
    tex = (ROOT / "paper" / "r15_fidelity" / "sections" /
           "independent_replication.tex").read_text()
    assert "no run selected step 0" not in tex
    normalized = " ".join(tex.split())
    assert "Validation selected a non-trivial step" in normalized

    paragraph = tex.split(r"\paragraph{Inference and sensitivity.}")[1]
    paragraph = paragraph.split(r"\paragraph{")[0]
    paragraph = " ".join(paragraph.split())
    assert "42 of 54 Allen--Cahn" in paragraph
    assert "1250" in paragraph and "1375" in paragraph and "750" in paragraph
    assert "the other 12 selected step 0" in paragraph
