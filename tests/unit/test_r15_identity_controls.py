"""Focused tests for the R15.5.0 per-checkpoint identity controls."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts.check_r15_identity_controls import (
    N_EXPECTED,
    R11_MANIFEST,
    R14_MANIFEST,
    _read_manifest,
    validate_record_files,
    validate_records,
    validate_summary,
)
from scripts.run_r15_identity_controls import (
    MAX_ABS_TOL,
    VALUE_TOL,
    _identity_stats,
    evaluate_one,
)

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "runs" / "r15_submission" / "identity_controls" / "summary.json"
CHECKPOINT = (
    ROOT / "runs" / "r11_causal_alignment" / "pinn"
    / "burgers_fourier_seed7" / "checkpoint.pt"
)
ALIGNER = (
    ROOT / "runs" / "r14_replication" / "burgers" / "seed7"
    / "pde_norm_init0.pt"
)


class TestIdentityStats:
    def test_exact_identity_passes(self):
        x = torch.linspace(-1.0, 1.0, 32).reshape(8, 4)
        stats = _identity_stats(x.clone(), x)
        assert stats["mean_scaled"] == 0.0
        assert stats["max_abs"] == 0.0
        assert stats["pass"] is True

    def test_max_abs_tolerance_is_enforced(self):
        target = torch.ones(8, 4)
        pred = target + 10.0 * MAX_ABS_TOL
        stats = _identity_stats(pred, target)
        assert stats["max_abs"] > MAX_ABS_TOL
        assert stats["pass"] is False

    def test_mean_tolerance_is_enforced(self):
        target = torch.ones(8, 4)
        pred = target + 2.0 * VALUE_TOL
        stats = _identity_stats(pred, target)
        assert stats["mean_scaled"] > VALUE_TOL
        assert stats["max_abs"] <= MAX_ABS_TOL
        assert stats["pass"] is False

    def test_zero_target_is_finite_and_fails(self):
        target = torch.zeros(4, 3)
        pred = torch.full_like(target, 1e-6)
        stats = _identity_stats(pred, target)
        assert torch.isfinite(torch.tensor(stats["mean_scaled"]))
        assert stats["pass"] is False


@pytest.mark.skipif(
    not (CHECKPOINT.exists() and ALIGNER.exists()),
    reason="R14/R11 control artifacts are not present",
)
def test_known_aligner_passes_all_controls():
    aligner_before = hashlib.sha256(ALIGNER.read_bytes()).hexdigest()
    record = evaluate_one("burgers", 7, "pde_norm", 0)
    aligner_after = hashlib.sha256(ALIGNER.read_bytes()).hexdigest()
    assert record["status"] == "pass", record.get("error")
    assert record["coordinate_hash_match"] is True
    assert record["frozen_pinn"] is True
    assert record["checkpoint_unchanged"] is True
    assert record["no_swap"]["max_abs"] == 0.0
    assert record["full_donor"]["max_abs"] == 0.0
    assert record["das_no_swap"]["max_abs"] <= MAX_ABS_TOL
    # Evaluation loads the aligner from disk and must never rewrite it.
    assert aligner_before == aligner_after == record["aligner_sha256"]


def test_runner_is_evaluation_only():
    source = (ROOT / "scripts" / "run_r15_identity_controls.py").read_text()
    assert "torch.optim" not in source
    assert ".backward(" not in source
    assert ".step(" not in source


def test_missing_aligner_is_retained_as_error(tmp_path, monkeypatch):
    import scripts.run_r15_identity_controls as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    record = runner.evaluate_one("burgers", 7, "pde_norm", 0)
    assert record["family"] == "burgers"
    assert record["seed"] == 7
    assert record["status"] == "error"
    assert "FileNotFoundError" in record["error"]


def _summary_or_skip():
    if not EVIDENCE.exists():
        pytest.skip("R15.5.0 evidence is not present")
    return json.loads(EVIDENCE.read_text())


def test_full_control_summary_is_complete():
    summary = _summary_or_skip()
    assert summary["n_expected"] == 108
    assert summary["n_evaluated"] == 108
    assert summary["n_pass"] == 108
    assert summary["n_fail"] == 0
    assert summary["n_error"] == 0
    assert summary["tolerance"] == {
        "mean_scaled": VALUE_TOL,
        "max_abs": MAX_ABS_TOL,
    }
    assert validate_summary(summary) == []
    assert validate_records(summary["records"], check_files=False) == []


def test_real_records_match_frozen_manifests():
    summary = _summary_or_skip()
    errors = validate_records(
        summary["records"],
        check_files=True,
        r11_manifest=_read_manifest(R11_MANIFEST),
        r14_manifest=_read_manifest(R14_MANIFEST),
    )
    assert errors == []


def test_duplicate_run_ids_are_rejected():
    summary = _summary_or_skip()
    records = copy.deepcopy(summary["records"])
    records[1] = copy.deepcopy(records[0])
    errors = validate_records(records, check_files=False)
    assert any("duplicate run IDs" in error for error in errors)
    assert len(records) == N_EXPECTED  # validation never drops retained rows


def test_missing_run_id_is_rejected():
    summary = _summary_or_skip()
    records = copy.deepcopy(summary["records"])
    records.pop()
    errors = validate_records(records, check_files=False)
    assert any("missing run IDs" in error for error in errors)


def test_non_finite_record_is_reported_not_dropped():
    summary = _summary_or_skip()
    records = copy.deepcopy(summary["records"])
    records[0]["finite"] = False
    errors = validate_records(records, check_files=False)
    assert any("finite=False" in error for error in errors)
    assert len(records) == N_EXPECTED


def _temp_record(tmp_path, content=b"checkpoint"):
    root = tmp_path / "runs" / "r14_replication" / "burgers"
    root.mkdir(parents=True)
    checkpoint = root / "checkpoint.pt"
    aligner = root / "aligner.pt"
    checkpoint.write_bytes(content)
    aligner.write_bytes(content + b"-aligner")
    return {
        "family": "burgers", "seed": 7, "mode": "pde_norm", "init": 0,
        "checkpoint": str(checkpoint.relative_to(tmp_path)),
        "checkpoint_sha256": hashlib.sha256(content).hexdigest(),
        "aligner": str(aligner.relative_to(tmp_path)),
        "aligner_sha256": hashlib.sha256(content + b"-aligner").hexdigest(),
    }


def test_missing_control_file_is_rejected(tmp_path):
    record = _temp_record(tmp_path)
    record["aligner"] = "runs/missing/aligner.pt"
    errors = validate_record_files(record, root=tmp_path)
    assert any("missing aligner file" in error for error in errors)


def test_control_hash_mismatch_is_rejected(tmp_path):
    record = _temp_record(tmp_path)
    record["checkpoint_sha256"] = "0" * 64
    errors = validate_record_files(record, root=tmp_path)
    assert any("checkpoint hash mismatch" in error for error in errors)


def test_control_manifest_mismatch_is_rejected(tmp_path):
    record = _temp_record(tmp_path)
    errors = validate_record_files(
        record, root=tmp_path, r14_manifest={},
    )
    assert any("not in frozen manifest" in error for error in errors)
