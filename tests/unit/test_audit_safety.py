"""Regression tests for read-only audit and provenance utilities.

All writes are confined to temporary fixtures.  The real R14/R15 evidence is
never touched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

import audit_io  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"wp2_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checksum_line(path: Path, root: Path) -> str:
    return (f"{_digest(path)}  {path.relative_to(root).as_posix()}")


def test_guard_refuses_existing_frozen_file(tmp_path):
    target = _write(
        tmp_path / "runs/r14_replication/audits/repository_state.json", "{}")
    with pytest.raises(audit_io.ProtectedPathError):
        audit_io.prepare_output(tmp_path, target)


def test_guard_allows_new_candidate_under_frozen_audits(tmp_path):
    target = tmp_path / "runs/r14_replication/audits/new_manifest.sha256"
    path = audit_io.prepare_output(tmp_path, target)
    assert path.parent.is_dir()
    assert not path.exists()


def test_explicit_json_write_requires_force_to_overwrite(tmp_path):
    target = tmp_path / "candidate.json"
    audit_io.write_json(tmp_path, target, {"version": 1})
    with pytest.raises(FileExistsError):
        audit_io.write_json(tmp_path, target, {"version": 2})
    audit_io.write_json(tmp_path, target, {"version": 2}, force=True)
    assert json.loads(target.read_text())["version"] == 2


def test_repository_state_audit_is_read_only(tmp_path, monkeypatch):
    mod = _load("audit_r14_repository_state")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    _write(tmp_path / "data/checksums.sha256", "")
    _write(tmp_path / "runs/r13_physics_fidelity/checksums.sha256", "")
    frozen = _write(
        tmp_path / "runs/r14_replication/audits/repository_state.json",
        '{"frozen": true}\n')
    before = _digest(frozen)

    assert mod.main([]) in (0, 1)
    assert _digest(frozen) == before

    candidate = tmp_path / "candidate_state.json"
    assert mod.main(["--output", str(candidate)]) in (0, 1)
    assert candidate.exists()
    assert _digest(frozen) == before

    assert mod.main(["--output", str(frozen)]) == 2
    assert _digest(frozen) == before


def test_checkpoint_inventory_audit_is_read_only(tmp_path, monkeypatch):
    mod = _load("audit_r14_checkpoints")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "collect_inventory", lambda: [{"ok": 1}])
    frozen = _write(
        tmp_path / "runs/r14_replication/audits/checkpoint_inventory.json",
        '{"frozen": true}\n')
    before = _digest(frozen)

    assert mod.main([]) == 0
    assert _digest(frozen) == before

    candidate = tmp_path / "candidate_inventory.json"
    assert mod.main(["--output", str(candidate)]) == 0
    assert candidate.exists()
    assert _digest(frozen) == before

    assert mod.main(["--output", str(frozen)]) == 2
    assert _digest(frozen) == before


@pytest.mark.parametrize(
    ("module_name", "frozen_name", "payload"),
    [
        ("audit_r14_4_readiness", "r14_4_checkpoint_readiness.json",
         {"blockers": []}),
        ("audit_r14_7_readiness", "r14_7_readiness.json", {"blockers": []}),
    ],
)
def test_readiness_audits_are_read_only(
        tmp_path, monkeypatch, module_name, frozen_name, payload):
    mod = _load(module_name)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "collect_readiness", lambda: dict(payload))
    frozen = _write(
        tmp_path / "runs/r14_replication/audits" / frozen_name,
        '{"frozen": true}\n')
    before = _digest(frozen)

    assert mod.main([]) == 0
    assert _digest(frozen) == before

    candidate = tmp_path / f"candidate_{frozen_name}"
    assert mod.main(["--output", str(candidate)]) == 0
    assert candidate.exists()
    assert _digest(frozen) == before

    assert mod.main(["--output", str(frozen)]) == 2
    assert _digest(frozen) == before


@pytest.mark.parametrize(
    ("module_name", "campaign"),
    [
        ("refresh_r13_checksums", "r13_physics_fidelity"),
        ("refresh_r14_checksums", "r14_replication"),
    ],
)
def test_checksum_refreshers_verify_without_writing(
        tmp_path, monkeypatch, module_name, campaign):
    runs = tmp_path / "runs" / campaign
    one = _write(runs / "a.json", "a")
    two = _write(runs / "nested/b.json", "b")
    manifest = runs / "checksums.sha256"
    manifest.write_text(
        _checksum_line(one, tmp_path) + "\n" + _checksum_line(two, tmp_path) + "\n")
    before = _digest(manifest)

    mod = _load(module_name)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "RUNS", runs)

    assert mod.main(["--check"]) == 0
    assert _digest(manifest) == before

    with pytest.raises(SystemExit):
        mod.main(["--write"])

    candidate = runs / "audits/candidate.sha256"
    assert mod.main(["--write", "--output", str(candidate)]) == 0
    assert candidate.exists()
    assert _digest(manifest) == before
    assert mod.main(["--write", "--output", str(manifest)]) == 2
    assert _digest(manifest) == before


@pytest.mark.parametrize(
    ("module_name", "campaign"),
    [
        ("refresh_r13_checksums", "r13_physics_fidelity"),
        ("refresh_r14_checksums", "r14_replication"),
    ],
)
def test_checksum_refresher_reports_missing_without_creating(
        tmp_path, monkeypatch, module_name, campaign):
    runs = tmp_path / "runs" / campaign
    runs.mkdir(parents=True)
    missing = runs / "missing.json"
    manifest = runs / "checksums.sha256"
    manifest.write_text(
        f"{'0' * 64}  {missing.relative_to(tmp_path).as_posix()}\n")
    before = _digest(manifest)

    mod = _load(module_name)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "RUNS", runs)

    assert mod.main([]) == 1
    assert not missing.exists()
    assert _digest(manifest) == before


def test_readiness_reports_missing_inventory_without_creating(
        tmp_path, monkeypatch):
    mod = _load("audit_r14_4_readiness")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "PINN", tmp_path / "runs/r11_causal_alignment/pinn")
    monkeypatch.setattr(mod, "R14", tmp_path / "runs/r14_replication")
    monkeypatch.setattr(mod, "OUT", tmp_path / "runs/r14_replication/audits")
    monkeypatch.setattr(mod, "CONFIGS", tmp_path / "runs/r14_replication/configs")

    assert mod.main([]) == 1
    assert not (tmp_path / "runs/r14_replication/audits").exists()
    assert not (tmp_path / "runs/r14_replication/configs").exists()


def test_dependency_check_is_read_only_and_deterministic(
        tmp_path, monkeypatch):
    mod = _load("check_dependency_licences")
    recorded = tmp_path / "publication/dependency_versions.csv"
    monkeypatch.setattr(mod, "OUT", recorded)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "version", lambda name: "1.0")
    monkeypatch.setattr(mod.platform, "python_version", lambda: "3.11.0")

    rows, failures = mod._rows()
    assert not failures
    recorded.parent.mkdir(parents=True)
    with recorded.open("w", newline="") as handle:
        mod.csv.writer(handle).writerows(rows)
    before = _digest(recorded)

    assert mod.main(["--check"]) == 0
    assert mod.main(["--check"]) == 0
    assert _digest(recorded) == before

    monkeypatch.setattr(mod, "version", lambda name: "2.0")
    assert mod.main(["--check"]) == 1
    assert _digest(recorded) == before

    monkeypatch.setattr(mod, "version", lambda name: "1.0")
    candidate = tmp_path / "publication/dependency_versions_candidate.csv"
    assert mod.main(["--write", "--output", str(candidate)]) == 0
    assert candidate.exists()
    assert _digest(recorded) == before

    assert mod.main(["--write", "--output", str(recorded)]) == 2
    assert _digest(recorded) == before
