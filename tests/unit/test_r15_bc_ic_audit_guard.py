"""Guard against silent training in the BC/IC audit."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "analysis" / "r15_revision" / "bc_ic_gradient_audit.py"


def _load_audit():
    spec = importlib.util.spec_from_file_location("bc_ic_gradient_audit", AUDIT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_missing_checkpoint_fails_closed(monkeypatch, tmp_path):
    audit = _load_audit()
    called = []

    def fake_train_dir(cfg):
        return tmp_path / "missing" / f"{cfg.pde}_{cfg.arch}_seed{cfg.seed}"

    def fake_build(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("audit must not build or train a missing model")

    monkeypatch.setattr(audit, "_train_dir", fake_train_dir)
    monkeypatch.setattr(audit, "_build_or_load_pinn", fake_build)
    assert audit.audit_seed("burgers", 7) == []
    assert called == []
