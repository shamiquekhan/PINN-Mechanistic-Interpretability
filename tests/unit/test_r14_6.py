"""Tests for the R14.6 derivative replication summary helpers."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_r14_6 as a  # noqa: E402


def test_boot_interval_ordering():
    b = a._boot([-0.1, -0.2, -0.3, -0.15, -0.25, -0.05])
    assert b["lo"] <= b["median"] <= b["hi"]


def test_sign_counts():
    s = a._sign([-0.1, -0.2, +0.1])
    assert s["better"] == 2 and s["worse"] == 1
    assert 0 <= s["p"] <= 1
