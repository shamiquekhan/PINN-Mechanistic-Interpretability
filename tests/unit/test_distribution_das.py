"""Tests for R13.5.2 distribution objectives."""
import torch

from experiments.r13_distribution_das import _conditional_mmd, _mmd_rbf


def test_mmd_is_near_zero_for_identical_samples():
    x = torch.randn(16, 8)
    assert abs(float(_mmd_rbf(x, x))) < 1e-5


def test_conditional_mmd_is_near_zero_for_identical_samples():
    x = torch.randn(32, 8)
    p = torch.rand(32, 1)
    assert abs(float(_conditional_mmd(x, x, p))) < 1e-5


def test_mmd_is_positive_for_shifted_samples():
    x = torch.randn(32, 8)
    y = x + 1.5
    assert float(_mmd_rbf(x, y)) > 0.0
