"""Causal-alignment tools for physics-informed neural networks.

This package implements the R11 experiment: a controlled comparison of
reconstruction-trained representations (PCA, SAE), supervised linear probes,
matched random bases, and Distributed Alignment Search (DAS) on frozen
PINNs, evaluated by counterfactual field error and governing-equation
residual under the counterfactual operator.
"""
from causal_alignment.das import (
    DASAligner, DASIntervention, capture_activation, freeze_module,
    installed_hook,
)
from causal_alignment.orthogonal import (
    OrthogonalAlignment, complete_orthonormal_basis, projection_matrix,
    random_orthogonal, subspace_distance,
)

__all__ = [
    "DASAligner", "DASIntervention", "OrthogonalAlignment",
    "capture_activation", "complete_orthonormal_basis", "freeze_module",
    "installed_hook", "projection_matrix", "random_orthogonal",
    "subspace_distance",
]
