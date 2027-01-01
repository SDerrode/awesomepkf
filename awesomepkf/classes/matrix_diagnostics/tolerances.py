"""Per-matrix-type tolerance dataclasses."""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "CovarianceTolerances",
    "InvertibleTolerances",
    "StabilityTolerances",
]


@dataclass
class CovarianceTolerances:
    """Thresholds for a covariance matrix."""

    # Symmetry: max|M - M^T| / max|M|
    symmetry_warn: float = 1e-8
    symmetry_fail: float = 1e-5

    # Smallest eigenvalue of the correlation form M_ij / (s_i s_j), which has no units.
    # Between -eigenvalue_fail and eigenvalue_fail it is zero up to rounding: singular, valid.
    eigenvalue_warn: float = 1e-10  # near-singular
    eigenvalue_fail: float | None = None  # None: 100 * n * machine epsilon

    # Condition number: WARNING levels only (a large condition number never
    # invalidates a covariance; above condition_fail the message is stronger)
    condition_warn: float = 1e6
    condition_fail: float = 1e12



@dataclass
class InvertibleTolerances:
    """Thresholds for an arbitrary invertible matrix."""

    # Condition number. FAIL only where float64 inversion is meaningless,
    # cond * eps > 1 (the residual check below still catches a bad inverse);
    # at 1e12 a perfectly usable R or Sigma aborted the run.
    condition_warn: float = 1e6
    condition_fail: float = 1.0 / float(np.finfo(float).eps)  # ~4.5e15

    # Minimum of (|det| / prod_i ||row_i||_2) ** (1 / (n - 1)), in [0, 1]:
    # invariant to scaling and to dimension (roughly 1 / cond for most matrices)
    det_warn: float = 1e-10
    det_fail: float = 1e-15

    # Expected rank (None = n)
    expected_rank: int | None = None
    # rank_tol : None = automatic relative threshold from numpy (recommended)
    #            float = minimum absolute threshold (floor only)
    rank_tol: float = None  # ← was 1e-10, too restrictive

    # Relative residual after inversion: ||I - M @ M_inv||_F / (||M||_F ||M_inv||_F),
    # about n * eps for a stable inverse whatever the condition number.
    residual_warn: float = 1e-8
    residual_fail: float = 1e-5


@dataclass
class StabilityTolerances:
    """Thresholds for a stability matrix (eigenvalues in [0, 1])."""

    # Strictly negative eigenvalue
    eigenvalue_min: float = 0.0

    # Eigenvalue strictly larger than 1
    eigenvalue_max: float = 1.0

    # Numerical tolerance margin around bounds
    # (avoids false positives due to rounding errors)
    tol_boundary: float = 1e-10

    # Eigenvalue close to 1 (near-unstable, warning)
    near_unit_warn: float = 0.99

    # Eigenvalue close to 0 (near-zero, warning)
    near_zero_warn: float = 1e-8

    # Target spectral radius (warns if close to 1)
    spectral_radius_warn: float = 0.99
