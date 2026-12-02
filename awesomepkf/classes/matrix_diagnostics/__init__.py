"""
Matrix diagnostics package.

Three diagnostic classes are exposed:

- :class:`CovarianceMatrix` — checks symmetry, positive
  semi-definiteness, condition number (warning only); offers Tikhonov
  regularisation of non positive definite matrices.
- :class:`InvertibleMatrix` — checks rank, determinant, condition
  number, post-inversion residual; caches the inverse.
- :class:`StabilityMatrix` — checks all eigenvalue moduli lie in
  [0, 1]; exposes :meth:`StabilityMatrix.spectral_radius`.

Each class returns a :class:`DiagnosticReport` aggregating
:class:`CheckResult` items with a :class:`Status` (OK / WARNING / FAIL).
"""

from awesomepkf.classes.matrix_diagnostics.covariance import (
    CovarianceMatrix,
    RegularizationResult,
    cholesky_eps,
)
from awesomepkf.classes.matrix_diagnostics.invertible import InvertibleMatrix
from awesomepkf.classes.matrix_diagnostics.results import CheckResult, DiagnosticReport
from awesomepkf.classes.matrix_diagnostics.stability import StabilityMatrix
from awesomepkf.classes.matrix_diagnostics.status import Status
from awesomepkf.classes.matrix_diagnostics.tolerances import (
    CovarianceTolerances,
    InvertibleTolerances,
    StabilityTolerances,
)

__all__ = [
    "CheckResult",
    "CovarianceMatrix",
    "CovarianceTolerances",
    "DiagnosticReport",
    "InvertibleMatrix",
    "InvertibleTolerances",
    "RegularizationResult",
    "StabilityMatrix",
    "StabilityTolerances",
    "Status",
    "cholesky_eps",
]
