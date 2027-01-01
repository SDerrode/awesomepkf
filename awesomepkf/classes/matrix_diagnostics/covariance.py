"""CovarianceMatrix diagnostic + Tikhonov regularisation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from awesomepkf.classes.matrix_diagnostics.base import _BaseMatrixDiagnostic
from awesomepkf.classes.matrix_diagnostics.results import CheckResult, DiagnosticReport
from awesomepkf.classes.matrix_diagnostics.status import Status
from awesomepkf.classes.matrix_diagnostics.tolerances import CovarianceTolerances
from awesomepkf.utils.numerics import correlation_form, psd_tol

__all__ = ["CovarianceMatrix", "RegularizationResult", "cholesky_eps"]


def cholesky_eps(M: np.ndarray) -> float:
    """Smallest diagonal shift that makes a positive definite but ill-conditioned
    matrix Cholesky-factorisable in float64, relative to its scale:
    ``10 * n * machine_eps * max |eigenvalue| + max(0, -min eigenvalue)``."""
    w = np.linalg.eigvalsh((M + M.T) / 2)
    return float(
        10 * M.shape[0] * np.finfo(float).eps * np.abs(w).max() + max(0.0, -w.min())
    )


class CovarianceMatrix(_BaseMatrixDiagnostic):
    """
    Diagnostic for a covariance matrix.

    Checks: NaN/Inf, symmetry, diagonal,
            eigenvalues, condition number.

    Validity means symmetric positive semi-definite, up to rounding. The
    eigenvalues are those of the correlation form, so that the verdict does not
    depend on the units of the variables. A singular covariance (a state without
    noise, fewer noise sources than variables) is valid and yields a WARNING.
    The condition number never invalidates a covariance: a positive definite
    matrix with a large condition number (a broad prior, nearly noiseless
    measurements) is a legitimate covariance, so a large condition number only
    yields a WARNING.
    """

    def __init__(
        self,
        matrix: np.ndarray,
        tol: CovarianceTolerances | None = None,
    ):
        super().__init__(matrix)
        self.tol = tol or CovarianceTolerances()
        self._zero = (
            psd_tol(self._n) if self.tol.eigenvalue_fail is None else self.tol.eigenvalue_fail
        )
        if self._zero < 0.0:
            raise ValueError("eigenvalue_fail is a half-width around 0 and must not be negative")

    # -------------------------------------------------------

    def check(self) -> DiagnosticReport:
        report = DiagnosticReport(
            matrix_type="CovarianceMatrix",
            shape=self._M.shape,
            dtype=str(self._M.dtype),
        )

        # 1 — NaN / Inf
        c = self._check_nan_inf()
        report.checks.append(c)
        if c.status == Status.FAIL:
            return report  # no point in continuing

        # 2 — Shape
        report.checks.append(self._check_shape())

        # 3 — Symmetry
        report.checks.append(self._check_symmetry())

        # 4 — Diagonal
        report.checks.append(self._check_diagonal())

        # 5 — Eigenvalues
        report.checks.append(self._check_eigenvalues())

        # 6 — Condition number
        report.checks.append(self._check_condition())

        return report

    # -------------------------------------------------------
    # Specific checks
    # -------------------------------------------------------

    def _check_symmetry(self) -> CheckResult:
        name = "Symmetry"
        tol = self.tol
        if not self._M.any():
            return self._ok(name, 0.0, None, "Zero matrix — trivially symmetric.")

        # in units of the standard deviations, as the eigenvalues
        s = correlation_form(self._M)[1]
        asymmetry = np.max(np.abs(self._M - self._M.T) / np.outer(s, s))

        if asymmetry > tol.symmetry_fail:
            return self._fail(
                name,
                asymmetry,
                tol.symmetry_fail,
                "Matrix is not symmetric. Covariance matrices must be symmetric.",
            )
        if asymmetry > tol.symmetry_warn:
            return self._warn(
                name,
                asymmetry,
                tol.symmetry_warn,
                "Minor asymmetry detected — consider symmetrizing: M = (M + M.T) / 2.",
            )
        return self._ok(name, asymmetry, tol.symmetry_warn, "Matrix is symmetric.")

    def _check_diagonal(self) -> CheckResult:
        name = "Diagonal (variances >= 0)"
        diag = np.diag(self._M)
        lowest = float(diag.min())
        # no tolerance: the units of the other variables cannot excuse a negative variance
        if lowest < 0.0:
            return self._fail(
                name,
                lowest,
                0.0,
                f"Negative diagonal entries at indices: {np.flatnonzero(diag < 0.0).tolist()}. "
                "Variances cannot be negative.",
            )
        if self._M[diag == 0.0].any():
            return self._fail(
                name, lowest, 0.0, "A variable of zero variance has a non-zero covariance."
            )
        if lowest <= 0.0:
            return self._warn(
                name,
                lowest,
                0.0,
                f"Zero variance at indices: {np.flatnonzero(diag <= 0.0).tolist()}.",
            )
        return self._ok(name, lowest, None, "All diagonal entries are positive.")

    def _check_eigenvalues(self) -> CheckResult:
        name = "Eigenvalues of the correlation form (positive semi-definite)"
        warn = self.tol.eigenvalue_warn
        min_eig = float(np.linalg.eigvalsh(correlation_form(self._M)[0])[0])

        if min_eig < -self._zero:
            return self._fail(
                name,
                min_eig,
                -self._zero,
                f"Negative eigenvalue ({min_eig:.4g}). "
                "Matrix is not positive semi-definite.",
            )
        if min_eig <= self._zero:
            return self._warn(
                name, min_eig, self._zero, f"Zero eigenvalue ({min_eig:.4g}): the matrix is singular."
            )
        if min_eig < warn:
            return self._warn(
                name,
                min_eig,
                warn,
                f"Near-zero eigenvalue ({min_eig:.4g}). "
                "Matrix may be numerically singular.",
            )
        return self._ok(
            name, min_eig, warn, f"All eigenvalues positive (min = {min_eig:.4g})."
        )

    def _check_condition(self) -> CheckResult:
        name = "Condition number"
        tol = self.tol
        cond = float(np.linalg.cond(self._M))

        if cond >= tol.condition_fail:
            # Ill-conditioning is not invalidity: warn, never fail.
            return self._warn(
                name,
                cond,
                tol.condition_fail,
                f"Condition number {cond:.4g} is extremely large — results computed "
                "from this matrix may lose most of their significant digits.",
            )
        if cond >= tol.condition_warn:
            return self._warn(
                name,
                cond,
                tol.condition_warn,
                f"Condition number {cond:.4g} is large — numerical precision may be affected.",
            )
        return self._ok(
            name,
            cond,
            tol.condition_warn,
            f"Condition number {cond:.4g} is acceptable.",
        )

    # -------------------------------------------------------
    # Regularisation
    # -------------------------------------------------------

    def _auto_shift(self) -> tuple[float, np.ndarray]:
        """Automatic ``(eps, D)`` of :meth:`regularize`; ``eps = 0`` for a valid spectrum."""
        C, s = correlation_form(self._M)
        min_eig = float(np.linalg.eigvalsh(C)[0])
        if min_eig >= -self._zero and self._check_diagonal().status != Status.FAIL:
            # Positive semi-definite, singular or not: nothing to lift. Lifting its
            # small eigenvalues would corrupt the well-determined directions.
            return 0.0, np.diag(s**2)
        margin = 10 * self._n * np.finfo(float).eps
        return 10 * (max(-min_eig, 0.0) + margin), np.diag(s**2)

    def regularize(self, eps: float | None = None) -> RegularizationResult:
        """
        Tikhonov regularisation: M_reg = (M + M.T)/2 + ε * D.

        Corrects an invalid covariance matrix by a diagonal perturbation. With
        automatic ε, ``D`` holds the variances, so that the correction follows
        the units of each variable, and only **negative eigenvalues** are
        corrected: ε makes the smallest eigenvalue of the correlation form
        strictly positive with a reasonable margin. A singular or poorly
        conditioned covariance is valid (see :meth:`check`) and is left as it
        is (ε = 0).

        If ``eps`` is provided explicitly, it is used directly with ``D = I``.

        Parameters
        ----------
        eps : float, optional
            Regularisation value, in the units of the matrix. If ``None``,
            computed automatically, relative to each variance. If provided,
            must be strictly positive.

        Returns
        -------
        RegularizationResult
            Contains the regularised matrix, the ``eps`` value used,
            and the before/after diagnostic reports.

        Raises
        ------
        ValueError
            If ``eps`` is provided but not strictly positive.
        RuntimeError
            If the matrix contains NaN/Inf (not regularisable), or if it
            remains invalid after regularisation (deep structural problem).
        """
        if eps is not None and eps <= 0:
            raise ValueError(f"eps must be strictly positive, got {eps}.")

        # --- Guard: NaN/Inf → not regularisable ---
        if not np.all(np.isfinite(self._M)):
            raise RuntimeError(
                "Regularization failed ― matrix remains invalid after adding ε=nan.\n"
                f"{self.check()}"
            )

        # Symmetrise before eigvalsh (good numerical practice)
        M_sym = (self._M + self._M.T) / 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eigvals = np.linalg.eigvalsh(M_sym)
        min_eig = float(eigvals.min())

        D = np.eye(self._n)
        if eps is None:
            eps, D = self._auto_shift()

        M_reg = M_sym + eps * D

        # --- Before / after diagnostics ---
        report_before = self.check()
        report_after = CovarianceMatrix(M_reg, tol=self.tol).check()

        result = RegularizationResult(
            matrix_original=self._M.copy(),
            matrix_regularized=M_reg,
            eps_applied=eps,
            min_eigenvalue_before=min_eig,
            min_eigenvalue_after=float(np.linalg.eigvalsh(M_reg).min()),
            report_before=report_before,
            report_after=report_after,
        )

        if not result.is_success:
            raise RuntimeError(
                f"Regularization failed ― matrix remains invalid after adding ε={eps:.4g}.\n"
                f"{report_after}"
            )

        return result

    def regularized(self, eps: float | None = None) -> np.ndarray:
        """
        Shortcut to :meth:`regularize` — returns the corrected matrix directly.

        Parameters
        ----------
        eps : float, optional
            Regularisation value. If ``None``, computed automatically.

        Returns
        -------
        np.ndarray
            Regularised matrix, see :meth:`regularize`.
            If the matrix is already valid, returns a symmetrised copy without modification (ε = 0).
        """
        return self.regularize(eps=eps).matrix_regularized


@dataclass
class RegularizationResult:
    """
    Regularisation result of a Tikhonov regularisation on a covariance matrix.

    Attributes
    ----------
    matrix_original : np.ndarray
        Original matrix before regularisation.
    matrix_regularized : np.ndarray
        Matrix after regularisation: ``(M + M.T)/2 + ε * D``.
    eps_applied : float
        Value of ε, relative to each variance unless it was given by the caller.
    min_eigenvalue_before : float
        Smallest eigenvalue before regularisation.
    min_eigenvalue_after : float
        Smallest eigenvalue after regularisation.
    report_before : DiagnosticReport
        Diagnostic report before regularisation.
    report_after : DiagnosticReport
        Diagnostic report after regularisation.
    """

    matrix_original: np.ndarray
    matrix_regularized: np.ndarray
    eps_applied: float
    min_eigenvalue_before: float
    min_eigenvalue_after: float
    report_before: DiagnosticReport
    report_after: DiagnosticReport

    @property
    def is_success(self) -> bool:
        """True if the regularised matrix passes the diagnostic (is_valid)."""
        return self.report_after.is_valid

    def __str__(self) -> str:
        lines = [
            "=" * 60,
            "  Regularization Report (Tikhonov  M_reg = (M+Mᵀ)/2 + ε·D)",
            "-" * 60,
            f"  ε applied          : {self.eps_applied:.6g}",
            f"  λ_min before       : {self.min_eigenvalue_before:.6g}",
            f"  λ_min after        : {self.min_eigenvalue_after:.6g}",
            f"  Success            : {'✅ Yes' if self.is_success else '❌ No'}",
            "=" * 60,
        ]
        return "\n".join(lines)
