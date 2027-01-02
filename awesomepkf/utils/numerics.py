"""
Numerical constants and tolerances used throughout the PKF codebase.

All floating-point computations use FLOAT_DTYPE (float64 by default).
Thresholds are defined here to ensure consistency across all modules.

Constants
---------
FLOAT_DTYPE : np.dtype
    Reference floating-point type (float64).
EPS : float
    Machine epsilon for FLOAT_DTYPE (~2.22e-16).
SQRT_EPS : float
    Square root of machine epsilon (~1.49e-8).
EPS_ABS : float
    Absolute tolerance for symmetry checks, weight validation, and PSD tests.
EPS_REL : float
    Relative tolerance for scale-dependent comparisons.
EIG_TOL_WARN : float
    Eigenvalue threshold below which a warning is issued.
    Negative eigenvalues above this level are considered numerical noise.
EIG_TOL_FAIL : float
    Eigenvalue threshold below which an error is raised.
    Negative eigenvalues below this level indicate a physically invalid matrix.
COND_WARN : float
    Condition number threshold above which a warning is issued.
COND_FAIL : float
    Condition number threshold above which regularisation is applied.
"""

import numpy as np
from scipy.linalg import LinAlgError
from scipy.linalg.lapack import dpotrf, dpotrs

__all__ = [
    "COND_FAIL",
    "COND_WARN",
    "EIG_TOL_FAIL",
    "EIG_TOL_WARN",
    "EPS",
    "EPS_ABS",
    "EPS_REL",
    "FLOAT_DTYPE",
    "SQRT_EPS",
    "additive_gap",
    "chol_psd",
    "correlation_form",
    "drop_rounding",
    "own_copies",
    "psd_tol",
    "solve_psd",
]

# ---------------------------------------------------------------------------
# Floating-point type
# ---------------------------------------------------------------------------
FLOAT_DTYPE = np.float64

# ---------------------------------------------------------------------------
# Machine precision
# ---------------------------------------------------------------------------
EPS: float = np.finfo(FLOAT_DTYPE).eps  # ~2.22e-16
SQRT_EPS: float = np.sqrt(EPS)  # ~1.49e-08

# ---------------------------------------------------------------------------
# Numerical tolerances
# ---------------------------------------------------------------------------

# Absolute tolerance — symmetry checks, weight validation, PSD tests
EPS_ABS: float = 1e-12

# Relative tolerance — scale-dependent comparisons
EPS_REL: float = 1e-6

# ---------------------------------------------------------------------------
# Eigenvalue tolerances
# ---------------------------------------------------------------------------

# Below EIG_TOL_WARN: eigenvalue is suspicious but likely numerical noise
# (covers observed values as small as ~1e-48 in strongly converged filters)
EIG_TOL_WARN: float = -EPS  # ~ -2.22e-16

# Below EIG_TOL_FAIL: eigenvalue is unambiguously negative — invalid matrix
EIG_TOL_FAIL: float = -EPS_ABS  # ~ -1e-12

# A pivot of a correlation matrix below WEAK_MIN is the rounding of a zero
WEAK_MIN: float = 10 * EPS

# ---------------------------------------------------------------------------
# Condition number thresholds
# ---------------------------------------------------------------------------

# Above COND_WARN: matrix is becoming ill-conditioned — log a warning
COND_WARN: float = 1e12

# Above COND_FAIL: matrix is critically ill-conditioned — apply regularisation
COND_FAIL: float = 1e30


# ---------------------------------------------------------------------------
# Cholesky solve for the small matrices of the time loops
# ---------------------------------------------------------------------------
# Same LAPACK calls (and so the same bits) as scipy.linalg.cho_factor / cho_solve,
# without their argument handling, which costs about ten times the factorisation
# itself on a matrix of size 1 to 12.
def cho_factor(a: np.ndarray) -> tuple[np.ndarray, bool]:
    """Cholesky factor of a real symmetric positive definite matrix, as ``(c, lower)``."""
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("array must not contain infs or NaNs")
    c, info = dpotrf(a, lower=False, clean=False)
    if info != 0:
        raise LinAlgError(f"{info}-th leading minor of the array is not positive definite")
    return c, False


def cho_solve(c_and_lower: tuple[np.ndarray, bool], b: np.ndarray) -> np.ndarray:
    """Solve ``a x = b`` from the factor returned by :func:`cho_factor`."""
    c, lower = c_and_lower
    b = np.asarray(b, dtype=float)
    if not np.isfinite(b).all():
        raise ValueError("array must not contain infs or NaNs")
    x, info = dpotrs(c, b, lower=lower)
    if info != 0:
        raise ValueError(f"illegal value in argument {-info} of potrs")
    return x


# ---------------------------------------------------------------------------
# Positive semi-definite matrices, independently of the units of each variable
# ---------------------------------------------------------------------------
def psd_tol(n: int) -> float:
    """Eigenvalues of an ``n x n`` correlation matrix within ``± psd_tol(n)`` are zero up to rounding."""
    return 100 * n * EPS


def drop_rounding(P: np.ndarray, ref: np.ndarray, floor: float = EPS) -> np.ndarray:
    """Repair a ``P`` that rounding made indefinite; any other ``P`` is returned as it is.

    ``ref`` holds the variances ``P`` was computed from (the predicted ones for an updated
    covariance), which set the size of its rounding. If ``P`` has no Cholesky factor and its
    eigenvalues, in units of ``ref``, are not clearly negative, they are raised to ``floor``.
    A filter must not round a variance to 0: it would take a small real variance for 0 and
    ignore all later data. For a noise covariance, ``floor=0`` keeps the exact zeros.
    """
    try:
        np.linalg.cholesky(P)
        return P
    except LinAlgError:
        s = np.sqrt(np.maximum(ref, 0.0))
        t = np.where(s > 0.0, s, 1.0)
        C = P / t / t[:, None]
        if not np.isfinite(C).all():
            return P
        w, V = np.linalg.eigh(0.5 * (C + C.T))
        if w[0] < -psd_tol(len(P)):
            return P
        return (V * np.maximum(w, floor)) @ V.T * s * s[:, None]


def correlation_form(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(C, s)`` with ``P = C * outer(s, s)``: ``C`` has the signs of ``P`` and no units.

    ``s`` holds the standard deviations. A component whose variance is not positive, or is
    1e26 times smaller than the largest (the square of a rounding error), takes the scale of
    the largest entry of ``P``: it is then zero in ``C``.
    """
    P = 0.5 * (P + P.T)
    d = P.diagonal()
    floor = 1e-26 * d.max()
    if d.min() <= max(floor, 0.0):
        d = np.where(d > max(floor, 0.0), d, np.abs(P).max() or 1.0)
    s = np.sqrt(d)
    return P / s / s[:, None], s


def _psd_eigh(P: np.ndarray, slack: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(s, w, V)`` with ``P = S V diag(w) V^T S``, ``S = diag(s)``, and ``w`` clearly positive.

    The eigenvalues of the correlation form that are 0 up to rounding are left out, and so
    are the variances that are rounding of the largest one if the matrix needs it. Raises
    ``LinAlgError`` if ``P`` is not positive semi-definite (an eigenvalue down to ``-slack``
    is accepted and left out), or not finite.
    """
    if not np.isfinite(P).all():
        raise LinAlgError("matrix must not contain infs or NaNs")
    tol = psd_tol(len(P))
    C, s = correlation_form(P)
    w, V = np.linalg.eigh(C)
    if not w[0] >= -max(tol, slack):
        d = P.diagonal()
        floor = tol * d.max()
        keep = np.abs(d) > floor
        if np.any(P[~keep] ** 2 > 4 * floor * np.maximum(d, floor)):  # a covariance without variance
            raise LinAlgError("matrix is not positive semi-definite")
        C, s = correlation_form(np.where(np.outer(keep, keep), P, 0.0))
        w, V = np.linalg.eigh(C)
        if not w[0] >= -max(tol, slack):
            raise LinAlgError("matrix is not positive semi-definite")
    return s, w[w > tol], V[:, w > tol]


def chol_psd(P: np.ndarray) -> np.ndarray:
    """Lower ``L`` with ``L L^T = P`` for a positive semi-definite ``P``, singular or not.

    Raises ``LinAlgError`` if an eigenvalue of its correlation form is below -1e-6. The
    variances that are rounding of the largest one (100 n times the machine precision) count
    as 0, but only if ``P`` is refused otherwise.
    """
    try:
        L = np.linalg.cholesky(P)
        if not np.isfinite(L).all():  # OpenBLAS returns NaN without an error
            raise LinAlgError("matrix must not contain infs or NaNs")
        return L
    except LinAlgError:
        # the filters have checked P against the variances it came from, which can be far larger
        s, w, V = _psd_eigh(P, slack=1e-6)
        R = np.linalg.qr((V * np.sqrt(w)).T, mode="r")
        L = np.zeros_like(P)
        L[:, : len(w)] = s[:, None] * R.T * np.where(R.diagonal() < 0.0, -1.0, 1.0)
        L[P.diagonal() <= 0.0] = 0.0  # known exactly: no rounding of the eigenvectors there
        return L


def solve_psd(P: np.ndarray, B: np.ndarray, mean: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
    """Solve ``P X = B`` for a positive semi-definite ``P``: ``(X, weak)``.

    The Cholesky solution is returned whenever there is a factor. Otherwise ``P`` is singular
    up to rounding and ``X`` is the pseudo-inverse solution, exact when the columns of ``B``
    are in the range of ``P``, as in a Gaussian gain. ``weak`` is ``True`` when a direction
    that was used has less than 1e-11 of the variance of its components, without being at
    the level of the machine precision (a singular ``P``): ``X`` is inaccurate along it.
    Raises ``LinAlgError`` if ``P`` is indefinite, ``ValueError`` if an entry is not finite.

    ``mean``, for a ``P`` computed from sigma points: a component whose standard deviation is
    the rounding of its mean is known exactly and left out.
    """
    if mean is not None:
        known = P.diagonal() <= (100 * EPS * mean.ravel()) ** 2
        if known.any():
            P, B = np.where(known | known[:, None], 0.0, P), np.where(known[:, None], 0.0, B)
    try:
        factor = cho_factor(P)
        # share of each variance that the previous components leave unexplained
        left = factor[0].diagonal() ** 2 / P.diagonal()
        return cho_solve(factor, B), bool(((left < 1e-11) & (left > WEAK_MIN)).any())
    except LinAlgError:
        s, w, V = _psd_eigh(P)
        return V @ (V.T @ (B / s[:, None]) / w[:, None]) / s[:, None], bool((w < 1e-11).any())


# ---------------------------------------------------------------------------
# Additive noise
# ---------------------------------------------------------------------------
def additive_gap(fun, mean: np.ndarray, sd: np.ndarray, sd_noise: np.ndarray, spread: np.ndarray) -> float | None:
    """How far ``fun(v, e)`` is from ``fun(v, 0) + e``, relative to ``e``; 0 if within rounding.

    The worst component counts, each in its own units. Tested at 6 points ``v`` around
    ``mean`` at the scale of the prior (``sd``) and at 6 wider ones, at the larger of ``sd``
    and ``spread``: a sharp prior must not hide a noise that is additive at its mean only.
    ``mean`` itself is not a scale: it depends on the origin of the units. Points where ``fun`` cannot be
    evaluated are skipped; ``None`` if it cannot be evaluated at any. The draws come from a
    private generator. All vectors are columns.
    """
    rng = np.random.default_rng(0)
    wide = np.maximum(sd, spread)
    signs = (-1.0) ** np.arange(len(mean))[:, None]
    worst = None
    for i in range(12):
        v = mean + (0.5 * sd if i < 6 else wide) * rng.standard_normal(mean.shape)
        e = sd_noise * rng.standard_normal(sd_noise.shape)
        try:
            with np.errstate(all="ignore"):
                full, free = fun(v, e), fun(v, np.zeros_like(e))
                gap = np.abs(full - free - e)
                # what the rounding of v does to fun, in the units of its output
                moved = sum(np.abs(fun(v * (1 + 8 * EPS * u), 0.0 * e) - free) for u in (1.0, signs))
        except Exception:  # v is outside the domain of the model
            continue
        size = np.abs(full)
        if not np.isfinite(gap + size + moved).all():
            continue
        rounding = 64 * EPS * size + 4 * moved
        e = np.abs(e)
        rel = np.where(gap <= rounding, 0.0, gap / (e + rounding + 1e-300))
        worst = max(worst or 0.0, float(rel.max()))
    return worst


def own_copies(*arrays: np.ndarray | None) -> tuple[np.ndarray | None, ...]:
    """
    Copies to hand to the caller of a filter or a smoother: editing an output in
    place must change neither the history nor the next step. ``None`` stays ``None``.
    """
    return tuple(None if a is None else a.copy() for a in arrays)
