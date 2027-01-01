"""Partial EM for the linear-Gaussian pairwise model — noise covariance only.

This estimator performs **partial** maximum-likelihood estimation by EM: the
couple transition matrix ``A`` is assumed **known** (fixed), and only the joint
process-noise covariance ``Q`` is estimated.

Why "partial" / why fix ``A``
-----------------------------
Joint EM on ``(A, Q)`` of a linear-Gaussian state-space model is **not
identifiable**: any invertible change of the hidden-X coordinates ``X' = T X``
leaves the law of the observations unchanged (a gauge freedom), giving a
continuum of equivalent ``(A, Q)``. Fixing ``A`` removes that gauge, and the
M-step below is then a unique closed form (a property of the constrained
optimisation given the E-step moments).

Removing the gauge is **not** enough to identify the full joint ``Q``
---------------------------------------------------------------------
Even with ``A`` fixed and the couple observable (X reconstructible from the
Y-sequence — ``A_yx != 0`` in the scalar case, a *necessary* condition: with
``A_yx = 0`` the likelihood is exactly flat in ``Q_xx``), the law of ``Y`` leaves
``dim_x (dim_x + 1) / 2`` directions of ``Q`` free. For a stationary couple the
likelihood is exactly flat along them (up to the effect of the fixed initial law),
within the limit set by ``Q`` being PSD: ``Q_xy`` trades off against the diagonal
blocks. With X observed, or with ``Q_xx`` and ``Q_yy`` known, ``Q_xy`` is well
determined; with the blocks free and X hidden, the result depends on ``Q_init``
however large ``N`` is.

The X- and Y-noise blocks move along these directions too, so in the full model
they depend on the initialisation as well. Pass ``block_diagonal=True`` to estimate
the block-diagonal sub-model (``Q_xy = 0``). It is identified, and recovers
cleanly at modest ``N``, for ``(dim_x, dim_y)`` = (1, 1), (1, 2) and (2, 2), but
**not** when ``Y`` is too small for ``X``, e.g. (2, 1), (3, 1), (3, 2) or (4, 2):
``Q_xx`` then has more free parameters than the autocovariance of ``Y`` can fix,
and the result depends on ``Q_init``.

Model
-----
Pairwise couple ``Z = (X, Y)`` with ``X`` hidden, ``Y`` observed::

    Z_{n+1} = A Z_n + W_n,    W_n ~ N(0, Q),    Z = [X; Y]

``A`` is ``(dim_xy, dim_xy)`` (blocks ``[[A_xx, A_xy], [A_yx, A_yy]]``); the
X-block occupies indices ``[0:dim_x]``. We take the noise-injection factor
``B = I`` so ``Q`` is the effective process covariance (the case of the
``*_AQ_pairwise`` models).

E-step
------
Run the **variational** linear smoother (``method="VAR"``, the only variant that
exposes the lag-one cross-covariance ``Mk_smooth``) to get, per step ``n``:

- ``x̂_n = E[X_n | y_{1:N}]``                (``Xkp1_smooth``)
- ``P_n = Cov(X_n | y_{1:N})``              (``PXXkp1_smooth``)
- ``M_n = Cov(X_{n+1}, X_n | y_{1:N})``     (``Mk_smooth``)

Because ``Y`` is **observed**, the joint posterior moments collapse to the data
on every Y-row/column: only the X-block carries uncertainty.

M-step (unique closed form, A fixed)
------------------------------------
``Q̂ = (1/T) Σ_n E[(Z_{n+1} - A Z_n)(Z_{n+1} - A Z_n)^T | y_{1:N}]`` which is PSD
by construction. With ``ẑ_n = [x̂_n; y_n]`` and the embedding ``E_x = [I_x; 0]``::

    Σ_{n,n}   = ẑ_n ẑ_n^T   + E_x P_n     E_x^T
    Σ_{n,n+1} = ẑ_n ẑ_{n+1}^T + E_x M_n^T E_x^T
    Q̂ = (1/T) Σ_n [ Σ_{n+1,n+1} - A Σ_{n,n+1} - Σ_{n,n+1}^T A^T + A Σ_{n,n} A^T ]

Convergence is monitored by the observed-data log-likelihood (forward
innovation decomposition), which EM increases monotonically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, solve_discrete_lyapunov

from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.models.linear._amq import LinearAmQ
from awesomepkf.utils.exceptions import NumericalError, ParamError

__all__ = ["EMNoiseResult", "estimate_noise_em"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EMNoiseResult:
    """Result of :func:`estimate_noise_em`.

    Attributes
    ----------
    Q : numpy.ndarray
        Estimated joint process-noise covariance, shape ``(dim_xy, dim_xy)``,
        symmetric PSD.
    loglik : list[float]
        Observed-data log-likelihood at each iteration, computed **before** its M-step:
        the returned ``Q`` is one step ahead of ``loglik[-1]``. Monotone non-decreasing
        if EM behaves.
    n_iter : int
        Number of EM iterations performed.
    converged : bool
        Whether the stopping criterion (log-likelihood / ``Q`` change below
        ``tol``) was met before ``max_iter``.
    """

    Q: np.ndarray
    loglik: list[float]
    n_iter: int
    converged: bool


def _effective_Q_of(param) -> np.ndarray:
    """The process covariance the library uses, ``B mQ B^T`` (``mQ`` alone only if ``B = I``)."""
    B = np.asarray(param.B, dtype=float)
    return B @ np.asarray(param.mQ, dtype=float) @ B.T


def _linear_param(dim_x, dim_y, A, Q, mz0, Pz0) -> ParamLinear:
    """A consistent linear pairwise ``ParamLinear`` with transition ``A``, ``B = I``
    and process covariance ``Q`` (used as given), built through :class:`LinearAmQ`.

    ``A`` may be unstable: an EM iterate can leave the unit disc, and smoothing a finite
    record does not need a stable ``A``. The constructor refuses such an ``A``, the
    setter does not."""
    model = LinearAmQ(
        dim_x, dim_y,
        A=np.zeros((dim_x + dim_y, dim_x + dim_y)),
        mQ=np.asarray(Q, dtype=float),
        mz0=mz0, Pz0=Pz0, pairwiseModel=True,
    )
    kw = model.get_params().copy()
    kw.pop("dim_x")
    kw.pop("dim_y")
    param = ParamLinear(0, dim_x, dim_y, **kw)
    param.A = A
    return param


def _embed_xx(P_xx: np.ndarray, dim_x: int, dim_xy: int) -> np.ndarray:
    """Embed a ``(dim_x, dim_x)`` block into the X-X corner of a
    ``(dim_xy, dim_xy)`` zero matrix (the only block carrying X-uncertainty,
    since Y is observed)."""
    out = np.zeros((dim_xy, dim_xy))
    out[:dim_x, :dim_x] = P_xx
    return out


def _gaussian_loglik(history) -> float:
    """Observed-data log-likelihood from the forward innovation decomposition:
    ``Σ_n log N(i_n; 0, S_n)`` using ``ikp1`` / ``Skp1`` in the filter history.

    The first record (``k=0``) is the prior, not a one-step prediction: it
    carries placeholder ``ikp1=0`` / ``Skp1=I`` (a Q-independent constant), so it
    is skipped — the sum runs over the genuine innovations ``k=1..N``."""
    ll = 0.0
    log2pi = float(np.log(2.0 * np.pi))
    for rec in history._history[1:]:
        i = rec.get("ikp1")
        S = rec.get("Skp1")
        if i is None or S is None:
            continue
        i = np.asarray(i).reshape(-1, 1)
        S = np.asarray(S)
        try:
            cf = cho_factor(S, lower=True, check_finite=False)
        except LinAlgError as exc:
            raise NumericalError(
                "Innovation covariance S is not positive-definite while "
                "evaluating the log-likelihood.",
                matrix_name="Skp1",
            ) from exc
        logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        quad = float((i.T @ cho_solve(cf, i, check_finite=False)).item())
        ll += -0.5 * (S.shape[0] * log2pi + logdet + quad)
    return ll


def _identifiable_noise_rank(A, Q, dim_x, block_diagonal) -> tuple[int, int]:
    """``(number of parameters of Q that the law of Y fixes, number of free parameters)``.

    With ``A`` known, the law of a stationary ``Y`` is its autocovariance sequence, which is
    linear in ``Q``: the rank of that map is the number of identifiable parameters. An ``A`` that
    is not stable is scaled down first, which does not change the rank when X is observable.
    Variables are measured in units of their noise, so the rank does not depend on the units of
    the data.
    """
    dim_xy = A.shape[0]
    sd = np.sqrt(np.diag(Q))
    A = A * sd / sd[:, None]
    rho = np.abs(np.linalg.eigvals(A)).max()
    if rho > 0.99:  # the Lyapunov equation is singular on the unit circle
        A = A * (0.9 / rho)
    columns = []
    for i in range(dim_xy):
        for j in range(i, dim_xy):
            if block_diagonal and (i < dim_x) != (j < dim_x):
                continue
            E = np.zeros((dim_xy, dim_xy))
            E[i, j] = E[j, i] = 1.0
            P = solve_discrete_lyapunov(A, E)
            lags = []
            for _ in range(2 * dim_xy + 1):
                lags.append(P[dim_x:, dim_x:].ravel())
                P = A @ P
            columns.append(np.concatenate(lags))
    M = np.array(columns)
    # One row per parameter: give them the same size, so that a small noise still counts.
    size = np.linalg.norm(M, axis=1, keepdims=True)
    sv = np.linalg.svd(M / np.where(size > 1e-14 * size.max(), size, np.inf), compute_uv=False)
    return int((sv > 1e-9 * sv[0]).sum()), len(columns)


def estimate_noise_em(
    param: ParamLinear,
    data,
    *,
    Q_init: np.ndarray | None = None,
    block_diagonal: bool = False,
    max_iter: int = 200,
    tol: float = 1e-7,
    sKey: int | None = None,
    verbose: int = 0,
) -> EMNoiseResult:
    """Estimate only the joint noise covariance ``Q`` by EM, with ``A`` fixed.

    Parameters
    ----------
    param : ParamLinear
        Linear-Gaussian pairwise parameters supplying the **known** transition
        ``A`` (and ``mz0`` / ``Pz0``, kept fixed). The estimated ``Q`` is the
        effective process covariance (the E-step model uses ``B = I``).
    data : sequence of tuple
        Re-iterable sequence of ``(k, x_true_or_None, y_obs)`` triples — the
        format produced by :meth:`Linear_PKF.simulate_N_data` and consumed by
        the smoother's ``data_generator``. Only ``y_obs`` (the observed Y) is
        used; ``x_true`` is ignored (X is hidden).
    Q_init : numpy.ndarray, optional
        Initial ``(dim_xy, dim_xy)`` covariance. Defaults to the model's process
        covariance ``param.B @ param.mQ @ param.B.T``.
    block_diagonal : bool, optional
        If ``True``, constrain ``Q`` to be block-diagonal (``Q_xy = 0``): only
        the X-noise and Y-noise blocks are estimated. The full joint ``Q`` is
        effectively non-identified from the hidden state (a near-flat likelihood
        ridge; the EM endpoint tracks the initial ``Q`` rather than converging to
        the truth). The block-diagonal ``Q`` is identified when ``dim_y`` is large
        enough for ``dim_x`` (e.g. (1, 1) and (2, 2), but not (2, 1) or (3, 1);
        see the module docstring). Defaults to ``False``.
    max_iter : int
        Maximum number of EM iterations.
    tol : float
        Stop when both the relative log-likelihood increase and the relative
        ``Q`` change fall below ``tol``.
    sKey : int, optional
        Seed forwarded to the internal smoother (does not affect the linear
        E-step result; present for reproducibility/parity).
    verbose : int
        ``0`` silent, ``1`` per-iteration log-likelihood, ``2`` also ``Q``.

    Returns
    -------
    EMNoiseResult

    Raises
    ------
    ParamError
        If ``data`` is empty / malformed or ``Q_init`` has the wrong shape.
    NumericalError
        On a non-PSD intermediate covariance during the E-step or
        log-likelihood evaluation.

    Notes
    -----
    Observability (``A`` fixed + X reconstructible from Y, e.g. ``A_yx != 0`` in
    the scalar case) is *necessary*: with ``A_yx = 0`` the likelihood is flat in
    ``Q_xx``. It is not *sufficient* for the full joint ``Q`` — even when
    observable, a ``Q_xy``-dominated direction is only weakly identified (a
    near-flat ridge). ``block_diagonal=True`` removes that direction, but does not
    identify ``Q_xx`` when ``dim_y`` is too small for ``dim_x``.
    See the module docstring for the full identifiability discussion.
    """
    records = list(data)
    if len(records) < 2:
        raise ParamError("EM needs at least 2 time steps (got "
                         f"{len(records)}).")
    if any(np.isnan(np.asarray(rec[2], dtype=float)).any() for rec in records):
        raise ParamError(
            "estimate_noise_em: missing observations (NaN in y) are not "
            "supported."
        )

    dim_x, dim_y = int(param.dim_x), int(param.dim_y)
    dim_xy = dim_x + dim_y
    A = np.asarray(param.A, dtype=float)

    if Q_init is None:
        Q = _effective_Q_of(param)  # B mQ B^T, the model's process covariance
    else:
        Q = np.asarray(Q_init, dtype=float).copy()
    if Q.shape != (dim_xy, dim_xy):
        raise ParamError(
            f"Q_init must be {(dim_xy, dim_xy)}, got {Q.shape}."
        )
    Q = 0.5 * (Q + Q.T)
    if float(np.min(np.linalg.eigvalsh(Q))) <= 0.0:
        raise ParamError("Q_init must be positive-definite.")
    if block_diagonal:
        Q[:dim_x, dim_x:] = 0.0
        Q[dim_x:, :dim_x] = 0.0

    rank, n_free = _identifiable_noise_rank(A, Q, dim_x, block_diagonal)
    if rank < n_free:
        logger.warning(
            "estimate_noise_em: Y fixes only %d of the %d free parameters of Q. The likelihood is flat "
            "along the others, so the result depends on Q_init.%s",
            rank, n_free, "" if block_diagonal else " See block_diagonal=True.",
        )

    loglik: list[float] = []
    converged = False
    it = 0
    mz0 = np.asarray(param.mz0, dtype=float)
    Pz0 = np.asarray(param.Pz0, dtype=float)

    for it in range(1, max_iter + 1):
        # ---- build a smoother with the current Q, run E-step ----
        em_param = _linear_param(dim_x, dim_y, A, Q, mz0, Pz0)
        smoother = Linear_PKS(em_param, sKey=sKey, method="VAR")
        smoother.process_N_data_smoother(N=None, data_generator=iter(records))
        hist = smoother.history._history
        R = len(hist)

        ll = _gaussian_loglik(smoother.history)
        loglik.append(ll)

        # ---- assemble joint smoothed moments and the M-step numerator ----
        # ẑ_n, Cov_n (XX = P_n), Cross_n (XX = M_n^T) for n = 0..R-1.
        zhat = np.empty((R, dim_xy, 1))
        cov = [None] * R          # Cov(Z_n | Y) = embed_xx(P_n)
        cross = [None] * (R - 1)  # Cov(Z_n, Z_{n+1} | Y) = embed_xx(M_n^T)
        for n in range(R):
            rec = hist[n]
            xh = np.asarray(rec["Xkp1_smooth"]).reshape(dim_x, 1)
            y = np.asarray(rec["ykp1"]).reshape(dim_y, 1)
            zhat[n] = np.vstack([xh, y])
            cov[n] = _embed_xx(np.asarray(rec["PXXkp1_smooth"]), dim_x, dim_xy)
            if n < R - 1:
                M = np.asarray(rec["Mk_smooth"])              # Cov(X_{n+1}, X_n)
                cross[n] = _embed_xx(M.T, dim_x, dim_xy)      # Cov(X_n, X_{n+1})

        T = R - 1  # number of transitions
        Q_new = np.zeros((dim_xy, dim_xy))
        for n in range(T):
            S_nn = zhat[n] @ zhat[n].T + cov[n]
            S_npn = zhat[n] @ zhat[n + 1].T + cross[n]          # Σ_{n,n+1}
            S_pp = zhat[n + 1] @ zhat[n + 1].T + cov[n + 1]
            A_Snpn = A @ S_npn
            Q_new += S_pp - A_Snpn - A_Snpn.T + A @ S_nn @ A.T
        Q_new = Q_new / T
        Q_new = 0.5 * (Q_new + Q_new.T)  # symmetrise for numerical PSD
        if block_diagonal:
            # Constrained M-step: ML for a block-diagonal Q is just the diagonal
            # blocks of the unconstrained residual covariance (cross-block = 0).
            Q_new[:dim_x, dim_x:] = 0.0
            Q_new[dim_x:, :dim_x] = 0.0

        # ---- convergence: relative loglik increase and relative Q change ----
        dQ = float(np.linalg.norm(Q_new - Q)) / (float(np.linalg.norm(Q)) + 1e-300)
        dll = (
            abs(loglik[-1] - loglik[-2]) / (abs(loglik[-2]) + 1e-300)
            if len(loglik) >= 2 else np.inf
        )
        if verbose >= 1:
            msg = f"[EM noise] iter {it:3d}  loglik={ll:.6f}  |dQ|={dQ:.3e}"
            if verbose >= 2:
                msg += f"\n{np.array2string(Q_new, precision=4)}"
            print(msg)

        Q = Q_new
        if dQ < tol and dll < tol:
            converged = True
            break

    return EMNoiseResult(Q=Q, loglik=loglik, n_iter=it, converged=converged)
