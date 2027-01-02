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
A pairwise Kalman filter and an RTS backward pass on arrays (``_e_step``) give, per
step ``n``, the same moments as ``Linear_PKS(method="RTS")``:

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
from scipy.linalg import solve_discrete_lyapunov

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


def _observations(data, dim_y: int, caller: str) -> np.ndarray:
    """The observed ``y`` of ``(k, x, y)`` triples as an ``(R, dim_y)`` array."""
    try:
        Y = np.array([np.asarray(rec[2], dtype=float).reshape(dim_y) for rec in data])
    except ValueError as exc:
        raise ParamError(f"{caller}: each y must have dim_y = {dim_y} values ({exc}).") from exc
    if len(Y) < 2:
        raise ParamError(f"EM needs at least 2 time steps (got {len(Y)}).")
    if np.isnan(Y).any():
        raise ParamError(f"{caller}: missing observations (NaN in y) are not supported.")
    if np.isinf(Y).any():
        raise ParamError(f"{caller}: infinite value in y.")
    return Y


def _settled(P_new: np.ndarray, P: np.ndarray) -> bool:
    """Whether two successive covariances are equal to rounding, each variable in its own units."""
    sd = np.sqrt(np.abs(np.diag(P_new)))
    return bool((np.abs(P_new - P) <= 1e-15 * np.outer(sd, sd)).all())


def _conditioned(P, G):
    """Covariance of ``x - G y`` from that of ``(x, y)``: symmetric, with no difference of terms."""
    W = np.hstack([np.eye(len(G)), -G])
    P = W @ P @ W.T
    return 0.5 * (P + P.T)


def _filter(Y, A, Q, mz0, Pz0, dim_x):
    """Pairwise Kalman filter on a full record: ``(m, Ps, loglik)``.

    ``m`` holds the means of ``x_n | y_{0:n}``, shape ``(R, dim_x)``. ``Ps`` lists their
    covariances up to the step where they stop changing: the last one holds for the rest of
    the record. They do not depend on the data, so the steps left are a recursion on the
    mean with a constant gain. ``loglik`` leaves out the prior term of ``y_0``, which does
    not depend on ``A`` or ``Q``. Raises ``LinAlgError`` if an innovation covariance is not
    positive definite.
    """
    dx, R = dim_x, len(Y)
    A_x = A[:, :dx]
    C = Y[:-1] @ A[:, dx:].T                         # part of the predicted mean that y_n gives
    m0, P0 = np.asarray(mz0, dtype=float).ravel(), np.asarray(Pz0, dtype=float)
    m = np.empty((R, dx))
    G = P0[:dx, dx:] @ np.linalg.inv(P0[dx:, dx:])   # condition the prior on y_0
    m[0] = m0[:dx] + G @ (Y[0] - m0[dx:])
    Ps = [_conditioned(P0, G)]
    quad = logdet = 0.0
    n, settled = 1, False
    while n < R and not settled:
        Pp = A_x @ Ps[-1] @ A_x.T + Q
        c = np.linalg.cholesky(Pp[dx:, dx:])
        S_inv = np.linalg.inv(c)
        S_inv = S_inv.T @ S_inv
        G = Pp[:dx, dx:] @ S_inv
        P = _conditioned(Pp, G)
        step_logdet = 2.0 * float(np.log(np.diag(c)).sum())
        settled = _settled(P, Ps[-1])
        Ps.append(P)
        mp = A_x @ m[n - 1] + C[n - 1]
        r = Y[n] - mp[dx:]
        quad += r @ S_inv @ r
        logdet += step_logdet
        m[n] = mp[:dx] + G @ r
        n += 1
    if n < R:                                        # constant gain
        F = A_x[:dx] - G @ A_x[dx:]
        r = Y[n:] - C[n - 1:, dx:]                   # innovation without A_yx m_{k-1}
        b = C[n - 1:, :dx] + r @ G.T
        for k in range(n, R):
            m[k] = F @ m[k - 1] + b[k - n]
        r = r - m[n - 1:-1] @ A_x[dx:].T
        quad += np.einsum("ni,ij,nj->", r, S_inv, r)
        logdet += (R - n) * step_logdet
    return m, Ps, -0.5 * ((R - 1) * Y.shape[1] * np.log(2.0 * np.pi) + logdet + quad)


def _e_step(Y, A, Q, mz0, Pz0, dim_x):
    """Moments of the hidden ``x`` given the whole record: ``(xs, Ps, Ms, loglik)``.

    Smoothed means ``(R, dim_x)``, covariances ``(R, dim_x, dim_x)`` and lag-one covariances
    ``Ms[n] = Cov(X_{n+1}, X_n | y)``, for ``n < R - 1``: what the RTS pass of ``Linear_PKS``
    gives, from arrays. The backward recursion is
    ``x_n | z_{n+1}, y_{0:n} ~ N(m_n + J_n (z_{n+1} - zp_{n+1}), V_n)``.
    """
    dx, R = dim_x, len(Y)
    A_x = A[:, :dx]
    with np.errstate(all="ignore"):                  # a diverging iterate is caught below
        try:
            m, Ps, loglik = _filter(Y, A, Q, mz0, Pz0, dx)
            P = np.array(Ps[: R - 1])                # one per step, until they settle
            PAt = P @ A_x.T
            J = np.linalg.solve(A_x @ PAt + Q, PAt.transpose(0, 2, 1)).transpose(0, 2, 1)
        except np.linalg.LinAlgError as exc:
            raise NumericalError(
                "The covariance of y_0 is singular, or an innovation covariance S is not "
                "positive-definite, in the E-step.",
                matrix_name="Skp1",
            ) from exc
        W = np.eye(dx) - J @ A_x
        V = W @ P @ W.transpose(0, 2, 1) + J @ Q @ J.transpose(0, 2, 1)
        last = len(J) - 1                            # J and V are constant from this step on
        J_n = J[np.minimum(np.arange(R - 1), last)]
        zp = m[:-1] @ A_x.T + Y[:-1] @ A[:, dx:].T
        known = np.hstack([np.zeros((R - 1, dx)), Y[1:]]) - zp
        c = m[:-1] + np.einsum("nij,nj->ni", J_n, known)

        xs, Ps_s, Ms = m.copy(), np.empty((R, dx, dx)), np.empty((R - 1, dx, dx))
        Ps_s[-1] = Ps[-1]
        settled = False
        for n in range(R - 2, -1, -1):
            Jx = J_n[n, :, :dx]
            xs[n] = c[n] + Jx @ xs[n + 1]
            if settled and n >= last:
                Ms[n], Ps_s[n] = Ms[n + 1], Ps_s[n + 1]
                continue
            Ms[n] = Ps_s[n + 1] @ Jx.T
            Ps_s[n] = V[min(n, last)] + Jx @ Ms[n]
            settled = _settled(Ps_s[n], Ps_s[n + 1])
    if not (np.isfinite(loglik) and np.isfinite(xs).all() and np.isfinite(Ps_s).all()):
        raise NumericalError("The E-step gives values that are not finite.")
    return xs, Ps_s, Ms, float(loglik)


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
        Not used: nothing is random here. Kept for compatibility.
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
    dim_x, dim_y = int(param.dim_x), int(param.dim_y)
    dim_xy = dim_x + dim_y
    Y = _observations(data, dim_y, "estimate_noise_em")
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
        # ---- E-step with the current Q ----
        _linear_param(dim_x, dim_y, A, Q, mz0, Pz0)  # refuses an invalid iterate
        xs, Ps, Ms, ll = _e_step(Y, A, Q, mz0, Pz0, dim_x)
        loglik.append(ll)

        # ---- M-step: mean residuals, then the covariance of x around its mean ----
        Z = np.hstack([xs, Y])
        E = Z[1:] - Z[:-1] @ A.T
        A_x = A[:, :dim_x]
        cross = np.zeros((dim_xy, dim_xy))
        cross[:, :dim_x] = A_x @ Ms.sum(axis=0).T            # A Σ_n Cov(Z_n, Z_{n+1})
        Q_new = E.T @ E + A_x @ Ps[:-1].sum(axis=0) @ A_x.T - cross - cross.T
        Q_new[:dim_x, :dim_x] += Ps[1:].sum(axis=0)
        Q_new = Q_new / len(E)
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
