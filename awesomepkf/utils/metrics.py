"""Error metrics: MSE, MAE, NEES, NIS."""

from __future__ import annotations

from typing import Any

import numpy as np

from awesomepkf.classes.matrix_diagnostics import InvertibleMatrix
from awesomepkf.classes.matrix_diagnostics.tolerances import InvertibleTolerances
from awesomepkf.utils.numerics import correlation_form

__all__ = ["compute_errors"]

_INV_TOL = InvertibleTolerances()


# ----------------------------------------------------------------------
# Quadratic forms (NEES / NIS)
# ----------------------------------------------------------------------
def _compute_quadratic_form(
    errors: np.ndarray,
    cov_list: list[np.ndarray],
) -> np.ndarray:
    """
    Compute ``e_k^T @ Cov_k^{-1} @ e_k`` for each time step ``k``.

    Steps whose covariance cannot be inverted yield ``inf`` (a filter claiming
    zero uncertainty is infinitely over-confident). Steps with non-finite
    covariance entries yield ``NaN``; the caller counts them as dropped.

    Parameters
    ----------
    errors : np.ndarray
        Array of error vectors, shape ``(N, dim)``.
    cov_list : list of np.ndarray
        List of ``N`` covariance matrices, each of shape ``(dim, dim)``.

    Returns
    -------
    np.ndarray
        Array of quadratic form values, shape ``(N,)``.
        Entries are ``NaN`` where computation was not possible.
    """
    covs = np.asarray(cov_list, dtype=float)
    N = covs.shape[0]
    # One row per step, whatever the input: (N,), (N, dim), (N, dim, 1), or an object
    # array of per-step vectors (a DataFrame column).
    errors = np.asarray(errors)
    if errors.dtype == object:
        errors = np.stack([np.asarray(e, dtype=float).ravel() for e in errors])
    errors = errors.astype(float).reshape(N, -1)
    vals = np.full(N, np.nan)

    # Fast path, all steps at once: finite and well-conditioned covariances, where
    # InvertibleMatrix cannot fail (same rule as PKF._check_invertible's fast path).
    finite = np.isfinite(covs).all(axis=(1, 2))
    fast = np.zeros(N, dtype=bool)
    if finite.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            cond = np.linalg.cond(covs[finite])
        fast[finite] = np.isfinite(cond) & (cond < _INV_TOL.condition_warn)
    if fast.any():
        e = errors[fast][:, :, None]
        vals[fast] = (e.transpose(0, 2, 1) @ np.linalg.solve(covs[fast], e))[:, 0, 0]

    # Slow path, step by step: everything else gets the full diagnostics.
    for k in np.flatnonzero(~fast):
        ek = errors[k].reshape(-1, 1)
        Pk = cov_list[k]

        if not np.all(np.isfinite(Pk)):
            continue

        # The form does not depend on the units of the variables: neither must the
        # verdict on the inverse. Solve in units of the standard deviations.
        if np.all(np.diag(Pk) > 0.0):
            Pk, s = correlation_form(np.asarray(Pk, dtype=float))
            ek = ek / s[:, None]

        try:
            Pk_inv = InvertibleMatrix(Pk).inverse()
        except RuntimeError:
            # A covariance that cannot be inverted (e.g. P = 0 after particle
            # collapse) claims zero uncertainty: the form is infinite, not the
            # small value a pseudo-inverse would give.
            vals[k] = np.inf
            continue

        vals[k] = float((ek.T @ Pk_inv @ ek).squeeze())

    # A negative form means a covariance with a negative eigenvalue: averaged as it is,
    # it would lower the score of a broken filter.
    vals[vals < 0.0] = np.inf
    return vals


def compute_errors(
    model: Any,
    x_true: list[np.ndarray],
    x_hat: list[np.ndarray],
    P_list: list[np.ndarray],
    i_list: np.ndarray | None = None,
    S_list: list[np.ndarray] | None = None,
) -> dict:
    """
    Compute error metrics between two state sequences.

    Computes global MSE, MAE and mean NEES. If innovation sequences are
    provided, the mean NIS is also computed. For an augmented model given its
    full state ``[x; y]``, MSE / MAE / NEES score ``x`` only (the ``y`` part has
    zero error by construction), and MSE / MAE are also reported per component.

    Parameters
    ----------
    model : PKF subclass instance
        Filter model, used to access ``param.augmented``, ``dim_x``, ``dim_y``.
    x_true : list of np.ndarray
        Ground truth state vectors, each of shape ``(dim_x, 1)`` or ``(dim_x,)``.
    x_hat : list of np.ndarray
        Estimated state vectors, same shape as ``x_true``.
    P_list : list of np.ndarray
        State covariance matrices at each step, each of shape ``(dim_x, dim_x)``.
    i_list : np.ndarray, optional
        Innovation vectors stacked as ``(N, dim_y)``. Required for NIS computation.
    S_list : list of np.ndarray, optional
        Innovation covariance matrices at each step, each of shape ``(dim_y, dim_y)``.
        Required for NIS computation.

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``mse_total``          : float — global mean squared error
        - ``mae_total``          : float — global mean absolute error
        - ``nees_mean``          : float — mean NEES; ``inf`` if a covariance is singular
        - ``nees_steps_dropped`` : int — steps left out of the mean (non-finite covariance)
        - ``nis_mean``           : float or ``"na"`` — mean normalised innovation squared,
          without the first step when it holds the filters' placeholder (innovation 0,
          covariance ``I``); ``nan`` if no other step is left
        - ``nis_steps_dropped``  : int — same as above, for NIS (only when NIS is computed)
        - ``list_mses_X_and_Y``  : list[float] — per-component MSE (augmented models only)
        - ``list_maes_X_and_Y``  : list[float] — per-component MAE (augmented models only)
    """
    N = len(x_true)
    # One entry per step in every list: a shifted list would pair steps wrongly
    # (or broadcast) and return plausible numbers.
    lengths = {"x_true": N, "x_hat": len(x_hat), "P_list": len(P_list)}
    if i_list is not None:
        lengths["i_list"] = len(i_list)
    if S_list is not None:
        lengths["S_list"] = len(S_list)
    if len(set(lengths.values())) != 1:
        raise ValueError(f"compute_errors: inputs must have one entry per step, got {lengths}.")
    errors = (np.hstack(x_true).T - np.hstack(x_hat).T).reshape(N, -1)
    tab_Pk = np.stack(P_list, axis=0)

    # Augmented models carry y in the state; its error is 0 by construction and
    # its covariance block is singular. Score the true state x only.
    augmented_full = bool(model.param.augmented) and errors.shape[1] == model.dim_x
    if augmented_full:
        n_x = model.dim_x - model.dim_y
        report_y = errors[:, n_x:]
        errors, tab_Pk = errors[:, :n_x], tab_Pk[:, :n_x, :n_x]

    report: dict[str, Any] = {
        "mse_total": float(np.mean(errors**2)),
        "mae_total": float(np.mean(np.abs(errors))),
    }

    nees_all = _compute_quadratic_form(errors, tab_Pk)
    report["nees_mean"] = float(np.nanmean(nees_all))
    report["nees_steps_dropped"] = int(np.isnan(nees_all).sum())

    # Mean NIS (optional)
    if i_list is not None:
        if S_list is None:
            raise ValueError("S_list must be provided when i_list is not None.")
        i_arr, S_arr = np.asarray(i_list), np.stack(S_list, axis=0)
        # The filters have no innovation at the first step: they record i = 0, S = I.
        # Counted as a perfect prediction, it lowered the mean by a factor N / (N + 1).
        if not np.any(np.stack(i_arr[:1])) and np.array_equal(S_arr[0], np.eye(len(S_arr[0]))):
            i_arr, S_arr = i_arr[1:], S_arr[1:]
        nis_all = _compute_quadratic_form(i_arr, S_arr) if len(S_arr) else np.array([])
        # no innovation at all (a record of one step): nothing to average
        report["nis_mean"] = float(np.nanmean(nis_all)) if len(nis_all) else float("nan")
        report["nis_steps_dropped"] = int(np.isnan(nis_all).sum())
    else:
        report["nis_mean"] = "na"

    # Per-component MSE and MAE, when the full augmented state was given.
    if augmented_full:
        report["list_mses_X_and_Y"] = [report["mse_total"], float(np.mean(report_y**2))]
        report["list_maes_X_and_Y"] = [report["mae_total"], float(np.mean(np.abs(report_y)))]

    return report
