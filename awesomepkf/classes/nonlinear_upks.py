"""
####################################################################
Unscented Pairwise Kalman Smoother (UPKS) — RTS-pairwise smoother on
top of the Unscented Pairwise Kalman Filter (UPKF).
####################################################################
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
from scipy.linalg import LinAlgError

from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.utils.display import rich_show_fields
from awesomepkf.utils.exceptions import CovarianceError, FilterError
from awesomepkf.utils.numerics import own_copies, solve_psd

# NOTE: ParamError, InvertibilityError, NumericalError and StepValidationError
# may propagate from the inherited forward pass.

logger = logging.getLogger(__name__)

__all__ = ["NonLinear_UPKS"]


class NonLinear_UPKS(NonLinear_UPKF):
    """
    Unscented Pairwise Kalman Smoother (UPKS).

    Two-pass smoother extending :class:`NonLinear_UPKF`. The forward
    pass is the standard UPKF (sigma-point propagation around the
    filtered state). The backward pass mirrors the linear PKS recursion
    with **sigma-point computed** cross-covariance and predicted joint
    covariance replacing their analytical-Jacobian counterparts of the
    EPKS.

    These moments are kept by the forward pass, which draws the points at the
    augmented mean ``(X_{n|n}, 0_{noise})`` and augmented covariance
    ``diag(P^{xx}_{n|n}, mQ)``. The pairwise
    observation ``y_n`` is inserted between the state and the noise
    components before evaluating ``g``.

    The smoothing gain is

    .. math::

        G_n \\;=\\; \\mathrm{Cov}(X_n, Z_{n+1} \\mid y_{1:n})\\,
                    (P^{ZZ}_{n+1|n})^{-1}
        \\;\\in\\; \\RR^{p \\times (p+q)},

    with both factors estimated from sigma points. The two covariance
    update forms — standard and Joseph — are available via the
    ``joseph`` flag, identical to :class:`Linear_PKS` and
    :class:`NonLinear_EPKS`.

    Parameters
    ----------
    param : ParamLinear | ParamNonLinear
    sigmaSet : str
        Key of the sigma-point set in :attr:`SigmaPointsSet.registry`
        (e.g. ``"wan2000"``, ``"cpkf"``, ``"lerner2002"``, ``"ito2000"``).
        Forwarded to :class:`NonLinear_UPKF`.
    sKey : int, optional
    verbose : int, optional
    joseph : bool, optional
        If ``True``, use the Joseph form of the covariance update.
        Empirically equivalent to the standard form to ``~1e-10`` on the
        test fixtures.

    Cost
    ----
    The backward pass adds one Cholesky of size ``dim_x + dim_y`` per step and no
    call to ``param.g``.

    History schema additions
    ------------------------
    Each forward record is augmented with three keys by the backward
    pass: ``Xkp1_smooth`` of shape ``(dim_x, 1)``, ``PXXkp1_smooth`` of
    shape ``(dim_x, dim_x)``, and ``Gk_smooth`` of shape
    ``(dim_x, dim_xy)``. At the terminal step ``n = N`` the smoothing
    gain is undefined; a zero matrix of the correct shape is stored as
    a placeholder. All three fields are written via the public
    :meth:`HistoryTracker.update_record` API.
    """

    def __init__(
        self,
        param: ParamLinear | ParamNonLinear,
        sigmaSet: str,
        sKey: int | None = None,
        verbose: int = 0,
        joseph: bool = False,
    ) -> None:
        super().__init__(param, sigmaSet, sKey, verbose)
        self.joseph: bool = joseph

    # ------------------------------------------------------------------
    # Smoother
    # ------------------------------------------------------------------

    def process_smoother(
        self,
        N: int | None = None,
        data_generator: Iterator[tuple[int, np.ndarray, np.ndarray]] | None = None,
    ) -> Iterator[
        tuple[
            int,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ]:
        """
        Run the UPKS as a generator.

        First exhausts the UPKF forward (populating :attr:`history`),
        then performs the backward sigma-point RTS recursion in place
        via :meth:`HistoryTracker.update_record`, and yields the
        augmented tuples in chronological order.

        Yields
        ------
        k, x_true, y_observed, X_predict, X_update, X_smooth

        Raises
        ------
        ParamError
            From ``_validate_N`` (forward).
        InvertibilityError
            Propagated from the forward UPKF.
        CovarianceError
            (a) from forward covariance checks; (b) from backward
            Cholesky failure of :math:`P^{ZZ}_{n+1|n}`; (c) from PSD
            violation of :math:`P^{xx}_{n|N}`.
        StepValidationError, NumericalError, FilterError
            Propagated from the forward pass or raised on a defensive
            empty-history guard.
        """
        # 1) Forward pass — drains UPKF into self.history
        predictions = self._forward_pass(N, data_generator)

        N_records: int = len(self.history)
        if N_records == 0:
            raise FilterError("NonLinear_UPKS: forward pass yielded no records.")

        logger.info(
            "NonLinear_UPKS backward pass starting (N_records=%d, joseph=%s).",
            N_records,
            self.joseph,
        )

        # Terminal step initialisation
        last_idx = N_records - 1
        last = self.history[last_idx]
        self.history.update_record(
            last_idx,
            Xkp1_smooth=last["Xkp1_update"].copy(),
            PXXkp1_smooth=last["PXXkp1_update"].copy(),
            Gk_smooth=np.zeros((self.dim_x, self.dim_xy)),
        )

        P_zz_smooth = self.zeros_dim_xy_xy.copy()
        delta_Z = self.zeros_dim_xy_1.copy()

        if self.joseph:
            dim_jnt: int = self.dim_x + self.dim_xy
            Omega = np.zeros((dim_jnt, dim_jnt))
            J = np.zeros((self.dim_x, dim_jnt))
            J[: self.dim_x, : self.dim_x] = self.eye_dim_x

        weak_steps = 0
        for i in range(N_records - 2, -1, -1):
            cur = self.history[i]
            nxt = self.history[i + 1]

            Xf_n: np.ndarray = cur["Xkp1_update"]
            Pf_n: np.ndarray = cur["PXXkp1_update"]

            Xs_npo: np.ndarray = nxt["Xkp1_smooth"]
            Ps_npo: np.ndarray = nxt["PXXkp1_smooth"]
            Ynpo: np.ndarray = nxt["ykp1"]  # y_{n+1}

            # Predicted joint mean and covariance, and Cov(X_n, Z_{n+1} | y_{1:n}),
            # kept by the forward pass
            Zhat_npo, P_zz_npo, cross_X = predictions[i]

            # Smoothing gain
            try:
                GnT, weak = solve_psd(P_zz_npo, cross_X.T, Zhat_npo)
                Gn: np.ndarray = GnT.T
                weak_steps += weak
            except (LinAlgError, ValueError) as e:
                raise CovarianceError(
                    f"Step {cur['k']}: Cholesky factorisation failed for "
                    f"PZZkp1_predict in UPKS backward pass.",
                    matrix_name="PZZkp1_predict",
                    step=cur["k"],
                ) from e

            # Mean update — uses the Zhat of the sigma points to stay
            # self-consistent with the cross-covariance diffs.
            #     delta_Z = (X_{n+1|N} - Xhat_{n+1|n}^bw ; y_{n+1} - Yhat_{n+1|n}^bw)
            delta_Z[: self.dim_x] = Xs_npo - Zhat_npo[: self.dim_x]
            delta_Z[self.dim_x :] = Ynpo - Zhat_npo[self.dim_x :]
            Xs_n: np.ndarray = Xf_n + Gn @ delta_Z

            # Covariance update
            if self.joseph:
                Omega[: self.dim_x, : self.dim_x] = Pf_n
                Omega[: self.dim_x, self.dim_x :] = cross_X
                Omega[self.dim_x :, : self.dim_x] = cross_X.T
                Omega[self.dim_x :, self.dim_x :] = P_zz_npo
                J[:, self.dim_x :] = -Gn
                Gn_x: np.ndarray = Gn[:, : self.dim_x]
                Ps_n: np.ndarray = J @ Omega @ J.T + Gn_x @ Ps_npo @ Gn_x.T
            else:
                P_zz_smooth[: self.dim_x, : self.dim_x] = Ps_npo
                Delta_P_ZZ: np.ndarray = P_zz_smooth - P_zz_npo
                Ps_n = Pf_n + Gn @ Delta_P_ZZ @ Gn.T

            Ps_n = 0.5 * (Ps_n + Ps_n.T)
            self._check_covariance(Ps_n, cur["k"], name="PXXkp1_smooth")

            self.history.update_record(
                i,
                Xkp1_smooth=Xs_n,
                PXXkp1_smooth=Ps_n,
                Gk_smooth=Gn,
            )

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Step %d: |Gn|_F=%.3g, tr(P_smooth)=%.3g, tr(P_filt)=%.3g.",
                    cur["k"],
                    float(np.linalg.norm(Gn)),
                    float(np.trace(Ps_n)),
                    float(np.trace(Pf_n)),
                )

            if self.verbose > 1:
                rich_show_fields(
                    self.history[i], title=f"UPKS smoothed step {cur['k']}"
                )

        self._warn_weak_gain(weak_steps, N_records)
        logger.info(
            "NonLinear_UPKS backward pass complete (N_records=%d).", N_records,
        )

        for entry in self.history:
            yield (
                entry["k"],
                *own_copies(
                    entry["xkp1"],
                    entry["ykp1"],
                    entry["Xkp1_predict"],
                    entry["Xkp1_update"],
                    entry["Xkp1_smooth"],
                ),
            )

    def process_N_data_smoother(
        self,
        N: int | None,
        data_generator: Iterator | None = None,
    ) -> list[
        tuple[int, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]:
        """
        Eager version of :meth:`process_smoother`. Same exception
        propagation policy as :class:`Linear_PKS.process_N_data_smoother`.
        """
        try:
            return list(self.process_smoother(N=N, data_generator=data_generator))
        except RuntimeError as e:
            raise FilterError("Unexpected runtime error in UPKS process_smoother.") from e
