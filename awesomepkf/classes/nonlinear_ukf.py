"""
####################################################################
Unscented Kalman Filter (UKF) — nonlinear, additive or not
####################################################################

Differences compared to the UPKF:
  - No pairwise structure: the state is not augmented with
    the observation.
  - Two independent sigma-point sets:
      * ``sigma_pred_set``  (dim = dim_x) for the prediction step,
      * ``sigma_upd_set``   (dim = dim_x) for the update step.
  - Q and R are **added** when the noise is additive; if not, the sigma points
    are drawn on ``[x; noise]`` (augmented UKF, see ``additive_noise``).
  - Process and observation noises may be correlated at the same instant
    (``M = Cov(w_{n+1}, e_{n+1})``, off-diagonal block of ``mQ``): the update
    step then corrects ``P_xy`` and ``P_yy`` (see ``process_filter``).
  - ``_fx`` and ``_hx`` encapsulate the state equation and the
    observation equation respectively; both are vectorised over
    the sigma-point axis (batch axis 0).
  - At the end of each cycle, a block (Zkp1_predict, Pkp1_predict)
    of dimension (dim_xy × dim_xy) is assembled in order to reuse
    :meth:`PKF._nextUpdating` without modification.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Generator

import numpy as np

from awesomepkf.classes.pkf import PKF
from awesomepkf.classes.sigma_points_set import SigmaPointsSet
from awesomepkf.utils.exceptions import (
    CovarianceError,
    FilterError,
    InvertibilityError,
    NumericalError,
    ParamError,
)
from awesomepkf.utils.numerics import additive_gap, correlation_form, own_copies, psd_tol, solve_psd

__all__ = ["NonLinear_UKF"]

logger = logging.getLogger(__name__)


class NonLinear_UKF(PKF):
    """
    Nonlinear Unscented Kalman Filter (UKF).

    Extends :class:`PKF` by implementing the standard UKF cycle:

    1. **Prediction** — sigma-points on the current state ``(x, P_xx)``,
       propagation through :meth:`_fx`, predicted covariance augmented by Q.
    2. **Update** — sigma-points on the predicted state ``(x_pred, P_xx_pred)``,
       propagation through :meth:`_hx`, innovation covariance augmented by R,
       gain computation via :meth:`PKF._nextUpdating`.

    This is the cycle for additive noise. When the noise is not additive
    (``additive_noise`` is ``False``), the sigma points are drawn on
    ``[x; noise]`` and Q, R are not added.

    Parameters
    ----------
    param : ParamLinear | ParamNonLinear
        Model parameters. Must expose:

        * ``mQ`` — process noise covariance, shape ``(dim_xy, dim_xy)``
        * ``f(x, t, dt)`` — vectorised state transition function;
        * ``h(x, u, dt)`` — vectorised observation function.

    sigmaSet : str
        Key of the sigma-point set in ``SigmaPointsSet.registry``.
    sKey : int, optional
        Random seed for reproducibility.
    verbose : int, optional
        Verbosity level (default 0).

    Raises
    ------
    ParamError
        If ``sigmaSet`` is not a known key in the registry.
    """

    _points_rounding = True

    def __init__(
        self,
        param,
        sigmaSet: str,
        sKey: int | None = None,
        verbose: int = 0,
    ) -> None:

        super().__init__(param, sKey, verbose)

        available_sigma_sets = tuple(SigmaPointsSet.registry)
        try:
            cls = SigmaPointsSet.registry[sigmaSet]
        except KeyError as e:
            raise ParamError(
                f"Unknown sigma-point set: {sigmaSet!r}. "
                f"Available: {available_sigma_sets}."
            ) from e

        if self.param.pairwiseModel:
            raise FilterError("UKF does not support pairwise models.")

        # Sigma-point set for the prediction step (state space dim_x)
        self.sigma_pred_set = cls(dim=self.dim_x, param=self.param)

        # Sigma-point set for the update step (state space dim_x)
        self.sigma_upd_set = cls(dim=self.dim_x, param=self.param)

        # Extract Q_x, R and M once — avoids slicing inside the loop.
        #
        # For linear models the noise enters as  z' = A z + B v,
        # v ~ N(0, mQ), with B = [[B_xx, 0], [B_yx, B_yy]] and B_yx = H B_xx
        # (checked by _classic_H).
        # The UKF reformulates the model as
        #   x' = f(x) + w,  w = B_xx v^x ~ N(0, Q_x)
        #   y  = H x  + e,  e = B_yy v^y ~ N(0, R)
        # where v^x and v^y may be correlated: M = Cov(w, e) = B_xx mQ_xy B_yy^T.
        #
        # Using B @ mQ @ B^T to extract R is WRONG: the [dim_x:, dim_x:] block
        # equals  B_yx mQ_xx B_yx^T + ... + B_yy mQ_yy B_yy^T, which contains
        # a H·Q_x·H^T term that is already counted in H·P_pred·H^T → double
        # counting inflates R and biases the Kalman gain.
        #
        # Correct extraction for linear models:
        #   Q_x = B_xx @ mQ_xx @ B_xx^T   (unchanged — B @ mQ @ B^T [0:, 0:] is the same)
        #   R   = B_yy @ mQ_yy @ B_yy^T   (pure obs-noise variance, no H·Q·H^T term)
        #   M   = B_xx @ mQ_xy @ B_yy^T   (process/obs cross-covariance)
        #
        # For nonlinear models B = I implicitly, so mQ is the effective covariance:
        #   Q_x = mQ_xx,  R = mQ_yy,  M = mQ_xy  (process/obs cross-covariance).
        # M is kept only when it is non-zero, so models with independent noise
        # channels follow exactly the standard (uncorrelated) UKF path.
        if hasattr(self.param, "B"):
            _B   = self.param.B
            _mQ  = self.param.mQ
            _Bxx = _B[: self.dim_x, : self.dim_x]   # process-noise input  (dim_x, dim_x)
            _Byy = _B[self.dim_x :, self.dim_x :]   # obs-noise input      (dim_y, dim_y)
            self._Q_x: np.ndarray = _Bxx @ _mQ[: self.dim_x, : self.dim_x] @ _Bxx.T
            self._R:   np.ndarray = _Byy @ _mQ[self.dim_x :, self.dim_x :] @ _Byy.T
            self._M:   np.ndarray | None = (
                _Bxx @ _mQ[: self.dim_x, self.dim_x :] @ _Byy.T
            )
        else:
            _mQ = self.param.mQ
            self._Q_x = _mQ[: self.dim_x, : self.dim_x]
            self._R   = _mQ[self.dim_x :, self.dim_x :]
            _M_nl = _mQ[: self.dim_x, self.dim_x :]
            self._M = _M_nl.copy() if np.any(_M_nl != 0.0) else None

        # The h of a linear model is the block of the couple, h(x_n) = A_yx x_n
        # with A_yx = H F. The update applies the observation matrix to x_{n+1},
        # so it needs H itself. Nonlinear models (no A) use param.h directly.
        self._H_obs: np.ndarray | None = (
            self._classic_H() if hasattr(self.param, "A") else None
        )

        self._check_additive_noise()

        # Non-additive noise: augmented UKF on [x; ξ], w = L ξ ~ N(0, mQ) with
        # L L^T = mQ (rank r; singular mQ and the t/u cross-covariance M are
        # handled exactly). f(x, t) and h(x', u) are evaluated on the same points.
        self._aug_set: SigmaPointsSet | None = None
        if self.additive_noise is False:
            C, s = correlation_form(np.asarray(self.param.mQ, dtype=float))
            lam, V = np.linalg.eigh(C)
            keep = lam > psd_tol(len(lam))
            self._L_noise: np.ndarray = s[:, None] * V[:, keep] * np.sqrt(lam[keep])  # (dim_xy, r)
            self._aug_set = cls(dim=self.dim_x + self._L_noise.shape[1], param=self.param)

    def _classic_H(self) -> np.ndarray:
        """
        Observation matrix ``H`` of a linear model written on the couple.

        The classic model ``x' = F x + w``, ``y' = H x' + e`` has
        ``A = [[F, 0], [H F, 0]]`` and ``B = [[B_xx, 0], [H B_xx, B_yy]]``, so
        ``H [F, B_xx] = [A_yx, B_yx]``. ``H = A_yx inv(F)`` solves it when ``F``
        is regular; otherwise (e.g. a state that holds a lagged copy) the whole
        system is solved by least squares.

        Raises
        ------
        ParamError
            If no ``H`` solves the system: the model has no classic form.
        """
        dx, A, B = self.dim_x, self.param.A, self.param.B
        known = np.hstack([A[:dx, :dx], B[:dx, :dx]])
        target = np.hstack([A[dx:, :dx], B[dx:, :dx]])

        def solves(H: np.ndarray) -> bool:
            scale = (np.abs(H) @ np.abs(known) + np.abs(target)).max(axis=1, keepdims=True)
            return bool(np.all(np.abs(H @ known - target) <= 1e-9 * scale))

        if not (A[:, dx:].any() or B[:dx, dx:].any()):
            try:
                H = A[dx:, :dx] @ np.linalg.inv(A[:dx, :dx])
                if solves(H):
                    return H
            except np.linalg.LinAlgError:
                pass
            H = np.linalg.lstsq(known.T, target.T, rcond=None)[0].T
            if solves(H):
                return H
        raise ParamError(
            f"{self.__class__.__name__}: this linear model has no classic form "
            "x' = F x + w, y' = H x' + e. Use Linear_PKF or Linear_PKS (exact)."
        )

    def _augmented_points(self, x_upd: np.ndarray, P_upd: np.ndarray):
        """Sigma points of ``[x; ξ] ~ N([x_upd; 0], blkdiag(P_upd, I))``, as ``(x, noise, f(x, t))``
        with ``noise = [t; u] = L ξ``."""
        dx, r = self.dim_x, self._L_noise.shape[1]
        mean = np.zeros((dx + r, 1))
        mean[:dx] = x_upd
        cov = np.eye(dx + r)
        cov[:dx, :dx] = P_upd
        pts = np.array(self._aug_set._sigma_point(mean, cov))  # (n, dx + r, 1)
        noise = np.einsum("ij,njk->nik", self._L_noise, pts[:, dx:])  # (n, dim_xy, 1)
        return pts[:, :dx], noise, self.param.f(pts[:, :dx], noise[:, :dx], self.dt)

    def _augmented_moments(self, x_upd: np.ndarray, P_upd: np.ndarray):
        """
        Predicted moments for non-additive noise (augmented UKF).

        ``x' = f(x, t)`` and ``y = h(x', u)`` on the points of
        :meth:`_augmented_points`: no ``Q`` / ``R`` is added, and ``Cov(t, u) = M``
        is carried by ``L``.

        Returns
        -------
        tuple
            ``(x_pred, P_xx_pred, y_pred, P_yy, P_xy)``.
        """
        pts, noise, sx = self._augmented_points(x_upd, P_upd)  # sx: (n, dx, 1)
        sy = self.param.h(sx, noise[:, self.dim_x :], self.dt)  # (n, dy, 1)
        Wm, Wc = self._aug_set.Wm, self._aug_set.Wc
        x_pred = np.sum(Wm[:, None, None] * sx, axis=0)
        y_pred = np.sum(Wm[:, None, None] * sy, axis=0)
        dxs, dys = sx - x_pred, sy - y_pred
        if self._predictions is not None:  # with Cov(X_n, X_{n+1})
            self._predictions.append((x_pred, np.einsum("i,ijk,ilk->jl", Wc, pts - x_upd, dxs)))
        P_xx = np.einsum("i,ijk,ilk->jl", Wc, dxs, dxs)
        P_yy = np.einsum("i,ijk,ilk->jl", Wc, dys, dys)
        P_xy = np.einsum("i,ijk,ilk->jl", Wc, dxs, dys)
        return x_pred, 0.5 * (P_xx + P_xx.T), y_pred, 0.5 * (P_yy + P_yy.T), P_xy

    def _check_additive_noise(self) -> None:
        """Detect whether the noise enters f and h additively.

        The prediction evaluates ``f(σ, 0)`` and adds ``Q``, the update evaluates
        ``h(σ, 0)`` and adds ``R``: this is the UKF of the model only when
        ``f(x, t) = f(x, 0) + t`` and ``h(x, u) = h(x, 0) + u``. This is tested
        numerically at a few points around the prior mean; on failure (e.g. a
        multiplicative term ``(1 + x²) t``) :attr:`additive_noise` is ``False``
        and the filter switches to the augmented UKF (:meth:`_augmented_moments`). Linear parameters (``B`` available)
        are reduced to additive form above and are not tested (``None``); so is a
        model whose f or h cannot be evaluated at the test points.
        """
        self.additive_noise: bool | None = None
        if hasattr(self.param, "B"):
            return
        dx = self.dim_x
        m0 = np.reshape(self.param.mz0, (-1, 1))[:dx]
        sd_x = np.sqrt(np.abs(np.diag(self.param.Pz0)))[:dx, None]
        sd_w = np.sqrt(np.abs(np.diag(self.param.mQ)))[:, None]
        gaps = [
            additive_gap(lambda x, e, fun=fun: fun(x, e, self.dt), m0, sd_x, sd_e, spread=3 * sd_w[:dx])
            for fun, sd_e in ((self.param.f, sd_w[:dx]), (self.param.h, sd_w[dx:]))
        ]
        if None in gaps:
            self.additive_noise = False
            logger.warning(
                "%s: f or h cannot be evaluated around the prior mean, so the noise is not "
                "known to be additive: augmented UKF on [x; noise], right in both cases.",
                self.__class__.__name__,
            )
            return
        worst = max(gaps)
        self.additive_noise = worst <= 1e-9
        if not self.additive_noise:
            logger.info(
                "%s: the noise is not additive in f or h (relative gap %.1e): "
                "augmented UKF on [x; noise].",
                self.__class__.__name__,
                worst,
            )

    # ------------------------------------------------------------------
    # Main filter loop
    # ------------------------------------------------------------------

    def process_filter(
        self,
        N: int | None = None,
        data_generator: Generator[tuple[int, np.ndarray, np.ndarray], None, None] | None = None,
    ) -> Generator[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Runs the UKF filter as a generator.

        Parameters
        ----------
        N : int, optional
            Maximum number of time steps. If ``None``, runs until the data
            generator is exhausted.
        data_generator : Generator, optional
            External data generator. If ``None``, the internal generator
            is used.

        Yields
        ------
        k : int
            Current time index.
        x_true : np.ndarray or None
            Ground truth at time ``k``.
        y_observed : np.ndarray
            Observation at time ``k``.
        X_predict : np.ndarray
            Prior estimate, shape ``(dim_x, 1)``.
        X_update : np.ndarray
            Posterior estimate, shape ``(dim_x, 1)``.

        Raises
        ------
        ParamError
            If ``N`` is not a strictly positive integer or ``None``.
        InvertibilityError
            If the innovation matrix ``Skp1`` is not invertible.
        NumericalError
            If the predicted covariance ``P_xx_pred`` is not valid.
        FilterError
            If an unexpected error occurs during the update.
        """

        self._validate_N(N, has_generator=data_generator is not None)
        self._reset_run_state()

        generator = (
            data_generator if data_generator is not None else self._data_generation()
        )

        # --- First estimate (Gaussian conditioning on y_0) ------------------
        step = self._firstEstimate(generator)
        if step.xkp1 is None:
            self.ground_truth = False

        yield step.k, *own_copies(step.xkp1, step.ykp1, step.Xkp1_predict, step.Xkp1_update)

        # Pre-allocation of the augmented covariance block reused at each step
        Pkp1_predict = self.zeros_dim_xy_xy.copy()

        # Zero noise vectors — allocated once at the first step
        zeros_x: np.ndarray | None = None
        zeros_y: np.ndarray | None = None

        # --- Main loop ----------------------------------------------------
        for _ in itertools.count() if N is None else range(N):

            if self._aug_set is not None:
                # Non-additive noise: augmented UKF (see _augmented_moments)
                x_pred, P_xx_pred, y_pred, P_yy, P_xy = self._augmented_moments(
                    step.Xkp1_update, step.PXXkp1_update
                )
                self._check_covariance(P_xx_pred, step.k, name="P_xx_pred")
            else:
                # ================================================================
                # PREDICTION STEP
                # ================================================================

                # Sigma-points on (x_k, P_xx_k) — dimension dim_x
                sigma_pred_list = self.sigma_pred_set._sigma_point(
                    step.Xkp1_update, step.PXXkp1_update
                )
                sigma_pred = np.array(sigma_pred_list)  # (n_sigma, dim_x, 1)
                n_sigma = sigma_pred.shape[0]

                if zeros_x is None:
                    zeros_x = np.zeros((n_sigma, self.dim_x, 1))

                # Vectorised propagation through f  →  f(σ_i)
                sigma_f = self.param.f(sigma_pred, zeros_x, self.dt)  # (n_sigma, dim_x, 1)

                # Predicted mean  x_pred = Σ Wm_i · f(σ_i)
                x_pred: np.ndarray = np.sum(
                    self.sigma_pred_set.Wm[:, None, None] * sigma_f, axis=0
                )  # (dim_x, 1)

                # Predicted covariance  P_xx_pred = Σ Wc_i · δf_i δf_iᵀ  +  Q
                diffs_f = sigma_f - x_pred  # (n_sigma, dim_x, 1)
                if self._predictions is not None:  # with Cov(X_n, X_{n+1}): Q does not enter it
                    cross = np.einsum(
                        "i,ijk,ilk->jl", self.sigma_pred_set.Wc, sigma_pred - step.Xkp1_update, diffs_f
                    )
                    self._predictions.append((x_pred, cross))
                P_xx_pred: np.ndarray = (
                    np.einsum("i,ijk,ilk->jl", self.sigma_pred_set.Wc, diffs_f, diffs_f)
                    + self._Q_x
                )  # (dim_x, dim_x)
                # Force exact symmetry — protects the downstream Cholesky.
                P_xx_pred = 0.5 * (P_xx_pred + P_xx_pred.T)

                # Validation — raises NumericalError if invalid
                self._check_covariance(P_xx_pred, step.k, name="P_xx_pred")

                # ================================================================
                # UPDATE STEP (sigma-points on the predicted state)
                # ================================================================

                # Sigma-points on (x_pred, P_xx_pred) — dimension dim_x
                sigma_upd_list = self.sigma_upd_set._sigma_point(x_pred, P_xx_pred)
                sigma_upd = np.array(sigma_upd_list)  # (n_sigma, dim_x, 1)

                # Zero auxiliary term for _hx — allocated once
                if zeros_y is None:
                    zeros_y = np.zeros((n_sigma, self.dim_y, 1))

                # Vectorised propagation through h  →  h(σ_i)
                # Linear models: apply H itself (param.h is A_yx x = H F x).
                # Nonlinear models: call param.h as usual.
                if self._H_obs is not None:
                    sigma_h = np.einsum("ij,njk->nik", self._H_obs, sigma_upd)
                else:
                    sigma_h = self.param.h(sigma_upd, zeros_y, self.dt)  # (n_sigma, dim_y, 1)

                # Predicted observation  y_pred = Σ Wm_i · h(σ_i)
                y_pred: np.ndarray = np.sum(
                    self.sigma_upd_set.Wm[:, None, None] * sigma_h, axis=0
                )  # (dim_y, 1)

                # Innovation covariance  P_yy = Σ Wc_i · δh_i δh_iᵀ  +  R
                diffs_h = sigma_h - y_pred  # (n_sigma, dim_y, 1)
                P_yy: np.ndarray = (
                    np.einsum("i,ijk,ilk->jl", self.sigma_upd_set.Wc, diffs_h, diffs_h)
                    + self._R
                )  # (dim_y, dim_y)
                # Force exact symmetry — Skp1 = P_yy is Cholesky-factored downstream.
                P_yy = 0.5 * (P_yy + P_yy.T)

                # Cross-covariance  P_xy = Σ Wc_i · δx_i δh_iᵀ
                diffs_x = sigma_upd - x_pred  # (n_sigma, dim_x, 1)
                P_xy: np.ndarray = np.einsum(
                    "i,ijk,ilk->jl", self.sigma_upd_set.Wc, diffs_x, diffs_h
                )  # (dim_x, dim_y)

                # Correction for correlated process/observation noise.
                # With x' = f(x) + w, y' = h(x') + e and M = Cov(w, e), the
                # unscented moments above treat e as independent of x':
                #   Cov(x', y') misses  Cov(x', e) = M            (exact),
                #   Cov(y')     misses  Cov(h(x'), e) + its transpose.
                # Linear models: Cov(h(x'), e) = H·M with the true H (exact).
                # Nonlinear models: statistical linearisation of h around the
                # predicted law, H ≈ Cov(h(x'), x') · P_xx_pred^{-1}, computed from
                # the unscented P_xy BEFORE M is added (exact when h is linear).
                if self._M is not None:
                    if self._H_obs is not None:
                        _H_eff = self._H_obs
                    else:
                        try:
                            try:
                                _H_eff = np.linalg.solve(P_xx_pred, P_xy).T   # (dim_y, dim_x)
                            except np.linalg.LinAlgError:  # a component known exactly
                                _H_eff = solve_psd(P_xx_pred, P_xy)[0].T
                        except (np.linalg.LinAlgError, ValueError) as e:
                            raise CovarianceError(
                                f"Step {step.k}: P_xx_pred is not positive semi-definite — "
                                "cannot linearise h for the correlated-noise correction.",
                                matrix_name="P_xx_pred",
                                step=step.k,
                            ) from e
                    P_xy = P_xy + self._M
                    _HM = _H_eff @ self._M   # (dim_y, dim_y)
                    P_yy = P_yy + _HM + _HM.T
                    P_yy = 0.5 * (P_yy + P_yy.T)

            # ================================================================
            # Assembly of the augmented block expected by _nextUpdating:
            #
            #   Zkp1_predict = [ x_pred ]   shape (dim_xy, 1)
            #                  [ y_pred ]
            #
            #   Pkp1_predict = [ P_xx_pred  P_xy ]   shape (dim_xy, dim_xy)
            #                  [ P_xy.T     P_yy ]
            # ================================================================
            Zkp1_predict: np.ndarray = np.concatenate(
                [x_pred, y_pred], axis=0
            )  # (dim_xy, 1)

            Pkp1_predict[: self.dim_x, : self.dim_x] = P_xx_pred
            Pkp1_predict[: self.dim_x, self.dim_x :] = P_xy
            Pkp1_predict[self.dim_x :, : self.dim_x] = P_xy.T
            Pkp1_predict[self.dim_x :, self.dim_x :] = P_yy

            # Consume the next observation
            try:
                new_k, new_xkp1, new_ykp1 = next(generator)
            except StopIteration:
                return  # generator exhausted — normal stop, not an error

            # Kalman update — custom exceptions propagate naturally
            try:
                step = self._nextUpdating(
                    new_k, new_xkp1, new_ykp1, Zkp1_predict, Pkp1_predict
                )
            except (InvertibilityError, NumericalError, ParamError):
                raise
            except Exception as e:
                raise FilterError(
                    f"Step {new_k}: unexpected error during update step."
                ) from e

            yield step.k, *own_copies(step.xkp1, step.ykp1, step.Xkp1_predict, step.Xkp1_update)
