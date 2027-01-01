"""
####################################################################
Bootstrap Particle Filter (PF) for classical (non-pairwise) models
####################################################################

Designed for models of the form:

    X_{k+1} = f(X_k, V^x_k)       V^x_k ~ N(0, Q)
    Y_{k+1} = h(X_{k+1}, V^y_k)   V^y_k ~ N(0, R)

where f and h are accessed via self.param.f and self.param.h. The observation
noise must be additive, h(x, u) = h(x, 0) + u: a warning is logged otherwise.

The proposal is the prior transition density p(x_{k+1} | x_k),
and the likelihood is p(y_{k+1} | x_{k+1}) = N(y; h(x, 0), R).

Unlike NonLinear_PPF (pairwise), this filter does NOT require M != 0.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky

from awesomepkf.classes._base_particle_filter import _BaseParticleFilter
from awesomepkf.classes.matrix_diagnostics import CovarianceMatrix, InvertibleMatrix, cholesky_eps
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.pkf import PKFStep
from awesomepkf.utils.display import rich_show_fields
from awesomepkf.utils.exceptions import (
    InvertibilityError,
    ParamError,
    StepValidationError,
)

logger = logging.getLogger(__name__)

__all__ = ["NonLinear_PF"]


class NonLinear_PF(_BaseParticleFilter):
    """Bootstrap Particle Filter for classical (non-pairwise) nonlinear models.

    Uses the prior transition density as proposal:

    .. math::

        x_i^{k+1} \\sim p(x | x_i^k) = f(x_i^k, v),\\quad v \\sim \\mathcal{N}(0, Q)

    Weights are updated with the observation likelihood:

    .. math::

        w_i \\propto p(y_{k+1} | x_i^{k+1}) = \\mathcal{N}\\!\\left(y;\\,
        h(x_i^{k+1}, 0),\\, R\\right)

    Parameters
    ----------
    param : ParamNonLinear
        Classic (non-pairwise) model parameters. Must expose ``param.f``,
        ``param.h`` and ``param.mQ`` = [[Q, M], [Mᵀ, R]]; the observation noise
        is drawn conditionally on the process noise when ``M ≠ 0``.
    n_particles : int, optional
        Number of particles. Default 300.
    resample_threshold : float, optional
        Relative ESS threshold triggering resampling, as a fraction
        of ``n_particles``. Default 0.5.
    resample_method : str, optional
        One of ``'multinomial'``, ``'systematic'``,
        ``'stratified'`` (default), ``'residual'``.
    sKey : optional
        Random seed for reproducibility.
    verbose : int, optional
        Verbosity level (0 = silent). Default 0.

    Attributes
    ----------
    n_particles : int
    resample_threshold : float
    resample_method : str
    _cached : dict
        Pre-computed constants: ``Q``, ``R``, ``R_inv``,
        ``L_Q`` (Cholesky of Q), ``log_norm_const``.
    """

    def __init__(
        self,
        param,
        n_particles: int = 300,
        resample_threshold: float = 0.5,
        resample_method: str = "stratified",
        sKey=None,
        verbose: int = 0,
        particle_clip: float | None = None,
    ) -> None:
        if isinstance(param, ParamLinear):
            # ParamLinear's f / h are the pairwise blocks (h(x_n) = A_yx x_n), not
            # the classic observation of x_{n+1}: the PF likelihood would be wrong.
            raise ParamError(
                "NonLinear_PF does not support ParamLinear; use Linear_PKF "
                "(exact) or NonLinear_UKF for linear models."
            )
        if getattr(param, "pairwiseModel", False):
            raise ParamError(
                "NonLinear_PF does not support pairwise models (param.f is None). "
                "Use NonLinear_PPF instead."
            )
        super().__init__(
            param,
            n_particles,
            resample_threshold,
            resample_method,
            sKey,
            verbose,
            particle_clip=particle_clip,
        )

    # =========================
    # PRE-COMPUTATION
    # =========================

    def _precompute(self) -> None:
        """Pre-compute and cache filter constants.

        Extracts ``Q`` (process noise), ``R`` (observation noise) and their
        cross-covariance ``M`` from ``param.mQ``, then computes:

        - ``L_Q = cholesky(Q)`` for process noise sampling.
        - ``K_tu = Mᵀ Q⁻¹`` and ``R ← R − Mᵀ Q⁻¹ M``: the law of the
          observation noise given the drawn process noise.
        - ``R_inv`` for the observation likelihood.
        - ``log_norm_const`` for the log-likelihood.

        Raises
        ------
        InvertibilityError
            If ``R`` is not invertible.
        CovarianceError
            If ``Q`` is not positive definite and regularisation fails.
        """
        Q = self.param.mQ[: self.dim_x, : self.dim_x]
        M = self.param.mQ[: self.dim_x, self.dim_x :]
        R = self.param.mQ[self.dim_x :, self.dim_x :]

        # --- Cholesky of Q for process noise sampling ---
        cov_diag = CovarianceMatrix(Q)
        report = cov_diag.check()
        if not report.is_valid:
            Q = cov_diag.regularized()
        try:
            L_Q = cholesky(Q, lower=True)
        except LinAlgError:  # positive definite in exact terms, not in float64
            Q = CovarianceMatrix(Q).regularized(eps=cholesky_eps(Q))
            L_Q = cholesky(Q, lower=True)

        # --- Correlated noise: u | t ~ N(K t, R - K M), K = Mᵀ Q⁻¹ ---
        # The PF draws t itself, so the likelihood of y uses this conditional.
        K_tu = cho_solve((L_Q, True), M).T  # (dim_y, dim_x)
        R = R - K_tu @ M

        # --- Inversion of R ---
        try:
            R_inv = InvertibleMatrix(R).inverse()
        except RuntimeError as e:
            raise InvertibilityError(
                "_precompute: R is not invertible — cannot continue.",
                matrix_name="R",
            ) from e

        self._cached = {
            "Q": Q,
            "R": R,
            "K_tu": K_tu,
            "R_inv": R_inv,
            "L_Q": L_Q,
            "log_norm_const": -0.5
            * (self.dim_y * np.log(2 * np.pi) + np.linalg.slogdet(R)[1]),
        }

        self._check_additive_noise()

    def _check_additive_noise(self) -> None:
        """Warn (once per instance) if the observation noise is not additive.

        The likelihood ``N(y; h(x, 0), R)`` is the one of the model only when
        ``h(x, u) = h(x, 0) + u``. This is tested numerically at a few points
        around the prior mean, with a private generator. :attr:`additive_noise`
        is ``None`` when ``h`` cannot be evaluated there. The process noise may
        enter ``f`` in any way: the filter simulates it.
        """
        if hasattr(self, "additive_noise"):
            return
        self.additive_noise: bool | None = None
        rng = np.random.default_rng(0)
        dx, dy = self.dim_x, self.dim_y
        sd_x = np.sqrt(np.abs(np.diag(self.param.Pz0)))[:dx, None]
        sd_u = np.sqrt(np.abs(np.diag(self.param.mQ)))[dx:, None]
        worst = 0.0
        try:
            for _ in range(6):
                x = self.param.mz0[:dx] + 0.5 * sd_x * rng.standard_normal((dx, 1))
                u = sd_u * rng.standard_normal((dy, 1))
                gap = self.param.h(x, u, self.dt) - self.param.h(x, np.zeros((dy, 1)), self.dt) - u
                worst = max(worst, float(np.abs(gap).max() / (1.0 + np.abs(u).max())))
        except Exception:  # h not evaluable at the test points: additivity unknown
            return
        if not np.isfinite(worst):
            return
        self.additive_noise = worst <= 1e-9
        if not self.additive_noise:
            logger.warning(
                "%s: the observation noise is not additive (h(x, u) != h(x, 0) + u, relative "
                "gap %.1e), but the weights assume it is: the output is not the particle "
                "filter of this model.",
                self.__class__.__name__,
                worst,
            )

    # =========================
    # MAIN FILTER LOOP
    # =========================

    def process_filter(
        self,
        N: int | None = None,
        data_generator: Generator[tuple[int, np.ndarray | None, np.ndarray], None, None] | None = None,
    ) -> Generator[
        tuple[int, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray],
        None,
        None,
    ]:
        """Run the Bootstrap Particle Filter and yield estimates step by step.

        Parameters
        ----------
        N : int, optional
            Maximum number of time steps. If ``None``, runs until the
            data generator is exhausted.
        data_generator : Generator, optional
            External generator yielding ``(k, x_true, y_obs)`` triplets.
            If ``None``, the internal ``_data_generation()`` is used.

        Yields
        ------
        k : int
        xkp1 : np.ndarray or None
        ykp1 : np.ndarray, shape (dim_y, 1)
        Xkp1_predict : np.ndarray, shape (dim_x, 1)
        Xkp1_update : np.ndarray, shape (dim_x, 1)

        Raises
        ------
        ParamError
            If ``N`` is invalid.
        InvertibilityError
            If ``R`` is not invertible during pre-computation.
        CovarianceError
            If a covariance matrix is invalid and cannot be regularised.
        StepValidationError
            If ``PKFStep`` construction fails.
        FilterError
            If an unexpected error occurs during filtering.
        """
        self._validate_N(N, has_generator=data_generator is not None)
        self._reset_run_state()

        generator = (
            data_generator if data_generator is not None else self._data_generation()
        )

        self._precompute()

        # --- First estimate (Gaussian conditioning on prior) ---
        step = self._firstEstimate(generator)
        if step.xkp1 is None:
            self.ground_truth = False

        # --- Particle initialisation: p(x_0 | y_0), as the first estimate ---
        particles_current: np.ndarray = self._sample_first_cloud(step)  # (N, dim_x, 1)
        weights: np.ndarray = np.full(self.n_particles, 1.0 / self.n_particles)

        yield step.k, step.xkp1, step.ykp1, step.Xkp1_predict, step.Xkp1_update

        zeros_obs_noise = np.zeros((self.n_particles, self.dim_y, 1))
        debug = logger.isEnabledFor(logging.DEBUG)

        # --- Main loop ---
        while N is None or step.k < N:

            # --- Fetch next observation ---
            try:
                new_k, new_xkp1, new_ykp1 = next(generator)
            except StopIteration:
                return
            # NaN observations would silently poison every particle weight
            self._validate_observed_y(new_k, new_ykp1)

            # =========================
            # PROPAGATION — sample x_i ~ p(x_{k+1} | x_i^k)
            # x_{k+1} = f(x_k, L_Q * z),  z ~ N(0, I)
            # =========================
            noise = self._randParticles.rng.standard_normal(
                (self.n_particles, self.dim_x, 1)
            )
            process_noise = np.einsum(
                "ij,njk->nik", self._cached["L_Q"], noise
            )  # (N, dim_x, 1)

            # Vectorised call to f — noise passed directly as second argument
            particles_propagated = self.param.f(
                particles_current, process_noise, self.dt
            )  # (N, dim_x, 1)

            particles_propagated, weights = self._drop_non_finite(
                new_k, particles_propagated, weights
            )

            # =========================
            # PREDICTION — p(x_{k+1} | y_{0:k}): propagated cloud, current weights
            # =========================
            Xkp1_predict: np.ndarray = np.average(
                particles_propagated.squeeze(-1), axis=0, weights=weights
            )[:, None]
            dx_pred = particles_propagated.squeeze(-1) - Xkp1_predict.T
            PXXkp1_predict: np.ndarray = (weights[:, None] * dx_pred).T @ dx_pred
            self._check_covariance(PXXkp1_predict, new_k, name="PXXkp1_predict")

            # =========================
            # LIKELIHOOD WEIGHTING — p(y_{k+1} | x_i^{k+1}) = N(y; h(x_i, 0), R)
            # =========================
            hx = self.param.h(
                particles_propagated, zeros_obs_noise, self.dt
            )  # (N, dim_y, 1)

            # Mean of u given the drawn process noise (zero when M = 0)
            u_mean = np.matmul(self._cached["K_tu"], process_noise)  # (N, dim_y, 1)
            innovations: np.ndarray = new_ykp1 - hx - u_mean  # (N, dim_y, 1)

            tmp = np.matmul(self._cached["R_inv"], innovations)  # (N, dim_y, 1)
            quad = np.matmul(innovations.transpose(0, 2, 1), tmp)  # (N, 1, 1)
            exponents = -0.5 * quad.reshape(self.n_particles)

            with np.errstate(divide="ignore"):
                log_prev = np.log(weights)
            log_weights = (
                log_prev  # a zero weight stays dead (no floor)
                + exponents
                + self._cached["log_norm_const"]
            )
            weights = self._safe_normalize_log_weights(log_weights)

            if __debug__:
                assert not np.any(np.isnan(weights)), f"NaN in weights at step {new_k}"
                assert np.isclose(
                    weights.sum(), 1.0, atol=1e-6
                ), f"Weights not normalised: {weights.sum()}"

            particles_current = self._clip(new_k, particles_propagated)

            # =========================
            # POSTERIOR ESTIMATE
            # =========================
            particles_temp: np.ndarray = particles_current.squeeze(-1)  # (N, dim_x)
            Xkp1_update: np.ndarray = np.average(
                particles_temp, axis=0, weights=weights
            )[:, None]

            dx = particles_temp - Xkp1_update.T  # (N, dim_x)
            PXXkp1_update: np.ndarray = (weights[:, None] * dx).T @ dx
            self._check_covariance(PXXkp1_update, step.k, name="PXXkp1_update")

            ess: float = 1.0 / np.sum(weights**2)
            if debug:
                logger.debug(
                    f"Step {new_k}: ESS={ess:.1f}/{self.n_particles}, "
                    f"max_innov={np.abs(innovations).max():.3g}, "
                    f"Xupdate={Xkp1_update.flatten()}"
                )

            # =========================
            # RESAMPLING
            # =========================
            if ess < self.resample_threshold * self.n_particles:
                indexes = self.resample(weights, self.resample_method)
                particles_current = particles_current[indexes]
                weights.fill(1.0 / self.n_particles)

            if __debug__:
                assert not np.any(
                    np.isnan(particles_current)
                ), f"NaN in particles at step {new_k}"

            # =========================
            # RECORDING
            # =========================
            try:
                step = PKFStep(
                    k=new_k,
                    xkp1=new_xkp1.copy() if new_xkp1 is not None else None,
                    ykp1=new_ykp1.copy(),
                    Xkp1_predict=Xkp1_predict.copy(),
                    PXXkp1_predict=PXXkp1_predict.copy(),
                    Xkp1_update=Xkp1_update.copy(),
                    PXXkp1_update=PXXkp1_update.copy(),
                )
            except Exception as e:
                raise StepValidationError(
                    f"Step {new_k}: PKFStep construction failed in process_filter.",
                    step=new_k,
                ) from e

            self.history.record(step)

            if self.verbose > 1:
                rich_show_fields(step, title=f"Step {new_k} Update")

            yield new_k, new_xkp1, new_ykp1, step.Xkp1_predict, step.Xkp1_update
