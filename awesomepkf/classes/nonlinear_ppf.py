"""
####################################################################
Pairwise Particle Filter implementation
####################################################################
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Generator

import numpy as np
from scipy.linalg import cholesky

from awesomepkf.classes._base_particle_filter import _BaseParticleFilter
from awesomepkf.classes.pkf import PKFStep
from awesomepkf.utils.display import rich_show_fields
from awesomepkf.utils.exceptions import (
    StepValidationError,
)
from awesomepkf.utils.numerics import EPS, additive_gap, correlation_form, own_copies

logger = logging.getLogger(__name__)

__all__ = ["NonLinear_PPF"]


class NonLinear_PPF(_BaseParticleFilter):
    """Nonlinear Pairwise Particle Filter.

    Implements a particle filter for nonlinear systems with additive Gaussian
    noise, with optional support for correlated noises (M ≠ 0) via the joint
    covariance matrix ``mQ``.

    The noise must be additive with identity input, ``g(z, w) = g(z, 0) + w``:
    the proposal and the weights are closed-form only in that case. This is
    checked numerically when the filter starts; otherwise a warning is logged
    and :attr:`additive_noise` is ``False`` (see :meth:`_check_additive_noise`).

    The state model considered is:

    .. math::

        (X_n,Y_n)  = g_x(X_{n-1}, Y_{n-1}, V^x_n, V^y_n)

    with:

    .. math::

        \\begin{pmatrix} V^x_n \\\\ V^y_n \\end{pmatrix}
        \\sim \\mathcal{N}\\!\\left(0,\\,
        \\begin{pmatrix} Q & M \\\\ M^\\top & R \\end{pmatrix}\\right)


    Parameters
    ----------
    param : ParamLinear | ParamNonLinear
        Model parameters (dimensions, noise matrices, initial conditions, etc.).
    n_particles : int, optional
        Number of particles. Default 300.
    resample_threshold : float, optional
        Relative threshold on the ESS triggering resampling,
        expressed as a fraction of ``n_particles``. Default 0.5.
    resample_method : str, optional
        Resampling method among ``'multinomial'``,
        ``'systematic'``, ``'stratified'`` (default) and ``'residual'``.
    sKey : optional
        Seed for the random number generator.
    verbose : int, optional
        Verbosity level (0 = silent). Default 0.

    Attributes
    ----------
    n_particles : int
        Number of particles.
    resample_threshold : float
        Resampling threshold.
    resample_method : str
        Resampling method.
    _cached : dict
        Constants pre-computed by ``_precompute()``: ``R``, ``R_inv``,
        ``MRinv``, ``L`` (Cholesky of P'_x), ``log_norm_const``.
    """

    def _precompute(self) -> None:
        """Pre-computes and caches the numerical constants of the filter.

        Extracts blocks ``Q``, ``M``, ``R`` from the joint covariance matrix
        ``mQ``, then computes:

        - ``P'_x = Q - M @ R^{-1} @ M^T`` (Schur complement of R in Q).
        - ``L`` with ``L L^T = P'_x`` for particle sampling (Cholesky, or an eigenvalue
          square root without the directions that are 0 up to the rounding of ``Q``).
        - ``MRinv = M @ R^{-1}`` for correlation correction.
        - ``log_norm_const`` for the log-likelihood computation.

        Raises
        ------
        InvertibilityError
            If ``R`` is not invertible (diagnostic FAIL).
        """
        Q = self.param.mQ[: self.dim_x, : self.dim_x]
        M = self.param.mQ[: self.dim_x, self.dim_x :]
        R = self.param.mQ[self.dim_x :, self.dim_x :]

        # --- Inversion of R with full diagnostic ---
        R_inv = self._inverse_noise(R)

        # --- Schur complement ---
        P_prime_x = Q - M @ R_inv @ M.T

        # A state driven by the observation noise only is known exactly: what the
        # subtraction leaves is the rounding of Q, amplified by the conditioning of R.
        tol = min(10 * self.dim_xy * EPS * np.linalg.cond(correlation_form(R)[0]), 1e-6)
        sd = np.sqrt(np.diag(Q))
        sd[sd == 0.0] = 1.0
        w, V = np.linalg.eigh(P_prime_x / sd / sd[:, None])
        if w[0] > tol:
            L = cholesky(P_prime_x, lower=True)
        else:
            L = sd[:, None] * V * np.sqrt(np.where(w > tol, w, 0.0))

        self._cached = {
            "Q": Q,
            "R": R,
            "R_inv": R_inv,
            "MRinv": M @ R_inv,
            "L": L,
            "log_norm_const": -0.5
            * (self.dim_y * np.log(2 * np.pi) + np.linalg.slogdet(R)[1]),
        }

        self._check_additive_noise()

    def _check_additive_noise(self) -> None:
        """Warn (once per instance) if the noise is not additive with identity input.

        The PPF proposal ``p(x_{n+1} | x_n, y_n, y_{n+1})``, its weights
        ``p(y_{n+1} | z_n)`` and the PPS backward kernel are closed-form only for
        ``g(z, w) = g(z, 0) + w`` with ``w ~ N(0, mQ)``. This is tested numerically
        at a few points around the prior mean. When it fails (multiplicative or
        state-dependent noise, noise entering through a nonlinearity as in the
        pairwise embedding of a classical model ``y = h(f(x) + t) + u``, or a
        linear model with ``B != I``), the filter still runs but is **not** the
        particle filter of the model: a warning is logged and
        :attr:`additive_noise` is set to ``False``.

        The check draws from a private generator, so it does not change the
        filter's random stream. If ``g`` cannot be evaluated at the test points,
        :attr:`additive_noise` is left to ``None`` (unknown) and nothing is logged.
        """
        if getattr(self, "_additive_noise_checked", False):
            return
        self._additive_noise_checked = True
        self.additive_noise: bool | None = None

        sd = np.sqrt(np.abs(np.diag(self.param.mQ)))[:, None]
        worst = additive_gap(
            lambda z, w: self.param.g(z, w, self.dt),
            np.reshape(self.param.mz0, (-1, 1)),
            np.sqrt(np.abs(np.diag(self.param.Pz0)))[:, None],
            sd,
            spread=3 * sd,
        )
        if worst is None:  # g not evaluable at the test points: additivity unknown
            return

        self.additive_noise = worst <= 1e-9
        if not self.additive_noise:
            logger.warning(
                "%s: the noise does not enter the model additively with identity "
                "input (g(z, w) != g(z, 0) + w, relative gap %.1e). The proposal, "
                "the weights and the smoothing kernel assume additive Gaussian noise "
                "of covariance mQ: the output is not the particle filter/smoother of "
                "this model.",
                self.__class__.__name__,
                worst,
            )

    def process_filter(
        self,
        N: int | None = None,
        data_generator: Generator[tuple[int, np.ndarray | None, np.ndarray], None, None] | None = None,
    ) -> Generator[
        tuple[int, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray],
        None,
        None,
    ]:
        """Runs the particle filter and yields estimates step by step.

        Parameters
        ----------
        N : int, optional
            Maximum number of time steps to process. If ``None``, the loop
            runs until the data generator is exhausted.
        data_generator : Generator, optional
            External generator providing triplets
            ``(k, x_true, y_obs)``. If ``None``, the internal generator
            ``_data_generation()`` is used.

        Yields
        ------
        k : int
            Current time index.
        xkp1 : np.ndarray or None
            Ground truth at time ``k`` (``None`` if unavailable).
        ykp1 : np.ndarray, shape (dim_y, 1)
            Observation at time ``k``.
        Xkp1_predict : np.ndarray, shape (dim_x, 1)
            Prior estimate (before observation).
        Xkp1_update : np.ndarray, shape (dim_x, 1)
            Posterior estimate (after observation).

        Raises
        ------
        ParamError
            If ``N`` is not a strictly positive integer or ``None``.
        InvertibilityError
            If ``R`` is not invertible during pre-computation.
        CovarianceError
            If a covariance matrix is invalid and cannot be regularised.
        StepValidationError
            If construction of a ``PKFStep`` fails.
        FilterError
            If an unexpected error occurs during filtering.
        """
        self._validate_N(N, has_generator=data_generator is not None)
        self._reset_run_state()

        generator = (
            data_generator if data_generator is not None else self._data_generation()
        )

        # Pre-computation of constants — raises InvertibilityError or CovarianceError
        self._precompute()

        # --- First estimate -----------------------------------------------------------
        step = self._firstEstimate(generator)
        if step.xkp1 is None:
            self.ground_truth = False

        # Particles drawn from p(x_0 | y_0) — exact, z_0 being Gaussian — so the
        # cloud starts from the same conditional as the first estimate.
        particles_current: np.ndarray = self._sample_first_cloud(step)
        weights: np.ndarray = np.full(self.n_particles, 1.0 / self.n_particles)

        # Particle smoothers (e.g. NonLinear_PPS / FFBSm) need access to the
        # per-step particle cloud + weights. ``store_particles=True`` attaches
        # them to each history record via the public ``update_record`` API.
        if self.store_particles:
            self.history.update_record(
                len(self.history) - 1,
                particles=particles_current.copy(),
                weights=weights.copy(),
            )

        yield step.k, *own_copies(step.xkp1, step.ykp1, step.Xkp1_predict, step.Xkp1_update)

        # Buffers and constants reused at every step
        z_all = np.empty((self.n_particles, self.dim_xy, 1))
        zeros_tiled = np.zeros((self.n_particles, self.dim_xy, 1))
        P_prime_x = self._cached["L"] @ self._cached["L"].T
        debug = logger.isEnabledFor(logging.DEBUG)

        # --- Subsequent steps ---------------------------------------------------------
        for _ in itertools.count() if N is None else range(N):

            particles_previous = particles_current

            # =========================
            # PROPAGATION via g (vectorised)
            # =========================
            # z = (particles, y_k) : (n_particles, dim_xy, 1)
            z_all[:, : self.dim_x] = particles_previous
            z_all[:, self.dim_x :] = step.ykp1  # broadcasts over the particles

            muxy = self.param.g(z_all, zeros_tiled, self.dt)  # (N, dim_xy, 1)

            muxy, weights = self._drop_non_finite(step.k + 1, muxy, weights)

            # =========================
            # PREDICTION — p(x_{k+1} | y_{0:k}) = sum_i w_i N(g_x(z_i), Q)
            # =========================
            mux = muxy[:, : self.dim_x, :]
            Xkp1_predict: np.ndarray = np.einsum("n,nik->ik", weights, mux)
            diff = mux - Xkp1_predict
            PXXkp1_predict: np.ndarray = (
                np.einsum("n,nik,njk->ij", weights, diff, diff) + self._cached["Q"]
            )
            self._check_covariance(PXXkp1_predict, step.k, name="PXXkp1_predict")

            # Nouvelle observation
            try:
                new_k, new_xkp1, new_ykp1 = next(generator)
            except StopIteration:
                return
            # NaN observations would silently poison every particle weight
            self._validate_observed_y(new_k, new_ykp1)

            # =========================
            # INNOVATION
            # =========================
            innovations: np.ndarray = new_ykp1 - muxy[:, self.dim_x :, :]

            # Weight update via Gaussian log-likelihood
            tmp = np.matmul(self._cached["R_inv"], innovations)
            quad = np.matmul(innovations.transpose(0, 2, 1), tmp)
            exponents = -0.5 * quad.reshape(self.n_particles)

            with np.errstate(divide="ignore"):
                log_prev = np.log(weights)  # a zero weight stays dead (no floor)
            log_weights = (
                log_prev
                + exponents
                + self._cached["log_norm_const"]
            )
            weights = self._safe_normalize_log_weights(log_weights)

            if __debug__:
                assert not np.any(np.isnan(weights)), f"NaN in weights at step {new_k}"
                assert np.isclose(
                    weights.sum(), 1.0, atol=1e-6
                ), f"Weights not normalised: {weights.sum()}"

            # Stochastic update with correlation correction
            mu_prime_x_all = (
                muxy[:, : self.dim_x, :] + self._cached["MRinv"] @ innovations
            )

            # =========================
            # POSTERIOR ESTIMATE — Rao-Blackwellised
            # =========================
            # We use the conditional means mu'_x (not the noisy particles)
            # to avoid the variance of P'_x being counted twice in PXXkp1_update.
            mu_prime_x_temp: np.ndarray = mu_prime_x_all.squeeze(-1)  # (N, dim_x)

            Xkp1_update: np.ndarray = np.average(
                mu_prime_x_temp, axis=0, weights=weights
            )[:, None]

            # Between-particle variance of the conditional means
            dx_mu = mu_prime_x_temp - Xkp1_update.T  # (N, dim_x)
            var_between = (weights[:, None] * dx_mu).T @ dx_mu  # (dim_x, dim_x)

            # Intra-particle variance = P'_x (constant, analytical)

            # Final (exact Rao-Blackwell formula): total variance = between
            # (variance of conditional means) + within (P'_x).
            PXXkp1_update = var_between + P_prime_x

            self._check_covariance(PXXkp1_update, step.k, name="PXXkp1_update")

            ess: float = 1.0 / np.sum(weights**2)
            if debug:
                logger.debug(
                    "Step %d: ESS=%.1f/%d, max_innov=%.3g, Xupdate=%s",
                    new_k,
                    ess,
                    self.n_particles,
                    np.abs(innovations).max(),
                    Xkp1_update.flatten(),
                )

            # =========================
            # RESAMPLING, then PROPAGATION NOISE
            # =========================
            # A weight depends on the parent only, so the parents are resampled first and
            # each selected one draws its own child. Resampling the children would copy them,
            # down to a single point when the observation is precise.
            if ess < self.resample_threshold * self.n_particles:
                mu_prime_x_all = mu_prime_x_all[self.resample(weights, self.resample_method)]
                weights.fill(1.0 / self.n_particles)

            noise = self._randParticles.rng.standard_normal(
                (self.n_particles, self.dim_x, 1)
            )
            particles_current = mu_prime_x_all + np.einsum(
                "ij,njk->nik", self._cached["L"], noise
            )

            particles_current = self._clip(new_k, particles_current)

            # DEBUG — particles_current verification
            if debug and np.any(~np.isfinite(particles_current)):
                bad = (~np.isfinite(particles_current)).any(axis=(1, 2))
                logger.debug(
                    "Step %d: particles_current NaN/Inf in %d/%d particles",
                    new_k, bad.sum(), self.n_particles,
                )
                logger.debug(
                    "  mu_prime_x_all finite: %s",
                    np.all(np.isfinite(mu_prime_x_all)),
                )
                logger.debug(
                    "  mu_prime_x_all range:  [%.3g, %.3g]",
                    np.nanmin(mu_prime_x_all), np.nanmax(mu_prime_x_all),
                )
                logger.debug("  MRinv:\n%s", self._cached['MRinv'])
                logger.debug(
                    "  innovations range: [%.3g, %.3g]",
                    np.nanmin(innovations), np.nanmax(innovations),
                )
                logger.debug("  L (Cholesky):\n%s", self._cached['L'])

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
            except (ValueError, Exception) as e:
                raise StepValidationError(
                    f"Step {new_k}: PKFStep construction failed in process_filter.",
                    step=new_k,
                ) from e

            self.history.record(step)

            if self.store_particles:
                self.history.update_record(
                    len(self.history) - 1,
                    particles=particles_current.copy(),
                    weights=weights.copy(),
                )

            if self.verbose > 1:
                rich_show_fields(step, title=f"Step {new_k} Update")

            yield new_k, *own_copies(new_xkp1, new_ykp1, step.Xkp1_predict, step.Xkp1_update)
