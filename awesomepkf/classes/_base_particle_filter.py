"""
Common base for particle filters (NonLinear_PF, NonLinear_PPF).

Holds the parts that were duplicated verbatim between the two filters:
- ``__init__`` skeleton (n_particles, resampling settings, RNG, cache)
- ``resample()`` — 4 resampling schemes (multinomial, systematic,
  stratified, residual)
- ``_safe_normalize_log_weights()`` — numerically robust log-sum-exp

Subclasses must implement ``_precompute()`` and ``process_filter()``,
which are filter-specific (PF uses prior-as-proposal with diagonal
Q/R; PPF uses the conditional Schur-complement update).
"""

from __future__ import annotations

import logging

import numpy as np

from awesomepkf.classes.matrix_diagnostics import InvertibleMatrix
from awesomepkf.classes.pkf import PKF
from awesomepkf.classes.seed_generator import SeedGenerator
from awesomepkf.utils.exceptions import InvertibilityError, NumericalError, ParamError
from awesomepkf.utils.numerics import EPS_ABS, correlation_form

logger = logging.getLogger(__name__)

__all__ = ["_BaseParticleFilter"]


class _BaseParticleFilter(PKF):
    """Abstract base for particle filters; not instantiated directly.

    Parameters
    ----------
    particle_clip : float, optional
        Per-coordinate magnitude cap applied to particles after the
        stochastic update. It must be larger than any value the state can
        take: a warning is logged, once per run, when a particle is clipped.
        Default ``1e6``.
    """

    DEFAULT_PARTICLE_CLIP: float = 1e6
    _RESAMPLE_METHODS: tuple[str, ...] = ("multinomial", "systematic", "stratified", "residual")

    # Number of consecutive total-degeneracy fall-backs (all log-weights -inf
    # OR underflow after exp) above which we escalate the log severity from
    # WARNING to ERROR — a steady stream of fall-backs means the filter has
    # collapsed and the user is silently getting a uniform posterior.
    DEGENERACY_ESCALATE_AFTER: int = 5

    def __init__(
        self,
        param,
        n_particles: int = 300,
        resample_threshold: float = 0.5,
        resample_method: str = "stratified",
        sKey=None,
        verbose: int = 0,
        particle_clip: float | None = None,
        store_particles: bool = False,
    ) -> None:
        super().__init__(param, sKey, verbose)
        if isinstance(n_particles, bool) or not isinstance(n_particles, (int, np.integer)) or n_particles < 1:
            raise ParamError(f"n_particles must be an integer >= 1, got {n_particles!r}.")
        if not resample_threshold >= 0.0:  # also refuses NaN
            raise ParamError(f"resample_threshold must be >= 0, got {resample_threshold!r}.")
        if resample_method not in self._RESAMPLE_METHODS:
            raise ParamError(
                f"resample_method must be one of {self._RESAMPLE_METHODS}, got {resample_method!r}."
            )
        self.n_particles = n_particles
        self.resample_threshold = resample_threshold
        self.resample_method = resample_method
        self.particle_clip: float = (
            self.DEFAULT_PARTICLE_CLIP if particle_clip is None else float(particle_clip)
        )
        if self.particle_clip <= 0:
            raise ParamError(
                f"particle_clip must be strictly positive, got {self.particle_clip!r}."
            )
        # If True, the per-step particle cloud and weights are appended to
        # each history record (post-resampling) via
        # ``HistoryTracker.update_record``. Required by particle smoothers
        # (FFBSm). Off by default to avoid history bloat for regular PF/PPF
        # users — particle clouds are ``(n_particles, dim_x, 1)`` arrays.
        self.store_particles: bool = bool(store_particles)
        # Reproductibilité : le RNG des particules (init, propagation, resampling)
        # est dérivé de sKey — donc reproductible à graine fixée — mais via une
        # sous-séquence INDÉPENDANTE de celle de simulation (PKF utilise
        # SeedGenerator(sKey)), afin d'éviter toute corrélation entre le bruit de
        # la trajectoire vraie et l'aléa du filtre. sKey=None conserve un tirage
        # non reproductible (comportement voulu, p.ex. pour des répétitions MC).
        if sKey is None:
            self._randParticles = SeedGenerator()
        else:
            # 128 bits: with one 32-bit word, two values of sKey could give the same stream.
            state = np.random.SeedSequence(sKey).spawn(1)[0].generate_state(4)
            self._randParticles = SeedGenerator(sum(int(w) << (32 * i) for i, w in enumerate(state)))
        self._cached: dict = {}
        self._consecutive_degeneracies: int = 0
        self._clip_reported: bool = False

    def _reset_run_state(self) -> None:
        super()._reset_run_state()
        self._clip_reported = False

    # =========================
    # SAFEGUARDS
    # =========================

    def _check_covariance(self, mat: np.ndarray, k: int, name: str = "", ref: np.ndarray | None = None) -> None:
        """Same check as the other filters, with a word when the cloud is a single point."""
        if not mat.any():
            logger.warning(
                "Step %d: %s is 0: all the weight is on one particle, or the state is known exactly.", k, name
            )
        super()._check_covariance(mat, k, name=name, ref=ref)

    @staticmethod
    def _inverse_noise(R: np.ndarray) -> np.ndarray:
        """Inverse of the observation noise covariance, whatever the units of each observation."""
        try:
            return InvertibleMatrix(R).inverse()
        except RuntimeError:
            C, s = correlation_form(R)
            try:
                return InvertibleMatrix(C).inverse() / np.outer(s, s)
            except RuntimeError as e:
                raise InvertibilityError(
                    "_precompute: R is not invertible — cannot continue.",
                    matrix_name="R",
                ) from e

    def _drop_non_finite(
        self, k: int, cloud: np.ndarray, weights: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Give a zero weight to the propagated particles that are NaN or Inf.

        They left the domain of the model. They are moved to the mean of the
        others, so that every later formula stays finite. A finite cloud and its
        weights are returned as they are.

        Raises
        ------
        NumericalError
            If no finite particle has a positive weight.
        """
        finite = np.isfinite(cloud)
        if finite.all():
            return cloud, weights
        ok = finite.all(axis=(1, 2))
        logger.warning(
            "Step %d: NaN/Inf in %d/%d propagated particles — weight set to zero.",
            k, (~ok).sum(), self.n_particles,
        )
        weights = np.where(ok, weights, 0.0)
        total = weights.sum()
        if total == 0.0:
            raise NumericalError(f"Step {k}: no finite particle left after propagation.", step=k)
        weights /= total
        cloud = np.where(ok[:, None, None], cloud, 0.0)
        cloud[~ok] = np.einsum("n,nik->ik", weights, cloud)
        return cloud, weights

    def _clip(self, k: int, particles: np.ndarray) -> np.ndarray:
        """Clip to ``±particle_clip``; the first time it acts in a run, say so."""
        cap = self.particle_clip
        if not self._clip_reported and (particles.max() > cap or particles.min() < -cap):
            self._clip_reported = True
            logger.warning(
                "Step %d: particles beyond particle_clip=%g are clipped; the estimates are wrong "
                "if the state can take such values. Pass a larger particle_clip.",
                k, cap,
            )
        return np.clip(particles, -cap, cap)

    # =========================
    # RESAMPLING
    # =========================

    def _sample_first_cloud(self, step) -> np.ndarray:
        """
        Draw the initial cloud from ``p(x_0 | y_0)``.

        ``z_0`` is Gaussian, so this conditional is exactly the Gaussian of the
        first estimate (``Xkp1_update``, ``PXXkp1_update``); drawing from the
        prior ``p(x_0)`` with uniform weights would ignore ``y_0``.

        Returns
        -------
        np.ndarray
            Particles of shape ``(n_particles, dim_x, 1)``.
        """
        P0 = step.PXXkp1_update
        return self._randParticles.rng.multivariate_normal(
            step.Xkp1_update.flatten(), 0.5 * (P0 + P0.T), self.n_particles
        )[..., np.newaxis]

    def resample(self, weights: np.ndarray, method: str = "stratified") -> np.ndarray:
        """Resample particles according to normalised weights.

        Parameters
        ----------
        weights : np.ndarray, shape (N,)
            Normalised particle weights (must sum to 1).
        method : str, optional
            Resampling method:

            - ``'multinomial'``  : independent multinomial sampling.
            - ``'systematic'``   : systematic resampling (a single
              uniform random draw).
            - ``'stratified'``   : stratified resampling (one draw
              per stratum). Default method.
            - ``'residual'``     : residual resampling (deterministic
              copies + stochastic residual).

        Returns
        -------
        indexes : np.ndarray of int, shape (N,)
            Indices of the selected particles.

        Raises
        ------
        ParamError
            If ``method`` is not one of the accepted values.
        """
        N = self.n_particles
        cumulative_sum = np.cumsum(weights)
        cumulative_sum[-1] = 1.0

        if method == "multinomial":
            indexes = np.searchsorted(
                cumulative_sum, self._randParticles.rng.random(N)
            )

        elif method in ("systematic", "stratified"):
            if method == "systematic":
                positions = (np.arange(N) + self._randParticles.rng.random()) / N
            else:
                positions = (np.arange(N) + self._randParticles.rng.random(N)) / N
            # smallest j with positions[i] < cumulative_sum[j]
            indexes = np.searchsorted(cumulative_sum, positions, side="right")

        elif method == "residual":
            num_copies = np.floor(N * weights).astype(int)
            kept = np.repeat(np.arange(N), num_copies)
            residual = weights - num_copies / N
            residual_sum = residual.sum()
            if residual_sum > EPS_ABS:
                residual /= residual_sum
            else:
                residual = np.ones(N) / N
            cumulative_sum_res = np.cumsum(residual)
            cumulative_sum_res[-1] = 1.0
            random_vals = self._randParticles.rng.random(N - len(kept))
            res_indexes = np.searchsorted(cumulative_sum_res, random_vals)
            indexes = np.concatenate([kept, res_indexes])

        else:
            raise ParamError(
                f"Unknown resampling method: {method!r}. "
                f"Expected one of: 'multinomial', 'systematic', 'stratified', 'residual'."
            )

        return indexes

    # =========================
    # LOG-WEIGHT NORMALISATION
    # =========================

    def _safe_normalize_log_weights(self, log_weights: np.ndarray) -> np.ndarray:
        """Normalise log-weights in a numerically stable way.

        Handles NaN (likelihood overflow) and total degeneracy (all -inf).
        Tracks consecutive total
        degeneracies in ``self._consecutive_degeneracies`` and escalates
        the log severity once
        :data:`DEGENERACY_ESCALATE_AFTER` is exceeded — a sustained run of
        uniform-fall-back means the filter has effectively collapsed.
        """
        nan_mask = np.isnan(log_weights)
        if nan_mask.any():
            logger.warning("_safe_normalize_log_weights: NaN detected in log_weights")
            log_weights = log_weights.copy()
            log_weights[nan_mask] = -np.inf

        finite_mask = np.isfinite(log_weights)
        if not finite_mask.any():
            return self._degenerate_uniform(log_weights, "all weights -inf")

        max_lw = np.max(log_weights[finite_mask])
        log_weights = np.where(finite_mask, log_weights - max_lw, -np.inf)

        # The largest weight is exp(0) = 1, so the total is >= 1: no underflow.
        weights = np.exp(log_weights)
        total = weights.sum()

        # Successful normalisation — reset the run counter.
        self._consecutive_degeneracies = 0
        return weights / total

    def _degenerate_uniform(self, log_weights: np.ndarray, reason: str) -> np.ndarray:
        """Return uniform weights and log a degeneracy event.

        Bumps :attr:`_consecutive_degeneracies` and emits at WARNING
        severity, escalating to ERROR once
        :data:`DEGENERACY_ESCALATE_AFTER` consecutive events have been
        seen.
        """
        self._consecutive_degeneracies += 1
        msg = (
            "_safe_normalize_log_weights: %s → uniform "
            "(consecutive degeneracies: %d)"
        )
        if self._consecutive_degeneracies > self.DEGENERACY_ESCALATE_AFTER:
            logger.error(msg, reason, self._consecutive_degeneracies)
        else:
            logger.warning(msg, reason, self._consecutive_degeneracies)
        return np.full(len(log_weights), 1.0 / len(log_weights))
