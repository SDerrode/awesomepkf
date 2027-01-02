# Standard library
from __future__ import annotations

import logging
import math
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

# Third-party
import numpy as np
from scipy.linalg import LinAlgError

# Local imports
from awesomepkf.classes.history_tracker import HistoryTracker
from awesomepkf.classes.matrix_diagnostics import CovarianceMatrix, InvertibleMatrix
from awesomepkf.classes.matrix_diagnostics.tolerances import (
    CovarianceTolerances,
)
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.classes.seed_generator import SeedGenerator
from awesomepkf.utils.display import rich_show_fields
from awesomepkf.utils.exceptions import (
    CovarianceError,
    FilterError,
    InvertibilityError,
    ParamError,
    StepValidationError,
)
from awesomepkf.utils.numerics import cho_factor, cho_solve, correlation_form, drop_rounding, psd_tol

logger = logging.getLogger(__name__)
_COV_TOL = CovarianceTolerances()  # the defaults CovarianceMatrix uses
# Below this condition number the report on an invertible matrix cannot FAIL: it does so
# only at cond >= condition_fail (~4.5e15) or normalised determinant <= det_fail (1e-15),
# and that determinant is >= 1 / cond.
_INV_FAST_COND = 1e12

__all__ = ["PKF", "PKFStep"]


@dataclass(slots=True, frozen=True)
class PKFStep:
    """
    Immutable container for the outputs of one PKF filter step.

    Stores both the predicted and updated state estimates, along with
    the associated covariance matrices, innovation, and Kalman gain.

    .. note::
        This dataclass uses ``frozen=True`` — validation methods must never
        write to any attribute, or a ``FrozenInstanceError`` will be raised.

    Attributes
    ----------
    k : int
        Time step index.
    xkp1 : np.ndarray or None
        Ground truth state at step ``k``, shape ``(dim_x, 1)``.
        ``None`` if no ground truth is available.
    ykp1 : np.ndarray
        Observation vector at step ``k``, shape ``(dim_y, 1)``.
    Xkp1_predict : np.ndarray
        Predicted state estimate, shape ``(dim_x, 1)``.
    PXXkp1_predict : np.ndarray
        Predicted state covariance matrix, shape ``(dim_x, dim_x)``.
    ikp1 : np.ndarray or None
        Innovation vector ``y - H*X_predict``, shape ``(dim_y, 1)``.
    Skp1 : np.ndarray or None
        Innovation covariance matrix, shape ``(dim_y, dim_y)``.
    Kkp1 : np.ndarray or None
        Kalman gain matrix, shape ``(dim_x, dim_y)``.
    Xkp1_update : np.ndarray or None
        Updated (posterior) state estimate, shape ``(dim_x, 1)``.
    PXXkp1_update : np.ndarray or None
        Updated state covariance matrix (maybe Joseph form), shape ``(dim_x, dim_x)``.
    Zkp1_joint : np.ndarray or None
        Joint posterior mean ``[X; Y]`` of the couple, shape ``(dim_xy, 1)``.
        Stored **only on missing-observation steps**, where it equals the
        predicted joint; on observed steps it is ``None`` and reconstructible
        as ``[Xkp1_update; ykp1]``.
    PZZkp1_joint : np.ndarray or None
        Joint posterior covariance of the couple, shape ``(dim_xy, dim_xy)``.
        Stored **only on missing-observation steps**, where it is NOT
        block-diagonal (marginalising the missing ``y`` leaves nonzero Y and
        cross blocks); on observed steps it is ``None`` and reconstructible
        as ``blkdiag(PXXkp1_update, 0)``. Its presence marks a gap step.
    """

    k: int
    xkp1: np.ndarray | None
    ykp1: np.ndarray
    Xkp1_predict: np.ndarray
    PXXkp1_predict: np.ndarray

    # Optional fields — None at the prediction-only step, and None
    # (ikp1/Skp1/Kkp1) on missing-observation steps
    ikp1: np.ndarray | None = None
    Skp1: np.ndarray | None = None
    Kkp1: np.ndarray | None = None
    Xkp1_update: np.ndarray | None = None
    PXXkp1_update: np.ndarray | None = None

    # Joint posterior of the couple — set only by missing-observation steps
    Zkp1_joint: np.ndarray | None = None
    PZZkp1_joint: np.ndarray | None = None


class PKF:
    """
    Base class for Pairwise Kalman Filters (PKF).

    Provides the shared infrastructure for all PKF variants: parameter
    validation, matrix pre-allocation, random number generation, data
    simulation, covariance diagnostics, and the core prediction/update steps.

    Subclasses must implement :meth:`process_filter`.

    Attributes
    ----------
    param : ParamLinear | ParamNonLinear
        Model parameters (transition function, noise covariances, etc.).
    verbose : int
        Verbosity level: ``0`` = silent, ``1`` = warnings only, ``2`` = debug.
    dt : int
        Time step, fixed to ``1``.
    ground_truth : bool
        Whether ground truth data is available. Set to ``False`` if the
        first observation yields ``xkp1 = None``.
    history : HistoryTracker
        Records all filter steps for post-processing.
    strict_covariance : bool
        If ``True``, a covariance that fails the PSD diagnostics of
        :meth:`_check_covariance` raises :class:`CovarianceError` instead of
        being Tikhonov-regularised in place (default ``False``, class-level;
        set it on an instance). Not applied to augmented models, to the
        sigma-point Cholesky jitter, or to the PF/PPF construction-time
        regularisation.
    covariance_regularisations : list[dict]
        One record per in-place regularisation made by
        :meth:`_check_covariance` during the last run (keys ``step``,
        ``name``, ``eps``, ``min_eig_before``, ``min_eig_after``); cleared at
        the start of each run.
    """

    strict_covariance: bool = False
    # True if the covariances come from sigma points: they then carry the rounding of the means
    _points_rounding: bool = False
    # True if the filter takes the control u of a linear model with a matrix G
    _APPLIES_CONTROL: bool = False

    def __init__(
        self,
        param: ParamLinear | ParamNonLinear,
        sKey: int | None = None,
        verbose: int = 0,
    ) -> None:
        """
        Initialise the PKF base class.

        Parameters
        ----------
        param : ParamLinear | ParamNonLinear
            Object holding the model parameters.
        sKey : int, optional
            Random seed for reproducibility, an integer >= 0 (default ``None``).
        verbose : int, optional
            Verbosity level: ``0`` = silent, ``1`` = warnings, ``2`` = debug
            (default ``0``).

        Raises
        ------
        TypeError
            If ``param`` is not an instance of ``ParamLinear`` or ``ParamNonLinear``.
        ParamError
            If ``sKey`` is neither ``None`` nor an integer >= 0.
        ParamError
            If ``verbose`` is not in ``{0, 1, 2}``.
        """

        if not isinstance(param, (ParamLinear, ParamNonLinear)):
            raise TypeError(
                "param must be an instance of ParamLinear or ParamNonLinear"
            )
        if sKey is not None and not (isinstance(sKey, int) and sKey >= 0):
            raise ParamError(f"sKey must be None or an integer >= 0, got {sKey!r}.")
        if verbose not in [0, 1, 2]:
            raise ParamError("verbose must be 0, 1 or 2")

        if getattr(param, "G", None) is not None and not self._APPLIES_CONTROL:
            logger.warning(
                "%s ignores the control matrix G of the model: use Linear_PKF or Linear_PKS.",
                type(self).__name__,
            )

        self.param = param
        self.verbose = verbose
        self.dt: int = 1  # Time step — fixed to 1 throughout

        # Random number generator
        self.__randSimulation = SeedGenerator(sKey)

        # What the backward pass needs from each prediction; a list only while a smoother
        # runs its forward pass (see _forward_pass).
        self._predictions: list | None = None

        # Ground truth availability — set to False if xkp1 is None at first step
        self.ground_truth: bool = True

        # Dimension shortcuts
        self.dim_x: int = self.param.dim_x
        self.dim_y: int = self.param.dim_y
        self.dim_xy: int = self.param.dim_xy

        # Model shortcuts — avoids repeated attribute lookups in tight loops
        self.mz0: np.ndarray = self.param._mz0
        self.Pz0: np.ndarray = self.param._Pz0

        # Pre-allocated constant matrices — reused across all filter steps
        self.eye_dim_y: np.ndarray = np.eye(self.dim_y)
        self.eye_dim_x: np.ndarray = np.eye(self.dim_x)
        self.zeros_dim_x_y: np.ndarray = np.zeros((self.dim_x, self.dim_y))
        self.zeros_dim_y_1: np.ndarray = np.zeros((self.dim_y, 1))
        self.zeros_dim_xy_1: np.ndarray = np.zeros((self.dim_xy, 1))
        self.zeros_dim_xy: np.ndarray = np.zeros(self.dim_xy)
        self.zeros_dim_xy_xy: np.ndarray = np.zeros((self.dim_xy, self.dim_xy))

        # History tracker
        self.history = HistoryTracker(self.verbose)

        # In-place covariance regularisations performed by _check_covariance
        self.covariance_regularisations: list[dict] = []

    def _reset_run_state(self) -> None:
        """Clear the per-run state (history and regularisation records)."""
        self.history.clear()
        self.covariance_regularisations.clear()

    # ------------------------------------------------------------------
    # Data simulation & processing
    # ------------------------------------------------------------------

    def simulate_N_data(
        self, N: int, u: np.ndarray | None = None
    ) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """
        Simulate ``N`` steps of data and return them as a list.

        Parameters
        ----------
        N : int
            Number of steps to simulate.
        u : np.ndarray, optional
            Deterministic control sequence driving the transitions, shape
            ``(N, dim_u)`` or ``(N, dim_u, 1)``. ``u[n]`` drives the transition
            from step ``n`` to step ``n+1`` via the additive term ``G @ u[n]``
            (requires ``param.G`` to be set). ``None`` (default) ⇒ no control.

        Returns
        -------
        list of tuple[int, np.ndarray, np.ndarray]
            Each tuple is ``(k, x_true, y_observed)``.

        Raises
        ------
        ParamError
            If ``N`` is not a strictly positive integer.
        """
        self._validate_N(N, has_generator=False)
        return list(self._data_generation(N, u=u))

    def _normalise_control(self, u: np.ndarray | None) -> np.ndarray | None:
        """Normalise a control sequence to shape ``(R, dim_u, 1)`` or ``None``.

        Accepts ``(R, dim_u)`` or ``(R, dim_u, 1)``. Returns ``None`` when ``u``
        is ``None`` or when the model carries no control matrix (``param.G is
        None``), so the no-control fast path is a plain identity.
        """
        if u is None or getattr(self.param, "G", None) is None:
            return None
        u_arr = np.asarray(u, dtype=float)
        if u_arr.ndim == 2:
            u_arr = u_arr[:, :, None]
        if u_arr.ndim != 3 or u_arr.shape[2] != 1:
            raise ParamError(
                "u must have shape (R, dim_u) or (R, dim_u, 1); "
                f"got {np.asarray(u).shape}."
            )
        dim_u = self.param.G.shape[1]
        if u_arr.shape[1] != dim_u:
            raise ParamError(
                f"u has dim_u={u_arr.shape[1]} but G expects dim_u={dim_u}."
            )
        return u_arr

    def process_N_data(
        self,
        N: int | None,
        data_generator: Generator | None = None,
        **kwargs: Any,
    ) -> list[tuple[int, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Run the filter for ``N`` steps and return all outputs as a list.

        Parameters
        ----------
        N : int or None
            Number of steps to process. If ``None``, runs until the generator
            is exhausted.
        data_generator : Generator, optional
            External data generator. If ``None``, the internal generator is used.
        **kwargs
            Passed to ``process_filter`` (the control ``u`` of :class:`Linear_PKF`).

        Returns
        -------
        list of tuple
            Each tuple is ``(k, x_true, y_observed, X_predict, X_update)``.

        Raises
        ------
        ParamError
            If ``N`` is invalid.
        FilterError
            If the filter raises an unhandled runtime error.
        """
        try:
            result = self.process_filter(N=N, data_generator=data_generator, **kwargs)

        except RuntimeError as e:
            raise FilterError("Unexpected runtime error in process_filter.") from e
        return list(result)

    def _forward_pass(self, N: int | None, data_generator: Generator | None) -> list:
        """Run the filter for a smoother; return the moments kept by each prediction step.

        Entry ``n`` holds the moments of the prediction ``n -> n+1``: the backward pass
        needs them again, and they cost one evaluation of the model.
        """
        self._predictions = []
        try:
            for _ in self.process_filter(N=N, data_generator=data_generator):
                pass
            return self._predictions
        finally:
            self._predictions = None

    @staticmethod
    def _validate_N(N: int | None, has_generator: bool = True) -> None:
        """
        Validate the ``N`` parameter shared by all filter variants.

        Parameters
        ----------
        N : int or None
            Number of steps. Must be a strictly positive integer, or ``None``
            to run until an external data generator is exhausted.
        has_generator : bool
            Whether an external data generator is supplied. Without one, the
            internal simulator never ends, so ``N`` is required.

        Raises
        ------
        ParamError
            If ``N`` is not a strictly positive integer or ``None``, or if
            ``N`` is ``None`` without an external data generator.
        """
        if not ((isinstance(N, int) and N > 0) or N is None):
            raise ParamError("N must be None or a strictly positive integer")
        if N is None and not has_generator:
            raise ParamError(
                "N=None requires a data_generator: the internal simulator never ends"
            )

    # ------------------------------------------------------------------
    # Data generation
    # ------------------------------------------------------------------

    def _data_generation(
        self, N: int | None = None, u: np.ndarray | None = None
    ) -> Generator[tuple[int, np.ndarray, np.ndarray], None, None]:
        """
        Simulate state-space data and yield one step at a time.

        Handles both standard and augmented model structures. At each step,
        process noise is sampled and the transition function ``g`` is applied.

        Parameters
        ----------
        N : int or None
            Number of steps to generate. If ``None``, generates indefinitely.
        u : np.ndarray, optional
            Deterministic control sequence, shape ``(R, dim_u)`` or
            ``(R, dim_u, 1)``. ``u[n]`` adds ``G @ u[n]`` to the transition from
            step ``n`` to step ``n+1`` (non-augmented / pairwise branch only,
            and only when ``param.G`` is set). ``None`` ⇒ no control.

        Yields
        ------
        k : int
            Current time step index.
        Xkp1_simul : np.ndarray
            Simulated state vector at step ``k``, shape ``(dim_x, 1)``.
        Ykp1_simul : np.ndarray
            Simulated observation vector at step ``k``, shape ``(dim_y, 1)``.
        """

        Zkp1_simul = np.zeros((self.dim_xy, 1))

        # Normalise the optional control to (R, dim_u, 1) (or None). The control
        # is only applied on the non-augmented / pairwise branch below.
        u_norm = self._normalise_control(u)
        G = getattr(self.param, "G", None) if u_norm is not None else None

        # First step — sample initial state from prior distribution
        if self.param.augmented:
            Zkp1_simul[: self.dim_x, 0] = self.__randSimulation.rng.multivariate_normal(
                mean=self.mz0[: self.dim_x, 0],
                cov=self.Pz0[: self.dim_x, : self.dim_x],
            )
            Zkp1_simul[self.dim_x :, 0] = Zkp1_simul[
                self.dim_x - self.dim_y : self.dim_x, 0
            ]
        else:
            Zkp1_simul[:, 0] = self.__randSimulation.rng.multivariate_normal(
                mean=self.mz0[:, 0], cov=self.Pz0
            )

        Xkp1_simul, Ykp1_simul = np.split(Zkp1_simul, [self.dim_x])
        k = 0
        yield k, Xkp1_simul, Ykp1_simul

        # Subsequent steps — propagate state and sample process noise
        noise_z = np.zeros((self.dim_xy, 1))
        # Factor the noise covariance once (a change of param.mQ during the
        # simulation is not followed). Same draws as rng.multivariate_normal(0, cov),
        # which redoes this SVD at every call.
        rng = self.__randSimulation.rng
        n_w = self.dim_x if self.param.augmented else self.dim_xy
        cov_w = np.asarray(self.param.mQ, dtype=float)[:n_w, :n_w]
        rng.multivariate_normal(np.zeros(n_w), cov_w, size=0)  # numpy's own validity warning, once
        u_w, s_w, _ = np.linalg.svd(cov_w)
        factor_T = (u_w * np.sqrt(s_w)).T

        while N is None or k < N:

            # ── Noise sampling ───────────────────────────────────────────────
            noise_z[:n_w, 0] = (rng.standard_normal((1, n_w)) @ factor_T)[0]
            if self.param.augmented:
                # Observation noise = last dim_y components of the state noise
                # (augmented model: v^y is a function of v^x)
                noise_z[self.dim_x :, 0] = noise_z[
                    self.dim_x - self.dim_y : self.dim_x, 0
                ]

            # ── Propagation ──────────────────────────────────────────────────
            Zkp1_simul = self.param.g(Zkp1_simul, noise_z, self.dt)

            # ── Deterministic control: add G·u_k to the n→n+1 transition ──────
            if G is not None and k < u_norm.shape[0]:
                Zkp1_simul = Zkp1_simul + G @ u_norm[k]

            # ── Emission ─────────────────────────────────────────────────────
            Xkp1_simul, Ykp1_simul = Zkp1_simul[: self.dim_x], Zkp1_simul[self.dim_x :]
            k += 1
            yield k, Xkp1_simul, Ykp1_simul

    # ------------------------------------------------------------------
    # Covariance diagnostics
    # ------------------------------------------------------------------

    def _check_covariance(
        self, mat: np.ndarray, k: int, name: str = "", ref: np.ndarray | None = None
    ) -> None:
        """
        Check whether a matrix is a valid covariance matrix using
        :class:`CovarianceMatrix` diagnostics.

        For augmented models, only the cheap NaN/Inf guard runs — the
        full PSD diagnostics are skipped because the projection / Schur
        structure can produce semi-definite blocks that the generic
        diagnostic flags as invalid. For other models, attempts
        Tikhonov regularisation on FAIL status, mutates ``mat`` in
        place, and logs the regularisation (``ε`` and min-eigenvalue
        before/after) before raising on hard failure.

        Parameters
        ----------
        mat : np.ndarray
            Matrix to validate, shape ``(n, n)``.
        k : int
            Current time step index, used in log messages.
        name : str, optional
            Name of the matrix, used in log messages.
        ref : np.ndarray, optional
            Variances the matrix was computed from: an eigenvalue that is negative by
            their rounding only is accepted.

        Raises
        ------
        CovarianceError
            If the matrix contains NaN/Inf, or if it is not a valid
            covariance matrix and either ``strict_covariance`` is ``True`` or
            regularization fails. Successful regularisations are recorded in
            ``covariance_regularisations``.
        """
        # Cheap NaN/Inf guard — applies to ALL models, including augmented:
        # a NaN/Inf entry is always a real numerical failure that must surface.
        # The largest |entry| is NaN or Inf exactly when some entry is.
        scale = np.abs(mat).max()
        if not math.isfinite(scale):
            raise CovarianceError(
                f"Step {k}: {name} contains NaN or Inf entries.",
                matrix_name=name,
                step=k,
            )

        if self.param.augmented:
            return

        # Fast path: a computed covariance is valid iff it is symmetric (within
        # symmetry_fail) and has no eigenvalue below -psd_tol, relative to its largest
        # eigenvalue (what the rounding of the other components leaves) or in its
        # correlation form (any units), or relative to ``ref``. A singular covariance and a large condition
        # number are valid. The full report took most of the filter's time.
        if scale == 0.0 or (mat.size == 1 and mat.flat[0] >= 0.0):
            return
        mat_T = mat.T
        size = scale if ref is None else max(scale, ref.max())
        if np.abs(mat - mat_T).max() / size <= _COV_TOL.symmetry_fail:
            w, tol = np.linalg.eigvalsh(0.5 * (mat + mat_T)), psd_tol(len(mat))
            if w[0] >= -tol * w[-1]:
                return
            s = correlation_form(mat)[1] if ref is None else np.sqrt(np.where(ref > 0.0, ref, scale))
            if np.linalg.eigvalsh(0.5 * (mat + mat_T) / np.outer(s, s))[0] >= -tol:
                return

        report = CovarianceMatrix(mat).check()
        if not report.is_valid:
            if self.strict_covariance:
                raise CovarianceError(
                    f"Step {k}: {name} is not a valid covariance matrix "
                    f"(strict_covariance=True, no regularisation).",
                    matrix_name=name,
                    step=k,
                )
            try:
                result = CovarianceMatrix(mat).regularize()
            except (ValueError, RuntimeError) as e:
                raise CovarianceError(
                    f"Step {k}: {name} is not a valid covariance matrix "
                    f"and could not be regularized.",
                    matrix_name=name,
                    step=k,
                ) from e

            mat[:] = result.matrix_regularized
            self.covariance_regularisations.append(
                {
                    "step": k,
                    "name": name,
                    "eps": result.eps_applied,
                    "min_eig_before": result.min_eigenvalue_before,
                    "min_eig_after": result.min_eigenvalue_after,
                }
            )
            logger.warning(
                "Step %d: %s regularised in place "
                "(eps=%.3g, min_eig %.3g → %.3g).",
                k,
                name,
                result.eps_applied,
                result.min_eigenvalue_before,
                result.min_eigenvalue_after,
            )

    def _warn_weak_gain(self, weak_steps: int, n_records: int) -> None:
        """Say once per backward pass that the smoothed covariances may be wrong."""
        if weak_steps:
            logger.warning(
                "%s: the backward recursion loses digits at %d of %d steps, where a direction is "
                "almost known exactly or the filtered covariance is far above the smoothed one: "
                "the smoothed covariances can be wrong. On a linear model, compare with "
                "Linear_PKS(method='MBF') if there are fewer noise sources than variables, and "
                "with method='MF-info' if the prior is broad and the sensor accurate.",
                self.__class__.__name__,
                weak_steps,
                n_records,
            )

    def _check_invertible(self, mat: np.ndarray, k: int, name: str = "") -> bool:
        """
        Check whether a matrix is invertible using :class:`InvertibleMatrix`
        diagnostics.

        Logs a warning on WARNING status and the full diagnostic report at
        DEBUG level. Raises on FAIL status.

        Parameters
        ----------
        mat : np.ndarray
            Matrix to validate, shape ``(n, n)``.
        k : int
            Current time step index, used in log messages.
        name : str, optional
            Name of the matrix, used in log messages.

        Returns
        -------
        bool
            ``True`` if the matrix is invertible (is_valid).

        Raises
        ------
        InvertibilityError
            If the matrix is not invertible (FAIL status).
        """
        # Fast path: below _INV_FAST_COND no check of the full report can FAIL
        # (Hadamard ratio >= 1/cond > det_fail, relative residual ~ n eps << residual_fail,
        # full numerical rank), so the verdict is the same at a fraction of the cost.
        if mat.ndim == 2 and mat.shape[0] == mat.shape[1]:
            if mat.size == 1:
                # 1 x 1: the only singular value is |entry|, the condition number is 1
                value = mat.flat[0]
                if math.isfinite(value) and value != 0:
                    return True
            sv = np.linalg.svd(mat, compute_uv=False)
            if np.all(np.isfinite(sv)) and sv[-1] > 0 and sv[0] < _INV_FAST_COND * sv[-1]:
                return True

        # The matrices checked here are covariances: judge the correlation form, so
        # that the verdict does not depend on the units (nor does Cholesky).
        if np.isfinite(mat).all() and mat.diagonal().min() > 0.0:
            report = InvertibleMatrix(correlation_form(mat)[0]).check()
        else:
            report = InvertibleMatrix(mat).check()

        if not report.is_valid:
            raise InvertibilityError(
                f"Step {k}: matrix {name} is not invertible (FAIL).",
                matrix_name=name,
                step=k,
            )

        return report.is_valid

    # ------------------------------------------------------------------
    # First estimate
    # ------------------------------------------------------------------

    def _firstEstimate(
        self,
        generator: Generator[tuple[int, np.ndarray | None, np.ndarray], None, None],
    ) -> PKFStep:
        """
        Compute the initial filter estimate from the first data point.

        The initial state estimate is obtained via Gaussian conditioning
        of the prior ``p(x_0)`` on the first observation ``y_0``:

            X_update   = mu_x + Sigma_xy @ Sigma_yy^{-1} @ (y - mu_y)
            PXX_update = Sigma_xx - Sigma_xy @ Sigma_yy^{-1} @ Sigma_yx

        Parameters
        ----------
        generator : Generator
            Data generator yielding ``(k, x_true, y_observed)`` tuples.

        Returns
        -------
        PKFStep
            The first filter step with predicted and updated estimates.

        Raises
        ------
        ParamError
            If ``y_0`` contains NaN (missing observations are not supported
            at the first step).
        InvertibilityError
            If ``Sigma22`` (prior observation covariance) is not invertible.
        CovarianceError
            If ``PXXkp1_update`` is not a valid covariance matrix.
        StepValidationError
            If ``PKFStep`` construction fails due to invalid data.
        """

        k, xkp1, ykp1 = next(generator)
        self._validate_observed_y(k, ykp1)

        # Gaussian conditioning on the first observation
        mu_x0, mu_y0 = np.split(self.mz0, [self.dim_x])
        Sigma11 = self.Pz0[: self.dim_x, : self.dim_x]
        Sigma12 = self.Pz0[: self.dim_x, self.dim_x :]
        Sigma21 = self.Pz0[self.dim_x :, : self.dim_x]
        Sigma22 = self.Pz0[self.dim_x :, self.dim_x :]

        # Validate Sigma22 before inversion — raises InvertibilityError on failure
        self._check_invertible(Sigma22, k, name="Sigma22")

        # Cholesky-based solve — more stable than forming Σ₂₂⁻¹ explicitly.
        try:
            c22, low22 = cho_factor(Sigma22)
            Xkp1_update: np.ndarray = mu_x0 + Sigma12 @ cho_solve(
                (c22, low22), ykp1 - mu_y0
            )
            PXXkp1_update: np.ndarray = Sigma11 - Sigma12 @ cho_solve(
                (c22, low22), Sigma21
            )
        except (LinAlgError, ValueError) as e:
            raise CovarianceError(
                f"Step {k}: Cholesky factorisation failed — Sigma22 may not be "
                f"positive definite.",
                matrix_name="Sigma22",
                step=k,
            ) from e

        # Validate updated covariance — raises CovarianceError on failure
        PXXkp1_update = drop_rounding(PXXkp1_update, Sigma11.diagonal())
        self._check_covariance(PXXkp1_update, k, name="PXXkp1_update", ref=Sigma11.diagonal())

        try:
            step = PKFStep(
                k=k,
                xkp1=xkp1.copy() if xkp1 is not None else None,
                ykp1=ykp1.copy(),
                Xkp1_predict=np.zeros((self.dim_x, 1)),
                PXXkp1_predict=self.eye_dim_x.copy(),
                ikp1=self.zeros_dim_y_1.copy(),
                Skp1=self.eye_dim_y.copy(),
                Kkp1=self.zeros_dim_x_y.copy(),
                Xkp1_update=Xkp1_update.copy(),
                PXXkp1_update=PXXkp1_update,
            )
        except (ValueError, LinAlgError) as e:
            raise StepValidationError(
                f"Step {k}: PKFStep construction failed in _firstEstimate.",
                step=k,
            ) from e

        self.history.record(step)
        if self.verbose > 1:
            rich_show_fields(step, title="First Estimate")

        return step

    # ------------------------------------------------------------------
    # Update step
    # ------------------------------------------------------------------

    def _nextUpdating(
        self,
        k: int,
        xkp1: np.ndarray | None,
        ykp1: np.ndarray,
        Zkp1_predict: np.ndarray,
        Pkp1_predict: np.ndarray,
        store: bool = True,
    ) -> PKFStep:
        """
        Perform one Kalman update step given a new observation.

        Computes the innovation, Kalman gain, and updated state estimate.
        The updated covariance is computed using the numerically stable
        Joseph form to preserve positive semi-definiteness.

        Parameters
        ----------
        k : int
            Current time step index.
        xkp1 : np.ndarray or None
            Ground truth state at step ``k``, shape ``(dim_x, 1)``.
            ``None`` if unavailable.
        ykp1 : np.ndarray
            Observation vector at step ``k``, shape ``(dim_y, 1)``.
        Zkp1_predict : np.ndarray
            Augmented predicted state ``[X_predict; Y_predict]``,
            shape ``(dim_xy, 1)``.
        Pkp1_predict : np.ndarray
            Augmented predicted covariance matrix, shape ``(dim_xy, dim_xy)``.
        store : bool, optional
            Whether to record the step in the history tracker (default ``True``).

        Returns
        -------
        PKFStep
            The updated filter step.

        Raises
        ------
        ParamError
            If ``ykp1`` contains NaN (a missing observation must be handled
            by the caller before reaching the update).
        InvertibilityError
            If the innovation covariance ``Skp1`` is not invertible.
        CovarianceError
            If the Cholesky factorisation fails or the updated covariance
            ``PXXkp1_update`` is not a valid covariance matrix.
        StepValidationError
            If ``PKFStep`` construction fails due to invalid data.
        """
        self._validate_observed_y(k, ykp1)

        Xkp1_predict, Ykp1_predict = Zkp1_predict[: self.dim_x], Zkp1_predict[self.dim_x :]
        PXXkp1_predict = Pkp1_predict[: self.dim_x, : self.dim_x]
        PXYkp1_predict = Pkp1_predict[: self.dim_x, self.dim_x :]
        _PYXkp1_predict = Pkp1_predict[self.dim_x :, : self.dim_x]
        PYYkp1_predict = Pkp1_predict[self.dim_x :, self.dim_x :]

        ikp1: np.ndarray = ykp1 - Ykp1_predict
        Skp1: np.ndarray = PYYkp1_predict.copy()

        # Validate innovation covariance — raises InvertibilityError on failure
        self._check_invertible(Skp1, k, name="Skp1")

        # Kalman gain via Cholesky solve — more stable than direct inversion
        try:
            c, low = cho_factor(Skp1)
            Kkp1: np.ndarray = PXYkp1_predict @ cho_solve((c, low), self.eye_dim_y)
        except (LinAlgError, ValueError) as e:
            raise CovarianceError(
                f"Step {k}: Cholesky factorisation failed — Skp1 may not be "
                f"positive definite.",
                matrix_name="Skp1",
                step=k,
            ) from e

        Xkp1_update: np.ndarray = Xkp1_predict + Kkp1 @ ikp1

        # Joseph form for numerical stability
        Joseph_factor: np.ndarray = np.vstack((self.eye_dim_x, -Kkp1.T))
        PXXkp1_update_Joseph: np.ndarray = (
            Joseph_factor.T @ Pkp1_predict @ Joseph_factor
        )

        # Validate updated covariance — raises CovarianceError on failure
        ref = PXXkp1_predict.diagonal()
        if self._points_rounding:
            ref = ref + np.abs(Xkp1_predict[:, 0]) * np.sqrt(np.abs(ref))
        PXXkp1_update_Joseph = drop_rounding(PXXkp1_update_Joseph, ref)
        self._check_covariance(PXXkp1_update_Joseph, k, name="PXXkp1_update_Joseph", ref=ref)

        try:
            step = PKFStep(
                k=k,
                xkp1=xkp1.copy() if xkp1 is not None else None,
                ykp1=ykp1.copy(),
                Xkp1_predict=Xkp1_predict.copy(),
                PXXkp1_predict=PXXkp1_predict.copy(),
                ikp1=ikp1,  # these five arrays were created in this call
                Skp1=Skp1,
                Kkp1=Kkp1,
                Xkp1_update=Xkp1_update,
                PXXkp1_update=PXXkp1_update_Joseph,
            )
        except (ValueError, LinAlgError) as e:
            raise StepValidationError(
                f"Step {k}: PKFStep construction failed in _nextUpdating.",
                step=k,
            ) from e

        if store:
            self.history.record(step)

        if self.verbose > 1:
            rich_show_fields(step, title=f"Step {k} Update")

        return step

    def _validate_observed_y(self, k: int, ykp1: np.ndarray) -> None:
        """
        Reject a NaN or infinite observation at an update site.

        Only ``Linear_PKF.process_filter`` supports missing observations
        (all-NaN ``y``), and it intercepts them before reaching the update
        methods. Everywhere else a non-finite observation would silently propagate
        NaN means past the covariance checks, which never involve ``y``.

        Raises
        ------
        ParamError
            If ``ykp1`` contains at least one NaN or Inf.
        """
        if not np.isfinite(np.asarray(ykp1, dtype=float)).all():
            raise ParamError(
                f"Step {k}: observation contains NaN or Inf. Missing observations "
                f"(all-NaN y) are only supported by Linear_PKF.process_filter."
            )

    # ------------------------------------------------------------------
    # Missing-observation step (no update)
    # ------------------------------------------------------------------

    def _noUpdate(
        self,
        k: int,
        xkp1: np.ndarray | None,
        ykp1: np.ndarray,
        Zkp1_predict: np.ndarray,
        Pkp1_predict: np.ndarray,
        store: bool = True,
    ) -> PKFStep:
        """
        Record a prediction-only step for a missing observation.

        The posterior equals the prior (no update): the predicted and updated
        fields coincide and the innovation fields (``ikp1``/``Skp1``/``Kkp1``)
        stay ``None``. The FULL joint posterior (= the predicted joint, with
        nonzero Y and cross blocks) is stored on the step as
        ``Zkp1_joint``/``PZZkp1_joint`` so that smoothers can read it; the
        caller remains responsible for carrying it to the next prediction
        (exact marginalisation over the missing ``y`` — see
        ``Linear_PKF.process_filter``).

        Parameters
        ----------
        k : int
            Current time step index.
        xkp1 : np.ndarray or None
            Ground truth state at step ``k``; ``None`` if unavailable.
        ykp1 : np.ndarray
            The all-NaN gap marker, shape ``(dim_y, 1)``, recorded as-is.
        Zkp1_predict : np.ndarray
            Augmented predicted state ``[X_predict; Y_predict]``,
            shape ``(dim_xy, 1)``.
        Pkp1_predict : np.ndarray
            Augmented predicted covariance matrix, shape ``(dim_xy, dim_xy)``.
        store : bool, optional
            Whether to record the step in the history tracker (default ``True``).

        Returns
        -------
        PKFStep
            The prediction-only filter step.

        Raises
        ------
        StepValidationError
            If ``PKFStep`` construction fails due to invalid data.
        """
        Xkp1_predict = Zkp1_predict[: self.dim_x]
        PXXkp1_predict = Pkp1_predict[: self.dim_x, : self.dim_x]

        try:
            step = PKFStep(
                k=k,
                xkp1=xkp1.copy() if xkp1 is not None else None,
                ykp1=ykp1.copy(),
                Xkp1_predict=Xkp1_predict.copy(),
                PXXkp1_predict=PXXkp1_predict.copy(),
                Xkp1_update=Xkp1_predict.copy(),
                PXXkp1_update=PXXkp1_predict.copy(),
                Zkp1_joint=Zkp1_predict.copy(),
                PZZkp1_joint=Pkp1_predict.copy(),
            )
        except (ValueError, LinAlgError) as e:
            raise StepValidationError(
                f"Step {k}: PKFStep construction failed in _noUpdate.",
                step=k,
            ) from e

        if store:
            self.history.record(step)

        if self.verbose > 1:
            rich_show_fields(step, title=f"Step {k} Missing observation (no update)")

        return step
