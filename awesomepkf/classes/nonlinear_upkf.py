"""
####################################################################
Unscented Pairwise Kalman filter (UPKF) implementation
####################################################################
"""

from __future__ import annotations

import itertools
from collections.abc import Generator

import numpy as np

from awesomepkf.classes.pkf import PKF
from awesomepkf.classes.sigma_points_set import SigmaPointsSet
from awesomepkf.utils.exceptions import (
    FilterError,
    InvertibilityError,
    NumericalError,
    ParamError,
)
from awesomepkf.utils.numerics import own_copies

__all__ = ["NonLinear_UPKF"]


class NonLinear_UPKF(PKF):
    """
    Unscented Pairwise Kalman Filter (UPKF).

    Extends :class:`PKF` by introducing the UPKF.
    """

    _points_rounding = True

    def __init__(
        self,
        param,
        sigmaSet: str,
        sKey: int | None = None,
        verbose: int = 0,
    ) -> None:
        """
        Initialise the UPKF filter.

        Parameters
        ----------
        param : ParamLinear | ParamNonLinear
            Model parameters.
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
        super().__init__(param, sKey, verbose)

        available_sigma_sets = tuple(SigmaPointsSet.registry)
        try:
            cls = SigmaPointsSet.registry[sigmaSet]
        except KeyError as e:
            raise ParamError(
                f"Unknown sigma-point set: {sigmaSet!r}. "
                f"Available: {available_sigma_sets}."
            ) from e

        self.sigma_point_set_obj = cls(
            dim=2 * self.dim_x + self.dim_y, param=self.param
        )

    def process_filter(
        self,
        N: int | None = None,
        data_generator: Generator[tuple[int, np.ndarray, np.ndarray], None, None] | None = None,
    ) -> Generator[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Runs the UPKF filter as a generator.

        Parameters
        ----------
        N : int, optional
            Maximum number of time steps. If ``None``, runs until the data generator is exhausted.
        data_generator : Generator, optional
            External data generator. If ``None``, the internal generator is used.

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
            If ``N`` is not a strictly positive integer or ``None``
            (raised by :meth:`_validate_N` in the parent).
        InvertibilityError
            If the innovation covariance matrix ``Skp1`` is not
            invertible during the update step.
        NumericalError
            If the predicted covariance matrix ``Pkp1_predict`` is not
            valid (raised by :meth:`_check_covariance`).
        FilterError
            If an unexpected error occurs during the update step.
        """
        self._validate_N(N, has_generator=data_generator is not None)
        self._reset_run_state()

        generator = (
            data_generator if data_generator is not None else self._data_generation()
        )

        # --- First estimate -----------------------------------------------------------
        step = self._firstEstimate(generator)
        if step.xkp1 is None:
            self.ground_truth = False

        yield step.k, *own_copies(step.xkp1, step.ykp1, step.Xkp1_predict, step.Xkp1_update)

        # --- Subsequent steps ---------------------------------------------------------
        za = np.zeros((2 * self.dim_x + self.dim_y, 1))
        Pa_base = np.zeros((2 * self.dim_x + self.dim_y, 2 * self.dim_x + self.dim_y))
        Pa_base[self.dim_x :, self.dim_x :] = self.param.mQ
        Pkp1_predict = self.zeros_dim_xy_xy.copy()

        for _ in itertools.count() if N is None else range(N):

            # Sigma points and their propagation through g
            za[: self.dim_x] = step.Xkp1_update
            Pa = Pa_base.copy()
            Pa[: self.dim_x, : self.dim_x] = step.PXXkp1_update

            sigma_without_y = self.sigma_point_set_obj._sigma_point(za, Pa)

            # Vectorisation : stack (n_sigma, 2*dim_x + dim_y, 1)
            sigma_stack = np.array(sigma_without_y)  # (n_sigma, 2*dim_x+dim_y, 1)
            n_sigma = sigma_stack.shape[0]
            ykp1_tiled = np.tile(step.ykp1, (n_sigma, 1, 1))  # (n_sigma, dim_y, 1)

            # Insert ykp1 between the first dim_x elements and the rest (process noise)
            sigma_with_y = np.concatenate(
                [
                    sigma_stack[:, : self.dim_x, :],  # (n_sigma, dim_x, 1)
                    ykp1_tiled,  # (n_sigma, dim_y, 1)
                    sigma_stack[:, self.dim_x :, :],  # (n_sigma, dim_x, 1)
                ],
                axis=1,
            )  # (n_sigma, dim_xy + dim_x, 1)

            # Vectorised call to g — single batch call instead of n_sigma scalar calls
            z_batch, noise_batch = sigma_with_y[:, : self.dim_xy], sigma_with_y[:, self.dim_xy :]
            sigma_propag = self.param.g(
                z_batch, noise_batch, self.dt
            )  # (n_sigma, dim_xy, 1)

            # Prediction
            Zkp1_predict = np.sum(
                self.sigma_point_set_obj.Wm[:, None, None] * sigma_propag, axis=0
            )

            diffs = sigma_propag - Zkp1_predict  # (n_sigma, dim_xy, 1)
            Pkp1_predict = np.einsum(
                "i,ijk,ilk->jl", self.sigma_point_set_obj.Wc, diffs, diffs
            )
            # Force exact symmetry — protects the downstream Cholesky / Joseph
            # form against eps-level asymmetry from the einsum accumulation.
            Pkp1_predict = 0.5 * (Pkp1_predict + Pkp1_predict.T)
            if self._predictions is not None:  # with Cov(X_n, Z_{n+1})
                cross_X = np.einsum(
                    "i,ijk,ilk->jl", self.sigma_point_set_obj.Wc,
                    sigma_stack[:, : self.dim_x] - step.Xkp1_update, diffs,
                )
                # a copy: the check below can regularise the covariance in place
                self._predictions.append((Zkp1_predict, Pkp1_predict.copy(), cross_X))

            # Validate predicted covariance — raises CovarianceError if invalid
            self._check_covariance(Pkp1_predict, step.k, name="Pkp1_predict")

            # Consume the next observation
            try:
                new_k, new_xkp1, new_ykp1 = next(generator)
            except StopIteration:
                return  # Data generator exhausted — normal stop, not an error

            # Update step — custom exceptions propagate naturally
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
