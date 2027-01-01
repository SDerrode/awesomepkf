from typing import Any

import numpy as np

from awesomepkf.classes.matrix_diagnostics import CovarianceMatrix
from awesomepkf.utils.exceptions import CovarianceError, ParamError

__all__ = ["ParamNonLinear"]


# ----------------------------------------------------------------------
# ParamNonLinear class
# ----------------------------------------------------------------------
class ParamNonLinear:
    """
    Manage Non linear parameters with optional debug checks.

    Attributes:
        verbose: logging level
        dim_x, dim_y, dim_xy: state and observation dimensions
        kwargs: models parameters
    """

    @classmethod
    def from_model(cls, model, verbose: int = 0) -> "ParamNonLinear":
        """Build the parameters of a nonlinear model instance (e.g. from ``ModelFactoryNonLinear.create``).

        Shorthand for ``ParamNonLinear(verbose, dim_x, dim_y, **params)`` with ``params = model.get_params()``
        stripped of ``dim_x`` and ``dim_y``. The model itself is left unchanged.
        """
        params = dict(model.get_params())
        dim_x, dim_y = params.pop("dim_x"), params.pop("dim_y")
        return cls(verbose, dim_x, dim_y, **params)

    def __init__(self, verbose: int, dim_x: int, dim_y: int, **kwargs) -> None:
        """
        Initialises the nonlinear PKF filter parameters.

        Parameters
        ----------
        verbose : int
            Verbosity level (0, 1 or 2).
        dim_x : int
            State dimension, must be a strictly positive integer.
        dim_y : int
            Observation dimension, must be a strictly positive integer.
        **kwargs
            Model parameters (g, mQ, mz0, Pz0, alpha, beta, etc.).

        Raises
        ------
        ParamError
            If ``dim_x``, ``dim_y`` are not strictly positive integers,
            if ``verbose`` does not belong to ``{0, 1, 2}``, or if ``mQ``,
            ``mz0`` or ``Pz0`` has the wrong size or holds NaN / Inf.
        CovarianceError
            If ``mQ`` or ``Pz0`` are not positive definite (non-augmented model).
        """
        if __debug__:
            if not (isinstance(dim_x, int) and dim_x > 0):
                raise ParamError("dim_x must be a strictly positive integer.")
            if not (isinstance(dim_y, int) and dim_y > 0):
                raise ParamError("dim_y must be a strictly positive integer.")
            if verbose not in [0, 1, 2]:
                raise ParamError("verbose must be 0, 1 or 2.")

        self.dim_x = dim_x
        self.dim_y = dim_y
        self.dim_xy = dim_x + dim_y
        self.verbose = verbose

        self.augmented = kwargs["augmented"]
        self.pairwiseModel = kwargs["pairwiseModel"]
        self.g = kwargs["g"]
        self.f = kwargs["f"]
        self.h = kwargs["h"]

        self._mQ = np.array(kwargs["mQ"], dtype=float)
        self._mz0 = np.array(kwargs["mz0"], dtype=float)
        self._Pz0 = np.array(kwargs["Pz0"], dtype=float)
        if self._mz0.size == self.dim_xy:  # a flat mean is accepted
            self._mz0 = self._mz0.reshape(self.dim_xy, 1)
        for name, arr, n_cols in (
            ("mQ", self._mQ, self.dim_xy), ("mz0", self._mz0, 1), ("Pz0", self._Pz0, self.dim_xy)
        ):
            if arr.shape != (self.dim_xy, n_cols):
                raise ParamError(
                    f"{name} must have shape ({self.dim_xy}, {n_cols}), got {arr.shape}."
                )
            if not np.isfinite(arr).all():
                raise ParamError(f"{name} contains NaN or Inf.")

        # UPKF-specific parameters
        self.alpha = kwargs["alpha"]
        self.beta = kwargs["beta"]
        self.kappa = kwargs["kappa"]
        self.lambda_ = kwargs["lambda_"]

        # EPKF-specific parameters
        self.jacobiens_g = kwargs["jacobiens_g"]

        if __debug__ and not self.augmented:
            self._check_covariance_matrices()

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"<ParamNonLinear(dim_y={self.dim_y}, dim_x={self.dim_x}, "
            f"augmented={self.augmented}, verbose={self.verbose}, "
            f"pairwiseModel={self.pairwiseModel}, verbose={self.verbose}, "
            f"alpha={self.alpha}, beta={self.beta}, "
            f"kappa={self.kappa}, lambda_={self.lambda_}, "
            f"g={self.g}, f={self.f}, h={self.h}"
            ")>"
        )

    # ------------------------------------------------------------------
    # Consistency checks
    # ------------------------------------------------------------------
    def _check_covariance_matrices(self) -> None:
        """
        Checks that ``mQ`` and ``Pz0`` are valid covariance matrices.

        Raises
        ------
        CovarianceError
            If any of the matrices is not positive semi-definite.
        """
        for name, arr in [("mQ", self._mQ), ("Pz0", self._Pz0)]:
            report = CovarianceMatrix(arr).check()
            if not report.is_valid:
                raise CovarianceError(
                    f"Matrix {name!r} is not a valid covariance: "
                    f"{report.failure_messages}",
                    matrix_name=name,
                )

    # ------------------------------------------------------------------
    # Getters / Setters and Properties
    # ------------------------------------------------------------------
    @property
    def mz0(self) -> np.ndarray:
        return self._mz0

    @property
    def Pz0(self) -> np.ndarray:
        return self._Pz0

    @property
    def mQ(self) -> np.ndarray:
        return self._mQ

    @mQ.setter
    def mQ(self, new_Q: np.ndarray) -> None:
        """
        Updates the process noise matrix ``mQ``.

        Parameters
        ----------
        new_Q : np.ndarray
            New covariance matrix, shape ``(dim_xy, dim_xy)``.

        Raises
        ------
        ParamError
            If the shape of ``new_Q`` does not match ``(dim_xy, dim_xy)``.
        CovarianceError
            If ``new_Q`` is not positive definite (non-augmented model).
        """
        new_Q = np.array(new_Q, dtype=float)
        if __debug__ and new_Q.shape != (self.dim_xy, self.dim_xy):
            raise ParamError(
                f"mQ must have shape ({self.dim_xy}, {self.dim_xy}), "
                f"got {new_Q.shape}."
            )
        self._mQ = new_Q
        if __debug__ and not self.augmented:
            report = CovarianceMatrix(self._mQ).check()
            if not report.is_valid:
                raise CovarianceError(
                    "Matrix 'mQ' is not a valid covariance after update: "
                    f"{report.failure_messages}",
                    matrix_name="mQ",
                )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def summary(self) -> None:
        """Display a complete summary of vectors and matrices."""

        def fmt(M: Any) -> str:
            return np.array2string(M, formatter={"float_kind": lambda x: f"{x:6.2f}"})

        print("=== ParamNonLinear Summary ===")
        print(f"dim_x={self.dim_x}, dim_y={self.dim_y}, verbose={self.verbose}\n")
        print("g:\n", self.g)
        print("mQ:\n", fmt(self.mQ))
        print("mz0:\n", fmt(self.mz0))
        print("Pz0:\n", fmt(self.Pz0))

        if self.verbose > 0:
            print("========================")
            print("  Q_xx:\n", fmt(self._mQ[: self.dim_x, : self.dim_x]))
            print(
                "  Q_yy:\n",
                fmt(self._mQ[self.dim_x : self.dim_xy, self.dim_x : self.dim_xy]),
            )
        print("========================")
        if self.verbose > 1:
            print("mQ = np.array(", repr(self.mQ.tolist()), ")")
            print("mz0 = np.array(", repr(self.mz0.tolist()), ")")
            print("Pz0 = np.array(", repr(self.Pz0.tolist()), ")")
