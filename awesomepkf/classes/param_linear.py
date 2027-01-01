from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from awesomepkf.classes.matrix_diagnostics import CovarianceMatrix, StabilityMatrix
from awesomepkf.utils.exceptions import CovarianceError, NumericalError, ParamError
from awesomepkf.utils.numerics import drop_rounding

__all__ = ["ParamLinear"]


# ----------------------------------------------------------------------
# ParamLinear class
# ----------------------------------------------------------------------


class ParamLinear:
    """
    Manage PKF parameters with optional debug checks.

    Attributes:
        verbose: logging level
        dim_x, dim_y, dim_xy: state and observation dimensions
        kwargs: models parameters

    Single source of truth
    ----------------------
    For a linear model the matrices ``A`` and ``B`` held by this object define
    the dynamics. The callables :meth:`g`, :attr:`f`, :attr:`h` and
    :meth:`jacobiens_g` are **evaluated from the current** ``A`` **and** ``B``
    (``g(z, w) = A z + B w``), so they can never disagree with the matrices --
    neither when ``A`` / ``B`` in ``kwargs`` differ from those of the model the
    other entries came from, nor after a call to the ``A`` / ``B`` setters.
    The ``g``, ``f``, ``h`` and ``jacobiens_g`` entries of ``kwargs`` are
    accepted for interface compatibility (they are part of the model's
    ``get_params()``) but are not used.

    Change the parameters *before* creating a filter or smoother. The effect of a
    later change is not defined: ``Linear_PKF`` / ``Linear_PKS`` keep the matrices
    they saw at construction, the EPKF and the UPKF read the new ones at every
    step, and the UKF mixes both.
    """

    @classmethod
    def from_model(cls, model, verbose: int = 0) -> "ParamLinear":
        """Build the parameters of a linear model instance (e.g. from ``ModelFactoryLinear.create``).

        Shorthand for ``ParamLinear(verbose, dim_x, dim_y, **params)`` with ``params = model.get_params()``
        stripped of ``dim_x`` and ``dim_y``. The model itself is left unchanged.
        """
        params = dict(model.get_params())
        dim_x, dim_y = params.pop("dim_x"), params.pop("dim_y")
        return cls(verbose, dim_x, dim_y, **params)

    def __init__(self, verbose: int, dim_x: int, dim_y: int, **kwargs) -> None:
        """
        Initialises the linear PKF filter parameters.

        Parameters
        ----------
        verbose : int
            Verbosity level (0, 1 or 2).
        dim_x : int
            State dimension, must be a strictly positive integer.
        dim_y : int
            Observation dimension, must be a strictly positive integer.
        **kwargs
            Model parameters (matrices A, B, mQ, mz0, Pz0, etc.).

        Raises
        ------
        ParamError
            If ``dim_x``, ``dim_y`` are not strictly positive integers,
            or if ``verbose`` does not belong to ``{0, 1, 2}``.
        ParamError
            If the number of ``kwargs`` parameters does not match any
            known parametrisation (12 or 14 keys).
        CovarianceError
            If a covariance matrix is not positive definite
            during the consistency check.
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

        # Optional deterministic control matrix G (shape (dim_xy, dim_u)).
        # Popped *before* the key-count dispatch below so it does not perturb
        # the 15-/17-key parametrisation check; ``None`` ⇒ no control (default,
        # fully backward compatible).
        G = kwargs.pop("G", None)

        # Two ways to construct the object
        if len(kwargs.keys()) == 15:  # parametrization (A, mQ, mz0, Pz0)
            self.constructorFrom_AB_mQ(
                kwargs["A"], kwargs["B"], kwargs["mQ"], kwargs["mz0"], kwargs["Pz0"]
            )
        elif (
            len(kwargs.keys()) == 17
        ):  # parametrization (sxx, syy, a, b, c, d, e) --> Sigma
            self.constructorFrom_Sigma(
                kwargs["sxx"],
                kwargs["syy"],
                kwargs["a"],
                kwargs["b"],
                kwargs["c"],
                kwargs["d"],
                kwargs["e"],
            )
        else:
            raise ParamError(
                f"The model is not properly parametrised: {list(kwargs.keys())}. "
                f"Expected 12 or 14 keys, got {len(kwargs.keys())}."
            )

        # Optional control matrix G — validate shape (dim_xy, dim_u) if present.
        if G is not None:
            G = np.array(G, dtype=float)
            if __debug__ and (G.ndim != 2 or G.shape[0] != self.dim_xy):
                raise ParamError(
                    f"G must have shape (dim_xy, dim_u) = ({self.dim_xy}, dim_u); "
                    f"got {G.shape}."
                )
        self._G = G

        # Common parameters
        self.augmented = kwargs["augmented"]
        self.pairwiseModel = kwargs["pairwiseModel"]
        # g / f / h / jacobiens_g are NOT taken from kwargs: they are evaluated
        # from this object's own A and B (see the class docstring), so that the
        # matrices are the single source of truth. f and h keep the attribute
        # names used by the UKF.
        self.f = self._fx
        self.h = self._hx

        # UPKF-specific parameters
        self.alpha = kwargs["alpha"]
        self.beta = kwargs["beta"]
        self.kappa = kwargs["kappa"]
        self.lambda_ = kwargs["lambda_"]

        if __debug__:
            self._check_consistency()

    # ------------------------------------------------------------------
    # Dynamics evaluated from the current (A, B) -- single source of truth
    # ------------------------------------------------------------------
    @staticmethod
    def _affine(M: np.ndarray, N: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        """``M v + N w`` for column vectors ``(d, 1)`` or batches ``(n, d, 1)``."""
        if v.ndim == 2:
            return M @ v + N @ w
        return np.einsum("ij,njk->nik", M, v) + np.einsum("ij,njk->nik", N, w)

    def g(self, z: np.ndarray, noise_z: np.ndarray, dt: Any = None) -> np.ndarray:
        """Couple transition ``g(z, w) = A z + B w`` with the current ``A``, ``B``.

        ``z``, ``noise_z``: ``(dim_xy, 1)`` or ``(n, dim_xy, 1)``.
        """
        try:
            return self._affine(self._A, self._B, z, noise_z)
        except ValueError as e:
            raise NumericalError(f"ParamLinear.g: matrix multiplication error: {e}") from e

    def _fx(self, x: np.ndarray, noise_x: np.ndarray, dt: Any = None) -> np.ndarray:
        """``f(x, w_x) = A_xx x + B_xx w_x`` with the current ``A``, ``B``."""
        dx = self.dim_x
        try:
            return self._affine(self._A[:dx, :dx], self._B[:dx, :dx], x, noise_x)
        except ValueError as e:
            raise NumericalError(f"ParamLinear.f: matrix multiplication error: {e}") from e

    def _hx(self, x: np.ndarray, noise_y: np.ndarray, dt: Any = None) -> np.ndarray:
        """``h(x, w_y) = A_yx x + B_yy w_y`` with the current ``A``, ``B``."""
        dx = self.dim_x
        try:
            return self._affine(self._A[dx:, :dx], self._B[dx:, dx:], x, noise_y)
        except ValueError as e:
            raise NumericalError(f"ParamLinear.h: matrix multiplication error: {e}") from e

    def jacobiens_g(
        self, z: np.ndarray, noise_z: np.ndarray, dt: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Jacobians of ``g``: the current ``(A, B)`` (tiled for a batch)."""
        if z.ndim == 2:
            return self._A, self._B
        n = z.shape[0]
        return np.tile(self._A, (n, 1, 1)), np.tile(self._B, (n, 1, 1))

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"<ParamLinear(dim_y={self.dim_y}, dim_x={self.dim_x}, "
            f"augmented={self.augmented}, verbose={self.verbose}>"
        )

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    def constructorFrom_AB_mQ(
        self,
        A: np.ndarray,
        B: np.ndarray,
        mQ: np.ndarray,
        mz0: np.ndarray,
        Pz0: np.ndarray,
    ) -> None:
        """
        Constructs the parameters from matrices (A, B, mQ, mz0, Pz0).

        Raises
        ------
        NumericalError
            If matrix ``A`` is not stable (eigenvalues outside the
            unit disc).
        """
        self._A = np.array(A, dtype=float)
        stab = StabilityMatrix(self._A)
        if not stab.is_valid():
            stab.summary()
            raise NumericalError(
                "Matrix A is not stable (eigenvalues outside the unit disc).",
                matrix_name="A",
            )

        self._B = np.array(B, dtype=float)
        self._mQ = np.array(mQ, dtype=float)
        self._mz0 = np.array(mz0, dtype=float)
        self._Pz0 = np.array(Pz0, dtype=float)

    def constructorFrom_Sigma(
        self,
        sxx: np.ndarray,
        syy: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        e: np.ndarray,
    ) -> None:
        """
        Constructs the parameters from the sub-blocks of the Sigma matrix.

        Raises
        ------
        CovarianceError
            If the Cholesky factorisation of ``Q1`` fails during the
        computation of ``A`` and ``mQ``.
        """
        self._sxx, self._syy = np.array(sxx), np.array(syy)
        self._a, self._b, self._c, self._d, self._e = map(np.array, [a, b, c, d, e])

        self._update_A_B_mQ_from_Sigma()

    # ------------------------------------------------------------------
    # Update derived matrices
    # ------------------------------------------------------------------
    def _update_A_B_mQ_from_Sigma(self) -> None:
        """
        Raises
        ------
        CovarianceError
            If the Cholesky factorisation of ``Q1`` fails.
        """
        self._Q1 = np.block([[self._sxx, self._b.T], [self._b, self._syy]])
        self._Q2 = np.block([[self._a, self._e], [self._d, self._c]])
        self._Sigma = np.block([[self._Q1, self._Q2.T], [self._Q2, self._Q1]])

        try:
            c, low = cho_factor(self._Q1)
        except Exception as e:
            raise CovarianceError(
                "Cholesky factorisation of Q1 failed — Q1 may not be positive definite.",
                matrix_name="Q1",
            ) from e

        self._A = self._Q2 @ cho_solve((c, low), np.eye(self.dim_xy))
        self._B = np.eye(self.dim_xy)
        self._mQ = drop_rounding(self._Q1 - self._A @ self._Q2.T, self._Q1.diagonal(), floor=0.0)

        self._mz0 = np.zeros((self.dim_xy, 1))
        self._Pz0 = self._Q1.copy()

    # ------------------------------------------------------------------
    # Consistency checks
    # ------------------------------------------------------------------
    def _check_consistency(self) -> None:
        """
        Checks that all covariance matrices are positive definite.

        Raises
        ------
        CovarianceError
            If any of the matrices is not positive semi-definite.
        """

        listMatrix = []
        if not self.augmented:
            listMatrix = [("mQ", self._mQ), ("Pz0", self._Pz0)]

        for name, arr in listMatrix:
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
    def A(self) -> np.ndarray:
        return self._A

    @A.setter
    def A(self, new_A: np.ndarray) -> None:
        """
        Raises
        ------
        CovarianceError
            If the consistency check fails after the update.
        """
        self._A = np.array(new_A, dtype=float)
        if __debug__:
            self._check_consistency()

    @property
    def B(self) -> np.ndarray:
        return self._B

    @B.setter
    def B(self, new_B: np.ndarray) -> None:
        """
        Raises
        ------
        CovarianceError
            If the consistency check fails after the update.
        """
        self._B = np.array(new_B, dtype=float)
        if __debug__:
            self._check_consistency()

    @property
    def mQ(self) -> np.ndarray:
        return self._mQ

    @mQ.setter
    def mQ(self, new_Q: np.ndarray) -> None:
        """
        Raises
        ------
        CovarianceError
            If the consistency check fails after the update.
        """
        self._mQ = np.array(new_Q, dtype=float)
        if __debug__:
            self._check_consistency()

    @property
    def mz0(self) -> np.ndarray:
        return self._mz0

    @property
    def Pz0(self) -> np.ndarray:
        return self._Pz0

    @property
    def G(self) -> np.ndarray | None:
        """Optional deterministic-control matrix, shape ``(dim_xy, dim_u)``.

        ``None`` (the default) means *no control* — the model reduces to the
        plain pairwise transition ``Z_{n+1} = A Z_n + B W_n``.
        """
        return self._G

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def summary(self) -> None:
        def fmt(M: Any) -> str:
            return np.array2string(M, formatter={"float_kind": lambda x: f"{x:6.2f}"})

        print("=== ParamLinear Summary ===")
        print(f"dim_x={self.dim_x}, dim_y={self.dim_y}, verbose={self.verbose}\n")
        print("A:\n", fmt(self.A))
        print("B:\n", fmt(self.B))
        print("mQ:\n", fmt(self.mQ))
        print("mz0:\n", fmt(self.mz0))
        print("Pz0:\n", fmt(self.Pz0))
        print("========================\n")
