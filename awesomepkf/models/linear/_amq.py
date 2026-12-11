"""LinearAmQ — linear model parametrised by (A, mQ)."""

import numpy as np

from awesomepkf.classes.matrix_diagnostics import CovarianceMatrix
from awesomepkf.models.linear._base import BaseModelLinear
from awesomepkf.utils.exceptions import NumericalError
from awesomepkf.utils.generate_matrix_cov import augment_prior, init_random_params

__all__ = ["LinearAmQ"]


class LinearAmQ(BaseModelLinear):
    """
    Linear model with transition matrix A and covariance Q.
    B defaults to the identity if not provided.
    """

    def __init__(
        self, dim_x, dim_y, A, mQ, mz0, Pz0, B=None, augmented=False, pairwiseModel=True
    ):
        super().__init__(
            dim_x,
            dim_y,
            model_type="linear_AmQ",
            augmented=augmented,
            pairwiseModel=pairwiseModel,
        )

        try:
            self.A = A
            self.B = B if B is not None else np.eye(A.shape[0])
            self.mQ = mQ
            self.mz0 = mz0
            self.Pz0 = Pz0
        except Exception as e:
            raise NumericalError(
                f"[{self.__class__.__name__}] LinearAmQ: parameter assignment error: {e}"
            ) from e

        if __debug__ and not self.augmented:
            for name, arr in [
                ("mQ", self.mQ),
                ("Pz0", self.Pz0),
                ("B B^T", self.B @ self.B.transpose()),
            ]:
                report = CovarianceMatrix(arr).check()
                if not report.is_valid:
                    raise ValueError(
                        f"Matrix {name} is not a valid covariance: "
                        f"{report.failure_messages}"
                    )

        self._build_symbolic_model()

    _init_random_params = staticmethod(init_random_params)

    def get_params(self):
        return {
            "dim_x": self.dim_x,
            "dim_y": self.dim_y,
            "augmented": self.augmented,
            "pairwiseModel": self.pairwiseModel,
            "g": self.g,
            "f": getattr(self, "_fx", None),
            "h": getattr(self, "_hx", None),
            "jacobiens_g": self.jacobiens_g,
            "A": self.A,
            "B": self.B,
            "mQ": self.mQ,
            "mz0": self.mz0,
            "Pz0": self.Pz0,
            "alpha": self.alpha,
            "beta": self.beta,
            "kappa": self.kappa,
            "lambda_": self.lambda_,
        }

    def classic2pairwise(self, mod):

        try:
            dim_x = mod.dim_x
            dim_y = mod.dim_y
            dim_xy = mod.dim_xy

            F = mod.A
            C = mod.B

            H = np.zeros((dim_y, dim_xy))
            H[:, dim_x:] = np.eye(dim_y)
            D = np.zeros((dim_y, dim_y))

        except (ValueError, IndexError, np.exceptions.AxisError) as e:
            raise NumericalError(
                f"[{mod.__class__.__name__}] Initialization failed: {e}"
            ) from e

        A = np.block(
            [
                [F, np.zeros((dim_xy, dim_y))],
                [H @ F, np.zeros((dim_y, dim_y))],
            ]
        )
        B = np.block(
            [
                [C, np.zeros((dim_xy, dim_y))],
                [H @ C, D],
            ]
        )

        mQ, mz0, Pz0 = augment_prior(mod.mQ, mod.mz0, mod.Pz0, dim_y)

        return (dim_xy, dim_y, A, mQ, mz0, Pz0, B)
