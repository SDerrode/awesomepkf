import sympy as sp

from awesomepkf.models.nonlinear import ModelFactoryNonLinear
from awesomepkf.models.nonlinear.base_model_fxhx import BaseModelFxHx
from awesomepkf.models.nonlinear.configs import _sm_lotka_volterra
from awesomepkf.utils.exceptions import NumericalError
from awesomepkf.utils.generate_matrix_cov import augment_prior

__all__ = ["Model_x1_y1_LotkaVolterra_augmented"]


class Model_x1_y1_LotkaVolterra_augmented(BaseModelFxHx):
    """
    Version augmentée de Model_x1_y1_LotkaVolterra_pairwise (BaseModelFxHx).

    État augmenté : x_aug = [xA, xB]
        xA = population de proies    (état original x)
        xB = population de prédateurs (observation précédente y)
    dim_x = 2, dim_y = 1, augmented = True.

    Dynamique : le même intégrateur symplectique de Suris que le modèle pairwise
    (bruits log-normaux), de sorte que les deux modèles décrivent le même processus.
    Observation : h(x_aug) = xB (prédateurs).
    """

    def __init__(self):
        self.mod = ModelFactoryNonLinear.create("model_x1_y1_LotkaVolterra_pairwise")
        dim_x = self.mod.dim_x   # 1
        dim_y = self.mod.dim_y   # 1

        super().__init__(
            dim_x=dim_x + dim_y,   # 2
            dim_y=dim_y,           # 1
            model_type="nonlinear",
            augmented=True,
        )

        try:
            self.mQ, self.mz0, self.Pz0 = augment_prior(
                self.mod.mQ, self.mod.mz0, self.mod.Pz0, dim_y
            )
        except (ValueError, IndexError) as e:
            raise NumericalError(
                f"[{self.MODEL_NAME}] Initialization failed: {e}"
            ) from e

    # ------------------------------------------------------------------
    def symbolic_model(self, sx, st, su):
        """
        sx : sp.Matrix(2, 1) -> [xA, xB]  (proies, prédateurs)
        st : sp.Matrix(2, 1) -> [t0, t1]  (bruits de la dynamique)
        su : sp.Matrix(1, 1) -> [u0]      (bruit d'observation, non utilisé dans h)
        """
        sgx, sgy = _sm_lotka_volterra(sx[0:1, :], sx[1:2, :], st[0:1, :], st[1:2, :])
        sfx = sp.Matrix([sgx[0], sgy[0]])
        shx = sp.Matrix([[sx[1]]])
        return sfx, shx
