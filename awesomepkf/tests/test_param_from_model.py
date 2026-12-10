"""ParamLinear.from_model / ParamNonLinear.from_model: build the parameter object from a model instance."""

import numpy as np

from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear


def _by_hand(cls, model):
    params = model.get_params().copy()
    dim_x, dim_y = params.pop("dim_x"), params.pop("dim_y")
    return cls(0, dim_x, dim_y, **params)


class TestParamFromModel:
    def test_linear_matches_manual_construction(self):
        model = ModelFactoryLinear.create("model_x2_y2_AQ_pairwise")
        p, q = ParamLinear.from_model(model), _by_hand(ParamLinear, model)
        assert isinstance(p, ParamLinear)
        assert (p.dim_x, p.dim_y) == (2, 2)
        for name in ("A", "B", "mQ", "mz0", "Pz0"):
            np.testing.assert_array_equal(getattr(p, name), getattr(q, name))

    def test_nonlinear_matches_manual_construction(self):
        model = ModelFactoryNonLinear.create("model_x2_y1_pairwise")
        p, q = ParamNonLinear.from_model(model), _by_hand(ParamNonLinear, model)
        assert isinstance(p, ParamNonLinear)
        assert (p.dim_x, p.dim_y) == (2, 1)
        for name in ("mQ", "mz0", "Pz0"):
            np.testing.assert_array_equal(getattr(p, name), getattr(q, name))
        z, w = np.ones((3, 1)), np.zeros((3, 1))
        np.testing.assert_allclose(p.g(z, w, 0.1), q.g(z, w, 0.1))

    def test_model_params_are_not_mutated(self):
        model = ModelFactoryNonLinear.create("model_x1_y1_pairwise")
        before = set(model.get_params())
        ParamNonLinear.from_model(model)
        ParamNonLinear.from_model(model)  # a second call must still find dim_x / dim_y
        assert set(model.get_params()) == before

    def test_verbose_is_passed_through(self):
        model = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise")
        assert ParamLinear.from_model(model, verbose=1).verbose == 1
