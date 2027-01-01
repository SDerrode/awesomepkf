"""Tests for linear and nonlinear model instantiation and structure."""

import re

import numpy as np
import pytest

from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear


@pytest.mark.parametrize("factory, name", [
    (f, n) for f in (ModelFactoryLinear, ModelFactoryNonLinear) for n in f.list_models()
])
def test_latex_model_prints_the_noise_covariance_used(factory, name):
    """A reader must be able to rebuild the model: Q used to be rounded to 2 decimals."""
    m = factory.create(name)
    body = re.search(r"\\mathcal\{Q\} = (?:\\left\[)?\\begin\{\w+\}(.*?)\\end", m.latex_model(), re.S).group(1)
    printed = np.array([[float(c.replace(" ", "")) for c in row.split("&")] for row in body.split(r"\\")])
    np.testing.assert_allclose(printed, m.mQ, rtol=1e-3)


class TestLinearModels:

    @pytest.mark.parametrize("model_name, dim_x, dim_y", [
        ("model_x1_y1_AQ_pairwise", 1, 1),
        ("model_x1_y1_AQ_classic",  1, 1),
        ("model_x2_y2_AQ_pairwise", 2, 2),
        ("model_x3_y1_AQ_pairwise", 3, 1),
    ])
    def test_dimensions(self, model_name, dim_x, dim_y):
        m = ModelFactoryLinear.create(model_name)
        assert m.dim_x == dim_x
        assert m.dim_y == dim_y
        assert m.dim_xy == dim_x + dim_y

    @pytest.mark.parametrize("model_name", [
        "model_x1_y1_AQ_pairwise",
        "model_x2_y2_AQ_pairwise",
        "model_x3_y1_AQ_pairwise",
    ])
    def test_matrix_shapes(self, model_name):
        m = ModelFactoryLinear.create(model_name)
        dxy = m.dim_xy
        assert m.A.shape  == (dxy, dxy)
        assert m.B.shape  == (dxy, dxy)
        assert m.mQ.shape == (dxy, dxy)

    @pytest.mark.parametrize("model_name", [
        "model_x1_y1_AQ_pairwise",
        "model_x2_y2_AQ_pairwise",
        "model_x3_y1_AQ_pairwise",
    ])
    def test_mQ_positive_semidefinite(self, model_name):
        m = ModelFactoryLinear.create(model_name)
        eigvals = np.linalg.eigvalsh(m.mQ)
        assert np.all(eigvals >= -1e-10), f"mQ not PSD: min eigenvalue = {eigvals.min()}"

    def test_pairwise_flag(self):
        m = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise")
        assert m.pairwiseModel is True

    def test_classic_flag(self):
        m = ModelFactoryLinear.create("model_x1_y1_AQ_classic")
        assert m.pairwiseModel is False

    @pytest.mark.parametrize("model_name", ModelFactoryLinear.list_models())
    def test_latex_model(self, model_name):
        # LinearSigma used to lack mQ, so latex_model() raised AttributeError.
        tex = ModelFactoryLinear.create(model_name).latex_model()
        assert r"\mathcal{Q}" in tex

    @pytest.mark.parametrize("model_name", [
        "model_x1_y1_Sigma_pairwise",
        "model_x2_y2_Sigma_pairwise",
        "model_x3_y1_Sigma_pairwise",
    ])
    def test_sigma_mQ_matches_param(self, model_name):
        # The model's mQ is the joint noise covariance ParamLinear derives from (sxx, syy, a..e).
        from awesomepkf.classes.param_linear import ParamLinear

        m = ModelFactoryLinear.create(model_name)
        p = m.get_params().copy()
        dim_x, dim_y = p.pop("dim_x"), p.pop("dim_y")
        param = ParamLinear(0, dim_x, dim_y, **p)
        np.testing.assert_allclose(m.mQ, param.mQ, atol=1e-12)
        assert np.linalg.eigvalsh((m.mQ + m.mQ.T) / 2).min() > 0


class TestNonlinearModels:

    def test_x2y1_dimensions(self):
        m = ModelFactoryNonLinear.create("model_x2_y1_pairwise")
        assert m.dim_x == 2
        assert m.dim_y == 1
        assert m.dim_xy == 3

    def test_x1y1_dimensions(self):
        m = ModelFactoryNonLinear.create("model_x1_y1_pairwise")
        assert m.dim_x == 1
        assert m.dim_y == 1
        assert m.dim_xy == 2

    def test_x1y1_sincoupling_dimensions(self):
        m = ModelFactoryNonLinear.create("model_x1_y1_SinCoupling_pairwise")
        assert m.dim_x == 1
        assert m.dim_y == 1
        assert m.dim_xy == 2

    def test_transition_callable(self):
        m = ModelFactoryNonLinear.create("model_x2_y1_pairwise")
        z = np.zeros((m.dim_xy, 1))
        noise = np.zeros((m.dim_xy, 1))
        result = m.g(z, noise, dt=1)
        assert result.shape == (m.dim_xy, 1)

    def test_transition_callable_sincoupling(self):
        m = ModelFactoryNonLinear.create("model_x1_y1_SinCoupling_pairwise")
        z = np.zeros((m.dim_xy, 1))
        noise = np.zeros((m.dim_xy, 1))
        result = m.g(z, noise, dt=1)
        assert result.shape == (m.dim_xy, 1)

    def test_prior_shapes(self):
        m = ModelFactoryNonLinear.create("model_x2_y1_pairwise")
        assert m.mz0.shape == (m.dim_xy, 1)
        assert m.Pz0.shape == (m.dim_xy, m.dim_xy)

    def test_get_params_keys(self):
        m = ModelFactoryNonLinear.create("model_x2_y1_pairwise")
        p = m.get_params()
        for key in ("dim_x", "dim_y", "mQ", "mz0", "Pz0", "augmented", "pairwiseModel"):
            assert key in p, f"Missing key: {key}"


@pytest.mark.parametrize("model_name", ModelFactoryNonLinear.list_models())
def test_jacobians_of_g_match_finite_differences(model_name):
    """``jacobiens_g`` must return dg/dz and dg/dw at w = 0 — including when the noise
    is not additive (multiplicative models), where dg/dw is not [[I, 0], [dh/dx, I]]."""
    model = ModelFactoryNonLinear.create(model_name)
    d = model.dim_xy
    rng = np.random.default_rng(0)
    sd = np.sqrt(np.abs(np.diag(model.Pz0))).reshape(d, 1)
    z = model.mz0.reshape(d, 1) + 0.5 * sd * rng.standard_normal((d, 1))
    w0 = np.zeros((d, 1))
    An, Bn = model.jacobiens_g(z, w0, 1)
    eps = 1e-6
    A_fd, B_fd = np.zeros((d, d)), np.zeros((d, d))
    for j in range(d):
        e = np.zeros((d, 1))
        e[j] = eps
        A_fd[:, j] = ((model.g(z + e, w0, 1) - model.g(z - e, w0, 1)) / (2 * eps)).ravel()
        B_fd[:, j] = ((model.g(z, e, 1) - model.g(z, -e, 1)) / (2 * eps)).ravel()
    np.testing.assert_allclose(An, A_fd, atol=1e-5)
    np.testing.assert_allclose(Bn, B_fd, atol=1e-5)


@pytest.mark.parametrize(
    ("factory", "name"),
    [(ModelFactoryNonLinear, "model_x1_y1_pairwise"), (ModelFactoryLinear, "model_x1_y1_AQ_pairwise")],
)
def test_factory_rejects_unknown_override(factory, name):
    from awesomepkf.utils.exceptions import ParamError

    assert factory.create(name, alpha=0.5).alpha == 0.5
    with pytest.raises(ParamError, match="alpah"):
        factory.create(name, alpah=2.0)


@pytest.mark.parametrize("name", ModelFactoryNonLinear.list_models())
def test_batch_evaluation_matches_one_by_one(name):
    """g (and f, h, the Jacobians of FxHx models) on a batch = stacked single evaluations.

    The batch is evaluated in one lambdify call (it used to loop over the particles).
    """
    model = ModelFactoryNonLinear.create(name)
    rng = np.random.default_rng(0)
    z = 0.3 * rng.normal(size=(7, model.dim_xy, 1))
    w = 0.1 * rng.normal(size=(7, model.dim_xy, 1))
    g = model.get_params()["g"]
    np.testing.assert_allclose(g(z, w, 1), np.stack([g(z[i], w[i], 1) for i in range(7)]),
                               rtol=1e-12, atol=1e-14)
    x = z[:, : model.dim_x]
    for ev in ("_eval_A", "_eval_H", "_eval_Ft", "_eval_Hu"):
        if hasattr(model, ev):
            fn = getattr(model, ev)
            np.testing.assert_allclose(fn(x), np.stack([fn(x[i]) for i in range(7)]),
                                       rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("name, key", [
    ("model_x1_y1_pairwise_param", "a"),
    ("model_x1_y1_multiplicative", "a"),
    ("model_x2_y1_classic", "KAPPA"),
])
def test_override_of_a_symbolic_constant_changes_the_model(name, key):
    """These constants are baked into g at construction; an override used to do nothing."""
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    base = ModelFactoryNonLinear.create(name)
    m = ModelFactoryNonLinear.create(name, **{key: getattr(base, key) * 1.1 + 0.05})
    z = np.full((base.dim_xy, 1), 0.5)
    noise = np.zeros((base.dim_xy, 1))
    assert not np.allclose(base.g(z, noise, 1.0), m.g(z, noise, 1.0))


def test_underflow_is_not_a_numerical_error():
    """exp(-800) rounds to 0: one extreme particle used to stop the run."""
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    m = ModelFactoryNonLinear.create("model_x1_y1_LotkaVolterra_pairwise")
    out = m.g(np.array([[2.0], [22.0]]), np.array([[-800.0], [0.0]]), 1.0)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("augmented, base", [
    ("model_x1_y1_augmented", "model_x1_y1_pairwise"),
    ("model_x2_y1_augmented", "model_x2_y1_pairwise"),
    ("model_x2_y2_augmented", "model_x2_y2_pairwise"),
    ("model_x1_y1_multiplicative_augmented", "model_x1_y1_multiplicative"),
    ("model_x1_y1_LotkaVolterra_augmented", "model_x1_y1_LotkaVolterra_pairwise"),
])
def test_augmented_model_reproduces_its_pairwise_base(augmented, base):
    """g_aug([x; y; y], [t; u; 0]) = [g(x, y; t, u); y_next]. The augmented models are built by
    SymPy substitution, where a failed substitution only logs a warning."""
    ma, mb = ModelFactoryNonLinear.create(augmented), ModelFactoryNonLinear.create(base)
    rng = np.random.default_rng(0)
    z = rng.uniform(0.1, 0.9, (mb.dim_xy, 1))
    noise = rng.uniform(-0.2, 0.2, (mb.dim_xy, 1))
    z_aug = np.vstack([z, z[mb.dim_x:]])
    noise_aug = np.vstack([noise, np.zeros((ma.dim_xy - mb.dim_xy, 1))])
    g_aug, g = ma.g(z_aug, noise_aug, 1.0), mb.g(z, noise, 1.0)
    np.testing.assert_allclose(g_aug[: mb.dim_xy], g, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_aug[mb.dim_xy:], g[mb.dim_x:], rtol=1e-12, atol=1e-12)


def test_old_gordon_name_still_builds_the_model_with_a_warning():
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    with pytest.warns(DeprecationWarning, match="GordonTI"):
        old = ModelFactoryNonLinear.create("model_x1_y1_Gordon_classic")
    assert old.MODEL_NAME == "model_x1_y1_GordonTI_classic"
    assert "model_x1_y1_Gordon_classic" not in ModelFactoryNonLinear.list_models()


def test_runner_accepts_the_old_gordon_name(tmp_path):
    from awesomepkf.base_classes.filter_runner import FilterRunner, RunOptions

    with pytest.warns(DeprecationWarning, match="GordonTI"):
        runner = FilterRunner("epkf", "model_x1_y1_Gordon_classic", "simulation", N=5, sKey=0,
                              options=RunOptions(base_dir=str(tmp_path)))
    assert runner.model.MODEL_NAME == "model_x1_y1_GordonTI_classic"
