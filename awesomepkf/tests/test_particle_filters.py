"""Tests for the particle filters (PF, PPF) and UKF."""

from types import SimpleNamespace

import numpy as np
import pytest

from awesomepkf.classes.nonlinear_pf import NonLinear_PF
from awesomepkf.classes.nonlinear_ppf import NonLinear_PPF
from awesomepkf.classes.nonlinear_ukf import NonLinear_UKF
from awesomepkf.utils.exceptions import ParamError

SEED = 42
N_SHORT = 50
N_PARTICLES = 80


# =====================================================================
# NonLinear_PPF
# =====================================================================


class TestPPFInit:

    def test_valid_init(self, param_nl_x2y1):
        ppf = NonLinear_PPF(param_nl_x2y1, n_particles=N_PARTICLES, sKey=SEED)
        assert ppf.n_particles == N_PARTICLES
        assert ppf.dim_x == 2
        assert ppf.dim_y == 1

    def test_default_resample_method(self, param_nl_x2y1):
        ppf = NonLinear_PPF(param_nl_x2y1, sKey=SEED)
        assert ppf.resample_method == "stratified"
        assert ppf.resample_threshold == 0.5

    def test_custom_resample_method(self, param_nl_x2y1):
        ppf = NonLinear_PPF(
            param_nl_x2y1,
            n_particles=N_PARTICLES,
            resample_method="systematic",
            sKey=SEED,
        )
        assert ppf.resample_method == "systematic"


class TestPPFFilter:

    def test_output_length(self, param_nl_x2y1):
        ppf = NonLinear_PPF(param_nl_x2y1, n_particles=N_PARTICLES, sKey=SEED)
        results = list(ppf.process_filter(N=N_SHORT))
        assert len(results) == N_SHORT + 1

    def test_output_shapes(self, param_nl_x2y1):
        ppf = NonLinear_PPF(param_nl_x2y1, n_particles=N_PARTICLES, sKey=SEED)
        for _k, x_true, y_obs, x_pred, x_upd in ppf.process_filter(N=10):
            assert x_pred.shape == (param_nl_x2y1.dim_x, 1)
            assert x_upd.shape == (param_nl_x2y1.dim_x, 1)
            if x_true is not None:
                assert x_true.shape == (param_nl_x2y1.dim_x, 1)
            assert y_obs.shape == (param_nl_x2y1.dim_y, 1)

    def test_x1y1_model(self, param_nl_x1y1):
        ppf = NonLinear_PPF(param_nl_x1y1, n_particles=N_PARTICLES, sKey=SEED)
        results = list(ppf.process_filter(N=N_SHORT))
        assert len(results) == N_SHORT + 1

    def test_history_recorded(self, param_nl_x2y1):
        ppf = NonLinear_PPF(param_nl_x2y1, n_particles=N_PARTICLES, sKey=SEED)
        list(ppf.process_filter(N=N_SHORT))
        assert len(ppf.history) == N_SHORT + 1


# =====================================================================
# NonLinear_PF — bootstrap particle filter (classic FxHx models only)
# =====================================================================


class TestPFInit:

    def test_valid_init(self, param_nl_classic_x1y1):
        pf = NonLinear_PF(param_nl_classic_x1y1, n_particles=N_PARTICLES, sKey=SEED)
        assert pf.n_particles == N_PARTICLES
        assert pf.dim_x == 1

    def test_rejects_pairwise_model(self, param_nl_x1y1):
        with pytest.raises(ParamError, match="does not support pairwise"):
            NonLinear_PF(param_nl_x1y1, n_particles=N_PARTICLES, sKey=SEED)


class TestPFFilter:

    def test_output_length(self, param_nl_classic_x1y1):
        pf = NonLinear_PF(param_nl_classic_x1y1, n_particles=N_PARTICLES, sKey=SEED)
        results = list(pf.process_filter(N=N_SHORT))
        assert len(results) == N_SHORT + 1

    def test_output_shapes(self, param_nl_classic_x1y1):
        pf = NonLinear_PF(param_nl_classic_x1y1, n_particles=N_PARTICLES, sKey=SEED)
        for _k, _x_true, _y_obs, x_pred, x_upd in pf.process_filter(N=10):
            assert x_pred.shape == (param_nl_classic_x1y1.dim_x, 1)
            assert x_upd.shape == (param_nl_classic_x1y1.dim_x, 1)

    def test_x2y1_classic_model(self, param_nl_classic_x2y1):
        pf = NonLinear_PF(param_nl_classic_x2y1, n_particles=N_PARTICLES, sKey=SEED)
        results = list(pf.process_filter(N=N_SHORT))
        assert len(results) == N_SHORT + 1


# =====================================================================
# Resampling — shared helper from _BaseParticleFilter
# =====================================================================


class TestResampling:

    @pytest.fixture
    def filter_instance(self, param_nl_x2y1):
        return NonLinear_PPF(param_nl_x2y1, n_particles=20, sKey=SEED)

    @pytest.mark.parametrize(
        "method",
        ["multinomial", "systematic", "stratified", "residual"],
    )
    def test_resample_methods_return_correct_count(self, filter_instance, method):
        weights = np.ones(20) / 20
        indexes = filter_instance.resample(weights, method=method)
        assert len(indexes) == 20
        assert indexes.dtype.kind == "i"
        assert (indexes >= 0).all() and (indexes < 20).all()

    def test_resample_unknown_method_raises(self, filter_instance):
        weights = np.ones(20) / 20
        with pytest.raises(ParamError, match="Unknown resampling method"):
            filter_instance.resample(weights, method="not_a_method")

    def test_safe_normalize_uniform_when_all_neg_inf(self, filter_instance):
        log_w = np.full(20, -np.inf)
        w = filter_instance._safe_normalize_log_weights(log_w)
        assert np.allclose(w, 1.0 / 20)

    def test_safe_normalize_handles_nan(self, filter_instance):
        log_w = np.array([-1.0, np.nan, -2.0])
        w = filter_instance._safe_normalize_log_weights(log_w)
        assert np.isclose(w.sum(), 1.0)
        assert w[1] == 0.0  # NaN entry → -inf → 0 weight


# =====================================================================
# NonLinear_UKF
# =====================================================================


class TestUKFInit:

    def test_valid_init(self, param_nl_classic_x2y1):
        ukf = NonLinear_UKF(param_nl_classic_x2y1, sigmaSet="wan2000", sKey=SEED)
        assert ukf.dim_x == 2
        assert ukf.dim_y == 1

    def test_rejects_pairwise_model(self, param_nl_x2y1):
        from awesomepkf.utils.exceptions import FilterError

        with pytest.raises(FilterError, match="UKF does not support pairwise"):
            NonLinear_UKF(param_nl_x2y1, sigmaSet="wan2000", sKey=SEED)

    @pytest.mark.parametrize("sigma_set", ["wan2000", "cpkf", "lerner2002"])
    def test_multiple_sigma_sets(self, param_nl_classic_x2y1, sigma_set):
        ukf = NonLinear_UKF(param_nl_classic_x2y1, sigmaSet=sigma_set, sKey=SEED)
        assert ukf.dim_x == 2

    def test_invalid_sigma_set_raises(self, param_nl_classic_x2y1):
        with pytest.raises(ParamError, match="Unknown sigma-point set"):
            NonLinear_UKF(param_nl_classic_x2y1, sigmaSet="bogus", sKey=SEED)


class TestUKFFilter:

    def test_output_length(self, param_nl_classic_x2y1):
        ukf = NonLinear_UKF(param_nl_classic_x2y1, sigmaSet="wan2000", sKey=SEED)
        results = list(ukf.process_filter(N=N_SHORT))
        assert len(results) == N_SHORT + 1

    def test_output_shapes(self, param_nl_classic_x2y1):
        ukf = NonLinear_UKF(param_nl_classic_x2y1, sigmaSet="wan2000", sKey=SEED)
        for _k, _x_true, _y_obs, x_pred, x_upd in ukf.process_filter(N=10):
            assert x_pred.shape == (param_nl_classic_x2y1.dim_x, 1)
            assert x_upd.shape == (param_nl_classic_x2y1.dim_x, 1)

    def test_x1y1_classic(self, param_nl_classic_x1y1):
        ukf = NonLinear_UKF(param_nl_classic_x1y1, sigmaSet="wan2000", sKey=SEED)
        results = list(ukf.process_filter(N=N_SHORT))
        assert len(results) == N_SHORT + 1


class TestPPFAdditiveNoiseCheck:
    """The PPF (and the PPS built on it) assume ``g(z, w) = g(z, 0) + w``. A
    model that violates it still runs, but a warning must say that the output
    is not the particle filter of that model."""

    LOGGER = "awesomepkf.classes.nonlinear_ppf"

    @staticmethod
    def _run(param, caplog):
        import logging

        ppf = NonLinear_PPF(param, n_particles=N_PARTICLES, sKey=SEED)
        with caplog.at_level(logging.WARNING, logger=TestPPFAdditiveNoiseCheck.LOGGER):
            ppf.process_N_data(N=5)
        warned = any("additively" in r.getMessage() for r in caplog.records)
        return ppf, warned

    def test_additive_pairwise_model_is_silent(self, param_nl_x2y1, caplog):
        ppf, warned = self._run(param_nl_x2y1, caplog)
        assert ppf.additive_noise is True
        assert not warned

    def test_linear_pairwise_model_is_silent(self, param_x1y1, caplog):
        ppf, warned = self._run(param_x1y1, caplog)
        assert ppf.additive_noise is True
        assert not warned

    def test_multiplicative_noise_warns(self, caplog):
        from awesomepkf.models.nonlinear import ModelFactoryNonLinear
        from awesomepkf.tests.conftest import make_param_nonlinear

        param = make_param_nonlinear(ModelFactoryNonLinear.create("model_x1_y1_multiplicative"))
        ppf, warned = self._run(param, caplog)
        assert ppf.additive_noise is False
        assert warned

    def test_classical_embedding_warns(self, param_nl_classic_x1y1, caplog):
        """Pairwise embedding of a classical model: y' = h(f(x) + t) + u, the
        state noise t enters the observation through h."""
        ppf, warned = self._run(param_nl_classic_x1y1, caplog)
        assert ppf.additive_noise is False
        assert warned

    def test_warning_is_logged_once(self, param_nl_classic_x1y1, caplog):
        import logging

        ppf = NonLinear_PPF(param_nl_classic_x1y1, n_particles=N_PARTICLES, sKey=SEED)
        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            ppf.process_N_data(N=5)
            ppf.process_N_data(N=5)
        assert sum("additively" in r.getMessage() for r in caplog.records) == 1

    def test_check_does_not_change_the_random_stream(self, param_nl_x2y1):
        """Same seed, same output as a filter whose check was skipped."""
        ref = NonLinear_PPF(param_nl_x2y1, n_particles=N_PARTICLES, sKey=SEED)
        ref._additive_noise_checked = True          # skip the check
        out_ref = ref.process_N_data(N=N_SHORT)
        out = NonLinear_PPF(param_nl_x2y1, n_particles=N_PARTICLES, sKey=SEED).process_N_data(N=N_SHORT)
        for a, b in zip(out_ref, out, strict=True):
            assert np.array_equal(a[4], b[4])


def test_pf_uses_noise_cross_covariance():
    """Classic model x' = a x + t, y' = c x' + u with Cov(t, u) = M ≠ 0. Given the
    process noise t_i a particle drew, u | t_i ~ N(Mᵀ Q⁻¹ t_i, R − Mᵀ Q⁻¹ M): the
    bootstrap PF must use this conditional likelihood, so that it matches the exact
    Kalman filter (here the linear pairwise PKF on the same model)."""
    from awesomepkf.classes.linear_pkf import Linear_PKF
    from awesomepkf.classes.nonlinear_pf import NonLinear_PF
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.classes.param_nonlinear import ParamNonLinear
    from awesomepkf.models.linear import ModelFactoryLinear

    a, c, q, m, r = 0.8, 1.0, 0.5, 0.25, 0.2
    mQ = np.array([[q, m], [m, r]])
    mz0, Pz0 = np.zeros((2, 1)), np.array([[1.0, 0.0], [0.0, 1.5]])
    kw = dict(ModelFactoryLinear.create("model_x1_y1_AQ_classic").get_params())
    kw.pop("dim_x"), kw.pop("dim_y")
    kw.update(A=np.array([[a, 0.0], [c * a, 0.0]]), B=np.array([[1.0, 0.0], [c, 1.0]]),
              mQ=mQ, mz0=mz0, Pz0=Pz0)
    pl = ParamLinear(0, 1, 1, **kw)
    pn = ParamNonLinear(0, 1, 1, augmented=False, pairwiseModel=False,
                        g=lambda z, w, dt=1: pl.g(z, w),
                        f=lambda x, t, dt=1: a * x + t, h=lambda x, u, dt=1: c * x + u,
                        mQ=mQ, mz0=mz0, Pz0=Pz0, alpha=0.25, beta=2.0, kappa=0.0,
                        lambda_=0.0, jacobiens_g=None)
    data = Linear_PKF(pl, sKey=3).simulate_N_data(40)
    kf = np.array([s[4].ravel()[0] for s in Linear_PKF(pl, sKey=3).process_N_data(None, iter(data))])
    pf = np.array([s[4].ravel()[0] for s in
                   NonLinear_PF(pn, n_particles=20000, sKey=1).process_N_data(None, iter(data))])
    err = np.abs(pf - kf)[1:].max()
    assert err < 0.08, f"PF vs exact KF with correlated noise: max error {err:.3f}"
    # Prediction E[x_{k+1} | y_{0:k}]: it used to be the filtered mean at k (no propagation).
    kf_pred = np.array([s[3].ravel()[0] for s in Linear_PKF(pl, sKey=3).process_N_data(None, iter(data))])
    pf_pred = np.array([s[3].ravel()[0] for s in
                        NonLinear_PF(pn, n_particles=20000, sKey=1).process_N_data(None, iter(data))])
    err = np.abs(pf_pred - kf_pred)[1:].max()
    assert err < 0.08, f"PF prediction vs exact KF: max error {err:.3f}"


def test_ppf_prediction_matches_kalman():
    """PPF prediction = sum_i w_i N(g_x(z_i), Q); it used to ignore weights and propagation."""
    from awesomepkf.classes.linear_pkf import Linear_PKF
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.classes.param_nonlinear import ParamNonLinear
    from awesomepkf.models.linear import ModelFactoryLinear

    kw = dict(ModelFactoryLinear.create("model_x1_y1_AQ_pairwise").get_params())
    kw.pop("dim_x"), kw.pop("dim_y")
    pl = ParamLinear(0, 1, 1, **kw)
    pn = ParamNonLinear(0, 1, 1, augmented=False, pairwiseModel=True,
                        g=lambda z, w, dt=1: kw["A"] @ z + w, f=None, h=None,
                        mQ=kw["mQ"], mz0=kw["mz0"], Pz0=kw["Pz0"], alpha=0.25, beta=2.0,
                        kappa=0.0, lambda_=0.0, jacobiens_g=None)
    data = Linear_PKF(pl, sKey=3).simulate_N_data(40)
    kf = Linear_PKF(pl, sKey=3).process_N_data(None, iter(data))
    ppf = NonLinear_PPF(pn, n_particles=20000, sKey=1).process_N_data(None, iter(data))
    kf_pred = np.array([s[3].ravel()[0] for s in kf])[1:]
    ppf_pred = np.array([s[3].ravel()[0] for s in ppf])[1:]
    err = np.abs(ppf_pred - kf_pred).max()
    assert err < 0.08, f"PPF prediction vs exact KF: max error {err:.3f}"


def test_pf_rejects_param_linear():
    """ParamLinear's h acts on x_n (pairwise block A_yx), not on x_{n+1}."""
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.models.linear import ModelFactoryLinear

    p = ParamLinear.from_model(ModelFactoryLinear.create("model_x1_y1_AQ_classic"))
    with pytest.raises(ParamError, match="ParamLinear"):
        NonLinear_PF(p, n_particles=10, sKey=1)


@pytest.mark.parametrize(
    "model_name, additive",
    [("model_x1_y1_Sinus_classic", True), ("model_x1_y1_multiplicative_augmented", False)],
)
def test_ukf_detects_non_additive_noise(model_name, additive):
    """Adding Q and R to the propagated sigma points is the UKF of the model only for
    f(x, t) = f(x, 0) + t and h(x, u) = h(x, 0) + u; otherwise the UKF must switch to
    its augmented form."""
    from awesomepkf.classes.param_nonlinear import ParamNonLinear
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    p = ParamNonLinear.from_model(ModelFactoryNonLinear.create(model_name))
    ukf = NonLinear_UKF(p, "wan2000", sKey=0)
    assert ukf.additive_noise is additive
    assert (ukf._aug_set is None) is additive


def test_ukf_propagates_multiplicative_noise():
    """On ``model_x1_y1_multiplicative_augmented`` (noise (1 + x²) t on y) the UKF's
    predicted covariance must account for the state-scaled noise: compared with a
    Monte-Carlo propagation of the same filtered law, the variance of the y-component
    must be right to sigma-point accuracy (it was ~100x too small with Q just added)."""
    import logging

    from awesomepkf.classes.param_nonlinear import ParamNonLinear
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    logging.disable(logging.WARNING)
    try:
        model = ModelFactoryNonLinear.create("model_x1_y1_multiplicative_augmented")
        p = ParamNonLinear.from_model(model)
        ukf = NonLinear_UKF(p, "wan2000", sKey=0)
        ukf.process_N_data(15)
    finally:
        logging.disable(logging.NOTSET)
    rng = np.random.default_rng(0)
    ratios = []
    for k in range(1, 15):
        xu, Pu = ukf.history[k - 1]["Xkp1_update"], ukf.history[k - 1]["PXXkp1_update"]
        X = rng.multivariate_normal(xu.ravel(), Pu, 50_000)[..., None]
        T = rng.multivariate_normal(np.zeros(2), p.mQ[:2, :2], 50_000)[..., None]
        var_mc = np.var(model._fx(X, T, 1)[:, 1, 0])
        ratios.append(var_mc / ukf.history[k]["PXXkp1_predict"][1, 1])
    assert 0.8 < np.median(ratios) < 1.25, f"MC / UKF predicted variance: median {np.median(ratios):.2f}"


@pytest.mark.parametrize("method", ["systematic", "stratified"])
def test_resampling_picks_the_first_particle_whose_cumulative_weight_exceeds_the_position(method, param_nl_x1y1):
    """Also on ties (weights multiple of 1/N) and for particles of zero weight, which are never picked."""
    n = 64
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n)) / n
    flt = NonLinear_PPF(param_nl_x1y1, n_particles=n, sKey=1)
    flt._randParticles = SimpleNamespace(rng=SimpleNamespace(random=lambda size=None: np.zeros(size or 1)))
    cumulative = np.cumsum(w)
    expected = [next(j for j in range(n) if i / n < cumulative[j]) for i in range(n)]
    np.testing.assert_array_equal(flt.resample(w, method), expected)
