"""Tests for the particle filters (PF, PPF) and UKF."""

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
