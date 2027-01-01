"""Tests for the Unscented Kalman Smoother (NonLinear_UKS)."""

import itertools
import logging

import numpy as np
import pytest

from awesomepkf.classes.nonlinear_uks import NonLinear_UKS
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.models.nonlinear import ModelFactoryNonLinear
from awesomepkf.utils.exceptions import CovarianceError

SEED = 42
N_SHORT = 100
N_REG = 300
N_SEEDS_REG = 20
SIGMA_SET = "wan2000"

PSD_TOL = 1e-6
SHAPE_TOL = 1e-12


class TestNonLinearUKSShapes:

    def test_output_length(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        res = uks.process_N_data_smoother(N=N_SHORT)
        assert len(res) == N_SHORT + 1

    def test_output_tuple_shapes(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        res = uks.process_N_data_smoother(N=10)
        for k, x_true, y_obs, x_pred, x_upd, x_smooth in res:
            assert isinstance(k, int)
            assert x_true.shape == (param_nl_classic_x2y1.dim_x, 1)
            assert y_obs.shape == (param_nl_classic_x2y1.dim_y, 1)
            assert x_pred.shape == (param_nl_classic_x2y1.dim_x, 1)
            assert x_upd.shape == (param_nl_classic_x2y1.dim_x, 1)
            assert x_smooth.shape == (param_nl_classic_x2y1.dim_x, 1)

    def test_step_indices_are_sequential(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        res = uks.process_N_data_smoother(N=N_SHORT)
        assert [r[0] for r in res] == list(range(N_SHORT + 1))

    def test_terminal_gain_is_zero_placeholder(self, param_nl_classic_x2y1):
        """Like the pairwise smoothers, the terminal-step gain is stored as
        a zero placeholder of the right shape. Cross-cutting parity check."""
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        uks.process_N_data_smoother(N=N_SHORT)
        assert np.allclose(uks.history[-1]["Gk_smooth"], 0.0)
        assert uks.history[-1]["Gk_smooth"].shape == (
            param_nl_classic_x2y1.dim_x, param_nl_classic_x2y1.dim_x,
        )


class TestNonLinearUKSGainShape:
    """The classical UKS gain is (dim_x, dim_x) — NOT (dim_x, dim_xy) like
    the pairwise smoothers — because the model is Markov in X alone."""

    @pytest.mark.parametrize(
        "param_fixture",
        ["param_nl_classic_x1y1", "param_nl_classic_x2y1"],
    )
    def test_gain_is_dim_x_by_dim_x(self, param_fixture, request):
        param = request.getfixturevalue(param_fixture)
        uks = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED)
        uks.process_N_data_smoother(N=20)
        for rec in uks.history:
            assert rec["Gk_smooth"].shape == (param.dim_x, param.dim_x)


class TestNonLinearUKSTerminalEquality:

    @pytest.mark.parametrize(
        "param_fixture",
        ["param_nl_classic_x1y1", "param_nl_classic_x2y1"],
    )
    def test_terminal_X_and_PXX(self, param_fixture, request):
        param = request.getfixturevalue(param_fixture)
        uks = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED)
        uks.process_N_data_smoother(N=N_SHORT)
        last = uks.history[-1]
        assert np.allclose(last["Xkp1_smooth"], last["Xkp1_update"], atol=SHAPE_TOL)
        assert np.allclose(last["PXXkp1_smooth"], last["PXXkp1_update"], atol=SHAPE_TOL)


class TestNonLinearUKSShrinkage:

    @pytest.mark.parametrize(
        "param_fixture",
        ["param_nl_classic_x1y1", "param_nl_classic_x2y1"],
    )
    def test_psd_shrinkage(self, param_fixture, request):
        param = request.getfixturevalue(param_fixture)
        uks = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED)
        uks.process_N_data_smoother(N=N_SHORT)
        for rec in uks.history:
            D = rec["PXXkp1_update"] - rec["PXXkp1_smooth"]
            D = 0.5 * (D + D.T)
            min_eig = np.linalg.eigvalsh(D).min()
            assert min_eig > -PSD_TOL


class TestNonLinearUKSJosephForm:

    JOSEPH_EQ_TOL = 1e-10

    @pytest.mark.parametrize(
        "param_fixture",
        ["param_nl_classic_x1y1", "param_nl_classic_x2y1"],
    )
    def test_joseph_equals_standard_means(self, param_fixture, request):
        param = request.getfixturevalue(param_fixture)
        uks_std = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED, joseph=False)
        uks_jos = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED, joseph=True)
        res_std = uks_std.process_N_data_smoother(N=N_SHORT)
        res_jos = uks_jos.process_N_data_smoother(N=N_SHORT)
        for a, b in zip(res_std, res_jos, strict=True):
            assert np.allclose(a[5], b[5], atol=self.JOSEPH_EQ_TOL)

    @pytest.mark.parametrize(
        "param_fixture",
        ["param_nl_classic_x1y1", "param_nl_classic_x2y1"],
    )
    def test_joseph_equals_standard_covariances(self, param_fixture, request):
        param = request.getfixturevalue(param_fixture)
        uks_std = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED, joseph=False)
        uks_jos = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED, joseph=True)
        uks_std.process_N_data_smoother(N=N_SHORT)
        uks_jos.process_N_data_smoother(N=N_SHORT)
        for r1, r2 in zip(uks_std.history, uks_jos.history, strict=True):
            diff = np.max(np.abs(r1["PXXkp1_smooth"] - r2["PXXkp1_smooth"]))
            assert diff < self.JOSEPH_EQ_TOL

    def test_joseph_flag_default_false(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        assert uks.joseph is False

    @pytest.mark.parametrize(
        "param_fixture", ["param_nl_classic_x1y1", "param_nl_classic_x2y1"],
    )
    def test_joseph_psd_shrinkage(self, param_fixture, request):
        """Joseph form preserves the sigma-point covariance PSD shrinkage."""
        param = request.getfixturevalue(param_fixture)
        uks = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED, joseph=True)
        uks.process_N_data_smoother(N=N_SHORT)
        for rec in uks.history:
            D = rec["PXXkp1_update"] - rec["PXXkp1_smooth"]
            D = 0.5 * (D + D.T)
            min_eig = np.linalg.eigvalsh(D).min()
            assert min_eig > -PSD_TOL, (
                f"Step {rec['k']}: P_f - P_s not PSD under Joseph (min eig {min_eig})"
            )


class TestNonLinearUKSPairwiseGuard:
    """The classical UKS must refuse a pairwise model (inherited from
    NonLinear_UKF), since the model assumption is Markov-in-X."""

    def test_pairwise_model_raises(self, param_nl_x2y1):
        from awesomepkf.utils.exceptions import FilterError
        with pytest.raises(FilterError):
            NonLinear_UKS(param_nl_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)


class TestNonLinearUKSSigmaPointSets:

    @pytest.mark.parametrize("sigma_set", ["wan2000", "cpkf", "lerner2002"])
    def test_runs_with_each_sigma_set(self, param_nl_classic_x2y1, sigma_set):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=sigma_set, sKey=SEED)
        res = uks.process_N_data_smoother(N=50)
        assert len(res) == 51

    @pytest.mark.parametrize("sigma_set", ["wan2000", "cpkf", "lerner2002", "ito2000"])
    def test_covariances_and_gains_are_finite_for_each_sigma_set(self, param_nl_classic_x2y1, sigma_set):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=sigma_set, sKey=SEED)
        uks.process_N_data_smoother(N=30)
        for rec in uks.history:
            assert np.isfinite(rec["PXXkp1_smooth"]).all()
            assert np.isfinite(rec["Gk_smooth"]).all()

    def test_unknown_sigma_set_raises_paramerror(self, param_nl_classic_x2y1):
        from awesomepkf.utils.exceptions import ParamError
        with pytest.raises(ParamError):
            NonLinear_UKS(param_nl_classic_x2y1, sigmaSet="bogus", sKey=SEED)


class TestNonLinearUKSEdgeCases:

    def test_N_equals_1(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        res = uks.process_N_data_smoother(N=1)
        assert len(res) == 2
        assert np.allclose(res[-1][4], res[-1][5], atol=SHAPE_TOL)

    def test_process_smoother_generator_lazy(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        gen = uks.process_smoother(N=N_SHORT)
        first_tuple = next(gen)
        assert first_tuple[0] == 0
        for rec in uks.history:
            assert "Xkp1_smooth" in rec
        gen.close()

    def test_process_smoother_twice_in_a_row(self, param_nl_classic_x2y1):
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        res1 = uks.process_N_data_smoother(N=N_SHORT)
        res2 = uks.process_N_data_smoother(N=N_SHORT)
        assert len(res1) == len(res2) == N_SHORT + 1

    def test_external_data_generator(self, param_nl_classic_x2y1):
        uks_ref = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        ref = uks_ref.process_N_data_smoother(N=30)
        triplets = [(r[0], r[1], r[2]) for r in ref]

        def replay():
            yield from triplets

        uks_ext = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        ext = uks_ext.process_N_data_smoother(N=30, data_generator=replay())
        for a, b in zip(ref, ext, strict=True):
            assert np.allclose(a[4], b[4], atol=SHAPE_TOL)
            assert np.allclose(a[5], b[5], atol=SHAPE_TOL)

    def test_missing_ground_truth(self, param_nl_classic_x2y1):
        uks_ref = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        ref = uks_ref.process_N_data_smoother(N=15)

        def gen_no_truth():
            for r in ref:
                yield r[0], None, r[2]

        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        res = uks.process_N_data_smoother(N=None, data_generator=gen_no_truth())
        assert len(res) == len(ref)
        assert all(r[1] is None for r in res)


class TestNonLinearUKSExceptionPolicy:

    def test_invalid_N_raises_paramerror(self, param_nl_classic_x2y1):
        from awesomepkf.utils.exceptions import ParamError
        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        with pytest.raises(ParamError):
            uks.process_N_data_smoother(N=0)

    def test_singular_predicted_covariance_raises(
        self, param_nl_classic_x2y1, monkeypatch,
    ):
        """Forces a failure of the gain solve (used in the backward pass only) and
        verifies the resulting ``CovarianceError`` carries the structured
        ``(step, matrix_name)`` attributes and a chained ``__cause__``."""
        from awesomepkf.classes import nonlinear_uks as uks_mod

        def failing_solve(P, B, mean=None):
            raise np.linalg.LinAlgError("forced failure for test")

        monkeypatch.setattr(uks_mod, "solve_psd", failing_solve)

        uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
        with pytest.raises(CovarianceError) as exc_info:
            uks.process_N_data_smoother(N=20)
        err = exc_info.value
        assert err.matrix_name == "PXXkp1_predict"
        assert err.step >= 0
        assert err.__cause__ is not None
        assert isinstance(err.__cause__, np.linalg.LinAlgError)


class TestNonLinearUKSLogging:

    LOGGER_NAME = "awesomepkf.classes.nonlinear_uks"

    def test_info_logs_emitted_at_entry_and_exit(self, param_nl_classic_x2y1, caplog):
        with caplog.at_level(logging.INFO, logger=self.LOGGER_NAME):
            uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
            uks.process_N_data_smoother(N=20)
        info_msgs = [
            r.message for r in caplog.records
            if r.name == self.LOGGER_NAME and r.levelno == logging.INFO
        ]
        assert len(info_msgs) == 2
        assert "backward pass starting" in info_msgs[0]
        assert "backward pass complete" in info_msgs[1]

    def test_debug_logs_one_per_backward_step(self, param_nl_classic_x2y1, caplog):
        N = 10
        with caplog.at_level(logging.DEBUG, logger=self.LOGGER_NAME):
            uks = NonLinear_UKS(param_nl_classic_x2y1, sigmaSet=SIGMA_SET, sKey=SEED)
            uks.process_N_data_smoother(N=N)
        debug_msgs = [
            r for r in caplog.records
            if r.name == self.LOGGER_NAME and r.levelno == logging.DEBUG
        ]
        assert len(debug_msgs) == N


class TestNonLinearUKSRegression:
    """Regression tests on `model_x1_y1_Sinus_classic` — a sufficiently
    nonlinear model for the UKS to show a clear MSE improvement."""

    def test_avg_trace_shrinks(self, param_nl_classic_x1y1):
        uks = NonLinear_UKS(param_nl_classic_x1y1, sigmaSet=SIGMA_SET, sKey=SEED)
        uks.process_N_data_smoother(N=N_REG)
        tr_f = np.array([np.trace(r["PXXkp1_update"]) for r in uks.history])
        tr_s = np.array([np.trace(r["PXXkp1_smooth"]) for r in uks.history])
        assert (tr_s <= tr_f + PSD_TOL).all()
        margin = 0.01 * tr_f.mean()
        assert (tr_s < tr_f - margin).sum() > N_REG // 2

    def test_smoother_beats_filter_on_average(self, param_nl_classic_x1y1):
        mses_f, mses_s = [], []
        for sd in range(N_SEEDS_REG):
            uks = NonLinear_UKS(param_nl_classic_x1y1, sigmaSet=SIGMA_SET, sKey=sd)
            res = uks.process_N_data_smoother(N=N_REG)
            xt = np.array([r[1].flatten() for r in res])
            xf = np.array([r[4].flatten() for r in res])
            xs = np.array([r[5].flatten() for r in res])
            mses_f.append(((xf - xt) ** 2).mean())
            mses_s.append(((xs - xt) ** 2).mean())
        ratio = np.mean(mses_s) / np.mean(mses_f)
        assert ratio < 0.97, (
            f"Expected UKS / UKF MSE ratio < 0.97 on Sinus_classic, got {ratio:.3f}"
        )


class TestCorrelatedNoise:
    """Process/observation noises correlated at the same instant
    (non-zero off-diagonal block of ``mQ``): the forward UKF must account
    for ``M = Cov(w, e)``, and the UKS must warn that its backward
    recursion in X alone is no longer the exact smoother."""

    MODEL = "model_x1_y1_Cubique_classic"

    @staticmethod
    def _param(independent: bool):
        from awesomepkf.models.nonlinear import ModelFactoryNonLinear
        from awesomepkf.tests.conftest import make_param_nonlinear

        param = make_param_nonlinear(ModelFactoryNonLinear.create(TestCorrelatedNoise.MODEL))
        if independent:
            Q = np.array(param.mQ, dtype=float)
            dx = param.dim_x
            Q[:dx, dx:] = 0.0
            Q[dx:, :dx] = 0.0
            param.mQ = Q
        return param

    def test_cross_covariance_is_extracted(self):
        param = self._param(independent=False)
        dx = param.dim_x
        uks = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=SEED)
        assert uks._M is not None
        assert np.allclose(uks._M, np.asarray(param.mQ)[:dx, dx:])
        assert np.abs(uks._M).max() > 0.0

    def test_independent_noise_keeps_standard_path(self):
        uks = NonLinear_UKS(self._param(independent=True), sigmaSet=SIGMA_SET, sKey=SEED)
        assert uks._M is None

    def test_filter_matches_pairwise_filter_on_correlated_model(self):
        """The corrected UKF must be as accurate and as well calibrated as the
        UPKF, which handles the correlation through the pairwise embedding.
        (With M ignored, the filter MSE is ~7 % higher and its NEES ~0.5.)"""
        from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS

        param = self._param(independent=False)
        mse = {"ukf": [], "upkf": []}
        nees = []
        for sd in range(10):
            uks = NonLinear_UKS(param, sigmaSet=SIGMA_SET, sKey=sd)
            res = uks.process_N_data_smoother(N=N_REG)
            xt = np.array([r[1].flatten() for r in res])
            xf = np.array([r[4].flatten() for r in res])
            Pf = np.array([rec["PXXkp1_update"] for rec in uks.history])
            err = xf - xt
            mse["ukf"].append((err**2).mean())
            nees.append(np.mean([e @ np.linalg.solve(P, e) for e, P in zip(err, Pf, strict=True)]))

            upks = NonLinear_UPKS(param, sigmaSet=SIGMA_SET, sKey=sd)
            res2 = upks.process_N_data_smoother(N=N_REG)
            xt2 = np.array([r[1].flatten() for r in res2])
            xf2 = np.array([r[4].flatten() for r in res2])
            assert np.allclose(xt, xt2)  # same trajectories
            mse["upkf"].append(((xf2 - xt2) ** 2).mean())

        ratio = np.mean(mse["ukf"]) / np.mean(mse["upkf"])
        assert 0.97 < ratio < 1.03, f"UKF / UPKF filter MSE ratio = {ratio:.3f}"
        assert 0.8 < np.mean(nees) < 1.2, f"UKF filter NEES = {np.mean(nees):.2f} (target 1)"

    def test_uks_warns_when_noises_are_correlated(self, caplog):
        with caplog.at_level(logging.WARNING, logger="awesomepkf.classes.nonlinear_uks"):
            NonLinear_UKS(self._param(independent=False), sigmaSet=SIGMA_SET, sKey=SEED)
        assert any("correlated" in r.getMessage() for r in caplog.records)

    def test_uks_silent_when_noises_are_independent(self, caplog):
        with caplog.at_level(logging.WARNING, logger="awesomepkf.classes.nonlinear_uks"):
            NonLinear_UKS(self._param(independent=True), sigmaSet=SIGMA_SET, sKey=SEED)
        assert not any("correlated" in r.getMessage() for r in caplog.records)


# ======================================================================
# Non-additive noise: same sigma points forward and backward
# ======================================================================


class TestNonAdditiveNoise:
    @pytest.mark.parametrize("sigma_set", ["wan2000", "cpkf", "lerner2002", "ito2000"])
    def test_backward_predicted_mean_is_the_forward_one(self, sigma_set):
        """The backward pass kept f(x, 0) on x alone, so its prediction missed the noise in f."""
        param = ParamNonLinear.from_model(
            ModelFactoryNonLinear.create("model_x1_y1_LotkaVolterra_augmented")
        )
        uks = NonLinear_UKS(param, sigmaSet=sigma_set, sKey=3)
        uks.process_N_data_smoother(N=60)
        assert uks.additive_noise is False
        Wm = uks._aug_set.Wm
        for cur, nxt in itertools.pairwise(uks.history):
            _, sigma_f = uks._propagate_sigma_f_at(cur["Xkp1_update"], cur["PXXkp1_update"])
            np.testing.assert_allclose(
                np.sum(Wm[:, None, None] * sigma_f, axis=0), nxt["Xkp1_predict"], rtol=1e-12
            )

    def test_smoothed_mean_matches_the_pairwise_smoother(self):
        """UKS and UPKS draw the same augmented points: one backward step agrees with the
        Gaussian formula built from the forward moments."""
        param = ParamNonLinear.from_model(
            ModelFactoryNonLinear.create("model_x1_y1_LotkaVolterra_augmented")
        )
        uks = NonLinear_UKS(param, sigmaSet="wan2000", sKey=3)
        uks.process_N_data_smoother(N=60)
        cur, nxt = uks.history[-2], uks.history[-1]
        pts, _, sx = uks._augmented_points(cur["Xkp1_update"], cur["PXXkp1_update"])
        Wc = uks._aug_set.Wc
        cross = np.einsum(
            "i,ijk,ilk->jl", Wc, pts - cur["Xkp1_update"], sx - nxt["Xkp1_predict"]
        )
        gain = cross @ np.linalg.inv(nxt["PXXkp1_predict"])
        expected = cur["Xkp1_update"] + gain @ (nxt["Xkp1_smooth"] - nxt["Xkp1_predict"])
        np.testing.assert_allclose(cur["Xkp1_smooth"], expected, rtol=1e-9)
