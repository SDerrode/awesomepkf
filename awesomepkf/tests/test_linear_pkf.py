"""Tests for the Linear Pairwise Kalman Filter (PKF)."""

import numpy as np
import pytest

from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.utils.exceptions import ParamError

SEED = 42
N_SHORT = 100
N_CALIB = 500


class TestLinearPKFInit:

    def test_valid_init(self, param_x1y1):
        pkf = Linear_PKF(param_x1y1, sKey=SEED)
        assert pkf.dim_x == param_x1y1.dim_x
        assert pkf.dim_y == param_x1y1.dim_y

    def test_invalid_param_type(self):
        with pytest.raises(TypeError):
            Linear_PKF("not_a_param")

    def test_invalid_skey(self, param_x1y1):
        with pytest.raises(ParamError):
            Linear_PKF(param_x1y1, sKey=3.14)

    def test_invalid_verbose(self, param_x1y1):
        with pytest.raises(ParamError):
            Linear_PKF(param_x1y1, verbose=5)


class TestLinearPKFOutputShapes:

    def test_output_length(self, param_x1y1):
        pkf = Linear_PKF(param_x1y1, sKey=SEED)
        results = pkf.process_N_data(N=N_SHORT)
        # process_N_data(N) yields N+1 steps: initial estimate (k=0) + N updates
        assert len(results) == N_SHORT + 1

    def test_output_tuple_shapes_x1y1(self, param_x1y1):
        pkf = Linear_PKF(param_x1y1, sKey=SEED)
        results = pkf.process_N_data(N=10)
        for k, x_true, y_obs, x_pred, x_upd in results:
            assert isinstance(k, int)
            assert x_true.shape == (param_x1y1.dim_x, 1)
            assert y_obs.shape  == (param_x1y1.dim_y, 1)
            assert x_pred.shape == (param_x1y1.dim_x, 1)
            assert x_upd.shape  == (param_x1y1.dim_x, 1)

    def test_output_tuple_shapes_x2y2(self, param_x2y2):
        pkf = Linear_PKF(param_x2y2, sKey=SEED)
        results = pkf.process_N_data(N=10)
        for _k, x_true, y_obs, x_pred, x_upd in results:
            assert x_true.shape == (param_x2y2.dim_x, 1)
            assert y_obs.shape  == (param_x2y2.dim_y, 1)
            assert x_pred.shape == (param_x2y2.dim_x, 1)
            assert x_upd.shape  == (param_x2y2.dim_x, 1)

    def test_step_indices_are_sequential(self, param_x1y1):
        pkf = Linear_PKF(param_x1y1, sKey=SEED)
        results = pkf.process_N_data(N=N_SHORT)
        ks = [r[0] for r in results]
        assert ks == list(range(N_SHORT + 1))

    def test_invalid_N(self, param_x1y1):
        pkf = Linear_PKF(param_x1y1, sKey=SEED)
        with pytest.raises(ParamError):
            pkf.process_N_data(N=0)
        with pytest.raises(ParamError):
            pkf.process_N_data(N=-1)


class TestLinearPKFCalibration:
    """Calibration test: checks the filter tracks the true state reasonably well."""

    def _compute_mean_nees(self, results, dim_x):
        """Compute NEES from (x_true - x_update) using the history dataframe."""
        errors = []
        for _k, x_true, _y_obs, _x_pred, x_upd in results:
            if x_true is not None:
                err = float(np.sum((x_true - x_upd) ** 2))
                errors.append(err)
        return np.mean(errors) if errors else None

    def test_filter_tracks_x1y1(self, param_x1y1):
        """Updated estimate should be closer to truth than a naive zero estimator."""
        pkf = Linear_PKF(param_x1y1, sKey=SEED)
        results = pkf.process_N_data(N=N_CALIB)
        mse_filter = np.mean([(x_true - x_upd)**2 for _, x_true, _, _, x_upd in results if x_true is not None])
        mse_naive  = np.mean([x_true**2 for _, x_true, _, _, _ in results if x_true is not None])
        assert mse_filter < mse_naive, f"Filter MSE ({mse_filter:.3f}) not better than zero estimator ({mse_naive:.3f})"

    def test_filter_tracks_x2y2(self, param_x2y2):
        pkf = Linear_PKF(param_x2y2, sKey=SEED)
        results = pkf.process_N_data(N=N_CALIB)
        mse_filter = np.mean([np.sum((x_true - x_upd)**2) for _, x_true, _, _, x_upd in results if x_true is not None])
        mse_naive  = np.mean([np.sum(x_true**2) for _, x_true, _, _, _ in results if x_true is not None])
        assert mse_filter < mse_naive, f"Filter MSE ({mse_filter:.3f}) not better than zero estimator ({mse_naive:.3f})"


class TestParamLinearSingleSourceOfTruth:
    """The matrices ``A`` and ``B`` of a ``ParamLinear`` define the dynamics:
    ``g`` / ``f`` / ``h`` / ``jacobiens_g`` are evaluated from them, so they can
    never disagree with the matrices (regression: they used to be the callables
    of the *model* object, which keeps its own ``A`` and ``B``)."""

    A2 = np.array([[0.5, -0.2], [0.1, 0.7]])
    B2 = np.array([[1.0, 0.0], [0.3, 0.8]])

    @staticmethod
    def _params():
        from awesomepkf.models.linear import ModelFactoryLinear

        params = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise").get_params().copy()
        return params.pop("dim_x"), params.pop("dim_y"), params

    def _param_with_other_A(self):
        from awesomepkf.classes.param_linear import ParamLinear

        dx, dy, params = self._params()
        params["A"] = self.A2.copy()          # A no longer that of the model object
        return ParamLinear(0, dx, dy, **params)

    def test_callables_follow_the_kwargs_matrix(self):
        param = self._param_with_other_A()
        z = np.array([[0.3], [-1.2]])
        w = np.array([[0.5], [0.25]])
        assert np.allclose(param.g(z, w, 1), self.A2 @ z + param.B @ w)
        Aj, Bj = param.jacobiens_g(z, w, 1)
        assert np.array_equal(Aj, self.A2)
        assert np.array_equal(Bj, param.B)
        x, wx, wy = z[:1], w[:1], w[1:]
        assert np.allclose(param.f(x, wx, 1), self.A2[:1, :1] @ x + param.B[:1, :1] @ wx)
        assert np.allclose(param.h(x, wy, 1), self.A2[1:, :1] @ x + param.B[1:, 1:] @ wy)

    def test_setters_update_the_callables(self, param_x1y1):
        import copy

        param = copy.copy(param_x1y1)
        z = np.array([[0.3], [-1.2]])
        w = np.array([[0.5], [0.25]])
        param.A = self.A2
        param.B = self.B2
        assert np.allclose(param.g(z, w, 1), self.A2 @ z + self.B2 @ w)
        Aj, Bj = param.jacobiens_g(z, w, 1)
        assert np.array_equal(Aj, self.A2)
        assert np.array_equal(Bj, self.B2)

    def test_batched_evaluation(self):
        param = self._param_with_other_A()
        rng = np.random.default_rng(0)
        Z = rng.standard_normal((5, 2, 1))
        W = rng.standard_normal((5, 2, 1))
        out = param.g(Z, W, 1)
        assert out.shape == (5, 2, 1)
        for i in range(5):
            assert np.allclose(out[i], self.A2 @ Z[i] + param.B @ W[i])
        Aj, Bj = param.jacobiens_g(Z, W, 1)
        assert Aj.shape == (5, 2, 2)
        assert Bj.shape == (5, 2, 2)

    def test_smoothers_agree_when_A_differs_from_the_model(self):
        """RTS relies on the forward filter (which used ``param.g`` for the mean
        and ``param.A`` for the covariance), DWY on ``param.A`` only: with stale
        callables they disagreed by O(1)."""
        from awesomepkf.classes.linear_pks import Linear_PKS

        param = self._param_with_other_A()
        rts = Linear_PKS(param, sKey=SEED, method="RTS")
        rts.process_N_data_smoother(N=N_SHORT)
        dwy = Linear_PKS(param, sKey=SEED, method="DWY")
        dwy.process_N_data_smoother(N=N_SHORT)
        for a, b in zip(rts.history, dwy.history, strict=True):
            assert np.allclose(a["Xkp1_smooth"], b["Xkp1_smooth"], atol=1e-9)
            assert np.allclose(a["PXXkp1_smooth"], b["PXXkp1_smooth"], atol=1e-9)

    def test_filter_uses_one_snapshot_of_A(self, param_x1y1):
        """A filter snapshots ``A`` at construction for BOTH the predicted mean
        and the predicted covariance: changing ``param.A`` afterwards does not
        produce a half-updated filter."""
        import copy

        data = Linear_PKF(param_x1y1, sKey=SEED).simulate_N_data(N_SHORT)
        ref = Linear_PKF(param_x1y1, sKey=SEED).process_N_data(
            N=N_SHORT, data_generator=iter(data)
        )
        param = copy.copy(param_x1y1)
        pkf = Linear_PKF(param, sKey=SEED)
        param.A = self.A2                       # after the filter was created
        out = pkf.process_N_data(N=N_SHORT, data_generator=iter(data))
        for r, o in zip(ref, out, strict=True):
            assert np.array_equal(r[3], o[3])   # predicted mean
            assert np.array_equal(r[4], o[4])   # filtered mean


def test_N_none_requires_a_data_generator():
    # The internal simulator never ends: N=None without a generator used to loop forever.
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.models.linear import ModelFactoryLinear

    params = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise").get_params().copy()
    f = Linear_PKF(ParamLinear(0, params.pop("dim_x"), params.pop("dim_y"), **params), sKey=0)
    with pytest.raises(ParamError, match="requires a data_generator"):
        f.process_N_data(None)
    with pytest.raises(ParamError, match="requires a data_generator"):
        f.simulate_N_data(None)
    data = f.simulate_N_data(5)
    assert len(f.process_N_data(None, iter(data))) == len(data)
