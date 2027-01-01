"""The results must not depend on the units of the variables, and a singular covariance is a
covariance: a state without noise, a component known exactly, fewer noise sources than variables."""

import logging

import numpy as np
import pytest

from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.matrix_diagnostics import CovarianceMatrix, CovarianceTolerances, Status
from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
from awesomepkf.classes.nonlinear_epks import NonLinear_EPKS
from awesomepkf.classes.nonlinear_pf import NonLinear_PF
from awesomepkf.classes.nonlinear_ppf import NonLinear_PPF
from awesomepkf.classes.nonlinear_ukf import NonLinear_UKF
from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.learning.em_partial_dynamics import back_action_lrt, estimate_dynamics_em
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.linear._amq import LinearAmQ
from awesomepkf.models.nonlinear import ModelFactoryNonLinear
from awesomepkf.tests.test_oracles import _check_filter, _check_smoother, _dense
from awesomepkf.utils.exceptions import CovarianceError, NumericalError
from awesomepkf.utils.generate_matrix_cov import init_random_params
from awesomepkf.utils.metrics import compute_errors
from awesomepkf.utils.numerics import chol_psd, solve_psd

SIGMA_SETS = ["wan2000", "cpkf", "lerner2002", "ito2000"]


def _param(A, mQ, Pz0, dx, mz0=None):
    d = len(A)
    mz0 = np.zeros((d, 1)) if mz0 is None else np.reshape(mz0, (d, 1))
    kw = LinearAmQ(dx, d - dx, A=A, B=np.eye(d), mQ=mQ, mz0=mz0, Pz0=Pz0,
                   pairwiseModel=True).get_params().copy()
    kw.pop("dim_x"), kw.pop("dim_y")
    return ParamLinear(0, dx, d - dx, **kw)


def _scaled(name, c):
    """A shipped linear model with ``z`` replaced by ``c * z`` (``c`` a number or one per component)."""
    kw = dict(ModelFactoryLinear.create(name).get_params())
    dx, dy = kw.pop("dim_x"), kw.pop("dim_y")
    c = np.broadcast_to(np.asarray(c, dtype=float), dx + dy)
    kw["A"] = c[:, None] * np.asarray(kw["A"]) / c
    kw["B"] = c[:, None] * np.asarray(kw["B"]) / c
    for m in ("mQ", "Pz0"):
        kw[m] = np.asarray(kw[m]) * np.outer(c, c)
    kw["mz0"] = np.asarray(kw["mz0"]) * c[:, None]
    return ParamLinear(0, dx, dy, **kw)


def _scaled_data(data, c, dx):
    return [(k, x * c[:dx, None], y * c[dx:, None]) for k, x, y in data]


def _nonlinear(mQ, Pz0, mz0=(0.0, 0.0), **fun):
    form = "gxgy" if "g" in fun else "fxhx"
    kw = {"g": None, "f": None, "h": None, "jacobiens_g": None, "augmented": False, "pairwiseModel": form == "gxgy",
          "alpha": 0.25, "beta": 2.0, "kappa": 0.0, "lambda_": 0.0} | fun
    return ParamNonLinear(0, 1, 1, mQ=np.array(mQ), mz0=np.reshape(mz0, (2, 1)), Pz0=np.array(Pz0), **kw)


# ----------------------------------------------------------------------
# Semi-definite Cholesky and solve
# ----------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_chol_psd_factors_a_singular_matrix(scale):
    rng = np.random.default_rng(0)
    for rank in (0, 1, 2, 3):
        V = rng.standard_normal((4, rank)) * scale
        P = V @ V.T
        L = chol_psd(P)
        np.testing.assert_allclose(L @ L.T, P, atol=1e-12 * scale**2)
        assert np.array_equal(L, np.tril(L))


@pytest.mark.parametrize(
    "P",
    [[[1.0, 2.0], [2.0, 1.0]], [[0.0, 1.0], [1.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]], [[np.nan, 0.0], [0.0, 1.0]]],
    ids=["indefinite", "zero variance with a covariance", "negative", "nan"],
)
def test_chol_psd_refuses_what_is_not_a_covariance(P):
    with pytest.raises(np.linalg.LinAlgError):
        chol_psd(np.array(P))


def test_solve_psd_is_the_pseudo_inverse_in_any_units():
    rng = np.random.default_rng(1)
    V = rng.standard_normal((4, 2))
    P, B = V @ V.T, V @ rng.standard_normal((2, 3))
    c = np.array([1.0, 1e6, 1e-5, 1e3])
    X, weak = solve_psd(P * np.outer(c, c), B * c[:, None])
    assert not weak
    assert solve_psd(np.array([[1.0, 1.0], [1.0, 1.0 + 1e-12]]), np.eye(2))[1]
    np.testing.assert_allclose(P @ (X * c[:, None]), B, atol=1e-9)
    with pytest.raises(np.linalg.LinAlgError):
        solve_psd(np.diag([1.0, -1.0]), np.eye(2))


# ----------------------------------------------------------------------
# Filters and smoothers
# ----------------------------------------------------------------------


@pytest.mark.parametrize("s", [1e-5, 1e-2, 1.0, 1e3, 1e5])
@pytest.mark.parametrize("name", ["model_x1_y1_AQ_augmented", "model_x2_y2_AQ_augmented"])
def test_sigma_point_filters_on_an_augmented_model_in_any_units(name, s):
    """The jitter 1e-12 * I was 14 % of the estimate at s = 1e-5, and too small at 1e3."""
    p = _scaled(name, s)
    data = Linear_PKF(p, sKey=3).simulate_N_data(100)
    exact = np.array([r[4] for r in Linear_PKF(p).process_N_data(None, iter(data))])
    for cls in (NonLinear_UPKF, NonLinear_UKF):
        for sigma_set in ("wan2000", "cpkf", "lerner2002"):
            x = np.array([r[4] for r in cls(p, sigmaSet=sigma_set).process_N_data(None, iter(data))])
            np.testing.assert_allclose(x, exact, atol=1e-10 * np.abs(exact).max())


@pytest.mark.parametrize("sigma_set,seeds", [("wan2000", range(8)), ("ito2000", range(8))])
def test_lotka_volterra_augmented_runs_to_the_end(sigma_set, seeds):
    """One run in six stopped on ``Cholesky decomposition failed`` with wan2000."""
    p = ParamNonLinear.from_model(ModelFactoryNonLinear.create("model_x1_y1_LotkaVolterra_augmented"))
    for seed in seeds:
        data = NonLinear_EPKF(p, sKey=seed).simulate_N_data(300)
        out = NonLinear_UKF(p, sigmaSet=sigma_set).process_N_data(None, iter(data))
        assert len(out) == len(data)


@pytest.mark.parametrize("name", ["model_x1_y1_AQ_augmented", "model_x2_y2_AQ_augmented", "model_x3_y1_AQ_augmented"])
def test_smoothers_agree_on_an_augmented_model(name):
    """EPKS and UPKS stopped at the first backward step: the joint prior is singular, as it must be."""
    p = _scaled(name, 1.0)
    data = Linear_PKF(p, sKey=3).simulate_N_data(60)
    ref = Linear_PKS(p, method="RTS")
    ref.process_N_data_smoother(None, iter(data))
    info = [Linear_PKS(p, method="MF-info", joseph=j) for j in (False, True)]
    for s in info + [NonLinear_EPKS(p)] + [NonLinear_UPKS(p, sigmaSet=k) for k in SIGMA_SETS[:3]]:
        s.process_N_data_smoother(None, iter(data))
        for a, b in zip(ref.history, s.history, strict=True):
            np.testing.assert_allclose(b["Xkp1_smooth"], a["Xkp1_smooth"], atol=1e-9)
            np.testing.assert_allclose(b["PXXkp1_smooth"], a["PXXkp1_smooth"], atol=1e-9)


@pytest.mark.parametrize("case", ["state without noise", "rank one", "component known exactly"])
def test_singular_noise_and_prior_are_exact(case):
    """Refused when the model was built, or accepted, according to rounding."""
    A = np.array([[0.9, 0.3, 0.1], [0.0, 0.8, 0.0], [0.7, 0.2, 0.3]])
    Q, P0 = np.diag([0.3, 0.0, 0.2]), np.eye(3)
    if case == "rank one":
        g = np.array([0.5, 1.0])
        Q[:2, :2] = np.outer(g, g)
    elif case == "component known exactly":
        P0[1, 1] = 0.0
    p = _param(A, Q, P0, 2)
    data = Linear_PKF(p, sKey=1).simulate_N_data(25)
    oracle = _dense(p, [r[2] for r in data])
    for f in (Linear_PKF(p), NonLinear_EPKF(p), NonLinear_UPKF(p, sigmaSet="cpkf")):
        f.process_N_data(None, iter(data))
        _check_filter(f.history, oracle, 1e-9)
    methods = ["RTS", "BF", "MBF", "MF-info"] + (["2F", "DWY"] if P0[1, 1] else [])
    smoothers = [Linear_PKS(p, method=m, joseph=j) for m in methods for j in (False, True)]
    for s in [*smoothers, NonLinear_EPKS(p), NonLinear_UPKS(p, sigmaSet="cpkf")]:
        s.process_N_data_smoother(None, iter(data))
        _check_smoother(s.history, oracle, 1e-9)
        assert s.covariance_regularisations == []
    NonLinear_PPF(p, n_particles=50, sKey=1).process_N_data(None, iter(data))
    if not P0[1, 1]:
        for m in ("2F", "DWY"):
            with pytest.raises(CovarianceError, match="singular"):
                Linear_PKS(p, method=m).process_N_data_smoother(None, iter(data))


@pytest.mark.parametrize("joseph", [False, True])
@pytest.mark.parametrize(
    "c", [(1e8, 1e8, 1e8, 1e8), (1e-8, 1e-8, 1e-8, 1e-8), (1e8, 1e8, 1, 1), (1e8, 1, 1, 1), (1, 1e-8, 1, 1e4)], ids=str
)
def test_information_two_filter_in_any_units(c, joseph):
    """``joseph=True`` dropped the future when ``Theta`` was below 1e-16 in absolute terms."""
    name, c = "model_x2_y2_AQ_pairwise", np.array(c, dtype=float)
    data = Linear_PKF(_scaled(name, 1.0), sKey=3).simulate_N_data(60)
    ref = Linear_PKS(_scaled(name, 1.0), method="RTS")
    ref.process_N_data_smoother(None, iter(data))
    s = Linear_PKS(_scaled(name, c), method="MF-info", joseph=joseph)
    s.process_N_data_smoother(None, iter(_scaled_data(data, c, 2)))
    for a, b in zip(ref.history, s.history, strict=True):
        np.testing.assert_allclose(b["Xkp1_smooth"] / c[:2, None], a["Xkp1_smooth"], atol=1e-8)
        np.testing.assert_allclose(b["PXXkp1_smooth"] / np.outer(c[:2], c[:2]), a["PXXkp1_smooth"], atol=1e-8)


@pytest.mark.parametrize("c", [(1, 1), (1, 1e-4), (1, 1e-5), (1e-5, 1e-5), (1e4, 1e-4)], ids=str)
def test_back_action_statistic_in_any_units(c):
    """1e-9 * I was added to Q: as large as Var(y) when y is measured in small units."""
    name, c = "model_x1_y1_AQ_pairwise", np.array(c, dtype=float)
    data = Linear_PKF(_scaled(name, 1.0), sKey=3).simulate_N_data(100)
    ref = back_action_lrt(_scaled(name, 1.0), data, max_iter=40, tol=0.0)
    got = back_action_lrt(_scaled(name, c), _scaled_data(data, c, 1), max_iter=40, tol=0.0)
    assert got.stat == pytest.approx(ref.stat, rel=1e-6)
    np.testing.assert_allclose(got.A_xy / c[0] * c[1], ref.A_xy, rtol=1e-4)


# ----------------------------------------------------------------------
# UKF, PF, PPF: additive noise
# ----------------------------------------------------------------------


def test_ukf_keeps_a_noise_of_small_variance():
    """State noise 1e-13 next to an observation noise 0.2: it was dropped, and the UKF diverged."""
    p = _nonlinear([[1e-13, 0.0], [0.0, 0.2]], [[2e-12, 0.0], [0.0, 2.2]],
                   f=lambda x, t, dt=1: 0.9 * x + 2 * t, h=lambda x, u, dt=1: 1e6 * x + u)
    A, B = np.array([[0.9, 0.0], [0.9e6, 0.0]]), np.array([[2.0, 0.0], [2e6, 1.0]])
    Q = B @ p.mQ @ B.T
    exact = _param(A, (Q + Q.T) / 2, p.Pz0, 1)
    data = Linear_PKF(exact, sKey=2).simulate_N_data(100)
    ref = Linear_PKF(exact).process_N_data(None, iter(data))
    ukf = NonLinear_UKF(p, sigmaSet="cpkf")
    out = ukf.process_N_data(None, iter(data))
    assert ukf.additive_noise is False
    np.testing.assert_allclose([r[4].item() for r in out], [r[4].item() for r in ref], atol=1e-10)


def test_a_sharp_prior_does_not_hide_a_multiplicative_noise():
    p = _nonlinear([[0.5, 0.0], [0.0, 0.2]], [[1e-10, 0.0], [0.0, 0.2]],
                   f=lambda x, t, dt=1: 0.9 * x + (1 + 3 * x**2 / (1 + x**2)) * t, h=lambda x, u, dt=1: x + u)
    assert NonLinear_UKF(p, sigmaSet="cpkf").additive_noise is False


def _power(x, t, dt=1):
    if np.any(x <= 0):
        raise NumericalError("x must be positive")
    return x**0.9 * np.exp(t)


def test_test_points_outside_the_domain_are_skipped(caplog):
    """One point with x < 0 made the check give up, and the UKF assume an additive noise."""
    kw = {"mQ": [[0.02, 0.0], [0.0, 0.05]], "h": lambda x, u, dt=1: x + u}
    p = _nonlinear(Pz0=[[4.0, 0.0], [0.0, 4.05]], mz0=(1.5, 1.5), f=_power, **kw)
    with caplog.at_level(logging.WARNING):
        assert NonLinear_UKF(p, sigmaSet="cpkf").additive_noise is False
    assert not caplog.records

    def nowhere(x, t, dt=1):
        raise NumericalError("no")

    with caplog.at_level(logging.WARNING):
        ukf = NonLinear_UKF(_nonlinear(Pz0=np.eye(2), f=nowhere, **kw), sigmaSet="cpkf")
    assert ukf.additive_noise is False and ukf._aug_set is not None
    assert "cannot be evaluated" in caplog.text


@pytest.mark.parametrize("size", [1e-6, 1.0, 1e9])
@pytest.mark.parametrize("additive", [True, False])
def test_additive_noise_is_recognised_whatever_its_size(additive, size):
    """The gap was compared with ``1 + |noise|``: blind to a small noise, and fooled by the
    rounding of a large ``g``."""
    def amp(x):
        return 1.0 if additive else 1 + (x / size) ** 2

    q, P0 = [[0.5e-6 * size**2, 0.0], [0.0, 0.2e-6 * size**2]], np.eye(2) * size**2

    def g(z, w, dt=1):
        x = z[..., :1, :]
        return np.concatenate([0.9 * x + w[..., :1, :], 0.5 * x + amp(x) * w[..., 1:, :]], axis=-2)

    ppf = NonLinear_PPF(_nonlinear(q, P0, g=g), n_particles=20, sKey=1)
    ppf._check_additive_noise()
    p = _nonlinear(q, P0, f=lambda x, t, dt=1: 0.9 * x + t, h=lambda x, u, dt=1: x + amp(x) * u)
    pf = NonLinear_PF(p, n_particles=20, sKey=1)
    pf._check_additive_noise()
    assert ppf.additive_noise is pf.additive_noise is NonLinear_UKF(p, sigmaSet="cpkf").additive_noise is additive


# ----------------------------------------------------------------------
# Diagnostics, metrics, generator
# ----------------------------------------------------------------------


def _verdict(M):
    """Status of the report. The filters modify a covariance only if the report says FAIL."""
    status = CovarianceMatrix(M).check().overall_status
    flt = Linear_PKF(_scaled("model_x1_y1_AQ_pairwise", 1.0))
    flt._check_covariance(M.copy(), 1, name="M")
    assert status == Status.FAIL or not flt.covariance_regularisations
    return status


def test_singular_covariance_gives_a_warning_whatever_the_rounding():
    """A 4 x 4 covariance of rank 3 was accepted one time in two."""
    for seed in range(100):
        V = np.random.default_rng(seed).standard_normal((4, 3))
        for scale in (1e-9, 1.0, 1e7):
            assert _verdict(scale * (V @ V.T)) == Status.WARNING


@pytest.mark.parametrize("position", range(4))
def test_covariance_verdict_does_not_depend_on_the_units(position):
    rng = np.random.default_rng(7)
    for _ in range(30):
        V = rng.standard_normal((4, 4))
        c = np.ones(4)
        c[position] = 1e10
        assert _verdict((V @ V.T + np.eye(4)) * np.outer(c, c)) != Status.FAIL
        bad = V @ np.diag([1.0, 1.0, 1.0, -0.5]) @ V.T
        bad[np.diag_indices(4)] = np.abs(np.diag(bad)) * 0.1
        assert _verdict(bad * np.outer(c, c)) == Status.FAIL


def test_covariance_verdicts_on_hand_cases():
    assert CovarianceMatrix(1e-14 * np.eye(2)).check().overall_status == Status.OK
    assert _verdict(np.zeros((2, 2))) == Status.WARNING
    assert _verdict(np.diag([1.0, 0.0])) == Status.WARNING
    assert _verdict(np.zeros((1, 1))) == Status.WARNING
    assert _verdict(np.array([[-1e-3]])) == Status.FAIL
    assert _verdict(np.diag([1.0, -1e-10])) == Status.FAIL
    for P in (np.zeros((2, 2)), np.diag([1.0, 0.0])):
        np.testing.assert_array_equal(CovarianceMatrix(P).regularized(), P)


def test_regularisation_follows_the_units():
    M, c = np.array([[1.0, 2.0], [2.0, 1.0]]), np.array([1.0, 1e6])
    np.testing.assert_allclose(
        CovarianceMatrix(M * np.outer(c, c)).regularized(), CovarianceMatrix(M).regularized() * np.outer(c, c)
    )


def test_nees_and_nis_do_not_depend_on_the_units():
    """``P = diag(1e16, 1)`` was called singular: NEES = inf."""
    name = "model_x2_y2_AQ_pairwise"
    data = Linear_PKF(_scaled(name, 1.0), sKey=3).simulate_N_data(60)
    scores = []
    for c in ((1, 1, 1, 1), (1e8, 1, 1, 1), (1, 1, 1e8, 1), (1, 1e-9, 1, 1)):
        c = np.array(c, dtype=float)
        f = Linear_PKF(_scaled(name, c))
        f.process_N_data(None, iter(_scaled_data(data, c, 2)))
        h = list(f.history)
        e = compute_errors(f, *([r[key] for r in h] for key in ("xkp1", "Xkp1_update", "PXXkp1_update")),
                           i_list=[r["ikp1"] for r in h], S_list=[r["Skp1"] for r in h])
        scores.append([e["nees_mean"], e["nis_mean"]])
    np.testing.assert_allclose(scores, [scores[0]] * 4, rtol=1e-8)


@pytest.mark.parametrize("dim_y,val_max", [(6, 0.15), (8, 0.1), (5, 0.05)])
def test_random_covariances_of_any_size(dim_y, val_max):
    """A determinant below 1e-10 was read as ``D is not invertible``."""
    mQ, _, Pz0 = init_random_params(1, dim_y, val_max)
    for M in (mQ, Pz0):
        assert np.linalg.eigvalsh(M).min() > 0 and np.abs(M).max() <= val_max


# ----------------------------------------------------------------------
# What is left of a component known exactly is rounding, not a variance
# ----------------------------------------------------------------------


@pytest.mark.parametrize("c", [1.0, 1e7])
def test_two_exact_observations_leave_the_third_state_alone(c):
    """The 2 x 2 residue of x2 and x3 was "regularised", and Var(x1) with it, by up to 1e16."""
    F = np.array([[0.7, 0.2, -0.3], [0.1, 0.5, 0.2], [-0.2, 0.3, 0.6]])
    for H in (np.eye(3)[1:], np.array([[0.3, 1.0, 0.0], [0.0, 0.2, 1.0]])):
        J = np.vstack([np.eye(3), H])
        A = np.hstack([J @ F, np.zeros((5, 2))])
        d = np.array([1.0, c, 1.0, 1.0, c])
        p = _param(A * np.outer(d, 1 / d), J @ J.T * np.outer(d, d), J @ J.T * np.outer(d, d), 3)
        data = Linear_PKF(p, sKey=1).simulate_N_data(40)
        oracle = _dense(_param(A, J @ J.T, J @ J.T, 3), [r[2] / d[3:, None] for r in data])
        for f in (Linear_PKF(p), NonLinear_EPKF(p), NonLinear_UPKF(p, sigmaSet="wan2000")):
            f.process_N_data(None, iter(data))
            assert f.covariance_regularisations == []
            for n, h in enumerate(f.history):
                m, P = oracle.given(oracle.x(n), n)
                np.testing.assert_allclose(h["Xkp1_update"] / d[:3, None], m, atol=1e-9)
                np.testing.assert_allclose(h["PXXkp1_update"] / np.outer(d[:3], d[:3]), P, atol=1e-9)


def test_lagged_observations_in_the_state():
    """State [x, y_n, y_{n-1}] with dim_y = 2: RTS, EPKS and UPKS were wrong by O(1)."""
    F, H, r = 0.8, np.array([[1.0], [0.5]]), 0.3
    A = np.zeros((7, 7))                      # z = [x, y_n, y_{n-1}; y_n]
    A[0, 0], A[1:3, :1], A[3:5, 1:3], A[5:, :1] = F, H * F, np.eye(2), H * F
    G = np.zeros((7, 3))
    G[0, 0], G[1:3, :1], G[5:, :1] = 1.0, H, H
    G[1:3, 1:] = G[5:, 1:] = r * np.eye(2)
    P0 = np.eye(7)
    P0[1:3, 5:] = P0[5:, 1:3] = np.eye(2)     # the copy of y_0 in the state is y_0
    p = _param(A, G @ G.T, P0, 5)
    data = Linear_PKF(p, sKey=1).simulate_N_data(25)
    oracle = _dense(p, [q[2] for q in data])
    for s in (Linear_PKS(p), NonLinear_EPKS(p), NonLinear_UPKS(p, sigmaSet="wan2000")):
        s.process_N_data_smoother(None, iter(data))
        _check_smoother(s.history, oracle, 1e-9)


def test_one_noise_source_warns_or_is_exact(caplog):
    """RTS gives 8.8 instead of 0.26 for a smoothed variance: it must say so. MBF is exact."""
    g = np.array([1.0, 1.0, 0.5])
    A = np.array([[0.9, 0.3, 0.0], [0.0, 0.2, 0.0], [0.9, 0.5, 0.0]])
    p = _param(A, np.outer(g, g), np.eye(3), 2)
    data = Linear_PKF(p, sKey=1).simulate_N_data(30)
    oracle = _dense(p, [q[2] for q in data])
    for method in ("BF", "MBF"):
        caplog.clear()
        s = Linear_PKS(p, method=method)
        s.process_N_data_smoother(None, iter(data))
        _check_smoother(s.history, oracle, 1e-9)
    for s in (Linear_PKS(p), NonLinear_EPKS(p), NonLinear_UPKS(p, sigmaSet="cpkf")):
        caplog.clear()
        s.process_N_data_smoother(None, iter(data))
        assert "loses digits" in caplog.text


def test_particle_filter_with_states_driven_by_the_observation_noise():
    """P'_x = Q - M R^-1 M^T has two zero directions; the noise of x3 was multiplied by 5 to 47."""
    for seed in range(60):
        r = np.random.default_rng(seed)
        G = np.zeros((4, 2))
        G[:2, 0], G[2, 1], G[3, 0] = r.uniform(-1.5, 1.5, 2), r.uniform(0.2, 1.5), 1.0 + r.uniform(0, 1)
        f = NonLinear_PPF(_param(0.5 * np.eye(4), G @ G.T, np.eye(4), 3), n_particles=10, sKey=1)
        f._precompute()
        L = f._cached["L"]
        np.testing.assert_allclose(L @ L.T, np.diag([0.0, 0.0, G[2, 1] ** 2]), atol=1e-12)


def test_additive_noise_does_not_depend_on_the_origin_of_the_units():
    """A sensor that saturates 50 sd away was non-additive in kelvins and additive in degrees."""
    for off in (0.0, 273.15):
        def h(x, u, dt=1, off=off):
            return np.clip(x + u, off - 50, off + 150)

        p = _nonlinear(np.diag([1.0, 4.0]), np.eye(2), [off + 20, off + 20], f=lambda x, t, dt=1: x + t, h=h)
        assert NonLinear_UKF(p, sigmaSet="cpkf").additive_noise is True


@pytest.mark.parametrize("unit", [1.0, 1e8])
def test_ukf_keeps_every_noise_source(unit):
    p = _nonlinear(
        np.diag([0.25, 0.25 * unit**2]), np.diag([1.0, unit**2]),
        f=lambda x, t, dt=1: 0.9 * x + (1 + 0.1 * x**2) * t, h=lambda x, u, dt=1: unit * x + u,
    )
    assert NonLinear_UKF(p, sigmaSet="cpkf")._L_noise.shape[1] == 2


@pytest.mark.parametrize("c", [1.0, 1e8])
def test_an_invalid_noise_is_refused_in_any_units(c):
    for M in ([[1.0, 0.0], [0.0, -0.04]], [[1.0, 1.0], [1.0, 0.0]], [[1.0, 0.5], [-0.5, 1.0]]):
        assert CovarianceMatrix(np.array(M) * np.outer([c, 1.0], [c, 1.0])).check().overall_status == Status.FAIL


def test_var_and_two_filter_refuse_what_they_cannot_invert():
    """Singular up to rounding only: both used to return wrong numbers."""
    A = np.array([[0.9, 0.1, 0.1], [0.0, 0.8, 0.0], [0.7, 0.2, 0.3]])
    tiny = _param(A, np.diag([0.3, 1e-17, 0.2]), np.eye(3), 2)
    V = np.random.default_rng(0).standard_normal((3, 2))
    flat = _param(A, np.diag([0.3, 0.1, 0.2]), V @ V.T, 2)
    for p, methods in ((tiny, ["VAR"]), (flat, ["VAR", "2F"])):
        data = Linear_PKF(p, sKey=1).simulate_N_data(20)
        for m in methods:
            with pytest.raises(CovarianceError):
                Linear_PKS(p, method=m).process_N_data_smoother(None, iter(data))


def test_dynamics_em_refuses_a_singular_noise():
    p = _param(np.array([[0.6, 0.0], [0.3, 0.0]]), np.ones((2, 2)), np.eye(2), 1)
    data = [(k, None, np.array([[float(k % 3)]])) for k in range(10)]
    with pytest.raises(CovarianceError, match="singular"):
        estimate_dynamics_em(p, data)


# ----------------------------------------------------------------------
# Small variances that are real, and large means
# ----------------------------------------------------------------------


@pytest.mark.parametrize("dx", [1, 4])
@pytest.mark.parametrize("P0,R", [(1e10, 5e-6), (1e12, 1e-4)])
def test_a_broad_prior_does_not_freeze_the_filter(dx, P0, R):
    """Var(x | y_0) is the rounding of P0: taken for 0, it made the filter ignore the later data."""
    A = np.zeros((2 * dx, 2 * dx))
    A[:dx, :dx] = A[dx:, :dx] = np.eye(dx)
    mQ, Pz0 = np.zeros_like(A), P0 * np.ones((2, 2))
    mQ[dx:, dx:] = R * np.eye(dx)
    Pz0[1, 1] += R
    p = _param(A, mQ, np.kron(Pz0, np.eye(dx)), dx)
    y = 1e3 + np.sqrt(R) * np.random.default_rng(0).standard_normal((50, dx, 1))
    for f in (Linear_PKF(p), NonLinear_EPKF(p), NonLinear_UPKF(p, sigmaSet="wan2000")):
        f.process_N_data(None, iter([(k, None, v) for k, v in enumerate(y)]))
        last = f.history.last()
        np.testing.assert_allclose(last["Xkp1_update"], y.mean(axis=0), atol=0.2 * np.sqrt(R / 50))
        np.testing.assert_allclose(last["PXXkp1_update"].diagonal(), R / 50, rtol=0.05)


def _constant_velocity(V, R, q):
    """Position and velocity of prior variance V, position observed with variance R."""
    F, H = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[1.0, 0.0]])
    J = np.vstack([np.eye(2), H])
    A = np.hstack([J @ F, np.zeros((3, 1))])
    W = np.diag([0.0, 0.0, R])
    return _param(A, J @ (q * np.array([[1 / 3, 0.5], [0.5, 1.0]])) @ J.T + W, V * J @ J.T + W, 2)


def test_smoothers_with_a_broad_prior_and_an_accurate_sensor(caplog):
    """RTS, EPKS and UPKS were off by 2 sd without a word; the velocity variance of BF and MBF by 1e5."""
    p = _constant_velocity(1e8, 1e-6, 1e-6)
    r = np.random.default_rng(0)
    data = [(k, None, np.array([[3.0 * k + 1e-3 * r.standard_normal()]])) for k in range(12)]
    ref = Linear_PKS(p, method="VAR")
    ref.process_N_data_smoother(None, iter(data))
    smoothers = [Linear_PKS(p, method=m) for m in ("RTS", "MF-info", "BF", "MBF")]
    for s in (*smoothers, NonLinear_EPKS(p), NonLinear_UPKS(p, sigmaSet="wan2000")):
        caplog.clear()
        s.process_N_data_smoother(None, iter(data))
        for a, b in zip(s.history, ref.history, strict=True):
            sd = np.sqrt(b["PXXkp1_smooth"].diagonal())
            assert np.all(np.abs(a["Xkp1_smooth"] - b["Xkp1_smooth"])[:, 0] < 0.05 * sd)
            if getattr(s, "method", "") in ("BF", "MBF"):
                continue
            np.testing.assert_allclose(a["PXXkp1_smooth"].diagonal(), sd**2, rtol=0.05)
        assert "loses digits" in caplog.text


def test_no_loss_of_digits_on_the_shipped_models(caplog):
    for name in ModelFactoryLinear.list_models():
        p = ParamLinear.from_model(ModelFactoryLinear.create(name))
        for m in ("RTS", "BF", "MBF", "MF-info"):
            Linear_PKS(p, method=m, sKey=1).process_N_data_smoother(N=60)
    assert "loses digits" not in caplog.text


@pytest.mark.parametrize("k", [1.9, 2.3, 2.9])
def test_one_noise_source_with_an_unstable_zero(k):
    """x' = x/2 + k w, y' = x + w: P = 0 is a fixed point that the real filter leaves."""
    g = np.array([k, 1.0])
    p = _param(np.array([[0.5, 0.0], [1.0, 0.0]]), np.outer(g, g), np.diag([1e-16, 1.0]), 1)
    data = Linear_PKF(p, sKey=1).simulate_N_data(200)
    f = Linear_PKF(p)
    f.process_N_data(None, iter(data))
    # Riccati fixed point: P = (k - 1/2)^2 - 1
    np.testing.assert_allclose(f.history.last()["PXXkp1_update"], (k - 0.5) ** 2 - 1, rtol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e5])
def test_ukf_on_an_augmented_state_far_from_zero(offset):
    """The y part of the state is known exactly, up to the rounding of sigma points of size offset."""
    F = np.array([[0.9, 0.1, 0.05, 0.0], [0.0, 0.8, 0.0, 0.1], [1.0, 0.2, 0.0, -0.3], [0.0, 1.0, 0.3, 0.0]])
    J = np.vstack([np.eye(4), np.eye(4)[2:]])
    G = 0.4 * np.random.default_rng(0).standard_normal((4, 4))
    mQ = np.zeros((6, 6))
    mQ[:4, :4] = G @ G.T + 0.05 * np.eye(4)
    p = ParamNonLinear(
        0, 4, 2, mQ=mQ, mz0=np.full((6, 1), offset), Pz0=J @ J.T, augmented=True, pairwiseModel=False, g=None,
        f=lambda x, t, dt: offset + F @ (x - offset) + t, h=lambda x, u, dt: x[..., 2:, :] + u, jacobiens_g=None,
        alpha=0.25, beta=2.0, kappa=0.0, lambda_=0.0,
    )
    oracle = Linear_PKF(_param(np.hstack([J @ F, np.zeros((6, 2))]), J @ mQ[:4, :4] @ J.T, J @ J.T, 4))
    for seed in range(5):
        y = np.random.default_rng(seed).standard_normal((60, 2, 1))
        f = NonLinear_UKF(p, sigmaSet="wan2000")
        f.process_N_data(None, iter([(k, None, v + offset) for k, v in enumerate(y)]))
        oracle.process_N_data(None, iter([(k, None, v) for k, v in enumerate(y)]))
        for a, b in zip(f.history, oracle.history, strict=True):
            np.testing.assert_allclose(a["Xkp1_update"] - offset, b["Xkp1_update"], atol=1e-7)


def test_ukf_with_correlated_noises_and_a_component_known_exactly():
    F, H, M = np.array([[0.7, 1.0], [0.0, 1.0]]), np.array([[1.0, 0.0]]), 0.1
    mQ = np.array([[0.3, 0.0, M], [0.0, 0.0, 0.0], [M, 0.0, 0.2]])
    p = ParamNonLinear(
        0, 2, 1, mQ=mQ, mz0=np.array([[0.0], [0.5], [0.0]]), Pz0=np.diag([1.0, 0.0, 1.0]), augmented=False,
        pairwiseModel=False, g=None, f=lambda x, t, dt: F @ x + t, h=lambda x, u, dt: H @ x + u,
        jacobiens_g=None, alpha=0.25, beta=2.0, kappa=0.0, lambda_=0.0,
    )
    data = [(k, None, np.array([[float(k % 3)]])) for k in range(20)]
    f = NonLinear_UKF(p, sigmaSet="wan2000")
    f.process_N_data(None, iter(data))
    x, P = np.array([[0.0], [0.5]]), np.diag([1.0, 0.0])
    for _, _, y in data[1:]:
        x, P = F @ x, F @ P @ F.T + mQ[:2, :2]
        C = P @ H.T + mQ[:2, 2:]
        S = H @ P @ H.T + H @ mQ[:2, 2:] + (H @ mQ[:2, 2:]).T + 0.2
        x, P = x + C / S * (y - H @ x), P - C @ C.T / S
    np.testing.assert_allclose(f.history.last()["Xkp1_update"], x, atol=1e-10)


def test_particle_filters_accept_nearly_collinear_noises():
    """Three state noises from two sources, one almost equal to another: refused one time in four."""
    for seed in range(40):
        r = np.random.default_rng(seed)
        B = r.standard_normal((3, 2))
        B[1] = B[0] * r.uniform(0.5, 2) + [0.0, 1e-5]
        mQ = np.zeros((4, 4))
        mQ[:3, :3], mQ[3, 3] = B @ B.T, 1.0
        L = chol_psd(mQ[:3, :3])
        np.testing.assert_allclose(L @ L.T, mQ[:3, :3], atol=1e-12)
        f = NonLinear_PPF(_param(0.5 * np.eye(4), mQ, np.eye(4), 3), n_particles=10, sKey=1)
        f._precompute()
        np.testing.assert_allclose(f._cached["L"] @ f._cached["L"].T, mQ[:3, :3], atol=1e-12)


def test_ppf_proposal_with_two_almost_equal_sensor_noises():
    """The rounding of one tiny variance was added to the others, in proportion: + 40 % here."""
    e = 1e-5
    for seed in range(1000, 1040):
        r = np.random.default_rng(seed)
        G = np.hstack([r.standard_normal((5, 2)), np.zeros((5, 3))])  # x_i and y_i share two noises
        G[:3, 2:] = e * np.diag(r.uniform(0.5, 1, 3))
        G[4] = G[3] + e * r.standard_normal(5)                        # y2 is almost y1
        f = NonLinear_PPF(_param(0.3 * np.eye(5), G @ G.T, np.eye(5), 3), n_particles=10, sKey=1)
        f._precompute()
        L = f._cached["L"]
        # exact: what the rows of y leave of the rows of x
        U = np.linalg.qr(np.vstack([G[3], (G[4] - G[3]) / e]).T)[0]
        X = G[:3] - G[:3] @ U @ U.T
        sd = np.sqrt((G[:3] ** 2).sum(axis=1))
        assert (np.abs(L @ L.T - X @ X.T) / np.outer(sd, sd)).max() < 1e-3


def test_particle_filters_with_observations_in_very_different_units():
    for c in (1.0, 1e8):
        R = np.diag([0.2, 0.2 * c**2])
        f = NonLinear_PPF(_param(0.5 * np.eye(3), np.diag([1.0, *R.diagonal()]), np.eye(3), 1), n_particles=10)
        f._precompute()
        np.testing.assert_allclose(f._cached["R_inv"] @ R, np.eye(2), atol=1e-12)


def test_additive_verdict_when_the_state_has_huge_units():
    """193 THz in Hz, detuning of 1 GHz: the rounding of x was compared with a gap in units of y."""
    def h(x, u, dt=1):
        s = (x - 193.1e12) / 1e9
        return np.tanh(s) + np.exp(s) * u

    p = _nonlinear(np.diag([0.1 * 1e18, 0.01]), np.diag([1e18, 1.0]), [193.1e12, 0.0],
                   f=lambda x, t, dt=1: 193.1e12 + 0.9 * (x - 193.1e12) + t, h=h)
    assert NonLinear_UKF(p, sigmaSet="cpkf").additive_noise is False


def test_back_action_statistic_in_any_units_with_several_states():
    """BFGS worked in the units of A: 2.0895 became 1.95 with y in thousandths, 0.015 in millionths."""
    for name in ("model_x2_y2_AQ_pairwise", "model_x3_y1_AQ_pairwise"):
        p = _scaled(name, 1.0)
        data = Linear_PKF(p, sKey=0).simulate_N_data(60)
        ref = back_action_lrt(p, data).stat
        for cy in (1e-3, 1e-6):
            c = np.r_[np.ones(p.dim_x), np.full(p.dim_y, cy)]
            stat = back_action_lrt(_scaled(name, c), _scaled_data(data, c, p.dim_x)).stat
            np.testing.assert_allclose(stat, ref, atol=1e-6)


@pytest.mark.parametrize("q", [1e-12, 1e-14, 1e-16])
def test_dynamics_em_with_a_nearly_constant_state(q):
    """The E-step lost its digits when a noise is far below the predicted variance."""
    J = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    R = np.diag([0.0, 0.0, 0.5])
    A = np.hstack([J @ np.diag([0.7, 1.0]), np.zeros((3, 1))])
    data = [(k, None, np.array([[3.0 + np.sin(k) + 0.5 * np.cos(7 * k)]])) for k in range(80)]
    fits = [
        estimate_dynamics_em(
            _param(A, J @ np.diag([1.0, v]) @ J.T + R, J @ np.diag([2.0, 10.0]) @ J.T + R, 2),
            data, learn_back_action=False, max_iter=10, tol=0.0,
        ).A_yy
        for v in (q, 1e-10)  # both are as good as constant over 80 steps
    ]
    np.testing.assert_allclose(fits[0], fits[1], atol=1e-7)


def test_particle_methods_say_that_the_cloud_is_a_single_point(caplog):
    p = _nonlinear(np.eye(2), np.eye(2), g=lambda z, w, dt=1: 0.5 * z + w)
    NonLinear_PPF(p, n_particles=10)._check_covariance(np.zeros((1, 1)), 3, name="P")
    assert "all the weight is on one particle" in caplog.text


def test_no_warning_for_a_broad_prior_with_an_ordinary_sensor(caplog):
    p = _constant_velocity(1e7, 1.0, 1e-6)
    Linear_PKS(p, method="MF-info", sKey=1).process_N_data_smoother(N=40)
    assert "loses digits" not in caplog.text


def test_information_joseph_form_is_as_accurate_as_the_plain_one():
    """Theta scaled by its own diagonal lost 3 to 4 digits on a slow model with a broad prior."""
    p = _constant_velocity(1e7, 1e-2, 1e-10)
    data = [(k, None, np.array([[0.1 * np.sin(k)]])) for k in range(200)]
    runs = [Linear_PKS(p, method="MF-info", joseph=j) for j in (False, True)]
    for s in runs:
        s.process_N_data_smoother(None, iter(data))
    for a, b in zip(runs[0].history, runs[1].history, strict=True):
        sd = np.sqrt(a["PXXkp1_smooth"].diagonal())[:, None]
        assert np.abs((a["Xkp1_smooth"] - b["Xkp1_smooth"]) / sd).max() < 1e-8


def test_covariance_tolerance_is_a_half_width():
    with pytest.raises(ValueError, match="half-width"):
        CovarianceMatrix(np.eye(2), CovarianceTolerances(eigenvalue_fail=-1e-8))


@pytest.mark.parametrize("cls", [NonLinear_UPKF, NonLinear_UKF])
@pytest.mark.parametrize("phi, theta", [((0.9, -0.4, 0.2), (0.5, -0.3, 0.2)), ((0.5, 0.2, 0.1), (0.5, 0.3, 0.0))])
def test_sigma_point_filters_on_an_arma_model(cls, phi, theta):
    """One noise source: P goes to 0, and its rounding is that of the predicted variance, in any direction."""
    F, K = np.zeros((4, 4)), np.append(np.add(phi, theta), 1.0)[:, None]     # s = [a, y], a in innovations form
    F[:3, 0], F[0, 1], F[1, 2], F[3, 0] = phi, 1.0, 1.0, 1.0
    J = np.vstack([np.eye(4), np.eye(4)[3:]])
    mQ = np.zeros((5, 5))
    mQ[:4, :4] = K @ K.T
    p = ParamNonLinear(
        0, 4, 1, mQ=mQ, mz0=np.zeros((5, 1)), Pz0=J @ J.T, augmented=True, pairwiseModel=False, g=None,
        f=lambda x, t, dt: F @ x + t, h=lambda x, u, dt: x[..., 3:, :] + u, jacobiens_g=None,
        alpha=0.25, beta=2.0, kappa=0.0, lambda_=0.0,
    )
    linear = _param(np.hstack([J @ F, np.zeros((5, 1))]), J @ mQ[:4, :4] @ J.T, J @ J.T, 4)
    for seed in range(5):
        data = Linear_PKF(linear, sKey=seed + 1).simulate_N_data(120)
        f = cls(p if cls is NonLinear_UKF else linear, sigmaSet="wan2000")
        f.process_N_data(None, iter(data))
        oracle = Linear_PKF(linear)
        oracle.process_N_data(None, iter(data))
        for a, b in zip(f.history, oracle.history, strict=True):
            np.testing.assert_allclose(a["Xkp1_update"], b["Xkp1_update"], atol=1e-8)


@pytest.mark.parametrize("sigma_set", ["wan2000", "cpkf"])
@pytest.mark.parametrize("decay", [1.0, 0.5])
def test_upks_with_a_known_component_that_is_not_zero(decay, sigma_set):
    """The rounding of the sigma-point mean passed for the variance of c: errors up to 73 sd, no message."""
    for seed in range(12):
        r = np.random.default_rng(seed)
        M, H, c = r.standard_normal((2, 2)), r.standard_normal((1, 3)), r.uniform(1, 10)
        F = np.zeros((3, 3))
        F[:2, :2] = 0.8 * M / np.abs(np.linalg.eigvals(M)).max()
        F[:2, 2], F[2, 2] = r.standard_normal(2), decay
        J = np.vstack([np.eye(3), H])
        W = np.diag([0.0, 0.0, 0.0, 0.5])
        p = _param(np.hstack([J @ F, np.zeros((4, 1))]), J @ np.diag([1.0, 0.5, 0.0]) @ J.T + W,
                   J @ np.diag([1.0, 1.0, 0.0]) @ J.T + W, 3, J @ [0.0, 0.0, c])
        data = Linear_PKF(p, sKey=1).simulate_N_data(30)
        s, oracle = NonLinear_UPKS(p, sigmaSet=sigma_set), Linear_PKS(p, method="MBF")
        for q in (s, oracle):
            q.process_N_data_smoother(None, iter(data))
        for a, b in zip(s.history, oracle.history, strict=True):
            np.testing.assert_allclose(a["Xkp1_smooth"], b["Xkp1_smooth"], atol=1e-9)
            np.testing.assert_allclose(a["PXXkp1_smooth"], b["PXXkp1_smooth"], atol=1e-9)


@pytest.mark.parametrize("origin", [0.0, 6.4e6])
def test_a_noise_that_enters_a_component_without_noise(origin):
    """One acceleration moves the position too: not additive, even with an origin far away."""
    def f(x, t, dt=1):
        return np.concatenate([x[..., :1, :] + x[..., 1:, :] + 0.5 * t[..., 1:, :], x[..., 1:, :] + t[..., 1:, :]], -2)

    p = ParamNonLinear(
        0, 2, 1, mQ=np.diag([0.0, 1e-6, 1e-6]), mz0=np.array([[origin], [0.0], [origin]]), Pz0=1e-5 * np.eye(3),
        augmented=False, pairwiseModel=False, g=None, f=f, h=lambda x, u, dt=1: x[..., :1, :] + u,
        jacobiens_g=None, alpha=0.25, beta=2.0, kappa=0.0, lambda_=0.0,
    )
    assert NonLinear_UKF(p, sigmaSet="wan2000").additive_noise is False
