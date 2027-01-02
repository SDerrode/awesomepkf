"""The estimators against independent computations written here in plain numpy.

Three oracles, none of which uses the library's recursions:

- **dense conditioning**: the whole record ``(z_0 .. z_N)`` of an affine Gaussian model is one
  Gaussian vector, so filtered, predicted and smoothed laws are blocks of a conditional Gaussian;
- **one step recomputed** from what the library stored at the step before (sigma points,
  particles, finite-difference Jacobians);
- **hand values** for the metrics.

The records are short and the seeds fixed: every test is deterministic.
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import chi2
from scipy.stats import multivariate_normal as mvn

from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
from awesomepkf.classes.nonlinear_epks import NonLinear_EPKS
from awesomepkf.classes.nonlinear_pf import NonLinear_PF
from awesomepkf.classes.nonlinear_ppf import NonLinear_PPF
from awesomepkf.classes.nonlinear_pps import NonLinear_PPS
from awesomepkf.classes.nonlinear_ukf import NonLinear_UKF
from awesomepkf.classes.nonlinear_uks import NonLinear_UKS
from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.classes.param_nonlinear import ParamNonLinear
from awesomepkf.classes.sigma_points_set import SigmaPointsSet
from awesomepkf.learning.em_partial_dynamics import (
    _y_loglik,
    back_action_lrt,
    estimate_dynamics_em,
)
from awesomepkf.learning.em_partial_noise import _e_step, _linear_param, _settled, estimate_noise_em
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.models.linear._amq import LinearAmQ
from awesomepkf.models.nonlinear import ModelFactoryNonLinear
from awesomepkf.tests._loglik import gaussian_loglik
from awesomepkf.utils.exceptions import NumericalError
from awesomepkf.utils.metrics import compute_errors

SIGMA_SETS = ["wan2000", "cpkf", "lerner2002", "ito2000"]


# ----------------------------------------------------------------------
# Oracle: dense Gaussian conditioning
# ----------------------------------------------------------------------


class Dense:
    """Law of ``z_0 .. z_N`` for ``z_{n+1} = A_n z_n + c_n + w_n``, ``w_n ~ N(0, Q_n)``, given some ``y``.

    ``ys[n]`` is ``(dim_y, 1)``; an all-NaN entry is a gap, left out of the conditioning.
    """

    def __init__(self, As, cs, Qs, m0, P0, ys, dx):
        self.d, self.dx, self.ys, self.T = len(m0), dx, ys, len(ys)
        d, T = self.d, self.T
        mean, cov = [m0.reshape(d, 1)], [P0]
        for A, c, Q in zip(As, cs, Qs, strict=True):
            mean.append(A @ mean[-1] + c)
            cov.append(A @ cov[-1] @ A.T + Q)
        self.M = np.vstack(mean)
        self.C = np.zeros((T * d, T * d))
        for j in range(T):
            block = cov[j]
            for i in range(j, T):
                self.C[i * d:(i + 1) * d, j * d:(j + 1) * d] = block
                self.C[j * d:(j + 1) * d, i * d:(i + 1) * d] = block.T
                if i + 1 < T:
                    block = As[i] @ block

    def x(self, n):
        return np.arange(n * self.d, n * self.d + self.dx)

    def y(self, n):
        return np.arange(n * self.d + self.dx, (n + 1) * self.d)

    def given(self, index, upto):
        """Mean and covariance of ``z[index]`` given the observed ``y_0 .. y_upto``."""
        seen = [n for n in range(upto + 1) if not np.isnan(self.ys[n]).any()]
        if not seen:
            return self.M[index], self.C[np.ix_(index, index)]
        iy = np.concatenate([self.y(n) for n in seen])
        K = np.linalg.solve(self.C[np.ix_(iy, iy)], self.C[np.ix_(iy, index)]).T
        r = np.vstack([self.ys[n] for n in seen]) - self.M[iy]
        return self.M[index] + K @ r, self.C[np.ix_(index, index)] - K @ self.C[np.ix_(iy, index)]

    def loglik(self):
        """``log p(y_1 .. y_N | y_0)``, the convention of the library."""
        ll = 0.0
        for n in range(1, self.T):
            m, S = self.given(self.y(n), n - 1)
            ll += mvn.logpdf(self.ys[n].ravel(), m.ravel(), S)
        return ll


def _dense(p, ys, G=None, u=None):
    """Dense oracle of a ParamLinear, with the optional control term ``G u_n``."""
    N = len(ys) - 1
    cs = [np.zeros((p.dim_xy, 1)) if G is None else G @ u[n].reshape(-1, 1) for n in range(N)]
    return Dense([p.A] * N, cs, [p.B @ p.mQ @ p.B.T] * N, p.mz0, p.Pz0, ys, p.dim_x)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------


def _param(dx, dy, A, B, mQ, mz0, Pz0, pairwise=True, **extra):
    kw = LinearAmQ(dx, dy, A=A, B=B, mQ=mQ, mz0=mz0, Pz0=Pz0, pairwiseModel=pairwise).get_params().copy()
    kw.pop("dim_x")
    kw.pop("dim_y")
    return ParamLinear(0, dx, dy, **kw, **extra)


def _spd(rng, d):
    L = rng.normal(size=(d, d))
    return L @ L.T / d + 0.3 * np.eye(d)


def _random_pairwise(dx, dy, seed, **extra):
    """Full A, non-symmetric B, correlated noises, non-zero prior mean."""
    rng = np.random.default_rng(seed)
    d = dx + dy
    A = rng.normal(size=(d, d))
    A *= 0.8 / np.abs(np.linalg.eigvals(A)).max()
    B = np.eye(d) + 0.4 * rng.normal(size=(d, d))
    return _param(dx, dy, A, B, _spd(rng, d), 2.0 * rng.normal(size=(d, 1)), _spd(rng, d), **extra)


def _linear(name):
    return ParamLinear.from_model(ModelFactoryLinear.create(name))


def _nonlinear(name):
    return ParamNonLinear.from_model(ModelFactoryNonLinear.create(name))


def _smooth(smoother, sim, **kw):
    smoother.process_N_data_smoother(N=None, data_generator=iter(sim), **kw)
    return list(smoother.history)


def _filter(flt, sim):
    flt.process_N_data(N=None, data_generator=iter(sim))
    return list(flt.history)


def _check_filter(h, oracle, tol):
    for n, r in enumerate(h):
        m, P = oracle.given(oracle.x(n), n)
        np.testing.assert_allclose(r["Xkp1_update"], m, atol=tol)
        np.testing.assert_allclose(r["PXXkp1_update"], P, atol=tol)
        if n:
            m, P = oracle.given(oracle.x(n), n - 1)
            np.testing.assert_allclose(r["Xkp1_predict"], m, atol=tol)
            np.testing.assert_allclose(r["PXXkp1_predict"], P, atol=tol)


def _check_smoother(h, oracle, tol):
    for n, r in enumerate(h):
        m, P = oracle.given(oracle.x(n), oracle.T - 1)
        np.testing.assert_allclose(r["Xkp1_smooth"], m, atol=tol)
        np.testing.assert_allclose(r["PXXkp1_smooth"], P, atol=tol)


# ----------------------------------------------------------------------
# Linear filter and smoothers, gaps, control input
# ----------------------------------------------------------------------


@pytest.mark.parametrize("gaps", [(), (2, 3)], ids=["full", "gaps"])
@pytest.mark.parametrize("dims", [(1, 1), (2, 2), (3, 1), (1, 2)], ids=str)
def test_linear_filter_and_smoothers_are_the_conditional_law(dims, gaps):
    p = _random_pairwise(*dims, seed=10 * dims[0] + dims[1])
    sim = Linear_PKF(p, sKey=3).simulate_N_data(6)
    sim = [(k, x, np.full_like(y, np.nan) if k in gaps else y) for k, x, y in sim]
    oracle = _dense(p, [y for _, _, y in sim])
    # only the RTS pass supports gaps; the others refuse them
    for method in ("RTS",) if gaps else ("RTS", "BF", "MBF", "MF", "MF-info", "DWY", "VAR"):
        h = _smooth(Linear_PKS(p, method=method), sim)
        _check_filter(h, oracle, 1e-9)
        _check_smoother(h, oracle, 1e-9)


@pytest.mark.parametrize("gaps", [(), (2,)], ids=["full", "gap"])
def test_control_input_enters_every_mean(gaps):
    """Predicted, filtered and smoothed means all see ``G u_n``, at the right step."""
    rng = np.random.default_rng(5)
    G, u = rng.normal(size=(3, 2)), rng.normal(size=(6, 2))
    p = _random_pairwise(2, 1, seed=21, G=G)
    sim = Linear_PKF(p, sKey=3).simulate_N_data(6, u=u)
    sim = [(k, x, np.full_like(y, np.nan) if k in gaps else y) for k, x, y in sim]
    oracle = _dense(p, [y for _, _, y in sim], G, u)
    h = _smooth(Linear_PKS(p, method="RTS"), sim, u=u)
    _check_filter(h, oracle, 1e-9)
    _check_smoother(h, oracle, 1e-9)
    for n in gaps:  # a gap step also keeps the mean of the couple and the law of the missing y
        np.testing.assert_allclose(h[n]["Zkp1_joint"][:2], h[n]["Xkp1_update"], atol=1e-12)
        np.testing.assert_allclose(h[n]["Ykp1_smooth"], oracle.given(oracle.y(n), 6)[0], atol=1e-9)

    # the filter alone, without the smoother
    flt = Linear_PKF(p)
    flt.process_N_data(None, iter(sim), u=u)
    _check_filter(list(flt.history), oracle, 1e-9)
    # ... on data that it simulates itself, with the same control
    own = Linear_PKF(p, sKey=3).process_N_data(6, u=u)
    for r, (_, x, y) in zip(own, Linear_PKF(p, sKey=3).simulate_N_data(6, u=u), strict=True):
        np.testing.assert_array_equal(r[1], x)
        np.testing.assert_array_equal(r[2], y)


@pytest.mark.parametrize("joseph", [False, True])
def test_rts_stores_the_lag_one_covariance_and_the_law_of_a_missing_observation(joseph):
    """The identity ``P_{n+1|N} G_n^T`` on the X block alone is wrong before a gap."""
    p = _random_pairwise(2, 2, seed=4)
    gaps = (2, 3, 6)
    sim = [(k, x, np.full_like(y, np.nan) if k in gaps else y)
           for k, x, y in Linear_PKF(p, sKey=3).simulate_N_data(6)]
    oracle = _dense(p, [y for _, _, y in sim])
    h = _smooth(Linear_PKS(p, method="RTS", joseph=joseph), sim)
    for n in range(6):
        both = np.r_[4 * (n + 1):4 * (n + 1) + 2, 4 * n:4 * n + 2]
        _, P = oracle.given(both, 6)
        np.testing.assert_allclose(h[n]["Mk_smooth"], P[:2, 2:], atol=1e-9)
    for n, r in enumerate(h):
        assert ("Ykp1_smooth" in r) == (n in gaps)
        if n in gaps:
            m, P = oracle.given(np.arange(4 * n + 2, 4 * n + 4), 6)
            np.testing.assert_allclose(r["Ykp1_smooth"], m, atol=1e-9)
            np.testing.assert_allclose(r["PYYkp1_smooth"], P, atol=1e-9)


def test_simulator_applies_the_control_of_the_same_step():
    """With almost no noise the couple follows ``mu_{n+1} = A mu_n + G u_n``."""
    rng = np.random.default_rng(0)
    G, u = rng.normal(size=(4, 2)), rng.normal(size=(10, 2))
    base = _linear("model_x2_y2_AQ_pairwise")
    tiny = 1e-16 * np.eye(4)
    p = _param(2, 2, base.A, np.eye(4), tiny, base.mz0, tiny, G=G)
    mu = p.mz0
    for n, (_, x, y) in enumerate(Linear_PKF(p, sKey=1).simulate_N_data(10, u=u)):
        np.testing.assert_allclose(np.vstack((x, y)), mu, atol=1e-6)
        if n < 10:
            mu = p.A @ mu + G @ u[n].reshape(-1, 1)


def test_f_and_h_are_the_blocks_of_the_couple():
    """``f`` and ``h`` of a ParamLinear: the blocks of ``A`` and ``B``, noise input included."""
    p, rng = _random_pairwise(2, 2, seed=22), np.random.default_rng(1)
    x, w = rng.normal(size=(2, 1)), rng.normal(size=(2, 1))
    np.testing.assert_allclose(p.f(x, w, 1), p.A[:2, :2] @ x + p.B[:2, :2] @ w, atol=1e-12)
    np.testing.assert_allclose(p.h(x, w, 1), p.A[2:, :2] @ x + p.B[2:, 2:] @ w, atol=1e-12)


@pytest.mark.parametrize("name", [n for n in ModelFactoryNonLinear.list_models() if n.endswith("_augmented")])
def test_simulated_observation_of_an_augmented_model_is_its_state_copy(name):
    p = _nonlinear(name)
    for _, x, y in NonLinear_EPKF(p, sKey=5).simulate_N_data(20):
        np.testing.assert_array_equal(y, x[-p.dim_y:])


# ----------------------------------------------------------------------
# Nonlinear filters and smoothers on linear models: they must be exact
# ----------------------------------------------------------------------


@pytest.mark.parametrize("dims", [(1, 1), (2, 2), (3, 1)], ids=str)
def test_epkf_and_epks_are_exact_on_linear_models(dims):
    p = _random_pairwise(*dims, seed=10 * dims[0] + dims[1])
    sim = Linear_PKF(p, sKey=3).simulate_N_data(6)
    oracle = _dense(p, [y for _, _, y in sim])
    h = _smooth(NonLinear_EPKS(p), sim)
    _check_filter(h, oracle, 1e-9)
    _check_smoother(h, oracle, 1e-9)


@pytest.mark.parametrize("sigma_set", SIGMA_SETS)
def test_upkf_and_upks_are_exact_on_linear_models(sigma_set):
    p = _random_pairwise(2, 2, seed=22)
    sim = Linear_PKF(p, sKey=3).simulate_N_data(6)
    oracle = _dense(p, [y for _, _, y in sim])
    h = _smooth(NonLinear_UPKS(p, sigmaSet=sigma_set), sim)
    _check_filter(h, oracle, 1e-9)
    _check_smoother(h, oracle, 1e-9)


@pytest.mark.parametrize("sigma_set", SIGMA_SETS)
@pytest.mark.parametrize("name", ["model_x2_y2_AQ_classic", "model_x3_y1_AQ_classic"])
def test_ukf_is_exact_on_linear_models(name, sigma_set):
    """These models have a noise input matrix B different from the identity."""
    p = _linear(name)
    sim = Linear_PKF(p, sKey=3).simulate_N_data(6)
    _check_filter(_filter(NonLinear_UKF(p, sigmaSet=sigma_set), sim), _dense(p, [y for _, _, y in sim]), 1e-9)


def test_uks_is_exact_when_the_model_is_markov_in_x():
    """Independent noises of x and y: the backward gain on x alone loses nothing."""
    F, H = np.array([[0.7, 0.3], [-0.2, 0.5]]), np.array([[1.0, -0.4]])
    Qx, Ry = np.array([[0.3, 0.1], [0.1, 0.2]]), np.array([[0.4]])
    A = np.block([[F, np.zeros((2, 1))], [H @ F, np.zeros((1, 1))]])
    B = np.block([[np.eye(2), np.zeros((2, 1))], [H, np.eye(1)]])
    mQ = np.block([[Qx, np.zeros((2, 1))], [np.zeros((1, 2)), Ry]])
    p = _param(2, 1, A, B, mQ, np.array([[1.0], [-1.0], [0.5]]), np.eye(3), pairwise=False)
    sim = Linear_PKF(p, sKey=3).simulate_N_data(6)
    oracle = _dense(p, [y for _, _, y in sim])
    h = _smooth(NonLinear_UKS(p, sigmaSet="wan2000"), sim)
    _check_filter(h, oracle, 1e-9)
    _check_smoother(h, oracle, 1e-9)


# ----------------------------------------------------------------------
# Nonlinear models: one step recomputed
# ----------------------------------------------------------------------


def _update(z, P, y, dx):
    K = np.linalg.solve(P[dx:, dx:], P[dx:, :dx]).T
    return z[:dx] + K @ (y - z[dx:]), P[:dx, :dx] - K @ P[dx:, :dx]


def _jacobian(fun, v, h=1e-6):
    steps = h * np.maximum(1.0, np.abs(v[:, 0]))
    return np.hstack([(fun(v + np.diag(steps)[:, [i]]) - fun(v - np.diag(steps)[:, [i]])) / (2 * s)
                      for i, s in enumerate(steps)])


def test_epkf_and_epks_linearise_at_the_observed_couple():
    """The EPKF is the exact filter, and the EPKS the exact smoother, of the affine model with
    finite-difference Jacobians at ``(x_{n|n}, y_n)``. On Lotka-Volterra they depend on ``y``."""
    p = _nonlinear("model_x1_y1_LotkaVolterra_pairwise")
    sim = NonLinear_EPKF(p, sKey=7).simulate_N_data(6)
    h = _smooth(NonLinear_EPKS(p), sim)
    zero = np.zeros((2, 1))
    As, cs, Qs = [], [], []
    for r in h[:-1]:
        z = np.vstack((r["Xkp1_update"], r["ykp1"]))
        A = _jacobian(lambda v: p.g(v, zero, 1), z)
        B = _jacobian(lambda w, z=z: p.g(z, w, 1), zero)
        As.append(A)
        cs.append(p.g(z, zero, 1) - A @ z)
        Qs.append(B @ p.mQ @ B.T)
    oracle = Dense(As, cs, Qs, p.mz0, p.Pz0, [y for _, _, y in sim], 1)
    _check_filter(h, oracle, 1e-6)
    _check_smoother(h, oracle, 1e-6)


@pytest.mark.parametrize("sigma_set", SIGMA_SETS)
def test_upkf_step_is_the_unscented_transform(sigma_set):
    p = _nonlinear("model_x2_y1_pairwise")
    sim = NonLinear_EPKF(p, sKey=7).simulate_N_data(8)
    h = _filter(NonLinear_UPKF(p, sigmaSet=sigma_set), sim)
    dx, na = p.dim_x, p.dim_x + p.dim_xy
    points = SigmaPointsSet.registry[sigma_set](dim=na, param=p)
    for prev, cur in itertools.pairwise(h):
        m, C = np.zeros((na, 1)), np.zeros((na, na))
        m[:dx], C[:dx, :dx], C[dx:, dx:] = prev["Xkp1_update"], prev["PXXkp1_update"], p.mQ
        out = np.array([p.g(np.vstack((s[:dx], prev["ykp1"])), s[dx:], 1)[:, 0]
                        for s in np.asarray(points._sigma_point(m, C))])
        z = points.Wm @ out
        P = (points.Wc[:, None] * (out - z)).T @ (out - z)
        x, Pxx = _update(z[:, None], P, cur["ykp1"], dx)
        np.testing.assert_allclose(cur["Xkp1_predict"], z[:dx, None], atol=1e-9)
        np.testing.assert_allclose(cur["PXXkp1_predict"], P[:dx, :dx], atol=1e-9)
        np.testing.assert_allclose(cur["Xkp1_update"], x, atol=1e-9)
        np.testing.assert_allclose(cur["PXXkp1_update"], Pxx, atol=1e-9)


def test_augmented_ukf_equals_upkf_on_multiplicative_noise():
    """Two codes for the same transform: [x; noise] in the UKF, [x; noise] with y fixed in the UPKF."""
    pair = _nonlinear("model_x1_y1_multiplicative")
    aug = _nonlinear("model_x1_y1_multiplicative_augmented")
    sim = NonLinear_EPKF(pair, sKey=7).simulate_N_data(40)
    a = _filter(NonLinear_UKF(aug, sigmaSet="wan2000"), [(k, np.vstack((x, y)), y) for k, x, y in sim])
    b = _filter(NonLinear_UPKF(pair, sigmaSet="wan2000"), sim)
    for ra, rb in zip(a, b, strict=True):
        np.testing.assert_allclose(ra["Xkp1_update"][:1], rb["Xkp1_update"], atol=1e-5)
        np.testing.assert_allclose(ra["PXXkp1_update"][:1, :1], rb["PXXkp1_update"], atol=1e-5)


def test_augmented_ukf_step_is_the_unscented_transform():
    """Lotka-Volterra: x and y both curve in the noise, so the central point counts in P_xy (Wc, not Wm)."""
    p = _nonlinear("model_x1_y1_LotkaVolterra_augmented")
    sim = NonLinear_EPKF(p, sKey=7).simulate_N_data(8)
    h = _filter(NonLinear_UKF(p, sigmaSet="wan2000"), sim)
    points = SigmaPointsSet.registry["wan2000"](dim=4, param=p)
    for prev, cur in itertools.pairwise(h):
        m, C = np.zeros((4, 1)), np.zeros((4, 4))
        m[:2], C[:2, :2], C[2:, 2:] = prev["Xkp1_update"], prev["PXXkp1_update"], p.mQ[:2, :2]
        out = np.array([p.g(np.vstack((s[:2], prev["ykp1"])), np.vstack((s[2:], [[0.0]])), 1)[:, 0]
                        for s in np.asarray(points._sigma_point(m, C))])
        z = points.Wm @ out
        P = (points.Wc[:, None] * (out - z)).T @ (out - z)
        x, Pxx = _update(z[:, None], P, cur["ykp1"], 2)
        np.testing.assert_allclose(cur["Xkp1_update"], x, atol=1e-7)
        np.testing.assert_allclose(cur["PXXkp1_update"], Pxx, atol=1e-7)


@pytest.mark.parametrize("dim", [1, 2, 3, 5])
@pytest.mark.parametrize("sigma_set", SIGMA_SETS)
def test_sigma_points_have_the_moments_of_a_correlated_gaussian(sigma_set, dim):
    rng = np.random.default_rng(dim)
    m, P = rng.normal(size=(dim, 1)), _spd(rng, dim)
    s = SigmaPointsSet.registry[sigma_set](dim=dim, param=SimpleNamespace(alpha=0.25, beta=2.0, kappa=0.0))
    pts = np.asarray(s._sigma_point(m, P))[:, :, 0]
    e = pts - m[:, 0]
    np.testing.assert_allclose(s.Wm @ pts, m[:, 0], atol=1e-12)
    np.testing.assert_allclose((s.Wm[:, None] * e).T @ e, P, atol=1e-12)
    if sigma_set in ("lerner2002", "ito2000"):  # degree 5: Isserlis' formula for the fourth moments
        m4 = np.einsum("n,ni,nj,nk,nl->ijkl", s.Wm, e, e, e, e)
        exact = (np.einsum("ij,kl->ijkl", P, P) + np.einsum("ik,jl->ijkl", P, P)
                 + np.einsum("il,jk->ijkl", P, P))
        np.testing.assert_allclose(m4, exact, atol=1e-11)


def test_lotka_volterra_constants():
    """Set C1: the deterministic map is at rest at (GAMMA/DELTA, ALPHA/BETA), with noise variances 0.01."""
    p = _nonlinear("model_x1_y1_LotkaVolterra_pairwise")
    rest = np.array([[0.35974 / 0.76738], [0.27503 / 0.01030]])
    np.testing.assert_allclose(p.g(rest, np.zeros((2, 1)), 1), rest, rtol=1e-12)
    np.testing.assert_allclose(p.mz0, rest, rtol=1e-12)
    np.testing.assert_allclose(p.mQ, 0.01 * np.eye(2), atol=1e-15)


# ----------------------------------------------------------------------
# Particle filters and smoother: one step recomputed, without resampling
# ----------------------------------------------------------------------


def _moments(w, pts):
    m = w @ pts
    return m[:, None], (w[:, None] * (pts - m)).T @ (pts - m)


@pytest.mark.parametrize("name", ["model_x2_y1_pairwise", "model_x2_y2_pairwise"])
def test_ppf_and_pps_follow_their_formulas(name):
    """Weights, moments and backward weights recomputed from the stored particles.

    With ``resample_threshold=0`` nothing is resampled, so the formulas do not depend on
    when the filter resamples.
    """
    p, n_p = _nonlinear(name), 40
    dx, zero = p.dim_x, np.zeros((p.dim_xy, 1))
    Q, M, R = p.mQ[:dx, :dx], p.mQ[:dx, dx:], p.mQ[dx:, dx:]
    sim = NonLinear_EPKF(p, sKey=3).simulate_N_data(6)
    h = _smooth(NonLinear_PPS(p, n_particles=n_p, sKey=1, resample_threshold=0.0), sim)
    g = [np.array([p.g(np.vstack((s, r["ykp1"])), zero, 1)[:, 0] for s in r["particles"]]) for r in h[:-1]]
    assert np.ptp(h[-1]["weights"]) > 1e-3  # the weights do matter in this run

    for prev, cur, mu in zip(h[:-1], h[1:], g, strict=True):
        w, y = prev["weights"], cur["ykp1"][:, 0]
        m, P = _moments(w, mu[:, :dx])
        np.testing.assert_allclose(cur["Xkp1_predict"], m, atol=1e-11)
        np.testing.assert_allclose(cur["PXXkp1_predict"], P + Q, atol=1e-11)
        w = w * np.array([mvn.pdf(y, c, R) for c in mu[:, dx:]])
        w /= w.sum()
        np.testing.assert_allclose(cur["weights"], w, atol=1e-11)
        m, P = _moments(w, mu[:, :dx] + (y - mu[:, dx:]) @ np.linalg.solve(R, M.T))
        np.testing.assert_allclose(cur["Xkp1_update"], m, atol=1e-11)
        np.testing.assert_allclose(cur["PXXkp1_update"], P + Q - M @ np.linalg.solve(R, M.T), atol=1e-11)

    ws = h[-1]["weights"]
    for cur, nxt, mu in zip(h[-2::-1], h[:0:-1], g[::-1], strict=True):
        z = np.hstack((nxt["particles"][:, :, 0], np.tile(nxt["ykp1"].T, (n_p, 1))))
        D = np.array([mvn.pdf(z, c, p.mQ) for c in mu])  # D[i, j] = p(z_{n+1}^j | x_n^i, y_n)
        ws = np.array([cur["weights"][i] * sum(ws[j] * D[i, j] / (cur["weights"] @ D[:, j]) for j in range(n_p))
                       for i in range(n_p)])
        np.testing.assert_allclose(cur["w_smooth"], ws, atol=1e-11)
        m, P = _moments(ws, cur["particles"][:, :, 0])
        np.testing.assert_allclose(cur["Xkp1_smooth"], m, atol=1e-11)
        np.testing.assert_allclose(cur["PXXkp1_smooth"], P, atol=1e-11)


def _spy_weights(flt):
    """Record the normalised weights of each step (the PF does not store them)."""
    seen, original = [], flt._safe_normalize_log_weights

    def spy(log_weights):
        seen.append(original(log_weights).copy())
        return seen[-1].copy()

    flt._safe_normalize_log_weights = spy
    return seen


def test_pf_follows_its_formulas(monkeypatch):
    p = _nonlinear("model_x2_y1_classic")
    dx, n_p = p.dim_x, 40
    Q, M, R = p.mQ[:dx, :dx], p.mQ[:dx, dx:], p.mQ[dx:, dx:]
    assert np.any(M != 0.0)
    sim = NonLinear_EPKF(p, sKey=3).simulate_N_data(6)
    flt = NonLinear_PF(p, n_particles=n_p, sKey=1, resample_threshold=0.0)
    weights, clouds, f = _spy_weights(flt), [], p.f

    def spy_f(x, t, dt=1):
        out = f(x, t, dt)
        if np.ndim(t) == 3:
            clouds.append((out[:, :, 0].copy(), np.array(t)[:, :, 0]))
        return out

    monkeypatch.setattr(p, "f", spy_f)
    h = _filter(flt, sim)
    assert len(clouds) == len(weights) == len(h) - 1

    w = np.full(n_p, 1.0 / n_p)
    K = np.linalg.solve(Q, M).T  # E[u | t] = K t
    for cur, got, (x, t) in zip(h[1:], weights, clouds, strict=True):
        m, P = _moments(w, x)
        np.testing.assert_allclose(cur["Xkp1_predict"], m, atol=1e-11)
        np.testing.assert_allclose(cur["PXXkp1_predict"], P, atol=1e-11)
        y_hat = np.array([p.h(s[:, None], np.zeros((p.dim_y, 1)), 1)[:, 0] for s in x]) + t @ K.T
        w = w * np.array([mvn.pdf(cur["ykp1"][:, 0], c, R - K @ M) for c in y_hat])
        w /= w.sum()
        np.testing.assert_allclose(got, w, atol=1e-11)
        m, P = _moments(w, x)
        np.testing.assert_allclose(cur["Xkp1_update"], m, atol=1e-11)
        np.testing.assert_allclose(cur["PXXkp1_update"], P, atol=1e-11)


@pytest.mark.parametrize("method", ["multinomial", "systematic", "stratified", "residual"])
def test_resampling_draws_each_particle_in_proportion_to_its_weight(method, param_nl_x1y1):
    n_p, draws = 50, 2000
    w = np.random.default_rng(0).random(n_p) ** 3
    w /= w.sum()
    flt = NonLinear_PPF(param_nl_x1y1, n_particles=n_p, sKey=1)
    count = sum(np.bincount(flt.resample(w.copy(), method), minlength=n_p) for _ in range(draws)) / draws
    # multinomial has the largest standard error, sqrt(n_p w (1 - w) / draws) < 0.05
    np.testing.assert_allclose(count, n_p * w, atol=0.15)


@pytest.mark.parametrize("kind", ["PF", "PPF"])
def test_a_dead_particle_stays_dead(kind):
    """Very precise observations and no resampling: weights underflow to 0 and must stay there."""
    mQ, zero = np.diag([1.0, 1e-4]), np.zeros((2, 1))
    if kind == "PPF":
        p = _param(1, 1, np.array([[0.8, 0.1], [1.0, 0.1]]), np.eye(2), mQ, zero, np.eye(2))
        flt = NonLinear_PPF(p, n_particles=200, sKey=1, resample_threshold=0.0)
        sim = Linear_PKF(p, sKey=3).simulate_N_data(60)
    else:  # x' = 0.9 x + t, y' = x' + u
        lin = _param(1, 1, np.array([[0.9, 0.0], [0.9, 0.0]]), np.array([[1.0, 0.0], [1.0, 1.0]]), mQ, zero,
                     np.eye(2), pairwise=False)
        p = ParamNonLinear(0, 1, 1, augmented=False, pairwiseModel=False, g=lin.g,
                           f=lambda x, t, dt=1: 0.9 * x + t, h=lambda x, u, dt=1: x + u,
                           mQ=mQ, mz0=zero, Pz0=np.eye(2), alpha=0.25, beta=2.0, kappa=0.0, lambda_=0.0,
                           jacobiens_g=None)
        flt = NonLinear_PF(p, n_particles=200, sKey=1, resample_threshold=0.0)
        sim = Linear_PKF(lin, sKey=3).simulate_N_data(60)
    weights = _spy_weights(flt)
    _filter(flt, sim)
    assert any((w == 0.0).any() for w in weights)
    for before, after in itertools.pairwise(weights):
        assert np.all(after[before == 0.0] == 0.0)


# ----------------------------------------------------------------------
# Learning: one EM iteration, the likelihood, the test
# ----------------------------------------------------------------------


def _record(name, N=12):
    p = _linear(name)
    sim = Linear_PKF(p, sKey=4).simulate_N_data(N)
    return p, sim, [y for _, _, y in sim]


@pytest.mark.parametrize("name", ["model_x2_y2_AQ_pairwise", "model_x3_y1_AQ_pairwise"])
def test_noise_m_step_is_the_mean_residual_second_moment(name):
    """``Q_new = (1/N) sum_n E[(z_{n+1} - A z_n)(z_{n+1} - A z_n)^T | y]``, from the joint posterior."""
    p, sim, ys = _record(name)
    d, N = p.dim_xy, len(ys) - 1
    Q0 = p.B @ p.mQ @ p.B.T + 0.1 * _spd(np.random.default_rng(1), d)
    oracle = Dense([p.A] * N, [np.zeros((d, 1))] * N, [Q0] * N, p.mz0, p.Pz0, ys, p.dim_x)
    Q_new = np.zeros((d, d))
    for n in range(N):
        pair = np.concatenate([oracle.x(n), oracle.x(n + 1)])
        m, P = oracle.given(pair, N)
        # residual = L [x_n; x_{n+1}] + c, the y being observed
        L = np.hstack((-p.A[:, :p.dim_x], np.eye(d)[:, :p.dim_x]))
        c = np.vstack((np.zeros((p.dim_x, 1)), ys[n + 1])) - p.A[:, p.dim_x:] @ ys[n]
        r = L @ m + c
        Q_new += (r @ r.T + L @ P @ L.T) / N
    res = estimate_noise_em(p, iter(sim), Q_init=Q0, max_iter=1, tol=0.0)
    np.testing.assert_allclose(res.Q, Q_new, atol=1e-7)
    assert res.loglik[0] == pytest.approx(oracle.loglik(), abs=1e-6)


@pytest.mark.parametrize("learn", [(True, True), (True, False), (False, True)], ids=["both", "A_xy", "A_yy"])
def test_dynamics_m_step_solves_its_normal_equations(learn):
    """The learned blocks minimise ``sum_n E[r_n^T Q^-1 r_n | y]``, so the gradient
    ``Q^-1 sum_n E[r_n | y] y_n^T`` vanishes on their rows (correlated noises: the rows interact)."""
    p0, sim, ys = _record("model_x2_y2_AQ_pairwise")
    dx, d, N = p0.dim_x, p0.dim_xy, len(ys) - 1
    mQ = _spd(np.random.default_rng(2), d)
    p = _param(dx, p0.dim_y, p0.A, np.eye(d), mQ, p0.mz0, p0.Pz0)
    oracle = _dense(p, ys)
    x = [oracle.given(oracle.x(n), N)[0] for n in range(N + 1)]
    z = [np.vstack((a, b)) for a, b in zip(x, ys, strict=True)]
    A = estimate_dynamics_em(p, iter(sim), learn_back_action=learn[0], learn_obs_memory=learn[1], max_iter=1).A

    def gradient(A):
        return np.linalg.solve(mQ, sum((z[n + 1] - A @ z[n]) @ ys[n].T for n in range(N)))

    rows = np.r_[np.arange(dx) if learn[0] else [], np.arange(dx, d) if learn[1] else []].astype(int)
    fixed = np.setdiff1d(np.arange(d), rows)
    assert np.abs(gradient(p.A)[rows]).max() > 1e-2
    np.testing.assert_allclose(gradient(A)[rows], 0.0, atol=1e-6)
    np.testing.assert_array_equal(A[:, :dx], p.A[:, :dx])
    np.testing.assert_array_equal(A[fixed], p.A[fixed])


@pytest.mark.parametrize("units", [None, (1e5, 1e-5, 1e4, 1e-4)], ids=["units of the model", "mixed units"])
@pytest.mark.parametrize("N", [1, 2, 60])
def test_em_e_step_is_the_conditional_law(N, units):
    """Means, covariances and lag-one covariances, before and after the gain settles."""
    p = _random_pairwise(2, 2, seed=8)
    T = np.ones(4) if units is None else np.array(units)
    ys = [y for _, _, y in Linear_PKF(p, sKey=3).simulate_N_data(N)]
    oracle = _dense(p, ys)
    xs, Ps, Ms, ll = _e_step(
        np.hstack(ys).T * T[2:], p.A * T[:, None] / T, p.B @ p.mQ @ p.B.T * np.outer(T, T),
        p.mz0.ravel() * T, p.Pz0 * np.outer(T, T), 2,
    )
    back = np.outer(T[:2], T[:2])
    for n in range(N + 1):
        m, P = oracle.given(oracle.x(n), N)
        np.testing.assert_allclose(xs[n] / T[:2], m.ravel(), atol=1e-9)
        np.testing.assert_allclose(Ps[n] / back, P, atol=1e-9)
        if n < N:
            _, P = oracle.given(np.r_[oracle.x(n + 1), oracle.x(n)], N)
            np.testing.assert_allclose(Ms[n] / back, P[:2, 2:], atol=1e-9)
    assert ll + N * np.log(T[2:]).sum() == pytest.approx(oracle.loglik(), abs=1e-8)


def test_em_e_step_keeps_its_digits_when_a_noise_is_tiny():
    """``y`` almost fixes ``x``: the variance is that of a static regression, to rounding."""
    A, Q = np.array([[0.0, 0.3], [0.7, -0.2]]), np.diag([1.0, 1e-12])
    Y = np.random.default_rng(0).normal(size=(30, 1))
    _, Ps, _, _ = _e_step(Y, A, Q, np.zeros(2), np.eye(2), 1)
    np.testing.assert_allclose(Ps[1:-1, 0, 0], 1.0 / (1.0 + 0.49e12), rtol=1e-12)


@pytest.mark.parametrize("A, u", [
    ([[0.1, 1.0, 0.0, 0.0], [-0.2, -0.7, 0.0, 0.0], [-0.9, 0.3, 0.0, -0.3], [0.3, 0.7, 1.0, 0.5]], [0, 2, -1, 0]),
    ([[-0.2, -0.5, 0.0, 0.0], [0.0, -0.9, 0.0, 0.0], [-1.0, -0.6, -1.0, 1.0], [0.3, -0.6, -0.4, -0.3]], [-1, 2, 0, -1]),
    ([[-0.8, 0.6, 0.0, 0.0], [-1.0, 0.8, 0.0, 0.0], [0.9, -1.0, -0.3, 0.8], [1.0, 0.1, 0.1, 0.1]], [-2, 1, -1, 0]),
])
def test_em_rounding_does_not_grow_with_the_record(A, u):
    """Stable models on which the asymmetry of ``P`` used to grow, until the statistic was 0."""
    p = _linear_param(2, 2, np.array(A), np.outer(u, u) + 0.1 * np.eye(4), np.zeros((4, 1)), np.eye(4))
    data = Linear_PKF(p, sKey=1).simulate_N_data(200)
    expected = gaussian_loglik(_filter(Linear_PKF(p), data))
    for estimate in (estimate_noise_em, estimate_dynamics_em):
        assert estimate(p, data, max_iter=1).loglik[0] == pytest.approx(expected, abs=1e-6)
    assert back_action_lrt(p, data).stat > 0.1


def test_em_e_step_with_an_almost_singular_noise():
    A = np.array([[-0.2, -0.3, -0.8], [0.7, 0.8, 0.3], [0.1, 0.7, 0.5]])
    Q = 9.0 * np.ones((3, 3)) + 1e-6 * np.eye(3)
    Y = np.random.default_rng(1).normal(size=(60, 2)) @ np.linalg.cholesky(Q[1:, 1:]).T
    xs, Ps, _, _ = _e_step(Y, A, Q, np.zeros(3), np.eye(3), 1)
    rts = Linear_PKS(_linear_param(1, 2, A, Q, np.zeros((3, 1)), np.eye(3)))
    h = _smooth(rts, [(n, None, y[:, None]) for n, y in enumerate(Y)])
    sd = np.sqrt([r["PXXkp1_smooth"][0, 0] for r in h])
    assert (np.abs(xs[:, 0] - [r["Xkp1_smooth"][0, 0] for r in h]) < 1e-3 * sd).all()
    np.testing.assert_allclose(Ps[:, 0, 0], sd**2, rtol=1e-3)


def test_settled_looks_at_each_variable_in_its_units():
    P = np.diag([1e10, 1e-10])
    assert _settled(P, P)
    assert not _settled(P, np.diag([1e10, 1.1e-10]))
    assert not _settled(P, P * (1.0 + 1e-12))


def test_em_e_step_refuses_values_that_overflow():
    with pytest.raises(NumericalError, match="not finite"):
        _e_step(np.full((5, 1), 1e200), np.eye(2) * 0.5, np.eye(2), np.zeros(2), np.eye(2), 1)


@pytest.mark.parametrize("cls, kw", [
    (NonLinear_EPKS, {}), (NonLinear_UPKS, {"sigmaSet": "wan2000"}), (NonLinear_UKS, {"sigmaSet": "wan2000"}),
])
def test_a_smoother_is_reusable_after_a_failed_run(cls, kw):
    """The moments kept for the backward pass do not stay when the forward pass fails."""
    p = _nonlinear("model_x1_y1_Sinus_classic")
    sim = NonLinear_EPKF(p, sKey=3).simulate_N_data(6)
    smoother = cls(p, **kw)

    def broken():
        yield from sim[:3]
        raise RuntimeError("source lost")

    with pytest.raises(Exception, match=r"source lost|Unexpected runtime error"):
        smoother.process_N_data_smoother(None, broken())
    assert smoother._predictions is None
    again, new = _smooth(smoother, sim), _smooth(cls(p, **kw), sim)
    np.testing.assert_array_equal([r["Xkp1_smooth"] for r in again], [r["Xkp1_smooth"] for r in new])


@pytest.mark.parametrize("name", ["model_x1_y1_AQ_pairwise", "model_x2_y2_AQ_pairwise", "model_x3_y1_AQ_pairwise"])
def test_y_loglik_is_the_dense_likelihood(name):
    p, _, ys = _record(name)
    Q = p.B @ p.mQ @ p.B.T
    ll = _y_loglik(np.hstack(ys).T, p.A, Q, p.mz0, p.Pz0, p.dim_x)
    assert ll == pytest.approx(_dense(p, ys).loglik(), abs=1e-9)


def test_back_action_lrt_counts_every_coefficient_of_the_block():
    p, sim, _ = _record("model_x2_y2_AQ_pairwise", N=60)
    res = back_action_lrt(p, iter(sim), max_iter=20)
    assert res.dof == 4
    assert res.pvalue == pytest.approx(chi2.sf(res.stat, 4))


# ----------------------------------------------------------------------
# Metrics: hand values
# ----------------------------------------------------------------------


def _errors(errors, P, dx, dy, augmented=False, **kw):
    model = SimpleNamespace(dim_x=dx, dim_y=dy, param=SimpleNamespace(augmented=augmented))
    truth = [np.array(e, dtype=float).reshape(-1, 1) for e in errors]
    return compute_errors(model, truth, [np.zeros_like(t) for t in truth], [np.array(P, dtype=float)] * len(truth), **kw)


def test_metrics_hand_values():
    P = [[2.0, 1.0], [1.0, 2.0]]  # inverse: [[2, -1], [-1, 2]] / 3
    rep = _errors([(1, 0)], P, 2, 2, i_list=np.array([[1.0, 1.0]]), S_list=[np.array(P)])
    assert rep["nees_mean"] == pytest.approx(2 / 3)
    assert rep["nis_mean"] == pytest.approx(2 / 3)
    rep = _errors([(1,), (-2,)], [[1.0]], 1, 1)
    assert rep["mae_total"] == pytest.approx(1.5)
    assert rep["mse_total"] == pytest.approx(2.5)


def test_nis_is_a_mean_not_a_median():
    rep = _errors([(0,)] * 4, [[1.0]], 1, 1, i_list=np.array([[1.0], [1.0], [1.0], [3.0]]), S_list=[np.eye(1)] * 4)
    assert rep["nis_mean"] == pytest.approx(3.0)


def test_augmented_model_scores_the_first_dim_x_minus_dim_y_components():
    rep = _errors([(1, 2, 0, 0)] * 2, np.diag([1.0, 4.0, 0.0, 0.0]), 4, 2, augmented=True)
    assert rep["mse_total"] == pytest.approx(2.5)
    assert rep["nees_mean"] == pytest.approx(2.0)


def test_nis_leaves_out_the_placeholder_of_the_first_step():
    """The filters have no innovation at k = 0 and record i = 0, S = I: not a perfect prediction."""
    i, S = np.array([[0.0], [1.0], [3.0]]), [np.eye(1)] * 3
    assert _errors([(0,)] * 3, [[1.0]], 1, 1, i_list=i, S_list=S)["nis_mean"] == pytest.approx(5.0)
    # a real first innovation counts, even if it is 0
    rep = _errors([(0,)] * 3, [[1.0]], 1, 1, i_list=i, S_list=[2 * np.eye(1)] * 3)
    assert rep["nis_mean"] == pytest.approx(5 / 3)
    rep = _errors([(0,)], [[1.0]], 1, 1, i_list=i[:1], S_list=S[:1])
    assert np.isnan(rep["nis_mean"]) and rep["nis_steps_dropped"] == 0


def test_nis_of_the_exact_filter_is_dim_y():
    p = _linear("model_x2_y2_AQ_pairwise")
    nis = []
    for seed in range(200):
        f = Linear_PKF(p, sKey=seed)
        f.process_N_data(10)
        h = f.history
        nis.append(compute_errors(f, *([r[key] for r in h] for key in ("xkp1", "Xkp1_update", "PXXkp1_update")),
                                  np.array([r["ikp1"].ravel() for r in h]), [r["Skp1"] for r in h])["nis_mean"])
    # the placeholder gave 2 * 10 / 11 = 1.82, five standard errors away
    assert abs(np.mean(nis) - 2.0) < 3.5 * np.std(nis) / np.sqrt(len(nis))


# ----------------------------------------------------------------------
# PPF: one child per selected parent
# ----------------------------------------------------------------------


def _precise_model(R):
    A = np.array([[0.8, 0.1], [0.5, 0.3]])
    return _param(1, 1, A, np.eye(2), np.diag([0.5, R]), np.zeros((2, 1)), np.eye(2))


def test_ppf_keeps_distinct_particles_when_the_observation_is_precise():
    """The children were drawn, then resampled: the cloud fell to a few points and the error to
    12 to 29 times what the same number of particles gives."""
    p = _precise_model(1e-4)
    data = Linear_PKF(p, sKey=2).simulate_N_data(40)
    exact = Linear_PKF(p)
    exact.process_N_data(None, iter(data))
    xe = np.array([h["Xkp1_update"] for h in exact.history])
    errors = []
    for seed in range(10):
        f = NonLinear_PPF(p, n_particles=500, sKey=seed, store_particles=True)
        f.process_N_data(None, iter(data))
        assert all(len(np.unique(h["particles"])) == 500 for h in f.history)
        errors.append(np.array([h["Xkp1_update"] for h in f.history])[1:] - xe[1:])
    assert np.sqrt(np.mean(np.square(errors))) < 0.05      # posterior sd 0.7; it was 0.18


def test_particle_streams_differ_between_seeds():
    """These two seeds gave the same 32-bit particle seed, hence the same particles."""
    p = _precise_model(0.1)
    a, b = (NonLinear_PPF(p, sKey=s)._randParticles.rng.standard_normal(5) for s in (14375, 53572))
    assert not np.array_equal(a, b)
    again = NonLinear_PPF(p, sKey=14375)._randParticles.rng.standard_normal(5)
    np.testing.assert_array_equal(a, again)
