"""Tests for the partial-EM dynamics estimator (:mod:`awesomepkf.learning.em_partial_dynamics`).

Learns the couple-defining blocks ``A_xy`` (back-action) and ``A_yy`` (observation
memory) with ``A_xx``, ``A_yx``, ``Q`` fixed, and tests for back-action by a
likelihood-ratio test.

Data are generated through :class:`LinearAmQ` so the simulator's transition
callables are consistent with the ``A`` *matrix*: overwriting the ``A`` attribute of
a factory model would leave the forward callables (used by the simulator and the
forward filter) on the model's default transition, silently generating data from the
wrong ``A``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import minimize

from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.learning.em_partial_dynamics import (
    BackActionLRT,
    EMDynamicsResult,
    _y_loglik,
    back_action_lrt,
    estimate_dynamics_em,
)
from awesomepkf.learning.em_partial_noise import _gaussian_loglik
from awesomepkf.models.linear._amq import LinearAmQ
from awesomepkf.utils.exceptions import ParamError

SEED = 7
Q_TRUE = np.array([[0.10, 0.05], [0.05, 0.10]])
CLASSICAL_INIT = [[0.6, 0.0], [0.3, 0.0]]           # A_xy = A_yy = 0
TRUE_COUPLE = [[0.6, 0.4], [0.3, 0.4]]              # A_xy = A_yy = 0.4
TRUE_NO_BACKACTION = [[0.6, 0.0], [0.3, 0.4]]       # A_xy = 0, A_yy = 0.4


def _lin_param(A, Q=Q_TRUE, dim_x=1, dim_y=1) -> ParamLinear:
    dz = dim_x + dim_y
    model = LinearAmQ(
        dim_x, dim_y, A=np.asarray(A, float),
        mQ=0.5 * (Q + Q.T) + 1e-9 * np.eye(dz),
        mz0=np.zeros((dz, 1)), Pz0=np.eye(dz), pairwiseModel=True,
    )
    kw = model.get_params().copy()
    kw.pop("dim_x")
    kw.pop("dim_y")
    return ParamLinear(0, dim_x, dim_y, **kw)


def _is_monotone(ll: list[float]) -> bool:
    return all(b >= a - 1e-6 for a, b in itertools.pairwise(ll))


def test_recovers_couple_coefficients() -> None:
    """From the classical init (0, 0), EM recovers A_xy and A_yy near the truth."""
    sim = Linear_PKF(_lin_param(TRUE_COUPLE), sKey=SEED).simulate_N_data(1500)
    res = estimate_dynamics_em(_lin_param(CLASSICAL_INIT), sim, max_iter=200, tol=1e-4)

    assert isinstance(res, EMDynamicsResult)
    assert _is_monotone(res.loglik), res.loglik
    assert res.converged
    assert abs(res.A_xy.item() - 0.4) < 0.08, res.A_xy
    assert abs(res.A_yy.item() - 0.4) < 0.06, res.A_yy
    # clearly moved off the classical initialisation
    assert abs(res.A_xy.item()) > 0.2 and abs(res.A_yy.item()) > 0.2
    # the fixed blocks are untouched
    assert np.allclose(res.A[:1, :1], [[0.6]])
    assert np.allclose(res.A[1:, :1], [[0.3]])


def test_restricted_fit_holds_back_action_at_zero() -> None:
    """learn_back_action=False keeps A_xy at its initial 0 while learning A_yy."""
    sim = Linear_PKF(_lin_param(TRUE_COUPLE), sKey=SEED).simulate_N_data(1200)
    res = estimate_dynamics_em(
        _lin_param(CLASSICAL_INIT), sim,
        learn_back_action=False, learn_obs_memory=True, max_iter=200, tol=1e-4,
    )
    assert res.A_xy.item() == 0.0
    assert abs(res.A_yy.item()) > 0.2


def test_lrt_detects_back_action() -> None:
    """LRT rejects H0 when back-action is present, and yields a much smaller
    statistic when it is absent (dof = dim_x * dim_y = 1)."""
    sim_ba = Linear_PKF(_lin_param(TRUE_COUPLE), sKey=SEED).simulate_N_data(1500)
    sim_no = Linear_PKF(_lin_param(TRUE_NO_BACKACTION), sKey=SEED).simulate_N_data(1500)

    lrt_ba = back_action_lrt(_lin_param(CLASSICAL_INIT), sim_ba, max_iter=200, tol=1e-4)
    lrt_no = back_action_lrt(_lin_param(CLASSICAL_INIT), sim_no, max_iter=200, tol=1e-4)

    assert isinstance(lrt_ba, BackActionLRT)
    assert lrt_ba.dof == 1
    assert lrt_ba.stat >= 0.0 and lrt_no.stat >= 0.0
    # back-action present -> reject H0 decisively
    assert lrt_ba.pvalue < 0.01, lrt_ba
    # and much more significant than the no-back-action record
    assert lrt_ba.stat > lrt_no.stat
    assert lrt_no.pvalue > lrt_ba.pvalue


def test_rejects_short_data() -> None:
    with pytest.raises(ParamError):
        estimate_dynamics_em(_lin_param(CLASSICAL_INIT), [(0, None, np.zeros((1, 1)))])


# ---------------------------------------------------------------------------
# Restricted M-step and LRT against direct maximisation of the y-likelihood
# ---------------------------------------------------------------------------

def _ref_y_loglik(Y, A, Q, p, q) -> float:
    """Independent pairwise Kalman filter: log-likelihood of y_{1:N} given y_0,
    z_0 ~ N(0, I) (the library's convention: the y_0 prior term is left out)."""
    m, P, ll = np.zeros(p + q), np.eye(p + q), 0.0
    for n, y in enumerate(Y):
        if n > 0:
            m, P = A @ m, A @ P @ A.T + Q
            S = P[p:, p:]
            r = y - m[p:]
            ll -= 0.5 * (q * np.log(2 * np.pi) + np.linalg.slogdet(S)[1]
                         + r @ np.linalg.solve(S, r))
        K = P[:, p:] @ np.linalg.inv(P[p:, p:])
        m, P = m + K @ (y - m[p:]), P - K @ P[p:, :]
        m[p:], P[p:, :], P[:, p:] = y, 0.0, 0.0
    return ll


def _ref_max(Y, A, Q, p, q, rows, starts):
    """Maximise _ref_y_loglik by BFGS over A[rows, p:] from each start."""
    shape = A[rows, p:].shape

    def neg(t):
        At = A.copy()
        At[rows, p:] = t.reshape(shape)
        with np.errstate(all="ignore"):
            ll = _ref_y_loglik(Y, At, Q, p, q)
        return -ll if np.isfinite(ll) else 1e300

    res = [minimize(neg, np.ravel(s), method="BFGS", options={"gtol": 1e-8}) for s in starts]
    best = min(res, key=lambda r: r.fun)
    return best.x, -best.fun


def _records_to_Y(records, dim_y):
    return np.array([np.asarray(r[2], float).reshape(dim_y) for r in records])


def test_y_loglik_matches_filter_history() -> None:
    """The fast likelihood used by the LRT equals the library filter's."""
    param = _lin_param(TRUE_COUPLE)
    sim = list(Linear_PKF(param, sKey=SEED).simulate_N_data(200))
    smoother = Linear_PKS(param, method="VAR")
    smoother.process_N_data_smoother(N=None, data_generator=iter(sim))
    ll_lib = _gaussian_loglik(smoother.history)
    ll_fast = _y_loglik(_records_to_Y(sim, 1), param.A, param.mQ, param.mz0, param.Pz0, 1)
    assert abs(ll_fast - ll_lib) < 1e-8
    assert abs(_ref_y_loglik(_records_to_Y(sim, 1), param.A, param.mQ, 1, 1) - ll_lib) < 1e-8


@pytest.mark.parametrize("seed", [0, 3])
def test_restricted_em_fixed_point_is_restricted_mle(seed) -> None:
    """A_xy held at 0 with Q_xy != 0: the EM fixed point for A_yy is the MLE of
    the restricted model (the OLS M-step is not, since the noise is correlated)."""
    sim = list(Linear_PKF(_lin_param(TRUE_NO_BACKACTION), sKey=seed).simulate_N_data(500))
    init = _lin_param(CLASSICAL_INIT)
    res = estimate_dynamics_em(init, sim, learn_back_action=False, max_iter=300, tol=1e-13)
    Y = _records_to_Y(sim, 1)
    Qe = np.asarray(init.mQ, float)
    A_ref = np.asarray(init.A, float)
    theta, ll_ref = _ref_max(Y, A_ref, Qe, 1, 1, slice(1, None), [[0.0]])
    A_em = A_ref.copy()
    A_em[1, 1] = res.A_yy.item()
    assert res.A_xy.item() == 0.0
    assert abs(res.A_yy.item() - theta.item()) < 1e-4, (res.A_yy, theta)
    assert 2.0 * (ll_ref - _ref_y_loglik(Y, A_em, Qe, 1, 1)) < 1e-6


A_X2Y1 = np.array([[0.50, 0.10, 0.00],
                   [0.00, 0.40, 0.00],
                   [0.30, 0.20, 0.40]])
Q_X2Y1 = np.array([[0.10, 0.02, 0.01],
                   [0.02, 0.10, 0.01],
                   [0.01, 0.01, 0.10]])


@pytest.mark.parametrize("seed", [0, 3])
def test_lrt_matches_direct_maximisation(seed) -> None:
    """On a p=2, q=1 null model with a weakly observable A_xy, the LRT equals the
    statistic of the directly maximised likelihoods (EM alone stops short)."""
    param = _lin_param(A_X2Y1, Q=Q_X2Y1, dim_x=2, dim_y=1)
    sim = list(Linear_PKF(param, sKey=seed).simulate_N_data(400))
    Y = _records_to_Y(sim, 1)
    A0, Qe = np.asarray(param.A, float), np.asarray(param.mQ, float)
    ayy0, ll0 = _ref_max(Y, A0, Qe, 2, 1, slice(2, None), [A0[2:, 2:]])
    _, ll1 = _ref_max(Y, A0, Qe, 2, 1, slice(None), [np.r_[0.0, 0.0, ayy0]])
    ref = 2.0 * (ll1 - ll0)

    lrt = back_action_lrt(param, sim)
    assert lrt.dof == 2
    assert abs(lrt.loglik_restricted - ll0) < 1e-6
    assert lrt.stat == pytest.approx(ref, abs=1e-5, rel=1e-5)


def test_lrt_ignores_the_back_action_carried_by_param() -> None:
    """Passing the true model (A_xy != 0) used to fix the restricted fit at that A_xy: Λ ≈ 0."""
    sim = Linear_PKF(_lin_param(TRUE_COUPLE), sKey=SEED).simulate_N_data(800)
    a = back_action_lrt(_lin_param(CLASSICAL_INIT), sim, max_iter=50, tol=1e-4)
    b = back_action_lrt(_lin_param(TRUE_COUPLE), sim, max_iter=50, tol=1e-4)
    assert a.pvalue < 1e-6
    assert b.stat == pytest.approx(a.stat, rel=1e-3)


def test_em_uses_the_effective_noise_when_B_is_not_identity() -> None:
    """With B != I the EM used mQ instead of B mQ B^T: wrong noise, spurious couple blocks."""
    from awesomepkf.models.linear import ModelFactoryLinear

    p = ParamLinear.from_model(ModelFactoryLinear.create("model_x1_y1_AQ_classic"))
    sim = Linear_PKF(p, sKey=3).simulate_N_data(3000)
    res = estimate_dynamics_em(p, sim, max_iter=60)
    # the classic model has no couple blocks: A_xy = A_yy = 0
    assert np.abs(res.A[:, 1]).max() < 0.06


# ---------------------------------------------------------------------------
# An EM iterate, or the estimate, may be unstable
# ---------------------------------------------------------------------------
A_NEAR_UNIT = np.array([[0.9, 0.2], [0.1, 0.7]])     # spectral radius 0.973
Q_NEAR_UNIT = np.array([[0.10, 0.03], [0.03, 0.10]])


def test_em_goes_through_unstable_iterates() -> None:
    """Short records of a model near the unit circle used to stop the EM with 'A is not stable'."""
    start = _lin_param([[0.9, 0.0], [0.1, 0.0]], Q=Q_NEAR_UNIT)
    unstable = 0
    for seed in range(12):
        sim = Linear_PKF(_lin_param(A_NEAR_UNIT, Q=Q_NEAR_UNIT), sKey=seed).simulate_N_data(100)
        iterates = [estimate_dynamics_em(start, sim, max_iter=n, tol=0.0) for n in (1, 2, 5, 40)]
        unstable += any(np.abs(np.linalg.eigvals(r.A)).max() >= 1.0 for r in iterates)
        assert _is_monotone(iterates[-1].loglik)
    assert unstable > 0                              # the case is really exercised


def test_lrt_when_removing_the_back_action_makes_A_unstable() -> None:
    """A is stable, but A with A_xy = 0 (the H0 start) is not."""
    A = np.array([[1.05, -0.3], [0.4, 0.3]])
    assert np.abs(np.linalg.eigvals(A)).max() < 1.0
    sim = Linear_PKF(_lin_param(A), sKey=SEED).simulate_N_data(200)
    res = back_action_lrt(_lin_param(A), sim)
    assert res.pvalue < 1e-3
    np.testing.assert_allclose(res.A_xy, [[-0.3]], atol=0.15)


# ---------------------------------------------------------------------------
# Degrees of freedom: a direction of X that never reaches Y
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("A_yx", "A_xx", "message"),
    [
        ([0.3, 0.0], [[0.5, 0.0], [0.0, 0.4]], "only 1 of the 2 directions"),
        ([0.0, 0.0], [[0.5, 0.0], [0.0, 0.4]], "the test cannot be done"),
        ([0.3, 0.0], [[0.5, 0.2], [0.0, 0.4]], None),     # x2 reaches y through x1
    ],
)
@pytest.mark.parametrize("unit", [1.0, 1e-6])
def test_lrt_warns_when_part_of_x_never_reaches_y(caplog, A_yx, A_xx, message, unit) -> None:
    A = np.zeros((3, 3))
    A[:2, :2], A[2, :2], A[2, 2] = A_xx, A_yx, 0.4
    D = np.diag([1.0, unit, 1.0])                         # the rank does not depend on units
    A, Q = D @ A @ np.linalg.inv(D), 0.1 * D @ D
    model = LinearAmQ(2, 1, A=A, mQ=Q, mz0=np.zeros((3, 1)), Pz0=D @ D, pairwiseModel=True)
    param = ParamLinear.from_model(model)
    sim = Linear_PKF(param, sKey=SEED).simulate_N_data(60)
    with caplog.at_level("WARNING", logger="awesomepkf.learning.em_partial_dynamics"):
        res = back_action_lrt(param, sim, max_iter=3, polish=False)
    assert res.dof == 2                                   # unchanged on purpose
    if message is None:
        assert not caplog.records
    else:
        assert message in caplog.text
