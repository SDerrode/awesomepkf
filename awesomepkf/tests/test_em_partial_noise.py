"""Tests for the partial EM noise estimator (awesomepkf.learning.em_partial_noise).

With ``A`` fixed, the *full* joint ``Q`` is **not** identified from ``Y``: the
likelihood is flat along some directions (see the module docstring). So we test
two regimes separately:

* ``block_diagonal=True`` — the sub-model ``Q_xy = 0``, identified for the
  dimensions tested here (not for all: see the module docstring):
  ``Q_xx`` and ``Q_yy`` recover cleanly at modest ``N`` → tight recovery test.
* full joint ``Q`` — correctness is asserted via the **likelihood** (monotone
  increase, and the EM reaches a ``Q`` at least as likely as the truth), *not*
  tight recovery (which is impossible).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from awesomepkf.classes.linear_pkf import Linear_PKF
from awesomepkf.classes.linear_pks import Linear_PKS
from awesomepkf.classes.param_linear import ParamLinear
from awesomepkf.learning.em_partial_dynamics import estimate_dynamics_em
from awesomepkf.learning.em_partial_noise import (
    EMNoiseResult,
    estimate_noise_em,
)
from awesomepkf.models.linear import ModelFactoryLinear
from awesomepkf.tests._loglik import gaussian_loglik
from awesomepkf.utils.exceptions import ParamError

SEED = 7


def _make_param(Q: np.ndarray) -> ParamLinear:
    """ParamLinear for model_x1_y1_AQ_pairwise with a known mQ=Q and B=I."""
    params = ModelFactoryLinear.create("model_x1_y1_AQ_pairwise").get_params().copy()
    dim_x, dim_y = params.pop("dim_x"), params.pop("dim_y")
    params["B"] = np.eye(dim_x + dim_y)
    params["mQ"] = np.asarray(Q, dtype=float)
    return ParamLinear(0, dim_x, dim_y, **params)


def _is_monotone(ll: list[float]) -> bool:
    return all(b >= a - 1e-6 for a, b in itertools.pairwise(ll))


def test_block_diagonal_recovers_known_Q() -> None:
    """Well-identified regime: block-diagonal truth, block-diagonal estimate."""
    Q_true = np.array([[0.10, 0.0], [0.0, 0.07]])
    param = _make_param(Q_true)
    sim = Linear_PKF(param, sKey=SEED).simulate_N_data(1500)

    res = estimate_noise_em(
        param, sim, Q_init=np.eye(2), block_diagonal=True, max_iter=60, tol=5e-5
    )

    assert isinstance(res, EMNoiseResult)
    assert _is_monotone(res.loglik), res.loglik
    # cross-block held exactly at zero by the constraint
    assert res.Q[0, 1] == 0.0 and res.Q[1, 0] == 0.0
    # diagonal blocks recovered, and clearly moved off the identity start
    assert np.allclose(res.Q, Q_true, atol=0.03), f"got\n{res.Q}\nwant\n{Q_true}"
    assert not np.allclose(res.Q, np.eye(2), atol=0.03)
    # symmetric PSD
    assert np.allclose(res.Q, res.Q.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(res.Q) > -1e-10)


def test_full_joint_maximizes_likelihood() -> None:
    """Full joint Q is weakly identified: assert the EM maximizes the observed
    log-likelihood (monotone, and reaches a Q at least as likely as the truth),
    not tight recovery."""
    Q_true = np.array([[0.10, 0.03], [0.03, 0.07]])
    param = _make_param(Q_true)
    sim = Linear_PKF(param, sKey=SEED).simulate_N_data(800)

    # observed-data log-likelihood at the TRUE Q (single smoother pass)
    ks = Linear_PKS(param, method="VAR")
    ks.process_N_data_smoother(N=None, data_generator=iter(sim))
    ll_true = gaussian_loglik(ks.history)

    res = estimate_noise_em(param, sim, Q_init=np.eye(2), max_iter=55, tol=1e-6)

    assert _is_monotone(res.loglik), res.loglik
    # EM reaches a Q at least as likely as the ground truth
    assert res.loglik[-1] >= ll_true - 1e-6, (res.loglik[-1], ll_true)
    # the cross-block is free here (not forced to zero) -> generally nonzero
    assert abs(res.Q[0, 1]) > 1e-9
    assert np.all(np.linalg.eigvalsh(res.Q) > -1e-10)


def test_rejects_short_data() -> None:
    param = _make_param(np.eye(2) * 0.1)
    with pytest.raises(ParamError):
        estimate_noise_em(param, [(0, None, np.zeros((1, 1)))])


@pytest.mark.parametrize("estimate", [estimate_noise_em, estimate_dynamics_em])
@pytest.mark.parametrize(
    "bad, message",
    [(np.array([[np.nan]]), "missing"), (np.array([[np.inf]]), "infinite"), (np.zeros((2, 1)), "dim_y")],
    ids=["nan", "inf", "shape"],
)
def test_rejects_bad_observations(estimate, bad, message) -> None:
    data = [(0, None, np.zeros((1, 1))), (1, None, bad), (2, None, np.zeros((1, 1)))]
    with pytest.raises(ParamError, match=message):
        estimate(_make_param(np.eye(2) * 0.1), data)


def test_rejects_bad_Q_init() -> None:
    param = _make_param(np.eye(2) * 0.1)
    sim = Linear_PKF(param, sKey=SEED).simulate_N_data(50)
    with pytest.raises(ParamError):
        estimate_noise_em(param, sim, Q_init=np.eye(3))  # wrong shape


def test_default_init_is_the_effective_noise():
    """Q_init defaulted to mQ, which is not the process covariance when B != I."""
    from awesomepkf.classes.linear_pkf import Linear_PKF
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.learning import estimate_noise_em
    from awesomepkf.models.linear import ModelFactoryLinear

    p = ParamLinear.from_model(ModelFactoryLinear.create("model_x1_y1_AQ_classic"))
    sim = Linear_PKF(p, sKey=3).simulate_N_data(300)
    Q_true = p.B @ p.mQ @ p.B.T
    default = estimate_noise_em(p, sim, max_iter=1)
    explicit = estimate_noise_em(p, sim, Q_init=Q_true, max_iter=1)
    assert default.loglik[0] == pytest.approx(explicit.loglik[0], rel=1e-12)
    np.testing.assert_allclose(default.Q, explicit.Q, rtol=1e-12)


@pytest.mark.parametrize(("dx", "dy", "block_diagonal", "expected"), [
    (1, 1, False, (2, 3)), (2, 1, False, (3, 6)), (2, 2, False, (7, 10)),
    (1, 1, True, (2, 2)), (2, 2, True, (6, 6)), (2, 1, True, (3, 4)), (3, 1, True, (4, 7)),
])
def test_number_of_noise_parameters_that_y_fixes(dx, dy, block_diagonal, expected):
    """Full Q: dx*dy + dy(dy+1)/2 whatever A. The rank does not depend on the units."""
    from awesomepkf.learning.em_partial_noise import _identifiable_noise_rank

    rng = np.random.default_rng(3)
    A = rng.normal(size=(dx + dy, dx + dy))
    A *= 0.8 / np.abs(np.linalg.eigvals(A)).max()
    Q = np.eye(dx + dy)
    assert _identifiable_noise_rank(A, Q, dx, block_diagonal) == expected
    u = 10.0 ** np.arange(0, 3 * (dx + dy), 3)
    assert _identifiable_noise_rank(A * u[:, None] / u, Q * np.outer(u, u), dx, block_diagonal) == expected


def test_warns_when_the_noise_is_not_identified(caplog):
    param = _make_param(np.diag([0.1, 0.2]))
    data = Linear_PKF(param, sKey=0).simulate_N_data(50)
    estimate_noise_em(param, data, block_diagonal=True, max_iter=1)
    assert not caplog.records
    estimate_noise_em(param, data, max_iter=1)
    assert "2 of the 3 free parameters" in caplog.text


def test_noise_rank_on_the_unit_circle_and_with_a_small_state_noise():
    """Undamped oscillators (radius 1 up to rounding) stopped on a LinAlgError; a random walk was not checked; a
    state noise much smaller than the observation noise gave a rank that is too low."""
    from awesomepkf.learning.em_partial_noise import _identifiable_noise_rank

    for w in np.linspace(0.01, 3.1, 300):
        A = np.zeros((4, 4))
        A[:2, :2] = A[2:, :2] = [[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]
        assert _identifiable_noise_rank(A, np.eye(4), 2, True) == (6, 6)
    walk = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert _identifiable_noise_rank(walk, np.eye(2), 1, False) == (2, 3)
    assert _identifiable_noise_rank(walk, np.eye(2), 1, True) == (2, 2)
    rng = np.random.default_rng(0)
    for _ in range(20):
        A = rng.normal(size=(4, 4))
        A *= 0.8 / np.abs(np.linalg.eigvals(A)).max()
        assert _identifiable_noise_rank(A, np.diag([1e-6, 1e-6, 1.0, 1.0]), 2, True) == (6, 6)
