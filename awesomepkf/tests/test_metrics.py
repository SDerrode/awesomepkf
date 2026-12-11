"""Values of the error metrics (MSE / NEES / NIS) on cases with a known answer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from awesomepkf.utils.metrics import compute_errors


def _model(dim_x: int, dim_y: int, augmented: bool = False):
    return SimpleNamespace(dim_x=dim_x, dim_y=dim_y, param=SimpleNamespace(augmented=augmented))


def test_nees_of_consistent_errors_is_the_dimension() -> None:
    rng = np.random.default_rng(0)
    N, d = 20_000, 2
    x_true = [rng.standard_normal((d, 1)) for _ in range(N)]
    x_hat = [np.zeros((d, 1))] * N
    rep = compute_errors(_model(d, 1), x_true, x_hat, [np.eye(d)] * N)
    assert abs(rep["mse_total"] - 1.0) < 0.03
    assert abs(rep["nees_mean"] - d) < 0.05
    assert rep["nees_steps_dropped"] == 0


def test_augmented_state_is_scored_on_x_only() -> None:
    """[x; y] with y exact: the y part used to halve MSE (x1_y1 augmented, dim_x=2)."""
    N = 100
    x_true = [np.array([[1.0], [5.0]])] * N
    x_hat = [np.array([[0.0], [5.0]])] * N
    P = np.diag([1.0, 0.0])          # singular y block, as in augmented filters
    rep = compute_errors(_model(2, 1, augmented=True), x_true, x_hat, [P] * N)
    assert rep["mse_total"] == 1.0   # was 0.5
    assert rep["nees_mean"] == 1.0
    assert rep["list_mses_X_and_Y"] == [1.0, 0.0]


def test_collapsed_covariance_gives_infinite_nees_and_nan_is_counted() -> None:
    """P = 0 (particle collapse) used to add 0 to NEES via a pseudo-inverse."""
    N = 10
    x_true = [np.ones((1, 1))] * N
    x_hat = [np.zeros((1, 1))] * N
    P = [np.eye(1)] * 8 + [np.zeros((1, 1))] * 2
    assert compute_errors(_model(1, 1), x_true, x_hat, P)["nees_mean"] == np.inf

    P = [np.eye(1)] * 8 + [np.full((1, 1), np.nan)] * 2
    rep = compute_errors(_model(1, 1), x_true, x_hat, P)
    assert rep["nees_mean"] == 1.0
    assert rep["nees_steps_dropped"] == 2


def test_inputs_of_different_lengths_are_rejected() -> None:
    """One extra P used to pair every step with the wrong covariance, silently."""
    import pytest

    x = [np.ones((1, 1))] * 5
    with pytest.raises(ValueError, match="one entry per step"):
        compute_errors(_model(1, 1), x, x, [np.eye(1)] * 6)
    with pytest.raises(ValueError, match="one entry per step"):
        compute_errors(_model(1, 1), x[:1], x, [np.eye(1)] * 5)


def test_one_dimensional_errors_are_accepted():
    """Scalar innovations come as shape (N,): the vectorised NEES/NIS of 2c37a2b crashed on them."""
    from awesomepkf.utils.metrics import _compute_quadratic_form

    e = np.array([1.0, 2.0, -3.0])
    P = [np.array([[2.0]])] * 3
    np.testing.assert_allclose(_compute_quadratic_form(e, P), e**2 / 2.0)
    # A DataFrame column of (1, 1) vectors arrives as an object array.
    col = np.empty(3, dtype=object)
    col[:] = [np.array([[v]]) for v in e]
    np.testing.assert_allclose(_compute_quadratic_form(col, P), e**2 / 2.0)
