"""NNModel (TSP section 5): Jacobian, shapes, batch evaluation and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from awesomepkf.utils.nn_model import NNModel


@pytest.fixture(scope="module")
def train_csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    T = 200
    x = np.zeros(T)
    y = np.zeros(T)
    for k in range(1, T):
        x[k] = 0.8 * x[k - 1] + 0.5 * np.tanh(y[k - 1]) + 0.1 * rng.standard_normal()
        y[k] = np.sin(x[k - 1]) + 0.1 * rng.standard_normal()
    csv = tmp_path_factory.mktemp("nn") / "train.csv"
    np.savetxt(csv, np.column_stack([x, y]), delimiter=",", header="X0,Y0", comments="")
    return csv


def _train(csv) -> NNModel:
    return NNModel(csv_path=csv, dim_x=1, dim_y=1, hidden_sizes=(16,), epochs=20, verbose=0, seed=3)


@pytest.fixture(scope="module")
def model(train_csv) -> NNModel:
    return _train(train_csv)


def test_jacobian_matches_finite_differences(model: NNModel) -> None:
    z = np.array([[0.3], [-0.2]])
    zero = np.zeros((2, 1))
    An, Bn = model.jacobiens_g(z, zero, 1.0)
    h = 1e-4
    fd = np.hstack([
        (model.g(z + h * e, zero, 1.0) - model.g(z - h * e, zero, 1.0)) / (2 * h)
        for e in np.eye(2)[:, :, None]
    ])
    # The network runs in float32: a central difference is good to about 1e-3.
    np.testing.assert_allclose(An, fd, rtol=1e-2, atol=1e-3)
    np.testing.assert_array_equal(Bn, np.eye(2))


def test_batch_evaluation_matches_one_by_one(model: NNModel) -> None:
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((5, 2, 1))
    noise = rng.standard_normal((5, 2, 1))
    batch = model.g(Z, noise, 1.0)
    assert batch.shape == (5, 2, 1)
    for i in range(5):
        np.testing.assert_allclose(batch[i], model.g(Z[i], noise[i], 1.0), rtol=1e-6, atol=1e-7)
    An, _ = model.jacobiens_g(Z, noise, 1.0)
    assert An.shape == (5, 2, 2)


def test_same_seed_gives_the_same_network(model: NNModel, train_csv) -> None:
    again = _train(train_csv)
    z, zero = np.array([[0.3], [-0.2]]), np.zeros((2, 1))
    np.testing.assert_array_equal(model.g(z, zero, 1.0), again.g(z, zero, 1.0))


def test_training_columns_are_picked_by_name(train_csv, model: NNModel) -> None:
    """Y written before X trained a model with x and y exchanged."""
    data = np.loadtxt(train_csv, delimiter=",", skiprows=1)
    csv = train_csv.with_name("swapped.csv")
    np.savetxt(csv, np.column_stack([np.arange(len(data)), data[:, ::-1]]), delimiter=",",
               header="t,Y0,X0", comments="")
    np.testing.assert_array_equal(NNModel._load_csv(csv), data)
    np.testing.assert_array_equal(_train(csv).mQ, model.mQ)
