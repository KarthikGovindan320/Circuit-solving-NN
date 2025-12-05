import numpy as np
import pytest
import torch

import aiCircuitSolver as cs


def series_divider(R01, R02, R12, Vs):
    total = R01 + R12 + R02
    return Vs * (R12 + R02) / total, Vs * R02 / total


@pytest.mark.parametrize(
    "R, Vs", [((100.0, 100.0, 100.0), 9.0), ((10.0, 1000.0, 250.0), 5.0), ((470.0, 33.0, 82.0), 1.5)]
)
def test_nodal_solution_matches_the_series_voltage_divider(R, Vs):
    v1, v2 = cs.solve_circuit(R, Vs)
    e1, e2 = series_divider(R[0], R[1], R[2], Vs)
    assert v1 == pytest.approx(e1)
    assert v2 == pytest.approx(e2)


def test_node_voltages_decrease_along_the_chain():
    v1, v2 = cs.solve_circuit((200.0, 300.0, 400.0), 10.0)
    assert 10.0 > v1 > v2 > 0.0


def test_dataset_shapes_and_ranges():
    X, Y = cs.generate_dataset(50, np.random.default_rng(1))
    assert X.shape == (50, 4) and Y.shape == (50, 2)
    assert X[:, :3].min() >= cs.R_MIN and X[:, :3].max() <= cs.R_MAX
    assert X[:, 3].min() >= cs.VS_MIN and X[:, 3].max() <= cs.VS_MAX
    assert np.all(Y[:, 0] < X[:, 3]) and np.all(Y[:, 1] < Y[:, 0])


def test_dataset_is_reproducible_for_a_seed():
    a = cs.generate_dataset(10, np.random.default_rng(3))
    b = cs.generate_dataset(10, np.random.default_rng(3))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_network_maps_four_inputs_to_two_voltages():
    assert cs.CircuitNet()(torch.zeros(7, 4)).shape == (7, 2)


def test_error_metrics_on_a_known_case():
    y_true = np.array([[2.0, 1.0], [4.0, 2.0]])
    y_pred = np.array([[2.5, 1.0], [4.0, 1.5]])
    m = cs.error_metrics(y_true, y_pred)
    assert m["mae_v1"] == pytest.approx(0.25)
    assert m["mae_v2"] == pytest.approx(0.25)
    assert m["max_abs_error"] == pytest.approx(0.5)


def test_short_training_beats_predicting_the_mean():
    torch.manual_seed(0)
    X, Y = cs.generate_dataset(1200, np.random.default_rng(0))
    result = cs.train_model(X[:900], Y[:900], X[900:1050], Y[900:1050], epochs=300, log_every=0)
    pred = cs.predict(result, X[1050:])
    model_mse = np.mean((pred - Y[1050:]) ** 2)
    baseline_mse = np.mean((Y[:900].mean(axis=0) - Y[1050:]) ** 2)
    assert model_mse < 0.2 * baseline_mse
