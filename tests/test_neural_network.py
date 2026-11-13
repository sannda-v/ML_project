"""Correctness check: from-scratch NN vs. sklearn's MLPRegressor reference."""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.neural_network import FeedForwardNNScratch
from src.metrics import rmse


def test_learns_linear_function():
    """A single ReLU hidden layer should easily fit a noiseless linear
    target — a basic sanity check that backprop is wired correctly."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(500, 2))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 1

    model = FeedForwardNNScratch(n_inputs=2, n_hidden=8, lr=0.01, n_epochs=300)
    model.fit(X, y)
    preds = model.predict(X)

    assert rmse(y, preds) < 0.5, "NN failed to fit a simple linear target"


def test_matches_sklearn_reference_roughly():
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1)
    X = rng.uniform(0, 10, size=(400, 3))
    y = X[:, 0] * 2 + np.sin(X[:, 1]) * 3 + rng.normal(0, 0.1, size=400)

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    split = 320
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split], y[split:]

    scratch = FeedForwardNNScratch(n_inputs=3, n_hidden=16, lr=0.01, n_epochs=500)
    scratch.fit(X_train, y_train)

    reference = MLPRegressor(hidden_layer_sizes=(16,), max_iter=500, random_state=0)
    reference.fit(X_train, y_train)

    rmse_scratch = rmse(y_test, scratch.predict(X_test))
    rmse_reference = rmse(y_test, reference.predict(X_test))

    print(f"scratch RMSE={rmse_scratch:.4f}  sklearn RMSE={rmse_reference:.4f}")
    assert rmse_scratch < rmse_reference * 2.0, "scratch NN far worse than reference"


if __name__ == "__main__":
    test_learns_linear_function()
    test_matches_sklearn_reference_roughly()
    print("All tests passed.")
