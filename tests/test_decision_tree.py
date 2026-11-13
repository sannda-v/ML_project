"""Correctness check: from-scratch tree vs. sklearn reference.

This is exactly the kind of "how did you assess correctness" evidence
the report should cite (Section: Details on implementations).
"""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.decision_tree import DecisionTreeRegressorScratch
from src.metrics import rmse


def test_fits_simple_step_function():
    """A tree should perfectly separate an obvious threshold pattern."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 1))
    y = np.where(X[:, 0] > 0, 10.0, -10.0)

    model = DecisionTreeRegressorScratch(max_depth=3)
    model.fit(X, y)
    preds = model.predict(X)

    assert rmse(y, preds) < 1e-6, "tree failed to learn a trivial split"


def test_matches_sklearn_reference_roughly():
    """From-scratch and sklearn trees should land in the same ballpark
    on a small regression problem (not identical, since split-tie
    handling can differ, but RMSE should be close)."""
    from sklearn.tree import DecisionTreeRegressor as SklearnTree

    rng = np.random.default_rng(1)
    X = rng.uniform(0, 10, size=(300, 3))
    y = X[:, 0] * 2 + np.sin(X[:, 1]) * 3 + rng.normal(0, 0.1, size=300)

    split = 250
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scratch = DecisionTreeRegressorScratch(max_depth=5).fit(X_train, y_train)
    reference = SklearnTree(max_depth=5, random_state=0).fit(X_train, y_train)

    rmse_scratch = rmse(y_test, scratch.predict(X_test))
    rmse_reference = rmse(y_test, reference.predict(X_test))

    print(f"scratch RMSE={rmse_scratch:.4f}  sklearn RMSE={rmse_reference:.4f}")
    assert rmse_scratch < rmse_reference * 2.0, "scratch tree far worse than reference"


if __name__ == "__main__":
    test_fits_simple_step_function()
    test_matches_sklearn_reference_roughly()
    print("All tests passed.")
