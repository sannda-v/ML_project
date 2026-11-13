"""From-scratch Decision Tree Regressor (M1), using only NumPy/SciPy.

Do NOT import sklearn/tensorflow/torch/keras in this file — the exam
rules restrict the *implementation* of M1/M2 to stdlib + NumPy/SciPy.
A separate reference implementation (e.g. sklearn's DecisionTreeRegressor)
belongs in the notebook / tests, not here.
"""
import numpy as np


class _Node:
    __slots__ = ("feature_idx", "threshold", "left", "right", "value")

    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # set only on leaf nodes


class DecisionTreeRegressorScratch:
    """CART-style regression tree, splitting on variance (MSE) reduction.

    Parameters
    ----------
    max_depth : int
    min_samples_split : int
        Minimum samples required to attempt a split.
    """

    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.root = self._grow(X, y, depth=0)
        return self

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.all(y == y[0]):
            return _Node(value=float(np.mean(y)))

        best = self._best_split(X, y)
        if best is None:
            return _Node(value=float(np.mean(y)))

        feat_idx, threshold, left_mask = best
        right_mask = ~left_mask
        left = self._grow(X[left_mask], y[left_mask], depth + 1)
        right = self._grow(X[right_mask], y[right_mask], depth + 1)
        return _Node(feature_idx=feat_idx, threshold=threshold, left=left, right=right)

    def _best_split(self, X, y):
        """Find the (feature, threshold) minimizing weighted child variance.

        TODO: this brute-force scan over all unique values is O(n^2) per
        node — fine for case1 (480 rows), may need sorting/quantile
        binning for case2-scale data (tens of thousands of rows).
        """
        n_samples, n_features = X.shape
        best_score = np.inf
        best = None
        parent_var = np.var(y) * n_samples

        for feat_idx in range(n_features):
            values = np.unique(X[:, feat_idx])
            thresholds = (values[:-1] + values[1:]) / 2 if len(values) > 1 else []
            for t in thresholds:
                left_mask = X[:, feat_idx] <= t
                n_left, n_right = left_mask.sum(), (~left_mask).sum()
                if n_left == 0 or n_right == 0:
                    continue
                left_var = np.var(y[left_mask]) * n_left
                right_var = np.var(y[~left_mask]) * n_right
                score = left_var + right_var
                if score < best_score:
                    best_score = score
                    best = (feat_idx, t, left_mask)

        if best is None or best_score >= parent_var:
            return None
        return best

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row, self.root) for row in X])

    def _predict_one(self, row, node):
        if node.value is not None:
            return node.value
        if row[node.feature_idx] <= node.threshold:
            return self._predict_one(row, node.left)
        return self._predict_one(row, node.right)
