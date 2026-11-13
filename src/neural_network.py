"""From-scratch Feed-Forward Neural Network Regressor (M2), NumPy only.

Do NOT import tensorflow/torch/keras/sklearn here — see decision_tree.py
header for the same restriction. Reference implementation (e.g. sklearn's
MLPRegressor or a small PyTorch model) belongs in the notebook/tests.
"""
import numpy as np


class FeedForwardNNScratch:
    """Single-hidden-layer MLP regressor trained with plain gradient
    descent (or mini-batch GD) and backpropagation, implemented by hand.

    Architecture: input -> hidden (ReLU) -> output (linear), since this
    is a regression target (flow_m3_h).
    """

    def __init__(self, n_inputs, n_hidden=16, lr=1e-3, n_epochs=500,
                 batch_size=32, seed=0):
        rng = np.random.default_rng(seed)
        # He init for ReLU hidden layer
        self.W1 = rng.normal(0, np.sqrt(2 / n_inputs), size=(n_inputs, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.loss_history_ = []

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_grad(z):
        return (z > 0).astype(float)

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = self._relu(z1)
        z2 = a1 @ self.W2 + self.b2
        return z1, a1, z2

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = X.shape[0]

        for epoch in range(self.n_epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb = X[idx], y[idx]

                z1, a1, z2 = self._forward(xb)
                m = xb.shape[0]

                # MSE loss gradient
                d_out = (z2 - yb) * (2 / m)
                dW2 = a1.T @ d_out
                db2 = d_out.sum(axis=0)

                d_hidden = (d_out @ self.W2.T) * self._relu_grad(z1)
                dW1 = xb.T @ d_hidden
                db1 = d_hidden.sum(axis=0)

                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2

            if epoch % max(1, self.n_epochs // 20) == 0 or epoch == self.n_epochs - 1:
                _, _, z2_full = self._forward(X)
                loss = float(np.mean((z2_full - y) ** 2))
                self.loss_history_.append((epoch, loss))
                if verbose:
                    print(f"epoch {epoch}: train MSE = {loss:.4f}")
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        _, _, z2 = self._forward(X)
        return z2.ravel()
