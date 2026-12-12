"""From-scratch Feed-Forward Neural Network Regressor (M2), NumPy only.

No sklearn/torch/tf/keras imports allowed here. Reference implementation
(sklearn MLPRegressor) belongs in tests/ and the task notebook.
"""
import numpy as np


class FeedForwardNNScratch:
    """Single-hidden-layer MLP regressor with optional L2 + early stopping.

    Architecture: input -> hidden (ReLU) -> output (linear).
    Trained with mini-batch gradient descent (plain SGD).
    """

    def __init__(self, n_inputs, n_hidden=16, lr=1e-2, n_epochs=1000,
                 batch_size=32, l2=0.0, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        self._rng = rng  # also used for mini-batch shuffling -> fully reproducible runs
        self.W1 = rng.normal(0, np.sqrt(2 / n_inputs), size=(n_inputs, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.verbose = verbose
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

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = X.shape[0]

        best_val = np.inf
        best_params = None

        for epoch in range(self.n_epochs):
            perm = self._rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb = X[idx], y[idx]
                z1, a1, z2 = self._forward(xb)
                m = xb.shape[0]

                d_out = (z2 - yb) * (2 / m)
                dW2 = a1.T @ d_out + self.l2 * self.W2
                db2 = d_out.sum(axis=0)

                d_hidden = (d_out @ self.W2.T) * self._relu_grad(z1)
                dW1 = xb.T @ d_hidden + self.l2 * self.W1
                db1 = d_hidden.sum(axis=0)

                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2

            # Log loss every ~5% of epochs
            if epoch % max(1, self.n_epochs // 20) == 0 or epoch == self.n_epochs - 1:
                _, _, z2_full = self._forward(X)
                train_loss = float(np.mean((z2_full - y) ** 2))
                self.loss_history_.append((epoch, train_loss))

                if X_val is not None:
                    y_val_flat = np.asarray(y_val, dtype=float).ravel()
                    val_loss = float(np.mean((self.predict(X_val) - y_val_flat) ** 2))
                    if val_loss < best_val:
                        best_val = val_loss
                        best_params = (self.W1.copy(), self.b1.copy(),
                                       self.W2.copy(), self.b2.copy())

                if self.verbose and epoch % max(1, self.n_epochs // 10) == 0:
                    extra = f" | val MSE = {val_loss:.4f}" if X_val is not None else ""
                    print(f"epoch {epoch}: train MSE = {train_loss:.4f}{extra}")

        # Restore best-val weights if early stopping was used
        if best_params is not None:
            self.W1, self.b1, self.W2, self.b2 = best_params
        return self

    def loss_and_gradients(self, X, y):
        """Full-batch MSE loss (+ L2/2 penalty) and its analytic gradients.
        Used by the finite-difference gradient check in tests/."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        m = X.shape[0]
        z1, a1, z2 = self._forward(X)
        loss = float(np.mean((z2 - y) ** 2)
                     + 0.5 * self.l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2)))
        d_out = (z2 - y) * (2 / m)
        grads = {
            "W2": a1.T @ d_out + self.l2 * self.W2,
            "b2": d_out.sum(axis=0),
        }
        d_hidden = (d_out @ self.W2.T) * self._relu_grad(z1)
        grads["W1"] = X.T @ d_hidden + self.l2 * self.W1
        grads["b1"] = d_hidden.sum(axis=0)
        return loss, grads

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        _, _, z2 = self._forward(X)
        return z2.ravel()

    def score(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        pred = self.predict(X)
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1 - ss_res / ss_tot
