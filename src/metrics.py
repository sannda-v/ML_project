"""Shared error metrics, implemented with NumPy only (no ML-library
restriction issues since these are just arithmetic, but kept dependency
-light so they're usable from the from-scratch model tests too)."""
import numpy as np


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred, eps=1e-8):
    """Mean absolute percentage error. Guard against near-zero flow values
    (several rows have flow near 0) with eps."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)


def report_all(y_true, y_pred, label=""):
    """Print a quick summary of all metrics — handy for notebook cells."""
    print(f"{label} RMSE={rmse(y_true, y_pred):.4f}  MAE={mae(y_true, y_pred):.4f}  "
          f"MAPE={mape(y_true, y_pred):.2f}%  R2={r2_score(y_true, y_pred):.4f}")
