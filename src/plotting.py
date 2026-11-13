"""Shared plotting helpers for consistent figures across notebooks."""
import matplotlib.pyplot as plt
import numpy as np


def error_vs_flow(y_true, y_pred, title="Prediction error vs. flow", save_path=None):
    """Scatter of residual (y_pred - y_true) against true flow — required
    for Task 0 and Task 3 (and useful for Task 1/2 too)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    residual = y_pred - y_true

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_true, residual, alpha=0.5, s=12)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("True flow (m3/h)")
    ax.set_ylabel("Prediction error (pred - true)")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig, ax


def pred_vs_true(y_true, y_pred, title="Predicted vs. true flow", save_path=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.5, s=12)
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("True flow (m3/h)")
    ax.set_ylabel("Predicted flow (m3/h)")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig, ax
