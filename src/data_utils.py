"""Shared data loading and feature-engineering helpers.

Keep this file dependency-light (pandas/numpy only) so both from-scratch
and reference-library notebooks can import it without restriction issues.
"""
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_case1():
    """Return (train_df, test_df) for case 1 (single pump, stable flow)."""
    train = pd.read_csv(DATA_DIR / "case1" / "train1.csv")
    test = pd.read_csv(DATA_DIR / "case1" / "test1.csv")
    return train, test


def load_case2():
    """Return (train_df, test_df) for case 2 (multi-pump, stable + transient)."""
    train = pd.read_csv(DATA_DIR / "case2" / "train2.csv")
    test = pd.read_csv(DATA_DIR / "case2" / "test2.csv")
    return train, test


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived physical quantities used across tasks.

    - speed_krpm: speed_rpm converted to kilo-rpm (needed for Task 0's
      polynomial, which is defined in n = krpm).
    - delta_p_bar: outlet_pressure_bar - inlet_pressure_bar.
    """
    df = df.copy()
    df["speed_krpm"] = df["speed_rpm"] / 1000.0
    df["delta_p_bar"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return df


def polynomial_features_nQ(df: pd.DataFrame, n_col="speed_krpm", q_col="flow_m3_h",
                            max_degree=3) -> pd.DataFrame:
    """Build all n^i * Q^j terms for i, j in [0, max_degree] (Task 0).

    Returns a DataFrame with columns named like 'n1_Q2' for n^1 * Q^2.
    The i=j=0 (constant) term is intentionally omitted — add an intercept
    via the regression model instead.
    """
    n = df[n_col].to_numpy()
    q = df[q_col].to_numpy()
    out = {}
    for i in range(max_degree + 1):
        for j in range(max_degree + 1):
            if i == 0 and j == 0:
                continue
            out[f"n{i}_Q{j}"] = (n ** i) * (q ** j)
    return pd.DataFrame(out, index=df.index)


def groupkfold_splits(df: pd.DataFrame, n_splits=5, group_col="pump_id"):
    """Yield (train_idx, val_idx) using GroupKFold on pump_id (Task 3).

    Use this for any internal validation on case 2 data to avoid leaking
    a pump's data across the train/validation split.
    """
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[group_col].to_numpy()
    yield from gkf.split(df, groups=groups)
