"""Shared data loading and feature-engineering helpers."""
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_case1():
    train = pd.read_csv(DATA_DIR / "case1" / "train1.csv")
    test  = pd.read_csv(DATA_DIR / "case1" / "test1.csv")
    return train, test


def load_case2():
    train = pd.read_csv(DATA_DIR / "case2" / "train2.csv")
    test  = pd.read_csv(DATA_DIR / "case2" / "test2.csv")
    return train, test


def load_clean_case1():
    train = pd.read_parquet(DATA_DIR / "train1_clean.parquet")
    test  = pd.read_parquet(DATA_DIR / "test1_clean.parquet")
    return train, test


def load_clean_case2():
    train = pd.read_parquet(DATA_DIR / "train2_clean.parquet")
    test  = pd.read_parquet(DATA_DIR / "test2_clean.parquet")
    return train, test


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "speed_krpm" not in df.columns:
        df["speed_krpm"] = df["speed_rpm"] / 1000.0
    if "delta_p_bar" not in df.columns:
        df["delta_p_bar"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return df


def polynomial_features_nQ(df, n_col="speed_krpm", q_col="flow_m3_h", max_degree=3):
    n = df[n_col].to_numpy()
    q = df[q_col].to_numpy()
    out = {}
    for i in range(max_degree + 1):
        for j in range(max_degree + 1):
            if i == 0 and j == 0:
                continue
            out[f"n{i}_Q{j}"] = (n ** i) * (q ** j)
    return pd.DataFrame(out, index=df.index)


def groupkfold_splits(df, n_splits=5, group_col="pump_id"):
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[group_col].to_numpy()
    yield from gkf.split(df, groups=groups)