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


# ---------------------------------------------------------------- case 2 ---
CASE2_BASE_SIGNALS = ["n", "power_w", "delta_p_bar", "torque_nm", "current_a"]


def add_case2_features(df: pd.DataFrame, windows=(5, 10), diff_lag=5) -> pd.DataFrame:
    """Feature engineering for case 2 (Task 3).

    * physics: affinity-law groups (Δp/n², P/n³, τ/n², I/n) that are roughly
      invariant to speed, plus a 0/1 transient flag;
    * causal rolling means over the last `windows` seconds *within each pump*,
      which average out the sensor noise (only past samples are used, so the
      features could be computed online on a real pump);
    * `diff_lag`-second differences of speed, Δp and power, which tell the
      model whether the operating point is currently moving (transients).

    Rows are sorted by (pump_id, elapsed_s) for the rolling features only;
    elapsed_s itself is not used as a feature (project suggestion 1).
    measured_head_m is dropped: it is an exact rescaling of Δp.
    """
    df = add_derived_columns(df).sort_values(["pump_id", "elapsed_s"]).reset_index(drop=True)
    df["n"] = df["speed_krpm"]
    df["is_transient"] = (df["operating_state"] == "transient").astype(int)
    df["dp_n2"] = df["delta_p_bar"] / df["n"] ** 2
    df["P_n3"] = df["power_w"] / df["n"] ** 3
    df["T_n2"] = df["torque_nm"] / df["n"] ** 2
    df["I_n"] = df["current_a"] / df["n"]
    by_pump = df.groupby("pump_id")
    for k in windows:
        for col in CASE2_BASE_SIGNALS:
            df[f"{col}_roll{k}"] = by_pump[col].transform(lambda s: s.rolling(k, min_periods=1).mean())
    for col in ["n", "delta_p_bar", "power_w"]:
        df[f"{col}_diff{diff_lag}"] = (df[col] - by_pump[col].shift(diff_lag)).fillna(0.0)
    k = max(windows)
    df[f"dp_n2_roll{k}"] = df[f"delta_p_bar_roll{k}"] / df[f"n_roll{k}"] ** 2
    df[f"P_n3_roll{k}"] = df[f"power_w_roll{k}"] / df[f"n_roll{k}"] ** 3
    df[f"T_n2_roll{k}"] = df[f"torque_nm_roll{k}"] / df[f"n_roll{k}"] ** 2
    return df


CASE2_RAW_FEATURES = ["n", "power_w", "delta_p_bar", "torque_nm", "current_a",
                      "temperature_c", "is_transient"]
CASE2_PHYS_FEATURES = CASE2_RAW_FEATURES + ["dp_n2", "P_n3", "T_n2", "I_n"]


def case2_feature_sets(df):
    rolling = [c for c in df.columns if "_roll" in c or "_diff" in c]
    full = CASE2_PHYS_FEATURES + rolling
    return {
        "raw": CASE2_RAW_FEATURES,
        "raw+physics": CASE2_PHYS_FEATURES,
        "raw+physics+rolling": full,
        "raw+physics+rolling, no temperature": [c for c in full if c != "temperature_c"],
    }
