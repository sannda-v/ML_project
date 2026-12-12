from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_case1():
    return (pd.read_csv(DATA_DIR / "case1" / "train1.csv"),
            pd.read_csv(DATA_DIR / "case1" / "test1.csv"))


def load_case2():
    return (pd.read_csv(DATA_DIR / "case2" / "train2.csv"),
            pd.read_csv(DATA_DIR / "case2" / "test2.csv"))


def load_clean_case1():
    return (pd.read_csv(DATA_DIR / "train1_clean.csv"),
            pd.read_csv(DATA_DIR / "test1_clean.csv"))


def load_clean_case2():
    return (pd.read_csv(DATA_DIR / "train2_clean.csv"),
            pd.read_csv(DATA_DIR / "test2_clean.csv"))


def add_derived_columns(df):
    df = df.copy()
    if "speed_krpm" not in df.columns:
        df["speed_krpm"] = df["speed_rpm"] / 1000.0
    if "delta_p_bar" not in df.columns:
        df["delta_p_bar"] = df["outlet_pressure_bar"] - df["inlet_pressure_bar"]
    return df


def polynomial_features_nQ(df, n_col="speed_krpm", q_col="flow_m3_h", max_degree=3):
    n, q = df[n_col].to_numpy(), df[q_col].to_numpy()
    return pd.DataFrame(
        {f"n{i}_Q{j}": (n ** i) * (q ** j)
         for i in range(max_degree + 1)
         for j in range(max_degree + 1)
         if not (i == 0 and j == 0)},
        index=df.index,
    )


def groupkfold_splits(df, n_splits=5, group_col="pump_id"):
    from sklearn.model_selection import GroupKFold
    yield from GroupKFold(n_splits=n_splits).split(df, groups=df[group_col].to_numpy())


# --- Case 2 feature engineering (her version) ---
CASE2_RAW = ["n", "power_w", "delta_p_bar", "torque_nm", "current_a",
             "temperature_c", "is_transient"]
CASE2_PHYS = CASE2_RAW + ["dp_n2", "P_n3", "T_n2", "I_n"]


def add_case2_features(df, windows=(5, 10), diff_lag=5):
    df = add_derived_columns(df).sort_values(["pump_id", "elapsed_s"]).reset_index(drop=True)
    df["n"] = df["speed_krpm"]
    df["is_transient"] = (df["operating_state"] == "transient").astype(int)
    df["dp_n2"] = df["delta_p_bar"] / df["n"] ** 2
    df["P_n3"]  = df["power_w"]    / df["n"] ** 3
    df["T_n2"]  = df["torque_nm"]  / df["n"] ** 2
    df["I_n"]   = df["current_a"]  / df["n"]

    by_pump = df.groupby("pump_id")
    base_cols = ["n", "power_w", "delta_p_bar", "torque_nm", "current_a"]
    for k in windows:
        for col in base_cols:
            df[f"{col}_roll{k}"] = by_pump[col].transform(
                lambda s: s.rolling(k, min_periods=1).mean())
    for col in ["n", "delta_p_bar", "power_w"]:
        df[f"{col}_diff{diff_lag}"] = (df[col] - by_pump[col].shift(diff_lag)).fillna(0.0)

    k = max(windows)
    df[f"dp_n2_roll{k}"] = df[f"delta_p_bar_roll{k}"] / df[f"n_roll{k}"] ** 2
    df[f"P_n3_roll{k}"]  = df[f"power_w_roll{k}"]     / df[f"n_roll{k}"] ** 3
    df[f"T_n2_roll{k}"]  = df[f"torque_nm_roll{k}"]   / df[f"n_roll{k}"] ** 2
    return df


def case2_feature_sets(df):
    rolling = [c for c in df.columns if "_roll" in c or "_diff" in c]
    full = CASE2_PHYS + rolling
    return {
        "raw":                                 CASE2_RAW,
        "raw+physics":                         CASE2_PHYS,
        "raw+physics+rolling":                 full,
        "raw+physics+rolling, no temperature": [c for c in full if c != "temperature_c"],
    }
