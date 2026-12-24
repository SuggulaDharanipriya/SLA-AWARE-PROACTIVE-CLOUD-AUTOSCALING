"""
Cleaning + feature engineering for the workload trace.

Turns the raw per-minute CSV into a tabular feature matrix suitable for a
gradient-boosted forecaster: lag features, rolling statistics, and
time-of-day / day-of-week encodings, plus the two forecasting targets
(cpu_util and request_rate, HORIZON_STEPS minutes ahead).
"""

import numpy as np
import pandas as pd

from src import config


def load_and_clean(path=config.RAW_DATA_PATH):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Clean missing values (linear interpolation is a defensible, standard
    # choice for short gaps in a smoothly-varying utilisation signal).
    for col in ["cpu_util", "mem_util", "request_rate"]:
        df[col] = df[col].interpolate(limit_direction="both")

    # Clip out-of-range sensor glitches rather than dropping rows, so the
    # time index stays contiguous for windowing.
    df["cpu_util"] = df["cpu_util"].clip(0, 100)
    df["mem_util"] = df["mem_util"].clip(0, 100)
    df["request_rate"] = df["request_rate"].clip(lower=0)
    return df


def add_features(df):
    df = df.copy()
    minute_of_day = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    df["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    dow = df["timestamp"].dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    for col in ["cpu_util", "mem_util", "request_rate"]:
        for lag in (1, 5, 15, 30, 60):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        df[f"{col}_roll_mean15"] = df[col].rolling(15).mean()
        df[f"{col}_roll_std15"] = df[col].rolling(15).std()
        df[f"{col}_roll_mean60"] = df[col].rolling(60).mean()
        df[f"{col}_rate_of_change"] = df[col].diff()
        # Second derivative ("jerk"): near-zero for a smooth sine-shaped
        # legitimate burst, large for an abrupt step-like anomaly -- this
        # is the main signal that lets the anomaly filter tell the two
        # apart instead of flagging every spike as anomalous.
        df[f"{col}_accel"] = df[f"{col}_rate_of_change"].diff()

    # Forecasting targets: HORIZON_STEPS minutes into the future.
    df["target_cpu"] = df["cpu_util"].shift(-config.HORIZON_STEPS)
    df["target_req"] = df["request_rate"].shift(-config.HORIZON_STEPS)

    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLUMNS = None  # populated by get_feature_columns()


def get_feature_columns(df):
    exclude = {"timestamp", "is_anomaly", "target_cpu", "target_req"}
    return [c for c in df.columns if c not in exclude]


def train_val_test_split(df, gap=None):
    """Chronological split with a purge gap of `gap` rows (default
    HORIZON_STEPS) removed from the END of the train and validation
    segments. Row i's target is the value at row i+HORIZON_STEPS, so without
    the gap the last HORIZON_STEPS targets of each segment would be taken
    from the following segment (label leakage across the boundary).
    Features are backward-looking only (lags / trailing rolling windows), so
    they are causal and need no purge. The test segment is unchanged."""
    gap = config.HORIZON_STEPS if gap is None else gap
    n = len(df)
    train_end = int(n * config.TRAIN_DAYS / config.TOTAL_DAYS)
    val_end = train_end + int(n * config.VAL_DAYS / config.TOTAL_DAYS)
    train = df.iloc[:train_end - gap].reset_index(drop=True)
    val = df.iloc[train_end:val_end - gap].reset_index(drop=True)
    test = df.iloc[val_end:].reset_index(drop=True)
    return train, val, test


def build_dataset(path=config.RAW_DATA_PATH):
    """Convenience one-shot: returns (train, val, test, feature_columns)."""
    raw = load_and_clean(path)
    feat = add_features(raw)
    feature_columns = get_feature_columns(feat)
    train, val, test = train_val_test_split(feat)
    return train, val, test, feature_columns


if __name__ == "__main__":
    train, val, test, feats = build_dataset()
    print(f"train={len(train)} val={len(val)} test={len(test)} "
          f"features={len(feats)}")
