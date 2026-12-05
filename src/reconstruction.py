import numpy as np
import pandas as pd
from failure_simulator import SENSOR_GROUPS


def build_features(df, available):
    """Features from the sensors that still work (trailing windows only)."""
    feats = {}
    for sensor in available:
        for col in SENSOR_GROUPS[sensor]:
            s = df[col]
            feats[f"{col}"] = s
            feats[f"{col}_mean60"] = s.rolling(60, min_periods=1).mean()
            feats[f"{col}_mean600"] = s.rolling(600, min_periods=1).mean()
            feats[f"{col}_std60"] = s.rolling(60, min_periods=2).std()
            feats[f"{col}_slope60"] = s - s.shift(60)
    return pd.DataFrame(feats).fillna(0.0)


def make_dataset(df, missing):
    """X from the working sensors, y = the missing sensor's true features."""
    available = [s for s in SENSOR_GROUPS if s != missing]
    X = build_features(df, available)
    y = df[SENSOR_GROUPS[missing]]
    return X, y


def time_split(n, train_frac=0.7, gap=600):
    cut = int(n * train_frac)
    return np.arange(0, cut), np.arange(cut + gap, n)


def temp_features(df, avail, mu, sd, spans=(300, 900, 1800)):
    """Long-memory features for temperature (causal: past only)."""
    feats = {}
    for sensor in avail:
        for col in SENSOR_GROUPS[sensor]:
            z = (df[col] - mu[col]) / sd[col]
            for sp in spans:
                feats[f"{col}_ewm{sp}"] = z.ewm(span=sp, adjust=False).mean()
                feats[f"{col}_sq_ewm{sp}"] = (z ** 2).ewm(span=sp, adjust=False).mean()
    return pd.DataFrame(feats)