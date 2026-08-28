"""Feature engineering and train/test splitting for ONI time-series
regression, plus ENSO-phase labeling for the detection/classification task.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EL_NINO_THRESHOLD = 0.5
LA_NINA_THRESHOLD = -0.5


def label_enso_phase(oni: pd.Series) -> pd.Series:
    """NOAA's operational definition (simplified): El Nino / La Nina when
    the (3-month-running-mean) ONI is at or beyond +-0.5C; the official
    rule additionally requires 5 consecutive overlapping seasons, which
    we approximate with a rolling min/max over a 5-month window so short
    spikes don't get labeled as full events.
    """
    rolling_min = oni.rolling(5, center=True, min_periods=1).min()
    rolling_max = oni.rolling(5, center=True, min_periods=1).max()

    labels = pd.Series("Neutral", index=oni.index)
    labels[rolling_min >= EL_NINO_THRESHOLD] = "El Nino"
    labels[rolling_max <= LA_NINA_THRESHOLD] = "La Nina"
    return labels


def make_lag_features(df: pd.DataFrame, value_col: str = "oni",
                       n_lags: int = 12) -> pd.DataFrame:
    """Turn a univariate time series into a supervised tabular dataset
    with n_lags lag columns: lag_1 (most recent) ... lag_n_lags.
    """
    out = df[["date", value_col]].copy()
    for lag in range(1, n_lags + 1):
        out[f"lag_{lag}"] = out[value_col].shift(lag)
    out = out.dropna().reset_index(drop=True)
    return out


def make_supervised_dataset(df: pd.DataFrame, value_col: str = "oni",
                             n_lags: int = 12, horizon: int = 6):
    """Build (X, y, dates) for forecasting `value_col` `horizon` months
    ahead from the previous `n_lags` monthly values.
    """
    lagged = make_lag_features(df, value_col=value_col, n_lags=n_lags)
    lagged["target"] = lagged[value_col].shift(-horizon)
    lagged = lagged.dropna().reset_index(drop=True)

    feature_cols = [f"lag_{i}" for i in range(1, n_lags + 1)]
    X = lagged[feature_cols].to_numpy()
    y = lagged["target"].to_numpy()
    dates = lagged["date"].to_numpy()
    return X, y, dates


def chronological_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2):
    """Time-ordered train/test split (never shuffle time series data)."""
    n_test = int(len(X) * test_size)
    n_train = len(X) - n_test
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:]
