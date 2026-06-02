"""Turn the tidy daily frame into model-ready, leakage-free supervised windows.

The pipeline implemented here is deliberately conservative:

* sub-daily values are collapsed to daily means;
* only short gaps (<= 3 days) are interpolated -- longer gaps are left as NaN so
  the model never learns from invented data;
* the train/val/test split is strictly chronological;
* the scaler is fit on the training split only and reused everywhere else;
* windows are built *within* each split, so no window ever straddles a split
  boundary (no peeking across the train/test line).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #

def align_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Resample to a continuous daily mean and fill in any missing calendar days.

    Days with no observation become NaN rows rather than being skipped, so the
    index is gap-free and downstream windowing can rely on a fixed cadence.
    """
    daily = df.resample("D").mean()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full).rename_axis("date")


def fill_short_gaps(df: pd.DataFrame, max_gap_days: int = 3) -> pd.DataFrame:
    """Linearly interpolate runs of <= ``max_gap_days`` consecutive NaNs only.

    A 2-day hole gets bridged; a 10-day outage stays NaN and will simply be
    excluded when we build training windows. Each column is handled on its own.

    Parameters
    ----------
    df : pandas.DataFrame
    max_gap_days : int
        Longest gap (in days) we are willing to interpolate across.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with short gaps filled.
    """
    out = df.copy()
    for col in out.columns:
        s = out[col]
        interpolated = s.interpolate(method="time", limit_direction="both")

        # Identify each run of NaNs and only keep the interpolation where the
        # run was short enough.
        isnan = s.isna().to_numpy()
        run_id = np.cumsum(np.concatenate(([0], np.diff(isnan.astype(int)) != 0)))
        keep = np.zeros(len(s), dtype=bool)
        for rid in np.unique(run_id[isnan]):
            mask = (run_id == rid) & isnan
            if mask.sum() <= max_gap_days:
                keep |= mask

        filled = s.to_numpy(dtype=float).copy()
        filled[keep] = interpolated.to_numpy(dtype=float)[keep]
        out[col] = filled
    return out


# --------------------------------------------------------------------------- #
# Splitting and scaling
# --------------------------------------------------------------------------- #

def time_based_split(
    df: pd.DataFrame,
    train_frac: float = config.TRAIN_FRAC,
    val_frac: float = config.VAL_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed frame into (train, val, test) in chronological order.

    The remaining fraction after ``train_frac`` and ``val_frac`` is the test set.
    No shuffling -- the test set is always the most recent slice.
    """
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]
    return train, val, test


def normalize(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Z-score the columns. Fit a new scaler if none is supplied.

    Pass the fitted training scaler when transforming the val/test frames so the
    same statistics are used throughout (this is what prevents leakage).

    Returns
    -------
    (scaled_df, scaler)
    """
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(df.values)
    scaled = scaler.transform(df.values)
    return pd.DataFrame(scaled, index=df.index, columns=df.columns), scaler


def inverse_target(scaler: StandardScaler, columns: list[str], target: str,
                   values: np.ndarray) -> np.ndarray:
    """Undo the z-score for a single target column (e.g. LSTM predictions)."""
    j = columns.index(target)
    return values * scaler.scale_[j] + scaler.mean_[j]


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #

@dataclass
class Supervised:
    """A bundle of everything needed to train the LSTM *and* score baselines."""

    X: np.ndarray              # (n_windows, lookback, n_features)
    y: np.ndarray              # (n_windows, horizon)  -- scaled target
    y_true: np.ndarray         # (n_windows, horizon)  -- original units
    origin_values: np.ndarray  # (n_windows,)          -- last observed target
    origin_dates: pd.DatetimeIndex
    target_dates: np.ndarray   # (n_windows, horizon) of datetime64


def make_windows(
    features: np.ndarray,
    target: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding-window samples, skipping any window that contains a NaN.

    Parameters
    ----------
    features : ndarray, shape (T, n_features)
    target : ndarray, shape (T,)
    lookback : int
        Number of past days fed to the model.
    horizon : int
        Number of future days predicted.

    Returns
    -------
    X : ndarray, shape (n_windows, lookback, n_features)
    y : ndarray, shape (n_windows, horizon)
    origins : ndarray of int
        Time index of the last lookback day for each surviving window. Lets the
        caller line windows up with dates and original-unit values.
    """
    T = len(target)
    X_list, y_list, origins = [], [], []
    last_origin = T - horizon  # need horizon days after the origin
    for i in range(lookback - 1, last_origin):
        xw = features[i - lookback + 1: i + 1]
        yw = target[i + 1: i + 1 + horizon]
        if np.isnan(xw).any() or np.isnan(yw).any():
            continue
        X_list.append(xw)
        y_list.append(yw)
        origins.append(i)

    if not X_list:
        empty_x = np.empty((0, lookback, features.shape[1]), dtype="float32")
        return empty_x, np.empty((0, horizon), dtype="float32"), np.array([], int)

    X = np.asarray(X_list, dtype="float32")
    y = np.asarray(y_list, dtype="float32")
    return X, y, np.asarray(origins, dtype=int)


def make_supervised(
    scaled_df: pd.DataFrame,
    original_df: pd.DataFrame,
    target: str,
    lookback: int = None,
    horizon: int = None,
) -> Supervised:
    """Assemble a :class:`Supervised` bundle for one split and one target.

    ``scaled_df`` drives the model inputs/outputs; ``original_df`` (same index)
    supplies the unscaled truth, origin values and dates that the baselines and
    metrics work in.
    """
    cfg = config.LSTMConfig()
    lookback = lookback or cfg.lookback_days
    horizon = horizon or cfg.forecast_horizon_days

    feats = scaled_df[config.FEATURES].to_numpy(dtype=float)
    tgt_scaled = scaled_df[target].to_numpy(dtype=float)
    X, y, origins = make_windows(feats, tgt_scaled, lookback, horizon)

    tgt_orig = original_df[target].to_numpy(dtype=float)
    dates = original_df.index

    y_true = np.stack([tgt_orig[i + 1: i + 1 + horizon] for i in origins]) \
        if len(origins) else np.empty((0, horizon))
    origin_values = np.array([tgt_orig[i] for i in origins], dtype=float)
    target_dates = np.stack(
        [dates[i + 1: i + 1 + horizon].to_numpy() for i in origins]
    ) if len(origins) else np.empty((0, horizon), dtype="datetime64[ns]")

    return Supervised(
        X=X,
        y=y,
        y_true=y_true,
        origin_values=origin_values,
        origin_dates=dates[origins],
        target_dates=target_dates,
    )


def choose_target(df: pd.DataFrame,
                  primary: str = config.PRIMARY_TARGET,
                  fallback: str = config.FALLBACK_TARGET,
                  min_coverage: float = config.MIN_TARGET_COVERAGE) -> str:
    """Pick the primary target unless it is too sparse, then fall back.

    The threshold is intentionally explicit (see ``MIN_TARGET_COVERAGE``) so the
    fallback decision is data-driven, not a hidden assumption.
    """
    cov = df[primary].notna().mean()
    if cov >= min_coverage:
        return primary
    print(
        f"Primary target '{primary}' coverage is only {cov:.0%} "
        f"(< {min_coverage:.0%}); falling back to '{fallback}'."
    )
    return fallback
