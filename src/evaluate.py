"""Forecast skill metrics.

Two standard error metrics (RMSE, MAE) and two hydrological efficiency metrics
(NSE, KGE) -- the latter being what hydrologists actually report. Every metric
masks out NaN pairs first, so methods with partial coverage (e.g. seasonal-naive)
are scored only where they make a prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten and drop any pair where either value is NaN."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ok = ~(np.isnan(yt) | np.isnan(yp))
    return yt[ok], yp[ok]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    yt, yp = _clean(y_true, y_pred)
    if yt.size == 0:
        return np.nan
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    yt, yp = _clean(y_true, y_pred)
    if yt.size == 0:
        return np.nan
    return float(np.mean(np.abs(yt - yp)))


def nash_sutcliffe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Nash-Sutcliffe efficiency (NSE).

    Range ``(-inf, 1]``. 1 is perfect; 0 means the model is no better than
    predicting the observed mean; > 0.5 is usually called good, > 0.75 very good.
    """
    yt, yp = _clean(y_true, y_pred)
    if yt.size == 0:
        return np.nan
    denom = np.sum((yt - yt.mean()) ** 2)
    if denom == 0:
        return np.nan
    return float(1 - np.sum((yt - yp) ** 2) / denom)


def kling_gupta(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Kling-Gupta efficiency (KGE), 2009 formulation.

    ``KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)`` where ``r`` is the
    correlation, ``alpha`` the ratio of standard deviations (sim/obs) and
    ``beta`` the ratio of means (sim/obs). Like NSE, 1 is perfect.
    """
    yt, yp = _clean(y_true, y_pred)
    if yt.size < 2:
        return np.nan
    if yt.std() == 0 or yp.std() == 0:
        return np.nan
    r = np.corrcoef(yt, yp)[0, 1]
    alpha = yp.std() / yt.std()
    beta = yp.mean() / yt.mean() if yt.mean() != 0 else np.nan
    return float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return all four metrics for one (truth, prediction) pair as a dict."""
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "NSE": nash_sutcliffe(y_true, y_pred),
        "KGE": kling_gupta(y_true, y_pred),
    }


def metrics_table(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    variable: str = "",
) -> pd.DataFrame:
    """Build a tidy long-format metrics table for one variable.

    Parameters
    ----------
    y_true : ndarray
        Ground truth, shared by all methods.
    predictions : dict
        ``{method_name: prediction_array}``.
    variable : str
        Name of the forecast variable (e.g. ``"turbidity"``); copied into a
        column so several variables can be stacked later.

    Returns
    -------
    pandas.DataFrame with columns [variable, method, RMSE, MAE, NSE, KGE].
    """
    rows = []
    for method, y_pred in predictions.items():
        scores = evaluate_all(y_true, y_pred)
        scores.update({"variable": variable, "method": method})
        rows.append(scores)
    cols = ["variable", "method", "RMSE", "MAE", "NSE", "KGE"]
    return pd.DataFrame(rows)[cols]
