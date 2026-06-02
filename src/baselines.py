"""Three cheap, hard-to-beat baselines for multi-day water-quality forecasting.

A learned model only earns its keep if it beats these. All three return arrays
shaped exactly like the LSTM's predictions -- ``(n_windows, horizon)`` -- so the
evaluation code can treat every method identically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import Supervised


def persistence_forecast(sup: Supervised) -> np.ndarray:
    """Repeat the last observed value across the whole horizon.

    ``y_hat(t + h) = y(t)`` for every lead time ``h``. Naive, but on smooth
    signals it is often the one to beat.
    """
    horizon = sup.y_true.shape[1]
    return np.repeat(sup.origin_values[:, None], horizon, axis=1)


def climatology_forecast(sup: Supervised, train_target: pd.Series) -> np.ndarray:
    """Predict the day-of-year mean computed from the training period.

    Parameters
    ----------
    sup : Supervised
        Bundle whose ``target_dates`` we are forecasting for.
    train_target : pandas.Series
        Original-unit target series from the training split, indexed by date.
    """
    doy_mean = train_target.groupby(train_target.index.dayofyear).mean()
    overall = train_target.mean()

    dates = pd.to_datetime(sup.target_dates.ravel())
    doy = dates.dayofyear
    preds = doy_mean.reindex(doy).to_numpy()
    preds = np.where(np.isnan(preds), overall, preds)  # leap-day etc.
    return preds.reshape(sup.target_dates.shape)


def seasonal_naive_forecast(sup: Supervised, full_target: pd.Series) -> np.ndarray:
    """Use the value observed on the same calendar day one year earlier.

    Where no value exists 365 days prior, the entry is left as NaN and simply
    drops out of the metrics -- so this baseline's effective coverage is lower
    than the others, which is itself worth reporting.
    """
    lookup = full_target.copy()
    lookup.index = pd.to_datetime(lookup.index)

    dates = pd.to_datetime(sup.target_dates.ravel())
    prior = dates - pd.Timedelta(days=365)
    preds = lookup.reindex(prior).to_numpy()
    return preds.reshape(sup.target_dates.shape)


def run_baselines(
    sup: Supervised,
    train_target: pd.Series,
    full_target: pd.Series,
) -> dict[str, np.ndarray]:
    """Convenience wrapper returning all three baselines keyed by name."""
    return {
        "persistence": persistence_forecast(sup),
        "climatology": climatology_forecast(sup, train_target),
        "seasonal_naive": seasonal_naive_forecast(sup, full_target),
    }
