"""Synthetic end-to-end smoke test -- wiring check only, NOT a results run.

This generates a *fake* daily record (clearly synthetic, never written to
results/) and pushes it through the whole pipeline so we can confirm that every
module connects, shapes line up, training runs and metrics come out finite --
all without touching the USGS web service.

It says nothing about real model skill. For real numbers, run
``scripts/train_full_pipeline.py`` against actual NWIS data.

    python scripts/_smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, baselines, evaluate, preprocess, visualization  # noqa: E402
from src.lstm_model import WaterQualityLSTM  # noqa: E402
from src import train as trainer            # noqa: E402


def synthetic_record(n_years: int = 6, seed: int = 0) -> pd.DataFrame:
    """Build a fake but plausibly-shaped daily frame for the six features."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n_years * 365, freq="D")
    t = np.arange(len(idx))
    season = np.sin(2 * np.pi * t / 365.25)

    discharge = 800 + 400 * season + rng.normal(0, 120, len(idx)).cumsum() * 0.02
    discharge = np.clip(discharge, 100, None)
    turbidity = 10 + 8 * np.maximum(np.diff(discharge, prepend=discharge[0]), 0) \
        + rng.gamma(2, 2, len(idx))
    data = {
        "turbidity": turbidity,
        "dissolved_oxygen": 9 - 3 * season + rng.normal(0, 0.5, len(idx)),
        "specific_conductance": 500 - 150 * season + rng.normal(0, 20, len(idx)),
        "ph": 8.0 + 0.2 * season + rng.normal(0, 0.05, len(idx)),
        "water_temperature": 12 + 11 * season + rng.normal(0, 1.0, len(idx)),
        "discharge": discharge,
    }
    df = pd.DataFrame(data, index=idx)
    df.index.name = "date"

    # Punch a few NaN gaps to exercise the gap-filling logic.
    df.iloc[100:102, df.columns.get_loc("turbidity")] = np.nan  # short -> filled
    df.iloc[300:320, df.columns.get_loc("turbidity")] = np.nan  # long  -> kept NaN
    return df


def main() -> None:
    cfg = config.LSTMConfig(epochs=3, batch_size=32)  # tiny, just to prove it runs
    trainer.set_seed(0)
    device = trainer.get_device()
    tmp = Path(tempfile.mkdtemp(prefix="dwql_smoke_"))

    raw = synthetic_record()
    daily = preprocess.fill_short_gaps(preprocess.align_to_daily(raw))
    assert daily.iloc[100:102]["turbidity"].notna().all(), "short gap not filled"
    assert daily.iloc[305:315]["turbidity"].isna().all(), "long gap wrongly filled"

    train_df, val_df, test_df = preprocess.time_based_split(daily)
    s_train, scaler = preprocess.normalize(train_df)
    s_val, _ = preprocess.normalize(val_df, scaler)
    s_test, _ = preprocess.normalize(test_df, scaler)

    rows = []
    for target in config.TARGETS:
        sup_tr = preprocess.make_supervised(s_train, train_df, target)
        sup_va = preprocess.make_supervised(s_val, val_df, target)
        sup_te = preprocess.make_supervised(s_test, test_df, target)
        assert sup_tr.X.ndim == 3 and sup_tr.X.shape[2] == len(config.FEATURES)
        assert sup_te.y_true.shape[1] == cfg.forecast_horizon_days

        tl, vl = trainer.make_dataloaders(sup_tr.X, sup_tr.y,
                                          sup_va.X, sup_va.y, cfg.batch_size)
        model = WaterQualityLSTM(len(config.FEATURES), cfg.hidden_size,
                                 cfg.num_layers, cfg.forecast_horizon_days,
                                 cfg.dropout)
        hist = trainer.train_model(model, tl, vl, cfg, device,
                                   save_path=tmp / f"{target}.pt",
                                   log_path=tmp / f"log_{target}.csv",
                                   verbose=False)
        assert len(hist.train_loss) >= 1

        pred = preprocess.inverse_target(
            scaler, config.FEATURES, target,
            trainer.predict(model, sup_te.X, device),
        )
        train_target = train_df[target].dropna()
        full_target = pd.concat([train_df[target], val_df[target], test_df[target]])
        preds = {"lstm": pred}
        preds.update(baselines.run_baselines(sup_te, train_target, full_target))

        m = evaluate.metrics_table(sup_te.y_true, preds, variable=target)
        assert np.isfinite(m["RMSE"]).all(), "non-finite RMSE"
        rows.append(m)

    metrics = pd.concat(rows, ignore_index=True)

    # Exercise every plot once.
    visualization.plot_full_record(daily, config.FEATURES[:3],
                                   save_to=tmp / "record.png")
    visualization.plot_metrics_bar(metrics, "NSE", save_to=tmp / "bars.png")
    sl = slice(0, 90)
    visualization.plot_forecast_comparison(
        sup_te.target_dates[sl, 0], sup_te.y_true[sl, 0],
        {k: v[sl, 0] for k, v in preds.items()},
        variable="turbidity", save_to=tmp / "fc.png",
    )
    visualization.plot_training_curves(hist, save_to=tmp / "curves.png")

    print(metrics.round(3).to_string(index=False))
    print(f"\nSMOKE TEST PASSED. Scratch outputs in {tmp}")


if __name__ == "__main__":
    main()
