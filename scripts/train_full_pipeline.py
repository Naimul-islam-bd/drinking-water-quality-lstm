"""One-shot reproducer: fetch -> preprocess -> baselines -> train -> compare.

Run from the repository root::

    python scripts/train_full_pipeline.py
    python scripts/train_full_pipeline.py --site 05464500 --force-refresh
    python scripts/train_full_pipeline.py --epochs 30      # quicker smoke run

Outputs land in results/ (metrics + logs), figures/ and models/. The script
prints a Markdown table at the end that can be pasted straight into the README.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow `python scripts/train_full_pipeline.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config                       # noqa: E402
from src import baselines, data_loader, evaluate, preprocess, visualization  # noqa: E402
from src.lstm_model import WaterQualityLSTM  # noqa: E402
from src import train as trainer            # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", default=config.USGS_SITE)
    p.add_argument("--start", default=config.START_DATE)
    p.add_argument("--end", default=config.END_DATE)
    p.add_argument("--epochs", type=int, default=config.LSTMConfig().epochs)
    p.add_argument("--force-refresh", action="store_true",
                   help="ignore the cached CSV and re-pull from NWIS")
    return p.parse_args()


def prepare_frames(site: str, start, end, force_refresh: bool):
    """Fetch, clean and split the record. Returns the cleaned frame + splits."""
    raw = data_loader.fetch_usgs_data(
        site=site, start=start, end=end, force_refresh=force_refresh
    )
    daily = preprocess.align_to_daily(raw)
    daily = preprocess.fill_short_gaps(daily)
    # Keep only the canonical features that are actually present.
    daily = daily[[c for c in config.FEATURES if c in daily.columns]]
    train_df, val_df, test_df = preprocess.time_based_split(daily)
    return daily, train_df, val_df, test_df


def fit_and_score_target(target, scaler, scaled, originals, cfg, device):
    """Train one LSTM for ``target`` and score it against the baselines.

    Returns (metrics_df, test_supervised, lstm_pred_original_units).
    """
    train_df, val_df, test_df = originals
    s_train, s_val, s_test = scaled

    sup_train = preprocess.make_supervised(s_train, train_df, target)
    sup_val = preprocess.make_supervised(s_val, val_df, target)
    sup_test = preprocess.make_supervised(s_test, test_df, target)

    print(f"\n=== {target} === "
          f"train/val/test windows: "
          f"{len(sup_train.X)}/{len(sup_val.X)}/{len(sup_test.X)}")

    train_loader, val_loader = trainer.make_dataloaders(
        sup_train.X, sup_train.y, sup_val.X, sup_val.y, cfg.batch_size
    )

    model = WaterQualityLSTM(
        n_features=len(config.FEATURES),
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        forecast_horizon=cfg.forecast_horizon_days,
        dropout=cfg.dropout,
    )
    history = trainer.train_model(
        model, train_loader, val_loader, cfg, device,
        save_path=config.MODELS_DIR / f"best_lstm_{target}.pt",
        log_path=config.RESULTS_DIR / f"training_log_{target}.csv",
    )
    visualization.plot_training_curves(
        history, save_to=config.FIGURES_DIR / f"training_curves_{target}.png"
    )

    # LSTM predictions, back in physical units.
    pred_scaled = trainer.predict(model, sup_test.X, device)
    lstm_pred = preprocess.inverse_target(
        scaler, config.FEATURES, target, pred_scaled
    )

    # Baselines need the original-unit training and full series.
    train_target = train_df[target].dropna()
    full_target = pd.concat([train_df[target], val_df[target], test_df[target]])

    preds = {"lstm": lstm_pred}
    preds.update(baselines.run_baselines(sup_test, train_target, full_target))

    metrics = evaluate.metrics_table(sup_test.y_true, preds, variable=target)
    return metrics, sup_test, preds


def main() -> None:
    args = parse_args()
    config.ensure_dirs()
    trainer.set_seed(config.RANDOM_SEED)
    device = trainer.get_device()
    cfg = config.LSTMConfig(epochs=args.epochs)
    print(f"Device: {device} | site: {args.site}")

    daily, train_df, val_df, test_df = prepare_frames(
        args.site, args.start, args.end, args.force_refresh
    )

    # Drop any target that is too sparse to model honestly.
    targets = [t for t in config.TARGETS
               if train_df[t].notna().mean() >= config.MIN_TARGET_COVERAGE]
    if config.PRIMARY_TARGET not in targets:
        primary = preprocess.choose_target(daily)
        if primary not in targets:
            targets.append(primary)
    print(f"Modeling targets: {targets}")

    s_train, scaler = preprocess.normalize(train_df)
    s_val, _ = preprocess.normalize(val_df, scaler)
    s_test, _ = preprocess.normalize(test_df, scaler)

    all_metrics = []
    for target in targets:
        metrics, _sup, _preds = fit_and_score_target(
            target, scaler,
            (s_train, s_val, s_test),
            (train_df, val_df, test_df),
            cfg, device,
        )
        all_metrics.append(metrics)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    out = config.RESULTS_DIR / "metrics_summary.csv"
    metrics_df.to_csv(out, index=False)

    visualization.plot_metrics_bar(
        metrics_df, metric="NSE",
        save_to=config.FIGURES_DIR / "metrics_nse.png"
    )

    print("\n================ TEST-SET METRICS ================")
    print(metrics_df.round(3).to_string(index=False))
    print(f"\nSaved metrics to {out}")

    # README-ready table for the primary target only.
    primary_rows = metrics_df[metrics_df["variable"] == config.PRIMARY_TARGET]
    if not primary_rows.empty:
        print(f"\n--- Markdown for README (primary target: "
              f"{config.PRIMARY_TARGET}) ---")
        md = primary_rows[["method", "RMSE", "MAE", "NSE", "KGE"]].round(3)
        print(md.to_markdown(index=False))


if __name__ == "__main__":
    main()
