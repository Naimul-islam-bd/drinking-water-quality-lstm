"""All figures for the project. Every function optionally saves a 300-dpi PNG.

Kept deliberately plain: white background, the shared palette, prose titles, no
chartjunk. Each function returns the Matplotlib ``Figure`` so notebooks can
tweak it before saving.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

_PALETTE = config.PALETTE


def _save(fig, save_to: str | Path | None) -> None:
    if save_to is not None:
        save_to = Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=300, bbox_inches="tight", facecolor="white")


def plot_full_record(
    df: pd.DataFrame,
    variables: list[str],
    split_dates: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    save_to: str | Path | None = None,
):
    """Multi-panel time series, one variable per row, train/val/test shaded.

    Parameters
    ----------
    df : pandas.DataFrame
        Daily frame indexed by date.
    variables : list of str
        Columns to plot, top to bottom.
    split_dates : (Timestamp, Timestamp), optional
        (train_end, val_end) -- used to shade the val and test regions.
    """
    n = len(variables)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.2 * n), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, var in zip(axes, variables):
        ax.plot(df.index, df[var], color=_PALETTE["primary"], lw=0.8)
        unit = config.UNITS.get(var, "")
        label = var.replace("_", " ").title()
        ax.set_ylabel(f"{label}\n({unit})" if unit else label, fontsize=9)
        ax.grid(alpha=0.25)
        if split_dates is not None:
            ax.axvspan(split_dates[0], split_dates[1],
                       color=_PALETTE["warning"], alpha=0.08)
            ax.axvspan(split_dates[1], df.index.max(),
                       color=_PALETTE["accent"], alpha=0.08)

    axes[0].set_title("Source-water record with validation (amber) and "
                      "test (red) periods shaded", fontsize=11)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    _save(fig, save_to)
    return fig


def plot_forecast_comparison(
    dates: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    variable: str = "",
    save_to: str | Path | None = None,
):
    """Overlay observed values and each method's forecast on a test slice.

    All inputs are 1-D and already aligned in time (e.g. the lead-1 forecast for
    a ~3-month window).
    """
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates, y_true, color="black", lw=1.4, label="Observed", zorder=5)

    method_colors = {
        "lstm": _PALETTE["accent"],
        "persistence": _PALETTE["muted"],
        "climatology": _PALETTE["highlight"],
        "seasonal_naive": _PALETTE["warning"],
    }
    for method, y_pred in predictions.items():
        ax.plot(dates, y_pred, lw=1.0, alpha=0.9,
                color=method_colors.get(method, None),
                label=method.replace("_", " "))

    unit = config.UNITS.get(variable, "")
    label = variable.replace("_", " ").title()
    ax.set_ylabel(f"{label} ({unit})" if unit else label)
    ax.set_title(f"Forecast vs observed -- {label} (test period)", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    _save(fig, save_to)
    return fig


def plot_metrics_bar(
    metrics_df: pd.DataFrame,
    metric: str = "NSE",
    save_to: str | Path | None = None,
):
    """Grouped bar chart of one metric across methods, grouped by variable."""
    pivot = metrics_df.pivot(index="variable", columns="method", values=metric)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    variables = list(pivot.index)
    methods = list(pivot.columns)
    x = np.arange(len(variables))
    width = 0.8 / max(len(methods), 1)

    cycle = [_PALETTE["accent"], _PALETTE["primary"],
             _PALETTE["highlight"], _PALETTE["warning"], _PALETTE["muted"]]
    for k, method in enumerate(methods):
        ax.bar(x + k * width, pivot[method].values, width,
               label=method.replace("_", " "), color=cycle[k % len(cycle)])

    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([v.replace("_", " ").title() for v in variables])
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by method and variable (test set)", fontsize=11)
    ax.axhline(0, color="black", lw=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, save_to)
    return fig


def plot_training_curves(history, save_to: str | Path | None = None):
    """Train and validation loss over epochs, with the best epoch marked.

    ``history`` is a :class:`src.train.TrainHistory` (or anything exposing
    ``train_loss``, ``val_loss`` and ``best_epoch``).
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs = range(1, len(history.train_loss) + 1)
    ax.plot(epochs, history.train_loss, color=_PALETTE["primary"], label="train")
    ax.plot(epochs, history.val_loss, color=_PALETTE["accent"], label="validation")
    if history.best_epoch > 0:
        ax.axvline(history.best_epoch, color=_PALETTE["muted"], ls="--", lw=1,
                   label=f"best epoch ({history.best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (scaled)")
    ax.set_title("Training and validation loss", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, save_to)
    return fig
