"""Project configuration: site, parameter codes, model hyperparameters, paths.

Everything that another module might want to tweak lives here so the rest of
the codebase stays free of magic numbers. Import what you need, e.g.::

    from src.config import USGS_SITE, LSTMConfig, FEATURES
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Data source
# --------------------------------------------------------------------------- #

# Default site: Cedar River at Blairs Ferry Road at Palo, IA.
#
# This is the active continuous water-quality super-gage for the Cedar Rapids
# source water. The City of Cedar Rapids / USGS cooperative monitoring was
# relocated here from 05464500 (Cedar River at Cedar Rapids) in Oct 2012, so it
# is the site that actually carries a continuous turbidity / DO record.
# It sits ~12 river-miles upstream of the Cedar Rapids intake in the same HUC
# (07080205).
USGS_SITE = "05464420"

# Alternatives, kept here on purpose so switching is a one-line change:
#   "05464500"  Cedar River at Cedar Rapids, IA  (long discharge record, but
#               continuous WQ is sparse after the 2012 relocation)
#   "05454500"  Iowa River at Iowa City, IA       (other municipal source water)

# Map of USGS 5-digit parameter codes -> the column names we use everywhere else.
USGS_PARAMETERS: dict[str, str] = {
    "63680": "turbidity",
    "00300": "dissolved_oxygen",
    "00095": "specific_conductance",
    "00400": "ph",
    "00010": "water_temperature",
    "00060": "discharge",
}

# Units, used only for axis/label text.
UNITS: dict[str, str] = {
    "turbidity": "FNU",
    "dissolved_oxygen": "mg/L",
    "specific_conductance": "uS/cm",
    "ph": "",
    "water_temperature": "deg C",
    "discharge": "ft3/s",
}

# Feature order is fixed once, here, so windowed arrays line up with the scaler
# and with the LSTM input dimension no matter which module builds them.
#
# Note: pH is not reported at this site, and the continuous water-temperature
# sensor was discontinued in 2018, so neither is used as a predictor here. The
# discharge record is continuous and is the main climate-driven predictor.
FEATURES: list[str] = [
    "turbidity",
    "dissolved_oxygen",
    "specific_conductance",
    "discharge",
]

# Variables we actually forecast and report. Turbidity is the headline target
# (it drives coagulant dosing and treatment cost); the other two are reported so
# the comparison table is not a single-number story.
TARGETS: list[str] = ["turbidity", "dissolved_oxygen", "specific_conductance"]
PRIMARY_TARGET = "turbidity"

# If the primary target turns out to be too sparse at the chosen site, fall back
# to this one. The decision is made from data in notebook 01 / preprocess, not
# assumed blindly.
FALLBACK_TARGET = "specific_conductance"
MIN_TARGET_COVERAGE = 0.30  # fraction of daily steps that must be non-NaN

# Record window. The continuous water-quality sensors at this site come online
# in mid-2018; before that only discharge is available. We start in 2018 so all
# modelled variables are present together. END_DATE=None means up to "today".
START_DATE = "2018-01-01"
END_DATE: str | None = None


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

@dataclass
class LSTMConfig:
    """Hyperparameters for the LSTM forecaster and its training loop.

    These are sized for a modest single-site record (a few hundred training
    windows). A small one-layer network with a shorter lookback generalises
    better here than a deeper one, which tends to overfit and early-stop almost
    immediately.
    """

    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.1
    lookback_days: int = 14
    forecast_horizon_days: int = 7
    learning_rate: float = 5e-4
    batch_size: int = 32
    epochs: int = 100
    early_stopping_patience: int = 20


# Chronological split. No random shuffling of the timeline -- the test set is
# strictly the most recent slice, which is the only honest way to evaluate a
# forecaster.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

RANDOM_SEED = 42


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_dirs() -> None:
    """Create the output directories if they do not already exist."""
    for d in (DATA_DIR, FIGURES_DIR, RESULTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Plot palette (shared with my other repos for a consistent look)
# --------------------------------------------------------------------------- #

PALETTE = {
    "primary": "#2166AC",
    "accent": "#D6604D",
    "muted": "#9E9E9E",
    "highlight": "#1d7676",
    "warning": "#E69F00",
    "background": "#FAFAFA",
}
