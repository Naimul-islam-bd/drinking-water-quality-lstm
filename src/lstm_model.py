"""A small PyTorch LSTM that forecasts the whole horizon in one shot.

Direct multi-step output (one linear head -> ``forecast_horizon`` values) rather
than autoregressive roll-out. It is simpler, trains faster, and does not
compound its own errors across lead times.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WaterQualityLSTM(nn.Module):
    """LSTM encoder + linear head for multi-step forecasting.

    Parameters
    ----------
    n_features : int
        Number of input channels per timestep.
    hidden_size : int
        LSTM hidden state width.
    num_layers : int
        Stacked LSTM layers.
    forecast_horizon : int
        Number of future days to predict.
    dropout : float
        Dropout between LSTM layers (PyTorch only applies it when
        ``num_layers > 1``).
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        forecast_horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, lookback, n_features)`` -> ``(batch, horizon)``."""
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # final timestep's hidden state
        return self.head(last)
