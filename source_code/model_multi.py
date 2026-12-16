"""Direct 14-day, six-variable LSTM model."""

from __future__ import annotations

import torch
from torch import nn


class MultiVariableLSTM(nn.Module):
    """Encode 72 hours and predict 336 hours for six weather variables."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 336,
        num_targets: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon
        self.num_targets = num_targets
        self.dropout = dropout

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, horizon * num_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last_step = output[:, -1, :]
        flat = self.head(last_step)
        return flat.view(-1, self.horizon, self.num_targets)
