from __future__ import annotations

import torch
from torch import nn


class LiDAREncoder(nn.Module):
    def __init__(self, input_dim: int = 3, hidden_dim: int = 128, output_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (N, 3)
        features = self.mlp(points)  # (N, C)
        features = features.transpose(0, 1).unsqueeze(0)  # (1, C, N)
        pooled = self.pool(features).squeeze(0).squeeze(-1)  # (C,)
        return pooled
