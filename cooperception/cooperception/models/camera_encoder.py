from __future__ import annotations

import torch
from torch import nn


class CameraEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32, output_dim: int = 256):
        super().__init__()
        c = base_channels
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(c * 4, output_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # image: (3, H, W)
        x = image.unsqueeze(0)  # (1, 3, H, W)
        feats = self.backbone(x).flatten(1)  # (1, C)
        out = self.proj(feats)  # (1, D)
        return out.squeeze(0)  # (D,)
