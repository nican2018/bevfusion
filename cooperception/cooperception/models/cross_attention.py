from __future__ import annotations

import torch
from torch import nn


class CrossAttention(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, lidar_feat: torch.Tensor, camera_feat: torch.Tensor) -> torch.Tensor:
        # Inputs: (D,), (D,) -> treat as sequence length 1
        q = lidar_feat.unsqueeze(0).unsqueeze(1)  # (1, 1, D)
        k = camera_feat.unsqueeze(0).unsqueeze(1)  # (1, 1, D)
        v = camera_feat.unsqueeze(0).unsqueeze(1)  # (1, 1, D)
        fused, _ = self.attn(q, k, v)  # (1, 1, D)
        fused = self.norm(fused)  # (1, 1, D)
        fused = fused + self.ffn(fused)  # (1, 1, D)
        return fused.squeeze(0).squeeze(0)  # (D,)
