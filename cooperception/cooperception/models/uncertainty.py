from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class LatentProjector(nn.Module):
    def __init__(self, input_dim: int = 256, latent_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
        return self.proj(fused_feature)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    ent = -(probs * log_probs).sum(dim=-1)
    return ent


class UncertaintyEstimator(nn.Module):
    def __init__(self, feature_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.temp_head = nn.Linear(feature_dim, 10)
        self.disagree_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, fused_feature: torch.Tensor, lidar_feat: torch.Tensor, camera_feat: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
        logits = self.temp_head(fused_feature)
        entropy = entropy_from_logits(logits)  # scalar
        # Disagreement via cosine distance between projected fused and modalities
        proj_fused = self.disagree_proj(fused_feature)
        lidar_sim = F.cosine_similarity(proj_fused, lidar_feat, dim=0).clamp(-1, 1)
        cam_sim = F.cosine_similarity(proj_fused, camera_feat, dim=0).clamp(-1, 1)
        disagreement = 1.0 - 0.5 * (lidar_sim + cam_sim)
        combined = alpha * entropy + (1.0 - alpha) * disagreement
        return combined
