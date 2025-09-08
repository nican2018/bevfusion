from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


Tensor = torch.Tensor


@dataclass
class AgentIO:
    lidar_points: Tensor  # (N, 3)
    image: Tensor  # (3, H, W)
    agent_id: int


@dataclass
class DetectionOutput:
    boxes: Tensor  # (B, 7) [x,y,z,dx,dy,dz,yaw] placeholder
    scores: Tensor  # (B,)
    labels: Tensor  # (B,)


AgentOutputs = Dict[int, DetectionOutput]
