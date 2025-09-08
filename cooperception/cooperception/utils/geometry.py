from __future__ import annotations

import torch


def boxes3d_to_bev(boxes: torch.Tensor) -> torch.Tensor:
    # Simple projection to axis-aligned BEV boxes for demo purposes
    # boxes: (N, 7) [x,y,z,dx,dy,dz,yaw]
    x, y, _, dx, dy, _, _ = boxes.unbind(-1)
    x1 = x - dx / 2
    y1 = y - dy / 2
    x2 = x + dx / 2
    y2 = y + dy / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)
