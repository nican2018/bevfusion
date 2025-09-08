from __future__ import annotations

import torch


def nms_2d(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5, top_k: int | None = None) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.new_tensor([], dtype=torch.long)
    # boxes: (N, 4) [x1,y1,x2,y2]
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.sort(descending=True).indices
    keep = []
    while order.numel() > 0:
        i = int(order[0])
        keep.append(i)
        if order.numel() == 1:
            break
        xx1 = torch.maximum(x1[i], x1[order[1:]])
        yy1 = torch.maximum(y1[i], y1[order[1:]])
        xx2 = torch.minimum(x2[i], x2[order[1:]])
        yy2 = torch.minimum(y2[i], y2[order[1:]])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = (iou <= iou_threshold).nonzero(as_tuple=True)[0]
        order = order[inds + 1]
        if top_k is not None and len(keep) >= top_k:
            break
    return boxes.new_tensor(keep, dtype=torch.long)
