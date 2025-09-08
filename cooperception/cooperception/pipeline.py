from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F

from .types import DetectionOutput, AgentOutputs
from .models.lidar_encoder import LiDAREncoder
from .models.camera_encoder import CameraEncoder
from .models.cross_attention import CrossAttention
from .models.uncertainty import LatentProjector, UncertaintyEstimator
from .models.heads import RegressionHead, ClassificationHead
from .utils.geometry import boxes3d_to_bev
from .utils.nms import nms_2d
from .utils.comms import simulate_broadcast


class CooperativePerceptionPipeline:
    def __init__(self, device: str = "cpu", feature_dim: int = 256, alpha: float = 0.5):
        self.device = torch.device(device)
        self.alpha = float(alpha)
        # Local modules
        self.lidar_encoder = LiDAREncoder(output_dim=feature_dim).to(self.device)
        self.camera_encoder = CameraEncoder(output_dim=feature_dim).to(self.device)
        self.cross_attention = CrossAttention(dim=feature_dim).to(self.device)
        self.latent_projector = LatentProjector(input_dim=feature_dim, latent_dim=feature_dim).to(self.device)
        self.uncertainty_estimator = UncertaintyEstimator(feature_dim=feature_dim).to(self.device)
        # Heads
        self.reg_head = RegressionHead(feature_dim=feature_dim).to(self.device)
        self.cls_head = ClassificationHead(feature_dim=feature_dim).to(self.device)

        for m in self.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    def modules(self):
        return [
            self.lidar_encoder,
            self.camera_encoder,
            self.cross_attention,
            self.latent_projector,
            self.uncertainty_estimator,
            self.reg_head,
            self.cls_head,
        ]

    @torch.no_grad()
    def run(self, lidar_points_list: List[torch.Tensor], images_list: List[torch.Tensor], agent_ids: List[int]) -> AgentOutputs:
        assert len(lidar_points_list) == len(images_list) == len(agent_ids)
        num_agents = len(agent_ids)

        # Local Fusion per agent
        lidar_feats: Dict[int, torch.Tensor] = {}
        camera_feats: Dict[int, torch.Tensor] = {}
        fused_feats: Dict[int, torch.Tensor] = {}
        latents: Dict[int, torch.Tensor] = {}
        uncertainties: Dict[int, torch.Tensor] = {}

        for i, agent in enumerate(agent_ids):
            lidar = lidar_points_list[i].to(self.device)
            image = images_list[i].to(self.device)
            f_lidar = self.lidar_encoder(lidar)
            f_cam = self.camera_encoder(image)
            f_fused = self.cross_attention(f_lidar, f_cam)
            z = self.latent_projector(f_fused)
            u = self.uncertainty_estimator(f_fused, f_lidar, f_cam, alpha=self.alpha)
            lidar_feats[agent] = f_lidar
            camera_feats[agent] = f_cam
            fused_feats[agent] = f_fused
            latents[agent] = z
            uncertainties[agent] = u

        # Simulate transmission and receiving
        received = simulate_broadcast(latents, uncertainties)

        # Global Fusion and Detection per agent
        outputs: AgentOutputs = {}
        for agent in agent_ids:
            incoming = received[agent]
            if len(incoming) == 0:
                global_feat = latents[agent]
            else:
                Z = torch.stack([z for z, _ in incoming], dim=0)  # (M, D)
                U = torch.stack([u for _, u in incoming], dim=0)  # (M,)
                weights = torch.softmax(-U, dim=0).unsqueeze(-1)  # (M, 1)
                global_feat = (weights * Z).sum(dim=0)  # (D,)

            # Detection heads
            box = self.reg_head(global_feat)
            logits = self.cls_head(global_feat)
            probs = torch.softmax(logits, dim=-1)
            score, label = probs.max(dim=-1)

            # For demo: make multiple hypotheses by jittering
            num_hyp = 5
            boxes = box.unsqueeze(0) + 0.1 * torch.randn(num_hyp, box.numel(), device=box.device)
            scores = (score * torch.ones(num_hyp, device=box.device)).clamp(0, 1)
            labels = (label * torch.ones(num_hyp, device=box.device, dtype=torch.long))

            # NMS on BEV projection
            bev = boxes3d_to_bev(boxes)
            keep = nms_2d(bev, scores, iou_threshold=0.5, top_k=20)
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]

            outputs[agent] = DetectionOutput(boxes=boxes, scores=scores, labels=labels)

        return outputs
