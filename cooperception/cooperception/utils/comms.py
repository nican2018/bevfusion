from __future__ import annotations

from typing import Dict, List, Tuple

import torch


def simulate_broadcast(local_latents: Dict[int, torch.Tensor], uncertainties: Dict[int, torch.Tensor]) -> Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]:
    agent_ids = list(local_latents.keys())
    received: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {a: [] for a in agent_ids}
    for a in agent_ids:
        for b in agent_ids:
            if a == b:
                continue
            received[a].append((local_latents[b].detach(), uncertainties[b].detach()))
    return received
