Cooperception: Distributed Cooperative Perception
=================================================

This package implements a reference pipeline for distributed cooperative perception with uncertainty-aware latent embeddings, following the provided algorithm.

Features
--------
- LiDAR and camera encoders producing modality features
- Cross-attention fusion into a latent embedding per agent
- Uncertainty estimation via entropy and feature disagreement
- Softmax weighting for global fusion across agents
- Detection heads (classification and bounding box regression)
- Simple NMS-based post-processing
- Demo script with synthetic data

Install
-------
```bash
pip install -e .
```

Usage
-----
```python
from cooperception.pipeline import CooperativePerceptionPipeline
import torch

num_agents = 3
points = [torch.randn(2000, 3) for _ in range(num_agents)]   # (N, xyz)
images = [torch.randn(3, 224, 224) for _ in range(num_agents)]
agent_ids = list(range(num_agents))

pipe = CooperativePerceptionPipeline(device="cpu")
outputs = pipe.run(points, images, agent_ids)

for a, out in outputs.items():
    print(a, out["boxes"].shape, out["scores"].shape, out["labels"].shape)
```

Notes
-----
- This is a compact, study-oriented implementation using synthetic data. Swap encoders and heads with task-specific models for real datasets.
- Uncertainty combines entropy and disagreement with a tunable alpha.
