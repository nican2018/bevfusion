import torch

from cooperception.pipeline import CooperativePerceptionPipeline


def main():
    num_agents = 3
    points = [torch.randn(2048, 3) for _ in range(num_agents)]
    images = [torch.randn(3, 224, 224) for _ in range(num_agents)]
    agent_ids = list(range(num_agents))

    pipe = CooperativePerceptionPipeline(device="cpu")
    outputs = pipe.run(points, images, agent_ids)

    for a, out in outputs.items():
        print(f"Agent {a}: boxes={tuple(out.boxes.shape)} scores={tuple(out.scores.shape)} labels={tuple(out.labels.shape)}")


if __name__ == "__main__":
    main()
