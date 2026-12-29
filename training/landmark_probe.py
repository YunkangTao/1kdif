"""Fit a training-only ridge head for the landmark search.
Uses a local DINOv3 ViT-L/16 encoder and only CIFAR-10 training images.
DINOv2 is a separate, held-out evaluation pipeline.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import cifar


class Vision(nn.Module):
    def __init__(self, path):
        super().__init__()
        from transformers import DINOv3ViTModel

        self.net = (
            DINOv3ViTModel.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, x):
        x = ((x.float() / 255.0 - self.mean) / self.std).permute(0, 3, 1, 2)
        x = F.interpolate(x, 128, mode="bicubic", align_corners=False)
        f = self.net(pixel_values=x.bfloat16().contiguous(), return_dict=False)[
            0
        ].float()
        out = torch.cat([f[:, 0], f[:, 5:].mean(1)], 1)
        return out


@torch.inference_mode()
def features(encoder, images):
    model = Vision(encoder).cuda()
    n = 256
    x = torch.zeros(n, 32, 32, 3, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            model(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(x)
    data = torch.as_tensor(images, device="cuda")
    result = []
    for i, block in enumerate(data.split(n)):
        if i % 20 == 0:
            print("Training rows", i * n, flush=True)
            if Path("STOP").exists():
                raise SystemExit("STOP requested")
        x[: len(block)].copy_(block)
        graph.replay()
        result.append(output[: len(block)].clone())
    return torch.cat(result).half().cpu().float()


def solve(features, labels):
    f = features.float()
    if len(f) != 50000 or len(labels) != len(f):
        raise ValueError("Expected exactly the 50,000 training images")
    mean = f.mean(0)
    std = f.std(0).clamp_min(0.05)
    z = (f - mean) / std
    ids = np.stack([np.flatnonzero(labels == i) for i in range(10)])
    centers = F.normalize(F.normalize(z)[ids].mean(1))
    y = F.one_hot(torch.from_numpy(labels).long(), 10).float()
    gram = z.T @ z
    weight = torch.linalg.solve(gram + torch.eye(gram.shape[0]) * 4500, z.T @ y)
    return dict(mean=mean, std=std, centers=centers, weight=weight)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--encoder",
        type=Path,
        required=True,
        help="Local DINOv3 ViT-L/16 model directory",
    )
    p.add_argument("--out", type=Path, default=Path("landmark-probe.pt"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    images, labels = cifar.load("train")
    torch.set_num_threads(4)
    torch.manual_seed(1254)
    x = features(args.encoder, images)
    torch.set_num_threads(8)
    reg = solve(x, labels)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(reg, args.out)


if __name__ == "__main__":
    main()
