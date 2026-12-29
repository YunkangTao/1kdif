"""Frozen train-time ResNet-18 features and moments. No classifier is exported."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
import cifar, benchmark


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        assert benchmark.sha(benchmark.RESNET) == benchmark.RESNET_HASH
        net = resnet18(num_classes=10)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.load_state_dict(
            torch.load(benchmark.RESNET, weights_only=True, map_location="cpu")
        )
        self.net = (
            net.eval().requires_grad_(False).to(memory_format=torch.channels_last)
        )
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]))
        self.register_buffer("std", torch.tensor([0.2023, 0.1994, 0.201]))

    def forward(self, x):
        net = self.net
        x = ((x * 64 + 128) / 255 - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        feat = []
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, cache_enabled=False
        ):
            h = net.relu(net.bn1(net.conv1(x)))
            for layer in [net.layer1, net.layer2, net.layer3, net.layer4]:
                h = layer(h)
                feat.append(h.mean((2, 3)).float())
            logits = net.fc(feat[-1]).float()
        return logits, torch.cat(feat, 1)


def stats(x):
    mean = x.mean((1, 2))
    std = x.std((1, 2))
    g = x.mean(3)

    def edge(d):
        return torch.stack(
            [d.abs().mean((1, 2)), (d.square().mean((1, 2)) + 1e-7).sqrt()], 1
        )

    return torch.cat(
        [mean, std, edge(g[:, 1:] - g[:, :-1]), edge(g[:, :, 1:] - g[:, :, :-1])], 1
    )


def setup(dev, teacher):
    im, labels = cifar.load("train")
    ids = np.argsort(labels, kind="stable")
    x = (torch.tensor(im[ids], device=dev).float() - 128) / 64
    path = Path(cifar.ARCHIVE).parent / "targets-direct.pt"
    if not path.is_file():
        with torch.no_grad():
            feats = torch.cat([teacher(block)[1] for block in x.split(512)], 0)
            summary = torch.cat([stats(block) for block in x.split(1024)], 0)
            # Concurrent training processes can share the same completed cache.
            import os

            tmp = path.with_suffix(f".{os.getpid()}.part")
            torch.save((feats.cpu(), summary.cpu()), tmp)
            tmp.replace(path)
    feats, summary = torch.load(path, map_location=dev, weights_only=True)
    return x, feats.view(10, 5000, -1), summary.view(10, 5000, -1)


def moments(real):
    mu = real.mean(1)
    sig = real.std(1)
    scale = real.flatten(0, 1).std(0).clamp_min(0.05)
    return mu, sig, scale


def match(x, target):
    mu, sig, scale = target
    x = x.reshape(10, -1, x.shape[1])
    center = ((x.mean(1) - mu) / scale).square().mean()
    spread = (((x.var(1) + 1e-6).sqrt() - sig) / scale).square().mean()
    return center, spread
