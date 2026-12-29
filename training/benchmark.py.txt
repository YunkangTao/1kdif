"""Shared CIFAR-10 ResNet-18 training helper."""

import hashlib
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "data" / "eval"
RESNET = EVAL / "resnet18_cifar10.bin"
RESNET_HASH = "f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resnet(device="cpu", path=RESNET):
    from torchvision.models import resnet18

    if sha(path) != RESNET_HASH:
        raise ValueError("ResNet-18 checkpoint mismatch")
    model = resnet18(num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device)
    std = torch.tensor([0.2023, 0.1994, 0.2010], device=device)

    def predict(nhwc):
        x = torch.as_tensor(nhwc, device=device).float() / 255
        return model(x.sub_(mean).div_(std).permute(0, 3, 1, 2))

    return predict
