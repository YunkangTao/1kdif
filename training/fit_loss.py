"""Distribution loss for candidate selection. Matches the features and kernels in train.Loss."""

import torch

import train


def features(x):
    n = len(x)
    r, g, b = x.float().unbind(-1)
    y = 0.30 * r + 0.59 * g + 0.11 * b
    yuv = torch.stack((y, r - y, b - y), -1)
    m = y.mean((1, 2))
    std = yuv.std((1, 2), unbiased=False)
    bands = yuv.reshape(n, 4, 8, 32, 3).mean((2, 3))
    ex = y.diff(dim=2).abs().reshape(n, 4, 8, 31).mean((2, 3))
    ey = y.diff(dim=1).abs()
    ey = torch.cat((ey, ey[:, -1:]), 1).reshape(n, 4, 8, 32).mean((2, 3))
    gray = y.reshape(n, 8, 4, 8, 4).mean((2, 4))
    contrast = (gray - m[:, None, None]) / (20 + std[:, 0, None, None])
    norm = torch.stack(
        [bands[:, :, 0] / 50, bands[:, :, 1] / 20, bands[:, :, 2] / 24], -1
    )
    std = torch.stack([std[:, 0] / 14, std[:, 1] / 8, std[:, 2] / 9], -1)
    colors = torch.cat([norm.flatten(1) * 0.65, std], dim=1)
    grad = gray.diff(dim=1).abs().mean((1, 2))
    detail = torch.cat([ex, ey, grad[:, None]], dim=1) / 10
    return colors, detail, contrast.flatten(1)


class Loss:
    def __init__(self, n, device):
        self.real = [
            torch.zeros((n, d), dtype=torch.float32, device=device) for d in (15, 9, 64)
        ]

    def set_target(self, imgs):
        for x, y in zip(self.real, train.features(imgs)):
            x.copy_(torch.from_numpy(y))

    def __call__(self, x, batch):
        result = 0.0
        for data, real, bw, weight in zip(
            features(x), self.real, [20, 8, 60], [1.0, 0.42, 0.6]
        ):
            data = data.reshape(batch, -1, real.size(1))
            a = data.square().sum(2, keepdim=True)
            ds = (a + a.transpose(1, 2) - 2 * (data @ data.transpose(1, 2))) / bw
            dc = (a + real.square().sum(1)[None, None, :] - 2 * (data @ real.T)) / bw
            for scale in (0.6, 2):
                result += weight * (
                    (-scale * ds).exp().mean((1, 2))
                    - 2 * (-scale * dc).exp().mean((1, 2))
                )
        return result
