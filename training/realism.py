"""Training-only patch critic. Reuses the real images already fetched for the DSM loss."""

import torch
from torch import nn
from torch.nn import functional as F


class Patch(nn.Module):
    def __init__(self, channels=40):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 3, 1, 1, padding_mode="replicate"),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.AvgPool2d(2),
            nn.Conv2d(channels, channels * 2, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels * 2, channels * 2, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.AvgPool2d(2),
            nn.Conv2d(channels * 2, channels * 2, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )
        self.projection = nn.Conv2d(2 * channels, 1, 1)
        self.detail = nn.Conv2d(channels, 1, 1)

    def forward(self, u):
        # Keep adversarial supervision local. Large scale pose is supervised separately.
        x = u.permute(0, 3, 1, 2)
        x = x + torch.randn_like(x) * 0.045
        early = self.encoder[:5](x)
        deep = self.encoder[5:](early)
        return self.detail(early), self.projection(deep)


class Adversarial:
    def __init__(self, dev):
        self.net = Patch().to(dev, memory_format=torch.channels_last)
        self.optim = torch.optim.Adam(
            self.net.parameters(),
            lr=0.0002,
            betas=(0.0, 0.95),
            capturable=dev.type == "cuda",
        )

    def __call__(self, generated, real):
        self.net.requires_grad_(True)
        self.optim.zero_grad(set_to_none=True)
        with torch.autocast(
            "cuda", torch.bfloat16, cache_enabled=False, enabled=real.is_cuda
        ):
            out = self.net(torch.cat([generated.detach(), real]))
            d = 0.0
            for q in out:
                fake, photo = q.float().chunk(2)
                d = (
                    d
                    + F.relu(1 + fake).mean()
                    + F.relu(1 - photo).mean()
                    + 0.03 * q.float().square().mean()
                )
        d.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optim.step()
        self.net.requires_grad_(False)
        with torch.autocast(
            "cuda", torch.bfloat16, cache_enabled=False, enabled=real.is_cuda
        ):
            a, b = self.net(generated)
        return -0.4 * a.float().mean() - 0.6 * b.float().mean()
