"""Fit the training-only conditional score network on the CIFAR-10 training split."""

import argparse, copy, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import cifar


class Block(nn.Module):
    def __init__(self, ni, no):
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, ni), nn.SiLU(), nn.Conv2d(ni, no, 3, padding=1)
        )
        self.norm = nn.GroupNorm(8, no, affine=False)
        self.cond = nn.Linear(192, 2 * no)
        self.last = nn.Conv2d(no, no, 3, padding=1)
        self.skip = nn.Identity() if ni == no else nn.Conv2d(ni, no, 1)

    def forward(self, x, code):
        h = self.norm(self.first(x))
        a, b = self.cond(code)[:, :, None, None].chunk(2, 1)
        h = F.silu(h * (a + 1) + b)
        return (self.skip(x) + self.last(h)) * 0.70710678


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        n, d, h, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .permute(0, 2, 3, 1)
            .reshape(n, h * w, 3, -1, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, h, w, d)
        return x + self.out(a.permute(0, 3, 1, 2))


class Mentor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.logspace(-1, 1.5, 32))
        self.embed = nn.Embedding(11, 64)
        self.time = nn.Sequential(
            nn.Linear(128, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU()
        )
        self.start = nn.Conv2d(3, 64, 3, padding=1)
        self.down1 = Block(64, 64)
        self.down2 = Block(64, 96)
        self.down3 = Block(96, 96)
        self.down4 = Block(96, 160)
        self.down5 = Block(160, 160)
        self.attend = Attention(160)
        self.center = Block(160, 160)
        self.up4 = Block(320, 160)
        self.up3 = Block(256, 96)
        self.up2 = Block(192, 96)
        self.up1 = Block(160, 64)
        self.up0 = Block(128, 64)
        self.out = nn.Sequential(
            nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 3, 3, padding=1)
        )

    def forward(self, x, s, label):
        # All tensors use the student's scale of 64 RGB levels per unit.
        c = s.square().add(1).rsqrt()
        phase = s.reshape(-1, 1).log() * self.freq
        embed = self.time(torch.cat([phase.cos(), phase.sin(), self.embed(label)], 1))
        y = (x * c).permute(0, 3, 1, 2)
        a = self.start(y)
        b = self.down1(a, embed)
        d = self.down2(F.avg_pool2d(b, 2), embed)
        e = self.down3(d, embed)
        f = self.down4(F.avg_pool2d(e, 2), embed)
        h = self.center(self.attend(self.down5(f, embed)), embed)

        def up(block, p, skip, scale=False):
            if scale:
                p = F.interpolate(p, scale_factor=2)
            return block(torch.cat((p, skip), 1), embed)

        h = up(self.up4, h, f)
        h = up(self.up3, h, e, True)
        h = up(self.up2, h, d)
        h = up(self.up1, h, b, True)
        h = up(self.up0, h, a)
        signal = self.out(h).permute(0, 2, 3, 1).float()
        return (y.permute(0, 2, 3, 1) + s * signal) * c


@torch.no_grad()
def check(net, folder, k):
    from sample import grid

    with torch.random.fork_rng(), torch.autocast("cuda", torch.bfloat16):
        torch.manual_seed(5003823)
        labels = torch.arange(10, device="cuda").repeat_interleave(6)
        sigmas = (torch.linspace(35 ** (1 / 6), 0.013 ** (1 / 6), 19) ** 6).tolist() + [
            0
        ]
        x = torch.randn(60, 32, 32, 3, device="cuda") * sigmas[0]

        def velocity(x, s):
            cond = net(
                torch.cat([x, x]),
                torch.full((120, 1, 1, 1), s, device="cuda"),
                torch.cat([labels, torch.full_like(labels, 10)]),
            )
            den, un = cond.chunk(2)
            return (x - den - 0.9 * (den - un)) / s

        for s, t in zip(sigmas, sigmas[1:]):
            v = velocity(x, s)
            est = x + (t - s) * v
            x = x + (t - s) * (v + velocity(est, t)) * 0.5 if t else est
        rgb = (x * 64 + 128).round().clamp(0, 255).byte().reshape(10, 6, 32, 32, 3)
        grid(rgb.cpu().numpy(), 2, 0).save(folder / f"sample{k}.png")


def fit(args):
    torch.manual_seed(902102)
    torch.backends.cuda.matmul.allow_tf32 = True
    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "teacher.pt").exists():
        raise FileExistsError(
            "The teacher exists. Choose a fresh --folder for a new run."
        )
    images, labels = cifar.load("train")
    x = torch.tensor(images, device="cuda").float() / 64 - 2
    y = torch.tensor(labels, device="cuda").long()
    model = Mentor().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    lr = torch.tensor(1e-4, device="cuda")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01,
        betas=(0.9, 0.99),
        fused=True,
        capturable=True,
    )
    start = time.time()
    print("Parameters", sum(p.numel() for p in model.parameters()))
    n = args.batch
    decay = torch.tensor(0.05, device="cuda")

    @torch.no_grad()
    def average():
        for p, q in zip(ema.parameters(), model.parameters()):
            p.lerp_(q, decay)

    def update():
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(x), (n,), device="cuda")
        real = x[idx]
        real = torch.where(
            torch.rand(n, 1, 1, 1, device="cuda") < 0.5, real, real.flip(2)
        )
        label = torch.where(torch.rand(n, device="cuda") < 0.15, 10, y[idx])
        s = torch.exp(torch.randn(n, 1, 1, 1, device="cuda") * 1.3 - 0.45)
        noise = torch.randn_like(real)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            pred = model(real + s * noise, s, label)
            loss = ((pred - real).square() * (1 + 1 / s.square())).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        average()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = update()
    print("Warmup", time.time() - start)
    start = time.time()
    for k in range(1, args.steps + 1):
        if k % 50 == 1:
            if Path("STOP").exists() or (folder / "STOP").exists():
                break
            eta = (
                3e-4
                * min(1, (k + 100) / 600)
                * (0.12 + 0.88 * math.cos(k / args.steps * math.pi / 2) ** 2)
            )
            lr.fill_(eta)
            decay.fill_(max(0.002, 3 / (k + 30)))
        graph.replay()
        if k in [50, 200] or k % 500 == 0 or k == args.steps:
            print(
                k,
                round(loss.item(), 6),
                round(time.time() - start, 1),
                "s",
                round(k * n / (time.time() - start)),
                "img/s",
                flush=True,
            )
        if k == 500 or k % 2500 == 0 or k == args.steps:
            torch.save(ema.state_dict(), folder / "partial")
            (folder / "partial").replace(folder / "teacher.pt")
            check(ema, folder, k)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=25000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--folder", default="mentor")
    fit(p.parse_args())
