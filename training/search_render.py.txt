"""Batch renderer for candidate search. Final scores use sample.py with the saved weights."""

import numpy as np
import torch
import torch.nn.functional as F

import sample


def draw_batch(z, tiles, colors, cfg, std):
    """Use the same noise for every candidate and flatten both axes into one batch."""
    batch, n = len(tiles), len(z)
    scale = std.repeat(3)
    bias = torch.zeros_like(std)
    bias[0].fill_(128)
    bias = bias.repeat(3)
    mu = colors.reshape(batch, 6, 9) / scale - bias / scale
    z = z[None].expand(batch, -1, -1)
    x = z[:, :, :9] * sample.STEPS[0]
    for s, t in zip(sample.STEPS, sample.STEPS[1:]):
        var = 1 + s * s
        logits = (x @ mu.transpose(1, 2) - 0.5 * mu.square().sum(-1)[:, None]) / var
        x = x + s * (s - t) / var * (logits.softmax(-1) @ mu - x)
    y, u, v = (x.reshape(-1, 3, 3) * std).unbind(-1)
    u[:, 2] = 0.86 * u[:, 2] - 0.12 * (u[:, 0] + u[:, 1])
    v[:, 2] = 0.92 * v[:, 2] - 0.12 * (v[:, 0] + v[:, 1])
    v = 0.82 * v - 0.36 * u
    top, bottom, body = (
        torch.stack([y + u, y - 0.51 * u - 0.19 * v, y + v], -1) + 128
    ).unbind(1)
    body = body.clamp(38, 215)
    h, sky, ground, detail, jitter, aniso, cast = cfg.repeat_interleave(n, dim=0)[
        :, :, None, None
    ].unbind(1)
    # Dimensions after the first nine are independent of the candidate. Precompute them on CPU.
    r = z[:, :, 9:].reshape(batch * n, -1)
    a = r[:, :12, None, None].unbind(1)
    fields = r[:, 12:].split([16, 16, 25, 25, 81, 289, 1024], dim=1)
    fx, fy, cloud, wide, medium, fine, grain = [
        F.interpolate(
            field.reshape(batch * n, 1, d, d),
            size=(32, 32),
            mode="bilinear",
            align_corners=True,
        )[:, 0]
        for field, d in zip(fields, [4, 4, 5, 5, 9, 17, 32])
    ]
    axis = torch.arange(32, device=x.device, dtype=x.dtype) * 0.5 - 7.75
    x, y = a[0].sign() * axis, axis[:, None]
    amp = (jitter + 2) * 0.09
    u = (
        x * (1 + amp * (0.16 * a[1] + 0.12 * a[2]))
        + y * (0.135 * amp * a[3])
        + 0.9 * a[4]
        + fx * amp
    )
    v = (
        y * (1 + amp * (0.16 * a[1] + 0.12 * a[5]))
        - x * (0.1 * amp * a[3])
        + 0.78 * a[6]
        + fy * amp
    )
    tex = 0.8 * wide + 0.78 * medium + 0.73 * fine + 0.69 * grain
    line = (
        1.7 * wide.mean(2, True) + 2.5 * medium.mean(2, True) + 2.2 * fine.mean(2, True)
    )
    cut = 22 * torch.tanh(4 * (cloud + 0.42 * medium + 0.14 * grain))
    rough = tex * 15 + cut + 9 * cloud
    mix = aniso / 7
    upper = (1 - 0.55 * mix) * rough + mix * 13 * line
    lower = (1 - 0.8 * mix) * rough + mix * (21 * line + 10 * grain)
    level = y + 7.5 - h + 0.85 * a[7] + 0.045 * a[8] * x + (0.55 - 0.46 * mix) * cloud
    q = (0.5 + level * 0.95).clamp(0, 1).unsqueeze(-1)
    bg = (1 - q) * (
        top[:, None, None] + ((sky + 0.7) * 0.24 * upper + 2.5 * y).unsqueeze(-1)
    )
    bg += q * (
        bottom[:, None, None] + ((ground + 0.7) * 0.24 * lower - 0.85 * y).unsqueeze(-1)
    )
    bg += torch.stack([cloud, -0.35 * cloud, -cloud], -1) * 6
    paper = 255 * 0.79 + top * 0.19
    accent = torch.stack(
        [191 + 35 * r[:, 10], 76 + 50 * r[:, 10], 39 + 20 * r[:, 11]], 1
    )
    glass = torch.empty_like(std)
    for i, offset in enumerate((2, 10, 22)):
        glass[i].fill_(offset)
    palette = torch.stack(
        [
            0.08 * bottom,
            0.42 * body,
            body,
            body * 0.53 + paper * 0.47,
            paper,
            0.41 * top + glass,
            accent,
            body * 0.75,
            body * 0,
        ],
        1,
    )
    shade = (
        (tex * (6 + 5 * detail) + cloud * 11).flip(2) - 3.7 * v - 1.55 * u + a[9] * 9
    )
    fg = torch.zeros_like(bg)
    mask = torch.zeros_like(shade)
    keys = torch.arange(batch * n, device=x.device)[:, None, None]
    for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
        xi = ((u + 8) * 8 + dx).floor().long()
        yi = ((v + 8) * 8 + dy).floor().long()
        idx = torch.where(
            (xi < 0) | (xi >= 128) | (yi < 0) | (yi >= 128), 16384, yi * 128 + xi
        )
        mat = tiles.gather(1, idx.reshape(batch, -1)).view(batch * n, 32, 32).long()
        fg += palette[keys, mat] * 0.25
        mask += (mat != 8) * 0.25
    fg += (
        shade.unsqueeze(-1)
        * (0.13 + 0.87 * torch.minimum(fg, 255 - fg).clamp(0, 100) / 100)
        * mask.unsqueeze(-1)
    )
    dy, dx = torch.gradient(fg.mean(-1), dim=(1, 2))

    def shifts(t):
        b = F.pad(t, (1, 1, 1, 1), mode="replicate")
        return b[:, :-2, 1:-1], b[:, 2:, 1:-1], b[:, 1:-1, :-2], b[:, 1:-1, 2:]

    profile = mask
    for _ in range(3):
        l, m, c, d = shifts(profile)
        profile = 0.2 * (profile + l + m + c + d)
    ny, nx = torch.gradient(profile, dim=(1, 2))
    fg += ((0.28 * (dy + 0.5 * dx) + 42 * (ny + 0.55 * nx)) * mask).unsqueeze(-1)
    shadow = F.pad(mask[:, :-1], (0, 0, 1, 0))
    bg *= 1 - 0.23 * (cast * shadow).unsqueeze(-1)
    x = fg + (1 - mask).unsqueeze(-1) * bg
    x = x.permute(0, 3, 1, 2)
    for axis in (2, 3):
        lo = F.pad(x, (0, 0, 1, 1) if axis == 2 else (1, 1, 0, 0), mode="replicate")
        x = 0.84 * x + 0.08 * (lo.narrow(axis, 0, 32) + lo.narrow(axis, 2, 32))
    return x.permute(0, 2, 3, 1).clamp(0, 255).round().byte()


def noise(n, seed):
    z = np.random.default_rng(seed).standard_normal(
        (n, sample.LATENT_DIM), dtype=np.float32
    )
    x = z[:, 9:] * 16
    for s, t in zip(sample.STEPS, sample.STEPS[1:]):
        v = 1 + s * s
        x += s * (s - t) / v * (np.tanh(x / v) - x)
    z[:, 9:] = x / 1.55
    return z


def inputs(models):
    tiles = np.empty((len(models), 128**2 + 1), "u1")
    tiles[:, -1] = 8
    for row, (parts, *_) in zip(tiles, models):
        row[:-1] = sample.draw(parts).ravel()
    colors = np.stack([m[1] for m in models])
    cfg = np.stack([m[2] for m in models]).astype("f")
    colors = ((colors - sample.YUV_BIAS) * sample.YUV_SCALE).astype("f")
    return tiles, colors, cfg, models[0][-1]


if __name__ == "__main__":
    import sys

    torch.set_num_threads(4)
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    models = sample.read(sample.DEFAULT.read_bytes())
    ref = np.concatenate([sample.sample(models, i, 32, 253) for i in range(10)])
    actual = (
        draw_batch(
            *(
                torch.as_tensor(v, device=device)
                for v in (noise(32, 253), *inputs(models))
            )
        )
        .cpu()
        .numpy()
    )
    diff = np.abs(actual.astype(int) - ref)
    print(device, ref.shape, diff.max(), (diff != 0).sum(), diff.mean())
    assert diff.max() <= 1 and diff.mean() < 0.0005
