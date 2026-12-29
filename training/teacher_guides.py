"""Build the training guides for each of the three views of every class.
The manually initialized contours are fixed during distillation. The landmark
search can later change their coordinates. Photos are never used at inference.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import cifar
import sample
from mentor import Mentor

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "data" / "guides"

# A, B or C starts a region in the corresponding input channel. A pair of
# hex digits stores x and y. Subsequent unmarked vertices continue that path.
PROFILE = [
    "A08 13 48 78 32 52 a7 e6 f7 9a 5d 6a",
    "A18 45 95 e8 fb 1b B37 55 95 b7 B3b Bcb",
    "A0c 66 83 a3 f6 b6 aa 4a Bb5 B0e fc C98",
    "A3c 69 74 81 a3 d1 d6 a8 cd B3c 28 Ba5",
    "A38 88 b3 e5 b6 9a 4a B38 3e B99 ae Bb2",
    "A37 87 a4 e6 a9 49 B37 14 B49 4d B99 ac",
    "A2b 37 67 93 b3 d7 cb 5b Bb5 B78 59 C93",
    "A36 86 92 b1 e5 b6 8a 49 B36 3e Ba9 be",
    "A18 f8 bd 4d B82 86 C36 b6 b8 38 C74 B78",
    "A13 93 9a 1a Aa5 c5 e8 fa ab B3b Bcb Bb6",
]
FRONT = [
    "A79 1a 08 58 73 B49 B76 C69 C79 C78",
    "A2c 18 34 74 7b B37 35 75 77 C29",
    "A7b 4a 04 23 56 76 B79 B48 C69 C76",
    "A19 11 63 73 7d 4b B57 B79 C4a C6a",
    "A45 74 7c 5b B65 31 B54 12 B57 B7b",
    "A32 72 7d 4c 37 B22 28 B56 B78 C6a",
    "A19 34 54 66 76 7c B45 B38 79 C4a",
    "A73 41 46 5c 7e 7b B46 B6c C74 79",
    "A28 77 7e 4c C44 74 78 38 B66 B72",
    "A3c 32 72 7c B34 74 77 37 C49 B3d",
]
OTHER = [
    "A17 14 46 67 b7 f9 49 A69 4c 99 B88 Be8",
    "A1a 44 93 e7 eb 4c B38 54 94 b7 B4c Bcb",
    "A28 55 11 64 93 c1 a6 e6 b8 a9 7b 8e",
    "A3d 49 42 75 a4 b8 ea bc B98 Cbb C89 Ba8",
    "A26 86 99 ed af 78 39 B27 2e B88 7d Bcc",
    "A2c 66 74 a3 c7 f7 ca 9a 9d B75 87 B96",
    "A35 58 64 a4 c8 b9 ce 8c 59 3d B75 Ba5",
    "A36 96 b2 e3 f6 b5 89 49 B36 1b B99 de",
    "A1a fa ad 4d B72 79 C62 69 19 C83 d9 89",
    "A17 21 71 c3 e9 5c 1b B25 65 68 B4c Bba",
]


def positions(data):
    def word(s):
        return [
            0 if len(s) == 2 else " ABC".index(s[0]),
            int(s[-2], 16),
            int(s[-1], 16),
        ]

    return [[word(w) for w in line.split()] for line in data]


def fields(soft=False):
    if soft:
        raise ValueError("No soft hints in this model")
    paint = contour
    allmaps = []
    for m, rows in enumerate([PROFILE, FRONT, OTHER]):
        pts = positions(rows)
        assert all(len(x) == (12, 10, 12)[m] for x in pts), [len(x) for x in pts]
        pts = np.array(pts, dtype="float32")
        if m == 1:
            pts[:, :, 1] *= 7.5 / 7
        values = np.stack([paint(p) for p in pts])
        if m == 1:
            values = np.maximum(values, values[:, :, ::-1, :])
        allmaps.append(values)
    return np.stack(allmaps, axis=1).astype("float32")


def marks():
    def encode(data, width):
        t = np.array(positions(data))
        id, x, y = np.moveaxis(t, 2, 0)
        assert x.max() < (1 << (width - 6))
        packed = (id << (width - 2)) + (x << 4) + y
        bits = (packed[:, :, None] >> np.arange(width - 1, -1, -1)) & 1
        return bits.reshape(10, -1, 6) @ (1 << np.arange(5, -1, -1))

    return np.concatenate([encode(PROFILE, 10), encode(FRONT, 9), encode(OTHER, 10)], 1)


def contour(points):
    kind = points[:, 0]
    starts = np.flatnonzero(kind)
    vertices = 2 * points[:, 1:].astype(float) + 0.5
    ends = np.r_[starts[1:], len(points)] - 1
    nxt = np.arange(len(vertices)) + 1
    nxt[ends] = starts
    x, y = vertices.T[:, :, None, None]
    u, v = (vertices[nxt] - vertices).T[:, :, None, None]
    j, i = np.mgrid[:32, :32]
    dx, dy = i - x, j - y
    mix = ((u * dx + v * dy) / (u * u + v * v + 1e-12)).clip(0, 1)
    dist = np.minimum.reduceat(np.hypot(dx - mix * u, dy - mix * v), starts)
    cross = ((dy >= 0) != (dy >= v)) & (dx < dy * u / (v + 1e-12))
    inside = np.logical_xor.reduceat(cross, starts)
    width = np.choose((ends - starts).clip(0, 2), [1.52, 0.94, 0.24])[:, None, None]
    coverage = (width + np.where(inside, dist, -dist) + 0.5).clip(0, 1)
    return np.stack(
        [coverage[kind[starts] == c].max(0, initial=0) for c in (1, 2, 3)], 2
    )


# These training-only color priors do not appear in the sampler.
BASE = np.array(
    [
        [155, 199, 237],
        [174, 193, 196],
        [154, 195, 134],
        [90, 117, 121],
        [129, 177, 99],
        [124, 168, 173],
        [97, 135, 74],
        [136, 191, 154],
        [40, 117, 176],
        [152, 200, 226],
    ]
)
BODY = np.array(
    [
        [76, 87, 100],
        [183, 58, 37],
        [118, 73, 38],
        [240, 188, 122],
        [133, 70, 28],
        [173, 95, 48],
        [95, 171, 40],
        [120, 59, 23],
        [36, 44, 68],
        [218, 195, 149],
    ]
)


def guides(n=128):
    rng = np.random.default_rng(482706)
    x, y = cifar.load("train")
    maps = fields()
    guide = []
    for label, (side, front, other) in enumerate(maps):
        rows = []
        candidates = x[y == label].astype("f")
        v = candidates.mean(3)
        denom = v.std((1, 2)).clip(22)
        for mode, m in enumerate([side, front, other]):
            a, b, c = np.moveaxis(m, 2, 0)
            support = m.max(2)

            def average(mask, img):
                return np.einsum(
                    "ij,nijc->nc", mask, img, optimize=True
                ) / mask.sum().clip(0.1)

            rgb = average(a, candidates)
            bg = average(1 - support, candidates)
            dark = average(b, candidates)
            bright = average(c, candidates)
            edge = (
                np.abs(a - np.roll(a, 1, 0))
                + np.abs(a - np.roll(a, 1, 1))
                + np.abs(b - np.roll(b, 1, 0))
                + np.abs(b - np.roll(b, 1, 1))
            )
            grad = np.abs(v - np.roll(v, 1, 1)) + np.abs(v - np.roll(v, 1, 2))
            energy = average(edge, grad[..., None])[:, 0] / denom
            score = (
                0.48 * np.abs((rgb - bg).mean(1)) / denom
                + 0.68 * energy
                + 0.43 * (bg - dark).mean(1) / denom
            )
            if c.sum() > 0.5:
                score += 0.29 * (bright - bg).mean(1) / denom
            ids = score.argsort()[-n * 4 :]
            idx = rng.choice(ids, n, replace=False)
            batch = candidates[idx]
            center = rgb[idx]
            far = bg[idx]

            def smooth(q, count=3):
                q = np.copy(q)
                for k in range(count):
                    a = np.pad(q, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
                    q = (
                        4 * q
                        + a[:, :-2, 1:-1]
                        + a[:, 2:, 1:-1]
                        + a[:, 1:-1, :-2]
                        + a[:, 1:-1, 2:]
                    ) * 0.125
                return q

            low = smooth(batch, 18)
            variation = low - center[:, None, None]
            shade = variation.mean(3, keepdims=True)
            canvas = low * 0.6 + batch * 0.32 + far[:, None, None] * 0.08
            canvas = canvas * 0.61 + BASE[label] * 0.39
            fg = center[:, None, None] * 0.37 + BODY[label] * 0.63
            fg = fg + 0.28 * variation + 0.36 * shade + 0.22 * (batch - low)
            fg += rng.normal(0, 25, size=(n, 1, 1, 3))
            canvas += rng.normal(0, 13, size=(n, 1, 1, 3))
            variation = canvas * 0.12 + fg * 0.1
            ink = variation + 4 + 0.08 * dark[idx, None, None]
            shine = 194 + 0.25 * shade + variation * 0.35
            mid = canvas + (fg - canvas) * a[None, :, :, None]
            mid += (shine - mid) * (0.84 * c)[None, :, :, None]
            mid += (ink - mid) * (0.93 * b)[None, :, :, None]
            rows.append(mid)
        guide.append(rows)
    return np.rint(np.array(guide).clip(0, 255)).astype("uint8")


def save(folder, stem, images):
    sample.grid(images[:, :, :3].reshape(10, 9, 32, 32, 3), 2, 1).save(
        folder / (stem + ".png")
    )
    np.save(folder / (stem + ".npy"), images)


@torch.inference_mode()
def diffuse(source, teacher, levels, folder, tag, cfg=2.1):
    torch.manual_seed(6730122)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = (
        Mentor()
        .cuda()
        .to(memory_format=torch.channels_last)
        .eval()
        .requires_grad_(False)
    )
    model.load_state_dict(torch.load(teacher, map_location="cpu", weights_only=True))
    source = (
        torch.tensor(
            source.reshape(10, -1, 32, 32, 3), device="cuda", dtype=torch.float32
        )
        / 64
        - 2.0
    )
    y = torch.arange(10, device="cuda").repeat_interleave(16)
    labels = torch.cat([y, torch.full_like(y, 10)], 0)
    state = torch.zeros(160, 32, 32, 3, device="cuda")
    sigma = torch.ones(160, 1, 1, 1, device="cuda")

    def step():
        a, b = model(
            torch.cat([state, state]), torch.cat([sigma, sigma]), labels
        ).chunk(2)
        return a + cfg * (a - b)

    with torch.autocast("cuda", torch.bfloat16):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(4):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            denoised = step()
        t0 = time.time()
        for level in levels:
            images = []
            for q in source.split(16, dim=1):
                if Path("STOP").exists() or (folder / "STOP").exists():
                    raise SystemExit("STOP requested")
                start = torch.rand_like(sigma) * 0.35 * level + 0.8 * level
                x = q.flatten(0, 1) + start * torch.randn_like(state)
                scales = (torch.linspace(1, 0.22, 10).square()).tolist() + [0]
                for s, t in zip(scales, scales[1:]):
                    sigma.copy_(start * s)
                    state.copy_(x)
                    graph.replay()
                    x = denoised + (t / s) * (x - denoised)
                img = (
                    (x * 64 + 128).round().clamp(0, 255).byte().view(10, -1, 32, 32, 3)
                )
                images.append(img)
            data = torch.cat(images, 1).cpu().numpy()
            name = tag + str(round(level * 100))
            save(folder, name, data.reshape(10, 3, -1, 32, 32, 3))
            print(name, time.time() - t0, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    ap.add_argument("--teacher", type=Path, default=Path("mentor/teacher.pt"))
    args = ap.parse_args()
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.glob("*.npy")):
        raise FileExistsError("Use an empty output directory for the guides.")
    src = guides()
    save(folder, "source", src)
    diffuse(src, args.teacher, [0.64, 0.98, 1.31], folder, "tripod", cfg=2.1)


if __name__ == "__main__":
    main()
