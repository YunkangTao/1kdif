"""Cluster training palettes and minimize multiscale MMD on fixed noise using the CPU."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import cifar
from sample import (
    CLASSES,
    LENS,
    WIDTHS,
    YUV_BIAS,
    YUV_SCALE,
    decode,
    draw,
    latent,
    read,
    render,
)
from sketches import DESIGN, parse


def encode(models):
    """Three color scales, then a 3-byte header, 27 palette bytes and shapes per class."""
    out = bytearray(map(int, models[0][3]))
    for parts, cols, state, std in models:
        if len(parts) > 31 or len(parts) == 0 or not np.array_equal(std, models[0][3]):
            raise ValueError("invalid record")
        if cols.shape != (6, 3, 3) or cols.min() < 0 or cols.max() > 15:
            raise ValueError("palette out of range")
        header = 0
        for width, val in reversed(list(zip(WIDTHS, state))):
            if not 0 <= val < 1 << width:
                raise ValueError("scene parameter out of range")
            header = (header << width) | int(val)
        out.extend(((header << 5) | len(parts)).to_bytes(3, "little"))
        attr = 0
        for y, u, v in cols.reshape(-1, 3)[::-1]:
            attr = (attr << 12) | int(y + 16 * u + 256 * v)
        out.extend(attr.to_bytes(27, "little"))
        for code, points in parts:
            out.append(code)
            if LENS[code & 15] != len(points) or points.min() < 0 or points.max() > 15:
                raise ValueError("invalid sketch")
            out.extend(int(x * 16 + y) for x, y in points)
    if len(out) != 1024:
        raise ValueError(f"expected 1024 bytes, got {len(out)}")
    return bytes(out)


def rgb2yuv(rgb):
    y = 0.30 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    return np.stack([y, rgb[..., 0] - y, rgb[..., 2] - y], -1)


def init(x, i):
    """Estimate upper, lower and subject colors. Initialize Lloyd clustering by luminance quantiles."""
    parts = parse(DESIGN[i])
    yuv = rgb2yuv(x.astype("f"))
    y = yuv[..., 0]
    ratio = np.mean(
        [
            np.abs(np.diff(f, axis=1)).mean() / np.abs(np.diff(f, axis=2)).mean()
            for f in (y[:, :7], y[:, -6:])
        ]
    )
    anisotropy = round(np.clip((ratio - 1) * 10, 0, 7))
    top = yuv[:, :6].mean((1, 2))
    bottom = yuv[:, -5:].mean((1, 2))
    fg = (draw(parts) != 8).reshape(32, 4, 32, 4).mean((1, 3))
    # Use soft foreground masks and give more weight to chromatic pixels.
    fg = fg / fg.sum()
    chroma = np.linalg.norm(yuv[..., 1:], axis=3)
    weight = fg[None] * (0.5 + chroma / 24)
    obj = (weight[..., None] * yuv).sum((1, 2)) / weight.sum((1, 2))[:, None]
    features = np.stack([top, bottom, obj], 1).reshape(-1, 9)
    scale = np.array([32, 15, 17, 29, 14, 16, 32, 13, 15])
    feat = features / scale
    ix = np.argsort(feat[:, 0])
    centers = feat[ix[np.arange(1, 12, 2) * len(ix) // 12]]
    for _ in range(40):
        labels = ((feat[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        centers = np.stack([feat[labels == j].mean(0) for j in range(6)])
    colors = (centers * scale).reshape(6, 3, 3)
    var = ((features.reshape(-1, 3, 3) - colors[labels]) ** 2).mean((0, 1))
    colors[..., [1, 2]] *= 1.34
    colors = np.round(colors / YUV_SCALE + YUV_BIAS).clip(0, 15).astype(int)
    return parts, colors, np.array([10, 2, 2, 1, 3, anisotropy, 1]), var


def avg_pool(y, size):
    k = 32 // size
    return y.reshape(-1, size, k, size, k).mean((2, 4))


def features(x):
    """Regional colors, gradients in horizontal bands and a coarse luminance profile."""
    yuv = rgb2yuv(x.astype("f"))
    y = yuv[..., 0].copy()
    n = len(y)
    m = yuv.mean((1, 2))
    std = yuv.std((1, 2))
    bands = yuv.reshape(n, 4, 8, 32, 3).mean((2, 3))
    energy_x = np.abs(np.diff(y, axis=2)).reshape(n, 4, 8, 31).mean((2, 3))
    energy_y = np.abs(np.diff(y, axis=1))
    energy_y = (
        np.pad(energy_y, ((0, 0), (0, 1), (0, 0)), mode="edge")
        .reshape(n, 4, 8, 32)
        .mean((2, 3))
    )
    gray = avg_pool(y, 8)
    contrast = (gray - m[:, None, None, 0]) / (20 + std[:, None, None, 0])
    f = bands / np.array([50, 20, 24], "f")
    color = np.concatenate(
        [f.reshape(n, -1) * 0.65, std / np.array([14, 8, 9], "f")], axis=1
    )
    change = np.abs(np.diff(gray, axis=1)).mean((1, 2))
    detail = np.column_stack([energy_x, energy_y, change]) / 10
    return tuple(t.astype("f") for t in (color, detail, contrast.reshape(n, -1)))


class Loss:
    """Two-bandwidth MMD squared. Omit the constant real-to-real term during search."""

    def __init__(self, x):
        self.real = features(x)
        self.norm = [(a * a).sum(1) for a in self.real]

    def __call__(self, imgs):
        out = []
        for a, b, d, bw in zip(features(imgs), self.real, self.norm, [20, 8, 60]):
            n = (a * a).sum(1)[:, None]
            ds = (n + n.T - 2 * (a @ a.T)) / bw
            dc = (n + d[None] - 2 * (a @ b.T)) / bw
            v = sum(
                np.exp(-ds * m).mean(dtype="d") - 2 * np.exp(-dc * m).mean(dtype="d")
                for m in (0.6, 2)
            )
            out.append(v)
        return out[0] + 0.42 * out[1] + 0.6 * out[2]


def search_scene(config, order, score):
    best = score()
    for j in order:
        choice = config[j]
        for v in range(1 << WIDTHS[j]):
            if v == choice:
                continue
            config[j] = v
            value = score()
            if value < best:
                choice, best = v, value
        config[j] = choice
    return best


def valid_edit(op, pts, anchor):
    """Keep geometry nondegenerate and pin dots used for eyes and other small details."""
    if op in (13, 15):
        return False
    if op < 2:
        return np.all(np.ptp(pts, 0) >= 0.6 * np.ptp(anchor, 0))
    if op >= 10:
        return np.all(np.any(np.diff(pts, axis=0), axis=1))

    def area(points):
        u, v = points.T
        return abs(u @ np.roll(v, 1) - v @ np.roll(u, 1))

    return area(pts) >= 0.64 * area(anchor)


def fit_shape(parts, state, loss, rng):
    origin = draw(parts)
    indices = [(p, j) for p, (_, pts) in enumerate(parts) for j in range(len(pts))]
    anchor = [pts.copy() for _, pts in parts]
    best = loss(render(parts, state))
    for _ in range(2):
        old = best
        for k in rng.permutation(len(indices)):
            p, j = indices[k]
            m, pts = parts[p]
            src = anchor[p][j]
            best_pt = pts[j].copy()
            if (m & 15) in (13, 15):
                continue
            for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                target = src + [dx, dy]
                if (
                    np.array_equal(target, best_pt)
                    or target.min() < 0
                    or target.max() > 15
                ):
                    continue
                pts[j] = target
                if not valid_edit(m & 15, pts, anchor[p]):
                    continue
                diff = (draw(parts) != origin).mean()
                if diff > 0.12:
                    continue
                penalty = sum(
                    ((item[1] - a) ** 2).sum() for item, a in zip(parts, anchor)
                )
                score = loss(render(parts, state)) + 1.75 * diff + 0.004 * penalty
                if score < best - 1e-7:
                    best_pt, best = target, score
            pts[j] = best_pt
        if old == best:
            break
    return sum(
        int(np.any(pts != a, axis=1).sum()) for (_, pts), a in zip(parts, anchor)
    )


def optimize(x, i, model, seed):
    parts, colors, config, std = model
    rng = np.random.default_rng(seed + i)
    loss = Loss(x)
    start = config.copy()
    center = colors.copy()

    def latent_batch():
        # All candidates in this class share the same 80 initial noise vectors.
        return latent(80, seed + i, colors, std)

    def scene_score():
        prior = (config - start) ** 2 @ [0.004, 0.008, 0.008, 0.006, 0.008, 0.02, 0.002]
        return loss(render(parts, decode(z, config, std))) + prior

    z = latent_batch()
    before = scene_score()
    for _ in range(2):
        best = search_scene(config, [1, 2, 3, 4, 0, 5, 6], scene_score)
    for _ in range(2):
        for k in rng.permutation(colors.size):
            original = choice = colors.flat[k]
            for step in (1, -1):
                value = original + step
                if not 0 <= value < 16:
                    continue
                colors.flat[k] = value
                z = latent_batch()
                score = scene_score() + 0.0005 * ((colors - center) ** 2).sum()
                if score < best:
                    choice, best = value, score
            colors.flat[k] = choice

    z = latent_batch()
    search_scene(config, range(len(config)), scene_score)
    state = decode(z, config, std)
    moved = fit_shape(parts, state, loss, rng)
    after = loss(render(parts, state))
    stats = {
        "label": CLASSES[i],
        "loss_before": float(before),
        "loss_after": float(after),
        "moved_points": moved,
        "changed_colors": int(np.count_nonzero(colors != center)),
        "config": config.tolist(),
    }
    print(CLASSES[i], f"{before:.5f} -> {after:.5f}", flush=True)
    return (parts, colors, config, std), stats


def train(workers, seed):
    images, labels = cifar.load("train")
    x = images[np.argsort(labels, kind="stable")].reshape(10, 5000, 32, 32, 3)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        drafts = list(pool.map(init, x, range(10)))
        std = np.sqrt(np.mean([item[3] for item in drafts], 0)).round().astype("f")
        initial = [(p, c, q, std) for p, c, q, _ in drafts]
        results = list(pool.map(optimize, x, range(10), initial, [seed] * 10))
    models, stats = zip(*results)
    raw = encode(models)
    if encode(read(raw)) != raw:
        raise ValueError("packing error")
    return raw, {
        "seed": seed,
        "train_count": len(labels),
        "noise_per_class": 80,
        "std": std.tolist(),
        "classes": stats,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 11))
    parser.add_argument("--out", type=Path, default=Path("retrained.bin"))
    args = parser.parse_args()
    raw, report = train(args.workers, args.seed)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes(raw)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.out, report["bytes"], "B", report["sha256"])


if __name__ == "__main__":
    main()
