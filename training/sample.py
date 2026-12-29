"""CIFAR-10 latent diffusion using NumPy, Pillow and 1,024 bytes of weights."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
LENS = [2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 4, 1, 2, 1]
SIZE = 128
STEPS = (16, 8, 4, 2, 1, 0.5, 0.25, 0.125, 0)
YUV_SCALE = np.array([17, 8, 8])
YUV_BIAS = np.array([0, 7, 8])
WIDTHS = [4, 3, 3, 2, 3, 3, 1]

DEFAULT = Path(__file__).with_name("cifar1k.bin")
LATENT_DIM = 9 + 12 + 2 * 4**2 + 2 * 5**2 + 9**2 + 17**2 + 32**2


def read(raw):
    """Read each palette, scene header and variable-length list of shapes."""
    if len(raw) != 1024:
        raise ValueError("expected exactly 1024 bytes")
    try:
        return _unpack(raw)
    except IndexError as exc:
        raise ValueError("truncated record") from exc


def _unpack(raw):
    out = []
    p = 3
    std = np.array(list(raw[:3]), dtype="f")
    if np.any(std == 0):
        raise ValueError("zero latent std")
    for _ in range(10):
        header = int.from_bytes(raw[p : p + 3], "little")
        style = int.from_bytes(raw[p + 3 : p + 30], "little")
        p += 30
        colors = []
        for _ in range(18):
            colors.append([style & 15, style >> 4 & 15, style >> 8 & 15])
            style >>= 12
        count = header & 31
        if not count:
            raise ValueError("empty class")
        header >>= 5
        cfg = []
        for width in WIDTHS:
            cfg.append(header & ((1 << width) - 1))
            header >>= width
        parts = []
        for _ in range(count):
            m = raw[p]
            p += 1
            pts = []
            for _ in range(LENS[m & 15]):
                pts.append([raw[p] >> 4, raw[p] & 15])
                p += 1
            parts.append((m, np.array(pts)))
        out.append((parts, np.array(colors).reshape(6, 3, 3), np.array(cfg), std))
    if p != len(raw):
        raise ValueError("invalid model length")
    return out


def diffuse(noise, colors, std):
    """VE-DDIM with a six-component color mixture and a symmetric two-mode prior."""
    scale = np.tile(std, 3)
    mu = ((colors - YUV_BIAS) * YUV_SCALE).reshape(6, 9).astype("f") / scale
    mu -= np.tile(np.array([128, 0, 0], "f"), 3) / scale
    x = noise * (STEPS[0])
    for s, t in itertools.pairwise(STEPS):
        v = 1 + s * s
        logits = (x[:, :9] @ mu.T - 0.5 * (mu * mu).sum(1)) / v
        w = np.exp(logits - logits.max(1, keepdims=True))
        center = np.tanh(x / v)
        center[:, :9] = (w / w.sum(1, keepdims=True)) @ mu
        x += (s * (s - t) / v) * (center - x)
    return x


def draw(parts):
    """Rasterize materials. The tag packs a material, a mirror bit and an operation."""
    k = SIZE // 16
    pic = Image.new("L", (SIZE, SIZE), 8)
    pen = ImageDraw.Draw(pic)
    for m, points in parts:
        for flip in range(1 + (m >> 4 & 1)):
            pts = [
                (int((15 - x if flip else x) * k + k // 2), int(y * k + k // 2))
                for x, y in points
            ]
            col = m >> 5
            op = m & 15
            if op < 2:
                (x, y), (u, v) = pts
                box = (
                    min(x, u) - k // 2,
                    min(y, v) - k // 2,
                    max(x, u) + k // 2 - 1,
                    max(y, v) + k // 2 - 1,
                )
                if op == 0:
                    pen.ellipse(box, col)
                else:
                    pen.rectangle(box, col)
            elif op <= 9:
                pen.polygon(pts, col)
            elif op <= 12:
                pen.line(pts, col, width=k // 2 + 1, joint="curve")
            elif op == 14:
                pen.line(pts, col, width=3, joint="curve")
            elif op == 15:
                x, y = pts[0]
                pen.ellipse((x - 3, y - 3, x + 2, y + 2), col)
            else:
                for x, y in pts:
                    pen.ellipse((x - 5, y - 5, x + 4, y + 4), col)
    return np.asarray(pic)


def resize(grid):
    """Resize N fields of shape K by K with bilinear interpolation."""
    x = np.linspace(0, grid.shape[1] - 1, 32, dtype="f")
    a = x.astype(int)
    b = np.minimum(a + 1, grid.shape[1] - 1)
    f = x - a.astype("f")
    tmp = grid[:, :, a] * (1 - f) + grid[:, :, b] * f
    return tmp[:, a, :] * (1 - f[:, None]) + tmp[:, b, :] * f[:, None]


def latent(n, seed, colors, std):
    noise = np.random.default_rng(seed).standard_normal(
        (n, LATENT_DIM), dtype=np.float32
    )
    return diffuse(noise, colors, std)


def decode(z, config, std):
    """Decode colors, warps, light and background. Only the input latent is random."""
    n = len(z)
    h, sky, ground, detail, jitter, aniso, cast = map(int, config)
    yuv = z[:, :9].reshape(n, 3, 3) * std
    Y, U, V = yuv.transpose(2, 0, 1)
    U[:, 2] = 0.86 * U[:, 2] - 0.12 * (U[:, 0] + U[:, 1])
    V[:, 2] = 0.92 * V[:, 2] - 0.12 * (V[:, 0] + V[:, 1])
    V = 0.82 * V - 0.36 * U
    rgb = np.stack([Y + U, Y - 0.51 * U - 0.19 * V, Y + V], axis=-1) + 128
    top, bottom, body = rgb.transpose(1, 0, 2)
    body = body.clip(38, 215)
    z = z[:, 9:] / 1.55
    a = z[:, :12].T[:, :, None, None]
    z = z[:, 12:]

    def field(d):
        nonlocal z
        r, z = z[:, : d * d], z[:, d * d :]
        return resize(r.reshape(n, d, d))

    yy, xx = np.mgrid[-15.5:16, -15.5:16].astype("f") * 0.5
    x = np.sign(a[0]) * xx
    y = yy
    amp = (jitter + 2) * 0.09
    u = (
        x * (1 + amp * (0.16 * a[1] + 0.12 * a[2]))
        + y * (0.135 * amp * a[3])
        + 0.9 * a[4]
        + field(4) * amp
    )
    v = (
        y * (1 + amp * (0.16 * a[1] + 0.12 * a[5]))
        - x * (0.10 * amp * a[3])
        + 0.78 * a[6]
        + field(4) * amp
    )
    # Sample four subpixels. Use the background outside the material map.
    i = []
    for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
        xi = np.floor((u + 8) * 8 + dx).astype("i")
        yi = np.floor((v + 8) * 8 + dy).astype("i")
        i.append(
            np.where(
                (xi < 0) | (xi >= SIZE) | (yi < 0) | (yi >= SIZE), -1, yi * SIZE + xi
            )
        )
    cloud = field(5)
    wide, medium, fine, grain = [field(k) for k in (5, 9, 17, 32)]
    tex = 0.8 * wide + 0.78 * medium + 0.73 * fine + 0.69 * grain
    # Mix in horizontal textures and split the scene along the horizon.
    line = (
        1.7 * wide.mean(2, keepdims=True)
        + 2.5 * medium.mean(2, keepdims=True)
        + 2.2 * fine.mean(2, keepdims=True)
    )
    cut = 22 * np.tanh(4 * (cloud + 0.42 * medium + 0.14 * grain))
    rough = tex * 15 + cut + 9 * cloud
    mix = aniso / 7
    upper = (1 - 0.55 * mix) * rough + mix * 13 * line
    lower = (1 - 0.8 * mix) * rough + mix * (21 * line + 10 * grain)
    level = yy + 7.5 - h + 0.85 * a[7] + 0.045 * a[8] * x + (0.55 - 0.46 * mix) * cloud
    horizon = (0.5 + level * 0.95).clip(0, 1)[..., None]
    bg = (1 - horizon) * (
        top[:, None, None, :] + ((sky + 0.7) * 0.24 * upper + 2.5 * yy)[..., None]
    )
    bg += horizon * (
        bottom[:, None, None, :]
        + ((ground + 0.7) * 0.24 * lower - 0.85 * yy)[..., None]
    )
    bg += np.stack([cloud, -0.35 * cloud, -cloud], -1) * 6
    paper = 255 * 0.79 + top * 0.19
    ink = 0.08 * bottom
    accent = np.stack(
        [191 + 35 * a[10, :, 0, 0], 76 + 50 * a[10, :, 0, 0], 39 + 20 * a[11, :, 0, 0]],
        1,
    )
    palette = np.stack(
        [
            ink,
            0.42 * body,
            body,
            body * 0.53 + paper * 0.47,
            paper,
            0.41 * top + [2, 10, 22],
            accent,
            body * 0.75,
            0 * body,
        ],
        1,
    ).astype("f")
    shade = (
        (tex * (6 + 5 * detail) + cloud * 11)[:, :, ::-1]
        + (-3.7 * v - 1.55 * u)
        + a[9] * 9
    )
    return i, palette, bg.astype("f"), shade.astype("f"), cast


def render(parts, state):
    i, palette, bg, shade, cast = state
    tile = np.append(draw(parts).ravel(), np.uint8(8))
    key = np.arange(len(palette))[:, None, None]
    fg = np.zeros_like(bg)
    mask = np.zeros_like(shade)
    for idx in i:
        mat = tile[idx]
        fg += palette[key, mat] * 0.25
        mask += (mat != 8) * np.float32(0.25)
    fg += (
        shade[..., None]
        * (0.13 + 0.87 * np.minimum(fg, 255 - fg).clip(0, 100) / 100)
        * mask[..., None]
    )
    light = fg.mean(-1)
    dy, dx = np.gradient(light, axis=(1, 2))
    # Estimate surface orientation from the smoothed silhouette and add side lighting.
    p = np.arange(32)
    lo, hi = np.maximum(p - 1, 0), np.minimum(p + 1, 31)
    profile = mask
    for _ in range(3):
        profile = 0.2 * (
            profile
            + profile[:, lo]
            + profile[:, hi]
            + profile[:, :, lo]
            + profile[:, :, hi]
        )
    ny, nx = np.gradient(profile, axis=(1, 2))
    fg += (0.28 * (dy + 0.5 * dx) + 42 * (ny + 0.55 * nx))[..., None] * mask[..., None]
    if cast:
        sh = np.roll(mask, 1, axis=1)
        sh[:, 0] = 0
        bg = bg * (1 - 0.23 * sh[..., None])
    x = fg + (1 - mask[..., None]) * bg
    for ax in (1, 2):
        shift = np.arange(32)
        x = 0.84 * x + 0.08 * (
            x.take(np.maximum(0, shift - 1), ax) + x.take(np.minimum(31, shift + 1), ax)
        )
    return x.clip(0, 255).round().astype("uint8")


def sample(weights, label, n, seed):
    if not 0 <= label < 10 or n < 1:
        raise ValueError("label must be 0..9, n must be positive")
    parts, colors, config, std = weights[label]
    return render(parts, decode(latent(n, seed, colors, std), config, std))


def grid(rows, scale=1, gap=0):
    """Arrange images in rows and upscale with nearest-neighbor sampling."""
    h, w = len(rows), len(rows[0])
    out = Image.new(
        "RGB", (w * (32 * scale + gap) - gap, h * (32 * scale + gap) - gap), "#f4f3ef"
    )
    for y, row in enumerate(rows):
        for x, pixels in enumerate(row):
            tile = Image.fromarray(pixels).resize(
                (32 * scale, 32 * scale), Image.Resampling.NEAREST
            )
            out.paste(tile, (x * (32 * scale + gap), y * (32 * scale + gap)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument(
        "--label", choices=CLASSES + list(map(str, range(10))) + ["all"], default="all"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=8, help="samples per class")
    parser.add_argument("--scale", type=int, default=1, help="integer scale for nearest-neighbor upsampling")
    parser.add_argument("--gap", type=int, default=0, help="gap between images in pixels")
    parser.add_argument("--out", type=Path, default=Path("samples.png"))
    args = parser.parse_args()
    if min(args.scale, args.count) < 1 or min(args.gap, args.seed) < 0:
        parser.error("count and scale must be positive, gap and seed nonnegative")
    raw = args.weights.read_bytes()
    weights = read(raw)
    if args.label == "all":
        labels = range(10)
    else:
        labels = [
            int(args.label) if args.label.isdigit() else CLASSES.index(args.label)
        ]
    rows = [sample(weights, i, args.count, args.seed + i) for i in labels]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    grid(rows, args.scale, args.gap).save(args.out)
    print(f"{len(raw)} B | {len(rows) * args.count} x RGB 32x32 | {args.out}")


if __name__ == "__main__":
    main()
