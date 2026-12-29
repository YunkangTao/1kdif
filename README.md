# 1KB Diffusion

**Generate all 10 CIFAR-10 classes in your browser from a single 1,024-byte checkpoint** — one third the byte size of a single raw `32 × 32` RGB image (`3,072 B`).

[**Live Demo · Vector Edition (`1kdif.fayo.ai`)**](https://1kdif.fayo.ai/) · [**Neural Edition**](https://1kdif.fayo.ai/neural) · [**Training & Distillation**](training/README.md) · [**NumPy Sampler**](diffusion.py)

![1KB Diffusion Overview](og.png)

## Highlights

- **1,024-Byte `Y34` Checkpoint ([`weights.txt`](weights.txt))**: Encodes 3 views per class across all 10 CIFAR-10 categories plus a shared `17 → 8 → 8 → 3` pixel-space neural denoiser in 1,024 Base64URL ASCII characters (`768 B` packed 6-bit).
- **Neural Interactive Studio ([`neural.html`](neural.html))**: Runs 100% client-side with strict CSP (`default-src 'none'`), supporting seed exploration, 16-seed contact sheets, pose selection (`Auto` / `Side` / `Front` / `Alt`), 8–64 step DDIM/stochastic replay, interactive 1,024-byte map inspection, contour strength ablation, hot-swappable `.txt`/`.bin` weights, and one-click self-contained Python export.
- **Bit-Exact Python Reproducibility ([`diffusion.py`](diffusion.py))**: Pure NumPy reference sampler matching browser PCG64 noise and denoising frames down to exact pixel values.
- **Default Vector Edition ([`index.html`](index.html) · [`vector.py`](vector.py))**: Uses the 1,024-byte range-coded vector renderer with analytic VE-DDIM color diffusion (`99.09%` ResNet-18 / `97.35%` DINOv2 ViT-g/14 class recognition across 10,000 unfiltered samples).

Both browser editions choose a fresh random seed on initial load unless a shared link specifies a seed. The Vector Edition also runs offline directly from `index.html`.

## Checkpoint Byte Budget (`Y34`, 1,024 B)

| Segment | Size | Contents |
| :--- | ---: | :--- |
| **Header** | `3 B` | Magic format tag (`Y34`) |
| **Contours** | `550 B` | 10 classes × 3 views (`12` + `10` mirrored + `12` control points) |
| **Class Features** | `210 B` | Per-class basis projections, palette offsets, and tint matrices |
| **Shared Network** | `261 B` | 240-parameter `17 → 8 → 8 → 3` neural denoiser + pose/color warps |
| **Total** | **`1,024 B`** | 1,024 printable 6-bit symbols (`768 B` raw binary) |

## Quickstart

### 1. Run the Neural Sampler (`diffusion.py`)

Requires only Python and `numpy`:

```bash
pip install numpy
python diffusion.py
```

Generates `sample.png` (`32 × 32` RGB) from [`weights.txt`](weights.txt). Edit `LABEL` (`0..9`), `SEED`, `STEP`, `STEPS` (`8 | 16 | 32 | 64`), `ETA`, or `VIEW` at the top of `diffusion.py`, or export any frame directly from **Python source → Copy all / Download .py** on the [Neural Edition](https://1kdif.fayo.ai/neural).

### 2. Run the Vector Sampler (`vector.py`)

```bash
pip install numpy pillow
python vector.py
```

### 3. Run Offline or Hot-Swap Weights

- **Hosted**: Replace [`weights.txt`](weights.txt) at the site root with any verified 1,024-character `Y34` export and reload the Neural Edition — no build step required.
- **Offline**: Open `neural.html` directly from disk and select `weights.txt` when prompted, or test candidate `.bin` / `.txt` checkpoints live via **Weights → Load weights**.

## Training & Verification

See [`training/README.md`](training/README.md) for adaptation, teacher distillation, DINOv3 landmark fitting, and vector refinement recipes:

```bash
python -m pip install -r training/requirements.txt
python training/train_neural.py --steps 500 --out adapted
python training/check_architecture.py adapted/weights.txt
```

## Credits

Built at [fayo.ai](https://fayo.ai/). Inspired by [Curve398](https://github.com/Adamdad/curve398_latent_diffusion) and trained on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
