"""Search quantized changes under the 1 KiB limit with a frozen ResNet-18."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

import benchmark
import cifar
import fit_loss
import sample
import search_render
import train


class Scorer:
    """Use common noise for each batch of candidates and a fixed-size CUDA graph."""

    def __init__(self, models, device, group=8, n=128, fit=1.0):
        self.fit = fit
        self.loss = fit_loss.Loss(768, device) if fit else None
        self.group = group
        self.n = n
        self.device = device
        self.predict = benchmark.resnet(device)
        self.buf = [
            torch.as_tensor(x, device=device).clone()
            for x in (search_render.noise(n, 1), *search_render.inputs(models[:group]))
        ]
        self.graph = None
        if device == "cuda":
            # Allocate constants and inputs before capture, then update the same buffers.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.run_batch()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.run_batch()

    def run_batch(self):
        x = search_render.draw_batch(*self.buf)
        with torch.autocast("cuda", enabled=self.device == "cuda", dtype=torch.float16):
            scores = torch.cat([self.predict(z) for z in x.split(256)]).float()
        p = x.view(self.group, self.n, -1).float()
        diversity = p.var(1, unbiased=False).mean(1).sqrt()
        mmd = self.loss(x, self.group) if self.loss else torch.zeros_like(diversity)
        return scores.view(self.group, self.n, -1), diversity, mmd

    def evaluate(self, candidates, label, seed, rounds=1):
        results = []
        for r in range(rounds):
            self.buf[0].copy_(
                torch.from_numpy(search_render.noise(self.n, seed + 1009 * r))
            )
            ys = []
            for j in range(0, len(candidates), self.group):
                if Path("STOP").is_file():
                    raise SystemExit("STOP")
                chunk = candidates[j : j + self.group]
                chunk = chunk + [chunk[-1]] * (self.group - len(chunk))
                for buf, v in zip(self.buf[1:], search_render.inputs(chunk)):
                    buf.copy_(torch.from_numpy(v), non_blocking=True)
                if self.graph:
                    self.graph.replay()
                    pred, diversity, mmd = self.output
                else:
                    pred, diversity, mmd = self.run_batch()
                hit = (pred.argmax(2) == label).float().mean(1)
                margin = pred[:, :, label] - torch.cat(
                    [pred[:, :, :label], pred[:, :, label + 1 :]], 2
                ).amax(2)
                # A soft error rate reduces batch fluctuations and emphasizes ambiguous samples.
                risk = torch.sigmoid((1 - margin) / 1.6).mean(1)
                ys.append(torch.stack([hit, risk, diversity, mmd], 1))
            results.append(torch.cat(ys)[: len(candidates)])
        return torch.stack(results).mean(0).cpu().numpy()


def scenes(model):
    parts, cols, cfg, std = model
    h, sky, land, detail, warp, aniso, cast = map(int, cfg)

    def around(x, low, high):
        return range(max(low, x - 1), min(high, x + 1) + 1)

    grids = [
        around(h, 8, 12),
        around(sky, 1, 6),
        around(land, 1, 6),
        around(detail, 0, 2),
        around(warp, 3, 5),
        around(aniso, 0, 7),
        [0, 1],
    ]
    for vals in itertools.product(*grids):
        delta = np.abs(np.asarray(vals) - cfg)
        if delta.sum() <= 4:
            yield (parts, cols, np.array(vals), std)


def shapes(model):
    parts, cols, cfg, std = model
    for i, (m, pts) in enumerate(parts):
        op = m & 15

        def alter(tag, points):
            return parts[:i] + [(tag, points)] + parts[i + 1 :], cols, cfg, std

        if op in (13, 15):
            continue
        for j, xy in enumerate(pts):
            for d in [[1, 0], [-1, 0], [0, 1], [0, -1]]:
                new = pts.copy()
                new[j] = xy + d
                if (
                    new.min() >= 0
                    and new.max() <= 15
                    and train.valid_edit(op, new, pts)
                ):
                    yield alter(m, new)
        if m >> 5 in (1, 2, 3):
            for shift in [-32, 32]:
                yield alter(m + shift, pts)


def palettes(model):
    parts, cols, cfg, std = model
    for k in range(3):
        for delta in [-1, 1]:
            for comp in range(3):
                c = cols.copy()
                c[:, k, comp] += delta
                yield parts, c.clip(0, 15), cfg, std
            for j in range(6):
                c = cols.copy()
                c[j, k, 0] += delta
                yield parts, c.clip(0, 15), cfg, std
    for gain in [0.8, 1.2]:
        c = cols.copy()
        c[:, :, 1:] = np.rint((c[:, :, 1:] - [7, 8]) * gain + [7, 8])
        yield parts, c.clip(0, 15), cfg, std


def penalty(model, base):
    p, c, s, _ = model
    q, d, t, _ = base
    diff = np.mean(sample.draw(p) != sample.draw(q))
    moved = sum(np.abs(v - w).sum() + (a != b) for (a, v), (b, w) in zip(p, q))
    shift = np.abs(s - t)
    if moved > 3 or diff > 0.056 or np.max(np.abs(c - d)) > 2:
        return float("inf")
    return (
        diff * 0.17
        + moved * 0.0012
        + shift @ [0.0012, 0.001, 0.001, 0.001, 0.001, 0.0008, 0.001]
        + 0.0006 * np.mean(np.sum((c - d) ** 2, axis=(1, 2)))
    )


def unique(candidates):
    seen = set()
    out = []
    for m in candidates:
        p, c, s, _ = m
        key = (sample.draw(p).tobytes(), c.tobytes(), s.tobytes())
        if key not in seen:
            out.append(m)
            seen.add(key)
    return out


def rank(scorer, candidates, base, label, seed, rounds=1):
    models = unique([base] + candidates)
    costs = np.asarray([penalty(m, base) for m in models])
    valid = np.isfinite(costs)
    models = [m for m, v in zip(models, valid) if v]
    vals = scorer.evaluate(models, label, seed, rounds)
    hit, risk, spread, mmd = vals.T
    # Keep pixel variation within each class to discourage fixed colors and layouts.
    cost = (
        0.66 * risk
        + 0.34 * (1 - hit)
        + costs[valid]
        + 0.23 * np.maximum(0, 0.98 - spread / spread[0])
    )
    cost += scorer.fit * (mmd - mmd[0])
    ix = np.argsort(cost, kind="stable")
    print(
        sample.CLASSES[label],
        len(ix),
        np.round(vals[0], 4),
        "->",
        np.round(vals[ix[0]], 4),
        flush=True,
    )
    return [models[i] for i in ix], np.c_[vals, cost][ix]


def search(scorer, base, label, seed, initial=None):
    current = [base]
    pool = [base]
    for k, fn in enumerate((scenes, shapes, shapes, palettes, palettes)):
        candidates = list(current)
        for model in current:
            candidates.extend(fn(model))
        order, _ = rank(scorer, candidates, base, label, seed + k * 137)
        current = order[:3]
        pool.extend(order[:12])
    if initial:
        pool.extend(
            sample.read(p.read_bytes())[label]
            for p in sorted(initial.glob(f"{label}-*.bin"))
        )
    return rank(scorer, pool, base, label, seed + 90000, rounds=12 if initial else 8)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("candidates"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--labels", nargs="+", type=int, default=[6, 4, 7, 2, 3, 5, 8])
    ap.add_argument("--seed", type=int, default=812031)
    ap.add_argument("--fit", type=float, default=1.0)
    ap.add_argument("--train", type=Path, help="optional CIFAR-10 training archive with x and y")
    ap.add_argument("--pool", type=Path, help="score previous candidates with the same fresh noise")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(3)
    models = sample.read(sample.DEFAULT.read_bytes())
    scorer = Scorer(models, args.device, fit=args.fit)
    if args.fit:
        if args.train:
            data = np.load(args.train)
            x, y = data["x"], data["y"]
        else:
            x, y = cifar.load("train")
        assert len(x) == 50000 and np.bincount(y).tolist() == [5000] * 10
        scorer.loss.set_target(x[y == 6][:768])
    if args.smoke:
        value = scorer.evaluate(models, 6, 11)
        print(value.round(3))
        assert value[6, 0] > 0.7 and value[8, 0] < 0.3
        return
    args.out.mkdir(exist_ok=True, parents=True)
    for label in args.labels:
        if args.fit:
            scorer.loss.set_target(x[y == label][:768])
        start = time.monotonic()
        order, metrics = search(
            scorer, models[label], label, args.seed + label, args.pool
        )
        candidates = []
        for i, (entry, vals) in enumerate(zip(order, metrics)):
            v = models.copy()
            v[label] = entry
            raw = train.encode(v)
            path = args.out / f"{label}-{i:02}.bin"
            path.write_bytes(raw)
            candidates.append(
                dict(name=path.name, config=entry[2].tolist(), metrics=vals.tolist())
            )
        (args.out / f"{label}.json").write_text(json.dumps(candidates, indent=2) + "\n")
        print("seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
