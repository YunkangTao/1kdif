"""Fit integer contour coordinates to training features with paired noise.
The stored points initialize the search. The student is the only model used at inference.
"""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import benchmark
from landmark_probe import Vision
from neural_model import S, ABC, Student
from web import neural as book


class Measure:
    def __init__(self, args):
        self.encoder = Vision(args.encoder).cuda().eval()
        self.probe = torch.load(args.probe, map_location="cuda", weights_only=True)
        self.resnet = benchmark.resnet("cuda")
        self.batch = args.batch
        self.raw = torch.zeros(args.batch, 32, 32, 3, device="cuda")
        self.labels = torch.zeros(args.batch, dtype=torch.long, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.score()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.score()

    def score(self):
        x = (self.raw * 64 + 128).round().clamp(0, 255)
        r = (self.resnet(x.clone()) * 0.52).softmax(1)
        v = (self.encoder(x) - self.probe["mean"]) / self.probe["std"]
        f = F.normalize(v)
        centers = f @ self.probe["centers"].T
        prob = (v @ self.probe["weight"] * 9).softmax(1)

        def selected(table):
            return table.gather(1, self.labels[:, None]).flatten()

        residual = x[:, 1:, 1:] + x[:, :-1, :-1] - x[:, 1:, :-1] - x[:, :-1, 1:]
        hf = residual.abs().mean((1, 2, 3)) / 16
        tone = (x - x.mean(-1, keepdim=True)).abs().mean((1, 2, 3)) / 18
        return torch.stack(
            [selected(r), selected(prob), selected(centers), hf, tone], 1
        )

    def __call__(self, x, labels):
        n = len(x)
        self.raw[:n].copy_(x)
        self.labels[:n].copy_(labels)
        self.graph.replay()
        return self.output[:n].clone()


def blobs():
    return ((0, 20, 10), (20, 35, 9), (35, 55, 10))


def unpack(record, start, end, width):
    bits = (record[start:end, None] >> np.arange(5, -1, -1) & 1).flatten()
    return bits.reshape(-1, width) @ (1 << np.arange(width - 1, -1, -1))


def encode(row, width):
    b = (row[:, None] >> np.arange(width - 1, -1, -1)) & 1
    return b.reshape(-1, 6) @ (1 << np.arange(5, -1, -1))


def neighbors(q, reference, width, radius):
    yield q
    for i, vertex in enumerate(q):
        for k, m in [(0, 15), (4, (1 << (width - 6)) - 1)]:
            v = (vertex >> k) & m
            src = (reference[i] >> k) & m
            for dx in [-1, 1]:
                if 0 <= v + dx <= m and abs(v + dx - src) <= radius:
                    x = q.copy()
                    x[i] += dx << k
                    yield x


def mask(book, row, width):
    b = (row[:, None] >> np.arange(width - 1, -1, -1) & 1).flatten()
    v = book.contours(b, width)
    if width == 9:
        v = np.maximum(v, v[:, ::-1])
    return v


def make_options(initial, current, layouts, book, radius):
    variants = []
    groups = []
    for c in range(10):
        for k, (a, b, w) in enumerate(layouts):
            original = unpack(initial[c], a, b, w)
            original_mask = mask(book, original, w)
            default = unpack(current[c], a, b, w)
            start = len(variants)
            for row in neighbors(default, original, w, radius):
                if (row[1:] == (row[:-1] & ((1 << (w - 2)) - 1))).any():
                    continue
                m = mask(book, row, w)
                if np.abs(m - original_mask).mean() > 0.084:
                    continue
                move = 0
                for shift, mx in [(0, 15), (4, (1 << (w - 6)) - 1)]:
                    d = ((row >> shift) & mx) - ((original >> shift) & mx)
                    move += np.square(d).sum()
                cost = 0.003 * move + 0.35 * np.abs(m - original_mask).mean()
                variants.append((c, k, encode(row, w), cost, m))
            groups.append((start, len(variants), c, k))
            assert np.array_equal(current[c, a:b], variants[start][2])
    return variants, groups


def force_mode(model, x, codes, y, view):
    # Orthogonal permutations of Gaussian coordinates preserve their conditional law.
    # A candidate and all alternatives for the same view receive identical noise.
    z = model.pool(x, model.projection(codes[y]))
    b = x.view(len(x), 192, 16)
    k = z[:, 13:16].argmax(1)
    order = torch.arange(3, device=x.device)[None].expand(len(x), -1)
    order = torch.where(
        order == view[:, None],
        k[:, None],
        torch.where(order == k[:, None], view[:, None], order),
    )
    b[:, :, 13:16] = b[:, :, 13:16].gather(2, order[:, None].expand(-1, 192, -1))
    return x


@torch.no_grad()
def fit(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    if any(root.glob("r*.bin")) or (root / "settings.json").exists():
        raise FileExistsError("Choose an unused output directory")
    settings = dict(
        vars(args),
        probe_sha256=benchmark.sha(args.probe),
        input_sha256=benchmark.sha(args.weights),
    )
    (root / "settings.json").write_text(
        json.dumps(settings, default=str, indent=2) + chr(10)
    )
    start = time.monotonic()
    model = Student().load_symbols(args.weights.read_bytes())
    text = model.encode()
    key = text[:3]
    layouts = blobs()
    V = len(layouts)
    model = model.cuda().eval()
    initial = model.marks.cpu().numpy().astype("i")
    current = initial.copy()
    base_hints = model.hints.clone()
    code, net = model.weights()
    sig = torch.tensor(S, device="cuda")
    measure = Measure(args)
    torch.manual_seed(args.seed)
    N = args.examples
    print(key, "loaded", round(time.monotonic() - start, 2), flush=True)
    log = []
    for count in range(args.rounds):
        if Path("STOP").exists() or (root / "STOP").exists():
            break
        candidates, groups = make_options(initial, current, layouts, book, args.radius)
        labels, views, rows, cost, mask_values = zip(*candidates)
        labels = torch.as_tensor(labels, device="cuda")
        views = torch.as_tensor(views, device="cuda")
        model.hints = base_hints[labels]
        model.hints[torch.arange(len(labels), device="cuda"), views] = torch.as_tensor(
            np.stack(mask_values), device="cuda", dtype=torch.float32
        )
        codes = code[labels]
        noise = torch.randn(10, V, N, 32, 32, 3, device="cuda")
        output = []
        for i, ids in enumerate(
            torch.arange(len(labels), device="cuda")
            .repeat_interleave(N)
            .split(args.batch)
        ):
            if i % 20 == 0 and ((root / "STOP").exists() or Path("STOP").exists()):
                return
            target = labels[ids]
            pose = views[ids]
            sample = torch.arange(len(ids), device="cuda") % N
            x = force_mode(model, noise[target, pose, sample], codes, ids, pose)
            z = model.latent(x, codes, ids)
            pred = model.sample(model.field(codes, ids, z, net), x, sig, net)
            output.append(measure(pred, target))
        stats = torch.cat(output).view(-1, N, 5).cpu().numpy()
        r, d, sim, hf, tone = np.moveaxis(stats, 2, 0)
        score = (
            args.res * r
            + args.visual * (0.8 * d + 3.2 * sim)
            - 0.035 * hf
            - 0.04 * np.maximum(tone - 1.4, 0)
        )
        updates = []
        for a, b, c, k in groups:
            gain = score[a:b] - score[a]
            paired = gain.mean(1) - args.trust * gain.std(1) - np.asarray(cost[a:b])
            ranked = a + int(paired.argmax())
            if ranked == a:
                continue
            u, v, _ = layouts[k]
            current[c, u:v] = rows[ranked]
            base_hints[c, k] = model.hints[ranked, k]
            updates.append([c, k, float(paired[ranked - a] - paired[0])])
        model.hints = base_hints
        model.marks.copy_(torch.from_numpy(current))
        result = model.encode()
        assert len(result) == 1024
        out = root / f"r{count + 1}"
        out.with_suffix(".txt").write_bytes(result.encode("ascii"))
        out.with_suffix(".bin").write_bytes(bytes(ABC.index(q) for q in result))
        model.export(root)
        # These scores are for the incumbent before the current update.
        metrics = stats[[g[0] for g in groups]].mean((0, 1))
        log.append(
            dict(round=count + 1, incumbent_metrics=metrics.tolist(), updates=updates)
        )
        print(
            count + 1,
            len(candidates),
            len(updates),
            np.round(metrics, 3),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        (root / "trace.json").write_text(json.dumps(log, indent=2) + "\n")
        if not updates:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--probe", type=Path, default=Path("landmark-probe.pt"))
    p.add_argument("--seed", type=int, default=184238)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--examples", type=int, default=16)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--res", type=float, default=1.15)
    p.add_argument("--visual", type=float, default=1.0)
    p.add_argument("--trust", type=float, default=0.17)
    args = p.parse_args()
    if args.examples < 1 or args.batch < args.examples or args.batch % args.examples:
        raise ValueError("Batch must be a multiple of --examples")
    fit(args)
