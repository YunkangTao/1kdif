"""Train a quantized three-view denoiser with fixed contour initialization.
Use train_neural.py to fine-tune a released checkpoint without these teachers.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import benchmark
from sample import grid as image_grid
from mentor import Mentor
from neural_model import Student, S
from teacher_guides import DEFAULT, marks, fields
from realism import Adversarial
from training_features import Features, match, moments, stats, setup

ROOT = Path(__file__).resolve().parent


def fit(args):
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "weights.bin").exists() or (folder / "settings.json").exists():
        raise FileExistsError("Choose a new --out directory")
    if args.batch < 20 or args.batch % 10 or args.steps < 1:
        raise ValueError(
            "Use at least 20 samples per batch, in multiples of 10, and at least 1 step."
        )
    config = dict(
        vars(args),
        bank_sha256=benchmark.sha(args.bank),
        teacher_sha256=benchmark.sha(args.teacher),
    )
    (folder / "settings.json").write_text(
        json.dumps(config, default=str, indent=2) + "\n"
    )
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    teacher = (
        Mentor()
        .cuda()
        .to(memory_format=torch.channels_last)
        .eval()
        .requires_grad_(False)
    )
    teacher.load_state_dict(
        torch.load(args.teacher, map_location="cpu", weights_only=True)
    )
    print("Teacher", benchmark.sha(args.teacher), flush=True)
    res = Features().to(dev)
    real, feat, summary = setup(dev, res)
    f_ref = moments(feat)
    p_ref = moments(summary)
    avg = summary[:, :, :3]
    lum = avg.mean(-1, keepdim=True)
    style = torch.cat([avg[:, :, (0, 2)] - lum, lum], 2)
    group_mu = style.mean(1)
    group_std = style.std(1)
    style = (style - group_mu[:, None]) / group_std[:, None]
    adv = Adversarial(dev)
    model = Student(marks())
    model.hints.copy_(torch.from_numpy(fields(False)))
    model = model.to(dev)

    # Only used in training. Match the color statistics of a bank of teacher examples.
    ref = torch.tensor(np.load(args.bank), device=dev, dtype=torch.float32) / 64 - 2
    ref = ref.flatten(0, 1)
    light = ref.mean(4, keepdim=True)
    ref = (light + (ref - light) * args.chroma).clamp(-2, 1.984375)
    regions = model.hints.flatten(0, 1).amax(3, keepdim=True)

    def weighted(data, mask):
        return (data * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)

    fg = weighted(ref, regions[:, None])
    bg = weighted(ref, 1 - regions[:, None])
    # Noise channels 4-6 control lighting. Channels 9-10 affect local contrast and colour.
    avg = ref.mean((2, 3))
    mid = ref[:, :, 9:-9, 9:-9].mean((2, 3))
    lum = avg.mean(2, keepdim=True)
    style_code = torch.cat(
        [avg[:, :, (0, 2)] - lum, lum, (mid - avg).mean(2, keepdim=True)], 2
    )
    style_code = torch.cat(
        (
            style_code,
            (fg - bg).mean(2, keepdim=True),
            ((fg - bg)[:, :, [0]] - (fg - bg)[:, :, [2]]),
        ),
        2,
    )
    style_z = (style_code - style_code.mean(1, keepdim=True)) / style_code.std(
        1, keepdim=True
    ).clamp_min(0.05)

    @torch.no_grad()
    def matching(z, net, code_for_target):
        keys = torch.cat([z[:, 4:8], z[:, 11:12], z[:, 9:10]], 1)
        group = y * 3 + z[:, 13:16].argmax(1)
        delta = (style_z[group] - keys[:, None] * 1.3).square()
        d = (
            delta[..., :3].sum(2)
            + 0.3 * delta[..., 3]
            + 1.4 * delta[..., 4]
            + 1.15 * delta[..., 5]
        )
        ids = (d + torch.randn_like(d) * 0.15).argmin(1)
        source = ref[group, ids]
        m = regions[group]
        base = source.mean((1, 2), keepdim=True)
        r = z[:, 9, None, None, None].tanh() * args.variation
        s = z[:, 11, None, None, None].tanh() * args.variation
        accent = torch.cat([r, -0.12 * r, -r], 3)
        source = source + (s + accent) * m + 0.29 * (source - base) * r
        source = source.permute(0, 3, 1, 2)
        a, b = code_for_target[y, :28].reshape(-1, 2, 2, 7).unbind(1)
        phi = torch.cos((model.axis[:, None] + 1) * model.frequency) * model.damp
        h, v = (phi @ a.mT)[:, None], (phi @ b.mT)[:, :, None]
        motion = torch.tanh((h + v) * z[:, 7:9][:, None, None]) * 0.082
        aligned = F.grid_sample(
            source,
            model.coordinates(z, net) + motion,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        mean = aligned.mean((1, 2), keepdim=True)
        tiny = z[:, 4:7][:, None, None] * args.tint
        shift = torch.stack(
            (tiny[..., 0], -0.4 * (tiny[..., 0] + tiny[..., 1]), tiny[..., 1]), -1
        )
        density = 1 + torch.tanh(z[:, 7, None, None, None]) * args.density
        fine = model.local(z)
        variable = fine.mean(3, keepdim=True) * 0.145 + fine * 0.018
        return (
            mean + shift + tiny[..., 2:] + variable + (aligned - mean) * density
        ).clamp(-2, 1.984375)

    guided = torch.tensor(0.5, device=dev)
    stochastic = torch.tensor(0.0, device=dev)
    n = args.batch
    y = torch.arange(10, device=dev).repeat_interleave(n // 10)
    target_mu = group_mu[y]
    target_std = group_std[y]
    label = torch.cat([y, torch.full_like(y, 10)])
    sig = torch.tensor(S, device=dev)
    rate = torch.tensor(0.0, device=dev)
    loss_w = torch.tensor(0.05, device=dev)
    alpha = torch.tensor(0.0, device=dev)
    high = torch.tensor(2.0, device=dev)
    groups = [
        {"params": [model.code], "lr": torch.tensor(0.012, device=dev)},
        {"params": list(model.layers), "lr": torch.tensor(0.003, device=dev)},
    ]
    opt = torch.optim.Adam(groups, betas=(0.9, 0.99), capturable=True)

    @torch.no_grad()
    def guidance(x, cond, net):
        s = torch.exp(torch.rand(n, 1, 1, 1, device=dev) * 3.1 + high - 3.1)
        noisy = x + s * torch.randn_like(x)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            a, b = teacher(torch.cat([noisy, noisy]), torch.cat([s, s]), label).chunk(2)
        goal = a + args.cfg * (a - b)
        fake = model.step(noisy, s, cond, net)
        grad = x + (fake - x) * args.fake - goal
        divisor = grad.abs().mean((1, 2, 3), keepdim=True).clamp_min(0.08)
        grad = (grad / divisor).clamp(-4, 4)
        return grad - args.remove * grad.mean((1, 2), keepdim=True)

    # The first term is a teacher score gradient. A random real batch supplies
    # a separate denoising objective at the same eight noise levels.
    def update():
        opt.zero_grad(set_to_none=True)
        code, net = model.weights(alpha, quant=False)
        noise = torch.randn(n, 32, 32, 3, device=dev)
        z = model.latent(noise, code.detach(), y)
        cond = model.field(code, y, z, net)
        if args.stochastic:
            synth, mode = model.stochastic(
                cond, noise, sig, net, stochastic, model.projection(code[y].detach())
            )
            cond = model.view((*cond[:3], mode))
            z = torch.cat([z[:, :13], mode, z[:, 16:]], 1)
        else:
            synth = model.sample(cond, noise, sig, net)
            cond = model.view(cond)
        sample = matching(z, net, code)
        grad = guidance(synth, cond, net)
        loss_score = (synth * grad).mean()
        x = synth.clamp(-2, 1.984375)
        # The real split is sampled independently of generator noise.
        index = torch.randint(5000, (n,), device=dev)
        im = real[5000 * y + index]
        z_r = torch.cat(
            (
                torch.randn(n, 4, device=dev),
                style[y, index],
                torch.randn(n, 117, device=dev),
            ),
            1,
        )
        c_r = model.view(model.field(code, y, z_r, net))
        s = sig[torch.randint(8, (n, 1, 1, 1), device=dev)]
        t = im + s * torch.randn_like(im)
        clean = model.step(t, s, c_r, net)
        loss_real = ((clean - im).square() * (1 + 1 / s.square())).mean()
        s2 = sig[torch.randint(8, (n, 1, 1, 1), device=dev)]
        anchor = sample.lerp(x.detach(), 1 - guided)
        pred = model.step(anchor + s2 * torch.randn_like(im), s2, cond, net)
        loss_self = ((pred - anchor).square() * (1 + 1 / s2.square())).mean()
        blur = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        # Optimize on the displayed resolution, with a small random low-pass perturbation.
        view = x + torch.rand(n, 1, 1, 1, device=dev) * 0.49 * (blur - x)
        view = view.lerp(
            view.mean(3, keepdim=True), torch.rand(n, 1, 1, 1, device=dev) * 0.09
        )
        logits, features = res(view)
        ce = F.cross_entropy(logits * 0.56, y)
        center, spread = match(features, f_ref)
        pix = stats(x)
        tone, texture = match(pix, p_ref)
        mu = pix[:, :3]
        ln = mu.mean(1, keepdim=True)
        gs = torch.cat([mu[:, ::2] - ln, ln], 1)
        target_color = sample.mean((1, 2))
        target_lum = target_color.mean(1, keepdim=True)
        prefer = torch.cat([target_color[:, ::2] - target_lum, target_lum], 1)
        goal = (target_mu + target_std * z[:, 4:7] * args.color).lerp(prefer, guided)
        color = F.smooth_l1_loss(gs, goal, beta=0.15)
        contrast = F.smooth_l1_loss(pix[:, 3:6], p_ref[0][y, 3:6], beta=0.2)
        clamp = (synth - x).square().mean()
        # Give useful contrast and small structures more weight at several scales.
        err = x - sample
        residual = err.mean(-1, keepdim=True)

        def view_gray(q):
            u = q.mean(-1)
            return u - u.mean((1, 2), keepdim=True)

        def fine(q):
            dx = q[:, :, 1:] - q[:, :, :-1]
            dy = q[:, 1:] - q[:, :-1]
            return dx.abs().mean() + dy.abs().mean()

        def subsample(q, scale):
            return F.avg_pool2d(q[:, None], scale)[:, 0]

        dense = view_gray(x) - view_gray(sample)
        a, b = subsample(view_gray(x), 2), subsample(view_gray(sample), 2)
        multiscale = fine(a - b) + 0.5 * fine(dense) + 0.37 * fine(subsample(dense, 4))
        contrast_loss = F.smooth_l1_loss(a.std((1, 2)), b.std((1, 2)), beta=0.12)
        fitting = (
            0.55 * err.abs().mean()
            + 0.53 * err.square().mean()
            + 0.38 * dense.abs().mean()
            + 0.38 * multiscale
            + 0.13 * contrast_loss
        )

        # Match regional colour, emphasise stable edges and high-contrast details in the teacher.
        def avg_color(q, scale):
            return F.avg_pool2d(q.permute(0, 3, 1, 2), scale)

        hue = err - residual
        local = avg_color(hue, 4)
        regional = avg_color(hue, 12)
        hue_loss = (
            local.abs().mean() + regional.square().mean() + 0.22 * hue.abs().mean()
        )
        detail = sample.permute(0, 3, 1, 2)
        high_pass = detail - F.avg_pool2d(detail, 5, 1, 2, count_include_pad=False)
        importance = high_pass.mean(1, keepdim=True).abs().clamp_max(1.0)
        fidelity = (importance * residual.permute(0, 3, 1, 2).abs()).mean()
        # Penalise isolated chroma noise.
        src = x - x.mean(3, keepdim=True)
        clean = src.permute(0, 3, 1, 2)
        speckle = (
            (clean - F.avg_pool2d(clean, 3, 1, 1, count_include_pad=False)).abs().mean()
        )
        score = (
            loss_w * loss_score
            + args.align * guided * (fitting + args.fidelity * fidelity)
            + args.tintloss * hue_loss
            + args.noise * speckle
        )
        diff = args.real * loss_real + args.consistency * loss_self
        guide = args.cls * ce + args.match * (center + 0.65 * spread)
        motion = (z[:, :3] @ net[5]).std(0)
        pose = (motion.mean() - args.pose).abs() + motion.std() * 0.2
        loss = (
            pose * 0.85
            + score
            + diff
            + rate * guide
            + args.pixel * (tone + 0.7 * texture)
            + clamp
            + args.style * (color + 0.23 * contrast)
        )

        # Penalize repetitive bands and checkerboard noise relative to the real batch.
        def artifact(u):
            gray = u.mean(3)
            d = gray[:, :, 1:] - gray[:, :, :-1]
            e = gray[:, 1:] - gray[:, :-1]
            return torch.stack(
                [
                    d.abs().mean((1, 2)),
                    e.abs().mean((1, 2)),
                    d.mean(1).abs().mean(1),
                    e.mean(2).abs().mean(1),
                    (d[:, 1:] - d[:, :-1]).abs().mean((1, 2)),
                ],
                1,
            )

        loss = (
            loss
            + args.smooth * (artifact(x).mean(0) - artifact(im).mean(0)).abs().sum()
        )

        # Real low-frequency covariance and within-view variation.
        def contrast_by_band(u):
            q = F.avg_pool2d(u.permute(0, 3, 1, 2), 2)
            return torch.cat(
                [
                    (
                        q
                        - F.interpolate(
                            F.avg_pool2d(q, width),
                            size=16,
                            mode="bilinear",
                            align_corners=False,
                        )
                    )
                    .square()
                    .mean((2, 3))
                    .clamp_min(1e-6)
                    .sqrt()
                    for width in [2, 4, 8, 16]
                ],
                1,
            )

        tx = contrast_by_band(x)
        tr = contrast_by_band(im)
        loss = loss + args.spectrum * F.smooth_l1_loss(
            tx.reshape(10, -1, 12).mean(1), tr.reshape(10, -1, 12).mean(1), beta=0.035
        )
        # Reward variation in luminance after undoing the pose inferred from z.
        ax = (z[:, :3] @ net[5]).detach()
        u = (model.axis[None] * z[:, 3:4].sign() - ax[:, 2:3]) / (
            1 + ax[:, :1]
        ).clamp_min(0.3)
        v = (model.axis[None] - ax[:, 3:4]) / (1 + ax[:, 1:2]).clamp_min(0.3)
        grid = torch.stack(torch.broadcast_tensors(u[:, None], v[:, :, None]), 3)
        warped = F.grid_sample(
            x.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        low = F.avg_pool2d(warped.mean(1, keepdim=True), 4).flatten(1)
        unit = F.normalize(low - low.mean(1, keepdim=True), dim=1)
        diversity = unit.view(10, -1, 64).mean(1).square().sum(1).mean()
        sim = unit.view(10, -1, 64)
        mode = z[:, 13:16].argmax(1).view(10, -1)
        group = (mode[:, None] == torch.arange(3, device=dev)[None, :, None]).float()
        centroid = (group @ sim) / group.sum(2, keepdim=True).clamp_min(1.0)
        within = centroid.square().sum(2).mean()
        loss = loss + args.diversity * (0.35 * diversity + 0.65 * within) * rate

        # Encourage recognizably different shapes and avoid noisy classifier solutions.
        def gradients(a):
            q = view_gray(a)
            axes = (q[:, 1:, 1:] - q[:, :-1, 1:], q[:, 1:, 1:] - q[:, 1:, :-1])
            power = torch.stack([u.square().mean((1, 2)) for u in axes], 1)
            span = torch.stack([torch.abs(u).mean((1, 2)) for u in axes], 1)
            return torch.cat([power, span], 1)

        sharpness = F.smooth_l1_loss(gradients(x), gradients(sample), beta=0.09)
        loss = loss + args.sharp * sharpness
        # Match local contrast, while discouraging uncorrelated pixel speckle.
        blur_x = blur - x
        blur_ref = F.avg_pool2d(detail, 3, 1, 1, count_include_pad=False) - detail
        luma = blur_x.mean(3).abs()
        allowed = F.avg_pool2d(
            blur_ref.mean(1, keepdim=True).abs(), 5, 1, 2, count_include_pad=False
        )[:, 0]
        loss = loss + args.grain * (luma - 1.25 * allowed).clamp_min(0).mean()

        # A multiscale luminance patch distribution from real train samples.
        def patches(u, proj, size):
            p = u.mean(3, keepdim=True).permute(0, 3, 1, 2)
            p = F.avg_pool2d(p, size) if size > 1 else p
            y = F.conv2d(p, proj, stride=1 if size > 1 else 2)
            return y.permute(1, 0, 2, 3).flatten(1).sort().values

        proj = torch.randn(12, 1, 3, 3, device=dev)
        proj = proj - proj.mean((2, 3), keepdim=True)
        proj = F.normalize(proj.flatten(1)).view_as(proj)
        loss = loss + args.patch * sum(
            (patches(x, proj, k) - patches(im, proj, k)).abs().mean() for k in (1, 2, 4)
        )
        # Match the tail of the local residual distribution to avoid isolated dots.
        highpass = (blur - x).abs().mean(3)
        cutoff = (blur_ref.abs().mean(1).flatten(1).topk(20, 1).values[:, 19])[
            :, None, None
        ]
        loss = loss + args.isolated * (highpass - cutoff).clamp_min(0).square().mean()

        region = cond.detach()[..., 4:7].amax(3, keepdim=True).clamp(0, 1)

        def relative(u):
            return (u * region).sum((1, 2)) / region.sum((1, 2)).clamp_min(1) - (
                u * (1 - region)
            ).sum((1, 2)) / (1 - region).sum((1, 2)).clamp_min(1)

        loss = loss + args.region * F.smooth_l1_loss(
            relative(x), relative(sample), beta=0.14
        )

        # Penalize periodicity at lags 1-3 on the residual, relative to real data.
        def oscillation(image):
            p = image.permute(0, 3, 1, 2)
            residual = p - F.avg_pool2d(p, 3, 1, 1, count_include_pad=False)
            a = residual[:, :, :-3, :-3]
            scale = a.square().mean().clamp_min(0.001)
            return torch.stack(
                [
                    ((a * other).mean() / scale)
                    for k in (1, 2, 3)
                    for other in (
                        residual[:, :, k : k + 29, :-3],
                        residual[:, :, :-3, k : k + 29],
                    )
                ]
            )

        loss = loss + args.period * (oscillation(x) - oscillation(im)).abs().mean()
        if args.adv > 0:
            loss = loss + rate * args.adv * adv(x, im)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
        opt.step()
        return torch.stack(
            [
                p.detach()
                for p in (
                    loss_score,
                    loss_real,
                    loss_self,
                    ce,
                    center,
                    spread,
                    tone,
                    texture,
                )
            ]
        )

    @torch.no_grad()
    def check(k):
        with torch.random.fork_rng():
            torch.manual_seed(230945)
            outputs = []
            c, net = model.weights(1.0, True)
            for _ in range(5):
                noise = torch.randn(n, 32, 32, 3, device=dev)
                z = model.latent(noise, c, y)
                x = model.sample(model.field(c, y, z, net), noise, sig, net)
                outputs.append(x.view(10, -1, 32, 32, 3))
            a = torch.cat(outputs, 1)
            x = (a * 64 + 128).round().clamp(0, 255).byte()
            tiles = x[:, :8]
            logits = torch.cat(
                [res((u.float() - 128) / 64)[0] for u in x.flatten(0, 1).split(200)]
            )
            acc = (
                (logits.argmax(1).view(10, -1) == torch.arange(10, device=dev)[:, None])
                .float()
                .mean(1)
            )
            print(
                k,
                "acc",
                round(acc.mean().item(), 3),
                torch.round(acc * 100).int().tolist(),
                "L",
                np.round(report.cpu().numpy(), 3),
                "secs",
                round(time.time() - start, 1),
                flush=True,
            )
            image_grid(tiles.cpu().numpy(), 2, 0).save(folder / f"m{k}.png")
            (folder / f"m{k}.txt").write_text(model.encode())
            model.export(folder)

    # Five eager warmup updates also count towards the optimization.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        report = update()
    start = time.time()
    for step in range(1, args.steps + 1):
        if step % 50 == 1:
            if Path("STOP").exists() or (folder / "STOP").exists():
                print("Stopping at the last exported checkpoint.")
                break
            f = step / args.steps
            rate.fill_(min(1.0, step / 2000))
            high.fill_(math.log(5.0 - 3.9 * f))
            stochastic.fill_(args.stochastic * min(1.0, step / 3500))
            weight = max(0.0, min(1.0, (f - 0.25) * 2.0))

            guided.fill_(1.0 - weight * (1.0 - args.retain) if args.align > 0 else 0.0)
            loss_w.fill_(args.score * min(1.0, step / 3000) * (0.32 + 0.68 * weight))
            alpha.fill_(min(1.0, max(0.0, (f - 0.24) * 2.0)))
            model.freeze(min(1.0, max(0.0, (f - 0.35) * 2.1)))
            for g, lr in zip(opt.param_groups, [0.012, 0.0036]):
                g["lr"].fill_(
                    lr * (0.008 + 0.992 * (0.5 + 0.5 * math.cos(math.pi * f)))
                )
        graph.replay()
        if step in [100, 500, args.steps] or step % 1000 == 0:
            check(step)


def options():
    recipes = json.loads((ROOT / "recipes.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", choices=list(recipes), default="A")
    p.add_argument("--teacher", type=Path, default=Path("mentor/teacher.pt"))
    p.add_argument("--guides", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=Path("distilled"))
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    values = dict(fake=0.45, remove=0.8, **recipes[args.recipe])
    values.update({k: v for k, v in vars(args).items() if v is not None})
    values["bank"] = args.guides / values["bank"]
    return argparse.Namespace(**values)


if __name__ == "__main__":
    fit(options())
