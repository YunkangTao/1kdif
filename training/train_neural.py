"""Adapt the 1 KB denoiser on CIFAR-10, or resume an adaptation run.

This small training entry point needs neither the original training teacher nor a
classifier. See the experiment recipe for full training from scratch.
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

import cifar
from neural_model import ABC, Student, parse_weights

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent / "weights.txt"
VERSION = "1kb-Y34-v1"


def dataset(path, device):
    x, y = cifar.load("train", path)
    return torch.as_tensor(x, device=device), torch.as_tensor(
        y, dtype=torch.long, device=device
    )


def objective(net, reference, judge, settings):
    """Backpropagate through the complete quantized trajectory for the rollout terms."""

    def loss(images, labels, noise, levels, eps):
        code, weights = net.weights()
        condition = net.field(code, labels, net.latent(noise, code, labels), weights)
        sigma = net.sigmas[levels]
        noisy = images + sigma * eps
        prediction = net.step(noisy, sigma, net.view(condition), weights)
        diffusion = (
            (prediction - images).square() * (1 + sigma.reciprocal().square())
        ).mean()
        if reference is None and not settings["match"]:
            return diffusion
        output = net.sample(condition, noise, net.sigmas, weights)
        result = diffusion
        if reference is not None:
            with torch.no_grad():
                original = reference(labels, noise)
            result = result + settings["keep"] * F.smooth_l1_loss(
                output, original, beta=0.15
            )
        if judge is not None:
            scores = judge((output * 64 + 128).clamp(0, 255))
            result = result + settings["match"] * F.cross_entropy(scores * 0.55, labels)
        return result

    return loss


def train(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    resume = (
        torch.load(args.resume, map_location="cpu", weights_only=True)
        if args.resume
        else None
    )
    if resume and resume.get("version") != VERSION:
        raise ValueError("This is not a compatible training checkpoint")
    opts = dict(
        batch=args.batch, keep=args.keep, match=args.match, lr=args.lr, seed=args.seed
    )
    if resume:
        opts = resume["options"]
    if (
        args.steps < 1
        or args.save_every < 1
        or opts["batch"] < 1
        or opts["lr"] <= 0
        or min(opts["keep"], opts["match"]) < 0
    ):
        raise ValueError("Check the training parameters")
    out = args.out or (args.resume.parent if args.resume else ROOT / "adapted")
    if not (resume and out.resolve() == args.resume.parent.resolve()):
        if any((out / f).exists() for f in ("last.pt", "weights.bin", "weights.txt")):
            raise FileExistsError(
                f"{out} already has a model. Use --resume or choose another --out"
            )
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(opts["seed"])
    rng = torch.Generator(device=device).manual_seed(opts["seed"])
    net = Student()
    if resume:
        initial = resume["initial"]
        net.load_state_dict(resume["net"])
        if resume["device"] != device.type:
            raise ValueError(
                "Resume on the same device type, or use --init weights.bin"
            )
        rng.set_state(resume["rng"])
    else:
        initial = None
        if args.scratch:
            # No learned parameters are loaded. Use only the declared 34 contour vertices per class.
            marks = Student().load_symbols(DEFAULT.read_text("utf-8-sig").strip()).marks
            net.set_contours(marks)
        else:
            src = args.init or DEFAULT
            raw = (
                src.read_text("utf-8-sig").strip()
                if src.suffix.lower() == ".txt"
                else src.read_bytes()
            )
            initial = "".join(ABC[q] for q in parse_weights(raw))
        if initial is not None:
            net.load_symbols(initial)
    net.to(device)
    reference = None
    if initial is not None and opts["keep"] > 0:
        reference = (
            Student().load_symbols(initial).eval().requires_grad_(False).to(device)
        )
    judge = None
    if opts["match"] > 0:
        import benchmark

        judge = benchmark.resnet(device)
    opt = torch.optim.Adam(
        [dict(params=[net.code], lr=opts["lr"] * 4), dict(params=net.layers)],
        lr=opts["lr"],
        betas=(0.9, 0.99),
    )
    if resume:
        opt.load_state_dict(resume["optimizer"])
    start = resume["step"] if resume else 0
    pixels, classes = dataset(args.data, device)
    batch = opts["batch"]

    def inputs():
        def randn():
            return torch.randn(batch, 32, 32, 3, generator=rng, device=device)

        idx = torch.randint(len(classes), (batch,), device=device, generator=rng)
        s = torch.randint(8, (batch, 1, 1, 1), device=device, generator=rng)
        return pixels[idx].float() / 64 - 2, classes[idx], randn(), s, randn()

    objective_fn = objective(net, reference, judge, opts)
    graph = None
    if device.type == "cuda" and not args.eager:
        # Capture gradients only. Random draws and optimizer state remain resumable.
        state = rng.get_state()
        buffers = inputs()
        rng.set_state(state)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                objective_fn(*buffers).backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            loss = objective_fn(*buffers)
            loss.backward()
    print(
        f"Training {args.steps} additional updates from step {start} on {device}",
        flush=True,
    )
    for step in range(start + 1, start + 1 + args.steps):
        if (out / "STOP").is_file() or (ROOT / "STOP").is_file():
            print("STOP requested")
            break
        if graph is None:
            opt.zero_grad(set_to_none=True)
            loss = objective_fn(*inputs())
            loss.backward()
        else:
            for buf, value in zip(buffers, inputs()):
                buf.copy_(value)
            graph.replay()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.8, error_if_nonfinite=True)
        opt.step()
        net.constrain()
        if step % args.save_every == 0 or step == start + args.steps:
            state = dict(
                version=VERSION,
                step=step,
                net=net.state_dict(),
                optimizer=opt.state_dict(),
                initial=initial,
                options=opts,
                rng=rng.get_state(),
                device=device.type,
            )
            tmp = out / "last.pt.part"
            torch.save(state, tmp)
            tmp.replace(out / "last.pt")
            net.export(out)
            print(
                f"step {step}, loss {float(loss.detach()):.5f}, exported {out / 'weights.txt'}",
                flush=True,
            )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--init", type=Path, help="Start from .bin or .txt (default: published weights)"
    )
    mode.add_argument(
        "--resume",
        type=Path,
        help="Continue last.pt with its saved optimizer, RNG and options",
    )
    mode.add_argument(
        "--scratch",
        action="store_true",
        help="Random network and class codes, keep the published contours",
    )
    p.add_argument("--data", type=Path, default=cifar.ARCHIVE)
    p.add_argument("--out", type=Path)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--eager", action="store_true", help="Disable CUDA graphs")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument(
        "--keep", type=float, default=1.8, help="Preservation loss on unrolled samples"
    )
    p.add_argument(
        "--match",
        type=float,
        default=0.0,
        help="Optional ResNet-18 loss, needs its local checkpoint",
    )
    p.add_argument("--seed", type=int, default=725693)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
