"""Differentiable version of the standalone NumPy sampler, for training only."""

import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from web.neural import contours

D_WARP = 0.18
D_TONE = 0.41
D_TEXTURE = 0.26
D_CENTER = 0.62
D_OBJECT = 1.25
S = (16, 8, 4, 2, 1, 0.5, 0.25, 0.125, 0)
ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
SCALES = (16, 16, 16, 16, 16, 64, 32)


def parse_weights(data):
    """Accept raw one-byte symbols or their printable version."""
    if isinstance(data, str):
        data = data.encode("ascii")
    raw = bytes(data)
    if len(raw) != 1024 or max(raw) > 63:
        text = raw.strip()
        abc = ABC.encode("ascii")
        if len(text) != 1024 or any(c not in abc for c in text):
            raise ValueError("Expected 1,024 symbols or 1,024 alphabet characters")
        raw = bytes(abc.index(c) for c in text)
    if raw[:3] != bytes([ABC.index(c) for c in "Y34"]):
        raise ValueError("Incompatible checkpoint. Expected the Y34 format.")
    if any(
        raw[i] < 16 or raw[i + 20] < 16 or raw[i + 35] < 16 for i in range(3, 763, 76)
    ):
        raise ValueError("All views must begin with a contour marker")
    return raw


class Student(nn.Module):
    """Class-conditioned neural field. All axes are projections of a generic cosine basis."""

    def __init__(self, marks=None):
        super().__init__()
        self.register_buffer("sigmas", torch.tensor(S))
        self.register_buffer("marks", torch.zeros(10, 55))
        self.register_buffer("hints", torch.zeros(10, 3, 32, 32, 3))
        if marks is not None:
            self.set_contours(marks)
        self.code = nn.Parameter(torch.randn(10, 42) * 0.34)
        self.register_buffer("fixed", torch.full_like(self.code, -1))
        layers = [
            torch.randn(8, 17) * 0.22,
            torch.zeros(8),
            torch.randn(8, 8) * 0.22,
            torch.zeros(8),
            torch.randn(3, 8) * 0.26,
            torch.tensor(
                [
                    [0.092, 0.06, 0.0, 0.0],
                    [0.0, 0.0, 0.091, 0.0],
                    [0.0, 0.0, 0.0, 0.091],
                ]
            ),
            torch.diag(torch.tensor([0.18, 0.18, 0.36])),
        ]
        self.layers = nn.ParameterList([nn.Parameter(x) for x in layers])
        assert (
            3
            + self.marks.numel()
            + self.code.numel() // 2
            + sum(p.numel() for p in self.layers)
            == 1024
        )
        self.register_buffer("axis", (torch.arange(32) - 15.5) / 16)
        self.register_buffer("frequency", torch.arange(7) * torch.pi / 2)
        self.register_buffer("damp", (1 + torch.arange(7)).float() ** (-0.6))

    @torch.no_grad()
    def set_contours(self, marks):
        """Cache the three feature planes computed from each 55-byte record."""
        marks = torch.as_tensor(marks).detach().cpu().numpy()
        if (
            marks.shape != (10, 55)
            or not ((marks >= 0) & (marks < 64) & (marks == np.floor(marks))).all()
            or (marks[:, [0, 20, 35]] < 16).any()
        ):
            raise ValueError("Expected 10 valid contour records of 55 symbols each")
        bits = marks.astype(np.int64)[:, :, None] >> np.arange(5, -1, -1) & 1

        def pair(flat):
            side = contours(flat[:120], 10)
            half = contours(flat[120:210], 9)
            return np.stack(
                [side, np.maximum(half, half[:, ::-1]), contours(flat[210:], 10)]
            )

        masks = np.stack([pair(t) for t in bits.reshape(10, -1)])
        self.hints.copy_(torch.from_numpy(masks))
        self.marks.copy_(torch.from_numpy(marks))
        return self

    def discrete(self):
        return torch.where(self.fixed >= 0, self.fixed, (self.code * 3 + 4).clamp(0, 7))

    @torch.no_grad()
    def load_symbols(self, data):
        symbols = torch.tensor(list(parse_weights(data)), device=self.code.device)
        rows = symbols[3:763].view(10, 76)
        self.set_contours(rows[:, :55])
        mix = rows[:, 55:].flatten()
        q = torch.stack([mix // 8, mix % 8], 1).view_as(self.code)
        self.code.copy_((q - 4) / 3)
        self.fixed.fill_(-1)
        tail = (symbols[763:] - 32).float()
        for p, scale in zip(self.layers, SCALES):
            p.copy_(tail[: p.numel()].view_as(p) / scale)
            tail = tail[p.numel() :]
        return self

    @torch.no_grad()
    def constrain(self):
        self.code.clamp_(-4 / 3, 1)
        for p, scale in zip(self.layers, SCALES):
            p.clamp_(-32 / scale, 31 / scale)

    @torch.no_grad()
    def export(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        text = self.encode()
        for name, b in (
            ("weights.txt", text.encode("ascii")),
            ("weights.bin", parse_weights(text)),
        ):
            tmp = folder / (name + ".part")
            tmp.write_bytes(b)
            tmp.replace(folder / name)

    def forward(self, labels, noise, hint_strength=1.0):
        code, net = self.weights()
        cond = self.field(
            code, labels, self.latent(noise, code, labels), net, hint_strength
        )
        return self.sample(cond, noise, self.sigmas, net)

    def weights(self, alpha=1.0, quant=True):
        q = self.discrete()
        if quant:
            q = q + (q.round() - q).detach()

        def dec(w, i):
            scale = SCALES[i]
            f = (w * scale).clamp(-32, 31)
            return (f + (f.round() - f).detach() * alpha) / scale

        return (q - 4) / 3, [dec(w, i) for i, w in enumerate(self.layers)]

    @torch.no_grad()
    def freeze(self, ratio):
        q = self.discrete()
        n = round(ratio * q.shape[1])
        err = (q - q.round()).abs().masked_fill(self.fixed >= 0, -1)
        keep = err.topk(n, largest=False).indices
        self.fixed.scatter_(1, keep, q.round().gather(1, keep))

    @torch.no_grad()
    def encode(self):
        if (self.marks[:, [0, 20, 35]] < 16).any():
            raise ValueError("Initialize the contour records before exporting")
        pairs = self.discrete().round().reshape(-1, 2)
        net = torch.cat([p.flatten() * amp for p, amp in zip(self.layers, SCALES)])
        rows = torch.cat(
            [self.marks.flatten(1), (pairs[:, 0] * 8 + pairs[:, 1]).view(10, -1)], 1
        )
        q = torch.cat([rows.flatten(), (net + 32).round().clamp(0, 63)]).long()
        return "Y34" + "".join(ABC[i] for i in q.tolist())

    def projection(self, w):
        r = torch.cat((torch.ones_like(w[:, :1]), w[:, :15]), 1)
        return F.normalize(r, dim=1) / math.sqrt(12)

    def pool(self, noise, r):
        return (r[:, None] @ noise.reshape(-1, 16, 12, 16).sum(2)).squeeze(1)

    def latent(self, x, code, y):
        return torch.cat(
            [self.pool(x, self.projection(code[y])), x[:, :6, :6].flatten(1)], 1
        )

    def local(self, z):
        phi = torch.cos((self.axis[:, None] + 1) * self.frequency[:6]) * self.damp[:6]
        return torch.einsum(
            "ik,jl,bklc->bijc", phi, phi, z[:, 16:].reshape(-1, 6, 6, 3)
        )

    def coordinates(self, z, net, grain=None):
        sx, sy, dx, dy = (z[:, :3] @ net[5]).unbind(1)
        rx, ry, a, b = (z[:, 10:13] @ net[5]).unbind(1)
        x = self.axis[None, :] * (1 + sx)[:, None] + dx[:, None]
        y = self.axis[None, :] * (1 + sy)[:, None] + dy[:, None]
        ux = rx[:, None] * self.axis + 0.5 * a[:, None] * (1 - self.axis.square())
        uy = ry[:, None] * self.axis + 0.5 * b[:, None] * (1 - self.axis.square())
        if grain is None:
            grain = self.local(z)
        offsets = grain @ net[5][:, 2:]
        xy = torch.stack(
            (
                (x[:, None] + ux[:, :, None]) * z[:, 3, None, None].sign(),
                y[:, :, None] + uy[:, None],
            ),
            3,
        )
        return xy + offsets * D_WARP

    def field(self, code, y, z, net, hint_strength=1.0):
        w = code[y]
        a, b = w[:, :28].reshape(-1, 2, 2, 7).unbind(1)
        phi = torch.cos((self.axis[:, None] + 1) * self.frequency) * self.damp
        h, v = (phi @ a.mT)[:, None], (phi @ b.mT)[:, :, None]
        style = w[:, 28:31] + z[:, 4:7] @ net[6]
        mod = 1 + torch.tanh(w[:, 40:41] * z[:, 7:9])[:, None, None]
        anchors = self.hints[y].permute(0, 2, 3, 1, 4).flatten(3) * hint_strength
        space = torch.cat([h * v * mod, h + v, anchors], 3)
        grain = self.local(z)
        motion = torch.tanh((h + v) * z[:, 7:9][:, None, None]) * 0.082
        loc = self.coordinates(z, net, grain) + motion
        # The shared Gaussian field also varies the class features at two scales.
        ripple = grain - grain.mean((1, 2), keepdim=True)
        detail = torch.cat([ripple, ripple.mean(3, keepdim=True)], 3) * D_TEXTURE
        local = grain @ net[6]
        color_field = (
            style[:, None, None] + D_TONE * (local + local.mean(3, keepdim=True)) / 2
        )
        aligned = F.grid_sample(
            space.permute(0, 3, 1, 2),
            loc,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        tints = (
            w[:, 31:40].reshape(-1, 3, 3)
            * (1 + torch.tanh(w[:, 41:42] * z[:, 10:11]))[:, None]
        )
        extra = D_OBJECT * (z[:, 9:12] @ net[6])
        tints = torch.cat([tints[:, :1] + extra[:, None], tints[:, 1:]], 1)

        def layer(offset):
            shape = aligned[..., offset : offset + 3]
            color = (shape.flatten(1, 2) @ tints).reshape(-1, 32, 32, 3)
            return torch.cat((aligned[..., :4] + detail, shape, color_field + color), 3)

        return layer(4), layer(7), layer(10), z[:, 13:16]

    def step(self, x, s, cond, net):
        norm = (1 + s * s).rsqrt()
        mean = cond[..., 7:] * D_CENTER
        h = (x - mean) * norm
        pad = F.pad(h.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate")
        avg = F.avg_pool2d(F.avg_pool2d(pad, 2, 1), 2, 1).permute(0, 2, 3, 1)
        t = ((s - 1) / (s + 1)).expand_as(h[..., :1])
        ctx = torch.cat([0.5 * (h + avg), avg, t], 3)
        inp = torch.cat([cond, ctx], 3)
        a = torch.tanh(F.linear(inp, net[0], net[1]))
        a = a + torch.tanh(F.linear(a, net[2], net[3]))
        return mean + ((h + avg) * 0.5 + s * F.linear(a, net[4])) * norm

    def sample(self, cond, noise, sig, net):
        return self.stochastic(cond, noise, sig, net, None, None)[0]

    def stochastic(self, cond, noise, sig, net, strength, r):
        a, b, c, p = cond
        x, u = noise * sig[0], p * sig[0]
        if r is not None:
            eta = (torch.rand_like(u[:, :1]) * 1.3 - 0.3).clamp(0, 1) * strength
        for s, t in zip(sig, sig[1:]):
            choice = (4 * u / s.square()).softmax(1)
            i, j, k = choice[:, :, None, None, None].unbind(1)
            clean = self.step(x, s, a * i + b * j + c * k, net)
            if r is None:
                x = clean + (t / s) * (x - clean)
                u = 4 * choice + (t / s) * (u - 4 * choice)
            else:
                up = eta * t * (1 - (t / s) ** 2).sqrt()
                carry = (t * t - up * up).clamp_min(0).sqrt() / s
                extra = up[:, :, None, None] * torch.randn_like(x)
                x = clean + carry[:, :, None, None] * (x - clean) + extra
                u = (
                    4 * choice
                    + carry * (u - 4 * choice)
                    + self.pool(extra, r)[:, 13:16]
                )
        return x, choice

    @staticmethod
    def view(context):
        a, b, c, p = context
        mode = p.argmax(1)[:, None, None, None]
        return torch.where(mode == 0, a, torch.where(mode == 1, b, c))
