"""nvcr.fx.v2 layer lowering shared by the DCVC-family exporters (docs/spec/numerics-fx-v2.md).

The networks are converted ones: the released model's layers with weights of 8 bits, and for every tensor a grid that says
what its bytes or wide numbers stand for. A converted checkpoint holds all of that. The codec's exporter
(scripts/backends/<codec>/export_fx_v2_programs.py) puts grids on the tensors of the released network, restore() fills
them, and the emitter here writes the layers as nodes of a program. Programs are written as in dcvc_fx.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import dcvc_fx as fx

WHOLE = 12582912.0  # W of the specification: the kernels' sums are numbers around this one
RANGE = {"byte": (128, 255), "wide": (32512, 65279), "int32": (0, 1)}  # a layer's results, wide ones in sixteenths, are 0 ... 1
SLOPE = 0.5905  # of the formula in place of WSiLU
# Which of its 4x4 samples of a chroma plane each of 8x8 pixels shows; the layers that draw make every sample once.
CHROMA = [row // 2 * 4 + column // 2 for row in range(8) for column in range(8)]


# ---- what a converted checkpoint holds -------------------------------------------------------------------------------
class Grid(nn.Module):
    """A tensor's step per channel, and what its middle (wide) or its zero (bytes) is. `share` neighbours in `order` have
    the same. Such a group can have several bytes per channel (`parts`), each for a piece of the range, with steps
    `ratio` times those of the piece before."""
    kept = ("size", "start", "order", "parts", "ratio")

    def __init__(self, wide, share=1):
        super().__init__()
        self.wide, self.share = wide, share

    def spread(self, v):
        return v if self.share == 1 else v[self.order.argsort() // self.share]

    step = property(lambda self: self.spread(self.size.exp()))  # size is the step's logarithm
    base = property(lambda self: self.spread(self.start))


class Joined:
    """The grids of two wide tensors that lie side by side."""
    wide = True

    def __init__(self, *parts):
        self.parts = parts

    step = property(lambda self: torch.cat([g.step for g in self.parts]))
    base = property(lambda self: torch.cat([g.base for g in self.parts]))


class Inside(nn.Module):
    """The grids inside a DepthConvBlock: x is what it reads, or the y of the block before it. source and piece say, if
    channels of t have several bytes, which channel and which piece of its range each byte is; hsource and hpiece of h."""
    kept = ("source", "piece", "hsource", "hpiece")

    def __init__(self, group):
        super().__init__()
        self.x, self.mid, self.y, self.d = Grid(True), Grid(True), Grid(True), Grid(False)
        self.t, self.h = Grid(False, 16), Grid(False, 16 // group)


class Mixed(nn.Module):
    """y = a (q * (b x + inner)) + bias as one layer, with q the numbers of a QP and rounded weights for every QP."""
    kept = ("a", "b", "bias", "inner", "offset", "shift", "factor")
    kernel_size = (1, 1)
    out_channels = property(lambda self: len(self.a))

    def sets(self, q):
        """The weights, constants and factors for each QP, whose numbers are the rows of q."""
        q, a, b, bias, inner, offset, shift, factor = numbers(q.flatten(1), *(getattr(self, k) for k in self.kept))
        return {"weights": (a * q[:, None]) @ b + offset, "biases": (inner * q) @ a.T + bias + shift, "factors": factor}


def restore(net, state):
    """Gives the layers and grids of net what a converted checkpoint has under their names, sizes included."""
    for name in [name for name in state if name.endswith(".parts")]:
        state.setdefault(f"{name[:-5]}ratio", torch.ones_like(state[name]))  # DCVC-RT's has no ratios: all are 1
    for name, m in net.named_modules():
        for key in getattr(m, "kept", ()):
            m.register_buffer(key, state.get(f"{name}.{key}"))
        if isinstance(m, nn.Conv2d):
            weight, bias = state[f"{name}.weight"], state.get(f"{name}.bias")
            m.weight, m.bias = nn.Parameter(weight), None if bias is None else nn.Parameter(bias)
            m.groups = len(weight) if m.groups > 1 else 1
            m.in_channels, m.out_channels = weight.shape[1] * m.groups, len(weight)
            if f"{name}.factor" in state:
                m.register_buffer("factor", state[f"{name}.factor"])
    net.load_state_dict(state)  # strict: all of the checkpoint is in its place, and nothing is left of the released weights
    for m in net.modules():
        if hasattr(m, "inside"):
            depthwise = m.dc[2]
            depthwise.register_buffer("factor", depthwise.weight.detach().abs().amax((1, 2, 3)).clamp(min=1e-9) / 127)


def follow(blocks, *chain):
    """Each of these blocks reads the result of the one before it."""
    for a, b in zip(chain, chain[1:]):
        blocks[b].inside.x = blocks[a].inside.y


def piled(parts, share):
    """How the bytes of channels with several lie in memory, in two parts of which the first is whole groups of 32
    channels: one of each group of `share` channels, and the others. Of each group there, which group of channels it is
    and which piece of their range."""
    parts = parts.long()
    more = torch.repeat_interleave(torch.arange(len(parts)), parts - 1)
    first = torch.cat((more.new_zeros(1), (parts - 1).cumsum(0)))[:-1]
    out = [(torch.arange(len(parts)), torch.zeros_like(parts)), (more, torch.arange(len(more)) - first[more] + 1)]
    if len(more) and len(parts) * share % 32:
        assert len(more) * share % 32 == 0
        out.reverse()
    return out


def whole(parts, ratio):
    """How often the range of a channel's first byte fits into that of so many."""
    return torch.where(ratio == 1, parts, (ratio ** parts - 1) / (ratio - 1).clamp(min=1))


# ---- program nodes ---------------------------------------------------------------------------------------------------
class Wide:
    """A wide tensor and its grid."""

    def __init__(self, id, grid):
        self.id, self.grid = id, grid


def numbers(*tensors):
    return [t.detach().double() for t in tensors]


def ladder(q):
    """The numbers of every QP, as rows."""
    return q.detach().double().flatten(1)


class Repeated:
    """The grid of a wide tensor whose channels are the positions under a kernel."""
    wide = True

    def __init__(self, step, base):
        self.step, self.base = step, base


class Emitter(fx.Emitter):
    group = 4  # outputs of a block's wide layer per sum; a codec whose blocks add other ones also changes lines()

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.depth, self.made, self.kept = 0, {}, []

    def lines(self, order, group, sums):
        """The rows whose sums are the channels in this order. sums: how many there are in all."""
        return (order[:, None] * group + torch.arange(group)).flatten()

    def blob(self, v, dtype=np.float32):
        v = np.asarray(v, np.float64)
        assert np.isfinite(v).all() and np.abs(v).max() <= 2 ** 30
        return self.p.blob(v.astype(dtype), dtype)

    # ---- between int32 at 2^-fa and the grids ----
    def rescale(self, x, type, factor, constant, label):
        low, span = RANGE[type]
        return self.p.node("rescale", [x], self.p.channels(x), label, type,
                           factor=self.blob(factor.flatten() / span), constant=self.blob((constant.flatten() + low) / span))

    def wide(self, x, g):
        s, m = numbers(g.step, g.base)
        key = (x, tuple(s.tolist()), tuple(m.tolist()))
        if key not in self.made:
            self.made[key] = self.rescale(x, "wide", 256 / s * 2.0 ** -self.fa, 136 - 256 * m / s, "wide")
        return Wide(self.made[key], g)

    def value(self, x):
        """int32 again."""
        if not isinstance(x, Wide):
            return x
        s, m = numbers(x.grid.step, x.grid.base)
        q = 2.0 ** self.fa
        return self.rescale(x.id, "int32", q * s / 256, q * (m - s / 2), "value")

    # ---- layers on bytes. An input number b stands for (b + e) steps. ----
    def integers(self, layer, step=None):
        w, f = layer.weight.detach().double().flatten(1), layer.factor.double()
        w = w if step is None else w * step
        return (w / f[:, None]).round().clamp(-127, 127), f

    def bias(self, layer):
        return torch.zeros(layer.out_channels, dtype=torch.float64) if layer.bias is None else layer.bias.detach().double()

    def linear(self, layer, x, step, e, out, residuals=()):
        q, f = self.integers(layer, step)
        s, m = numbers(out.step, out.base)
        real = self.bias(layer) + f * (q @ e) - m
        low, span = RANGE["wide"]
        ratios = []
        for r in residuals:
            rs, rm = numbers(r.grid.step, r.grid.base)
            real += rm - rs / 2
            ratios.append(rs / s / span)
        factor = 256 * f / s / span
        more = {"ratio": self.blob(torch.cat(ratios))} if ratios else {}
        return Wide(self.p.node("gemm8", [x, *(r.id for r in residuals)], len(q), self.names[id(layer)], "wide",
                                in_channels=q.shape[1], out_channels=len(q), group=1,
                                weights=self.p.blob(q.numpy(), np.int8), factor=self.blob(factor),
                                constant=self.blob((256 * real / s + 136 + low) / span - WHOLE * factor), **more), out)

    def curved(self, layer, x, step, e, out, group):
        """An activated layer's bytes, with the channels that share a scale next to each other. A channel with several has a
        piece of its range in each. Also the channels in this order, and their steps and zeros."""
        q, f = self.integers(layer, step)
        s, z = numbers(out.step, out.base)
        share = 16 // group
        order = out.order.view(-1, share)
        s, z = s[order], z[order]
        assert (s == s[:, :1]).all() and (z == z[:, :1]).all(), self.names[id(layer)]
        halves = [v for v in piled(out.parts, share) if len(v[0])]  # what is there more is a small product of its own
        which, piece = (torch.cat(v) for v in zip(*halves))
        order, s, z, at = order[which].flatten(), s[which, 0], z[which, 0], None
        bias, ratio = self.bias(layer), out.ratio.double()[which]
        low, s = whole(piece, ratio) - z / 255, s * ratio ** piece  # where each begins, in ranges of the first one
        for part in torch.arange(len(which)).split([len(v[0]) for v in halves]):
            lines = self.lines(order.view(-1, share)[part].flatten(), group, layer.out_channels // group)
            w, k, b = q[lines], f[lines], bias[lines]
            now = self.p.node("gemm8", [x], len(part) * share, self.names[id(layer)], "byte", in_channels=w.shape[1],
                              out_channels=len(w), group=group, weights=self.p.blob(w.numpy(), np.int8),
                              factor=self.blob(k), constant=self.blob(b + k * (w @ e) - WHOLE * k),
                              slope=self.blob([-SLOPE]), scale=self.blob(1 / (2 * 255 * s[part])),
                              offset=self.blob(-(low / ratio ** piece)[part]))
            at = now if at is None else self.moved("concat", [at, now], len(order), "byte")
        return at, order, s.repeat_interleave(share), (z * (piece == 0)).repeat_interleave(share)

    def filtered(self, layer, x, ts, tz, out, order):
        """ts, tz: steps and zeros of x as it lies in memory. order: the layer's channels likewise."""
        q, f = self.integers(layer)
        q, f, b, s, z = (v[order] for v in (q, f, self.bias(layer), *numbers(out.step, out.base)))
        factor = f * ts / (255 * s)
        constant = ((b + f * ts * (128 - tz) * q.sum(1)) / s + z) / 255 - WHOLE * factor
        return self.p.node("depthwise8", [x], len(q), self.names[id(layer)], "byte", weights=self.p.blob(q.numpy(), np.int8),
                           factor=self.blob(factor), constant=self.blob(constant), outside=self.blob(tz - 128, np.int8))

    def pixels(self, layer, x):
        """Bytes of a picture: 255 (y + 1/2) - 128, from all bits of a wide tensor."""
        return self.last(layer, x, "byte", base=0.5)

    def last(self, layer, x, type, scale=1.0, base=0.0, row=None, weights=None, biases=None, factors=None, rows=None):
        """The last layer of a network, which reads all bits. Its result r becomes the number r scale + base, of which a byte
        is 255 times that less 128. row: a tensor that chooses one of the rows of `scale`, or one of the sets `weights`,
        `biases` and `factors` of a Mixed layer. x: a wide tensor, or bytes with their steps and what must be added to them.
        rows: which of the layer's rows, in which order."""
        if isinstance(x, Wide):
            (s, m), at, unit = numbers(x.grid.step, x.grid.base), x.id, 1 / 16
            e = m / s - 0.5
        else:
            (at, s, e), unit = x, 1.0
        rows = torch.arange(layer.out_channels) if rows is None else rows
        if weights is None:
            q, f = (v[None] for v in self.integers(layer, s))
            b = self.bias(layer)
        else:
            q, f, b = (weights * s / factors[..., None]).round().clamp(-127, 127), factors, biases
        q, f, b = q[:, rows], f[:, rows], b[..., rows]  # [set, row, input], [set, row]
        scale, base = (torch.as_tensor(v, dtype=torch.float64) for v in (scale, base))
        factor, constant = torch.broadcast_tensors(f * unit * scale, (b + f * (q @ e)) * scale + base)
        return self.p.node("gemm8", [at] if row is None else [at, row], len(rows), self.names[id(layer)], type,
                           in_channels=q.shape[2], out_channels=len(rows), group=1, weights=self.p.blob(q.numpy(), np.int8),
                           factor=self.blob(factor.flatten()), constant=self.blob(constant.flatten()))

    def moved(self, op, x, channels, type, outside=None, **fields):
        more = {} if outside is None else {"outside": self.blob(outside, np.int32)}
        return self.p.node(op, x if isinstance(x, list) else [x], channels, op, type, **fields, **more)

    def entered(self, layer, parts, out):
        """An input layer on tensors on grids side by side, or pictures' bytes with none, as a wide tensor."""
        x, steps, more = None, [], []
        for part in parts:
            if part.grid is None:
                s, e = torch.tensor([[1 / 255], [128.0]], dtype=torch.float64).expand(2, self.p.channels(part.id))
            else:
                s, b = numbers(part.grid.step, part.grid.base)
                e = b / s if part.grid.wide else 128 - b
            x = part.id if x is None else self.moved("concat", [x, part.id], self.p.channels(x) + self.p.channels(part.id), "byte")
            steps.append(s)
            more.append(e)
        return self.linear(layer, x, torch.cat(steps), torch.cat(more), out)

    def strided(self, layer, x, g):
        """What a layer with a kernel multiplies, of a tensor on the grid g: for linear() or last()."""
        k, stride = layer.kernel_size[0], layer.stride[0]
        s, b = (v.repeat_interleave(k * k) for v in numbers(g.step, g.base))
        type, zero = ("wide", (8 - 16 * b / s).round().clamp(-2032, 2047)) if g.wide else ("byte", b - 128)
        if k == stride:
            return self.moved("pixel_unshuffle", x, len(s), type, factor=k), s, 128 - b
        x = self.moved("im2col", x, len(s), type, zero[::k * k], kernel=k, stride=stride)
        return Wide(x, Repeated(s, b)) if g.wide else (x, s, 128 - b)

    def network(self, blocks, x):
        """A chain of blocks, the first of which gets x behind its input layer."""
        x = self.block(blocks[0], x)
        return self.inner(blocks[1:], x) if len(blocks) > 1 else x

    def exactly(self, layer, weight, bias):
        """The layer with these weights, of which 16 bits stay."""
        new = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=True)
        new.weight.data, new.bias.data, new.bits = weight[..., None, None], bias, 16
        self.names[id(new)] = self.names[id(layer)]
        self.kept.append(new)
        return new

    def enter(self, m, x):
        """What a block's sum begins with."""
        g = m.inside
        if hasattr(m, "sources"):
            if isinstance(x, Wide):  # the upper bits of a block's result
                (s, b), at = numbers(x.grid.step, x.grid.base), x.id
                assert m.sources[0] is x.grid
                e = b / s
            else:
                s, z = numbers(torch.cat([v.step for v in m.sources]), torch.cat([v.base for v in m.sources]))
                at, e = self.rescale(x, "byte", 2.0 ** -self.fa / s, z - 128, "bytes"), 128 - z
            return self.linear(m.adaptor, at, s, e, g.x)
        if m.adaptor is not None:
            x = self.conv(m.adaptor, x)
        return x if isinstance(x, Wide) else self.wide(x, g.x)

    def dcb(self, m, x):
        return self.block(m, self.enter(m, x)) if hasattr(m, "inside") else super().dcb(m, x)

    def block(self, m, x):
        """The block after its input layer."""
        g = m.inside
        assert x.grid is g.x, self.names[id(m)]
        (xs, xm), (ms, mm) = numbers(g.x.step, g.x.base), numbers(g.mid.step, g.mid.base)
        t, order, ts, tz = self.curved(m.dc[0], x.id, xs, xm / xs, g.t, 1)
        if g.source is not None:  # these layers have a channel for every byte, in the same order
            assert (g.source == order).all(), self.names[id(m)]
            order = torch.arange(len(order))
        u = self.filtered(m.dc[2], t, ts, tz, g.d, order)
        ds, dz = (v[order] for v in numbers(g.d.step, g.d.base))
        mid = self.linear(self.reordered(m.dc[3], order), u, ds, 128 - dz, g.mid, [x])
        h, order, hs, hz = self.curved(m.ffn[0], mid.id, ms, mm / ms, g.h, self.group)
        if g.hsource is not None:
            assert (g.hsource == order).all(), self.names[id(m)]
            order = torch.arange(len(order))
        return self.linear(self.reordered(m.ffn[2], order), h, hs, 128 - hz, g.y, [mid, x] if m.shortcut else [mid])

    def reordered(self, layer, order):
        """The layer for inputs in another order. Its factors stay."""
        new = nn.Conv2d(len(order), layer.out_channels, 1, bias=layer.bias is not None)
        new.weight.data, new.bias = layer.weight.data[:, order], layer.bias
        new.register_buffer("factor", layer.factor)
        self.names[id(new)] = self.names[id(layer)]
        self.kept.append(new)  # so that its id stays its own
        return new

    def hyper_code(self, net, y):
        """The encoder's outputs behind its latents y: z as whole numbers, and the same at 2^-fa."""
        p, channels = self.p, self.p.channels(y)
        z = self.run(net.hyper_encoder.conv, p.node("pad", [y], channels, "pad", factor=4))
        z = self.clamp(p.node("affine", [z], 128, "round", alpha=1, beta=0, shift=self.fa), -128, 127, "clamp")
        p.output(z, "z_symbols")
        p.output(p.node("affine", [z], 128, "fixed", alpha=2 ** self.fa, beta=0, shift=0), "z_fixed")

    # ---- layers that stay with 16-bit data; their weights are multiples of 256, which the kernels multiply as bytes ----
    def params(self, conv):
        if getattr(conv, "bits", 8) == 16:
            return super().params(conv)
        s = (8 - torch.log2(conv.factor.double())).round().long()
        w = conv.weight.detach().double()
        multiples = lambda: torch.floor(torch.ldexp(w, (s - 8).to(torch.int32).view(-1, 1, 1, 1)) + 0.5).clamp(-127, 127).long()
        while (large := multiples().abs().flatten(1).sum(1) > 64000).any():  # their sums would not fit 32 bits
            s = s - large.long()
        q = 256 * multiples()
        k = self.k.get(self.names[id(conv)], 0)
        s = s - k
        b = torch.floor(torch.ldexp(self.bias(conv), (s + self.fa).to(torch.int32)) + 0.5).long()
        return q, b, s, k

    def gemm(self, conv, x, *a, **k):
        return super().gemm(conv, self.value(x), *a, **k)

    def conv(self, conv, x, **k):
        return super().conv(conv, self.value(x), **k)

    def shuffle(self, x, *a, **k):
        return super().shuffle(self.value(x), *a, **k)

    def inner(self, m, x):
        """The result as it comes, for a layer that can use that."""
        self.depth += 1
        x = super().run(m, x)
        self.depth -= 1
        return x

    def run(self, m, x):
        x = self.inner(m, x)
        return x if self.depth else self.value(x)


# ---- entry point -----------------------------------------------------------------------------------------------------
SPEED_STAGES = ("p_encode", "p_display")  # not normative: programs for their speed, outside normative/


def main(description, root_option, stages, converted_sha256, load, equip, emitter, entropy_assets):
    """The command line of both exporters. load(root): the released network from Microsoft's code and checkpoint, checked."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument(root_option, dest="root", type=Path, required=True, help="Microsoft's code, with checkpoints/ in it")
    ap.add_argument("--converted", type=Path, required=True, help="the converted checkpoint")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--stages", nargs="*", default=list(stages))
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    digest = hashlib.sha256(args.converted.read_bytes()).hexdigest()
    if digest != converted_sha256:
        raise SystemExit(f"{args.converted}: SHA-256 {digest}, expected {converted_sha256}")
    sys.path.insert(0, str(args.root))
    net = load(args.root)
    entropy = entropy_assets(net, cfg)
    delta = fx.wsilu_delta_table(cfg["fa"], cfg["wsilu_range"], cfg["wsilu_shift"])
    (args.output_dir / "normative").mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        equip(net)
        restore(net, torch.load(args.converted, map_location="cpu", weights_only=True))
        names = {id(m): f"p.{n}" for n, m in net.named_modules()}
        for stage in args.stages:
            program = fx.Program(stage, cfg["fa"], "nvcr.fx.v2")
            stages[stage](emitter(program, cfg, dict(names), cfg["input_shifts"], delta), net, entropy)
            # The models in use were written on Windows, and their streams name them with this line ending.
            program.write(args.output_dir if stage in SPEED_STAGES else args.output_dir / "normative", newline="\r\n")
            print(f"{stage}: {len(program.nodes)} nodes, {len(program.data)} bytes", flush=True)
