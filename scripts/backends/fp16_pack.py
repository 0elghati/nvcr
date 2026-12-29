"""Writes FP16 packs (docs/spec/fp16-pack.md) and lowers the DCVC family's layers to their steps.

A pack holds a codec's networks as lists of GPU steps, their weights in half precision and the compiled kernels, so
NVCR runs them on any NVIDIA GPU from Ampere on without TensorRT and without building engines. The kernels come from
Triton as PTX, which the driver compiles for the GPU it finds. Requires Triton (tested: 3.5.1).
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
import torch

import fp16_kernels

ALIGNMENT = 64
NEWEST_STEPS = {"fixed", "index", "restore", "crop"}  # of version 4; older NVCR reads packs without them
TARGET = ("cuda", 80, 32)  # Ampere: the oldest architecture the kernels are for
# Within 3 % of the best tile for every DCVC-RT layer on an RTX 4070; few output channels need more tiles.
# The tile does not change a single bit of the result.
CONV_TILE, NARROW_TILE = dict(BM=128, BN=128, BK=32), dict(BM=128, BN=64, BK=32)
# Four sums per output only fit into the registers of half a tile; without that, Triton leaves the tensor cores unused.
CHUNKED_TILE = dict(BM=64, BN=128, BK=32)


def without_debug_information(ptx: str) -> str:
    """Triton names the folder it ran in, twice. The driver looks there whenever it compiles the kernel."""
    ptx = re.sub(r"^\s*\.section\s+\.debug_\w+\s*\{[^}]*\}\n?", "", ptx, flags=re.M)
    ptx = re.sub(r"^\s*\.(file|loc)\s.*\n", "", ptx, flags=re.M)
    if re.search(r"\.debug_|\.file|\.loc\s", ptx):
        raise RuntimeError("the kernel still has debug information")
    return ptx


def compile_kernel(fn, pointers, integers, constants, multiples_of_16, warps, stages):
    """PTX, entry name and shared memory of one kernel. Pointers are half-precision and 16-byte aligned; NEXT is an
    offset between two of them."""
    import triton
    from triton.backends.compiler import GPUTarget

    target = GPUTarget(*TARGET)
    signature = {**{name: "*fp16" for name in pointers}, **{name: "i64" if name == "NEXT" else "i32" for name in integers},
                 **{name: "constexpr" for name in constants}}
    index = {name: i for i, name in enumerate(fn.arg_names)}
    attributes = {(index[name],): [["tt.divisibility", 16]] for name in [*pointers, *multiples_of_16]}
    source = triton.compiler.ASTSource(fn=fn, constexprs=constants, signature=signature, attrs=attributes)
    options = triton.compiler.make_backend(target).parse_options({"num_warps": warps, "num_stages": stages})
    kernel = triton.compile(source, target=target, options=options.__dict__)
    if getattr(kernel.metadata, "global_scratch_size", 0) or getattr(kernel.metadata, "profile_scratch_size", 0):
        raise RuntimeError(f"{fn.__name__}: kernels with scratch memory are not supported")
    return without_debug_information(kernel.asm["ptx"]), kernel.metadata.name, kernel.metadata.shared


class Pack:
    def __init__(self):
        self.data, self.offsets, self.kernels, self.kernel_index, self.programs = bytearray(), {}, [], {}, []

    def blob(self, content: bytes) -> list[int]:
        """[offset, bytes] of the content; equal contents, such as weights that two programs share, are stored once."""
        digest = hashlib.sha256(content).digest()
        if digest not in self.offsets:
            self.data += bytes(-len(self.data) % ALIGNMENT)
            self.offsets[digest] = len(self.data)
            self.data += content
        return [self.offsets[digest], len(content)]

    def half(self, tensor) -> list[int]:
        values = tensor.detach().cpu().float().numpy().astype(np.dtype("<f2"))
        assert np.isfinite(values).all()
        return self.blob(np.ascontiguousarray(values).tobytes())

    def kernel(self, key, build) -> int:
        if key not in self.kernel_index:
            (ptx, entry, shared), warps, rows, columns = build()
            self.kernel_index[key] = len(self.kernels)
            self.kernels.append({"entry": entry, "code": self.blob(ptx.encode() + b"\0"), "shared_bytes": shared,
                                 "warps": warps, "block_rows": rows, "block_columns": columns})
        return self.kernel_index[key]

    def conv_kernel(self, outer, inner, act=False, chunks=1, residuals=0, scaled=False, pair=False) -> int:
        tile = CHUNKED_TILE if chunks > 2 else NARROW_TILE if outer <= 128 else CONV_TILE

        def build():
            constants = dict(PAIR=pair, ACT=act, CHUNKS=chunks, RES=residuals, SCALE=scaled, **tile)
            sizes = ["O", "K", "N", "SX", "SR", "SS", "SO", "K1", "NEXT"]
            multiples = [name for name in sizes if name not in ("O", "K", "K1")] + (["K"] if inner % 16 == 0 else [])
            code = compile_kernel(fp16_kernels.conv1x1, ["w_ptr", "x_ptr", "b_ptr", "r_ptr", "s_ptr", "q_ptr", "out_ptr"],
                                  sizes, constants, multiples, 4, 3)
            return code, 4, tile["BM"], tile["BN"]
        return self.kernel((tile["BN"], inner % 16 == 0, act, chunks, residuals, scaled, pair), build)

    def write(self, path: Path) -> None:
        newest = any(step["op"] in NEWEST_STEPS for program in self.programs for step in program.steps)
        document = {"format": f"nvcr.fp16-pack.v{4 if newest else 3}", "data_bytes": len(self.data), "kernels": self.kernels,
                    "programs": [program.document() for program in self.programs]}
        header = json.dumps(document, separators=(",", ":")).encode()
        padding = bytes(-(16 + len(header)) % ALIGNMENT)
        path.write_bytes(b"NVCRF16\n" + struct.pack("<Q", len(header)) + header + padding + bytes(self.data))


class Program:
    """One stage. Tensors are numbered; every method appends the steps of a layer and returns its output."""

    def __init__(self, pack: Pack, name: str):
        self.pack, self.name = pack, name
        self.tensors, self.inputs, self.outputs, self.steps = [], [], [], []
        pack.programs.append(self)

    def document(self):
        return {"name": self.name, "tensors": self.tensors, "inputs": self.inputs, "outputs": self.outputs,
                "steps": self.steps}

    def tensor(self, name, channels, kind="half") -> int:
        self.tensors.append({"name": name, "channels": int(channels), **({} if kind == "half" else {"type": kind})})
        return len(self.tensors) - 1

    def input(self, name, channels, kind="half") -> int:
        self.inputs.append(self.tensor(name, channels, kind))
        return self.inputs[-1]

    def output(self, tensor, name) -> int:
        self.tensors[tensor]["name"] = name
        self.outputs.append(tensor)
        return tensor

    def channels(self, tensor) -> int:
        return self.tensors[tensor]["channels"]

    def step(self, op, inputs, channels, kind="half", **fields) -> int:
        output = self.tensor(f"{op}#{len(self.steps)}", channels, kind)
        self.steps.append({"op": op, "inputs": list(inputs), "output": output, **fields})
        return output

    def layer(self, weight, bias, kernel=0):
        return {"weights": self.pack.half(weight), "bias": self.pack.half(bias), "kernel": kernel}

    def product(self, weight, bias, inputs, scale=None) -> int:
        """A 1x1 convolution of one tensor, or of two as if they were concatenated."""
        assert weight.shape[1] == sum(self.channels(x) for x in inputs)
        bias = weight.new_zeros(weight.shape[0]) if bias is None else bias
        kernel = self.pack.conv_kernel(*weight.shape, scaled=scale is not None, pair=len(inputs) == 2)
        return self.step("conv", [*inputs] if scale is None else [*inputs, scale], weight.shape[0],
                         scaled=int(scale is not None), **self.layer(weight, bias, kernel))

    def conv(self, m, x, scale=None) -> int:
        size, stride, padding = m.kernel_size[0], m.stride[0], m.padding[0]
        assert m.groups == 1 and m.kernel_size == (size, size) and m.stride == (stride, stride) and m.padding == (padding, padding)
        if size > 1:
            x = self.step("unfold", [x], self.channels(x) * size * size, kernel=size, stride=stride, padding=padding)
        return self.product(m.weight.flatten(1), m.bias, x if isinstance(x, tuple) else (x,), scale)

    def block(self, m, x, scale=None, adapt=True) -> int:
        """DepthConvBlock. DCVC-RT's feed-forward half sums two halves of its channels, DCVC-UF's four interleaved ones."""
        if m.adaptor is not None and adapt:
            x = self.conv(m.adaptor, x)
        channels, conv = self.channels(x), self.pack.conv_kernel
        chunks, expand, bias = 2, m.ffn[0].weight.flatten(1), m.ffn[0].bias
        if hasattr(m.ffn[1], "wsilu"):
            chunks = 4
            expand, bias = (t.unflatten(0, (-1, 4)).transpose(0, 1).flatten(0, 1) for t in (expand, bias))
        inner, hidden = m.dc[0].out_channels, m.ffn[2].in_channels
        parts = [(m.dc[0].weight.flatten(1), m.dc[0].bias, conv(inner, channels, act=True)),
                 (m.dc[2].weight.flatten(1), m.dc[2].bias),
                 (m.dc[3].weight.flatten(1), m.dc[3].bias, conv(channels, inner, residuals=1)),
                 (expand, bias, conv(hidden, channels, act=True, chunks=chunks)),
                 (m.ffn[2].weight.flatten(1), m.ffn[2].bias,
                  conv(channels, hidden, residuals=2 if m.shortcut else 1, scaled=scale is not None))]
        layers = [self.layer(*part) for part in parts]
        return self.step("block", [x] if scale is None else [x, scale], channels, scaled=int(scale is not None),
                         inner=inner, hidden=hidden, chunks=chunks, layers=layers)

    def shuffle(self, x, factor, clamped=False) -> int:
        return self.step("shuffle", [x], self.channels(x) // factor ** 2, factor=factor, clamped=int(clamped))

    def unshuffle(self, x, factor) -> int:
        return self.step("unshuffle", [x], self.channels(x) * factor ** 2, factor=factor)

    def picture(self, luma, chroma, centered=False) -> int:
        """8-bit 4:2:0 planes of pictures as three channels each, from 0 to 1 or, centered, from -1/2 to 1/2."""
        return self.step("picture", [luma, chroma], 3 * self.channels(luma), centered=int(centered))

    def bytes(self, x, first, channels, factor, centered=False, shift=None) -> int:
        """Channels of each picture in 8 bits, or the means of their 2x2 cells, rounded to the nearest. Pictures of
        integers, which count 2^-shift, are converted exactly. Up to NVCR 1.9.3 `nearest` had to ask for the rounding."""
        return self.step("bytes", [x], channels, "uint8", first=first, factor=factor, centered=int(centered),
                         nearest=1, **({} if shift is None else {"shift": shift}))

    def real(self, x, shift) -> int:
        """Integers that count 2^-shift."""
        return self.step("real", [x], self.channels(x), shift=shift)

    def fixed(self, x, shift, first=0, channels=None, groups=None, least=None, most=None) -> int:
        """The reverse, of the channels from `first` on. `groups` as in choose(); the limits count 2^-shift too."""
        limits = {name: value for name, value in (("least", least), ("most", most)) if value is not None}
        return self.step("fixed", [x], channels or self.channels(x), "int32", shift=shift, first=first,
                         **({} if groups is None else {"groups": groups}), **limits)

    def index(self, x, shift, edges, threshold, skipped, first=0, channels=None, groups=None) -> int:
        """How many edges are not above each scale, or `skipped` for scales up to the threshold; both count 2^-shift."""
        return self.step("index", [x], channels or self.channels(x), "int32", shift=shift, first=first,
                         edges=self.pack.blob(np.asarray(edges, np.int32).tobytes()), threshold=threshold, skipped=skipped,
                         **({} if groups is None else {"groups": groups}))

    def restore(self, symbols, means, before, channels, shift, groups, steps=None, kind="half") -> int:
        """`before`, or 0, with symbol + mean in place of the active values, all of it times `steps`. Symbols and means
        have all channels or only a group's worth. As halves or as integers that count 2^-shift."""
        assert steps is None or before is not None
        inputs = [x for x in (symbols, means, before, steps) if x is not None]
        return self.step("restore", inputs, channels, kind, shift=shift, groups=groups)

    def crop(self, x, like) -> int:
        """The top left of x, with the size of `like`."""
        return self.step("crop", [x, like], self.channels(x))

    def pad(self, x, multiple) -> int:
        return self.step("pad", [x], self.channels(x), factor=multiple)

    def round(self, x, shift) -> int:
        """Whole numbers from -128 to 127, counted in 2^-shift."""
        return self.step("round", [x], self.channels(x), "int32", shift=shift)

    def choose(self, x, steps, means, shift, groups, indexes=None, skipped=None) -> int:
        """The symbols of the active values; `groups` names their channel group for each parity of row and column.
        Values with the index `skipped` get 0. Steps of one channel, or of one position, are the same for all."""
        some = ([], {}) if indexes is None else ([indexes], {"skipped": skipped})
        return self.step("choose", [x, steps, means, *some[0]], self.channels(means), "int32", shift=shift, groups=groups, **some[1])

    def update(self, x, steps, means, indexes, before, shift, groups, skipped) -> int:
        """The symbols of all channels after one more spatial step; values with the index `skipped` get 0."""
        inputs = [x, steps, means, indexes, *([] if before is None else [before])]
        return self.step("update", inputs, self.channels(x), "int32", shift=shift, groups=groups, skipped=skipped)

    def rows(self, symbols, indexes) -> int:
        return self.step("rows", [symbols, indexes], self.channels(symbols), "int16")

    def scale(self, x, factors) -> int:
        return self.step("scale", [x, factors], self.channels(x))

    def fused(self, first, second, x, y, scale=None) -> int:
        """second(concat(first(x), y)) for two 1x1 convolutions, as one product: nothing non-linear lies between."""
        split = first.out_channels
        head, tail = second.weight.flatten(1).double().split((split, second.in_channels - split), 1)
        weight = torch.cat((head @ first.weight.flatten(1).double(), tail), 1)
        return self.product(weight, second.bias.double() + head @ first.bias.double(), (x, y), scale)

    def concat(self, *tensors) -> int:
        """Inputs of different sizes are cropped to the smallest."""
        return self.step("concat", tensors, sum(self.channels(t) for t in tensors))

    def run(self, m, x, scale=None) -> int:
        """Any of the family's layers. `scale` multiplies the result of the last one. `x` can be two tensors where the
        first layer starts with a 1x1 convolution."""
        kind = type(m).__name__
        if kind == "Sequential":
            for layer in m[:-1]:
                x = self.run(layer, x)
            return self.run(m[-1], x, scale)
        if kind == "Conv2d":
            return self.conv(m, x, scale)
        if kind == "DepthConvBlock":
            return self.block(m, x, scale)
        if kind == "ResidualBlockUpsample":
            return self.run(m.conv, self.run(m.up, x), scale)
        if kind == "ResidualBlockWithStride2":
            if m.down.in_channels == 4 * self.channels(x):  # DCVC-UF unshuffles in front of a 1x1 convolution
                x = self.unshuffle(x, 2)
            return self.run(m.conv, self.conv(m.down, x), scale)
        assert scale is None, kind
        if kind == "PixelShuffle":
            return self.shuffle(x, m.upscale_factor)
        if kind == "SubpelConv2x":
            return self.run(m.conv, x)
        raise TypeError(f"no FP16 step for {kind}")
