#!/usr/bin/env python3
"""Exports the 8-bit pictures between keyframes of DCVC-UF HT-S as nvcr.fx.v2 programs (docs/spec/numerics-fx-v2.md).

Reads the pinned cvpr2026 checkpoint with the pinned DCVC-UF model code, puts the converted checkpoint in its place, and
writes <stage>.fxprog.json and <stage>.fxw: the normative stages into normative/, and p_encode and p_display, which only
have to be fast, next to it. ../cuda_bundle.py makes a model directory of them and of the files for keyframes, which are
those of nvcr.fx.v1. The layers are lowered in ../dcvc_fx_v2.py.

In a converted network every running sum is in turned channels, of which 8 bits say more. Where a sum is multiplied by
the numbers of a QP, a layer `back` turns it back first.

usage: export_fx_v2_programs.py --dcvcuf-root DIR --converted FILE --config configs/numerics/dcvcuf-fx-v2.json \
           --output-dir DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import dcvc_fx_v2 as fx2  # noqa: E402
import export_fx_programs as v1  # noqa: E402
from dcvc_fx_v2 import Grid, Inside, Mixed, follow, numbers  # noqa: E402

CONVERTED_SHA256 = "2b3ef4bfd920cbce3488cb9bdf92715a8e946a5dec163a70fe3ce91347e32324"


class Emitter(fx2.Emitter, v1.Emitter):
    pass


def load(root):
    from src.models.video_model_ht import DMC, ModelStructure
    return v1.load(root / "checkpoints/cvpr2026_video_hts.pth.tar", v1.VIDEO_SHA256, DMC(ModelStructure.HTS))


def equip(net):
    """Puts grids on the network's tensors, and the layers of the converted network in their places."""
    from src.layers.layers import DepthConvBlock
    blocks = {n: m for n, m in net.named_modules() if isinstance(m, DepthConvBlock) and not n.startswith("hyper_encoder.")}
    # Most results of the hyper encoder are small differences of large numbers.
    for m in net.hyper_encoder.modules():
        m.bits = 16
    for m in blocks.values():
        m.inside = Inside(4)
    for name in blocks:
        stem, _, k = name.rpartition(".")
        if k.isdigit() and f"{stem}.{int(k) + 1}" in blocks:
            follow(blocks, name, f"{stem}.{int(k) + 1}")
    follow(blocks, "hyper_decoder.conv.1.conv", "hyper_decoder.conv.2")
    for k in (1, 2, 3):  # any of them comes before the same block
        blocks[f"y_spatial_prior_adaptor_{k}"].inside.y = blocks["y_spatial_prior.conv.0"].inside.x
    # Input layers that multiply bytes: of how many tensors side by side, after the encoder's pixels.
    for name, count in {"feature_adaptor_m.conv.0": 2, "decoder.conv1.0": 2, "encoder.conv1.0": 1}.items():
        blocks[name].sources = nn.ModuleList(Grid(False) for _ in range(count))
    for i in range(8):
        blocks[f"recon_head.conv2.{i}.0"].sources = [blocks[f"recon_head.conv1.{i // 2}.0"].inside.y]
    net.encoder.back, net.temporal_prior_encoder.back = (nn.Conv2d(512, 512, 1, bias=False) for _ in range(2))
    net.temporal_prior_encoder.back.entry = Grid(True)  # the memory, which two networks write
    net.decoder.back = Mixed()


# ---- stages whose tensors stay wide between networks -----------------------------------------------------------------
def p_prior(e, net, entropy):
    """As in nvcr.fx.v1, but the memory is turned back when it is multiplied by the numbers of the QP."""
    p, fa, t = e.p, e.fa, net.temporal_prior_encoder
    z, memory = p.input("z_fixed", net.bit_estimator_z.channel), p.input("memory", 512)
    qp, ref = p.input("qp", 1), p.input("latent_ref", 1)
    x = e.last(t.back, e.wide(memory, t.back.entry), "int32", 2.0 ** fa * fx2.ladder(net.q_feature), row=qp)
    hier = p.node("crop_like", [e.run(net.hyper_decoder.conv, z), ref], 256, "crop")
    params = e.run(net.y_prior_fusion.conv, e.concat(hier, e.run(t.conv, x), "cat"))
    v1.prior_outputs(e, net, entropy, params)


def p_spatial_prior(k):
    def build(e, net, entropy):
        p = e.p
        y_hat = p.input("y_hat", 256) if k > 1 else None
        symbols, means, reduced = p.input("symbols", 256), p.input("symbol_means", 256), p.input("reduced", 256)
        y_hat = v1._update(e, v1._masks(e), k - 1, y_hat, symbols, means)
        p.output(y_hat, "y_hat_next")
        adapted = e.inner(getattr(net, f"y_spatial_prior_adaptor_{k}"), e.concat(y_hat, reduced, "cat"))
        p.output(e.run(net.y_spatial_prior.conv, adapted), "means")
    return build


def p_synthesis(e, net, entropy):
    p, d = e.p, net.decoder
    y_hat, symbols, means = p.input("y_hat", 256), p.input("symbols", 256), p.input("symbol_means", 256)
    q_dec, ctx, qp = p.input("q_dec", 256), p.input("context", 512), p.input("qp", 1)
    y_hat = v1._update(e, v1._masks(e), 3, y_hat, symbols, means)
    feat = e.inner(d.conv1, e.concat(e.run(d.up, e.mul(y_hat, q_dec, e.fa, "mul_q_dec")), ctx, "cat"))
    p.output(e.last(d.back, feat, "int32", 2.0 ** e.fa, row=qp, **d.back.sets(net.q_decoder)), "feature")


def p_reset_reference(e, net, entropy):
    """After a feature-memory reset: memory and context from the last chunk's last picture, with every chroma sample
    once."""
    head, start = net.recon_head.conv2[-1], net.feature_adaptor_i.conv[0].adaptor
    s, _ = numbers(head[-2].inside.y.step, head[-2].inside.y.base)
    q, f = e.integers(head[-1], s)
    x = e.value(e.inner(head[:-1], e.inner(net.recon_head.conv1[-1], e.p.input("feature", 512))))
    picture = e.gemm(e.exactly(head[-1], q * f[:, None] / s, e.bias(head[-1])), x)
    q, f = e.integers(start)
    once = torch.cat((q[:, :64], q[:, 64:].unflatten(1, (2, 4, 2, 4, 2)).sum((3, 5)).flatten(1)), 1)
    first, rest = net.feature_adaptor_i.conv[0], net.feature_adaptor_i.conv[1:]
    x = e.gemm(e.exactly(start, once * f[:, None], e.bias(start)), picture)
    memory = e.value(e.inner(rest, e.block(first, e.wide(x, first.inside.x))))
    e.p.output(memory, "memory")
    e.p.output(e.run(net.feature_extractor.conv, memory), "context")


# ---- stages that are not normative -----------------------------------------------------------------------------------
def p_display(e, net, entropy):
    """The pictures as they are shown: 8-bit luma, and chroma of half the size."""
    p = e.p
    feature, parts = p.input("feature", 512), []
    for i, head in enumerate(net.recon_head.conv2):
        if i % 2 == 0:
            common = e.inner(net.recon_head.conv1[i // 2], feature)
        parts.append(e.pixels(head[-1], e.inner(head[:-1], common)))
    for name, r, starts in (("luma", 8, [0]), ("chroma", 4, [64, 80])):
        p.output(p.node("pixels", parts, len(parts) * len(starts), name, factor=r, starts=e.blob(starts, np.int32)), name)


def p_encode(e, net, entropy):
    """The latents of a chunk from its pictures' bytes, and z rounded."""
    p, first = e.p, net.encoder.conv1[0]
    luma, chroma = p.input("luma", 8), p.input("chroma", 16)
    context, q = p.input("context", 512), p.input("q_encoder", 512)
    s, z = numbers(first.sources[0].step, first.sources[0].base)
    x = e.rescale(context, "byte", 2.0 ** -e.fa / s, z - 128, "bytes")
    pixels = [p.node("from_pixels", [v], p.channels(v) * r * r, "cells", "byte", factor=r)
              for v, r in ((luma, 8), (chroma, 4))]
    both = p.node("concat", pixels, 768, "cells", "byte")
    x = e.linear(first.adaptor, p.node("concat", [both, x], 1280, "cat", "byte"),
                 torch.cat((torch.full((768,), 1 / 255), s)), torch.cat((torch.full((768,), 0.5), 128 - z)), first.inside.x)
    x = e.inner(net.encoder.conv1[1:], e.block(first, x))
    x = e.mul(e.last(net.encoder.back, x, "int32", 2.0 ** e.fa), q, e.fa, "mul_q_encoder")
    y = e.gemm(net.encoder.down, p.node("im2col", [x], 9 * 512, "down", kernel=3, stride=2))
    p.output(y, "y")
    e.hyper_code(net, y)


STAGES = {
    "p_reference_frame": v1.p_reference_frame,
    "p_reset_reference": p_reset_reference,
    "p_reference_memory": v1.p_reference_memory,
    "p_prior": p_prior,
    "p_spatial_prior_1": p_spatial_prior(1),
    "p_spatial_prior_2": p_spatial_prior(2),
    "p_spatial_prior_3": p_spatial_prior(3),
    "p_synthesis": p_synthesis,
    "p_encode": p_encode,
    "p_display": p_display,
}

if __name__ == "__main__":
    fx2.main(__doc__.splitlines()[0], "--dcvcuf-root", STAGES, CONVERTED_SHA256, load, equip, Emitter, v1.entropy_assets)
