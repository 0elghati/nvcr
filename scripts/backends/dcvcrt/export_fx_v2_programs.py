#!/usr/bin/env python3
"""Exports the 8-bit pictures between keyframes of DCVC-RT as nvcr.fx.v2 programs (docs/spec/numerics-fx-v2.md).

Reads the pinned cvpr2025 checkpoint with the pinned DCVC-RT model code, puts the converted checkpoint in its place, and
writes <stage>.fxprog.json and <stage>.fxw: the normative stages into normative/, and p_encode and p_display, which only
have to be fast, next to it. ../cuda_bundle.py makes a model directory of them and of the files for keyframes, which are
those of nvcr.fx.v1. The layers are lowered in ../dcvc_fx_v2.py.

In a converted network every running sum is in turned channels, of which 8 bits say more. Where a sum is multiplied by
the numbers of a QP, a layer `back` turns it back first, or a Mixed layer takes in what follows as well. What a stage
hands to the next one stays bytes or wide numbers.

usage: export_fx_v2_programs.py --dcvcrt-root DIR --converted FILE --config configs/numerics/dcvcrt-fx-v2.json \
           --output-dir DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import dcvc_fx as fx  # noqa: E402
import dcvc_fx_v2 as fx2  # noqa: E402
import export_fx_programs as v1  # noqa: E402
from dcvc_fx_v2 import Grid, Inside, Joined, Mixed, Wide, follow, numbers  # noqa: E402

CONVERTED_SHA256 = "93ab74bd35d35fd4cc802804902f1632a28ddea1c265ae3ea7fbc8af8351f6c2"
CHAINS = (  # blocks each of which reads the result of the one before it
    ("feature_extractor.conv1.0", "feature_extractor.conv1.1", *(f"feature_extractor.conv2.{i}" for i in range(4))),
    ("encoder.conv2.0", "encoder.conv2.1", "encoder.conv3"),
    ("hyper_decoder.conv.1.conv", "hyper_decoder.conv.2"),
    [f"y_prior_fusion.conv.{i}" for i in range(3)],
    [f"y_spatial_prior.conv.{i}" for i in range(2)],
    [f"decoder.conv1.{i}" for i in range(3)],
    [f"recon_generation_net.conv.{i}" for i in range(4)],
)


class Emitter(fx2.Emitter):
    group = 2

    def lines(self, order, group, sums):
        return (order[:, None] + sums * torch.arange(group)).flatten()


def load(root):
    from src.models.video_model import DMC
    return v1.load(root, "cvpr2025_video.pth.tar", v1.VIDEO_SHA256, DMC)


def equip(net):
    """Puts grids on the network's tensors, and the layers of the converted network in their places."""
    from src.layers.layers import DepthConvBlock
    blocks = {n: m for n, m in net.named_modules() if isinstance(m, DepthConvBlock) and not n.startswith("hyper_encoder.")}
    # Most results of the hyper encoder are small differences of large numbers.
    for m in net.hyper_encoder.modules():
        m.bits = 16
    for m in blocks.values():
        m.inside = Inside(2)
    for chain in CHAINS:
        follow(blocks, *chain)
    # What leaves one stage and enters others: the reference as bytes, the context as the block's result that it is.
    feature, context = Grid(False), blocks["feature_extractor.conv2.3"].inside.y
    net.feature_adaptor_p.entry = feature
    blocks["feature_adaptor_i"].inside.y = blocks["feature_extractor.conv1.0"].inside.x
    m = blocks["decoder.conv1.0"]
    m.entry = Grid(False)
    m.sources = [m.entry, context]
    blocks["encoder.conv2.0"].sources = [context]
    blocks["recon_generation_net.conv.0"].sources = [feature]
    # Two results side by side are what the prior's fusion begins with.
    m = blocks["y_prior_fusion.conv.0"].inside
    del m.x
    m.x = Joined(blocks["hyper_decoder.conv.2"].inside.y, blocks["temporal_prior_encoder.conv"].inside.y)
    for m, wide in ((net.temporal_prior_encoder.down, False), (net.encoder.down, False), (net.decoder.up.conv[0], True)):
        m.entry = Grid(wide)
    net.encoder.conv1 = nn.Identity()  # one with the layer behind it
    net.feature_extractor.back = nn.Conv2d(256, 256, 1, bias=False)
    net.encoder.back, net.decoder.conv2, net.recon_generation_net.head = Mixed(), Mixed(), Mixed()


def grid_bytes(g, scale=1):
    """Scale and base for a last layer whose results, times some scale, are bytes on the grid g."""
    s, z = numbers(g.step, g.base)
    return {"scale": scale / (255 * s), "base": z / 255}


def feature(e, net):
    return Wide(e.p.input("feature", 256, "byte"), net.feature_adaptor_p.entry)


def extract(e, net, x, qp):
    f = net.feature_extractor
    x = e.network(f.conv1, x)
    e.p.output(e.last(f.back, x, "byte", **grid_bytes(net.temporal_prior_encoder.down.entry, fx2.ladder(net.q_feature)),
                      row=qp), "temporal_context")
    e.p.output(e.inner(f.conv2, x).id, "context")


def p_reference_frame(e, net, entropy):
    frame, qp, m = e.p.input("frame", 3), e.p.input("qp", 1), net.feature_adaptor_i
    extract(e, net, e.block(m, e.enter(m, e.shuffle(frame, 8, "unshuffle", inverse=True))), qp)


def p_reference_feature(e, net, entropy):
    x, qp = feature(e, net), e.p.input("qp", 1)
    extract(e, net, e.entered(net.feature_adaptor_p, [x], net.feature_extractor.conv1[0].inside.x), qp)


def p_prior(e, net, entropy):
    p, t, fusion = e.p, net.temporal_prior_encoder, net.y_prior_fusion.conv
    z, temporal, ref = p.input("z_fixed", 128), p.input("temporal_context", 256, "byte"), p.input("latent_ref", 1)
    steps = fx.Steps(e, 128, 2, entropy["index_edges"])
    hier = e.moved("crop_like", [e.inner(net.hyper_decoder.conv, z).id, ref], 128, "wide")
    temporal = e.block(t.conv, e.linear(t.down, *e.strided(t.down, temporal, t.down.entry), t.conv.inside.x))
    both = Wide(e.moved("concat", [hier, temporal.id], 384, "wide"), fusion[0].inside.x)
    params = e.last(fusion[3], e.network(fusion[:3], both), "int32", 2.0 ** e.fa)
    p.output(params, "params")
    steps.emit(0, params, 128, 256)
    p.output(e.slice(params, 0, 128, "q"), "q")


def p_spatial_prior(e, net, entropy):
    p, prior = e.p, net.y_spatial_prior.conv
    symbols, means = fx.step_inputs(p, 64)
    params = p.input("params", 384)
    steps = fx.Steps(e, 128, 2, entropy["index_edges"])
    y_hat = steps.update(0, None, symbols, means)
    p.output(y_hat, "y_hat_next")
    x = e.last(prior[2], e.inner(prior[:2], e.concat(y_hat, params, "cat")), "int32", 2.0 ** e.fa)
    steps.emit(1, x, 0, 128)


def p_synthesis(e, net, entropy):
    p, fa, d = e.p, e.fa, net.decoder
    y_hat = p.input("y_hat", 128)
    symbols, means = fx.step_inputs(p, 64)
    params, ctx, qp = p.input("params", 384), p.input("context", 256, "wide"), p.input("qp", 1)
    y_hat = fx.Steps(e, 128, 2, entropy["index_edges"]).update(1, y_hat, symbols, means)
    q_dec = e.clamp(e.slice(params, 0, 128, "q_dec"), 2 ** (fa - 1), 2 ** 31 - 1, "q_dec_min")
    up, first = d.up.conv[0], d.conv1[0]
    x = e.strided(up, e.wide(e.mul(y_hat, q_dec, fa, "mul_q_dec"), up.entry).id, up.entry)
    x = e.last(up, x, "byte", **{k: v.repeat_interleave(4) for k, v in grid_bytes(first.entry).items()})
    x = Wide(e.moved("pixel_shuffle", x, 256, "byte", factor=2), first.entry)
    x = e.network(d.conv1, e.entered(first.adaptor, [x, Wide(ctx, first.sources[1])], first.inside.x))
    p.output(e.last(d.conv2, x, "byte", **grid_bytes(net.feature_adaptor_p.entry), row=qp, **d.conv2.sets(net.q_decoder)),
             "feature")


def drawn(e, net, x):
    """The picture network without its last layer."""
    first = net.recon_generation_net.conv[0]
    return e.network(net.recon_generation_net.conv, e.entered(first.adaptor, [x], first.inside.x))


def p_reset_frame(e, net, entropy):
    p, head = e.p, net.recon_generation_net.head
    x, qp = feature(e, net), p.input("qp", 1)
    shown = torch.tensor([*range(64), *(plane + k for plane in (64, 80) for k in fx2.CHROMA)])
    x = e.last(head, drawn(e, net, x), "int32", 2.0 ** e.fa, row=qp, **head.sets(net.q_recon), rows=shown)
    p.output(e.clamp(e.shuffle(x, 8, "shuffle"), 0, 2 ** e.fa, "clamp"), "frame")


# ---- stages that are not normative -----------------------------------------------------------------------------------
def p_display(e, net, entropy):
    """The picture as it is shown: 8-bit luma, and chroma of half the size."""
    p, head = e.p, net.recon_generation_net.head
    x, qp = feature(e, net), p.input("qp", 1)
    x = e.last(head, drawn(e, net, x), "byte", row=qp, **head.sets(net.q_recon))
    for name, r, starts in (("luma", 8, [0]), ("chroma", 4, [64, 80])):
        p.output(p.node("pixels", [x], len(starts), name, factor=r, starts=e.blob(starts, np.int32)), name)


def p_encode(e, net, entropy):
    """The latents of a picture from its bytes, and z rounded."""
    p, enc, first = e.p, net.encoder, net.encoder.conv2[0]
    luma, chroma = p.input("luma", 1), p.input("chroma", 2)
    context, qp = p.input("context", 256, "wide"), p.input("qp", 1)
    cells = [p.node("from_pixels", [v], p.channels(v) * r * r, "cells", "byte", factor=r) for v, r in ((luma, 8), (chroma, 4))]
    pixels = p.node("concat", cells, 96, "cells", "byte")
    x = e.network(enc.conv2, e.entered(first.adaptor, [Wide(pixels, None), Wide(context, first.sources[0])], first.inside.x))
    x = e.last(enc.back, e.inner(enc.conv3, x), "byte", **grid_bytes(enc.down.entry), row=qp, **enc.back.sets(net.q_encoder))
    y = e.last(enc.down, e.strided(enc.down, x, enc.down.entry), "int32", 2.0 ** e.fa)
    p.output(y, "y")
    e.hyper_code(net, y)


STAGES = {f.__name__: f for f in (p_reference_frame, p_reference_feature, p_prior, p_spatial_prior, p_synthesis,
                                  p_reset_frame, p_encode, p_display)}

if __name__ == "__main__":
    fx2.main(__doc__.splitlines()[0], "--dcvcrt-root", STAGES, CONVERTED_SHA256, load, equip, Emitter, v1.entropy_assets)
