#!/usr/bin/env python3
"""Exports DCVC-RT's networks as an FP16 pack (docs/spec/fp16-pack-v1.md).

Reads the pinned cvpr2025 checkpoints with DCVC-RT's own model code. The stages keep the names, inputs and
outputs of the TensorRT plans they replace. They also name the tensors where a codec can stop and carry on:
`features` and `context_half` inside the reference extractor, and `feature`, before the picture is drawn.

With --bundle it also copies the pack into TensorRT engine bundles, which then use it instead of their plans. The pack
does not depend on the picture size or the GPU, so every bundle takes the same one.

usage: export_fp16_pack.py --dcvcrt-root DIR --output FILE [--bundle DIR ...]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_fx_programs import IMAGE_SHA256, VIDEO_SHA256, load  # noqa: E402
from fp16_pack import Pack, Program  # noqa: E402
from fx_bundle import list_files  # noqa: E402


def i_analysis(p, net):
    frame, q_enc = p.input("frame", 3), p.input("q_enc", 368)
    p.output(p.run(net.enc.enc_2, p.run(net.enc.enc_1, p.unshuffle(frame, 8), q_enc)), "y")


def i_hyper_analysis(p, net):
    p.output(p.run(net.hyper_enc, p.input("y_padded", 256)), "z")


def i_hyper_synthesis(p, net):
    params = p.output(p.run(net.y_prior_fusion, p.run(net.hyper_dec, p.input("z_hat", 128))), "params_padded")
    p.output(p.run(net.y_spatial_prior_reduction, params), "common_padded")


def i_spatial_prior(p, net, step):
    x = p.run(getattr(net, f"y_spatial_prior_adaptor_{step}"), p.input("context", 512))
    p.output(p.run(net.y_spatial_prior, x), "scales_means")


def i_synthesis(p, net):
    y_hat, q_dec = p.input("y_hat", 256), p.input("q_dec", 368)
    p.output(p.shuffle(p.run(net.dec.dec_2, p.run(net.dec.dec_1, y_hat, q_dec)), 8, clamped=True), "frame_hat")


def extract(p, net, x, q_feature):
    features = p.output(p.run(net.feature_extractor.conv1, x), "features")
    p.output(p.scale(features, q_feature), "temporal_context")
    half = p.output(p.run(net.feature_extractor.conv2[:2], features), "context_half")
    p.output(p.run(net.feature_extractor.conv2[2:], half), "context")


def p_reference_frame(p, net):
    frame, q_feature = p.input("reference_frame", 3), p.input("q_feature", 256)
    extract(p, net, p.run(net.feature_adaptor_i, p.unshuffle(frame, 8)), q_feature)


def p_reference_feature(p, net):
    feature, q_feature = p.input("reference_feature", 256), p.input("q_feature", 256)
    extract(p, net, p.run(net.feature_adaptor_p, feature), q_feature)


def p_analysis(p, net):
    frame, context, q_encoder = p.input("frame", 3), p.input("context", 256), p.input("q_encoder", 256)
    e = net.encoder
    x = p.fused(e.conv1, e.conv2[0].adaptor, p.unshuffle(frame, 8), context)
    x = p.run(e.conv2[1:], p.block(e.conv2[0], x, adapt=False))
    p.output(p.run(e.down, p.run(e.conv3, x, q_encoder)), "y")


def p_hyper_analysis(p, net):
    p.output(p.run(net.hyper_encoder.conv, p.input("y_padded", 128)), "z")


def p_prior(p, net):
    z, temporal_context = p.input("z_hat", 128), p.input("temporal_context", 256)
    hierarchical = p.run(net.hyper_decoder.conv, z)
    temporal = p.run(net.temporal_prior_encoder, temporal_context)
    p.output(p.run(net.y_prior_fusion.conv, p.concat(hierarchical, temporal)), "params")


def p_spatial_prior(p, net):
    p.output(p.run(net.y_spatial_prior.conv, p.input("context", 512)), "scales_means")


def p_synthesis(p, net):
    y_hat, context = p.input("y_hat", 128), p.input("context", 256)
    q_decoder, q_recon = p.input("q_decoder", 256), p.input("q_recon", 320)
    d, r = net.decoder, net.recon_generation_net
    x = p.run(d.conv1, (p.run(d.up, y_hat), context))
    feature = p.output(p.run(d.conv2, x, q_decoder), "feature")
    p.output(p.shuffle(p.run(r.head, p.run(r.conv, feature, q_recon)), 8, clamped=True), "frame_hat")


INTRA = (i_analysis, i_hyper_analysis, i_hyper_synthesis, i_synthesis)
PREDICTED = (p_reference_frame, p_reference_feature, p_analysis, p_hyper_analysis, p_prior, p_spatial_prior, p_synthesis)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dcvcrt-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, action="append", default=[])
    args = parser.parse_args()
    sys.path.insert(0, str(args.dcvcrt_root))
    from src.models.image_model import DMCI
    from src.models.video_model import DMC

    pack = Pack()
    image = load(args.dcvcrt_root, "cvpr2025_image.pth.tar", IMAGE_SHA256, DMCI)
    for stage in INTRA:
        stage(Program(pack, stage.__name__), image)
    for step in (1, 2, 3):
        i_spatial_prior(Program(pack, f"i_spatial_prior_{step}"), image, step)
    video = load(args.dcvcrt_root, "cvpr2025_video.pth.tar", VIDEO_SHA256, DMC)
    for stage in PREDICTED:
        stage(Program(pack, stage.__name__), video)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pack.write(args.output)
    print(f"{args.output}: {len(pack.programs)} stages, {len(pack.kernels)} kernels, {args.output.stat().st_size} bytes")
    for bundle in args.bundle:
        target = bundle / "dcvcrt.fp16"  # the name the runtime looks for
        shutil.copyfile(args.output, target)
        list_files(bundle, [target])
        print(f"added to {bundle}")


if __name__ == "__main__":
    main()
