#!/usr/bin/env python3
"""Exports what surrounds DCVC-UF's nvcr.fx.v1 stages as an FP16 pack (docs/spec/fp16-pack.md).

None of it is normative: the analysis networks, the encoder's symbol choices and the pictures shown. The programs take
the place of the plans of the same name (add_fx_plans.py) and read the pinned cvpr2026 checkpoints with DCVC-UF's own
model code. The pack does not depend on the picture size or the GPU, so every bundle takes the same one.

usage: export_fp16_pack.py --dcvcuf-root DIR [--checkpoints DIR] --output FILE [--bundle DIR ...]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_fx_plans import IMAGE_SHA256, VIDEO_SHA256  # noqa: E402
from fp16_pack import Pack, Program  # noqa: E402
from fx_bundle import list_files, sha256  # noqa: E402

FA = 14  # the exact stages' integers count 2^-FA
FRAMES = 8  # of an HT-S chunk
SKIPPED = 255  # the entropy index of a value that is not coded
# Which channel group codes the positions of each parity 2 (row % 2) + column % 2 in a spatial step.
GROUPS = ([0, 1, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1], [1, 0, 3, 2])


def pictures(p, count):
    return p.picture(p.input("luma", count, "uint8"), p.input("chroma", 2 * count, "uint8"), centered=True)


def code_z(p, hyper_encoder, y):
    z = p.run(hyper_encoder.conv, p.pad(y, 4))
    p.output(p.round(z, 0), "z_symbols")
    p.output(p.round(z, FA), "z_fixed")


def i_encode(p, net):
    x = p.run(net.enc.enc_1, p.unshuffle(pictures(p, 1), 8), p.input("q_enc", 384))
    y = p.run(net.enc.enc_2, x)
    code_z(p, net.hyper_enc, y)
    p.output(p.scale(y, p.input("q_y", 256)), "y")


def i_symbols(p, net, step):
    """The symbols of a spatial step, as the entropy coder takes them too. `steps` is 1."""
    y, steps = p.input("y", 256), p.input("steps", 1, "int32")
    means, indexes = p.input("means", 64, "int32"), p.input("indexes", 64, "int32")
    symbols = p.output(p.choose(y, steps, means, FA, GROUPS[step], indexes, SKIPPED), "symbols")
    p.output(p.rows(symbols, indexes), "rows")


def i_display(p, net):
    frame = p.input("frame", 3, "int32")
    p.output(p.bytes(frame, 0, 1, 1, centered=True, shift=FA), "luma")
    p.output(p.bytes(frame, 1, 2, 2, centered=True, shift=FA), "chroma")


def p_encode(p, net):
    frames = pictures(p, FRAMES)
    context, q_encoder = p.real(p.input("context", 512, "int32"), FA), p.input("q_encoder", 512)
    e = net.encoder
    x = p.run(e.conv1[1:], p.run(e.conv1[0], (p.unshuffle(frames, 8), context)), q_encoder)
    code_z(p, net.hyper_encoder, p.output(p.run(e.down, x), "y"))


def p_symbols(p, net, step):
    """The chunk's symbols after a spatial step, and after the last one also as the entropy coder takes them."""
    y, q_dec = p.input("y", 256), p.input("q_dec", 256, "int32")
    means, indexes = p.input("means", 256, "int32"), p.input("indexes", 256, "int32")
    before = p.input("before", 256, "int32") if step else None
    symbols = p.output(p.update(y, q_dec, means, indexes, before, FA, GROUPS[step], SKIPPED), "symbols")
    if step == len(GROUPS) - 1:
        p.output(p.rows(symbols, indexes), "rows")


def draw(p, net, feature):
    head, pictures = net.recon_head, []
    for i in range(FRAMES):
        if i % 2 == 0:
            common = p.run(head.conv1[i // 2], feature)
        pictures.append(p.shuffle(p.run(head.conv2[i], common), 8))
    frames = p.concat(*pictures)
    p.output(p.bytes(frames, 0, FRAMES, 1, centered=True), "luma")
    p.output(p.bytes(frames, 1, 2 * FRAMES, 2, centered=True), "chroma")


def p_display(p, net):
    draw(p, net, p.real(p.input("feature", 512, "int32"), FA))


# The networks of a native stream between two keyframes.
def remember(p, net, memory):
    p.output(p.run(net.feature_extractor.conv, p.output(memory, "memory_next")), "context")


def p_native_first_memory(p, net):
    """After a keyframe or a reset: `feature` is the picture, unshuffled."""
    remember(p, net, p.run(net.feature_adaptor_i.conv, p.input("feature", 192)))


def p_native_memory(p, net):
    remember(p, net, p.run(net.feature_adaptor_m.conv, (p.input("memory", 512), p.input("feature", 512))))


def p_native_encode(p, net):
    frames, context, e = pictures(p, FRAMES), p.input("context", 512), net.encoder
    x = p.run(e.conv1[1:], p.run(e.conv1[0], (p.unshuffle(frames, 8), context)), p.input("q_encoder", 512))
    y = p.output(p.run(e.down, x), "y")
    p.output(p.run(net.hyper_encoder.conv, p.pad(y, 4)), "z")


def p_native_prior(p, net):
    z_hat, memory = p.input("z_hat", 128), p.scale(p.input("memory", 512), p.input("q_feature", 512))
    temporal = p.run(net.temporal_prior_encoder.conv, memory)
    params = p.output(p.run(net.y_prior_fusion.conv, p.concat(p.run(net.hyper_decoder.conv, z_hat), temporal)), "params")
    p.output(p.run(net.y_spatial_prior_reduction, params), "common")


def p_native_spatial_prior(p, net, step):
    adaptor = getattr(net, f"y_spatial_prior_adaptor_{step}")
    p.output(p.run(net.y_spatial_prior.conv, p.block(adaptor, (p.input("y_hat", 256), p.input("common", 256)))), "means")


def p_native_synthesis(p, net):
    y_hat, context, d = p.input("y_hat", 256), p.input("context", 512), net.decoder
    p.output(p.run(d.conv1, (p.run(d.up, y_hat), context), p.input("q_decoder", 512)), "feature")


def p_native_display(p, net):
    draw(p, net, p.input("feature", 512))


def p_native_reset(p, net):
    r = net.recon_head
    p.output(p.run(r.conv2[-1], p.run(r.conv1[-1], p.input("feature", 512))), "feature_i")


def load(path: Path, expected: str, net):
    if sha256(path) != expected:
        raise SystemExit(f"{path}: unexpected SHA-256")
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return net.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dcvcuf-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, help="default: <dcvcuf-root>/checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, action="append", default=[])
    args = parser.parse_args()
    sys.path.insert(0, str(args.dcvcuf_root))
    from src.models.image_model import DMCI
    from src.models.video_model_ht import DMC, ModelStructure

    checkpoints = args.checkpoints or args.dcvcuf_root / "checkpoints"
    image = load(checkpoints / "cvpr2026_image.pth.tar", IMAGE_SHA256, DMCI())
    video = load(checkpoints / "cvpr2026_video_hts.pth.tar", VIDEO_SHA256, DMC(ModelStructure.HTS))
    pack = Pack()
    for stage in (i_encode, i_display):
        stage(Program(pack, stage.__name__), image)
    for stage in (p_encode, p_display, p_native_first_memory, p_native_memory, p_native_encode, p_native_prior,
                  p_native_synthesis, p_native_display, p_native_reset):
        stage(Program(pack, stage.__name__), video)
    for step in (1, 2, 3):
        p_native_spatial_prior(Program(pack, f"p_native_spatial_prior_{step}"), video, step)
    for step in range(len(GROUPS)):
        i_symbols(Program(pack, f"i_symbols_{step}"), image, step)
        p_symbols(Program(pack, f"p_symbols_{step}"), video, step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pack.write(args.output)
    print(f"{args.output}: {len(pack.programs)} stages, {len(pack.kernels)} kernels, {args.output.stat().st_size} bytes")
    for bundle in args.bundle:
        target = bundle / "dcvcuf.fp16"
        shutil.copyfile(args.output, target)
        list_files(bundle, [target])
        print(f"added to {bundle}")


if __name__ == "__main__":
    main()
