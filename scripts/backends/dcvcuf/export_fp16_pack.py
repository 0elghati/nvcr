#!/usr/bin/env python3
"""Exports what surrounds DCVC-UF's nvcr.fx.v1 stages as an FP16 pack (docs/spec/fp16-pack.md).

None of it is normative: the analysis networks, the encoder's symbol choices and the pictures shown. The programs take
the place of the plans of the same name (add_fx_plans.py) and read the pinned cvpr2026 checkpoints with DCVC-UF's own
model code. The pack does not depend on the picture size or the GPU, so every bundle takes the same one.

With --native it also writes the exact stages themselves as networks of halves, which native streams need: a pack of its
own, native.fp16 in a bundle for the cuda provider, because nothing else reads it.

usage: export_fp16_pack.py --dcvcuf-root DIR [--checkpoints DIR] --output FILE [--native FILE] [--bundle DIR ...]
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
from export_fx_programs import entropy_assets  # noqa: E402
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


def p_display(p, net):
    head, pictures = net.recon_head, []
    feature = p.real(p.input("feature", 512, "int32"), FA)
    for i in range(FRAMES):
        if i % 2 == 0:
            common = p.run(head.conv1[i // 2], feature)
        pictures.append(p.shuffle(p.run(head.conv2[i], common), 8))
    frames = p.concat(*pictures)
    p.output(p.bytes(frames, 0, FRAMES, 1, centered=True), "luma")
    p.output(p.bytes(frames, 1, 2 * FRAMES, 2, centered=True), "chroma")


# The stages of export_fx_programs.py as networks of halves, for native streams. Their tensors are the same integers, so
# that one flow runs both, and what one stage hands to the next is the same wherever a run stops. Rows of factors take
# the place of the QP, groups that of the parity masks.
def restore(p, step, channels, q_dec=None, kind="half"):
    """The latent once the symbols of a spatial step are known."""
    before = p.input("y_hat", 256, "int32") if step else None
    symbols, means = p.input("symbols", channels, "int32"), p.input("symbol_means", channels, "int32")
    return p.restore(symbols, means, before, 256, FA, GROUPS[step], q_dec, kind)


def emit(p, step, params, edges):
    """What a keyframe's spatial step codes with: indexes from the scales, the first 256 channels, and the means."""
    p.output(p.index(params, FA, *edges, SKIPPED, channels=64, groups=GROUPS[step]), "indexes")
    p.output(p.fixed(params, FA, first=256, channels=64, groups=GROUPS[step]), "means")


def i_prior(p, net, edges):
    params = p.run(net.y_prior_fusion.conv, p.run(net.hyper_dec.conv, p.real(p.input("z_fixed", 128, "int32"), FA)))
    params = p.crop(params, p.input("latent_ref", 1, "int32"))
    p.output(p.fixed(p.run(net.y_spatial_prior_reduction, params), FA), "common")
    emit(p, 0, params, edges)


def spatial_prior(p, net, step, channels, common):
    y_hat = p.output(restore(p, step - 1, channels, kind="int32"), "y_hat_next")
    x = p.real(y_hat, FA), p.real(p.input(common, 256, "int32"), FA)
    return p.run(net.y_spatial_prior.conv, p.block(getattr(net, f"y_spatial_prior_adaptor_{step}"), x))


def i_spatial_prior(p, net, step, edges):
    emit(p, step, spatial_prior(p, net, step, 64, "common"), edges)


def i_synthesis(p, net):
    y = p.scale(restore(p, 3, 64), p.input("q_scale_y_dec", 256))
    x = p.shuffle(p.run(net.dec.dec_2, p.run(net.dec.dec_1, y, p.input("q_scale_dec", 384))), 8)
    p.output(p.fixed(x, FA, least=-2 ** (FA - 1), most=2 ** (FA - 1)), "frame")


def remember(p, net, memory, name="memory"):
    memory = p.real(p.output(p.fixed(memory, FA), name), FA)
    p.output(p.fixed(p.run(net.feature_extractor.conv, memory), FA), "context")


def p_reference_frame(p, net):
    remember(p, net, p.run(net.feature_adaptor_i.conv, p.unshuffle(p.real(p.input("frame", 3, "int32"), FA), 8)))


def p_reset_reference(p, net):
    head, feature = net.recon_head, p.real(p.input("feature", 512, "int32"), FA)
    remember(p, net, p.run(net.feature_adaptor_i.conv, p.run(head.conv2[-1], p.run(head.conv1[-1], feature))))


def p_reference_memory(p, net):
    x = p.real(p.input("memory", 512, "int32"), FA), p.real(p.input("feature", 512, "int32"), FA)
    remember(p, net, p.run(net.feature_adaptor_m.conv, x), "memory_next")


def p_prior(p, net, edges):
    z, memory = p.real(p.input("z_fixed", 128, "int32"), FA), p.real(p.input("memory", 512, "int32"), FA)
    temporal = p.run(net.temporal_prior_encoder.conv, p.scale(memory, p.input("q_feature", 512)))
    hyper = p.crop(p.run(net.hyper_decoder.conv, z), p.input("latent_ref", 1, "int32"))
    params = p.run(net.y_prior_fusion.conv, p.concat(hyper, temporal))
    p.output(p.fixed(params, FA, channels=256, least=2 ** (FA - 1)), "q_dec")
    p.output(p.index(params, FA, *edges, SKIPPED, first=256, channels=256), "indexes")
    p.output(p.fixed(params, FA, first=512, channels=256), "means")
    p.output(p.fixed(p.run(net.y_spatial_prior_reduction, params), FA), "reduced")


def p_spatial_prior(p, net, step):
    p.output(p.fixed(spatial_prior(p, net, step, 256, "reduced"), FA), "means")


def p_synthesis(p, net):
    d, context = net.decoder, p.real(p.input("context", 512, "int32"), FA)
    y_hat = restore(p, 3, 256, p.input("q_dec", 256, "int32"))
    p.output(p.fixed(p.run(d.conv1, (p.run(d.up, y_hat), context), p.input("q_decoder", 512)), FA), "feature")


def native_pack(image, video):
    # The entropy coder's tables, and which elements it skips, are those of exact streams.
    rule = entropy_assets(video, {"fa": FA, "skip_threshold": 0})
    edges = rule["index_edges"], rule["skip_threshold"]
    pack = Pack()
    i_prior(Program(pack, "i_prior"), image, edges)
    i_synthesis(Program(pack, "i_synthesis"), image)
    for stage in (p_reference_frame, p_reset_reference, p_reference_memory, p_synthesis):
        stage(Program(pack, stage.__name__), video)
    p_prior(Program(pack, "p_prior"), video, edges)
    for step in (1, 2, 3):
        i_spatial_prior(Program(pack, f"i_spatial_prior_{step}"), image, step, edges)
        p_spatial_prior(Program(pack, f"p_spatial_prior_{step}"), video, step)
    return pack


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
    parser.add_argument("--native", type=Path)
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
    for stage in (p_encode, p_display):
        stage(Program(pack, stage.__name__), video)
    for step in range(len(GROUPS)):
        i_symbols(Program(pack, f"i_symbols_{step}"), image, step)
        p_symbols(Program(pack, f"p_symbols_{step}"), video, step)
    for path, made in ((args.output, pack), *([(args.native, native_pack(image, video))] if args.native else [])):
        path.parent.mkdir(parents=True, exist_ok=True)
        made.write(path)
        print(f"{path}: {len(made.programs)} stages, {len(made.kernels)} kernels, {path.stat().st_size} bytes")
    for bundle in args.bundle:
        target = bundle / "dcvcuf.fp16"
        shutil.copyfile(args.output, target)
        list_files(bundle, [target])
        print(f"added to {bundle}")


if __name__ == "__main__":
    main()
