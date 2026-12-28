# 8-bit models by name: `dcvc-uf-edge` and `dcvc-rt-edge` (2026-12-28)

The 8-bit models for small devices, measured in [an earlier result](fx-v2-orin-20261226.md), can now be
selected by name, installed next to the normal ones, and rebuilt:

- **All four names encode and decode** on an RTX 4070 and a Jetson Orin Nano Super, from one engine
  collection with both kinds of models. A decoder finds the right ones by the stream alone.
- **Nothing else changed:** streams of `dcvc-uf` and `dcvc-rt` are byte-identical to those of the
  version before, and the 8-bit streams have the same sizes and pictures as when they were first measured.
- **Rebuilt byte for byte:** the exporters write the same 36 files from the converted checkpoints.
- **Not released:** the models are experimental and not published. Their profile
  [`nvcr.fx.v2`](../docs/spec/numerics-fx-v2.md) is a draft, and encoding warns about that.

## Setup

RTX 4070 (driver 580.178.04) and Jetson Orin Nano Super (JetPack 6.2.1, MAXN_SUPER), Release builds with
the `cuda` provider alone, on the RTX 4070 also one with TensorRT. "Before" is `532915f`; on the Jetson,
the build that the earlier result was measured with.

## Streams

97 pictures, QP 21, one keyframe (`--gop-size 9600`), encoded by name and decoded without any option.
Sizes in bytes; both devices made the same sizes and decoded to the same pictures (SHA-256).

| Clip | `dcvc-uf` | `dcvc-uf-edge` | `dcvc-rt` | `dcvc-rt-edge` |
|---|---:|---:|---:|---:|
| crew, CIF | 7,644 | 7,754 | 15,402 | 15,974 |
| BasketballDrive, 1080p | 125,723 | 127,361 | 169,521 | 174,646 |

- **Normal models:** each stream is byte-identical to the one from before, and so are its pictures.
- **Earlier 8-bit streams:** the twelve of the earlier result, both codecs at six sizes, decode to the
  recorded pictures on both devices.
- **With TensorRT in the build** and an engine installed for the picture size, the `-edge` names still
  choose the `cuda` provider and their own models.
- **Refused before the first picture:** an `-edge` name with other numerics or another provider, a
  directory with the other kind of models, and missing models, where the message says what to install.

## Rebuilding

`export_fx_v2_programs.py` of both codecs, on a PC without a GPU, wrote 20 files for DCVC-UF and 16
for DCVC-RT, identical to those of the models in use. `cuda_bundle.py` made model directories of them
with the same digests. Packed, listed in a catalog and installed from there, they still have them. The
exporters refuse another released or converted checkpoint.

## FFmpeg

`integrations/ffmpeg/test.sh` passes for `dcvc-rt`, `dcvc-uf`, `dcvc-rt-edge` and `dcvc-uf-edge`:
the pictures equal those of the `nvcr` command, and only the `-edge` names warn that the format can
change.

## Speed on the Jetson

Diagnostic, not the protocol of `docs/performance.md`: pictures per second as printed by the CLI after the
first output, QP 21, a keyframe every 32 pictures. The first runs were on a cool device. Then the build
from before and this one ran in turns on the same models, four times each, on a warm device; these are
medians.

| | Encode, first run | Decode, first run | Encode, before | Encode, now | Decode, before | Decode, now |
|---|---:|---:|---:|---:|---:|---:|
| `dcvc-uf-edge`, 1080p | 30.0 | 27.1 | 27.8 | 27.9 | 25.3 | 25.3 |
| `dcvc-rt-edge`, 720p | 29.9 | 29.9 | 28.4 | 28.6 | 29.3 | 29.1 |

The earlier result has 30.0 and 26.5 for DCVC-UF, and 29.8 and 30.0 for DCVC-RT. On a warm
device both builds are up to 7 % slower than that.

## Limits

- One RTX 4070 and one Jetson were tested.
- FFmpeg was tested on the RTX 4070 only.
- The installer was tested with a local copy of the release, because there is none yet.
