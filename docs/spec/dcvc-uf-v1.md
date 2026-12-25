# DCVC-UF stream format 1 (`dcvc-uf.v1`)

Status: frozen with NVCR 1.11.0, for streams of the HT-S model under `nvcr.fx.v1`.

[The promise](dcvc-rt-v1.md#the-promise) is that of DCVC-RT's format 1: a stream plays with
every later NVCR, on every device whose provider implements the exact profile
[`nvcr.fx.v1`](numerics-fx-v1.md), and only the last step to 8-bit pictures may differ a
little. A change that an NVCR with this format could not read gets the name `dcvc-uf.v2`,
and decoders go on reading `dcvc-uf.v1`. This page says what is different from DCVC-RT.

Not covered: native numerics. NVCR 1.6.0 to 1.9.3 already wrote the name `dcvc-uf.v1` for a
part of this format. Their exact streams play
([checked with 1.7.0 and 1.9.3](../../evidence/stable-dcvcuf-format-rtx4070-20261225.md)), but they
cannot play today's.

[Stored streams](../../tests/streams/dcvc-uf-v1/) guard this. CI plays them on a GPU and
compares every picture and its time (`nvcr_stream_format_dcvcuf`).

## Stream header

[As for DCVC-RT](dcvc-rt-v1.md#stream-header), with codec ID `dcvc-uf`, codec profile
`dcvc-uf.v1`, model ID `dcvcuf-cvpr2026-hts`, and [the model](#the-model)'s program set.

## Units

An [access unit](../bitstream.md) holds a keyframe, which is one picture, or a group of one
to eight pictures, 4:2:0 with 8 bits, of even dimensions. Sizes from 176x144 to 1920x1080 are
tested. Pictures are in display order. Integers are little-endian.

| Unit | Form |
|---|---|
| Keyframe | `NVAU` version 2, as [for DCVC-RT](dcvc-rt-v1.md#units) |
| Group | the [compact unit](../bitstream.md#compact-predicted-access-unit): `0xC3`, QP, and payload; between the last two, a number and a distance if bit 7 of the QP is set |
| Group, from NVCR 1.6.0 to 1.9.3 | a full `NVAU` unit without a numerics section. Decoders read it, encoders no longer write it |

- Decoding starts at any keyframe, and the state of a decoder is reset there.
- A group builds on the unit before it. Numbered groups, and the optional section that a
  keyframe then has, work as [for DCVC-RT](dcvc-rt-v1.md#units), with a group as one unit.
- A group always codes eight pictures. If it says that it has fewer, a decoder shows only
  the first ones.
- QP is 0 to 63 for every unit. Higher is better. Every unit has its own.

## Payloads

A keyframe's payload is a 16-byte header and the entropy stream:

| Field | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII `UFI1` |
| Pictures | `u8` | 1 |
| Entropy coders | `u8` | 1 to 8 |
| Flags | `u8` | bit 1: skipped latents, in this unit and in all groups up to the next keyframe |
| Reserved | `u8` | 0 |
| Time | `u64` | of the picture, in microseconds |

A group's payload is a head byte, the times of its pictures, and the entropy stream, as in
[the compact unit](../bitstream.md#compact-predicted-access-unit). In the older full unit, the header is
that of a keyframe with these differences: the magic is `UFP1`, there are 1 to 8 pictures with a time for
each, and the only flag is bit 0, which resets the feature memory.

- **Skipped latents:** those with entropy index 0 to 7 are not in the stream, and their
  residual is zero.
- **Reset of the feature memory:** the group after one with this bit starts from the last picture of that
  group and not from its memory. Encoders set the bit in every 16th group after a keyframe. Decoders follow the bit.
- **Entropy stream:** the hyper latents, then the latents, each with the table that the exact
  stages choose for it. A keyframe's latents come in the four spatial steps of DCVC-UF, a group's all at
  once. It is the rANS code of upstream DCVC-UF, divided over the entropy coders, and it ends in
  the state it began with. A decoder reports any other end as damage.

The order of the symbols and the coder itself are defined by the sources of NVCR 1.11.0,
`src/dcvcuf/fx_session.cpp` and the pinned upstream coder that `UfRansCodec` wraps. This page does not
replace them for someone who writes an independent decoder.

## The model

| | Value |
|---|---|
| Model | DCVC-UF HT-S, CVPR 2026 checkpoints (`dcvcuf-cvpr2026-hts`) |
| Exact stages, program-set digest | `4714fa08d2fb7ac646aa3802c9f617b86b1d349b94eb3ceedf0b8c2dd07dfd54` |
| Model files that have them | `nvcr-cuda-dcvcuf-cvpr2026-hts-0ff6477ece67`, and TensorRT engines for `nvcr.fx.v1` |

The digest covers the weights and tables of every exact stage. A decoder refuses a stream
with another one. The published model files must therefore stay available for as long as
files in this format exist.

## Changing NVCR without breaking this

The [rules for DCVC-RT](dcvc-rt-v1.md#changing-nvcr-without-breaking-this) apply. The test is
`nvcr_stream_format_dcvcuf`, and it runs when CMake gets `NVCR_DCVCUF_CUDA_BUNDLE`, and in CI.
