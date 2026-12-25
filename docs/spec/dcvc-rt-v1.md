# DCVC-RT stream format 1 (`dcvc-rt.v1`)

Status: frozen with NVCR 1.11.0, for streams under `nvcr.fx.v1`.

## The promise

A stream in this format plays with every later NVCR, on every device whose provider
implements the exact profile [`nvcr.fx.v1`](numerics-fx-v1.md). [Compatibility](../compatibility.md)
says which pairs of devices have been tested.

- **What never changes** is all that a decoder needs to read a stream and to compute what
  the next picture builds on: the units and payloads below, the exact stages, and the
  entropy tables.
- **What may differ** is the last step, from there to 8-bit pictures. Between NVCR
  versions a value moves by one at most, and another GPU model can differ a little as
  well. These differences do not add up over a stream.
- **A change that an NVCR with this format could not read** gets a new name,
  `dcvc-rt.v2`, and decoders go on reading `dcvc-rt.v1`. An encoder may write better
  streams within the format at any time.
- **A stream in a newer format** is refused with an error of its own:
  `ErrorCode::unsupported_format`, `NVCR_ERROR_UNSUPPORTED_FORMAT`.

DCVC-UF has [a page of its own](dcvc-uf-v1.md). Not covered: native numerics,
`nvcr.intconv.v1`, and MLVC. NVCR 1.6.0 to 1.9.3
already wrote the name `dcvc-rt.v1` for a part of this format. Their exact streams play
([checked with 1.7.0](../../evidence/stable-dcvcrt-format-rtx4070-20261225.md)), but they cannot play
all of today's.

[Stored streams](../../tests/streams/dcvc-rt-v1/) guard this. CI plays them on a GPU and
compares every picture (`nvcr_stream_format_tests`).

## Stream header

A container stores this once, for example as `CodecPrivate` in Matroska. It lets a player
refuse a stream before it loads anything. Every keyframe repeats what it says, so a
stream without it, or cut from a longer one, still plays. Only streams with the promise
have one. `nvcr_stream_header` gives it and `nvcr_probe_header` reads it.

| Field | Size | Value |
|---|---:|---|
| Header version | `u8` | 1 |
| Codec ID | `u8` length, characters | `dcvc-rt` |
| Codec profile | `u8` length, characters | `dcvc-rt.v1` |
| Model ID | `u8` length, characters | `dcvcrt` |
| Numerics profile | `u8` length, characters | `nvcr.fx.v1` |
| Program set | 32 | digest of the exact stages, see [the model](#the-model) |

Readers ignore what follows. A later version may add fields there.

## Units

One [access unit](../bitstream.md) holds one picture, 4:2:0 with 8 bits, of even
dimensions from 64x64 to 1920x1080. Pictures are in display order. Integers are
little-endian. Times belong to the container.

| Unit | Form |
|---|---|
| Keyframe | `NVAU` version 2 with codec ID, profile and model ID as in the header, the reset and random-access flags, a required codec payload section (type 1), and a required numerics section (type 7) with the last two fields of the header |
| Predicted | the [compact unit](../bitstream.md#compact-predicted-access-unit): `0xC3`, QP, and payload; between the last two, a number and a distance if bit 7 of the QP is set |

- Decoding starts at any keyframe, and the state of a decoder is reset there.
- A predicted unit builds on the one before it. A numbered one says how many units back
  the one is that it builds on, 1 to 255. A decoder without that state refuses the unit
  and keeps its own.
- A keyframe of a stream with numbered units has an optional section, type 2 version 1,
  with one byte: how many states a decoder of the whole recording has to keep.
- Decoders skip optional sections they do not know, and refuse unknown required ones.
- QP is 0 to 63 for a keyframe and 0 to 71 for a predicted unit. Higher is better. Every
  unit has its own.

## Payloads

A keyframe's payload is a 20-byte header and the entropy stream:

| Field | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII `NVI1` |
| Width, height, QP | 3 x `u32` | as in the unit |
| Flags | `u32` | bit 0: two entropy coders; bit 1: skipped latents |

A predicted unit's payload is one byte of flags and the entropy stream. Bit 0: two entropy
coders; bit 1: the unit predicts from the reference picture and not from the feature
memory; bit 2: skipped latents. Other bits are zero in both.

- **Skipped latents:** those with entropy index 0 or 1 are not in the stream, and their
  residual is zero.
- **Reference picture:** encoders set the bit in the first unit after a keyframe and in
  every 64th after that. Decoders follow the bit.
- **Entropy stream:** the hyper latents, then the latents in the four spatial steps of
  DCVC-RT, each with the table that the exact stages choose for it. It is the rANS code of
  upstream DCVC-RT, and it ends in the state it began with. A decoder reports any other
  end as damage.

The order of the symbols and the coder itself are defined by the sources of NVCR 1.11.0,
`src/dcvcrt/fx_backend.cpp` and the pinned upstream coder that `RansCodec` wraps. This page does not
replace them for someone who writes an independent decoder.

## The model

| | Value |
|---|---|
| Model | DCVC-RT, CVPR 2025 checkpoints (`dcvcrt-cvpr2025`) |
| Exact stages, program-set digest | `6663b1b12790b69d33da96375b6b3c9e18e6c8226e7dbe086681cacdc76fb859` |
| Model files that have them | `nvcr-cuda-dcvcrt-cvpr2025-e9462374f6ca`, and TensorRT engines for `nvcr.fx.v1` |

The digest covers the weights and tables of every exact stage. A decoder refuses a stream
with another one. The published model files must therefore stay available for as long as
files in this format exist.

## Changing NVCR without breaking this

1. `nvcr_stream_format` must pass. It runs when CMake gets `NVCR_DCVCRT_CUDA_BUNDLE`, and in CI.
2. If only pictures moved, and by one code value at most, put the new sums into `pictures.txt` and
   say so in the pull request.
3. Anything else that fails is a break. It needs `dcvc-rt.v2`, a decoder for both, and
   stored streams of the new format next to the old ones.
4. Never replace a stored stream. Add new ones when an encoder uses a part of the format that none has.
