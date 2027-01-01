# FP16 pack (`nvcr.fp16-pack.v4`)

One file with a codec's networks as lists of GPU steps, their weights in half
precision and the kernels that run them. NVCR runs it on any NVIDIA GPU from
Ampere (SM 8.0) on, for any picture size, without a TensorRT plan. DCVC-RT's
pack is `dcvcrt.fp16` ([exporter](../../scripts/backends/dcvcrt/export_fp16_pack.py)),
DCVC-UF's are `dcvcuf.fp16` and, for native streams, `native.fp16`
([exporter](../../scripts/backends/dcvcuf/export_fp16_pack.py)).

## File

| Bytes | Content |
|---|---|
| 0–7 | `NVCRF16` and a line feed |
| 8–15 | size of the JSON text, little-endian |
| 16– | JSON text, then zeros up to a multiple of 64 |
| rest | data: weights and kernels |

The JSON object has `format`, `data_bytes`, `kernels` and `programs`. A range
`[offset, bytes]` points into the data; offsets are multiples of 16. Weights are
little-endian IEEE half precision.

NVCR also reads the older versions, which have less:

- **Version 3** (up to NVCR 1.13): no `fixed`, `index`, `restore` or `crop`. A pack without them still
  gets this version, so that those NVCR versions read it.
- **Version 2** (up to NVCR 1.9.2): no `update`, `centered`, `nearest`, pictures of `int32`
  or more than one picture in `picture` and `bytes`; `choose` without indexes and with a
  step for every value.
- **Version 1** (up to NVCR 1.9.1): also no tensor types and none of the steps from `pad` on.

A **kernel** has `entry` (its function), `code` (a range: zero-terminated PTX, which must need
nothing newer than PTX 7.0 whatever version it names, or a CUDA binary), `shared_bytes`, `warps`, and the `block_rows` output channels and
`block_columns` positions that one thread block computes.

A **program** is one stage: `name`, `tensors` (`name`, `channels`), `inputs`,
`outputs` and `steps`. Tensors are numbered. Steps come in an order in which every
tensor is written once, before it is read. Sizes are not stored: they follow from
the inputs.

Tensors hold half-precision numbers unless they have a `type`: `int32`, `uint8` or
`int16`. Only inputs and outputs of a program can have one.

## Steps

Every step has `op`, `inputs` and `output`. A tensor is `[channels, height, width]`.
`scaled` and `scale` multiply each channel by the last input, one value per channel,
which must be an input of the program.

| `op` | Result | Fields |
|---|---|---|
| `conv` | `w x + b`, a 1x1 convolution of one tensor, or of two as if concatenated | `weights`, `bias`, `kernel`, `scaled` |
| `block` | the DCVC family's DepthConvBlock, below | `inner`, `hidden`, `chunks`, `layers`, `scaled` |
| `unfold` | every `kernel`x`kernel` neighbourhood as channels (order: input channel, row, column), zeros outside | `kernel` 2 or 3, `stride`, `padding` |
| `shuffle`, `unshuffle` | pixel shuffle and its inverse; `clamped` limits a shuffle to [0, 1] | `factor` 2 or 8, `clamped` |
| `scale` | each channel times its factor | |
| `concat` | the inputs' channels, cropped to the smallest size | |
| `pad` | the last row and column repeated until both sizes are multiples of `factor` | `factor` 1 to 64 |

Conversions connect a program with pictures and with the integers of exact stages.
Integers count 2^-`shift`.

| `op` | Inputs | Result | Fields |
|---|---|---|---|
| `picture` | the luma of `n` pictures, and `2n` chroma planes of half its size, `uint8` | three channels per picture from 0 to 1, each chroma value repeated 2x2 | `centered` |
| `bytes` | pictures of three channels each, numbers or `int32` | `uint8`: from channel `first` of each picture on, clamped to [0, 1], the means of `factor`x`factor` cells, times 255, rounded to the nearest number | `first`, `factor` 1 or 2, `centered`; for `int32` also `shift` |
| `real` | `int32` | the numbers they stand for | `shift` |
| `round` | numbers | `int32`: the nearest whole numbers from -128 to 127 | `shift` |
| `choose` | an encoder's values, their steps and means, and optionally their entropy indexes, all but the first `int32` | `int32`: `value / max(step, 1/2) - mean`, rounded, from -128 to 127 | `shift`, `groups`; with indexes also `skipped` |
| `update` | the same with indexes, and optionally an earlier result | `int32`: the same, for all channels | `shift`, `groups`, `skipped` |
| `rows` | symbols and entropy indexes, `int32` | `int16`: `symbol << 8 \| index` | |
| `fixed` | numbers | `int32`: the nearest integers, of the channels from `first` on, between `least` and `most` if given | `shift`, `first`, optionally `groups`, `least`, `most` |
| `index` | scales | `int32`: how many of the ascending `edges` are not above the scale, or `skipped` for scales up to `threshold` | `shift`, `first`, `edges` (a range of `int32`), `threshold`, `skipped`, optionally `groups` |
| `restore` | symbols and their means, optionally the latent before, and with that optionally steps, all `int32` | numbers or `int32`: `symbol + mean` where the group is active, elsewhere the latent before or 0, times the steps | `shift`, `groups` |
| `crop` | numbers, and any `int32` tensor | the top left of the first, with the size of the second | |

`centered` moves a picture's range to [-1/2, 1/2]; without the field it is 0 to 1. Pictures of
`int32` are converted exactly. NVCR up to 1.9.3 rounds `bytes` of `factor` 2 down unless the
step has `nearest` 1, so packs keep that field; newer versions ignore it.

`choose` and `update` code one spatial step. At a position in row `y` and column `x`, group
`groups[2 (y mod 2) + x mod 2]` of the values' channels is active. The result of `choose`
has only the active values, so the values have a multiple of its channels. `update` has four
groups and writes all channels: those that are not active keep the earlier result, or get
0. Values with the index `skipped` get 0. Steps with one channel serve all channels, and
steps with one position all positions.

With `groups`, `fixed` and `index` take only the active channels too, counted from `first`. `restore`
always has four groups; its symbols and means have all channels, or only the active quarter.
Integers in `edges`, `threshold`, `least` and `most` count 2^-`shift` like the tensors.

A block of `C` channels, with `f(v) = v sigmoid(4 v)`:

```text
t = f(w0 x + b0)               1x1, C to `inner`
t = depthwise3x3(t) + b1       zeros outside the picture
u = w2 t + b2 + x              1x1, `inner` to C
t = f(w3 u + b3)               1x1, C to `chunks` groups of `hidden`, then added up
y = w4 t + b4 + u              1x1, `hidden` to C; plus x where the kernel adds two
```

`layers` holds `weights` and `bias` of the five, and `kernel` of all but the
depthwise one. `w3` stores its groups one after the other.

## Kernels

The 1x1 convolutions are one Triton kernel, compiled per combination of its options
([source](../../scripts/backends/fp16_kernels.py)). Arguments, in order: pointers to
weights, input, bias, two residuals, scale and output; then as 32-bit integers the
output channels, input channels, positions, the strides of input, residuals and
output in elements, and the input channels taken from the first of two tensors; then
the distance to the second one as a 64-bit integer; then two null pointers. Strides
and the number of positions are multiples of 16, and all pointers are 16-byte aligned.

Products add up in FP16, which consumer GPUs do at twice the speed of FP32 sums.
Bias, activation, residuals and scale use FP32.

## Numerics

This is NVCR's native arithmetic, not an exact profile. On one GPU the result does not
depend on the tile size, on how a picture is split into strips, or on running a program
in parts, so an encoder and a decoder stay identical. GPU generations differ: the RTX
4070 (SM 8.9) and RTX 5060 (SM 12.0) round the same program differently, so a native
stream still needs the encoder's GPU generation. `nvcr.fx.v1` is the profile for
decoding across them.

## Running a part

Any named tensor can serve as an input or as an output of a run; only the steps in
between are computed. DCVC-RT uses this to skip drawing pictures that the encoder does
not need, and to prepare the next picture's context early.

## In an exact stream

The packs also have the networks around the `nvcr.fx.v1` stages, which nothing reads back.
`p_encode` and `p_display` replace the plans of the same name. `i_encode` does the same for
keyframes and takes the place of two plans, `i_display` converts the exact keyframe, and
`i_symbols_*` and `p_symbols_*` choose the encoder's symbols, one program per spatial step,
so that a picture never waits for the CPU. With the exact stages they are all that the
[`cuda` provider](cuda-bundle.md) needs.

## In a native stream

DCVC-RT's pack also has the native programs, which share their weights with those above. DCVC-UF's
native streams use the programs above as they are, and `native.fp16` for the rest: each exact stage as
a network of the same name with the same `int32` tensors. Rows of factors take the place of the QP,
and `groups` that of the parity masks. A stage hands its results on as integers, so they are the same
wherever a run stops.
