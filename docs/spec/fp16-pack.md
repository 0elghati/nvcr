# FP16 pack (`nvcr.fp16-pack.v2`)

One file with a codec's networks as lists of GPU steps, their weights in half
precision and the kernels that run them. NVCR runs it on any NVIDIA GPU from
Ampere (SM 8.0) on, for any picture size, without a TensorRT plan. DCVC-RT's
pack is `dcvcrt.fp16`, written by
[`export_fp16_pack.py`](../../scripts/backends/dcvcrt/export_fp16_pack.py).

## File

| Bytes | Content |
|---|---|
| 0–7 | `NVCRF16` and a line feed |
| 8–15 | size of the JSON text, little-endian |
| 16– | JSON text, then zeros up to a multiple of 64 |
| rest | data: weights and kernels |

The JSON object has `format`, `data_bytes`, `kernels` and `programs`. Version 1, all
that NVCR 1.9.1 reads, has no tensor types and none of the steps from `pad` on. A range
`[offset, bytes]` points into the data; offsets are multiples of 16. Weights are
little-endian IEEE half precision.

A **kernel** has `entry` (its function), `code` (a range: zero-terminated PTX or a
CUDA binary), `shared_bytes`, `warps`, and the `block_rows` output channels and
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
| `picture` | luma and two chroma planes of half its size, `uint8` | three channels from 0 to 1, each chroma value repeated 2x2 | |
| `bytes` | a picture | `uint8`: its channels from `first` on, clamped to [0, 1], times 255, rounded; with `factor` 2 the means of 2x2 cells times 255, rounded down | `first`, `factor` 1 or 2 |
| `real` | `int32` | the numbers they stand for | `shift` |
| `round` | numbers | `int32`: the nearest whole numbers from -128 to 127 | `shift` |
| `choose` | an encoder's values, their steps and means, the last two `int32` | `int32`: `value / max(step, 1/2) - mean`, rounded, from -128 to 127 | `shift`, `groups` |
| `rows` | symbols and entropy indexes, `int32` | `int16`: `symbol << 8 \| index` | |

`choose` codes one spatial step. Values and steps have a multiple of the means'
channels. At a position in row `y` and column `x`, group `groups[2 (y mod 2) + x mod 2]`
of the channels is active, and the result has only its values.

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

DCVC-RT's pack also has the networks around its `nvcr.fx.v1` stages, which nothing
reads back: `p_encode` and `p_display` replace the plans of the same name, and
`p_symbols_0` and `p_symbols_1` choose the encoder's symbols, so that a picture never
waits for the CPU. They share their weights with the native programs.
