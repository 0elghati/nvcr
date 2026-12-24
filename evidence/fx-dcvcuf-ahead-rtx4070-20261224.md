# Exact DCVC-UF and keyframes without waiting for the CPU (2026-12-24)

The follow-up to [the exact stages' CUDA kernels](fx-cuda-programs-rtx4070-20261224.md). Those
had made DCVC-RT's exact mode twice as fast; DCVC-UF and all keyframes still went back and
forth between CPU and GPU. On an RTX 4070, compared with NVCR 1.9.1:

- **DCVC-UF** encodes 1080p at 141 pictures per second instead of 63, and decodes at 125
  instead of 65. That is faster than its native mode, which still runs TensorRT plans.
- **Keyframes** of both codecs encode more than twice as fast.
- **Same bits:** with the same bundle, streams and pictures are identical to 1.9.1's.

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, TensorRT 10.9.0, Ubuntu, Release builds of `d2f13df`
("1.9.1"), `562528e` ("1.9.2") and this change ("Now"). The first two run DCVC-UF with
TensorRT plans for the networks around the exact stages, and "Now" with its
[FP16 pack](../docs/spec/fp16-pack.md). DCVC-RT has plans in 1.9.1 and its pack since 1.9.2.

## Speed

Pictures per second with `--numerics nvcr.fx.v1` after the first picture, as printed by the
CLI: whole GOPs, QP 21, medians of 3 runs for "Now", one run for the others.

| DCVC-UF | Encode 1.9.1 | 1.9.2 | Now | | Decode 1.9.1 | 1.9.2 | Now | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p BasketballDrive, GOP 96 | 63 | 82 | 141 | 2.2× | 65 | 84 | 125 | 1.9× |
| 1080p BasketballDrive, GOP 32 | 55 | 71 | 123 | 2.2× | 60 | 78 | 111 | 1.9× |
| 1080p BasketballDrive, keyframes only | 8.6 | 10.7 | 23.0 | 2.7× | 13.6 | 20.4 | 23.7 | 1.7× |
| 720p FourPeople, GOP 96 | 141 | 188 | 311 | 2.2× | 140 | 188 | 281 | 2.0× |
| 540p BasketballDrive, GOP 96 | 226 | 327 | 539 | 2.4× | 229 | 315 | 469 | 2.1× |
| 360p BasketballDrive, GOP 96 | 430 | 661 | 1017 | 2.4× | 401 | 625 | 863 | 2.2× |
| CIF, GOP 96 | 670 | 1186 | 1698 | 2.5× | 635 | 1092 | 1398 | 2.2× |
| QCIF, GOP 96 | 1089 | 2336 | 2882 | 2.6× | 1017 | 2097 | 2214 | 2.2× |

| DCVC-RT | Encode 1.9.1 | 1.9.2 | Now | | Decode 1.9.1 | 1.9.2 | Now | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1080p BasketballDrive, GOP 100 | 24.5 | 59.8 | 61.6 | 2.5× | 28.8 | 58.2 | 58.7 | 2.0× |
| 1080p BasketballDrive, GOP 32 | 23.6 | 55.4 | 59.2 | 2.5× | 28.1 | 55.6 | 56.4 | 2.0× |
| 1080p BasketballDrive, keyframes only | 9.0 | 11.9 | 20.0 | 2.2× | 12.7 | 19.5 | 20.9 | 1.6× |

What made the difference:

- **Work ahead.** DCVC-UF submits a group's stages without waiting. While the CPU decodes a
  group's symbols, the GPU computes its context, and while the CPU copies pictures out, the
  next group's memory. In the middle of a GOP the GPU never runs dry: 57 ms per group of
  eight pictures to encode, and 71 ms to decode, of which 50 are exact matrix products and
  17 the networks that draw the pictures.
- **Symbols on the GPU.** The encoder's networks, its choice of symbols and the packing for
  the entropy coder run as GPU programs, for DCVC-UF's groups and for the keyframes of both
  codecs. The CPU only codes.
- **Drawing.** DCVC-UF's pictures come from an FP16 program that needs 17 ms per group,
  where the TensorRT plan needs about 25.
- **Even shares.** Each GPU core gets the same number of whole rounds of a matrix product. At
  1080p that saves 1 %, at 360p 3 % and at QCIF 12 % of the time of the exact stages.

## Same bits

- **Streams and pictures:** at all six sizes, with the same bundle, 1.9.1 and this version
  write identical DCVC-UF streams and pictures (33 pictures, QP 21). The same holds for
  DCVC-RT at 1080p (60 pictures).
- **With the pack** the encoder's own networks round differently, so it chooses some other
  symbols. 1.9.1 decodes those streams: keyframes are identical, and in the other pictures,
  which are drawn in FP16, about 3 % of the samples differ, by one code value.
- **CPU and GPU:** ONNX Runtime CPU and the RTX 4070 decode each other's exact DCVC-UF
  streams, over 105 QCIF pictures with a memory reset and two keyframes. The keyframes are
  identical, and other samples differ by at most one code value. The entropy decoder checks
  at the end of every group that it is in the encoder's state, which it would not be after
  a single different index. ONNX Runtime CPU also writes the same stream as with 1.9.1.
- **Every stage** of both codecs still equals the CPU reference, and the new steps are tested
  against their definitions (`nvcr_fx_cuda_tests`, `nvcr_fp16_steps_tests`). An RTX 5060
  Laptop GPU (SM 12.0) passes the same tests.

## Rate and quality

Complete-file BD-rate of exact DCVC-UF with the pack against exact DCVC-UF with plans: 97
pictures, one keyframe, QP 0, 21, 42, 63, PSNR-YUV 6:1:1.

| BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---:|---:|---:|---:|---:|---:|
| -0.08 % | +0.01 % | +0.13 % | +0.59 % | -0.30 % | +0.07 % |
