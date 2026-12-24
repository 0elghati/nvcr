# Exact stages on NVCR's own CUDA kernels (2026-12-24)

The `nvcr.fx.v1` stages run straight from their programs instead of TensorRT plans with
Triton kernels. Compared with NVCR 1.9.1 on an RTX 4070:

- **Same bits:** streams and pictures are identical at every size.
- **Faster:** DCVC-RT encodes 1080p at 60 pictures per second instead of 24, and
  decodes at 58 instead of 28.
- **Everywhere:** every CUDA build of NVCR has the kernels, for any size and for GPUs from
  Ampere (SM 8.0) on. Until now they were only in builds with Triton, for one GPU model.

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, TensorRT 10.9.0, Ubuntu, Release build. The old
binary is `d2f13df`, on which 1.9.1 is based, with the exact level 5 bundles for 720p and
1080p and the published ones below. The new one adds the
[FP16 pack](../docs/spec/fp16-pack.md) for the networks around the exact stages.

## Speed

DCVC-RT with `--numerics nvcr.fx.v1`, codec time in ms per picture as printed by the CLI,
medians of 3 interleaved runs, QP 21, first keyframe included.

| Case, GOP 100 | Encode before | Now | | Decode before | Now | |
|---|---:|---:|---:|---:|---:|---:|
| 1080p BasketballDrive, 200 pictures | 42.33 | 16.75 | 2.5× | 36.19 | 17.35 | 2.1× |
| 1080p BasketballDrive, keyframes only, 24 pictures | 121.96 | 86.88 | 1.4× | 86.62 | 52.17 | 1.7× |
| 720p FourPeople, 200 pictures | 20.02 | 7.62 | 2.6× | 16.92 | 7.70 | 2.2× |
| 540p BasketballDrive, 100 pictures | 13.68 | 4.76 | 2.9× | 11.98 | 4.77 | 2.5× |
| 360p, 100 pictures | 8.06 | 2.84 | 2.8× | 7.19 | 2.69 | 2.7× |
| CIF, 100 pictures | 5.77 | 2.00 | 2.9× | 5.41 | 1.87 | 2.9× |
| QCIF, 100 pictures | 4.81 | 1.41 | 3.4× | 4.63 | 1.34 | 3.5× |

Decoding 1080p takes at most 1.9 GB of GPU memory instead of 3.1.

DCVC-UF's exact mode only swaps the kernels so far, which gives 1080p encoding at 76 instead
of 61 pictures per second and decoding at 80 instead of 63 (one run of 33 pictures, without
the keyframe).

Where the time went, GPU time per predicted 1080p picture while decoding:

| | Before | Now |
|---|---:|---:|
| Matrix products | 19.1 ms | 11.7 ms |
| Depthwise filters | 1.8 ms | 0.8 ms |
| Other exact operations | 1.2 ms | 1.3 ms |
| Picture, FP16 | 5.2 ms | 3.4 ms |
| Copies | 0.9 ms | 0.5 ms |
| GPU idle | 5.5 ms | 0.3 ms |

What made the difference:

- **Shared-memory layout.** A 16-bit product is four 8-bit ones on the tensor cores, whose
  measured limit is 117 T products per second. With the operands' rows one after the other,
  each matrix load touches eight memory lines and the cores wait: 40 T. With each 8x16
  matrix in a line of its own, products reach the limit, and whole layers 70 to 100 T.
- **Proofs instead of tests.** From the weights alone, NVCR shows when a program is loaded
  that a matrix product cannot leave the profile's range, so its kernel need not check
  every value. That holds for 665 of the 667 products of DCVC-RT and DCVC-UF; two that add
  an input of their stage get a kernel that checks. A product that could overflow 32-bit
  sums would be refused.
- **Work ahead.** Stages are submitted without waiting. While the CPU decodes symbols, the
  GPU computes the context, and the next picture's features while a picture is copied out.
  The encoder's symbols are chosen on the GPU, so no part of a picture waits for the CPU.

## Same bits

- **Streams and pictures:** at 1080p, 720p, 540p, 360p, CIF and QCIF, with the same bundle,
  the old and new encoder write identical streams, and the old and new decoder write
  identical pictures (GOP 32, QP 21, 60 to 100 pictures). The same holds for DCVC-UF (33
  pictures).
- **With the FP16 pack** the encoder's own networks round differently, so it chooses some
  other symbols. The old decoder decodes those streams to the same pictures as the new one.
- **CPU and GPU:** ONNX Runtime CPU writes the same QCIF stream as before, and the GPU decodes
  it: the keyframe is identical, and predicted pictures, drawn in FP16, differ by at most
  one code value.
- **Every stage** of both codecs equals the CPU reference at 240x240 and 176x144: whole, in
  both memory layouts, output by output, and stopped in the middle and continued. The same
  holds for random programs with every operation, and both failure limits are met from both
  sides (`nvcr_fx_cuda_tests`). An RTX 5060 Laptop GPU (SM 12.0) passes the same tests,
  with the portable build's kernels and with its own.

## Rate and quality

Complete-file BD-rate of the exact mode with the pack against the exact mode with plans:
96 frames, one I frame, QP 0, 21, 42, 63, PSNR-YUV 6:1:1.

| BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---:|---:|---:|---:|---:|---:|
| -0.34 % | -0.26 % | -0.06 % | -0.32 % | +0.11 % | -0.17 % |

Against pinned upstream the exact mode stays at about +6 %, where native DCVC-RT is at
+1.7 %: it does not skip near-certain symbols yet. That needs new exact programs.
