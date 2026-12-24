# DCVC-RT as FP16 GPU programs (2026-12-24)

DCVC-RT's networks run from one [FP16 pack](../docs/spec/fp16-pack-v1.md) instead of
the TensorRT plans. Compared with the level 5 engines of
[the same day](dcvcrt-engine-level5-rtx4070-20261224.md):

- **Faster:** at 1080p it encodes 107 pictures per second instead of 52 and decodes 98
  instead of 57; at 720p 237 instead of 125, and 215 instead of 137.
- **Rate and quality:** no change beyond noise.
- **One file:** 133 MB for all sizes and every GPU from SM 8.0 on, instead of 161 MB
  per size and GPU.

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, TensorRT 10.9.0, Ubuntu, Release build. The
pack was exported with PyTorch 2.6.0 and Triton 3.5.1 from the pinned checkpoints. Its
kernels are PTX for SM 8.0, which the driver compiled for the GPU (SM 8.9).

## Speed

Codec time in ms per picture as printed by the CLI, medians of 3 interleaved runs,
QP 21, without a wait after every frame, first keyframe included. TensorRT: level 5
engines at 720p and 1080p, the published ones below.

| Case | Encode, TensorRT | Programs | | Decode, TensorRT | Programs | |
|---|---:|---:|---:|---:|---:|---:|
| 1080p BasketballDrive, GOP 100, 200 pictures | 19.36 | 9.35 | 2.1× | 17.68 | 10.24 | 1.7× |
| 720p FourPeople, GOP 100, 200 pictures | 8.00 | 4.21 | 1.9× | 7.32 | 4.64 | 1.6× |
| 540p, GOP 100, 100 pictures | 4.52 | 2.95 | 1.5× | 4.28 | 3.11 | 1.4× |
| 360p, GOP 100, 100 pictures | 2.55 | 1.91 | 1.3× | 2.45 | 1.93 | 1.3× |
| 1080p BasketballDrive, keyframes only, 32 pictures | 42.00 | 29.66 | 1.4× | 33.06 | 25.91 | 1.3× |

Small pictures gain nothing: 352x288 takes 1.53 instead of 1.68 ms to encode, and 176x144
takes 1.28 instead of 1.07 ms to encode and 1.33 instead of 0.90 to decode. A picture is
about 260 GPU launches however small it is.

Where the time went at 1080p, GPU time per predicted picture in ms:

| Stage | TensorRT level 5 | Programs |
|---|---:|---:|
| Reference features | 5.23 | 3.11 |
| Analysis | 2.92 | 1.82 |
| Hyper analysis, prior, spatial prior | 2.34 | 1.92 |
| Synthesis: feature | 8.18 with picture | 1.95 |
| Synthesis: picture | | 3.24 |

- Products add up in FP16 at twice the FP32 rate, and activation, chunk sum, residual
  and scale run inside the convolution kernels. A 256-channel block takes 0.50 ms
  instead of 0.82.
- The encoder no longer draws pictures that nothing predicts from: only the picture
  before a reference reset, every 64 pictures.
- The next picture's context is prepared while the CPU codes symbols or copies the
  picture out, so the GPU does not wait for either.

## Rate and quality

Complete-file BD-rate against pinned upstream, with the settings and upstream curves of
[the gap evidence](dcvcrt-upstream-gap-rtx4070-20261223.md): 96 frames, one I frame, QP
0, 21, 42, 63, PSNR-YUV 6:1:1.

| Engines | BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Programs | +0.29 % | +0.70 % | +0.39 % | +0.82 % | +2.88 % | +1.02 % |
| TensorRT level 5 | +0.44 % | +0.49 % | +0.40 % | +0.87 % | +2.62 % | +0.96 % |

Every stage was compared with PyTorch in FP32 on real 1080p pictures. The largest
output error is 0.0032 on the picture (values from 0 to 1) and 0.0113 on the feature,
root mean squares 0.0003 for both.

## Same bits every time

On the RTX 4070 these give identical outputs, compared by digest:

- a stage run whole, or stopped at its inner tensors and continued;
- strips of 8.5 MB, or of 3 MB;
- 16 tile sizes for each of 18 layer shapes.

The RTX 5060 Laptop GPU (SM 12.0) ran the predicted-picture stages from the same file,
but rounded differently in each. Native streams therefore still need the encoder's GPU
generation. Keyframe stages and whole streams were not tried there.

## Tests

- CTest passes with 720p and 1080p bundles that hold the pack, including the I/P round
  trips that compare the encoder's own reconstruction with the decoder's output.
- The round trip passes with bundles without the pack.
- One pack encodes and decodes 176x144, 352x288, 640x360, 960x540, 1280x720 and
  1920x1080 at the PSNR of the TensorRT engines (within 0.03 dB).
