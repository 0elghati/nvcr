# DCVC-RT and DCVC-UF without TensorRT (2026-12-24)

The `cuda` provider runs `nvcr.fx.v1` for both codecs on NVCR's own kernels. Compared with
the TensorRT provider on an RTX 4070:

- **Same bits:** streams and pictures are identical at every size both can decode, from 66x64 to
  2560x1440.
- **Nothing to install but the driver:** the `nvcr` binary needs `libcuda.so.1` and the
  usual C and C++ libraries, no CUDA runtime and no TensorRT.
- **One directory per codec:** 281 MB for DCVC-RT and 327 MB for DCVC-UF, instead of an
  engine bundle of several hundred megabytes for every picture size.
- **Same speed.** A session starts slightly sooner.

Only the RTX 4070 is tested. That the provider runs on every GPU from Ampere on follows
from its kernels and its files; no other GPU has confirmed it yet.

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, Ubuntu, Release builds:

- **TensorRT:** `main` at `26ce6ba`, TensorRT 10.9.0, an engine bundle per size with the
  FP16 pack and the exact programs.
- **CUDA:** this change, `-DNVCR_ENABLE_CUDA=ON -DNVCR_ENABLE_TENSORRT=OFF`, with
  [one directory per codec](../docs/spec/cuda-bundle.md) made from the 1080p bundles. The
  programs, packs and tables of all six bundles of a codec are the same files.

## Streams and pictures

Each case encodes with both builds and decodes with both. Everything is identical.

| Codec | Sizes | Pictures | GOP | QP |
|---|---|---:|---:|---:|
| DCVC-RT | 1080p, 720p, 540p, 360p, CIF, QCIF | 70 | 32 | 21 |
| DCVC-UF | 1080p, 720p, 540p, 360p, CIF, QCIF | 49 | 32 | 21 |
| DCVC-RT | 1918x1078, 1366x768, 642x358, 66x64 | 70 and 12 | 100 and 5 | 21 and 0 |
| DCVC-UF | 1918x1078, 1366x768, 1080x1920, 642x358, 66x64 | 41 and 21 | 32 and 8 | 21 and 63 |

DCVC-UF streams at 2560x1440 (17 pictures) are identical too. DCVC-RT at 1080x1920 gives
identical streams, but neither build decodes them: DCVC-RT's payload is limited to
1920x1080, which its exact encoder does not check. This is not new.

## Speed

Diagnostic single runs, codec pictures per second as printed by the CLI after the first
output, QP 21, GOP 32.

| Codec, size | Encode, TensorRT | Encode, CUDA | Decode, TensorRT | Decode, CUDA |
|---|---:|---:|---:|---:|
| DCVC-RT, 1080p | 59 | 59 | 57 | 57 |
| DCVC-RT, 720p | 135 | 135 | 130 | 129 |
| DCVC-RT, 360p | 395 | 394 | 399 | 399 |
| DCVC-RT, QCIF | 846 | 850 | 902 | 904 |
| DCVC-UF, 1080p | 121 | 121 | 110 | 110 |
| DCVC-UF, 720p | 272 | 270 | 249 | 252 |
| DCVC-UF, 360p | 950 | 948 | 751 | 841 |
| DCVC-UF, QCIF | 2337 | 2338 | 1880 | 1882 |

Encoding one 1080p picture, with the start of the process and the session, takes 0.74 s
instead of 0.79 s with DCVC-RT and 0.74 s instead of 0.80 s with DCVC-UF (medians of 5).

## What it refuses

Each of these ends with an error before any picture is coded: `--numerics native` and
`nvcr.intconv.v1`, native streams, a directory without `cuda_manifest.json` or for another
codec, and a changed file.

## Tests

The new build passes its suite of 45 tests except `nvcr_measurement_semantics`, which needs
NumPy and passes where that is installed. A round trip at 176x144, 642x358, 1920x1080 and
64x96 from one directory and one session per codec is part of it when the build knows the
directories.

The TensorRT build codes the same streams and pictures as before in all modes: DCVC-RT
native, `nvcr.intconv.v1` and `nvcr.fx.v1`, DCVC-UF native and `nvcr.fx.v1`, each at six
sizes, and MLVC at 640x360. Its test results equal those of `main`.
