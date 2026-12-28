# Native DCVC-RT on the `cuda` provider (2026-12-28)

The `cuda` provider runs DCVC-RT with `--numerics native` from the published directory for `nvcr.fx.v1`
([format](../docs/spec/cuda-bundle.md)). Its FP16 pack already had all 14 networks, so there is nothing new to
download, and no TensorRT plan is needed or checked.

- **Same streams:** byte-identical to those of NVCR 1.11.0 with TensorRT and the same pack.
- **Same speed**, within the spread of these runs.
- **Less processor time:** the host now sleeps while the GPU works, as it already did in exact mode.

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, Ryzen 7 5800X, Ubuntu 24.04, Release builds. The `cuda` build has no
TensorRT in it. The pack `dcvcrt.fp16` has the SHA-256 `ade04537023c…`. 1.11.0 is `782f8e3`, with a TensorRT engine
directory for 1080p that holds the same pack.

## Streams and pictures

110 pictures, a keyframe every 97, so each file has a reference reset and a second keyframe. SHA-256 of the files:

| Sequence | QP | Stream | Decoded pictures |
|---|---:|---|---|
| BasketballDrive 1920x1080 | 0 | `f2c49ece9ad8` | `8282d48e8950` |
| BasketballDrive 1920x1080 | 21 | `e841f0389cea` | `ab30e6203dba` |
| BasketballDrive 1920x1080 | 42 | `40bd2b5b5543` | `a5ed59e847bf` |
| BasketballDrive 1920x1080 | 63 | `9988fa613350` | `0f053418acde` |
| FourPeople 1280x720 | 32 | `423b3adb8559` | `f604ab09de39` |

Each line holds for 1.11.0, for the `cuda` provider and for the TensorRT provider of this version. 1.11.0 and the
`cuda` provider also decode each other's streams to the same pictures. With TensorRT plans and no pack, this version
writes the stream of 1.11.0 as well (40 pictures at QP 42).

`nvcr_cuda_provider_tests` codes pictures of 176x144, 642x358, 1920x1080 and 64x96 natively, and checks that native
DCVC-UF is refused.

## Time

BasketballDrive 1920x1080, QP 42, whole process, medians of 3 interleaved runs. Per picture: the difference between 217
and 25 pictures. Start-up: what remains at zero pictures. Diagnostic, not the `docs/performance.md` protocol: clocks
were not fixed.

| | | Time per picture | Processor time per picture | Start-up | Processor time of the start-up |
|---|---|---:|---:|---:|---:|
| 1.11.0, TensorRT directory with the pack | encode | 9.58 ms | 9.84 ms | 0.52 s | 0.66 s |
| | decode | 11.21 ms | 11.47 ms | 0.50 s | 0.65 s |
| `cuda`, host spins | encode | 10.13 ms | 10.39 ms | 0.46 s | 0.45 s |
| | decode | 11.06 ms | 11.48 ms | 0.47 s | 0.47 s |
| `cuda`, host sleeps | encode | 9.78 ms | **5.88 ms** | 0.47 s | 0.46 s |
| | decode | 11.09 ms | **3.29 ms** | 0.49 s | 0.49 s |

## Not covered

Other GPUs, the Jetson, FFmpeg and the C interface with native streams from this provider.
