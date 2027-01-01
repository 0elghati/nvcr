# Native DCVC-UF on the `cuda` provider (2026-12-28)

The `cuda` provider runs DCVC-UF with `--numerics native`, on NVCR's own programs and without TensorRT or LibTorch.
It needs one more model file than the published directory for `nvcr.fx.v1` has: `native.fp16` (178 MB,
[format](../docs/spec/cuda-bundle.md)). `scripts/backends/dcvcuf/export_fp16_pack.py` makes it. It was not
published at the time and [now is](../docs/cli.md#without-tensorrt); without it the provider refuses native DCVC-UF.

- **Faster:** at 1080p it encodes at 213 fps and decodes at about 139 fps, against 167 and 127 fps with Microsoft's fused
  kernels in NVCR, and 136 and 109 fps in exact mode.
- **Same quality as exact mode**, at almost the same size.
- **Exact streams have not changed.**

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, Ryzen 7 5800X, Ubuntu 24.04, Release builds. "Microsoft" is the provider
`dcvcuf-upstream-cuda` of NVCR 1.11.0 (`782f8e3`). The measured code was based on `2ab6133`, the DCVC-RT work before it
was merged as #358. It was then moved onto `4edf7f0`, which has the Vulkan provider (#360) too; the runs below were not repeated
after that.

## Size and quality

Bytes of the file and PSNR-YUV (planes weighted 6:1:1).

| Sequence | Pictures | QP | Keyframe distance | Native | Exact | Microsoft |
|---|---:|---:|---:|---|---|---|
| BasketballDrive 1920x1080 | 57 | 0 | 96 | 21,507, 29.51 dB | 21,668, 29.52 dB | 22,739, 29.60 dB |
| BasketballDrive 1920x1080 | 97 | 21 | 96 | 125,678, 32.75 dB | 125,723, 32.76 dB | 129,219, 32.78 dB |
| BasketballDrive 1920x1080 | 57 | 42 | 96 | 247,751, 36.08 dB | 248,136, 36.08 dB | 251,584, 36.05 dB |
| BasketballDrive 1920x1080 | 57 | 63 | 96 | 784,641, 37.91 dB | 784,654, 37.91 dB | 790,553, 37.86 dB |
| FourPeople 1280x720 | 97 | 32 | 96 | 48,592, 40.89 dB | 48,514, 40.89 dB | 49,451, 40.79 dB |
| Johnny 1280x720 | 285 | 21 | 960 | 35,029, 39.77 dB | 35,220, 39.79 dB | 37,267, 39.68 dB |
| A 352x288 sequence | 62 | 32 | 24 | 15,054, 33.79 dB | 15,409, 33.81 dB | 15,568, 33.84 dB |

For each line:

- Encoding again gives the same native stream.
- A build with TensorRT gives the same native stream and pictures through its `cuda` provider.
- The exact stream equals the one from before this change. So do DCVC-RT's native and exact streams (40 pictures, QP 32).

## Speed and memory

BasketballDrive 1920x1080, QP 21, a keyframe every 96 pictures, 289 pictures, codec time, lowest and highest of 3 runs in turns.
Diagnostic, not the `docs/performance.md` protocol: clocks were not fixed.

| | Encode | Decode |
|---|---:|---:|
| Native on `cuda` | **213–214 fps** | **138–139 fps** |
| Microsoft's kernels | 166–168 fps | 126–127 fps |
| `nvcr.fx.v1` on `cuda` | 136–138 fps | 109 fps |

GPU memory of the process: 1,398 MiB to encode and 1,190 MiB to decode, against 2,062 and 1,702 MiB in exact mode.

## Streams of the other native paths

Native streams play only on the path that made them. All others stop with an error and show no wrong pictures:

| Encoder | Decoder | Result |
|---|---|---|
| `cuda` | `cuda` | plays |
| `cuda` | TensorRT | refused: the stream leaves out latents |
| `cuda` | Microsoft's kernels, NVCR 1.11.0 | refused, `malformed_bitstream` |
| TensorRT or Microsoft's kernels | `cuda` | `malformed_bitstream` |
| TensorRT | Microsoft's kernels, and the other way round | `malformed_bitstream` |

## Tests

On that machine 51 of 52 tests passed without TensorRT and 57 of 58 with it. The one that failed both times,
`nvcr_measurement_semantics`, needs NumPy, which its Python lacks. `nvcr_cuda_provider_tests` codes pictures of 176x144,
642x358, 1920x1080 and 64x96 natively.

## Not covered

Other GPUs, the Jetson, and FFmpeg and the C interface with native streams from this provider.
