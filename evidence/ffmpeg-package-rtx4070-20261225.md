# FFmpeg in the package for the driver alone (2026-12-25)

Checks of `nvcr-ffmpeg` in the `linux-x86_64-cuda` package.

Setup: RTX 4070, driver 580.178.04, Ubuntu 24.04, FFmpeg 8.1.2, model files
`nvcr-cuda-dcvcrt-cvpr2025-e9462374f6ca` and `nvcr-cuda-dcvcuf-cvpr2026-hts-0ff6477ece67`.

| Check, on the unpacked package | Result |
|---|---|
| Libraries that the commands need | The driver, zlib, and the C and C++ runtime of Ubuntu |
| Lifecycle through libavcodec (`api_tests.c`) | DCVC-RT and DCVC-UF pass |
| Files (`test_ffmpeg.py`) | DCVC-RT 15 pass, 1 does not apply; DCVC-UF 13 pass, 3 do not apply |
| The same in CI, on the package that CI built | Pass, on RTX 4070 |
| Clean Ubuntu 24.04 container with the driver alone (`scripts/first_run_acceptance.py`) | Pass. The README's commands install the package and the model files and run as written, `h264_nvenc` included. Without a network, FFmpeg encodes and decodes the same pictures as `nvcr`. 13 cases that must fail do so with a clear message |
| Size of the package | 27 MB, 10 MB without FFmpeg |

The tests use a generated clip, 176x144. Its sharp edges are blurred: at a low bit rate, the encoder
chooses the quality of the first keyframe from an estimate that fits camera pictures, and noise or
fractals cost several times as much.
