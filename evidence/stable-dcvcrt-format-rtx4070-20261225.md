# DCVC-RT stream format 1 (2026-12-25)

Checks of the [frozen format](../docs/spec/dcvc-rt-v1.md) and of FFmpeg's files in it.

Setup: RTX 4070, driver 580.178.04, Ubuntu, `cuda` provider without TensorRT, model files
`nvcr-cuda-dcvcrt-cvpr2025-e9462374f6ca`, FFmpeg 8.1.2.

| Check | Result |
|---|---|
| Stored streams: 176x144 past the feature reset, all QPs with a second keyframe at 210x118, 1280x720 with two entropy coders, numbered units with a recovery | Same pictures as when stored |
| An exact 1280x720 stream written by NVCR 1.7.0 with TensorRT | Plays. Every value is within 1 of what 1.7.0 shows, luma and chroma |
| One wrong byte in a stored stream, one wrong sum in `pictures.txt` | Both fail the check |
| All other tests | 57 of 57 |
| FFmpeg, lifecycle through libavcodec | DCVC-RT and DCVC-UF pass |
| FFmpeg, files (`test_ffmpeg.py`) | DCVC-RT 15 pass, 1 does not apply; DCVC-UF 13 pass, 3 do not apply |

New in the FFmpeg tests: a file made with the defaults has the stream header, a file or a keyframe that
names a later format is refused as such, and a stored `.mkv` still plays.

Not checked: `-numerics native`, which needs a build with TensorRT; other GPU models; the
stored streams on ONNX Runtime; exact streams of 1.6.0.
