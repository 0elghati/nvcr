# DCVC-UF stream format 1 (2026-12-25)

Checks of the [frozen format](../docs/spec/dcvc-uf-v1.md) and of FFmpeg's files in it.

Setup: RTX 4070, driver 580.178.04, Ubuntu 24.04, `cuda` provider without TensorRT, model files
`nvcr-cuda-dcvcuf-cvpr2026-hts-0ff6477ece67`, FFmpeg 8.1.2.

| Check | Result |
|---|---|
| Stored streams: 176x144 past the reset of the feature memory, with an unfinished group; QP 0 to 63 with a second keyframe, a group of four and uneven times at 210x118; 1280x720 with three and five entropy coders; numbered groups with a recovery | Same pictures and times as when stored |
| Exact 176x144 streams written by NVCR 1.7.0 and 1.9.3 with TensorRT, 30 pictures | Both play. Every value is within 1 of what those versions show, luma and chroma; 3.5 % of the values differ |
| Stored streams of DCVC-RT | Same pictures as before |
| One wrong byte in a stored stream, one wrong sum in `pictures.txt` | Both fail the check |
| All tests that need no GPU | 57 of 57 |
| FFmpeg from the unpacked package, lifecycle through libavcodec | DCVC-RT and DCVC-UF pass |
| FFmpeg, files (`test_ffmpeg.py`) | DCVC-RT and DCVC-UF: 15 pass each, 1 does not apply |

FFmpeg now encodes DCVC-UF in exact mode unless told otherwise, as it does DCVC-RT. So the tests for
the stream header, for files in a later format, and for a stored `.mkv` now cover both.

Not checked: FFmpeg with TensorRT engines for DCVC-UF, and `-numerics native` with them; other GPU
models; the stored streams on ONNX Runtime; exact streams of 1.6.0.
