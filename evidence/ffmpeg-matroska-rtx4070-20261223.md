# DCVC-RT through FFmpeg and Matroska (2026-12-23)

Checks of the `libnvcr` encoder and decoder described in
[ffmpeg.md](../docs/ffmpeg.md).

## Setup

- RTX 4070, driver 580.178.04, TensorRT 10.9, CUDA 12.8, Ubuntu; NVCR Release
  build with warnings as errors.
- NVCR `72a8645ea932d1bcdd7f46d5f402e662ad8a96a9`, shared library.
- `ffmpeg-8.1.2.tar.xz` from ffmpeg.org, SHA-256
  `464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c`. Its
  signature was not checked. Configured with `--disable-x86asm`.
- Both were built by following the guide on an untouched FFmpeg tree. The wrapper
  compiles without warnings.
- Engines `rtx4070-ubuntu2404`.

## Lifecycle, through libavcodec

`integrations/ffmpeg/api_tests.c`, built against the installed libraries with
`pkg-config` alone. It passes at 176x144 and 640x360:

| Step | Result |
|---|---|
| Encode 10 frames, GOP 4 | One packet per frame; time, duration, and keyframe flags as given |
| Drain | `AVERROR_EOF`, nothing held back; further frames refused |
| Flush the encoder, encode again | Identical packets |
| Decode, drain | Every picture, in order, with its time |
| Flush the decoder, start after the keyframe | Nothing until the next keyframe, then identical pictures |

## Files, through the `ffmpeg` command

`integrations/ffmpeg/test_ffmpeg.py`, Akiyo 176x144, 48 frames, GOP 12:

| Check | Result |
|---|---|
| Pictures against `nvcr encode` and `nvcr decode`, native | Identical |
| The same with `nvcr.fx.v1`, QP 40 | Identical |
| Constant and variable frame rate | Every timestamp kept |
| Seek to a keyframe, and between two | Same pictures as a full decode |
| Stream copy of a file with FLAC audio | Same pictures |
| Predicted packet 17 lost, or damaged | Pictures 17 to 23 missing, all others correct |
| File cut in half | Correct pictures up to the cut |
| Two encoders in one process | Same result as one |
| Odd size, missing engine, unknown numerics | Refused with a message |
| `ffprobe` | Describes the stream without an engine |

The picture and seek checks also pass at 1920x1080 on BasketballDrive.

A lost or damaged keyframe removed its whole GOP and nothing else. NVCR packets
have no frame counter, so a loss is found by the entropy check of the next
packet. It was found in all cases here; that is not a proof for every stream.

## Speed

BasketballDrive 1920x1080, GOP 100, QP 32. Time per frame of the whole program,
from the difference between runs of 300 and 100 frames; two runs each. These
include file reading and are not the codec intervals reported elsewhere.

| | `ffmpeg` | `nvcr` |
|---|---:|---:|
| Encode, ms | 22.4, 22.6 | 22.4, 22.4 |
| Decode, ms | 20.4, 20.3 | 20.3, 19.9 |
| 300-frame file, bytes | 998,938 | 997,404 |

## Not checked

Other FFmpeg versions, containers, codecs, and providers; Jetson; more than one
GPU; long recordings; players other than this FFmpeg.
