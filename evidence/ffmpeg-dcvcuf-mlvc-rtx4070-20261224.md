# DCVC-UF and MLVC through FFmpeg and Matroska (2026-12-24)

Checks of the `libnvcr` wrapper described in [ffmpeg.md](../docs/ffmpeg.md) with
all three codecs. The [first evidence](ffmpeg-matroska-rtx4070-20261223.md) covers
DCVC-RT alone, before the wrapper could hold pictures back.

## Setup

- RTX 4070, driver 580.178.04, TensorRT 10.9, CUDA 12.8, Ubuntu; NVCR
  `12054c7efc9054320ebb8394f62c52c0cceefa8b`, Release, shared library, warnings as
  errors.
- FFmpeg 8.1.2 from the archive named in the first evidence, `--disable-x86asm`.
  Both were built by following the guide on untouched trees. The wrapper compiles
  without warnings.
- TensorRT engines; first 12 digits of the SHA-256 of `engine.sha256`: DCVC-UF
  176x144 `0fe18aca34ac` and 1920x1080 `d897afd5290d`, MLVC-S perceptual
  `13cd339442cf`, DCVC-RT 176x144 `a9e83ef2e67b`.

## Lifecycle, through libavcodec

`integrations/ffmpeg/api_tests.c`, Foreman 176x144, 20 pictures, GOP 8. It checks
that packets follow each other without gaps, that draining delivers every picture,
that a flushed encoder repeats its packets, that every picture has its own time
and duration, and that decoding from the second packet starts at the next keyframe
with identical pictures.

| Codec | Packets | Result |
|---|---:|---|
| DCVC-RT | 20 | Passes |
| DCVC-UF | 6 | Passes |
| MLVC | 20 | Passes |

## Files, through the `ffmpeg` command

`integrations/ffmpeg/test_ffmpeg.py`, Akiyo 176x144, 47 pictures, GOP 16. The
length leaves DCVC-UF an unfinished group.

| Check | DCVC-RT | DCVC-UF | MLVC |
|---|---|---|---|
| Pictures against `nvcr`, native | Identical | Identical | Identical |
| The same with `nvcr.fx.v1`, QP 40 | Identical | Identical | No exact profile |
| Time, duration, and keyframe flag of every packet and picture | As expected | As expected | As expected |
| Variable frame rate | Every time kept | Every time kept | Every time kept |
| Seek to a keyframe, and five pictures after one | Same pictures | Same pictures | Same pictures |
| Stream copy of a file with FLAC audio | Same pictures | Same pictures | Same pictures |
| Predicted packet lost, or damaged | Rest of the GOP missing, all others correct | The same | Not tested here, see below |
| File cut in half | Correct pictures up to the cut | The same | The same |
| Two encoders in one process | Same result as one | The same | The same |
| Odd size, missing engine, unknown codec or numerics | Refused with a message | The same, also GOP 12 | The same |

The picture and seek checks also pass for DCVC-UF at 1920x1080, with the lost and
damaged packets, and for MLVC at 960x540, both on BasketballDrive.

MLVC also passes this suite on ONNX Runtime 1.26.0 on the CPU of an x86 laptop.
There, an FFmpeg built with the address and undefined-behaviour sanitizers gave no
report.

## Picture times inside DCVC-UF's groups

Foreman 176x144, 47 pictures, GOP 16, against a lossless file with one picture per
packet. All times are identical at 29.97 and 59.94 fps, with a 1/90000 time base
and a late start, and at a variable frame rate. Cutting a file without re-encoding
and looping it three times give unchanged pictures.

## Lost packets

Akiyo, Foreman, and Coastguard at 176x144, 100 pictures, GOP 32. For DCVC-RT and
DCVC-UF, each predicted packet of one GOP was removed in turn.

| Codec | Losses | Noticed | Files with a wrong picture |
|---|---:|---:|---:|
| DCVC-RT | 93 | 90 | 0 |
| DCVC-UF | 12 | 9 | 0 |
| MLVC | 3 | 0 | 3 |

The losses that DCVC-RT and DCVC-UF did not notice were the last packet before a
keyframe, on which nothing depends. NVCR packets have no frame counter, so this is
not a proof for every stream. MLVC showed 23 wrong pictures per file, up to the
next keyframe, with a PSNR-Y to the right ones as low as 21.5 dB.

## Speed

Time per picture of the whole program, from the difference between a long and a
100-picture run; every value is one pair of runs. They include file reading and are
not the codec intervals reported elsewhere. One or two CPU cores were busy with
another test.

| BasketballDrive, GOP 32, QP 32 | `ffmpeg`, ms | `nvcr`, ms |
|---|---:|---:|
| DCVC-UF 1920x1080, encode, 500 pictures | 10.5, 10.6, 10.5 | 10.1, 10.5, 9.8 |
| DCVC-UF 1920x1080, decode, 500 pictures | 11.8, 11.8, 12.0 | 11.7, 11.9, 11.9 |
| MLVC 960x540, encode, 300 pictures | 5.4, 5.4 | 5.3, 5.3 |
| MLVC 960x540, decode, 300 pictures | 5.7, 5.8 | 5.3, 5.6 |

For 300 pictures the `.mkv` file is 0.2 % larger than the `.nvcr` file.

## Not checked

The native fused DCVC-UF path, MLVC's other models, DCVC-RT on ONNX Runtime,
Jetson, more than one GPU, long recordings, and other FFmpeg versions, containers,
and players.
