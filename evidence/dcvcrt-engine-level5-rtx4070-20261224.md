# DCVC-RT engines at TensorRT optimization level 5 (2026-12-24)

Builder optimization level 5 against 2 for the `720p` and `1080p` profiles, same
models, on an RTX 4070 (driver 580.178.04, TensorRT 10.9.0, CUDA 12.8).

- **Faster:** 9 to 25 % less time per frame.
- **Rate and quality:** no consistent change.
- **`nvcr.fx.v1`:** files decode across both levels with identical pictures.
- **Native files break:** engines at one level reject native files written at the
  other.

## Speed

Codec interval in ms per frame, medians of 3 to 5 interleaved runs, GPU otherwise
idle. NVCR `650c837d147e5f54f963740a6d628103e0b47736`, Release build. GOP 100: 100
frames at QP 21. All-intra: 32 frames at QP 21.

| Case | Encode, level 2 | Level 5 | | Decode, level 2 | Level 5 | |
|---|---:|---:|---:|---:|---:|---:|
| 1080p BasketballDrive, GOP 100 | 14.44 | 12.28 | -15 % | 19.78 | 17.63 | -11 % |
| 1080p BasketballDrive, all-intra | 47.47 | 41.93 | -12 % | 37.38 | 32.88 | -12 % |
| 720p FourPeople, GOP 100 | 6.78 | 5.09 | -25 % | 9.08 | 7.24 | -20 % |
| 720p Johnny, all-intra | 20.01 | 17.93 | -10 % | 15.71 | 14.23 | -9 % |

Control: 720p engines rebuilt at level 2 from the same models take 6.77 and 9.09 ms
in the third case, so the gain is the level and not the rebuild.

Building the 720p set takes 8.6 minutes instead of 3.1. Plan sizes are the same.

## Rate and quality

Complete-file BD-rate of level 5 against 2, PSNR-YUV 6:1:1, QP 0, 21, 42, 63, each
file decoded by the engines that wrote it. 64 frames at 1080p, 96 at 720p.

| Sequence | BD-rate |
|---|---:|
| 1080p BasketballDrive | +0.30 % |
| 1080p HoneyBee | +0.15 % |
| 720p FourPeople | -1.72 % |
| 720p in_to_tree | -0.59 % |

## Decoding across levels

NVCR `72a8645ea932d1bcdd7f46d5f402e662ad8a96a9`.

Native, 720p: FourPeople, Johnny, in_to_tree, and old_town_cross, 48 frames, GOP 16,
QP 12 and 48, written with the current level 2 engines:

| Decoder engines | Files decoded |
|---|---|
| The same | 8 of 8 |
| Rebuilt at level 2 | 8 of 8, identical pictures |
| Level 5 | 0 of 8, rejected as malformed |

BasketballDrive at 1080p and FourPeople at 720p fail in both directions, at the
first picture. No wrong picture was written.

`nvcr.fx.v1`, 17 frames, GOP 9, QP 32, BasketballDrive 1080p and FourPeople 720p:
files written at either level decode at either level with identical pictures. The
exact plans are the same in both sets; the level changes the encoder's analysis and
the display stage.

## Engines

First 16 digits of the SHA-256 of `engine.sha256`:

| Set | Digest |
|---|---|
| 720p current, level 2 | `fb797ee54f3d0542` |
| 720p rebuilt, level 2 | `338c866f244a9b37` |
| 720p, level 5 | `70bcc6030483445e` |
| 1080p current, level 2 | `ae4e4296c2de6376` |
| 1080p, level 5 | `44dd17369677a9af` |

## Not checked

Other GPUs, including Jetson, although the profiles apply to all of them; the four
smaller profiles; `nvcr.fx.v1` speed; frames smaller than the profile; memory use.
