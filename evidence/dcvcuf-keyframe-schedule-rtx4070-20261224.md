# DCVC-UF keyframe schedule (2026-12-24)

NVCR copied the schedule of upstream's `test_video.py`, which keeps counting
across an intra frame. With an intra period of 32, intra frames fell at pictures
0 and 33 only, and no feature-memory reset after them
([C7 evidence](phase-c7-dcvcuf-export-20261031.md)). Now every intra frame starts
the schedule again: a keyframe, then the period's pictures, repeated.

## Setup

- RTX 4070, driver 580.178.04, TensorRT 10.9, CUDA 12.8, Release builds; native
  numerics, the 1080p engines of the
  [bundle evidence](fx-engine-bundles-rtx4070-20261116.md).
- **Before:** NVCR `72a8645ea932d1bcdd7f46d5f402e662ad8a96a9`.
- **After:** the same with this change to `src/dcvcuf/adapter.cpp`, built together
  with DCVC-UF support for the FFmpeg wrapper.
- BasketballDrive 1920x1080, 500 pictures, QP 32. PSNR-Y is the mean of every
  fifth picture, per 100 pictures. Digests are the first 12 digits of the
  SHA-256 of the `.nvcr` file.

## Result

| GOP | Build | File, bytes | Digest | PSNR-Y, dB, pictures 0–99 to 400–499 |
|---|---|---:|---|---|
| 32 (default) | Before | 14,551,473 | `dba2eb58387b` | 32.86, 32.34, 30.02, 14.33, 6.81 |
| 32 (default) | After | 1,509,611 | `5513b9d4ce67` | 32.92, 32.70, 32.96, 33.21, 32.59 |
| 65528 | Before | 1,248,919 | `70fb21ec0491` | 32.84, 32.57, 32.89, 33.00, 32.48 |
| 65528 | After | 1,248,919 | `70fb21ec0491` | 32.84, 32.57, 32.89, 33.00, 32.48 |

- At GOP 32 the first 66 pictures are identical in both builds.
- With one intra frame, upstream's own test setting (`intra_period -1`), the file
  is byte-identical.
- The old decoder gives the same pictures for the new files. The stream format
  and the decoder did not change.
- `tests/dcvcuf_adapter_tests.cpp` checks the schedule without a GPU: keyframes at
  0, 33, 66 and 99 with GOP 32, one reset per GOP, and the old resets every 32
  pictures with a single intra frame.

## Consequence

Beyond picture 57, a stream with a repeated intra period is no longer
byte-identical to upstream's, whose schedule does not repeat. Not checked: the
native fused path, other resolutions, and rate against upstream at a repeated
period, which upstream cannot produce.
