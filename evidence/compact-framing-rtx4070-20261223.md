# Compact predicted units and `NVCS` version 2 (2026-12-23)

Compatibility and rate of the default stream format introduced after NVCR 1.7.0.
The formats are specified in [bitstream.md](../docs/bitstream.md).

## Setup

- RTX 4070, driver 580.178.04, TensorRT 10.9, CUDA 12.8, Release builds with
  warnings as errors.
- **Old:** NVCR 1.7.0, `18b7f1df61f14efae4cf1b74d015c9dd20f2fc28`.
- **New:** `86780b4684e558f954d76f16d0333fb92114dc40`.
- Native engines `rtx4070-ubuntu2404`; `nvcr.fx.v1` from the qcif bundle.

## Framing per frame

| Layer | Old | New, predicted frame |
|---|---:|---:|
| `NVAU` header and model ID | 38 | 2 |
| `NVP1` payload header | 20 | 1 |
| `NVCR` packet and `NVCS` record length | 34 | 3 to 4 |
| Total | 92 | 6 to 7 |

The second frame of a file costs 9 bytes, because it sets the frame period.
Random-access units keep their full `NVAU` and payload headers.

## Compatibility

Foreman QCIF, 24 frames, GOP 12, QP 32. Digests are the first 12 digits of the
SHA-256 of the decoded YUV.

| File written by | Bytes | Decoded by | Result |
|---|---:|---|---|
| Old | 5,747 | Old | `00cde31c4978` |
| Old | 5,747 | New | `00cde31c4978` |
| New | 3,803 | New | `00cde31c4978` |
| New | 3,803 | Old | rejected: `invalid or unsupported NVCR sequence header` |
| Old, `nvcr.fx.v1` | 6,000 | Old | `5e01fbb98333` |
| New, `nvcr.fx.v1` | 4,056 | New | `5e01fbb98333` |

Damaged new files fail before a wrong frame is written:

| Damage | Error |
|---|---|
| First (intra) record removed | `compact access unit without a preceding random-access unit` |
| Last five bytes removed | `malformed or truncated packet record 23: ... truncated record` |
| One bit flipped in the first predicted payload | `DCVC-RT entropy decoding desynchronized` |

The other codecs keep full access units and only change file version. For each,
old to old, new to new and old to new give the same pictures (17 frames, QP 32):

| Codec, TensorRT | Old bytes | New bytes | Decoded YUV |
|---|---:|---:|---|
| MLVC-S, 640x360 | 24,642 | 24,134 | `d6798464267b` |
| MLVC `psnr`, 640x360 | 16,176 | 15,668 | `f4cb91c86571` |
| DCVC-UF HT-S, 1920x1080 | 49,990 | 49,906 | `a178ba464048` |

## Rate at equal quality

BD-rate on complete-file bytes against pinned upstream DCVC-RT `1feb52a5` with
`--force_zero_thres 0.12`; 96 frames, one I frame, QPs 0/21/42/63, PSNR-YUV 6:1:1:

| | BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Old | +8.82 % | +13.37 % | +8.06 % | +31.98 % | +53.17 % | +23.08 % |
| New | +3.41 % | +5.26 % | +3.12 % | +9.63 % | +15.06 % | +7.29 % |

Entropy bytes and decoded pictures are the same for both in all 20 cases. The
per-QP bytes and PSNR behind this table are kept with the C16 evidence.

## Tests

- CTest on the RTX 4070 passes, including the I/P round trips on the qcif and 1080p
  bundles. `nvcr_measurement_semantics` was run separately, with a Python that has
  NumPy: 26 tests pass.
- `nvcr_format_contract_tests` fixes the bytes of a compact unit and covers
  truncation at every byte of a record, both file versions, extreme timestamps and
  malformed headers. `nvcr_dcvcrt_payloads` drives the DCVC-RT sessions with a stub
  backend, so the inheritance rules are checked without a GPU.

## Not checked

- A new stream on Jetson, ONNX Runtime or QNN targets.
- A bare compact unit handed to a 1.7.0 decoder. The full-unit reader, which 1.7.0
  uses, rejects one in `nvcr_format_contract_tests`.
