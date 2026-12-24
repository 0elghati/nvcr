# DCVC-RT against pinned upstream: rate, quality and speed (2026-12-23)

Why NVCR's native DCVC-RT needed more bits than upstream for the same quality,
and what each fix returns. Speed figures are diagnostic codec intervals, not the
`docs/performance.md` protocol.

## Setup

- RTX 4070, driver 580.178.04, TensorRT 10.9, CUDA 12.8, Release builds with
  warnings as errors, native DCVC-RT engines `rtx4070-ubuntu2404` 720p and 1080p.
- NVCR 1.7.0 (`18b7f1d`), one build per pull request, and one with all of them.
- Upstream `1feb52a5` with its CUDA extension, FP16, `--force_zero_thres 0.12` (its
  README's command) and without it.
- 96 frames, one I frame, reference reset every 64 frames, QPs 0/21/42/63.
  BasketballDrive, Jockey and Kimono at 1080p; FourPeople and Johnny at 720p.
- Quality: 8-bit YUV420P8 output, mean over frames of per-plane PSNR, weighted
  6:1:1. Upstream's output is rounded for every plane; its own file writer
  truncates chroma. BD-rate: PCHIP on log-rate over the common quality range,
  anchored on upstream with 0.12.

## Rate at equal quality

Complete-file bytes, BD-rate against upstream with 0.12:

| Build | BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Upstream without skipping | +0.48 % | +1.43 % | +0.84 % | +1.69 % | +3.47 % | +1.58 % |
| NVCR 1.7.0 | +8.82 % | +13.37 % | +8.06 % | +31.98 % | +53.17 % | +23.08 % |
| chroma rounding only | +6.17 % | +10.08 % | +5.87 % | +25.54 % | +42.80 % | +18.09 % |
| latent skipping only | +8.22 % | +12.02 % | +7.50 % | +30.56 % | +50.57 % | +21.78 % |
| compact framing only | +3.41 % | +5.26 % | +3.12 % | +9.63 % | +15.06 % | +7.29 % |
| NVCR with all fixes | +0.24 % | +0.75 % | +0.42 % | +2.64 % | +4.41 % | +1.69 % |

Entropy bytes alone:

| Build | BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Upstream without skipping | +0.49 % | +1.44 % | +0.84 % | +1.71 % | +3.55 % | +1.61 % |
| NVCR 1.7.0 | +3.18 % | +4.93 % | +2.92 % | +8.72 % | +13.51 % | +6.65 % |
| chroma rounding only | +0.68 % | +1.81 % | +0.82 % | +3.27 % | +5.78 % | +2.47 % |
| latent skipping only | +2.47 % | +3.47 % | +2.31 % | +7.12 % | +10.45 % | +5.17 % |
| compact framing only | +3.18 % | +4.93 % | +2.92 % | +8.72 % | +13.51 % | +6.65 % |
| NVCR with all fixes | +0.01 % | +0.40 % | +0.21 % | +1.70 % | +2.82 % | +1.03 % |

- **Framing** was the largest cause. 1.7.0 adds 92 bytes to every frame; upstream adds
  3 to 5. A predicted frame now adds 6 or 7.
- **Chroma truncation** in the output conversion cost quality, not bits: file sizes and
  luma are identical, and chroma PSNR rises by 0.4 to 1.2 dB at QP 63.
- **Latent skipping** is worth 1.5 points in NVCR and 1.6 in upstream.
- With all three, NVCR is 1.7 % from upstream on file bytes and 1.0 % on entropy bytes.
  The rest was not traced; TensorRT and PyTorch FP16 round differently.

Decoded pictures with compact framing are identical to 1.7.0's in all 20 cases.

## Speed

Codec interval from `--measurement-json`, median of 5 interleaved processes, 10
warm-up frames, idle GPU, ms per frame. The GOP 100 encode figures were measured
again on 2026-12-24 (3 runs): the first ones, 16.01, 14.44, 7.52 and 6.81 ms, came
from a clock that stopped before the GPU had finished the frame.

| Input | Build | Encode | Decode |
|---|---|---:|---:|
| BasketballDrive 1080p, all-intra, QP 32 | 1.7.0 | 61.40 | 55.62 |
| | I-frame output on the GPU | 47.44 | 40.23 |
| FourPeople 720p, all-intra, QP 32 | 1.7.0 | 26.33 | 23.72 |
| | I-frame output on the GPU | 20.06 | 17.13 |
| BasketballDrive 1080p, GOP 100, QP 21 | 1.7.0 | 22.31 | 21.28 |
| | all fixes | 22.26 | 19.78 |
| FourPeople 720p, GOP 100, QP 21 | 1.7.0 | 10.34 | 9.89 |
| | all fixes | 10.39 | 9.10 |

The Python reference encodes the 1080p, GOP 100, QP 21 case in 19.3 ms per frame once
its chroma upsampling runs on the GPU, and in 46 to 47 ms with upstream's CPU
upsampling in the timed interval. The encoded streams are identical. NVCR 1.7.0 has
no steady-state encode advantage there: it takes 16 % longer. The 2.1× of the retained
1.0.7 campaign comes from the CPU upsampling.

## Compatibility

24 QCIF frames, GOP 12:

- every new build decodes the 1.7.0 file; pictures are identical unless the build
  rounds chroma;
- 1.7.0 rejects files with skipped latents, compact units or `NVCS` version 2 before
  writing a frame;
- `nvcr.fx.v1` files with skipping enabled in the build are byte-identical to 1.7.0's;
  with compact framing they shrink from 6,000 to 4,056 bytes and decode to identical
  pictures;
- a file without its intra record, a truncated file and one with a flipped payload
  bit are rejected;
- MLVC (two models, 640x360) and DCVC-UF (1080p) round-trip in the new file version
  with pictures identical to 1.7.0's.

## Data and reproduction

[The JSON file next to this one](dcvcrt-upstream-gap-rtx4070-20261223.json) has the
commit of every build, the bytes and PSNR of all 140 rate points, and the median,
minimum and maximum of every timing. This prints the BD-rate tables from it (needs
SciPy; run at the repository root):

```python
import json, sys
sys.path.insert(0, "scripts")
from measurement_metrics import bd_rate

data = json.load(open("evidence/dcvcrt-upstream-gap-rtx4070-20261223.json"))
curves = {}
for build, sequence, qp, file_bytes, entropy_bytes, *_, psnr in data["rate"]:
    for kind, size in (("file", file_bytes), ("entropy", entropy_bytes)):
        curves.setdefault((kind, build, sequence), []).append((size, psnr))
sequences = list(dict.fromkeys(row[1] for row in data["rate"]))
for kind in ("file", "entropy"):
    for build in dict.fromkeys(row[0] for row in data["rate"]):
        gaps = [bd_rate(curves[kind, "upstream", s], curves[kind, build, s])["bd_rate_percent"]
                for s in sequences]
        print(kind, build, *(f"{gap:+.2f}" for gap in gaps), f"mean {sum(gaps) / len(gaps):+.2f}")
```

Each NVCR point is one encode and one decode with the native 720p or 1080p bundle:

```bash
nvcr encode -i INPUT.yuv -o OUT.nvcr -s WIDTHxHEIGHT -r 50 --frames 96 --gop-size 96 --qp QP --engine-dir BUNDLE
nvcr decode -i OUT.nvcr -o OUT.yuv --engine-dir BUNDLE
```

File and entropy bytes come from `measurement_metrics.nvcr_bytes`. Upstream points run
`DMCI` and `DMC` as `scripts/measure_python_reference.py` does, with
`update(0.12)` or `update(None)`, and round every output plane. Timings add
`--warmup-frames 10 --measurement-json FILE` and pass `--frames` to both commands.

## Not measured

- The matched campaign of `docs/performance.md`, process throughput, Jetson, and the
  laptop GPUs.
- Resolutions below 720p, except the QCIF compatibility runs. Framing matters more
  there: the retained 1.0.7 campaign is at +253 % on Akiyo QCIF.
- MS-SSIM, and sequences longer than 96 frames.
