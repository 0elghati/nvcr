# NVCR from a package with only the NVIDIA driver (2026-12-24)

A clean Ubuntu 24.04 container with the NVIDIA driver, and no CUDA and no TensorRT, installs
the `linux-x86_64-cuda` package and the model files of DCVC-RT and DCVC-UF, and encodes and
decodes with both. The container got local copies of the files, which were not published yet.

The model files were published later that day, unchanged, as
[`engine-assets-cuda`](https://github.com/0elghati/nvcr/releases/tag/engine-assets-cuda). The same
check passes with them, run from `main` at `7e2cfec` with the package below. The package itself is
not in a release yet.

## Setup

RTX 4070, driver 580.178.04, commit `efcc677e9205669fec9b38d65db80388f2b2ce4a`, version 1.9.3,
CUDA 12.8 to build. Result file: [cuda-package-rtx4070-20261224.json](cuda-package-rtx4070-20261224.json).

| File | Size | SHA-256 |
|---|---:|---|
| `nvcr-v1.9.3-linux-x86_64-cuda.tar.gz` | 9.9 MB | `15b930542adce52b5279ab1f918cdbd0da7aad0bd165c258686d431ca8d80b09` |
| `nvcr-cuda-dcvcrt-cvpr2025-e9462374f6ca.tar.gz` | 261 MB | `7927323ba321b64367b32b549e6385d9cf515332289487ee55ccad40abe9394a` |
| `nvcr-cuda-dcvcuf-cvpr2026-hts-0ff6477ece67.tar.gz` | 313 MB | `22c68dede239a0e6ec15c221e3e3c88aceca17d1921f545bf4eeded5cbd52c36` |

## What ran

`scripts/first_run_acceptance.py --model-release` in 38 s:

| Phase | Result |
|---|---|
| README section "Run NVCR with only the NVIDIA driver", as written | Pass; only the 11 expected requests, no files outside the installation |
| Installing DCVC-UF again over a damaged file | Repaired |
| Network cut, then nine diagnostics, six encodes and six decodes under strace | Pass; no network call, foreign path, export or build in 6,195 traced calls |
| Both codecs at 640x360, 176x144 and 642x358 | Exact streams (`nvcr.fx.v1`), PSNR-YUV 33.8 dB or more; 640x360 is byte-identical to the online run |
| 12 cases that must be refused | All refused with a message that names the cause, and without partial output |

The package for CUDA and TensorRT, built from the same commit, passes its own check with the
README sections "Run NVCR on Linux" and "Exact streams". Both builds pass their suites of 57
tests, except `nvcr_measurement_semantics`, which needs NumPy and passes where that is installed.

## Found on the way

- **Paths in the model files.** The kernels in both FP16 packs named the developer's folder that
  they were compiled in, and the driver looked there. The exporter now leaves debug information
  out. The packs were exported again: all 23 kernels are otherwise the same text, all weights are
  equal, and 20 pictures at 1280x720 give the same streams and pictures with both codecs.
- **The first run compiles.** The kernels in the packs are for every GPU, so the driver compiles
  them once per codec and keeps them in `~/.nv`. Encoding one 720p picture took 2.1 s instead of
  1.0 s with DCVC-RT and 1.9 s instead of 0.7 s with DCVC-UF (medians of 3). It works offline. The
  package's own kernels come compiled for SM 8.0, 8.6, 8.7, 8.9, 9.0 and 12.0.

## How far this goes

- Only the RTX 4070 ran. Other GPUs from Ampere on, and Jetson, are untested.
- The container cannot reach the internet; a second one answers for GitHub, as in the
  [check of the TensorRT package](first-run-acceptance-rtx4070-20261224.md).
- An installer that is already released cannot install these files, and does not see them.
