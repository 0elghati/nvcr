# First run from a package, online and offline (2026-12-24)

Issue #281. `scripts/first_run_acceptance.py` on the RTX 4070 workstation, driver
580.178.04, with the package built by `scripts/package_release.sh` from
`1261f38b46929a89b10b6ab3710808e8535ab00d` (portable CUDA set, version 1.9.3).
Result file: [first-run-acceptance-rtx4070-20261224.json](first-run-acceptance-rtx4070-20261224.json).

## What ran

| Phase | Result |
|---|---|
| README quick start, as written, in a clean Ubuntu 24.04 container | Pass; only the eight expected downloads, no files outside the installation |
| Installing again over a damaged engine | Engine repaired |
| Network cut (only `lo` left), then nine diagnostics, two encodes and two decodes under strace | Pass; no network call, foreign path, export, build or compiled kernel in 3,555 traced calls |
| Offline output against the quick start's | Stream and pictures byte-identical |
| Test picture with detail | PSNR-YUV 36.6 dB |
| 16 cases that must be refused | All refused with a message that names the cause, and without partial output |
| The same with the README section "Exact streams" (`nvcr.fx.v1`) | Pass; the exact stream and its pictures are byte-identical offline |

The checks took 15 s and 24 s. 55 of 56 tests in the suite pass;
`nvcr_measurement_semantics` needs SciPy, which this machine does not have.

## Broken packages fail

Each was made from the good package with a new checksum:

| Change | The check says |
|---|---|
| `nvcr_device.py` removed | Quick start stops: `No module named 'nvcr_device'` |
| A library that needs one that is not there | `package defect: missing library: libprovider_extra.so.1` |
| `nvcr` calls `api.github.com` first | `undeclared download` |
| `nvcr` connects to an address first | `network: connect(... 1.1.1.1 ...)` |
| `nvcr` looks into a developer's folder first | `path outside the installation` |

## How far this goes

- The container cannot reach the internet. A second container answers for GitHub
  with the package under test, the checkout's installer, the live engine catalog and
  the published engine archive, checked against the catalog's digest.
- CUDA 12.8 and TensorRT 10.9 are the host's files, mounted read-only. The README's
  `apt-get` line was resolved against NVIDIA's repository, and its CUDA package was
  installed; the 2 GB TensorRT package was not downloaded.
- "GPU not supported" is a catalog without this GPU, and an engine whose manifest
  names another GPU. No second GPU was used.
- The README's DCVC-UF commands ran at 1080p, native and exact, with an engine of
  16 November from this machine. The published 840 MB archive was not downloaded.
- Not covered: Jetson, Docker images, Windows, other GPUs, and sizes above QCIF for
  DCVC-RT.
