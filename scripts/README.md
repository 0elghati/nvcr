# Scripts

The runtime does not depend on Python. These scripts prepare artifacts, package releases, and run the checks that are too target-specific for the C++ library.

## Main commands

| Script | Use |
|---|---|
| `nvcr_artifacts.py` | Install, prepare, build, inspect, and validate model/engine bundles |
| `install.sh` | Install a Linux binary; all compatible profiles by default, or selected `--profile` values |
| `install_from_source.sh` | Build and test a local source checkout |
| `detect_platform.sh` | Inspect CUDA, TensorRT, GPU, and target properties |
| `backends/cuda_bundle.py` | Make a codec's directory for the `cuda` provider ([format](../docs/spec/cuda-bundle.md)) |
| `cuda_catalog.py` | Write the catalog of the `cuda` provider's model archives |
| `package_release.sh` | Create an engine-free binary package |
| `first_run_acceptance.py` | Install a package in a clean container, run the README quick start, and use it again offline |
| `package_engine_bundle.sh` | Package one validated target-local engine bundle, or a codec's directory for the `cuda` provider |
| `release_engine_assets.sh` | Stage and publish rolling engine assets |
| `ci/check_jetson_cross_toolchain.sh` | Validate the x86-hosted Jetson cross-build environment |
| `generate_sample_yuv.py` | Generate deterministic planar YUV420P8 functional-validation input |
| `benchmark_softwarex_matrix.py` | Validate and run the controlled evaluation matrix; write a complete evidence package |
| `check_rate_quality.py` | Fail when a matched campaign shows NVCR spending more bits than the reference at equal quality |
| `measurement_laptop.ps1` | Use the controlled measurement runner on Docker/WSL laptops; `Check` proves both timers with a short run, `Run` selects only the throughput pass |
| `benchmark_resolution_matrix.sh` | Run the lower-level diagnostic resolution matrix |
| `benchmark_docker.sh` | Pull an NVCR runtime image and run the same diagnostic matrix with `docker run` |
| `consolidate_portability_results.py` | Validate and consolidate the ten-repetition NVCR-only Docker portability dataset |
| `profile_energy.py` | Capture optional Jetson energy measurements |
| `measure_energy.py` | Measure the energy of any command on a PC: GPU board and CPU package |
| `compare_energy.py` | Compare the energy of NVCR builds after checking that their output is equal, or list the time of every stage |

## Prepare and validate

```bash
./scripts/nvcr_artifacts.py prepare \
  --model-profile configs/models/dcvcrt-cvpr2025.json \
  --profile 720p \
  --target-profile configs/targets/rtx4070-ubuntu2404.json \
  --dcvcrt-root /path/to/DCVC-RT \
  --models build/models/dcvcrt \
  --engines build/engines/dcvcrt \
  --python /path/to/python

./scripts/nvcr_artifacts.py validate build/models/dcvcrt --json
./scripts/nvcr_artifacts.py validate build/engines/dcvcrt-720p --json
```

The backend helpers under `scripts/backends/dcvcrt/` are implementation details. The front end above is the supported workflow.

## Package

Binary packages do not contain checkpoints, exported model assets, or TensorRT plans:

```bash
./scripts/package_release.sh \
  --version "$(cat version.txt)" \
  --platform linux-x86_64-nvidia \
  --install-prefix /path/to/install \
  --output-dir dist
```

Target-local engine bundles are published separately through the rolling `engine-assets` catalog after validation.

Release automation builds the Jetson archive natively on an AArch64 Jetson
host. An x86-hosted cross-build remains available for compile
validation when an extracted JetPack/L4T root filesystem and CUDA cross toolkit
are supplied to `cmake/toolchains/jetson-aarch64.cmake`:

```bash
export NVCR_JETSON_SYSROOT=/opt/nvcr/sysroots/l4t-36.4
export NVCR_JETSON_CROSS_PREFIX=/usr/bin/aarch64-linux-gnu-
export NVCR_CUDA_CROSS_ROOT=/usr/local/cuda
./scripts/ci/check_jetson_cross_toolchain.sh
cmake -S . -B build-jetson-cross \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/jetson-aarch64.cmake \
  -DCMAKE_BUILD_TYPE=Release -DNVCR_ENABLE_TENSORRT=ON \
  -DNVCR_BUILD_TESTS=OFF
```

Cross compilation produces the package, but native Jetson execution remains a
release validation gate. TensorRT engine plans are still built and validated on
their target GPU.

## Evaluate

Use the schema-producing driver for controlled evaluation:

```bash
python3 scripts/benchmark_softwarex_matrix.py --help
```

It validates target and artifact identities, drives the Release build and
registered CPU/GPU gates, records metrics, and writes the documented evidence
layout. Start with
[the input example](../docs/experiments/inputs.example.json) and
[runbook](../docs/experiments/runbook.md).

The default path keeps optional instrumentation out of performance
repetitions. Add `--profile` for a complete evidence package; it collects latency,
PSNR, and memory in separate repetitions while preserving clean FPS and wall
time. A run without the flag is intentionally performance-only and `partial`.

For RAM-profiled diagnostic collection, use the lower-level resolution pipeline:

```bash
scripts/benchmark_resolution_matrix.sh \
  --resolutions "qcif 720p" \
  --frames 300 \
  --gops "1 299" \
  --repetitions 3 \
  --warmup-frames 10 \
  --profile-memory \
  --memory-sample-ms 100 \
  --engine-root build/engines-rtx4070-exact-20260805 \
  --results-dir evidence/performance/rtx4070-qcif-720p \
  --output-dir /tmp/nvcr-performance-streams \
  --hardware rtx4070
```

For the equivalent Docker runtime, first resolve the current platform image as
described in [Installation](../docs/installation.md), then use the direct
launcher. It records the image identity and adds full process wall-time
throughput to the same diagnostic rows:

```bash
scripts/benchmark_docker.sh \
  --image "$NVCR_IMAGE_REF" \
  --input-dir /data/nvcr/yuv \
  --engine-volume nvcr-engines \
  --results-dir evidence/performance/rtx4070-docker \
  --hardware rtx4070-docker \
  -- \
  --resolutions "qcif 720p" \
  --frames 300 \
  --gops "1 299" \
  --repetitions 3 \
  --warmup-frames 10
```

The named engine volume must contain bundles installed for the same GPU,
CUDA, and TensorRT runtime. Add `--install-profiles "qcif 720p"` to install
those profiles before the measured run. Compare native and Docker results by
`process_throughput_fps`; codec throughput remains useful for diagnosing
runtime-only changes. The launcher defaults to container user `0:0` for
NVIDIA device compatibility; use `--user UID:GID` only when non-root access is
known to work on the target.

With the standard sibling layout, `--engine-root` resolves each selected label
to `dcvcrt-<resolution>` under that directory. The existing per-resolution
input and engine options (`--qcif-input`, `--720p-input`, `--qcif-engine-dir`,
and so on) remain available for exceptions. The pipeline writes
`results.jsonl`, `results.csv`, and
`summary.md` under `--results-dir`; the CSV and JSONL contain both every
measured repetition and an `average` row. Each row includes `payload_bytes`,
the serialized `NVAU` access-unit bytes, and `payload_bpp`, calculated as
those bytes times eight divided by
`width * height * frames`. This boundary includes the NVAU header but excludes
outer `PacketIO` and `NVCS` file framing.
With `--profile-memory`, rows also include profiled process RAM
(`peak_memory_mb`). On Jetson, `tegrastats` adds whole-system RAM pressure
(`peak_system_memory_mb`) and the minimum largest free block
(`min_largest_free_block_mb`) when available; `peak_gpu_memory_mb` is populated
only on targets that expose per-process GPU memory through `nvidia-smi`.
Compact result directories may be retained as diagnostic evidence, while
encoded streams remain under `/tmp`.

Use `--resolutions "360p"` or any other supported label to collect one
resolution. Use `--hardware` to keep labels stable across machines; otherwise
the pipeline records the first `nvidia-smi` GPU name, falling back to the host
name. These diagnostic rows are intentionally separate from the strict evaluation
driver and can be aggregated after all hardware runs exist.

`benchmark_resolution_matrix.sh` emits the diagnostic schema
`nvcr.benchmark.resolution-matrix.v1`; it is designed for this collection stage
and does not by itself establish a controlled performance result.

For target-specific details, read [First run](../docs/first-run.md),
[Model and engine preparation](../docs/dcvcrt-artifacts.md),
[Performance](../docs/performance.md), and
[Release policy](../docs/releasing.md).

## Common implementation measurements

`measurement_campaign.py` provides environment capture, preflight/dry-run,
bounded smoke, compatible resume, the configured campaign, and statistical/RD
outputs. `measure_python_reference.py` is the explicitly identified new pinned
reference wrapper. `measurement_metrics.py` evaluates decoded output and
reconciles actual serialized bytes. See the
[contract](../docs/experiments/measurement-contract.md) and
[commands](../docs/experiments/measurement-runbook.md). The full launch requires
passing compatible smoke evidence; imported CUDA extensions alone are not a
validated reference execution.
