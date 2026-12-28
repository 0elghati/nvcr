# Building from source

Use a source build when developing NVCR, validating the CPU contracts, or
targeting a Linux/NVIDIA machine that needs a local build. Installing a
packaged build is simpler for ordinary use; see [Installation](installation.md).

## Obtain the source

Clone the current source and record the exact commit used for the build:

```bash
git clone https://github.com/0elghati/nvcr.git
cd nvcr
git rev-parse HEAD
```

Record the commit, build options, and target identity when reporting a result.

## Common prerequisites

- Linux.
- CMake 3.24 or newer.
- A C++20 compiler.
- Git and a standard build tool such as Ninja or Make.
- Python 3 for artifact/install validation tests.

The repository vendors its native rANS dependency. `spdlog`, GoogleTest, and
other lightweight conveniences are optional. With
`NVCR_FETCH_DEPENDENCIES=OFF`, missing GoogleTest causes a dependency-free
basic test to be built instead. Set `NVCR_FETCH_DEPENDENCIES=ON` only when
network downloads during configure are acceptable.

## CPU contract build

This configuration validates the portable source and toolchain contracts:

```bash
cmake -S . -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DNVCR_ENABLE_TENSORRT=OFF \
  -DNVCR_FETCH_DEPENDENCIES=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Expected result: configure prints
`NVCR CLI skipped because NVCR_ENABLE_TENSORRT=OFF`, the library and tests
build, and CTest passes.

This validates public values, format/parser bounds, entropy, artifact
resolution, registry behavior, and test codec/provider contracts. It does not
build the `nvcr` CLI and does not provide CPU DCVC-RT inference.
`nvcr-artifacts` remains available as the source script
`scripts/nvcr_artifacts.py`.

Install the CPU library and CMake package for a local consumer:

```bash
cmake --install build-cpu --prefix "$PWD/install-cpu"
find "$PWD/install-cpu" -maxdepth 3 -type f | sort
```

Rebuild applications when upgrading NVCR; cross-release ABI compatibility is
not guaranteed. Public API compatibility follows the
[release policy](reference.md#stability-boundary).

## ONNX Runtime build (experimental, roadmap C8)

The ONNX Runtime providers run DCVC-RT through a provider-neutral host backend.
Extract an ONNX Runtime C/C++ release (validated with 1.26.0) and point CMake
at it:

```bash
cmake -S . -B build-ort \
  -DCMAKE_BUILD_TYPE=Release \
  -DNVCR_ENABLE_ONNXRUNTIME=ON \
  -DOnnxRuntime_ROOT=/opt/onnxruntime \
  -DNVCR_ONNXRUNTIME_MODEL_DIR="$PWD/build/models/dcvcrt"
cmake --build build-ort --parallel
ctest --test-dir build-ort --output-on-failure -R "host_ops|onnxruntime"
```

The model directory is the FP16 export written by
`scripts/backends/dcvcrt/export_i_onnx.py` and `export_p_onnx.py`: the
fourteen `*.onnx` stages plus `i_entropy.bin`, `i_quant.bin`, `p_entropy.bin`,
and `p_quant.bin`. Without it, only the session contract test is registered.

One provider is registered per execution provider in the linked runtime:
`onnxruntime-cpu`, `onnxruntime-cuda` (GPU packages), and `onnxruntime-qnn`
(Qualcomm packages; not yet validated on a device). Select one with
`--provider` and pass the model directory with `--engine-dir`:

```bash
build-ort/cli/nvcr encode --provider onnxruntime-cpu \
  --engine-dir build/models/dcvcrt -s 176x144 -i input.yuv -o output.nvcr
```

The CPU provider is a development and conformance path, not a production
inference target. Encode and decode with the same provider: a stream from one
provider decodes on another without an error but reconstructs the wrong frames.

## CUDA build without TensorRT (experimental)

The `cuda` provider runs DCVC-RT and DCVC-UF under the exact profiles on NVCR's own kernels.
Building it needs the CUDA toolkit (12.x, for `portable` 12.8); running it needs only an NVIDIA driver and a GPU
from Ampere (SM 8.0) on:

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DNVCR_ENABLE_CUDA=ON \
  -DNVCR_CUDA_ARCH_SET=portable
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

`portable` covers all desktop GPUs; without it, the build is for the GPU in this machine. On a Jetson
Orin leave it out: JetPack's CUDA 12.6 does not know the newest GPUs. Each
codec needs one directory of model files for all picture sizes and GPUs. Install it with
`nvcr-artifacts install --provider cuda`, or make it as the [format](spec/cuda-bundle.md)
says and name it:

```bash
build-cuda/cli/nvcr encode --engine-dir bundles/dcvcrt \
  -s 1920x1080 -i input.yuv -o output.nvcr
build-cuda/cli/nvcr encode --codec dcvc-uf --engine-dir bundles/dcvcuf \
  -s 1920x1080 -i input.yuv -o output.nvcr
```

`-DNVCR_CUDA_BUNDLE_DIRS="bundles/dcvcrt;bundles/dcvcuf"` (absolute paths) adds a
round-trip test at several sizes. Builds with TensorRT have the `cuda` provider too.

## Vulkan build for phones (experimental)

The `vulkan` provider decodes `dcvc-rt-edge` and `dcvc-uf-edge` on GPUs that CUDA does not run on. It cannot encode.
Building it needs `glslc` and the Vulkan headers, which the Android NDK has (tested with r26b):

```bash
cmake -S . -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release -DNVCR_ENABLE_VULKAN=ON
cmake --build build-android --parallel
```

On Linux `-DNVCR_ENABLE_VULKAN=ON` alone is enough, with `glslc` and the headers installed. Running it needs a driver for
Vulkan 1.1 with integer dot products (`VK_KHR_shader_integer_dot_product`) and 64-bit integers in shaders. A device that
lacks something is refused before the first picture, and the error names what is missing.

**Test a new device first.** The tests compare every kind of layer, then every network of the models, with the CPU
reference. Any difference is a failure:

```bash
adb push build-android/tests/nvcr_fx_vulkan_tests build-android/cli/nvcr bundles/dcvcuf-edge /data/local/tmp/nvcr/
adb shell 'cd /data/local/tmp/nvcr && ./nvcr_fx_vulkan_tests && ./nvcr_fx_vulkan_tests dcvcuf-edge/normative 176x144'
adb shell 'cd /data/local/tmp/nvcr && ./nvcr decode --engine-dir dcvcuf-edge -i input.nvcr -o output.yuv'
```

At its start the provider also tests itself. It has quick shaders that check their own sums and slower ones that need no
check: a result that fails the check is computed again with the slower ones, and after three failures the session stays with
those and prints a warning. `NVCR_VULKAN_QUICK=0` uses them from the start.

## TensorRT runtime build

Additional prerequisites are:

- an NVIDIA GPU and working driver;
- the CUDA compiler and development headers;
- TensorRT headers and libraries; and
- a target-compatible engine bundle for real codec tests.

For a local machine, the source installer detects Jetson versus a discrete GPU,
`nvcc`, TensorRT, and the current GPU architecture:

```bash
./scripts/install_from_source.sh \
  --build-dir build-release \
  --prefix "$PWD/install-release" \
  --build-type Release \
  --run-tests
```

Expected result: the detection report names the platform, CUDA compiler,
architecture, and TensorRT root; CMake builds the TensorRT backend and CLI;
CTest passes the tests registered for that configuration; and installation
ends with:

```text
NVCR installed to: .../install-release
```

Add the commands to the shell:

```bash
export PATH="$PWD/install-release/bin:$PATH"
export NVCR_ENGINE_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/nvcr/engines"
nvcr codec list
nvcr provider list
```

Building with TensorRT does not create a TensorRT plan and does not guarantee
that an existing plan is compatible. Install the strongest compatible catalog
bundle available for the detected target:

```bash
nvcr-artifacts install \
  --profile qcif \
  --backend dcvcrt \
  --device-id 0 \
  --engine-root "$NVCR_ENGINE_ROOT"
```

For each profile, installation ranks `exact`, then
`same_compute_capability`, then `ampere_plus`. Same-compute matching uses
both numeric compute-capability components: SM 8.9 does not match SM 8.6 or
SM 12.0. Jetson is exact-only. Every class still requires the TensorRT
`major.minor.patch` recorded in the engine manifest.

The public catalog is anonymous. A no-compatible-engine error must be resolved
by creating and validating an appropriate bundle, not by adding a GitHub token.
Local engine preparation is an advanced source-checkout workflow; see
[DCVC-RT model and TensorRT engine artifacts](dcvcrt-artifacts.md). When that
workflow receives `--target-profile`, the JSON must describe the machine
performing the TensorRT build.

### Register the real engine tests

TensorRT engine-contract and I/P round-trip tests are registered only when
CMake receives an engine directory containing `engine_manifest.json`.
Reconfigure the same build after installation:

```bash
cmake -S . -B build-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DNVCR_ENABLE_TENSORRT=ON \
  -DNVCR_TENSORRT_ENGINE_DIR="$NVCR_ENGINE_ROOT/profiles/dcvcrt/qcif"
cmake --build build-release --parallel
ctest --test-dir build-release -N
ctest --test-dir build-release \
  --output-on-failure \
  -R 'nvcr_tensorrt_(engine_contracts|ip_frame_roundtrip)_qcif'
```

Expected result: `ctest -N` lists both `qcif` TensorRT tests and the
filtered run passes on the target. If the tests are absent, inspect the CMake
configure output and the selected bundle path; a plain TensorRT build without
an engine does not register them.

To register additional profiles, pass a semicolon-separated list:

```bash
cmake -S . -B build-release \
  -DNVCR_ENABLE_TENSORRT=ON \
  -DNVCR_TENSORRT_ENGINE_DIR="$NVCR_ENGINE_ROOT/profiles/dcvcrt/qcif" \
  -DNVCR_TENSORRT_ENGINE_DIRS="$NVCR_ENGINE_ROOT/profiles/dcvcrt/cif;$NVCR_ENGINE_ROOT/profiles/dcvcrt/720p"
```

Only list bundles that exist on this machine.

## Recorded validation

CPU validation passed 15 CTest entries: 8 C++ suites and 7 Python-based suites.
C++ tests, including deterministic parser mutation tests, used AddressSanitizer
and UndefinedBehaviorSanitizer with leak detection disabled.

Desktop GPU validation passed 14 CTest entries: 1 CUDA-operator test,
6 engine-contract tests, 6 I/P-frame round-trip tests and 1 comparison with the
Python reference. The engine-contract and round-trip tests covered QCIF, CIF,
360p, 540p, 720p and 1080p.

These counts describe recorded executions. The tests registered in another
build depend on its configuration and supplied engines. Numerical line and
branch coverage was not collected; these records do not include a libFuzzer run.

## Manual TensorRT configuration

Use explicit CMake arguments when autodetection is wrong or a non-default SDK
is intentional:

```bash
cmake -S . -B build-release-explicit -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DNVCR_ENABLE_TENSORRT=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DTensorRT_ROOT=/opt/TensorRT
cmake --build build-release-explicit --parallel
```

Replace architecture `89` and `TensorRT_ROOT` with values for the actual
target. The `auto` architecture mode is appropriate for a local build.
`./scripts/install_from_source.sh --arch-set portable` builds a larger
multi-architecture host binary for packaging; it does not make TensorRT plans
portable.

TensorRT's same-compute-capability and Ampere-and-newer plan modes are separate
from `CMAKE_CUDA_ARCHITECTURES`. They are requested through the artifact
builder from a source checkout, validated against an exact baseline, and remain
bound to the exact TensorRT version in their manifests. Builder support does
not imply that an Ampere-and-newer catalog bundle is available.

## Troubleshooting

- CMake cannot find `nvcc`: pass
  `--cuda-compiler /absolute/path/to/nvcc` to the source installer or
  `-DCMAKE_CUDA_COMPILER=...` to CMake.
- CMake cannot find TensorRT: pass `--tensorrt-root /absolute/path` or
  `-DTensorRT_ROOT=...`, and confirm that both `NvInfer.h` and
  `libnvinfer` come from the intended installation.
- An engine fails deserialization or reports a runtime mismatch: require the
  manifest's exact TensorRT `major.minor.patch`. A same-compute-capability or
  Ampere-and-newer plan cannot resolve a TensorRT mismatch; install or rebuild
  with the active runtime.
- A reconfigure retains unwanted SDK paths: use a new, explicitly named build
  directory. Do not assume deleting a single cache value changes every
  detected dependency.

For contributor workflow and test layers, continue with
[Contributing](../CONTRIBUTING.md).
