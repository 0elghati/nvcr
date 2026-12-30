# Installation

Choose the path that matches your machine. The native Linux route in the
[README](../README.md#run-nvcr-on-linux) is the default. Other paths use the
latest stable release for the selected platform and record its version,
checksum, or image digest so the installation can be identified later.

| Host | Recommended path | What you need |
|---|---|---|
| Linux x86_64 with an NVIDIA GPU | [Native package and Linux run](../README.md#run-nvcr-on-linux) | Host CUDA/TensorRT runtime and a compatible engine. |
| Linux x86_64 with an NVIDIA GPU, without CUDA and TensorRT | [Package for the driver alone](../README.md#run-nvcr-with-only-the-nvidia-driver) | NVIDIA driver and a GPU from Ampere on; exact streams only. Experimental. |
| Linux x86_64 with an isolated userspace | [Docker image](docker-x86_64.md) | Linux/amd64 container and a compatible engine. |
| Windows 11 with an NVIDIA GPU | [Docker Desktop/WSL 2](docker-windows.md) | Linux container execution; no native Windows binary. |
| Jetson Orin | [Native AArch64 package](docker-jetson.md) | JetPack/L4T package and matching Jetson engine. |
| Jetson Orin, without CUDA and TensorRT | [Package for the driver alone](docker-jetson.md#without-cuda-and-tensorrt) | JetPack 6; exact streams only. Experimental. |
| CPU-only Linux | [Source build](first-run.md#cpu-only-contract-validation) | Runtime tests only; no neural inference. |
| Contributor workstation | [Contributing](../CONTRIBUTING.md) | Current source revision. |

Use [Compatibility](compatibility.md) when you need to check whether a GPU and
runtime can use a published engine.

## Native Linux package

The native installer supports the Ubuntu 24.04 x86_64 package baseline and
Jetson AArch64 on L4T 36. It requires `curl`, `tar`, `sha256sum`, Python 3,
and network access. The host must already provide the NVIDIA driver and
CUDA/TensorRT runtime expected by the selected package; the
[README](../README.md#what-you-need) has the two packages for Ubuntu 24.04.

Resolve GitHub's latest stable release, fetch the installer from that exact
tag, and pass the same tag to the installer:

```bash
export NVCR_RELEASE="$(
  curl -fsSL https://api.github.com/repos/0elghati/nvcr/releases/latest |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])'
)"
printf 'NVCR release: %s\n' "$NVCR_RELEASE"

curl -fsSLo /tmp/nvcr-install.sh \
  "https://raw.githubusercontent.com/0elghati/nvcr/${NVCR_RELEASE}/scripts/install.sh"
bash /tmp/nvcr-install.sh \
  --tag "$NVCR_RELEASE" --profile qcif
```

The installer:

1. selects the package family from `uname -m`;
2. locates the matching archive and checksum in the resolved release;
3. verifies the archive with `sha256sum`;
4. installs the application under the selected prefix; and
5. asks the rolling public catalog for the best compatible QCIF engine.

The release assets follow these patterns:

```text
nvcr-<tag>-linux-x86_64-nvidia.tar.gz
nvcr-<tag>-linux-x86_64-cuda.tar.gz
nvcr-<tag>-linux-aarch64-jetson-l4t36.tar.gz
nvcr-<tag>-linux-aarch64-cuda.tar.gz
```

Each archive has a sibling `.sha256` asset. Generic packages contain no
checkpoints, model exports, TensorRT plans, or datasets.

### Package without CUDA and TensorRT

`install.sh --provider cuda` installs the `linux-x86_64-cuda` package, on a Jetson
`linux-aarch64-cuda`, and DCVC-RT's
[model files](spec/cuda-bundle.md), which serve every picture size. Add
`--backend dcvcuf` for DCVC-UF's instead, or run `nvcr-artifacts install --backend dcvcuf`
later to have both. This package:

- needs the NVIDIA driver and a GPU of compute capability 8.0 or newer, nothing else of NVIDIA's;
- codes [exact streams](cross-target-decode.md) (`nvcr.fx.v1`), and native ones with `--numerics native`, for DCVC-UF
  with [another set of model files](cli.md#without-tensorrt);
- has [FFmpeg with NVCR in it](ffmpeg.md), as `nvcr-ffmpeg` and `nvcr-ffprobe`, on x86_64 only;
- has NVCR as a shared library with a pkg-config file, for C programs and an FFmpeg of your own;
- takes about a second longer the first time a codec runs, because the driver then compiles the
  model files' kernels for the GPU and keeps them in `~/.nv`;
- is tested on an RTX 4070 and on a Jetson Orin Nano Super with JetPack 6.2.1.

Both packages install to the same prefix, so one replaces the other. The engine collection
can hold the files of both.

### Installed locations

```bash
export PATH="$HOME/.local/nvcr/bin:$PATH"
export NVCR_ENGINE_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/nvcr/engines"
```

| Content | Default |
|---|---|
| Binary prefix | `$HOME/.local/nvcr` |
| Commands | `$HOME/.local/nvcr/bin` |
| Engine collection | `${XDG_DATA_HOME:-$HOME/.local/share}/nvcr/engines` |
| Active profile | `$NVCR_ENGINE_ROOT/profiles/dcvcrt/<profile>` |
| Immutable bundle | `$NVCR_ENGINE_ROOT/bundles/dcvcrt/<target>/<profile>/<sha256>` |

Confirm the installed software identity with:

```bash
nvcr --version
nvcr-artifacts --version
```

Retain `NVCR_RELEASE` and the installed `PACKAGE-MANIFEST.sha256` when exact
installation provenance matters.

Override installation paths only when required:

```bash
bash /tmp/nvcr-install.sh \
  --tag "$NVCR_RELEASE" \
  --profile qcif \
  --prefix "$HOME/opt/nvcr" \
  --engine-root "$HOME/.local/share/nvcr/engines"
```

Use `--no-engines` to install only the application. Install the engine later
with:

```bash
nvcr-artifacts install --profile qcif
```

Omitting `--profile` installs every compatible published profile. The
first-run procedure selects only QCIF.

Installing a profile again checks the installed bundle and replaces it when a file
is damaged or missing. After installation NVCR needs no network.

## Engine selection and public access

The `engine-assets` GitHub release and its
`nvcr-engine-catalog.json` are public, and so are `engine-assets-dcvcrt-fx` (DCVC-RT
with `nvcr.fx.v1`), `engine-assets-dcvcuf` and `engine-assets-mlvc`. The current client uses anonymous
access and does not consume `GH_TOKEN` or `GITHUB_TOKEN`.

For each requested profile, the client validates catalog identity, detects the
GPU and runtime, and ranks compatible assets in this order:

1. exact device;
2. same compute capability; and
3. Ampere-plus, when a compatible broad desktop bundle is published.

A same-compute bundle must match the detected SM value. An SM 8.9 bundle does
not apply to SM 12.0, and the reverse is also invalid. Jetson accepts
exact-target bundles only. The client verifies archive size, SHA-256, safe
extraction, the bundle manifest, and required files before updating the active
profile link.

If no compatible published bundle exists, follow
[Model and engine preparation](dcvcrt-artifacts.md). Catalog installation does
not build engines or substitute another target's plan.

## Docker

Linux and Windows container users should start with:

- [Docker overview](docker.md)
- [Linux x86_64](docker-x86_64.md)
- [Windows and WSL 2](docker-windows.md)

Container examples use an architecture-qualified rolling alias for
installation, resolve it to an immutable OCI digest, and use that digest for
the actual run. This gives ordinary users the latest delivery while preserving
the exact runtime identity used in a session.

Jetson users should prefer the native package. The rolling Jetson container can
trail the latest GitHub native release; inspect its OCI version and revision
before choosing it.

## Source builds

Use [Building from source](building-from-source.md) for a tagged or development
build. A source result must record `git describe --tags --always --dirty`;
the CMake project version alone does not prove that a checkout is an immutable
release.
