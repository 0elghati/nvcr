# NVCR — Neural Video Codec Runtime

NVCR is a native C++ runtime for running neural video codecs as usable
applications. It gives a learned compression method the parts it needs in
practice: encode and decode sessions, GPU execution, compatible inference
engines, a versioned bitstream, a command-line tool, packages, and containers.
DCVC-RT streams decode on the provider and target that encoded them; streams
encoded with exact numerics (`--numerics nvcr.intconv.v1`) decode bit-identically
on every provider that implements the profile. See
[cross-target decode](docs/cross-target-decode.md) and the
[capability matrix](docs/compatibility.md#dcvc-rt-capability-matrix).

[DCVC-RT](https://github.com/microsoft/DCVC) is NVCR's first codec integration.
[MLVC](https://github.com/microsoft/MLVC) is an experimental second codec that
runs Microsoft's published ONNX bundles through ONNX Runtime; see the
[MLVC integration](docs/mlvc-integration.md).
It provides the learned compression method and models. NVCR provides the
runtime around it, so the same architecture can later host other codecs and
execution providers.

## What NVCR provides

- A C++ runtime that manages stateful video encoding and decoding.
- Separate codec and execution-provider boundaries, so codec logic is not tied
  to one GPU backend.
- Automatic selection of the compatible model and TensorRT engine for the
  current GPU and installed runtime.
- `NVAU`, NVCR's versioned access-unit format for carrying compressed video.
- Native packages, Docker images, a CLI, and tested Linux and Jetson workflows.

## Run NVCR on Linux

The default path is a native Linux installation on Ubuntu 24.04 x86_64 with an
NVIDIA GPU supported by the public engine catalog, CUDA 12.8, and TensorRT 10.9.
You will also need Python 3, `curl`, `tar`, `sha256sum`, and network access.

Resolve the current stable release once and install the QCIF engine for the
detected GPU:

```bash
export NVCR_RELEASE="$(
  curl -fsSL https://api.github.com/repos/0elghati/nvcr/releases/latest |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])'
)"

curl -fsSLo /tmp/nvcr-install.sh \
  "https://raw.githubusercontent.com/0elghati/nvcr/${NVCR_RELEASE}/scripts/install.sh"
bash /tmp/nvcr-install.sh --tag "$NVCR_RELEASE" --profile qcif
export PATH="$HOME/.local/nvcr/bin:$PATH"
```

Create a four-frame QCIF input and run the complete encode/decode path:

```bash
export NVCR_WORK_DIR="$PWD/nvcr-example"
mkdir -p "$NVCR_WORK_DIR"

python3 - "$NVCR_WORK_DIR/input.yuv" <<'PY'
from pathlib import Path
import sys

width, height, frames = 176, 144, 4
frame = bytes([16]) * (width * height) + bytes([128]) * (width * height // 2)
Path(sys.argv[1]).write_bytes(frame * frames)
PY

test "$(stat -c %s "$NVCR_WORK_DIR/input.yuv")" -eq 152064
nvcr codec list
nvcr provider list
nvcr encode \
  -i "$NVCR_WORK_DIR/input.yuv" \
  -o "$NVCR_WORK_DIR/output.nvcr" \
  -s 176x144 -r 30 --frames 4 --gop-size 2 --qp 32
nvcr decode \
  -i "$NVCR_WORK_DIR/output.nvcr" \
  -o "$NVCR_WORK_DIR/reconstructed.yuv" \
  --quality-metrics "$NVCR_WORK_DIR/input.yuv"

test -s "$NVCR_WORK_DIR/output.nvcr"
test "$(stat -c %s "$NVCR_WORK_DIR/reconstructed.yuv")" -eq 152064
```

The run lists `dcvc-rt` and `tensorrt`, encodes and decodes four frames, and
writes a 152064-byte reconstruction. NVCR is a lossy codec, so the
reconstruction is not expected to be byte-identical to the input.

## Results

The matched evaluation compares NVCR/TensorRT FP16 with Python/PyTorch FP16
on RTX 4070 and Jetson Orin. Each platform covers 6 resolutions, QPs
0/21/42/63 and GOPs 1/30/100, with 10 independent process executions per
condition. Each job processes 100 measured frames after 10 warm-up frames.

Process throughput includes startup, initialization, warm-up, file I/O, codec
execution and termination. The following ranges describe pooled NVCR/Python
throughput ratios across resolutions.

| Platform | Encode | Decode |
|---|---:|---:|
| [RTX 4070](https://github.com/0elghati/nvcr/blob/c2480e8fdbf6b06be481c33d27d09c4c55e95f24/results/rtx4070/measurement/summary.md) | 1.96–3.05× | 1.37–3.01× |
| [Jetson Orin](https://github.com/0elghati/nvcr/blob/c2480e8fdbf6b06be481c33d27d09c4c55e95f24/results/jetson-orin/measurement/summary.md) | 1.51–3.50× | 1.27–3.21× |

NVCR has higher mean process throughput in every evaluated condition on both
platforms. These finite-job measurements compare complete implementations and
do not isolate the contribution of runtime architecture.

Much of that advantage is startup: at 1080p a job spends about 1.3 s outside
the codec in NVCR and 3.4 to 3.8 s in Python. Without it, the same RTX 4070
records (GOP 100, NVCR 1.0.7) give these decode ratios:

| | QCIF | CIF | 360p | 540p | 720p | 1080p |
|---|---:|---:|---:|---:|---:|---:|
| NVCR/Python decode, codec interval | 3.06× | 1.73× | 1.39× | 1.26× | 0.97× | 1.04× |

The matching encode ratios are not quoted, because that campaign timed a slow
CPU chroma conversion in the Python reference; see the
[measurement contract](docs/experiments/measurement-contract.md#reference-source).

Separate [RTX 3050](results/rtx3050/measurement/summary.md) and
[RTX 5060](results/rtx5060/measurement/summary.md) runs demonstrate laptop deployment
from QCIF to 1080p. Both campaigns retain ten-repetition process and codec
measurements at QPs 0/21/42/63 and GOPs 1/30/100.
These deployment records are separate from the matched Python comparison.

The [result inventory](results/README.md) links the matched records and
historical reports.

| Environment | Procedure |
|---|---|
| Linux x86_64 with Docker | [Docker encode/decode procedure](docs/first-run.md#linux-x86_64-with-an-nvidia-gpu-and-docker) |
| Windows 11 with Docker Desktop and WSL 2 | [Windows container procedure](docs/first-run.md#windows-11-with-docker-desktop-and-an-nvidia-gpu) |
| Jetson Orin | [Native Jetson procedure](docs/first-run.md#jetson-orin-native-installation) |
| Linux without a supported NVIDIA GPU | [CPU contract validation](docs/first-run.md#cpu-only-contract-validation) |
| Build or modify NVCR | [Build and contribution guide](CONTRIBUTING.md) |

See [Installation](docs/installation.md) for package and container details,
[Docker on Linux](docs/docker-x86_64.md) for host setup, and
[Troubleshooting](docs/troubleshooting.md) if GPU or engine detection fails.

## Architecture

```mermaid
flowchart LR
    App[Application or nvcr CLI] --> Runtime[NVCR runtime]
    Runtime --> Codec[Codec integration]
    Codec --> Provider[Execution provider]
    Provider --> Hardware[NVIDIA hardware]
    Catalog[Engine catalog] --> Resolver[Artifact resolver]
    Resolver --> Provider
    Runtime --> NVAU[NVAU access units]
    DCVCRT[DCVC-RT<br/>current codec] -.-> Codec
    TensorRT[TensorRT<br/>current provider] -.-> Provider
```

DCVC-RT is the first codec integration; TensorRT is the current execution
provider. NVCR keeps these boundaries separate so later codecs and providers
can use the same runtime. See [Architecture](docs/architecture.md) for the
data flow and extension points.

## Current scope

NVCR currently supports DCVC-RT with TensorRT FP16 on NVIDIA Linux: native
x86_64 packages and containers, native AArch64 packages for Jetson Orin, and
Windows-hosted execution through Docker Desktop/WSL 2. CPU builds cover runtime
and format contracts, but do not run neural inference.

NVCR follows semantic versioning: patch and minor releases preserve public API
compatibility, while breaking changes require a major release. Applications
should be rebuilt when upgrading; cross-release ABI compatibility is not
guaranteed.

Native Windows and macOS execution, CPU neural inference, INT8 release support,
and additional codec/provider integrations are outside the current release.
An experimental [FFmpeg encoder and decoder](docs/ffmpeg.md) with Matroska files
can be built from source.

## Documentation

- [First run](docs/first-run.md)
- [Documentation map](docs/README.md)
- [Installation](docs/installation.md)
- [Command line](docs/cli.md)
- [C++ API](docs/reference.md)
- [Performance and benchmarking](docs/performance.md)
- [Results](results/README.md)

## Citation and evidence

See [CITATION.cff](CITATION.cff) for the software citation metadata.
The supporting measurement and validation dataset is available at
[doi:10.5281/zenodo.23373151](https://doi.org/10.5281/zenodo.23373151).

## Acknowledgements

NVCR's first codec integration is with the DCVC-RT, introduced by Zhaoyang Jia,
Bin Li, Jiahao Li, Wenxuan Xie, Linfeng Qi, Houqiang Li, and Yan Lu in
[*Towards Practical Real-Time Neural Video Compression*](https://openaccess.thecvf.com/content/CVPR2025/html/Jia_Towards_Practical_Real-Time_Neural_Video_Compression_CVPR_2025_paper.html),
and on the reference implementation and model lineage released through the
[Microsoft/DCVC repository](https://github.com/microsoft/DCVC).

CUDA and TensorRT are external NVIDIA components. The native rANS subset retains
its upstream DCVC and incorporated-source attributions. Source, license, and
redistribution boundaries are recorded in [Third-party notices](THIRD_PARTY_NOTICES.md),
[Model and checkpoint terms](MODEL_LICENSES.md), and the
[Asset distribution policy](ASSET_DISTRIBUTION_POLICY.md).

## License and citation

NVCR source is distributed under the [MIT License](LICENSE). Generic packages
exclude checkpoints, exported model assets, TensorRT plans, and datasets.

Use [CITATION.cff](CITATION.cff) to cite NVCR. For assistance or vulnerability
reporting, see [Support](SUPPORT.md) and [Security](SECURITY.md).
