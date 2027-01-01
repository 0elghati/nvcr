# NVCR — Neural Video Codec Runtime

NVCR is a native C++ runtime for running neural video codecs as usable
applications. It gives a learned compression method the parts it needs in
practice: encode and decode sessions, GPU execution, compatible inference
engines, a versioned bitstream, a command-line tool, packages, and containers.

| Codec | `--codec` | Status |
|---|---|---|
| [DCVC-RT](https://github.com/microsoft/DCVC) | `dcvc-rt` (default) | Supported, through TensorRT on NVIDIA GPUs |
| [DCVC-UF](https://github.com/microsoft/DCVC) (HT-S model) | `dcvc-uf` | Experimental, through TensorRT |
| [MLVC](https://github.com/microsoft/MLVC) | `mlvc` | Experimental; see the [MLVC integration](docs/mlvc-integration.md) |

The codecs provide the compression methods and models; NVCR provides the runtime
around them.

A stream normally decodes only on the GPU model and engine that made it. A
DCVC-RT or DCVC-UF stream encoded with `--numerics nvcr.fx.v1` uses exact integer
arithmetic wherever the decoder must agree with the encoder, so it decodes on
every provider that implements this profile. So far that is shown between
TensorRT on an RTX 4070 and ONNX Runtime on a CPU; see the
[capability matrix](docs/compatibility.md#dcvc-rt-capability-matrix) and
[cross-target decode](docs/cross-target-decode.md).

## What NVCR provides

- A C++ runtime that manages stateful video encoding and decoding.
- Separate codec and execution-provider boundaries, so codec logic is not tied
  to one GPU backend.
- Automatic selection of the compatible model and TensorRT engine for the
  current GPU and installed runtime.
- `NVAU`, NVCR's versioned access-unit format for carrying compressed video.
- Native packages, Docker images, a CLI, and tested Linux and Jetson workflows.

## What you need

- Ubuntu 24.04 on x86_64, with Python 3 and `curl`.
- An NVIDIA GPU with a published engine and its driver. Engines are made for the
  RTX 4070, RTX 5060 Laptop and RTX 3050 Laptop. Other GPUs of compute capability
  8.9 or 12.0 (most of the RTX 40 and 50 series) share an engine that has not been
  tested on each model.
- CUDA 12.8 and TensorRT 10.9, unless you use the package for
  [the driver alone](#run-nvcr-with-only-the-nvidia-driver). From NVIDIA's repository,
  NVCR needs two packages (a 2 GB download):

```bash
curl -fsSLo /tmp/cuda-keyring.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo apt-get install -y /tmp/cuda-keyring.deb
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  cuda-cudart-12-8 libnvinfer10=10.9.0.34-1+cuda12.8
```

For Jetson, Windows and Docker, see the [table below](#other-environments).

## Run NVCR on Linux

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

NVCR uses the network only to install. Encoding and decoding work offline and
never download, export or build a model. Install one engine for each picture size
you use: `qcif`, `cif`, `360p`, `540p`, `720p` or `1080p`.

## Run NVCR with only the NVIDIA driver

The `cuda` package needs an NVIDIA driver but no CUDA and no TensorRT. It has one set of
model files per codec for every picture size and every NVIDIA GPU from the RTX 30 series
on, also those of Jetson Orin (tested on an RTX 4070 and on a Jetson Orin Nano Super). It
makes and reads [exact streams](#exact-streams), and native ones with `--numerics native`, for
which DCVC-UF needs [another set of model files](docs/cli.md#without-tensorrt). On x86_64
[FFmpeg with NVCR in it](docs/ffmpeg.md) is part of the package. The package is new: if the
installer does not know `--provider`, or finds no package for a Jetson, the current release
does not have it yet.

```bash
export NVCR_RELEASE="$(
  curl -fsSL https://api.github.com/repos/0elghati/nvcr/releases/latest |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])'
)"

curl -fsSLo /tmp/nvcr-install.sh \
  "https://raw.githubusercontent.com/0elghati/nvcr/${NVCR_RELEASE}/scripts/install.sh"
bash /tmp/nvcr-install.sh --tag "$NVCR_RELEASE" --provider cuda
export PATH="$HOME/.local/nvcr/bin:$PATH"
```

This installs DCVC-RT (a 250 MB download). DCVC-UF is another 300 MB:

```bash
nvcr-artifacts install --backend dcvcuf
```

Encode and decode a four-frame 640x360 input with both. The first run with a codec takes
a moment longer, because the driver compiles its kernels for your GPU:

```bash
mkdir -p nvcr-example
python3 - nvcr-example/input.yuv <<'PY'
from pathlib import Path
import sys

width, height, frames = 640, 360, 4
frame = bytes([16]) * (width * height) + bytes([128]) * (width * height // 2)
Path(sys.argv[1]).write_bytes(frame * frames)
PY

nvcr encode -i nvcr-example/input.yuv -o nvcr-example/dcvc-rt.nvcr -s 640x360 -r 30 --qp 32
nvcr decode -i nvcr-example/dcvc-rt.nvcr -o nvcr-example/dcvc-rt.yuv
nvcr encode --codec dcvc-uf -i nvcr-example/input.yuv -o nvcr-example/dcvc-uf.nvcr -s 640x360 -r 30 --qp 32
nvcr decode --codec dcvc-uf -i nvcr-example/dcvc-uf.nvcr -o nvcr-example/dcvc-uf.yuv
```

`nvcr-ffmpeg` encodes any video that FFmpeg reads. Here it makes a test picture itself:

```bash
nvcr-ffmpeg -f lavfi -i testsrc2=size=1280x720:rate=30:duration=2 \
  -c:v libnvcr -qp 32 nvcr-example/ffmpeg.mkv
```

To watch the result in any player, turn it into an MP4:

```bash
nvcr-ffmpeg -i nvcr-example/ffmpeg.mkv -c:v h264_nvenc nvcr-example/ffmpeg.mp4
```

## Exact streams

`nvcr.fx.v1` needs an engine that carries the exact programs. They are published
for the RTX 4070 and RTX 5060 Laptop. In the same shell as above:

```bash
nvcr-artifacts install --profile qcif --asset-release engine-assets-dcvcrt-fx
nvcr encode \
  -i "$NVCR_WORK_DIR/input.yuv" \
  -o "$NVCR_WORK_DIR/exact.nvcr" \
  -s 176x144 -r 30 --frames 4 --gop-size 2 --qp 32 --numerics nvcr.fx.v1
nvcr decode \
  -i "$NVCR_WORK_DIR/exact.nvcr" \
  -o "$NVCR_WORK_DIR/exact.yuv" \
  --quality-metrics "$NVCR_WORK_DIR/input.yuv"
```

The stream names its profile, so decoding needs no option.

This engine takes the place of the normal one for its size, and files that you
encoded earlier without `--numerics` are then refused. The old engine stays under
`~/.local/share/nvcr/engines/bundles`; pass its folder with `--engine-dir` to decode
them.

## DCVC-UF

DCVC-UF has its own engines (about 850 MB for one size), published for the RTX 4070
and RTX 5060 Laptop. Install the one for your picture size: engines for `360p` and
larger [refuse small pictures](docs/cli.md#encode) without `--numerics nvcr.fx.v1`.
Name the engine when you encode and decode:

```bash
nvcr-artifacts install --backend dcvcuf --profile 1080p
export NVCR_DCVCUF_BUNDLE="$HOME/.local/share/nvcr/engines/profiles/dcvcuf/1080p"
nvcr encode --codec dcvc-uf -i input-1080p.yuv -o output-uf.nvcr -s 1920x1080 -r 30
nvcr decode --codec dcvc-uf -i output-uf.nvcr -o reconstructed-1080p.yuv
```

Add `--numerics nvcr.fx.v1` when encoding for an exact stream.

## Results

### Speed by provider

Pictures per second on an RTX 4070. **These are the speeds on record, not one campaign:** compare rows only where the
settings are the same. "Exact" is `nvcr.fx.v1`, and "n/a" means that no speed is on record.

| Codec | Provider | Numerics | 1080p encode | 1080p decode | 720p encode | 720p decode | QP, keyframes |
|---|---|---|---:|---:|---:|---:|---|
| DCVC-RT | `tensorrt`, plans ([record][speed-rt]) | native | 52 | 57 | 125 | 137 | 21, every 100 |
| | `tensorrt`, [FP16 programs](docs/spec/fp16-pack.md) ([record][speed-rt]) | native | 107 | 98 | 237 | 215 | 21, every 100 |
| | `cuda`, the same programs ([record][speed-rt-cuda]) | native | 102 | 90 | n/a | n/a | 42, every 97 |
| | `tensorrt` ([record][speed-exact]) | exact | 59 | 57 | 135 | 130 | 21, every 32 |
| | `cuda` ([record][speed-exact]) | exact | 59 | 57 | 135 | 129 | 21, every 32 |
| | `onnxruntime` | any | n/a | n/a | n/a | n/a | |
| | None: Microsoft's PyTorch code ([encode][speed-python], [decode][speed-matched]) | native | 52 | 45 | n/a | 105 | 21, every 100 |
| DCVC-UF | `dcvcuf-upstream-cuda`, Microsoft's kernels ([record][speed-uf]) | native | 157–160 | 123–124 | n/a | n/a | 32, one in 100 |
| | `tensorrt` ([record][speed-uf]) | native | 112–113 | 89 | n/a | n/a | 32, one in 100 |
| | `cuda` ([record][speed-uf-cuda]) | native | 213–214 | 138–139 | n/a | n/a | 21, every 96 |
| | `tensorrt` ([record][speed-uf-exact]) | exact | 141 | 125 | 311 | 281 | 21, every 96 |
| | `tensorrt` ([record][speed-exact]) | exact | 121 | 110 | 272 | 249 | 21, every 32 |
| | `cuda` ([record][speed-exact]) | exact | 121 | 110 | 270 | 252 | 21, every 32 |
| | `onnxruntime` | any | n/a | n/a | n/a | n/a | |
| | None: Microsoft's PyTorch code | native | n/a | n/a | n/a | n/a | |

- Most rows are the codec time that `nvcr` prints. Native DCVC-RT on `cuda` is the time of the whole process without its
  start; measured that way, `tensorrt` with the same programs reaches 104 and 89.
- The PyTorch rows wait for the GPU after every picture. Encoding converts chroma on the GPU, not on the CPU as upstream
  does.
- For DCVC-UF at 1080p Microsoft's own timer reads 253 and 183. It covers only the calls that compress and decompress, so
  it does not compare with these rows ([record][speed-uf-timer]).

Other devices, and MLVC, which has no 720p or 1080p model:

| Device | Codec | Provider | Numerics | Sizes | Encode | Decode |
|---|---|---|---|---|---:|---:|
| Jetson Orin Nano Super | DCVC-RT | `cuda` ([record][speed-orin]) | exact | 1080p / 720p | 6.4 / 14.3 | 6.3 / 13.9 |
| | DCVC-UF | `cuda` ([record][speed-orin]) | exact | 1080p / 720p | 13.5 / 31.5 | 12.2 / 28.1 |
| Jetson Orin | DCVC-RT | `tensorrt`, September 2026 ([record][speed-orin-matched]) | native | 1080p / 720p | 5.6 / 12.8 | 6.4 / 14.1 |
| | DCVC-RT | None: Microsoft's PyTorch code ([record][speed-orin-python]) | native | 1080p / 720p | n/a | 6.2 / 13.5 |
| RTX 5060 Laptop | MLVC | `tensorrt` ([record][speed-mlvc]) | native | 960x540 / 640x360 | 160 / 304 | 174–176 / 337–367 |
| Processor of the same laptop | MLVC | `onnxruntime` ([record][speed-mlvc]) | native | 960x540 / 640x360 | 6.5 / 20 | 8.7–8.8 / 13–15 |
| Galaxy S25, NPU | MLVC | `onnxruntime` with QNN ([record][speed-mlvc-npu]) | native | 960x540 / 640x360 | 123–138 / 270–320 | 111–118 / 242–303 |
| | DCVC-RT | `onnxruntime` with QNN ([record][speed-rt-npu]) | native | 640x360 | 4.0 | 4.9 |

[speed-rt]: evidence/dcvcrt-fp16-programs-rtx4070-20261224.md#speed
[speed-rt-cuda]: evidence/cuda-native-dcvcrt-rtx4070-20261228.md#time
[speed-exact]: evidence/cuda-provider-rtx4070-20261224.md#speed
[speed-python]: evidence/dcvcrt-upstream-gap-rtx4070-20261223.md#speed
[speed-matched]: results/rtx4070/measurement/condition-statistics.csv
[speed-uf]: evidence/phase-c11-dcvcuf-tensorrt-20261102.md#1080p-speed-rtx-4070-idle-1080p-bundle-builder-level-5
[speed-uf-timer]: evidence/phase-c7-dcvcuf-export-20261031.md
[speed-uf-cuda]: evidence/cuda-native-dcvcuf-rtx4070-20261228.md#speed-and-memory
[speed-uf-exact]: evidence/fx-dcvcuf-ahead-rtx4070-20261224.md#speed
[speed-orin]: evidence/cuda-provider-orin-20261226.md#speed
[speed-orin-matched]: results/jetson-orin/measurement/condition-statistics.csv
[speed-orin-python]: results/jetson-orin/measurement/python-reference/condition-statistics.csv
[speed-mlvc]: evidence/phase-c12-mlvc-tensorrt-20261104.md#phase-3-speed-diagnostic
[speed-mlvc-npu]: evidence/phase-c10-mlvc-codec-20261102.md
[speed-rt-npu]: evidence/phase-c9-snapdragon-qnn-20261101.md#npu-throughput-per-resolution

### Matched comparison with Python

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

## Other environments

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
    DCVCRT[DCVC-RT, DCVC-UF, MLVC] -.-> Codec
    TensorRT[TensorRT, ONNX Runtime] -.-> Provider
```

Codecs and execution providers are separate, so each can be added without
changing the other. See [Architecture](docs/architecture.md) for the data flow and
extension points.

## Current scope

The supported path is DCVC-RT with TensorRT FP16 on NVIDIA Linux: native x86_64
packages and containers, native AArch64 packages for Jetson Orin, and
Windows-hosted execution through Docker Desktop/WSL 2. DCVC-UF and MLVC are
experimental. CPU builds cover runtime and format contracts, but do not run
neural inference.

NVCR follows semantic versioning: patch and minor releases preserve public API
compatibility, while breaking changes require a major release. Applications
should be rebuilt when upgrading; cross-release ABI compatibility is not
guaranteed.

Native Windows and macOS execution, CPU neural inference, INT8 release support,
and additional codec/provider integrations are outside the current release.
The [FFmpeg encoder and decoder](docs/ffmpeg.md) with Matroska files are experimental.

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
