# Command line

Use the `nvcr` command to discover the installed codec and provider, then
encode or decode planar 8-bit YUV420 video. Install a compatible engine first:
commands that run the codec use that local engine and never download or build
one automatically.

## Help and build identity

```bash
nvcr --help
nvcr --version
nvcr-artifacts --version
```

Both version commands print the software version from the release's canonical
`version.txt` identity and exit without selecting a GPU, engine, or model.
Continue to retain the package manifest, source commit and dirty state, or
container digest when exact build provenance matters.

A CPU-only build includes `nvcr` for help, version, and portable discovery
commands. Encode and decode still require a supported execution provider and do
not perform neural inference in that build.

## Discover codecs and providers

```bash
nvcr codec list
nvcr codec describe dcvc-rt
nvcr provider list
nvcr provider describe tensorrt
nvcr compatibility check --codec dcvc-rt --provider tensorrt
```

The lists include the `dcvc-rt` codec and `tensorrt` provider. Every CUDA build also
has the experimental `cuda` provider, which needs no TensorRT. The provider
description reports the TensorRT version compiled into that build; do not infer
it from an example or image name.

`dcvc-rt-edge` and `dcvc-uf-edge` are names for the same codecs with
[8-bit models for small devices](#8-bit-models-for-small-devices). These commands take them too.

The compatibility command checks only that the registered IDs can be paired.
It does not query a GPU, select or validate a bundle, compare CUDA/TensorRT
versions, or deserialize an engine. Catalog compatibility is evaluated by
`nvcr-artifacts install`. The CLI resolves the installed bundle and enforces
runtime compatibility when the encode backend is initialized.

Provider descriptors report general capabilities. The supported DCVC-RT
execution mode is FP16 even if a descriptor exposes a broader vocabulary.

## Install and inspect engines

The public catalog uses anonymous access:

```bash
nvcr-artifacts install --profile qcif
nvcr-artifacts install --profile 360p 720p 1080p
export NVCR_ENGINE_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/nvcr/engines"
nvcr-artifacts inspect \
  "$NVCR_ENGINE_ROOT/profiles/dcvcrt/qcif" --json
```

`--profile` accepts one or more values and may be repeated. Omitting it
installs every compatible catalog profile. For each profile, the installer
prefers `exact`, then `same_compute_capability`, then `ampere_plus`.
Same-compute matching compares the numeric major and minor (for example,
SM 8.9 matches only SM 8.9), and Jetson is exact-only. Every class still
requires the TensorRT `major.minor.patch` recorded in the bundle.

### Without TensorRT

```bash
nvcr-artifacts install --provider cuda
nvcr-artifacts install --provider cuda --backend dcvcuf
```

This installs one [directory per codec](spec/cuda-bundle.md) for every picture size and every
NVIDIA GPU from Ampere on, so there is no `--profile`. It needs the NVIDIA driver, not CUDA or
TensorRT. In the packages without TensorRT (`linux-x86_64-cuda`, `linux-aarch64-cuda`) `cuda` is the default.

These files are for exact streams, and DCVC-RT's for native ones too. Native DCVC-UF needs a larger
directory (480 MB to download) and NVCR 1.14 or newer:

```bash
nvcr-artifacts install --provider cuda --backend dcvcuf --asset-release engine-assets-cuda-native
```

It takes the place of DCVC-UF's other directory, and exact streams stay the same.

### 8-bit models for small devices

`dcvc-uf-edge` and `dcvc-rt-edge` are DCVC-UF and DCVC-RT with 8-bit models, which small GPUs run
about twice as fast ([measurements](../evidence/fx-v2-orin-20261226.md)). They need the `cuda`
provider and are **experimental: no models are published yet**, and streams made with them may not
play with another NVCR version, because their numerics profile
[`nvcr.fx.v2`](spec/numerics-fx-v2.md) is a draft. `nvcr encode` warns about that.

```bash
nvcr-artifacts install --provider cuda --backend dcvcuf-edge  # and dcvcrt-edge
```

Until they are published, this command says so. [Build them](spec/cuda-bundle.md#8-bit-models)
instead. They go into `profiles/<codec>/edge`, next to the normal models in `any`, and both can be
installed at the same time:

- **Encode** takes the models of the name: `nvcr encode --codec dcvc-uf-edge ...`. Another
  `--numerics` or `--provider` is an error.
- **Decode** takes the models that the stream was made with, so it needs no name.
- `--engine-dir` and the environment variables still go before the installed models. A directory with
  the other kind of models is refused before the first picture.

### Inspect and validate

`inspect` reports the installed manifest without running a TensorRT plan.
`validate` checks the bundle schema, file inventory, and digests:

```bash
nvcr-artifacts validate \
  "$NVCR_ENGINE_ROOT/profiles/dcvcrt/qcif" --json
```

The final compatibility check occurs during backend initialization and frame
processing. A successful inspection or registry check is not execution
evidence.

Engine selection precedence is:

1. `--engine-dir`, a direct bundle;
2. `NVCR_ENGINE_DIR`, a direct bundle;
3. `NVCR_ENGINE_ROOT`, a catalog-style collection;
4. `$XDG_DATA_HOME/nvcr/engines`;
5. `$HOME/.local/share/nvcr/engines`; then
6. `./engines`.

The manifest in the directory selects the provider: `engine_manifest.json` means
`tensorrt`, `cuda_manifest.json` means `cuda`. If it has both, NVCR takes TensorRT when the
build has it, unless `--provider cuda` asks otherwise. A
[directory for `cuda`](spec/cuda-bundle.md) serves every picture size; in a collection it
is `profiles/dcvcrt/any`, used when there is no engine for the size or no TensorRT, or
`profiles/dcvcuf/any`. For `nvcr.fx.v2` it is `profiles/dcvcrt/edge` or `profiles/dcvcuf/edge`, also when
there is an engine for the size.

Within a collection, installed profiles live under
`profiles/dcvcrt/<profile>`. Dimensions map to `qcif`, `cif`, exact
`360p`, exact `540p`, `720p`, or `1080p`; larger input requires an
explicit compatible bundle.

## Encode

Source users can generate deterministic raw input with the repository helper.
Packaged users may supply any headerless planar YUV420P8 input with matching
dimensions and frame count:

```bash
python3 scripts/generate_sample_yuv.py \
  --output nvcr-example/input.yuv \
  --width 176 --height 144 --frames 4
```

Encode:

```bash
nvcr encode \
  -i nvcr-example/input.yuv \
  -o nvcr-example/output.nvcr \
  -s 176x144 -r 30 \
  --frames 4 --gop-size 2 --qp 32 --verbose
```

For encode, `--frames N` limits the number of input frames submitted.
`--bitrate 2M` keeps to a bit rate instead of a QP: it chooses the QP of every access unit
from what the units before cost. `--frames 0` processes complete frames to end of input. `--gop-size 1`
explicitly selects all-intra development mode. Normal operation uses I/P
coding. `--codec`, `--provider`, `--device-id`, `--engine-profile`, and
`--engine-dir` override their defaults.

`--numerics nvcr.fx.v1` makes a DCVC-RT or DCVC-UF stream that decodes on every
provider with that profile. The engine must carry its programs; see
[cross-target decode](cross-target-decode.md#using-it). The `cuda` provider encodes this way
unless you ask for native numerics with `--numerics native`. For DCVC-UF that needs a directory
with `native.fp16`, which you [install by name](#without-tensorrt).
Decode reads the profile from the stream.

`--codec dcvc-uf` selects the experimental DCVC-UF codec. NVCR finds its directory for the
`cuda` provider by itself. A TensorRT engine is not selected by picture size: install it with
`nvcr-artifacts install --backend dcvcuf --profile 1080p` and name it for encode and
decode with `--engine-dir` or `NVCR_DCVCUF_BUNDLE`. Without `--numerics`, encode refuses pictures smaller than 640x360 on the `540p`,
`720p` and `1080p` engines and smaller than 320x240 on the `360p` engine, because such
files might not decode. Use an engine closer to the picture size, or `--numerics nvcr.fx.v1`.

`--codec dcvc-uf-edge` and `--codec dcvc-rt-edge` select the experimental
[8-bit models for small devices](#8-bit-models-for-small-devices).

`--codec mlvc` selects the experimental MLVC codec. It needs `--engine-dir`
pointing at an extracted MLVC ONNX bundle and defaults to `--provider
onnxruntime-cpu`. Without `--gop-size` it keeps the bundle's own I period. See
[MLVC integration](mlvc-integration.md).

Each successful encoder submission consumes that frame. The CLI then receives
every access unit currently available and treats receive-side `try_again` as a
request for more input. At end of input it flushes only the encoder and
receives through `end_of_stream`, including access units created from delayed
or short final groups.

The final payload-byte total is the complete packet payload passed by the
runtime—currently one bounded access unit. It excludes the outer
`NVCS` record bytes but is not an entropy-only byte count.

## Decode and quality

```bash
nvcr decode \
  -i nvcr-example/output.nvcr \
  -o nvcr-example/reconstructed.yuv

nvcr decode \
  -i nvcr-example/output.nvcr \
  -o nvcr-example/reconstructed.yuv \
  --quality-metrics nvcr-example/input.yuv
```

Without `--codec`, decode takes the codec from the first access unit, as it always takes the
numerics profile. It also reads the dimensions there and rejects resolution
changes in raw output. The quality option reports per-plane and weighted YUV
PSNR against a raw reference with matching frames and dimensions.

For decode, `--frames N` limits decoded output frames, not input access units.
If one access unit contains more outputs than remain under the limit, decode
writes the requested outputs and stops without reading more input. With
`--frames 0`, decode reads every access unit exactly once. Each successful send
consumes that unit; receive-side `try_again` requests another unit. Decode then
flushes only the decoder and receives through `end_of_stream`.

## Diagnostics and timing boundary

`--verbose` prints the chosen TensorRT bundle before backend initialization,
then reports submitted input frames, emitted access units, submitted access
units, emitted output frames, and directional flush output without assuming
one-to-one cardinality. Treat successful frame processing, not the selection
line alone, as execution evidence. `--profile` prints TensorRT/CUDA stage
counters and adds synchronization, so do not use profiling repetitions for
throughput.

CLI codec time covers session calls that may perform codec work: input sends,
all receive attempts, and final directional flush/drain when the input is read
to completion. Packet serialization, raw file I/O, process startup, and the
full subprocess boundary are excluded. This boundary supersedes the pre-1.1
one-call-per-frame timing description, so do not compare the values directly
unless the measurement boundaries match. Use
[Performance and benchmarking](performance.md) when comparing end-to-end
workflows.

The `.nvcr` file is an application sequence wrapper (`NVCS` records
containing access units), not a standard media
container or an upstream Python DCVC-RT file.
