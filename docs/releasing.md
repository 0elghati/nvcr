# Packaging and release policy

NVCR publishes the native runtime architecture's application packages and the
current DCVC-RT/TensorRT target-compatible engine bundles separately.
Application versions follow semantic versioning. Engine bundles use a rolling
catalog because unchanged target-local plans do not need to be duplicated for
every application version.

## Application packages


`version.txt` is the canonical application version. CMake generates the C++
runtime version and the installed artifact client from that value. Release jobs
also compare the tag with `version.txt`, and package creation rejects either
installed command if its reported version differs from the requested archive
NVCR publishes separate native Linux archives:

```text
nvcr-vX.Y.Z-linux-x86_64-nvidia.tar.gz
nvcr-vX.Y.Z-linux-x86_64-cuda.tar.gz
nvcr-vX.Y.Z-linux-aarch64-jetson-l4t36.tar.gz
nvcr-vX.Y.Z-linux-aarch64-cuda.tar.gz
```

The Jetson runner builds both AArch64 packages. `linux-aarch64-cuda` is built without TensorRT, for
the driver of JetPack 6 alone, and has no FFmpeg yet.

`linux-x86_64-cuda` is built without TensorRT and runs with the NVIDIA driver alone. It has
NVIDIA's static CUDA runtime library in it, and code for every GPU generation from Ampere on.
It also has [FFmpeg](ffmpeg.md), whose license asks for its source in the same place: the release
workflow uploads `ffmpeg-8.1.2.tar.xz` next to the package, and the package has NVCR's changes in
`share/nvcr/ffmpeg`. Keep that archive in the release, and never add GPL parts to this FFmpeg.

These archives contain different ELF architectures and are not
interchangeable. CUDA architecture coverage does not make an x86_64 executable
run on AArch64 or an AArch64 executable run on x86_64.

Each application archive must:

- be built from the exact release tag;
- pass the registered package and platform tests;
- contain `PACKAGE-MANIFEST.sha256`;
- install and run on its declared architecture;
- exclude checkpoints, ONNX graphs, runtime model assets, TensorRT plans, raw
  datasets, and generated streams;
- retain all required licenses and notices.

## First run

Before publishing, check the exact archive as a new user would use it. On an x86_64
host with Docker, a supported GPU, CUDA 12.8 and TensorRT 10.9:

```bash
python3 scripts/first_run_acceptance.py \
  --package dist/nvcr-vX.Y.Z-linux-x86_64-nvidia.tar.gz --output first-run.json
```

It installs the archive in a clean Ubuntu 24.04 container by running the README
quick start, cuts the network, and encodes and decodes again. It fails on network
access, on files outside the installation, on any model export or engine build, and
when a damaged or missing part is not refused with a clear message. The result
file records the versions and identities used. `--section "Exact streams"` after
`--section "Run NVCR on Linux"` runs that README section too. Run it from the
release tag: it serves the installer of the checkout.

For the `linux-x86_64-cuda` package it runs the README section for the driver alone, in a
container with no CUDA and no TensorRT, and codes with both codecs at three sizes and with FFmpeg. Add
`--model-release DIR` to test model archives before you publish them.

## Rate and quality

Before publishing a release that changes a codec, its engines, its stream format
or its output conversion, run the matched campaign of the
[measurement runbook](experiments/measurement-runbook.md) on the reference
target and check its exported curves against the pinned Python reference:

```bash
python3 scripts/check_rate_quality.py path/to/rd-points.csv --limit 5
```

It prints the BD-rate of each sequence and GOP on complete-file bytes and on
entropy bytes, and fails above the limit. A gap on file bytes alone is framing; a
gap on entropy bytes is the networks, the entropy decisions or the output
conversion. The script needs SciPy.

## Container images

When Release Please creates a draft release, the release workflow dispatches
native package and container delivery jobs. Each job builds the exact
application tag on the matching self-hosted architecture. A successful job
publishes:

- an immutable application-version tag as the primary release reference;
- a family rolling tag for compatibility with existing users; and
- an explicit `latest-*` rolling convenience tag for the latest validated
  delivery in that family.

There is no shared unqualified `latest` tag because x86_64 NVIDIA and Jetson
images have different architectures and NVIDIA userspace. User guides select the
platform-qualified immutable version tag and record
the resolved OCI digest, release version, and source revision. They may mention
a `latest-*` alias only as a moving convenience pointer. Reproducible commands
use the recorded digest or immutable version tag. Platform delivery status is
reported independently in each release.

A native package can be reproduced with:

```bash
./scripts/install_from_source.sh \
  --build-type Release \
  --build-dir build-release-package \
  --prefix "$PWD/install-release"

./scripts/package_release.sh \
  --version "$(cat version.txt)" \
  --platform linux-x86_64-nvidia \
  --install-prefix "$PWD/install-release" \
  --output-dir dist
```

Use `linux-aarch64-jetson-l4t36` for a package built natively on the supported
Jetson family, or `linux-aarch64-cuda` for one built there with `--no-tensorrt` and
`-DNVCR_ENABLE_CUDA=ON`.

## Compatibility and provenance

Release metadata must keep software/API, artifact-schema, provider-runtime,
hardware-target, stream-format, codec-payload, and application/container
compatibility claims separate. Record the exact thing that was validated; a
portable host binary, CUDA fat binary, catalog entry, and TensorRT plan are
different claims. See [Compatibility](compatibility.md).

## Engine catalog

Validated engines are separate assets under the rolling `engine-assets`
release. Stable names encode the target or compatibility class, model profile,
and resolution:

```text
nvcr-engines-rtx4070-ubuntu2404-dcvcrt-cvpr2025-720p.tar.gz
nvcr-engines-orin-nano-l4t3647-dcvcrt-cvpr2025-540p.tar.gz
nvcr-engines-linux-amd64-sm89-dcvcrt-cvpr2025-720p.tar.gz
nvcr-engines-linux-amd64-ampere-plus-dcvcrt-cvpr2025-720p.tar.gz
```

These are naming patterns; a class is installable only when the active catalog
contains a compatible entry.

Each backend has its own rolling release and catalog, because installers
released before MLVC reject entries they do not know: DCVC-RT uses
`engine-assets`, MLVC uses `engine-assets-mlvc` (for example
`nvcr-engines-linux-amd64-sm120-mlvc-perceptual.tar.gz`) and DCVC-UF uses
`engine-assets-dcvcuf`. The catalog merge refuses a release that would mix
backends. Stage MLVC bundles with
`scripts/release_engine_assets.sh --asset-release engine-assets-mlvc`.

A bundle for nvcr.fx.v1 carries the exact programs in `normative/`
(`scripts/backends/fx_bundle.py`). NVCR up to 1.9 also needs a TensorRT plan per exact
stage, `<stage>.fx.plan`, built by its own `nvcr-fx-plans`; newer versions ignore them.
Installers up to 1.6.0 reject DCVC-RT bundles for nvcr.fx.v1, so those go to
`engine-assets-dcvcrt-fx` and install with
`nvcr-artifacts install --asset-release engine-assets-dcvcrt-fx`. The upload
workflow refuses them on any other release. That includes `p_encode.plan` and
`p_display.plan`, which `build_tensorrt.sh` always writes but only nvcr.fx.v1
uses: a bundle for `engine-assets` leaves them out, along with their entries in
`p_frame_manifest.json`, which installers up to 1.5.0 reject.

`nvcr-engine-catalog.json` uses schema `nvcr.engine-catalog.v1`. Every entry
records archive hash and size, codec/model/target/engine profiles, architecture,
hardware compatibility, GPU identity, CUDA runtime, TensorRT version, and
precision.

Catalog selection ranks candidates in this order:

1. exact device;
2. same compute capability on supported desktop targets;
3. explicitly released Ampere-plus desktop compatibility.

TensorRT matching remains exact. Jetson engines remain exact target-local
artifacts. The installer validates archive hashes, manifests, required files,
and bundle digests; it never builds a missing engine automatically.

## Model files for the cuda provider

These do not depend on the GPU, the picture size or the NVCR version, and have the release
`engine-assets-cuda` with a [catalog of its own](spec/cuda-bundle.md#archive-and-catalog).
Publish both codecs' archives together and the catalog last:

```bash
for codec in dcvcrt dcvcuf; do
  scripts/package_engine_bundle.sh --engine-dir bundles/$codec --output-dir models
done
python3 scripts/cuda_catalog.py --output models/nvcr-engine-catalog.json models/nvcr-cuda-*.tar.gz
python3 scripts/first_run_acceptance.py --model-release models \
  --package dist/nvcr-vX.Y.Z-linux-x86_64-cuda.tar.gz

gh release create engine-assets-cuda --latest=false --title "NVCR model files for the cuda provider" \
  --notes "One archive per codec for nvcr.fx.v1, independent of NVCR versions." models/nvcr-cuda-*
gh release upload engine-assets-cuda models/nvcr-engine-catalog.json
```

`--latest=false` matters: the quick start asks GitHub for the latest release. For an update,
upload the new archives next to the old ones, and then the catalog with `--clobber`. Do not
replace or delete an archive. `upload-engine-assets.yml` refuses these archives.

`engine-assets-cuda-native` is a second release of the same form, whose DCVC-UF archive also has `native.fp16`:
give `cuda_bundle.py` the output of `export_fp16_pack.py` as one of its sources. **Never name that archive in the
catalog of `engine-assets-cuda`:** installers up to NVCR 1.13 refuse the file and could not install DCVC-UF any more.

The [8-bit models](spec/cuda-bundle.md#8-bit-models) of `dcvcrt-edge` and `dcvcuf-edge` have a release of
their own, `engine-assets-cuda-edge`, made in the same way from `bundles/dcvcrt-edge` and
`bundles/dcvcuf-edge` in another output directory. `cuda_catalog.py` refuses to mix both kinds. **It does not
exist yet:** publishing a stream or a model for `nvcr.fx.v2` freezes that profile, so decide that first.
Until then `nvcr-artifacts` says that no edge models are published.

## Engine catalog admission gate

Before an engine archive enters the catalog:

1. detect and record the target identity;
2. validate the current model, engine, and target-profile digests;
3. validate the complete bundle and every required file checksum;
4. independently load every TensorRT plan without warnings;
5. run dimension-matched I/P encode and decode on the target;
6. verify the applicable model, engine, and dependency distribution terms;
7. package deterministically and verify the archive hash;
8. update the catalog only after every selected archive is available.

Uploading the catalog last ensures that installers cannot select an incomplete
update. A local archive, successful upload, or plan-only load does not by itself
establish catalog admission or target support.

## Reproducible evaluation evidence package

The evaluation driver writes a package such as:

```text
evidence/evaluation-YYYYMMDD-<shortcommit>/
  README.md
  commands.md
  environment.json
  hardware-targets.json
  artifact-catalog.json
  artifact-digests.json
  test-summary.json
  run-summary.json
  exact-results.jsonl
  same-compute-results.jsonl
  ampere-plus-results.jsonl
  python-reference-results.jsonl
  failures.jsonl
  summary.md
```

Commit metadata, hashes, commands, summaries, and compact result rows. Keep
checkpoints, model exports, TensorRT plans, raw YUV, encoded streams, and
reconstructed video outside Git.

Only a `run-summary.json` status of `complete` is eligible for controlled use. Completion
requires the registered build/test gates, current artifact identity, required
metrics, separate profiling repetitions, and pinned reference comparisons.
Dirty, partial, plan-only, skipped, or missing-metric packages remain
diagnostic.

See the [result schema](experiments/result-schema.md) and
[evaluation runbook](experiments/runbook.md) for the executable protocol.
