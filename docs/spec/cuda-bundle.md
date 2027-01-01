# CUDA bundle (`nvcr.cuda-bundle.v1`)

One directory per codec for the `cuda` provider. The `vulkan` provider decodes from the same directory if it
is for `nvcr.fx.v2`, and leaves the FP16 pack aside. It has no TensorRT plans, only
programs that NVCR's own kernels run, so the same directory serves every picture size
and every NVIDIA GPU from Ampere (SM 8.0) on.

## Files

| File | DCVC-RT | DCVC-UF |
|---|---|---|
| Manifest | `cuda_manifest.json` | `cuda_manifest.json` |
| [FP16 pack](fp16-pack.md): the networks around the exact stages | `dcvcrt.fp16` | `dcvcuf.fp16` |
| Optional, with `nvcr.fx.v1` only: the exact stages as FP16 networks, for native streams | in `dcvcrt.fp16` | `native.fp16` |
| Exact stages ([`nvcr.fx.v1`](numerics-fx-v1.md) or [`nvcr.fx.v2`](numerics-fx-v2.md)), each a program and its data | `normative/<stage>.fxprog.json`, `.fxw` | the same |
| With `nvcr.fx.v2` only: the encoder's and the picture's networks as such programs, which are not normative | `p_encode.fxprog.json`, `p_display.fxprog.json`, `.fxw` | the same |
| Entropy rules | `normative/fx_entropy.json` | the same |
| Entropy and quantization tables | `i_entropy.bin`, `i_quant.bin`, `p_entropy.bin`, `p_quant.bin` | `tables.bin` |
| Origin of the tables | `i_frame_manifest.json`, `p_frame_manifest.json` | |

[`cuda_bundle.py`](../../scripts/backends/cuda_bundle.py) collects them from an engine
bundle that has them, or from the outputs of the exporters:

```bash
python scripts/backends/cuda_bundle.py --backend dcvcrt --output bundles/dcvcrt \
  build/models/dcvcrt build/fx-dcvcrt build
nvcr-artifacts validate bundles/dcvcrt
```

### 8-bit models

The models of `dcvc-rt-edge` and `dcvc-uf-edge`, for `nvcr.fx.v2`, are experimental and not published yet.
They consist of 8-bit programs for the pictures between keyframes, and of the normal directory's files for
everything else. The programs come from two checkpoints: Microsoft's, and a converted one, in which each
tensor also has the scale of its 8-bit numbers. The exporters check the SHA-256 of both. The converted
checkpoints are not published either, and how they were made is not part of NVCR.

```bash
python scripts/backends/dcvcuf/export_fx_v2_programs.py --dcvcuf-root DCVC-UF \
  --converted CONVERTED.pt --config configs/numerics/dcvcuf-fx-v2.json --output-dir build/fx-v2-dcvcuf
python scripts/backends/cuda_bundle.py --backend dcvcuf --output bundles/dcvcuf-edge \
  build/fx-v2-dcvcuf bundles/dcvcuf
```

`DCVC-UF` is Microsoft's code with its `checkpoints/`. For DCVC-RT the names are `dcvcrt` and
`--dcvcrt-root`. The first source that has a file counts, so the programs go before the normal directory.

## Manifest

```json
{
  "schema": "nvcr.cuda-bundle.v1",
  "model_profile_id": "dcvcrt-cvpr2025",
  "numerics_profile": "nvcr.fx.v1",
  "shape_profile": "any",
  "files": {"dcvcrt.fp16": "<SHA-256>", "normative/i_prior.fxprog.json": "<SHA-256>"}
}
```

`numerics_profile` is the newest profile of its programs: `nvcr.fx.v1` or `nvcr.fx.v2`.
`files` lists every file but the `.fxw` ones, whose digests are in their programs. Names
are relative, with `/`, and stay inside the directory. `shape_profile` is always `any`:
the programs take pictures of every size the codec takes.

NVCR reads the manifest and checks every digest before it uses the GPU. It refuses
another schema, model, numerics or shape profile, and any file that differs. `nvcr-artifacts
validate` also checks that the set of files is complete.

## Where NVCR finds it

`nvcr-artifacts install --provider cuda` puts it in `profiles/<codec>/any` of the
[engine collection](../cli.md#install-and-inspect-engines), with `dcvcrt` or `dcvcuf` for the
codec. DCVC-RT uses it when there is no TensorRT engine for the picture size, DCVC-UF when
neither `--engine-dir` nor `NVCR_DCVCUF_BUNDLE` names one. A directory made by hand works with
`--engine-dir`.

One for `nvcr.fx.v2` goes into `profiles/<codec>/edge` instead (`--backend dcvcrt-edge` or `dcvcuf-edge`).
NVCR looks there when the codec's name ends in `-edge`, and when the stream to decode names that profile.

## Archive and catalog

[`package_engine_bundle.sh`](../../scripts/package_engine_bundle.sh) packs a directory as
`nvcr-cuda-<model>-<first 12 digits of the manifest's SHA-256>.tar.gz`. Another model gets
another name, so a published archive never changes. The archives have a release of their own,
`engine-assets-cuda`, whose `nvcr-engine-catalog.json` lists one per codec:

```json
{
  "schema": "nvcr.cuda-catalog.v1",
  "assets": [{
    "backend": "dcvcrt",
    "model_profile_id": "dcvcrt-cvpr2025",
    "filename": "nvcr-cuda-dcvcrt-cvpr2025-e9462374f6ca.tar.gz",
    "size_bytes": 260535826,
    "sha256": "<SHA-256>"
  }]
}
```

Those for `nvcr.fx.v2` get another release of the same form, `engine-assets-cuda-edge`, because readers refuse
a catalog with two entries for a `backend`. The installer refuses an archive whose manifest names the other
numerics profile.

They must not go into the catalogs of the other releases (`nvcr.engine-catalog.v1`): installers
require a GPU, a CUDA and a TensorRT version in every entry there, and refuse the whole catalog
if one is missing. Readers skip entries for a `backend` that they do not know.

### With the native networks of DCVC-UF

The release `engine-assets-cuda-native` has the same two directories, but DCVC-UF's also has `native.fp16`.
NVCR 1.14 or newer installs it:

```bash
nvcr-artifacts install --provider cuda --backend dcvcuf --asset-release engine-assets-cuda-native
```

It takes the place of the directory without the file. All other files are the same, so exact streams are too.

## What the provider runs

The numerics that the manifest names, which it selects by itself. It refuses others, such as
a stream made with a bundle for another profile, and GPUs older than Ampere, before it
encodes or decodes anything. Streams and pictures equal those of the TensorRT provider with
the same programs.

A directory for `nvcr.fx.v1` also runs native numerics, with `--numerics native`, if it has the
networks: DCVC-RT's always does, DCVC-UF's with `native.fp16`. Without that file native DCVC-UF is
refused. A native stream needs the encoder's GPU generation, like any
[native stream](fp16-pack.md#numerics). The file goes to the GPU only when a native stream needs it.

The DCVC-UF directory that `nvcr-artifacts` installs by default does not have `native.fp16`, because
`nvcr-artifacts` up to NVCR 1.13 refuses a directory that does. The one that has it is in
[a release of its own](#with-the-native-networks-of-dcvc-uf).

A program in the bundle's own directory replaces the network of the same name in the FP16
pack. It decides no symbol, so a stream does not name it.
