# CUDA bundle (`nvcr.cuda-bundle.v1`)

One directory per codec for the `cuda` provider. It has no TensorRT plans, only
programs that NVCR's own kernels run, so the same directory serves every picture size
and every NVIDIA GPU from Ampere (SM 8.0) on.

## Files

| File | DCVC-RT | DCVC-UF |
|---|---|---|
| Manifest | `cuda_manifest.json` | `cuda_manifest.json` |
| [FP16 pack](fp16-pack.md): the networks around the exact stages | `dcvcrt.fp16` | `dcvcuf.fp16` |
| Exact stages ([`nvcr.fx.v1`](numerics-fx-v1.md)), each a program and its data | `normative/<stage>.fxprog.json`, `.fxw` | the same |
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

`files` lists every file but the `.fxw` ones, whose digests are in their programs. Names
are relative, with `/`, and stay inside the directory. `shape_profile` is always `any`:
the programs take pictures of every size the codec takes.

NVCR reads the manifest and checks every digest before it uses the GPU. It refuses
another schema, model, numerics or shape profile, and any file that differs. `nvcr-artifacts
validate` also checks that the set of files is complete.

## What the provider runs

Only `nvcr.fx.v1`, which it selects by itself. It refuses native numerics and
`nvcr.intconv.v1`, and GPUs older than Ampere, before it encodes or decodes anything.
Streams and pictures equal those of the TensorRT provider with the same programs.
