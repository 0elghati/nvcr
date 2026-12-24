# DCVC-UF tools

DCVC-UF (pinned `microsoft/DCVC` `cbdae87a5445114cdc7f48816da63ea80bdeac40`)
runs in NVCR on three execution paths:

- **Native fused CUDA** (`-DNVCR_ENABLE_DCVC_UF=ON`): upstream's own fused
  inference sources, compiled with LibTorch and CUTLASS. Byte-identical to
  upstream `test_video.py`.
- **TensorRT** (`-DNVCR_ENABLE_TENSORRT=ON`): 20 TensorRT plans, the ported
  upstream glue kernels and NVCR's UF rANS coder. Not byte-identical to
  upstream (TensorRT FP16 kernels differ); see the
  [C11 evidence](../../../evidence/phase-c11-dcvcuf-tensorrt-20261102.md).

- **CUDA kernels** (`-DNVCR_ENABLE_CUDA=ON`): `nvcr.fx.v1` only, without TensorRT, from
  [one directory](../../../docs/spec/cuda-bundle.md) for all picture sizes.

The CLI picks the path from `--engine-dir`: a directory with
`engine_manifest.json` runs on TensorRT and one with `cuda_manifest.json` on the CUDA
kernels; otherwise the native bundle (`dcvcuf-cvpr2026-hts.pt`) is used.

## Native bundle

```text
python scripts/backends/dcvcuf/export_native_bundle.py --help
```

`materialize_native_sources.py` copies upstream's fused sources into the build
tree at configure time; CMake runs it.

## TensorRT bundle

1. Export the stages and build the plans (needs the pinned checkout, both
   checkpoints and `trtexec`):

   ```text
   python scripts/backends/dcvcuf/export_tensorrt_stages.py \
     --reference-root <dcvc-uf> --image-checkpoint cvpr2026_image.pth.tar \
     --image-checkpoint-sha256 <sha> --video-checkpoint cvpr2026_video_hts.pth.tar \
     --video-checkpoint-sha256 <sha> --builder-optimization-level 5 \
     --profile 1080p --output-dir <out>
   ```

   `--profile` is one of the registered engine profiles, `qcif`, `cif`, `360p`,
   `540p`, `720p` or `1080p`: the plans take frames from 64x64 up to that
   resolution and are tuned at it. The ONNX graphs do not depend on the
   profile, so one export serves all six through `--from-export`.

2. Add the quantization and entropy tables from the native bundle:

   ```text
   python scripts/backends/dcvcuf/add_tensorrt_tables.py \
     --weights dcvcuf-cvpr2026-hts.pt --bundle <out>/bundle
   ```

   To build plans on another GPU from byte-identical ONNX graphs (same model
   profile), pass `--from-export <existing export dir>` instead of the
   reference and checkpoint arguments, and copy the tables with
   `add_tensorrt_tables.py --tables <tables.bin> --tables-sha256 <sha>`.

3. Run: `nvcr encode --codec dcvc-uf --engine-dir <out>/bundle ...`. Each plan's
   execution context is sized for its profile's largest frame; on a GPU shared with other
   work, `NVCR_TENSORRT_LOW_MEMORY_MODE=1` creates contexts per call instead.

4. For `--numerics nvcr.fx.v1`, add the exact stages and the networks around them:

   ```text
   python scripts/backends/dcvcuf/export_fx_programs.py --help
   python scripts/backends/fx_bundle.py --programs <programs> <out>/bundle
   python scripts/backends/dcvcuf/export_fp16_pack.py --dcvcuf-root <dcvc-uf> \
     --checkpoints <dir> --output dcvcuf.fp16 --bundle <out>/bundle
   ```

   Neither depends on the picture size or the GPU. The [FP16 pack](../../../docs/spec/fp16-pack.md)
   needs a GPU from Ampere (SM 8.0) on and, to write it, Triton (tested: 3.5.1). For older
   GPUs, `add_fx_plans.py` builds TensorRT plans of the same networks instead; exact
   encoding and decoding are slower with them.

`tensorrt_stages.py` defines the stages. `port_glue_kernels.py` regenerates
`src/dcvcuf/backend/tensorrt/glue_kernels.inc` from upstream (`--check`
verifies the committed file).

## References and checks

- `capture_rd_reference.py`: upstream `test_video.py` RD reference on the
  sequences in `c8_reference_sequences.json`.
- `capture_stage_vectors.py` and `check_tensorrt_stages.py`: per-stage tensors
  from upstream and the comparison of each TensorRT plan against them.
- `run_reconstruction_identity.py`: C13 G1, encoder-internal reconstruction
  against decoder output on both paths, via the test-only
  `nvcr_dcvcuf_reconstruction_identity` harness and the observer in
  `src/dcvcuf/diagnostics.hpp`; also checks that the harness streams equal the
  CLI's. The harness's `partial-group` mode checks reset and drain with a
  partly filled eight-frame group.
- `run_cross_decode.py`: C13 cross-decode. `encode` keeps the exact `.nvcr`
  bytes per execution path with a SHA-256 manifest; `decode` decodes a manifest
  on one path with the CLI and the test-only `nvcr_dcvcuf_entropy_trace`
  harness (every UF entropy call); `compare` reports the first divergent entropy
  index, symbol divergence, completion or clean failure, PSNR and drift against
  the reference decode.
- `check_uf_cdf_aliasing.py`: the UF y CDF slots on which a wrong entropy index
  keeps the rANS state in sync, so the end-of-stream check cannot detect it.
