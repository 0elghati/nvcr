# Compatibility

NVCR's current target matrix covers the runtime, engine, and hardware identity
needed for each completed platform.

| Profile | Runtime path | Engine requirement | Status |
|---|---|---|---|
| `rtx3050-laptop-ubuntu2404` | Linux x86_64, RTX 3050 Laptop, TensorRT FP16 | Exact target-local plans | Docker execution recorded; exact target validation remains open |
| `rtx4070-ubuntu2404` | Linux x86_64, RTX 4070 SM 8.9, TensorRT FP16 | Exact plans and TensorRT 10.9 identity | Completed execution results |
| `rtx5060-laptop-ubuntu2404` | Linux x86_64, RTX 5060 Laptop, TensorRT FP16 | Exact target-local plans | Portability execution recorded |
| None needed | Linux x86_64 or Jetson Orin with JetPack 6, NVIDIA GPU from Ampere on, [`cuda` provider](spec/cuda-bundle.md), exact profiles only | One directory of programs per codec, NVIDIA driver, no TensorRT | Experimental; run on an RTX 4070 and a Jetson Orin Nano Super |
| `orin-nano-l4t3647` | Linux AArch64, Jetson Orin Nano, TensorRT FP16 | Exact Jetson plans and CUDA/TensorRT runtime | Completed native execution results |


## Compatibility dimensions

| Dimension | Meaning in NVCR |
|---|---|
| Software/API | Public C++ API compatibility follows semantic versioning: patch and minor releases preserve compatibility; breaking changes require a major release. Cross-release ABI compatibility is not guaranteed; rebuild applications when upgrading. |
| Artifact schema | Manifest/catalog/model-set versions and required files |
| Provider runtime | CUDA/TensorRT/provider version and execution capabilities |
| Hardware target | Device name, compute capability, architecture, memory, and target profile |
| Stream format | `NVAU` version, IDs, sections, bounds, and parser rules |
| Codec payload | Private DCVC-RT syntax and model/profile behavior inside `NVAU`; not upstream Python interchange |
| Application/container | `Packet`, `.nvcr`, `NVCR`, and `NVCS` wrappers; experimental [Matroska through FFmpeg](ffmpeg.md); not MP4 |

## Artifact classes

- **Exact:** built and validated for the named target profile. This is the
  primary production evidence mode.
- **Same compute capability:** explicitly cataloged desktop artifact for the
  same SM class, with representative correctness and comparison evidence.
- **Ampere-plus:** explicit desktop fallback class, separately validated and not
  applicable to Jetson.

TensorRT matching remains exact in the catalog policy. Jetson is exact-only.
CUDA helper-kernel coverage in a host binary does not make a TensorRT plan
portable across devices or runtimes. Always say what is portable: source code,
host binary, CUDA code, engine bundle, catalog entry, access unit, or container
userspace.

## Cross-target decode

A DCVC-RT stream decodes correctly only on a decoder that reproduces the
encoder's entropy parameters bit for bit: the same execution provider and the
same exact plan set on the same GPU model. A different GPU (for example RTX
4070 to RTX 5060), a different plan set, or a different provider computes
slightly different FP16 scales. Any scale near one of the 128 entropy-table
boundaries then selects a neighbouring table and desynchronizes the rANS
decoder (issue #216).

This also applies to new engines for the same GPU. On an RTX 4070, `720p` and
`1080p` engines built at optimization level 5 reject native files written with
level 2 engines ([evidence](../evidence/dcvcrt-engine-level5-rtx4070-20261224.md)).
Before installing them, copy the old bundle; `nvcr decode --engine-dir OLD_BUNDLE`
still opens those files. `nvcr.fx.v1` files are not affected.

The same goes for a bundle with [FP16 programs](dcvcrt-artifacts.md#add-the-fp16-programs)
and one without. The programs themselves always round the same way on one GPU
generation, however they are tuned or split, but an RTX 4070 and an RTX 5060 round
them differently.

Such a decode fails with `malformed_bitstream` ("DCVC-RT entropy decoding
desynchronized") instead of reconstructing wrong frames. Each frame's rANS
stream must end exactly at the encoder's initial state with every byte
consumed, and the decoder never reads past the stream. Detection is
probabilistic but practically certain for a desynchronized frame. Bit errors
that only touch raw bypass bits do not desynchronize the coder and are not
detected, because `NVAU` carries no checksum.

An encoder can instead request exact numerics (`--numerics nvcr.intconv.v1`).
Every decoder-side stage then runs in exact integer arithmetic from portable programs in the artifact bundle's
`normative/` directory, so every provider that implements the profile
reproduces the encoder's entropy decisions, reference state and decoded frames
bit for bit, I- and P-frames alike. The stream names the profile and a digest
of the programs on every random-access unit; a decoder without the profile or
with different programs fails before decoding. See
[cross-target decode](cross-target-decode.md).

### DCVC-RT capability matrix

Cells follow `AGENTS.md`: `exact` (bit-identical through a conformant numerics
profile), `native` (decodes with the provider's native arithmetic),
`unsupported` (fails, cleanly), `untested`. A cell is filled only from a
retained conformance result; support is never inferred from a GPU model or
from another pair.

Decoding a stream encoded on a different provider or target:

| Encoder | Decoder | Native numerics (default) | `nvcr.intconv.v1` | `nvcr.fx.v1` |
|---|---|---|---|---|
| TensorRT, RTX 4070 | TensorRT, same RTX 4070 and plans | `native`, bit-identical | `exact` | `exact` |
| TensorRT, RTX 4070 | ONNX Runtime CPU, same host | `unsupported` (desync detected) | `exact` | `exact` |
| ONNX Runtime CPU | TensorRT, RTX 4070, same host | `unsupported` (desync detected) | `exact` | `exact` |
| TensorRT with the [FP16 pack](spec/fp16-pack.md), RTX 4070 | `cuda`, same RTX 4070 | `native`, bit-identical | `unsupported` (refused) | `exact` |
| `cuda`, RTX 4070 | TensorRT with the FP16 pack, same RTX 4070 | `native`, bit-identical | `unsupported` (refused) | `exact` |
| `cuda`, RTX 4070 or Jetson Orin Nano Super | `cuda`, the other of the two | `untested` | `unsupported` (refused) | `exact` |
| `cuda` | ONNX Runtime CPU, or `cuda` on any other GPU | `untested` | `unsupported` (refused) | `untested` |
| Any | `vulkan` | `unsupported` (refused) | `unsupported` (refused) | `unsupported` (the picture networks of these models are FP16; refused before the first picture) |
| TensorRT, RTX 4070 | TensorRT, RTX 5060 | `untested` (issue #216 reports desync) | `untested` | `untested` |
| Any | ONNX Runtime CUDA or QNN | `untested` | `unsupported` (profile not implemented; fails before decode) | `unsupported` (profile not implemented; fails before decode) |

Under `nvcr.fx.v1`, the decoder's entropy decisions, decoded latents and
reference state are bit-identical to the encoder's. P pictures are drawn from
that state in FP16 and are not part of the profile.

Exact numerics cost speed. At 1080p on the RTX 4070, `nvcr.intconv.v1` decodes at
18.4 fps against 48.7 fps native (codec interval, diagnostic measurement).
Under `nvcr.fx.v1` NVCR encodes at 60 and decodes at 58 fps, against 107 and 98 fps
native (diagnostic, both with FP16 programs). Native remains DCVC-RT's default.
Evidence: [issue #216](../evidence/issue-216-cross-hardware-fix-20261104.md),
[`nvcr.fx.v1`](../evidence/fx-dcvcrt-rtx4070-20261112.md),
[its speed](../evidence/fx-cuda-programs-rtx4070-20261224.md) and
the `cuda` provider [on the RTX 4070](../evidence/cuda-provider-rtx4070-20261224.md),
[with native numerics](../evidence/cuda-native-dcvcrt-rtx4070-20261228.md) and
[on the Jetson](../evidence/cuda-provider-orin-20261226.md).

On NVIDIA GPUs from Ampere (SM 8.0) on, `nvcr.fx.v1` needs nothing but the programs in
the bundle's `normative/` directory: its kernels are part of NVCR. Bundles for NVCR up
to 1.9 also hold a TensorRT plan per exact stage, which newer versions ignore.

### DCVC-UF capability matrix

Same cell rules. Decoding a DCVC-UF HT-S stream encoded on a different provider
or target:

| Encoder | Decoder | Native numerics (default) | `nvcr.fx.v1` |
|---|---|---|---|
| TensorRT, RTX 4070 | TensorRT, same RTX 4070 and plans | `native`, bit-identical | `exact` |
| TensorRT, RTX 4070 | ONNX Runtime CPU, same host | `unsupported` (no native path) | `exact` |
| ONNX Runtime CPU | TensorRT, RTX 4070, same host | `unsupported` (no native path) | `exact` |
| `cuda`, RTX 4070 | `cuda`, same RTX 4070 | `native`, bit-identical | `exact` |
| TensorRT, RTX 4070 | `cuda`, RTX 4070 | `unsupported` (desync detected) | `exact` |
| `cuda`, RTX 4070 | TensorRT, RTX 4070 | `unsupported` (refused) | `exact` |
| `cuda`, RTX 4070 or Jetson Orin Nano Super | `cuda`, the other of the two | `untested` | `exact` |
| `cuda` | `cuda` on any other GPU | `untested` | `untested` |
| `cuda` | ONNX Runtime CPU | `unsupported` (no native path) | `untested` |
| Any | `vulkan` | `unsupported` (refused) | `unsupported` (as for DCVC-RT) |
| TensorRT, RTX 4070 | TensorRT, RTX 5060 Laptop | `unsupported` (desync detected) | `untested` |
| Any | ONNX Runtime CUDA or QNN | `unsupported` | `unsupported` (profile not implemented; fails before decode) |

Under `nvcr.fx.v1` the decoder's entropy decisions, decoded latents, feature
memory and decoded features are bit-identical to the encoder's; the eight
pictures of a chunk are drawn from that state in FP16 and are not part of the
profile. At 1080p on the RTX 4070 NVCR decodes at 125 fps and encodes at 141 fps with
the [FP16 pack](spec/fp16-pack.md), against 90.9 and 113.5 fps native on TensorRT plans
(codec interval, diagnostic), at -1.5 % to -1.8 % BD-rate against native. Native remains
DCVC-UF's default.
Evidence: [`nvcr.fx.v1`](../evidence/fx-dcvcuf-rtx4070-20261112.md),
[its speed and CPU streams](../evidence/fx-dcvcuf-ahead-rtx4070-20261224.md),
the `cuda` provider [on the RTX 4070](../evidence/cuda-provider-rtx4070-20261224.md),
[with native numerics](../evidence/cuda-native-dcvcuf-rtx4070-20261228.md) and
[on the Jetson](../evidence/cuda-provider-orin-20261226.md),
[C13 cross-decode](../evidence/phase-c11-dcvcuf-tensorrt-20261102.md#cross-decode-of-identical-bytes-c13-c11-g4--2026-11-08).

### 8-bit models (`nvcr.fx.v2`)

`dcvc-rt-edge` and `dcvc-uf-edge`, both experimental. Same cell rules:

| Encoder | Decoder | `dcvc-rt-edge` | `dcvc-uf-edge` |
|---|---|---|---|
| `cuda`, RTX 4070 or Jetson Orin Nano Super | `cuda`, either of the two | `exact` | `exact` |
| `cuda`, RTX 4070 | `vulkan`, Galaxy S25 (Adreno 830) | `exact` | `exact` |
| `cuda`, RTX 4070 | `vulkan`, RTX 4070 | `exact` | `exact` |
| `cuda` | `vulkan` on any other GPU | `untested` | `untested` |
| `vulkan` | Any | `unsupported` (no encoder; refused before the first picture) | `unsupported` (likewise) |

Under this profile the shown pictures are also the same on every device that passes. Evidence:
[the models](../evidence/edge-codecs-20261228.md), [the `vulkan` provider](../evidence/vulkan-provider-20261228.md).

## Format and codec position

- `NVAU` is the versioned, bounded codec access-unit contract. Version 1 is the
  production default; version 2 is implemented but experimental, with no stable
  public format guarantee.
- `NVCR`/`NVCS` and `.nvcr` are development/application wrappers with no claim
  to be standard multimedia containers.
- The DCVC-RT inner payload is an NVCR implementation format, not an upstream
  Python bitstream contract.
- Reference consistency is a reconstruction/rate-distortion claim; payload
  interchangeability requires bidirectional cross-runtime golden tests.

## Which files keep playing

| Stream | Later NVCR versions | Other GPU models |
|---|---|---|
| DCVC-RT under `nvcr.fx.v1` | Yes: [`dcvc-rt.v1`](spec/dcvc-rt-v1.md) is frozen | By design; the tables above say what is tested |
| DCVC-UF under `nvcr.fx.v1` | Yes: [`dcvc-uf.v1`](spec/dcvc-uf-v1.md) is frozen | Likewise |
| Both under `nvcr.fx.v2` (`dcvc-rt-edge`, `dcvc-uf-edge`) | No: the profile is a [draft](spec/numerics-fx-v2.md), and no models for it are published yet. Encoding warns, and no file gets the header of a final format | Tested on an RTX 4070, a Jetson Orin Nano Super and a Galaxy S25 only: the same pictures ([8-bit models](#8-bit-models-nvcrfxv2)) |
| Native, and `nvcr.intconv.v1` | Not promised; native needs the same engines | Native: no |
| MLVC | Not promised | Drifts until the next keyframe |

## Current format compatibility

| Format | Writer | Current reader |
|---|---|---|
| NVAU v1 | Default writer for random-access units, and for every MLVC unit | Accepted |
| Compact predicted unit | Default writer for DCVC-RT and DCVC-UF predicted units | Accepted; DCVC-RT's are rejected by 1.7.0 and earlier, DCVC-UF's by 1.9.3 and earlier |
| NVAU v2 | Explicit sectioned writer; experimental | Accepted |
| Other NVAU versions | None | Rejected as `unsupported_format` |
| NVCR packet envelope | Version 1, through `PacketIO`; not written by the CLI | Version 1 only |
| NVCS sequence wrapper | Version 2, flags 0 | Versions 1 and 2, flags 0; 1.7.0 and earlier read version 1 only |
| Private codec payload | NVI1 / NVP1 | Corresponding syntax and supported fields |

Acceptance means parsing valid, bounded data. It does not establish support for
every v2 feature in production decoding or interchangeability with upstream
Python streams.

See [compatibility levels](experiments/compatibility-levels.md) for the
experiment-specific acceptance rules and [scope and support](scope-and-support.md)
for the release support gate.
