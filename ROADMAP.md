# NVCR roadmap

Last reviewed: 2027-01-01

## Product direction

NVCR is a native C++ runtime architecture for neural video codecs. The product
direction is a reusable systems layer for stateful codec sessions, execution
providers, target-aware artifacts, bounded access units, and reproducible
validation. It is codec-extensible, but the current supported
end-to-end integration is DCVC-RT through TensorRT FP16 on Linux/NVIDIA targets.
MLVC is an experimental second codec through the ONNX Runtime providers (C10).

The active priority is [less energy per picture (#364)](https://github.com/0elghati/nvcr/issues/364),
encoding and decoding, by user direction on 2027-01-01; see
[Active priority](#active-priority-energy-efficiency). It goes ahead of the work below.

Next is the [NVCR v2 program (#290)](https://github.com/0elghati/nvcr/issues/290):
install once, run offline, accelerate when available. By user direction on
2026-11-23, its portable codec-pack and offline-product epic (#261) goes ahead
of C12 phase 3 and C13; see [Next priority](#next-priority-nvcr-v2-program).
By user direction on 2026-12-23, closing DCVC-RT's gap to upstream (C16) goes
ahead of #261. By user direction on 2026-12-24, making NVCR fit to stream live (C17)
follows C16, with speed and bit rate first. By user direction on
2026-12-25, sending the units is not part of NVCR but of a streaming layer above it
([Where NVCR ends](docs/architecture.md#where-nvcr-ends)).

## Completed runtime foundations

- C++20 `Frame`, `Packet`, `Runtime`, session, error, statistics, and reset/
  flush contracts.
- Codec descriptors, adapter boundary, provider API, static registry, and
  provider-mediated `RuntimeServices`.
- Artifact descriptors, catalog parsing, resolver ranking, version/digest/
  license checks, and target compatibility classes.
- Bounded `NVAU` v1 and experimental sectioned `NVAU` v2 parsing/serialization.
- Deterministic test codec and CPU provider for conformance fixtures.
- CLI, CMake package, native installer, Docker/Compose surfaces, and evidence
  generation tooling.

## Current supported end-to-end integration

```text
DCVC-RT codec adapter -> TensorRT FP16 provider -> Linux/NVIDIA targets
```

The production boundary assigns GOP/reference semantics, native entropy coding,
codec-private payload syntax, and reference meaning to the registered DCVC-RT
adapter. The registered TensorRT provider session owns target-local plans,
device storage, execution, synchronization, and provider errors. The remaining
`TensorRTBackend` is a private composition facade, not the provider factory. The
completed staged extraction is documented in
[the provider-boundary RFC](docs/provider-boundary-v2.md).

The deterministic test codec and CPU provider are conformance fixtures. They do
not count as additional production codecs/providers or performance baselines.

## Current work

| Area | Status | Remaining gate |
|---|---|---|
| Runtime and stream contracts | Implemented. Since 2026-12-23 DCVC-RT writes predicted frames as compact units and the CLI writes `NVCS` version 2, 6 to 7 bytes of framing instead of 92. Files and units from 1.7.0 still decode with identical pictures; 1.7.0 rejects the new ones ([evidence](evidence/compact-framing-rtx4070-20261223.md)). Applications read and write `.nvcr` files with the library's own reader and writer, which no longer sit in the CLI | Maintain parser, reset, flush, delayed-output, and I/P coverage, and decoding of 1.7.0 streams. Open: compact units for DCVC-UF and MLVC |
| TensorRT provider path | v2 extraction complete through B7 | Maintain the accepted ownership, byte, lifecycle, target, and performance gates; a second provider remains separate |
| ONNX Runtime provider path | Experimental (C8) | CPU self-conformance and TensorRT regression pass. QNN HTP self-conformance passes on a Galaxy S25 (C9). Open: the CUDA execution provider, QNN measurements, and a stream-level provider identity so a mismatched decoder fails instead of reconstructing wrong frames (a stream change requiring separate approval) |
| CUDA provider path | Experimental, since 2026-12-24 | The `cuda` provider runs `nvcr.fx.v1` for DCVC-RT and DCVC-UF on NVCR's own kernels, without TensorRT. A build with it alone (`NVCR_ENABLE_CUDA`) needs only an NVIDIA driver, and [one directory per codec](docs/spec/cuda-bundle.md) serves every picture size. On an RTX 4070 its streams and pictures equal the TensorRT provider's ([evidence](evidence/cuda-provider-rtx4070-20261224.md)). The release package `linux-x86_64-cuda` and `install.sh --provider cuda` install it with one download per codec; a clean container with only the driver runs both codecs at three sizes ([evidence](evidence/cuda-package-rtx4070-20261224.md)). The host sleeps while the GPU works, which frees most of a processor core ([evidence](evidence/host-time-rtx4070-20261225.md)). Since 2026-12-28 it also runs native DCVC-RT from the same directory, with the streams of the TensorRT provider's FP16 programs ([evidence](evidence/cuda-native-dcvcrt-rtx4070-20261228.md)), and native DCVC-UF with one more model file, published in `engine-assets-cuda-native` ([evidence](evidence/cuda-native-dcvcuf-rtx4070-20261228.md)). The model files are published as [`engine-assets-cuda`](https://github.com/0elghati/nvcr/releases/tag/engine-assets-cuda). A Jetson Orin Nano Super runs the same files with the package `linux-aarch64-cuda`, and gives the same pictures as an RTX 4070 ([evidence](evidence/cuda-provider-orin-20261226.md)). Open: the first release with both packages, other GPUs from Ampere on, FFmpeg in the Jetson package, streams exchanged with ONNX Runtime CPU |
| MLVC codec | Experimental (C10) | Upstream-runtime parity passes on x86 ONNX Runtime CPU. Runs on a Galaxy S25 NPU at about 300 fps (640x360); cross-target drift measured. Open: arm64 parity, DCVC-RT burst mode, ONNX Runtime CUDA, the standard MLVC model, NHWC bundles and encoder rate control; see the [MLVC integration](docs/mlvc-integration.md) |
| MLVC TensorRT path | Phases 0-1 complete, phase 2 partial; phase 3 deferred behind C13 by user direction 2026-11-07 (C12) | Phases 0-1 pass on an RTX 5060 Laptop (TensorRT 10.9): all four MLVC-S canvases build and run from an SM 12.0 engine bundle, streams decode in both directions with ONNX Runtime CPU, and the bundle installs through `nvcr-artifacts install --backend mlvc` from its own `engine-assets-mlvc` release (published 2026-11-05). Profiles `s-perceptual` (MLVC-S, libmlvc's bundle), `perceptual` and `psnr` (standard MLVC, NVCR exports from the public checkpoints) run on TensorRT and ONNX Runtime CPU. Diagnostic steady rates 160-645 fps. Open: the controlled speed protocol, pinned zero-copy and per-frame allocation costs, other GPUs; see the [C12 evidence](evidence/phase-c12-mlvc-tensorrt-20261104.md) |
| DCVC-UF qualification | Deferred behind v2 #261 by user direction 2026-11-23 (C13, prioritized 2026-11-07) | Native fused (C7) and TensorRT (C11 phases 0-4) paths run; encoder/decoder reconstruction identity (C11 G1) passes on both paths 2026-11-07. cross-path and RTX 4070 ↔ RTX 5060 decode of identical bytes decodes bit-exactly or fails cleanly 2026-11-08 (none bit-exact across paths or GPUs), but upstream decodes NVCR TensorRT and other-GPU streams to wrong frames (G4). Since 2026-12-24 native encoding refuses the picture sizes at which TensorRT's plans for engines above CIF do not repeat their results ([evidence](evidence/dcvcuf-native-picture-size-rtx4070-20261224.md)). Open: plans that do repeat there, the upstream README recipe (C7 gate 2), 4K feasibility, engine-bundle packaging (C7 gate 3) and process-level speed. See C13 |
| Binary and container packaging | Implemented | The engine-bundle packager now carries the NVCR and upstream notices inside the installed bundle; republish existing catalog archives and verify manifests/digests before the release gate. Complete provenance, clean-package, and version-first container-tag checks |
| Public documentation and onboarding | Implemented | Keep the project identity, contributions, reference comparisons, latest-release examples, and platform workflows current |
| CLI and artifact-client build identity | Implemented | Keep `version.txt`, build metadata, both version commands, citation metadata, and package checks consistent |
| Linux container GPU injection | Follow-up | Validate and document configured `nvidia` runtime, Docker `--gpus`, and CDI paths across supported Docker and NVIDIA Container Toolkit versions |
| Exact-target artifacts | In progress | RTX 3050 Laptop TensorRT 10.9.0/CUDA runtime 12080: all six exact bundles published with verified remote digests after 84 independent warning-free plan loads and dimension-matched I/P round trips. Fresh catalog QCIF installation and downloaded-bundle round trip pass with identical stream/reconstruction hashes. See [publication evidence](evidence/rtx3050-trt109-local-20261012/summary.md). Produce current warning-free profile sets and target-local evidence for remaining targets |
| Reproducible evaluation | Matched measurements complete | Process throughput is the primary comparison; codec-interval measurements are reported separately. See the [result inventory](results/README.md) for coverage and retained records. The RTX 4070 matched campaign predates the current stricter preflight gate: it was captured under a forked/unpinned reference source and without a matched smoke. Rerun with a clean pinned reference and a passing matched smoke before further publication claims |
| Compatibility classes | Experimental | Compare against complete exact baselines |
| Cross-target decode (issue #216) | In progress (C14) | Native streams decode only on the encoding target and fail cleanly elsewhere with `malformed_bitstream`. Streams encoded with `--numerics nvcr.intconv.v1` decode bit-identically, I- and P-frames, across TensorRT (RTX 4070) and ONNX Runtime CPU, at no BD-rate cost against FP32 (-0.089%; FP16 path +0.064%) but at about 37% of native 1080p decode speed. Under `nvcr.fx.v1`, TensorRT and ONNX Runtime CPU decoders keep a state bit-identical to the encoder's, and 1080p decode runs at 29.4 fps against 47.6 native at +0.16% BD-rate. Since 2026-12-24 the exact stages run on NVCR's own CUDA kernels in every build, without TensorRT plans: 1080p at 60 fps encode and 58 decode, with the same bits ([evidence](evidence/fx-cuda-programs-rtx4070-20261224.md)). DCVC-UF HT-S runs under `nvcr.fx.v1` too: TensorRT and ONNX Runtime CPU decoders keep the encoder's state, 1080p decode at 60.2 fps against 90.9 native, at -1.5 % to -1.8 % BD-rate against native. RTX 4070 bundles with fx plans for every registered resolution, both codecs, pass stage conformance and a packaging round trip ([fx bundle evidence](evidence/fx-engine-bundles-rtx4070-20261116.md)). All are published; DCVC-UF's other five sizes passed the admission gate 2026-12-24 ([evidence](evidence/dcvcuf-engines-rtx4070-20261224.md)). Open: RTX 4070 to RTX 5060, QNN; see the capability matrices for [DCVC-RT](docs/compatibility.md#dcvc-rt-capability-matrix) and [DCVC-UF](docs/compatibility.md#dcvc-uf-capability-matrix) |
| Public C++ API/ABI | Release policy adopted | Preserve public API compatibility in patch and minor releases; require a major release for breaking changes. Rebuild applications when upgrading; cross-release ABI compatibility is not guaranteed. |
| v2 version and identity contracts | Inventory complete in issue #278 | Use the [contract inventory](docs/version-contract-inventory.md) before changing public APIs, stream bytes, codec payloads, model identity, numerics, or artifact schemas. The follow-up design must replace defaults and duplicate fields with contracts declared and enforced at their owning boundaries. |
| v2 capability admission | Vocabulary and non-production prototype complete in issue #279 | Keep [codec requirements, provider capabilities, artifact validation, workload requirements, and conformance evidence](docs/spec/capability-vocabulary-v1.md) separate. Production admission remains unchanged until the examples and structured incompatibility contract are accepted. |

## Active priority: energy efficiency

[#364](https://github.com/0elghati/nvcr/issues/364) lowers the energy per picture of
DCVC-RT and DCVC-UF. Starting point, NVCR 1.14.0 at 1080p on an RTX 4070, GPU board
and CPU package: 2.31 J to encode and 2.56 J to decode a picture with DCVC-RT, 1.07 J
and 1.54 J with DCVC-UF ([data](https://doi.org/10.5281/zenodo.25797376)).

| Issue | Scope | Status |
|---|---|---|
| #365 | Energy per stage, power limits, pacing, the two speeds at QP 63 | Started 2027-01-01: time per stage is reported for both codecs, and the energy baseline repeats the published figures. The 200 W limit was reached in every 970-frame run, encoding and decoding. It decides the order of the rest |
| #366 | GPU energy of the networks | Open |
| #367 | Copies between CPU and GPU | Started 2027-01-01. DCVC-UF copies a decoded picture only when it is taken: 141 to 160 frames/s at 1080p on an RTX 4070, same pictures. Large copies then run beside the kernels, on any GPU that can do both at once: another 4 % for DCVC-UF and 2 % for DCVC-RT decoding. Native DCVC-UF keeps its features as halves between stages. Energy per frame against 1.14.0, quick check (one clip, 1080p, QP 42, start-up included): DCVC-UF decoding -14 % native and -2.5 % exact, encoding -7.5 % and -2 %; DCVC-RT decoding about -2 % and -1 %, native encoding -6 %: its input pictures come from pinned memory, so the processor no longer spins until the GPU reads them. Left: the symbols of the DCVC-RT decoder |
| #368 | Entropy coding, same bytes | Measured 2027-01-01: the coder and the work around it take about 1 to 3 % of the energy, which bounds any gain here, a GPU decoder included. Passing over stretches without a coded element saved 0 to 1 %, within the noise, and was not kept. The two speeds of DCVC-RT decoding (#365) came from its two decoders sharing a cache line in some runs: at QP 52, 7 of 12 runs had 87 instead of 92 frames/s; at QP 63, 81 instead of 91 and 13 % more energy; none at QP 32 and below. They no longer share one |
| #369 | Start-up energy | Started 2027-01-01: the model files are verified while CUDA starts, and uploaded from the file cache without a copy. A run of 9 frames, native 1080p on an RTX 4070, takes 0.39 instead of 0.57 to 0.68 s and, with the savings of #367, 17 to 32 % less energy than 1.14.0 (quick check). Damaged, cut and missing files are still refused. Loading only the networks an operation needs is not worth it: encoder and decoder share most of them, and a DCVC-UF decoder would upload 36 of 254 MB less, about 3 of 380 ms. Starting and ending CUDA alone takes 14 J and 0.19 s, so many clips in one process save more |
| #370 | Parallel bitstream, for a later version that may break compatibility | Waits for #367 and #368 |

Until #370, streams stay byte-identical and decoded pictures do not change. Each change
has its energy per picture and speed measured against the build before it. The
milestone is complete when #365 to #369 meet their own conditions.

## Next priority: NVCR v2 program

The [v2 program (#290)](https://github.com/0elghati/nvcr/issues/290) turns the
v1 runtime into a product a new user can install, run offline, and accelerate
without managing model files or hardware-specific engines. It reuses the
completed provider boundary, codec sessions, NVAU, and artifact work below; it
is not a rewrite.

| Epic | Scope | Status |
|---|---|---|
| #260 | Version axes, capability negotiation, diagnostics | Inventory (#278) and capability vocabulary (#279) complete |
| #261 | Portable codec packs and disconnected first use | Resumes after C16 (user direction 2026-12-23). First pack: DCVC-RT under `nvcr.fx.v1` on ONNX Runtime CPU ([portable-pack record](docs/portable-pack-selection.md), revised after the #287 decision). Critical path: #294, making the CPU fx executor usable. Tiled kernels are bit-identical to the reference and decode a 176x144 P frame's exact stages 37× faster, in 0.16 s, and a 640x360 P frame's in 0.60 s (diagnostic, on battery; [evidence](evidence/issue-294-fx-cpu-executor-20261123.md)). The gemm inner loop is the remaining limit, and the throughput floor is not yet declared. Then #268, the pack schema and proof. #281, the disconnected first-run check, exists for the x86_64 TensorRT package: `scripts/first_run_acceptance.py` installs it in a clean container, runs the README quick start, cuts the network and uses it again ([evidence](evidence/first-run-acceptance-rtx4070-20261224.md)). A portable CPU package and Jetson are not covered yet. The `cuda` provider's [directory](docs/spec/cuda-bundle.md) already holds a codec's programs once for all sizes and GPUs; #268 decides how it relates to the pack |
| #262 | Replaceable providers and progressive acceleration | Open; #282 provider-seam audit can run in parallel |
| #263 | Capability registry, OCI evaluation, verified cache | OCI tested on localhost 2026-12-24 by user direction (#284, [evidence](evidence/oci-prototype-20261224.md)): it works, but its gain is in TensorRT bundles, not in one model directory per codec. Recommendation: stay with GitHub Releases ([strategy](docs/artifact-registry-strategy.md)); the user's decision and a hosted test are open. The rest waits for measured pack layouts from #261 |
| #264 | Stateful conformance, NVAU v2, interoperability profiles | #287 core decision by user 2026-11-23: a supported path must be `exact` (state, entropy decisions and latents bit-identical; displayed pictures within one code value). `native` and bounded-quality paths stay experimental. The ADR, stream identification and conformance thresholds remain open |
| #265 | FFmpeg integration and support promotion | Started 2026-12-23 by user direction. The C interface FFmpeg will call, `nvcr/nvcr_c.h`, is in place: a C program encodes and decodes DCVC-RT on an RTX 4070 with output byte-identical to the CLI's, native and `nvcr.fx.v1`. The experimental `libnvcr` encoder and decoder for FFmpeg 8.1.2 store DCVC-RT, DCVC-UF and MLVC in Matroska ([guide and mapping](docs/ffmpeg.md); evidence for [DCVC-RT](evidence/ffmpeg-matroska-rtx4070-20261223.md) and for [DCVC-UF and MLVC](evidence/ffmpeg-dcvcuf-mlvc-rtx4070-20261224.md)): pictures equal the CLI's, and timestamps, seeking, flush, drain, reuse, and damaged input pass on an RTX 4070. The `linux-x86_64-cuda` package has this FFmpeg as `nvcr-ffmpeg`, so that installing it takes one command and no compiler, and CI runs the FFmpeg tests on the unpacked package for DCVC-RT and DCVC-UF ([evidence](evidence/ffmpeg-package-rtx4070-20261225.md)). Exact [DCVC-RT](docs/spec/dcvc-rt-v1.md), FFmpeg's default, and exact [DCVC-UF](docs/spec/dcvc-uf-v1.md) have a frozen format that CI guards with stored streams ([evidence](evidence/stable-dcvcuf-format-rtx4070-20261225.md)). Next: the cross-codec benchmark. A Docker image is no longer needed for an easy install. MP4 and support promotion stay open |

#261 exits when a complete installation contains the runtime, one portable
provider, one complete portable codec pack, and diagnostics, and a clean
disconnected machine completes a documented encode/decode path. Evidence goes
in the issue's linked evidence package, not in this file.

Note: "v2" in `docs/provider-boundary-v2.md` and the Phase B table below names
the completed provider-boundary migration, and "NVAU v2" names a wire format.
Neither is the #290 program.

## Provider-boundary migration (Phase B, complete)

The long-term direction is recorded in [the NVCR vision](docs/NVCR_VISION.md).
The cross-cutting [version and identity inventory](docs/version-contract-inventory.md)
separates product, API, stream, codec, model, numerics, and artifact-schema
contracts before any v2 migration assigns new values or changes public bytes.
The [capability vocabulary](docs/spec/capability-vocabulary-v1.md) derives
admission fields and failure reporting from current DCVC-RT, MLVC, TensorRT,
ONNX Runtime CPU, and QNN evidence without changing production selection.
The table below is the execution record for the completed provider-boundary migration.

| Sequence | Work item | Status | Exit evidence |
|---|---|---|---|
| A | Baseline coherence | Complete in [PR #145](https://github.com/0elghati/nvcr/pull/145) | Version, status, metadata, and baseline tests agree |
| B0 | Production-path discovery and boundary RFC | Complete in [PR #145](https://github.com/0elghati/nvcr/pull/145) | Live source path traced; ownership, alternatives, migration, and gates documented |
| B1 | Vision and execution governance | Recorded | Vision tracked; roadmap and RFC cross-linked; performance acceptance remains explicit per migration |
| B2 | Provider-session contracts and deterministic fixtures | Complete in [PR #148](https://github.com/0elghati/nvcr/pull/148) | Experimental contracts and deterministic tests cover ownership, bounds, dependencies, completion, reset, and errors without switching production |
| B3 | Pre-refactor target baseline | Complete; recorded comparisons accepted 2026-09-13 | Exact inputs and bundles, per-run values, variance, copies/synchronization, peak memory, context policy, and accepted comparisons recorded |
| B4 | TensorRT execution session behind the facade | Complete; measured regression accepted 2026-09-13 | Engine/context, binding, allocation, stream/event, graph-cache, and enqueue ownership moved behind the session contract while bundle validation and context policy remain intact |
| B5 | I-frame codec orchestration | Complete; measured regression accepted 2026-09-13 | DCVC-RT owns stage order, quantization, entropy, and payload assembly with byte and reconstructed-frame parity |
| B6 | P-frame state and orchestration | Complete; measured regression accepted 2026-09-13 | DCVC-RT owns reference semantics; GOP, reset, flush, repeated-session, and malformed-input gates pass |
| B7 | Production construction cleanup | Complete; gates pass 2026-09-14 | Registered adapter and provider-session factories select both IDs; direct generic-runtime registration, component factory, and unused production stub are removed |

B2 was completed in PR #148. Its clean CPU Release build, test, install,
sanitizer, and TensorRT Release target gates passed. B3 was captured before
TensorRT extraction began in B4. A second provider, a second codec, FFmpeg, and
stream changes remain separate approved work.

B3 recording now retains raw clean samples, per-profile and pooled summaries,
provider copy/synchronization counters, context policy, peak memory, and bounded
CUDA graph-cache behavior. The RTX 4070 baseline and B4 comparison are recorded
in [the B4 performance evidence](evidence/vision-b4-rtx4070-20260911.md).
The recorded B4-B6 regression results were explicitly accepted on 2026-09-13.
This approval is specific to those measured changes and is not a reusable limit.

B4 was explicitly reprioritized before the recorded measurements were accepted.
The private TensorRT execution session now implements the experimental
provider-session contract and owns bundle/stage loading, runtime and contexts,
opaque buffers, stream/events, dependencies/completions, graph caching, enqueue,
and provider profiling. `TensorRTBackend` remains its only production caller and
continues to own codec sequencing, entropy, payload, and reference meaning. The
clean CPU Release and install, sanitizer and bounded fuzz, TensorRT Release,
TensorRT non-GPU, all six exact-profile GPU, pinned Python/native golden, and
B3/B4 byte and reconstruction parity gates pass. The retained 65-frame GOP-8
fixture produced identical full-stream and decoded-YUV hashes across B3 and B4.
See [the B4 closure evidence](evidence/vision-b4-closure-rtx4070-20260913.md).
Relative to B3, pooled B4 encode throughput changed by -0.294% for normal I/P
and -0.640% for all-intra, while decode improved by 1.206% and 0.426%. Peak
device memory and all provider copy/synchronization, context-policy, and
graph-cache records are unchanged. The recorded B4 result was explicitly
accepted on 2026-09-13, completing B4.

B5 was explicitly started before the B3/B4 result was accepted. The DCVC-RT
codec-side `IntraOrchestration` now owns named I-frame stage selection, I-frame
CDF and quantization assets, rANS session state, and NVI1 payload parsing and
assembly. TensorRT continues to own device buffers, CUDA transforms, stage
submission, transfers, synchronization, and profiling. Clean CPU Release/install,
sanitizer/fuzz, TensorRT Release, all six exact-profile GPU
contracts and I/P round trips, and the pinned Python/native golden pass. A
65-frame GOP-8 comparison against B4 produced identical complete `.nvcr` and
decoded-YUV hashes. The matched five-profile result records +0.044% pooled I/P
encode, +0.364% pooled I/P decode, +0.827% pooled all-intra encode, and +1.430%
pooled all-intra decode. Provider counters and peak device memory are unchanged.
See [the B5 evidence](evidence/vision-b5-rtx4070-20260913.md). The recorded B5
result was explicitly accepted on 2026-09-13, completing B5.

B6 was explicitly started on top of B5. The codec-side
`PredictedOrchestration` now owns named P-frame stage selection, effective QP and
reference choice, P-frame CDF and quantization assets, rANS state, and NVP1
parsing and assembly. Codec-side `ReferenceState` owns feature availability
and reference generation/index meaning. TensorRT continues to own provider
buffers, CUDA transforms, stage submission, transfers, synchronization, and
profiling. Clean CPU Release/install, sanitizer/fuzz, TensorRT Release, all six
exact-profile GPU contracts and I/P round trips, the
pinned golden, and the 65-frame GOP-8 byte/reconstruction parity gates pass.
Relative to B5, matched pooled throughput changed by +0.045% I/P encode,
-0.160% I/P decode, -0.019% all-intra encode, and -0.360% all-intra decode.
Payloads, quality, provider counters, engine/input identities, and peak device
memory are unchanged. See
[the B6 evidence](evidence/vision-b6-rtx4070-20260913.md). The recorded B6
result was explicitly accepted on 2026-09-13, completing B6.

B7 was completed on top of B6. `RuntimeConfiguration` now carries explicit
codec and provider IDs, and `Runtime::create(configuration)` resolves both the
registered codec adapter and provider-session factories. The CLI uses this
path. The DCVC-RT entry has a real adapter factory, the TensorRT entry creates
the real `TensorRTExecutionSession`, and generic runtime code no longer
registers DCVC-RT directly. The production-only `component_factory`, unused
TensorRT `IExecutionProvider::load` stub, and test-only component shim were
removed after their last callers.

Clean CPU Release/install, sanitizer/fuzz, clean TensorRT Release, all six
exact-profile GPU contracts and I/P round trips, the pinned golden, and the
65-frame GOP-8 byte/reconstruction parity gates pass. The matched five-profile
normal-I/P result changed pooled encode throughput by -0.038% and decode by
+0.019% relative to B6; the worst per-profile decrease is -0.204%, and peak
device memory remains 2,244 MiB. See
[the B7 evidence](evidence/vision-b7-rtx4070-20260914.md). B7 completes the
staged Phase B execution-boundary migration.

## Phase C — Cross-codec runtime ownership

Phase C executes the existing multi-codec direction in
[`docs/NVCR_VISION.md`](docs/NVCR_VISION.md). The source-grounded requirements
and gap classifications are recorded in
[`docs/cross-codec-requirements.md`](docs/cross-codec-requirements.md).

| Sequence | Work item | Status | Exit evidence |
|---|---|---|---|
| C0 | Cross-codec requirements audit | Complete 2026-09-14 | DCVC-RT, MLVC, and DCVC-UF requirements, current NVCR gaps, exact upstream revisions, and next-step decisions recorded |
| C1 | Codec-runtime ownership cleanup | Complete 2026-09-14 | Registered DCVC-RT sessions own sequence policy, state, output queues, and codec-specific AU handling; the 65-frame GOP-8 stream and reconstruction match the B7 hashes |
| C2 | Buffered/delayed-output lifecycle | Complete 2026-09-14 | Registered eight-input/one-packet and one-packet/eight-frame fixture passes full/short drain, reset, reuse, repeated-session, and independent-direction checks |
| C3 | Configuration ownership split | Complete 2026-09-14 | Runtime, codec, provider, artifact-selection, and stream-policy scopes are distinct while existing CLI/config keys and validation behavior remain intact |
| C4 | Grouped-AU timing prototype | Complete 2026-09-14 | A registered grouped codec preserves distinct non-uniform frame timestamps across the serialized `PacketIO` boundary without a chunk API or NVAU change; see [the C4 evidence](evidence/phase-c4-grouped-au-timing-20260914.md) |
| C5 | MLVC reference/export feasibility | Complete; strict reference-consistency target failed 2026-09-14 | The pinned MLVC-S/default generic FP16 ONNX/ORT-CUDA pair exceeded the predeclared PSNR and BPP limits against the PyTorch CPU reference; see [the C5 evidence](evidence/phase-c5-mlvc-reference-export-20260914.md) |
| C6 | MLVC CUDA equivalence diagnosis | Complete; tested reference-interchange path rejected 2026-09-14 | FP16 encoder raw symbols diverged before entropy coding, so the tested pair is not byte/payload interchangeable with the reference path; see [the C6 evidence](evidence/phase-c6-mlvc-cuda-equivalence-20260914.md) |
| C6.5 | Generic CLI session driving | Complete 2026-09-15 | Encode/decode use session send, full receive drain, directional flush, and final drain through the same driver exercised by the grouped fixture; see [the C6.5 evidence](evidence/phase-c6-5-cli-session-driver-20260915.md) |
| C6.6 | Session send/receive contract clarification | Complete 2026-09-15 | Send success consumes input, receive-side `try_again` reports delayed readiness, and a registered multi-input decoder fixture proves order, timestamps, flush/drain, and reset/reuse without changing production behavior; see [the C6.6 evidence](evidence/phase-c6-6-session-contract-20260915.md) |
| C6.7 | Current-main rebase and minor-release compatibility | Complete 2026-10-26 with documented GPU-contention exception | The twelve-commit `main-advanced` stack is rebased onto v1.0.8 and the public 1.0 source seams are retained. CPU, install-consumer, sanitizer/fuzz, TensorRT non-GPU, available-profile GPU, pinned-golden, and byte-parity gates pass; two 1080p tests were omitted because they could not coexist with the active GPU workload. See [the C6.7 evidence](evidence/main-advanced-rebase-vetting-20261026.md) |
| C7 | DCVC-UF fused-operator feasibility | Working opt-in native CLI; validation open 2026-11-02 | Pinned DMCI and HT-S fused sources now build into NVCR without a Python ABI dependency. The registered dcvc-uf adapter owns I/eight-frame/tail/timestamp/reset lifecycle and the registered dcvcuf-upstream-cuda provider owns weights, CUDA execution, and reference state. Streams and decoded frames are byte-identical to pinned upstream test_video.py on 300 QCIF and 500 BasketballDrive 1080p frames; 1080p RTX 4070 throughput is 51.6/43.8 process FPS and 157 to 160/135.1 codec FPS (encode/decode). Provider decision taken 2026-11-02 (TensorRT port, C11). Remaining gates moved to C13 on 2026-11-07: upstream README recipe options (which save 2-56% bits at nearly equal PSNR on the C11 reference set) and packaging/clean release gates. See [the C7 evidence](evidence/phase-c7-dcvcuf-export-20261031.md) |
| C8 | Second provider: ONNX Runtime | Exit gates pass 2026-11-01 on the CPU execution provider; not yet merged. Prioritized ahead of C7 on 2026-11-01. Host transforms match the CUDA kernels with zero differences, all six exact-profile TensorRT suites pass, and TensorRT streams are byte-identical to `main`. Cross-provider streams decode without error to wrong frames; see [the C8 evidence](evidence/phase-c8-onnxruntime-provider-20261101.md) | DCVC-RT runs through a provider-neutral host backend whose transforms match the CUDA kernels; an ONNX Runtime session passes I/P self-conformance (encoder and decoder reconstructions identical), determinism, reset/reuse, and lifecycle gates on the exported bundle; TensorRT build and byte parity are unchanged; cross-provider comparison against TensorRT is reported separately |
| C9 | Snapdragon edge target through ONNX Runtime QNN | In progress on Galaxy S25 (SM8750, Hexagon v79). The arm64 build, the strict NPU placement gate (no CPU fallback), on-device QNN self-conformance, and a 65-frame CLI encode/decode at 176x144 pass. A diagnostic NPU sweep gives 22.7/30.7 fps encode/decode at QCIF, 8.8/10.7 at CIF and 4.0/4.9 at 360p. Open: QNN context artifacts (graphs compile on every launch), 540p and above, the CPU baseline, and a controlled measurement; see [the C9 evidence](evidence/phase-c9-snapdragon-qnn-20261101.md) | ARM64 build, static-shape QNN context artifacts per profile and SoC/QAIRT version, an NPU partition-coverage gate, and on-device self-conformance and measurements |
| C10 | MLVC codec through ONNX Runtime | Experimental; upstream-runtime parity passes 2026-11-02 on ONNX Runtime 1.26.0 CPU. Prioritized by user direction on 2026-11-02. Microsoft's published libmlvc MLVC-S bundles (generic and qualcomm) run unchanged. Every NVCR record equals the record from MLVC's own conversion runtime, and decoded YUV is byte-identical across six cases: LTR recovery, I-period override, transposed canvas, edge padding, the qualcomm graph on CPU, and a rate-controlled stream with dropped frames. DCVC-RT ONNX Runtime streams are byte-identical to `main`. On 2026-11-03 both parts ran on a Galaxy S25 NPU through `onnxruntime-qnn` with CPU fallback disabled, and streams decoded across NPU, phone CPU and x86 CPU with bounded drift that recovers at LTR recovery; the phone CPU does not reproduce the x86 references, so parity holds on x86 only. On the S25 with MLVC's QNN settings and the compiled-graph cache, 640x360 runs at about 300 fps encode and decode after a 0.35 s cached setup, and 960x540 at 111–138 fps. DCVC-RT keeps ONNX Runtime's QNN defaults and reproduces its C9 digests with the cache. Open: arm64 parity, DCVC-RT burst mode, ONNX Runtime CUDA, the standard MLVC model, NHWC bundles and encoder rate control; see the [C10 evidence](evidence/phase-c10-mlvc-codec-20261102.md) | Byte-identical records and reconstructions against MLVC's conversion runtime for the same bundle and execution provider; reset, malformed-unit and sanitizer gates; DCVC-RT unchanged; QNN device gate as documented in the integration guide |
| C11 | DCVC-UF on the TensorRT provider | Phases 0-4 complete 2026-11-03: references and gates, codec-agnostic TensorRT session, 20 FP16 plans, glue kernels bit-identical to upstream, and an end-to-end TensorRT execution path passing the 1080p G3 gate on the reference set (max 0.011 dB PSNR-Y, 0.23% bits, BD-rate within 0.03%) at about 71% of the fused path's speed (112/89 vs 158/123 fps at 1080p). G2 has no recorded run; G2 and G4 moved to C13 on 2026-11-07. G1 passes 2026-11-07 under C13 on both paths: encoder-internal reconstruction and HT-S state equal the decoder's byte for byte on all 32 sequence/QP/path cases ([G1 evidence](evidence/phase-c11-dcvcuf-tensorrt-20261102.md#g1-encoder-internal-reconstruction-equals-decoder-output--2026-11-07)) | Port DCVC-UF from the second fused-CUDA provider to the existing TensorRT provider while staying as close as possible to pinned upstream test_video.py. Phases: 0 reference vectors and gates; 1 codec-agnostic TensorRT session (stage contracts validated against engines) with DCVC-RT byte parity; 2 per-stage ONNX/TensorRT export; 3 codec-local glue kernels; 4 adapter path, engine bundle, gates and performance. See [the C11 evidence](evidence/phase-c11-dcvcuf-tensorrt-20261102.md) |
| C12 | MLVC on the TensorRT provider | Phase 3 deferred behind C13 by user direction 2026-11-07; completed phases unchanged. Reprioritized by user 2026-11-04. Phase 0 passes: TensorRT 10.9 parses and builds both parts of all four generic MLVC-S canvases with no unsupported operators. Phase 1 passes: `scripts/backends/mlvc/build_tensorrt_bundle.py` writes an `nvcr.engine-bundle.v2` bundle (the unchanged ONNX bundle plus eight FP16 plans), MLVC loads it through the codec-neutral TensorRT session, and `nvcr-artifacts` validates, packages, catalogs and installs it as backend `mlvc` on a separate rolling release, with profiles `s-perceptual`, `perceptual` and `psnr` (the standard models exported by `scripts/backends/mlvc/export_onnx_bundle.sh`; MLVC-S psnr not exported). Phase 2 partial: on 65 frames at 176x144, 640x360 and 960x540, both providers' streams decode on both providers; quality and size match within 0.2 dB and 0.2%; decoder drift reaches 57/44/39 dB Y by frame 63 and recovers at the LTR recovery. No pinned upstream reference comparison yet. Phase 3 open: diagnostic steady rates are 160-555 fps encode and 174-645 fps decode against 6.5-67 fps on ONNX Runtime CPU, outside the performance protocol. See the [C12 evidence](evidence/phase-c12-mlvc-tensorrt-20261104.md) | Phase 0: parser/operator feasibility. Phase 1: target-local engine bundle through the TensorRT provider, catalog admission. Phase 2: stream behavior and reconstruction against ONNX Runtime CPU vectors. Phase 3: controlled throughput comparison. Preserve CPU/QNN behavior; do not claim cross-provider compatibility or production support before evidence passes. C11 G4 moved to C13. |
| C13 | DCVC-UF qualification | Deferred behind v2 #261 by user direction 2026-11-23; completed gates unchanged. Prioritized by user 2026-11-07 ahead of C12 phase 3. Started with tracking reconciliation (DCVC-UF issues #183-#205 and PR #213). **G1 passes 2026-11-07** on an RTX 4070, fused and TensorRT separately: 15,520 frames and 7,936 HT-S state tensors identical between encoder and decoder on the four C11 sequences at QPs 0/21/42/63 (full lengths, 7-18 feature-memory resets, 3- or 7-frame tails); harness streams and decoded YUV equal the production CLI's; the partly-filled-group reset and drain checks pass on both paths ([G1 evidence](evidence/phase-c11-dcvcuf-tensorrt-20261102.md#g1-encoder-internal-reconstruction-equals-decoder-output--2026-11-07)). Found outside G1: the TensorRT 1080p bundle's spatial-prior plans are nondeterministic at the QCIF latent size, so Akiyo QCIF on that bundle fails to decode with `malformed_bitstream`; since 2026-12-24 native encoding refuses such sizes, up to 640x360 on the 540p to 1080p engines ([evidence](evidence/dcvcuf-native-picture-size-rtx4070-20261224.md)). **Cross-decode 2026-11-08 (RTX 4070 and RTX 5060 Laptop):** UF rANS decoding is now bounded with an end-of-stream state check on both paths (before, cross-path decodes wrote 17-25 wrong frames silently and the fused path aborted the process); every NVCR decoder pair on BasketballDrive 1080p and Akiyo QCIF at QPs 21/42 (100 frames, 3 feature-memory resets) decodes bit-exactly on its own path and GPU or fails cleanly at the intra frame with no frame written, in both directions between the RTX 4070 and the RTX 5060 (no cross-path or cross-GPU pair is bit-exact); the first divergent entropy index is always in intra step 0 (`i_hyper_decoder` scales, ±1); ASan/UBSan pass on truncated and corrupted streams; DCVC-RT and MLVC stay byte-identical to `main`. G4: pinned upstream decodes NVCR fused streams from the same GPU bit-exactly but completes NVCR TensorRT streams and other-GPU streams with wrong frames (no desynchronization check upstream), so G4 does not meet the pass rule. The 1080p bundle's six spatial-prior plans are nondeterministic at the QCIF latent on both GPUs ([cross-decode evidence](evidence/phase-c11-dcvcuf-tensorrt-20261102.md#cross-decode-of-identical-bytes-c13-c11-g4--2026-11-08)). **Keyframe schedule 2026-12-24:** every intra frame now restarts the HT-S schedule, so a repeated intra period keeps its keyframes and memory resets instead of collapsing after the second one; with a single intra frame, upstream's own setting, streams stay byte-identical ([evidence](evidence/dcvcuf-keyframe-schedule-rtx4070-20261224.md)). Approved by the user with [#309](https://github.com/0elghati/nvcr/pull/309); streams with a repeated intra period are exempt from the byte-identity gates. Open: G2, README recipe, 4K, packaging, speed; the QCIF nondeterminism and the G4 upstream result need a decision | Each item is run separately for the native fused (`dcvcuf-upstream-cuda`) and TensorRT paths, names its hardware, and keeps DCVC-RT and MLVC streams byte-identical to `main`. **G1:** the encoder-internal reconstruction is byte-identical to the decoder output on every frame of the four C11 reference sequences at QPs 0/21/42/63 (at least 500 BasketballDrive frames), across a feature-memory reset and the grouped tail; reset and drain with a partly filled eight-frame group emit or discard exactly the pending frames on encoder and decoder, and the next session matches a fresh one (#194); the production CLI is unchanged unless approved. **G2:** UF payload syntax, rANS framing, entropy-parallel and reset signalling unchanged for existing streams, and malformed units rejected, recorded with the cross-decode item. **Cross-decode:** identical `.nvcr` bytes decoded fused to TensorRT, TensorRT to fused, by pinned upstream (C11 G4) and RTX 4070 to RTX 5060 where reachable (1080p BasketballDrive and Akiyo QCIF, QPs 21/42, at least 100 frames with one reset); each pair decodes bit-exactly or fails cleanly (defined error, no out-of-bounds read, no wrong frames written); bit-exactness, first divergent entropy index, PSNR and drift are reported; UF rANS decoding is bounded with an end-of-frame state check, and ASan/UBSan pass on truncated and corrupted streams; the entropy-deciding stages are recorded for #217. **README recipe:** intra period -1, reset interval and skip threshold configurable, with decoder-relevant values carried through an approved stream change; units and decoded YUV byte-identical to pinned upstream at reset 128, skip 0.15 on Akiyo QCIF and BasketballDrive 1080p; existing reset-32/skip-0 streams unchanged byte for byte; bit savings reported. **4K (report-only):** fused and TensorRT at 3840x2160 with the TensorRT profile configurable; limits, GPU and free memory recorded. **Packaging:** a DCVC-UF engine bundle through `nvcr-artifacts` with provenance, target binding, digests and notices; unsupported targets fail before execution; one clean-install round trip. **Speed:** process FPS under `docs/performance.md` with codec interval, group formation and first-output latency reported separately. Not in C13: DCVC-UF exact numerics, ONNX Runtime/QNN (#211), the Low Delay model, Jetson, AMD/MIGraphX |
| C14 | Cross-hardware encode/decode mismatch (issue #216) | Started 2026-11-04. Clean failure complete: the rANS decoder never reads past its input and every frame must end at the encoder's initial rANS state, so a provider or target mismatch fails with `malformed_bitstream` instead of decoding wrong frames; native streams are byte-identical to `main`. Exact numerics implemented 2026-11-05: DCVC-RT declares its ten decoder-side stages normative under `nvcr.intconv.v1` (exact integer convolutions, fixed-order FP32 elsewhere), providers run portable programs from the bundle's `normative/` directory (TensorRT through the CUDA executor, ONNX Runtime CPU through the CPU reference; ONNX Runtime CUDA and QNN refuse before decode), and random-access units carry a 48-byte numerics identity. TensorRT and ONNX Runtime CPU decode each other's exact streams bit-identically over 80-frame GOPs across a reference reset. BD-rate against FP32 over seven 1080p/720p sequences and 96-frame GOPs: -0.089% (FP16 path +0.064%); 8-bit weights on any P-frame module cost +0.10% to +4.2% and were rejected. Stream overhead: about 130 bytes per random-access unit. Speed (diagnostic): 1080p decode 18.4 fps exact against 48.7 fps native (codec interval; 11.5 against 26.7 process FPS, n = 10 each) after a GEMM grid-order fix; the exact path is memory-bound, and FP16 intermediate storage (-9% time, +0.164% BD-rate) was rejected. Publication bundles 2026-11-16: `normative/` programs validated by `nvcr_artifacts.py` and packaged for qcif to 1080p for DCVC-RT and DCVC-UF on the RTX 4070; every fx stage bit-identical to the CPU reference per bundle, archives staged, catalogs not updated ([fx bundle evidence](evidence/fx-engine-bundles-rtx4070-20261116.md)). Exact-path speed 2026-12-24: at 1080p DCVC-RT encodes at 62 and decodes at 59 fps on NVCR's own kernels, which every CUDA build has ([evidence](evidence/fx-cuda-programs-rtx4070-20261224.md)), and DCVC-UF at 141 and 125 fps ([evidence](evidence/fx-dcvcuf-ahead-rtx4070-20261224.md)). Open: the RTX 4070 to RTX 5060 cell, catalog publication, fx on QNN. See the [#216 evidence](evidence/issue-216-cross-hardware-fix-20261104.md) | Mismatches fail before producing frames; capability-matrix cells recorded only from conformance results; streams without the profile unchanged |
| C16 | DCVC-RT's gap to upstream | Started 2026-12-23 by user direction, ahead of #261. NVCR 1.7.0 needs 23 % more bits than pinned upstream for the same quality over five 720p and 1080p sequences, and its steady-state decode is close to Python's. One pull request per cause: I-frame output on the GPU ([#297](https://github.com/0elghati/nvcr/pull/297)), chroma rounding ([#301](https://github.com/0elghati/nvcr/pull/301)), latent skipping ([#302](https://github.com/0elghati/nvcr/pull/302)), compact framing ([#303](https://github.com/0elghati/nvcr/pull/303)), an installer that finds the newest release with the platform's package ([#298](https://github.com/0elghati/nvcr/pull/298)), a Python reference that no longer times a CPU chroma conversion ([#299](https://github.com/0elghati/nvcr/pull/299)) and a rate check before releases ([#300](https://github.com/0elghati/nvcr/pull/300)). With all of them the gap is 1.7 % ([evidence](evidence/dcvcrt-upstream-gap-rtx4070-20261223.md)). All are merged, and the merged result passes the RTX 4070 test suite. By user direction 2026-12-24, speed follows: DCVC-RT's networks run as FP16 GPU programs from one file for every size and every GPU from Ampere on ([format](docs/spec/fp16-pack.md)), twice as fast to encode and 1.7 times to decode at 1080p as the level 5 engines, at the same rate and quality ([evidence](evidence/dcvcrt-fp16-programs-rtx4070-20261224.md)). The target is now the exact profile: `nvcr.fx.v1` stages run on hand-written integer kernels, 2.5 times as fast to encode and 2.1 times to decode at 1080p as before, bit for bit the same ([evidence](evidence/fx-cuda-programs-rtx4070-20261224.md)). DCVC-UF's exact mode and the keyframes of both codecs followed: exact DCVC-UF encodes 2.2 times and decodes 1.9 times as fast as in 1.9.1, faster than native ([evidence](evidence/fx-dcvcuf-ahead-rtx4070-20261224.md)). Exact mode no longer needs TensorRT: the `cuda` provider runs both codecs from one directory of programs each ([evidence](evidence/cuda-provider-rtx4070-20261224.md)). Next: publish those directories and a package without TensorRT, native DCVC-UF in the same way, and faster FP16 products. Open: the matched campaign rerun, the Jetson package missing since 1.0.8, level 5 engines for the GPUs other than the RTX 4070 (adopted for `720p` and `1080p` by user decision 2026-12-24: 9 to 22 % less time per frame on the RTX 4070, but they reject native files written with level 2 engines; [evidence](evidence/dcvcrt-engine-level5-rtx4070-20261224.md)), and engine sharing between sessions. DCVC-RT's `nvcr.fx.v1` chroma rounding ([#336](https://github.com/0elghati/nvcr/pull/336)) and latent skipping ([#337](https://github.com/0elghati/nvcr/pull/337)) needed no new exact programs and save 4.7 % of the bits ([evidence](evidence/exact-bits-and-live-rtx4070-20261224.md)) | Complete-file BD-rate against pinned upstream within the limit of `scripts/check_rate_quality.py` on a full matched campaign; streams from 1.7.0 still decode with the engines that wrote them; exact-numerics payloads unchanged |
| C17 | Fit for live streaming | Started 2026-12-24 by user direction. Covers what a streaming layer needs from the codec, not the sending itself. The goal is to encode on one small device and to watch on another, so the profile is `nvcr.fx.v1` and the measures are bits at equal quality, time from picture to packet, and behaviour on a link that loses packets. Done: chroma rounding in exact mode ([#336](https://github.com/0elghati/nvcr/pull/336)), smaller exact streams ([#337](https://github.com/0elghati/nvcr/pull/337)), rate control, keyframes on request and earlier packets ([#338](https://github.com/0elghati/nvcr/pull/338)), and one entropy coder for small frames ([#339](https://github.com/0elghati/nvcr/pull/339)). On an RTX 4070 exact DCVC-RT then needs 0.5 % more bits than pinned upstream, down from 5.9 %, and exact DCVC-UF 20 % fewer than before ([evidence](evidence/exact-bits-and-live-rtx4070-20261224.md)). After a loss, an encoder can go back to the last state the receiver has instead of sending a keyframe ([#341](https://github.com/0elghati/nvcr/pull/341), [evidence](evidence/recovery-rtx4070-20261225.md)). Since 2026-12-26 the target device is a Jetson Orin Nano Super, by user direction: 1080p30 with DCVC-UF and 720p30 with DCVC-RT, encoding and decoding in exact mode. The published models reach 12 and 14 pictures per second there ([evidence](evidence/cuda-provider-orin-20261226.md)). A draft of a second exact profile with 8-bit weights and data, [`nvcr.fx.v2`](docs/spec/numerics-fx-v2.md), doubles that: with a keyframe every 32 pictures DCVC-RT 720p encodes and decodes at 30 and DCVC-UF 1080p encodes at 30 and decodes at 26 pictures per second, with rare keyframes 38 and 33, and 50 and 30. The published networks, converted without training, then need 4 % more bits with DCVC-UF at 1080p and 720p, and with DCVC-RT 10 % at 1080p and 19 % at 720p ([evidence](evidence/fx-v2-orin-20261226.md)). Since 2026-12-28 these models have names of their own, `dcvc-uf-edge` and `dcvc-rt-edge`, for the command line, the C interface and FFmpeg. They install next to the normal ones, a decoder finds the right ones by the stream, and scripts in the repository rebuild them byte for byte from the converted checkpoints ([evidence](evidence/edge-codecs-20261228.md)). They are experimental, and no models are published yet. A `vulkan` provider decodes both on the GPUs of phones: on a Galaxy S25 twelve streams up to 1080p give exactly the pictures of the `cuda` provider ([evidence](evidence/vulkan-provider-20261228.md)). On a cool phone it reaches 46 pictures per second with DCVC-UF at 540p and 25 at 720p, and 24 and 14 with DCVC-RT; it cannot encode. Open: DCVC-RT's bits in still scenes, keyframes of DCVC-UF under `nvcr.fx.v2`, whether the profile and its models are published, 30 pictures per second at 720p on a phone, other phones, and the same measurements on other GPUs | Each change has its bits, quality and time measured against the build before it. A live run with lost and damaged units shows no wrong picture without an error, and no growth in memory. The target device reaches its frame rate in exact mode |

C0 confirmed that C1 could proceed without a new chunk API. The existing
session verbs were sufficient. C1 now routes the production path through
codec-owned sessions instead of preserving shared fixed-GOP and one-to-one
backend semantics. C2 proves DCVC-UF-shaped lifecycle behavior with
deterministic fixtures before a second codec is integrated.

C13 was opened by user direction on 2026-11-07. It collects the open DCVC-UF
gates from C7 (README recipe, packaging and clean release) and C11 (G1, G2,
G4) and adds cross-provider and cross-GPU decode of identical bytes, 4K
feasibility and process-level speed. C12's completed phases stand; its
phase 3 resumes after C13. The exact-numerics work for issue #216 (PR #221,
issue #217) was labelled C12 on its branch, which collides with this table;
it is renumbered C14 when it lands.

Generic packages exclude checkpoints, exported model assets, TensorRT plans,
and datasets. Validated engine bundles use the separate rolling catalog and
remain bound to their recorded GPU, CUDA, TensorRT, model, profile, digest, and
redistribution status.

## Current evaluation priority

RTX 3050 Laptop Windows/WSL 2 controlled timing campaign audited on 2026-10-13:
1,440 NVCR-only throughput operations across six resolutions, four QPs, three
GOPs and ten repetitions, plus an eight-operation compatible reset smoke.
The [current compact result](results/rtx3050/measurement/summary.md) records
both process and synchronized codec intervals, input/engine identities, and
576 regenerated condition statistics. It supersedes the legacy portability
publication. The packaged release executable is bound to its OCI identity;
the mounted measurement harness has a separate captured identity. Full matrix
quality/memory and matched pinned Python reference gates remain open.

Matched NVCR/Python measurements are complete on RTX 4070 and Jetson Orin.
Process throughput is the primary comparison; codec-interval measurements are
reported separately. See the [result inventory](results/README.md) for coverage and retained
records.

The measurement contract and execution commands are documented in
[measurement-contract.md](docs/experiments/measurement-contract.md) and
[measurement-runbook.md](docs/experiments/measurement-runbook.md).

RTX 5060 Laptop now retains the corrected NVCR 1.0.7 Docker/WSL2 timing
campaign under results/rtx5060/measurement: all 1,440 throughput executions and
576 condition statistics, with common process/codec timers and same-session
warm-up/reset. The eight-operation smoke and 17 preflight checks pass.
Input hashes, exact engine identities, the OCI/executable receipt and measured
harness state are retained. No full memory or quality campaign was run.
The earlier separate-process-warm-up diagnostics are superseded in Git history.

The laptop launcher and selected-pass runner retain the existing release binary
and engines; only the measurement image adds NumPy for bounded smoke quality
checks. RTX 3050 consolidation and paper integration are complete; broader
release and submission checks remain open. No new GPU campaign was launched
during export.
C1-C4 are verified by the clean CUDA 12.8/TensorRT 10.9 Release suite, the
registered grouped-session contracts, and exact B7 byte/reconstruction parity.
See [the Phase C1-C3 evidence](evidence/phase-c1-c3-runtime-ownership-20260914.md).
The C4 prototype shows that `PacketIO` can preserve per-frame timing for a
grouped access unit; it does not define a standard-container mapping. C5 tested
the public MLVC-S checkpoint with the upstream default generic ONNX FP16 export.
A real ONNX Runtime CUDA session ran, but the pair exceeded the predeclared
strict reference-consistency limits at both rate points. C6 traced the first
stream-relevant difference to FP16 encoder raw symbols before entropy coding,
so the tested pair is not byte/payload interchangeable with the reference path.
MLVC self-conformance, MLVC's general suitability, and ONNX Runtime CUDA's
suitability as an NVCR provider remain unresolved.

C10 was started by user direction on 2026-11-02 with a different gate from
C5/C6. C5/C6 compared an exported MLVC graph with MLVC's PyTorch model; that
result is unchanged and remains an export property. C10 asks whether NVCR
reproduces MLVC's own deployment runtime for the same published bundle and
execution provider. It does, byte for byte, on ONNX Runtime CPU. The
adapter's sessions own MLVC's I/LTR/feature-reset schedule, reference store,
dropped-frame handling and entropy coding. Each `NVAU` access unit carries one
upstream `.mlvc` record. The only provider change is codec-neutral: the ONNX
Runtime session binds float16, float32 and int32 tensors checked against the
model. C10 also gives a first answer to the open capability-vocabulary
question: the registry calls `mlvc` with `tensorrt` compatible because both
are registered, but only the adapter can reject the pair. That admission
decision is shared by two real codecs and is recorded for a later admission
test.

C6.5 brings the CLI into line with the existing session contract. C8 holds
DCVC-RT constant and tests ONNX Runtime as the second provider. It was
prioritized ahead of C7 on 2026-11-01 so that one provider implementation can
cover CPU development, CUDA comparison, and a Snapdragon NPU through the QNN
execution provider (C9). The TensorRT backend's inter-stage CUDA kernels are
not reusable on those targets, so C8 adds host implementations of the same
transforms behind a provider-neutral DCVC-RT backend rather than changing the
accepted TensorRT path. 
On 2026-10-31,
the user prioritized starting DCVC-UF integration, making C7 the active bounded
experiment. The pinned upstream fused shuffle/clamp kernel matches exactly on
a synthetic vector; one HT-S frame branch exports and passes ONNX CPU and
TensorRT FP32 checks, including its unclamped reset feature. This is stage
feasibility evidence, not a supported codec. Manually supplied checkpoints now
pass the upstream 17-frame I/P smoke. The upstream Python/fused head comparison
fails its unchanged numerical limit; the first divergence occurs in the fused
1x1 convolution's FP16 accumulation. Exact stage buffer/reset checks pass. On 2026-11-01, the
experimental provider session connects UF synthesis and reconstruction using a
shared opaque device buffer and an ordinary completion dependency. Both decoder
features, 16 frames, and two reset features match exactly on the native QCIF
vector. Two separate processes under normal asynchronous reference execution
preserve all 23 tensor hashes; six provider-only pipeline replays with normal
CUDA launches also pass exactly. The pinned upstream setup's disabled empty-
tensor initialization was restored in the UF execution setup, closing the
native I-frame replay gate. On 2026-11-02 the full pinned DMCI/HT-S native
path was connected to registered codec/provider sessions and the normal NVCR
CLI. The pinned Python/native golden then exposed and fixed the step-based
frame-type schedule, the HT-S feature-memory reset, and FP16 input
normalization; streams and reconstructions are now byte-identical to upstream at
QCIF and 1080p. Moving pixel conversion onto the GPU and keeping models across
resets raised 1080p codec FPS to 157 to 160/135.1. The user then directed a port to
the existing TensorRT provider instead of the second fused-CUDA provider. Earlier stream rejections do not establish
stream corruption or an environment mismatch.
Shared runtime/provider APIs remain unchanged. C11 continues that port.
The minimum capability vocabulary remains open in
[the cross-codec audit](docs/cross-codec-requirements.md#open-questions-requiring-prototypes).

C6.6 makes the pre-1.1 session contract explicit: successful sends consume
input, and receive-side `try_again` reports that output is not ready. The
registered grouped decoder now delays its first access unit until another unit
arrives, then preserves order and timestamps through flush, final drain, reset,
and reuse. DCVC-RT behavior and the C6.5 CLI driver remain unchanged.

C6.7 rebases the completed provider/session work onto the current v1.0.8 main
line and audits it against the adopted minor-release API policy. The original
flat configuration and component-construction seams remain available as source
compatibility shims; scoped configuration and sessions remain the preferred
architecture. All compatible gates pass. Two 1080p TensorRT cases were omitted
by user direction because the active training process left insufficient VRAM;
that process was not interrupted.

Energy is measured for the work in #364. It is not a release gate.

## Later codec integrations

Additional codec adapters may be added after the adapter/session/access-unit
contracts and compatibility evidence are maintained. A future codec must pass
its own parser, round-trip, lifecycle, artifact, and reference gates before it
is described as production-supported.

## Later provider integrations

Additional execution providers may be added after independent provider,
artifact, tensor-binding, synchronization, and cross-provider conformance
tests pass. The current provider API alone is not evidence of a second
production provider.

## Media-framework and container integration

[FFmpeg with Matroska](docs/ffmpeg.md) is experimental. MP4
and a registered Matroska codec ID remain future work. `NVAU` is an elementary
access-unit contract; `NVCR`, `NVCS`, and `.nvcr` are development/application
wrappers.

## Explicit non-commitments

The current release does not commit to CPU neural-codec inference, Windows or
macOS production support, universal TensorRT-plan portability, INT8 release
support, a C ABI that is stable across releases, upstream Python payload interchangeability, an
industry-standard neural bitstream, or unrestricted model/checkpoint/engine
redistribution. The ONNX Runtime CPU path added in C8 is a development and
conformance path, not a production CPU-inference commitment. The same applies
to MLVC on ONNX Runtime CPU (C10).

## v1.x maintenance and release gates

The v1.x line is released. These remain ongoing maintenance and release gates;
they do not imply that v1 is pending.

1. Clean source and package builds.
2. Complete parser, reset, flush, malformed-input, delayed-output, and I/P tests.
3. Validated target-local artifacts and runtime round trips.
4. Complete reproducible evaluation results.
5. Final dependency, model, dataset, and package-license review.
6. Installation and external-consumer verification from published artifacts.

## Historical NVCR measurement evidence (2026-09-20)

Historical record dated 2026-09-20. For the completed matched comparison,
see the [current result inventory](results/README.md).

The completed NVCR-only matrix in `output/peer-review/` covers six
resolutions, four configured QPs, three GOPs and ten throughput/memory repetitions.
All 3,024 operations passed; the preceding eight-operation smoke/reset gate
passed. The [current review](results/jetson-orin/measurement/summary.md) records the
independent numerical audit. NVCR and Python compact observations now
regenerate 720 condition statistics each: n, mean, median, sample SD, extrema,
CV and descriptive Student-t intervals. Pooled process throughput remains
distinct from the condition means. No raw runs are committed. Timing variability
remains explicit (maximum completed-codec FPS CV 9.74%, process FPS CV 3.07%
for NVCR); every operation contains a TensorRT device-model warning. The paired
Python/NVCR quality and entropy-rate comparison is recorded; matched
process-speedup and memory-ratio conclusions, the warning-free artifact gate
and the overall evaluation milestone remain open. No new GPU execution was
launched during review.

The separate RTX 4070 readiness gate uses source `a444fb6` plus the captured
working diff, a fresh SM-8.9/CUDA-12.8 Release build and the exact catalog
bundles. Preflight, the 3,024-operation NVCR-only dry-run plan and all eight
bounded smoke operations pass, including cold versus warmed/reset stream and
reconstruction hashes. The later direct full matched campaign passed all
6,048 operations; its fork-source and no-matched-smoke limitations are
recorded in [the RTX result](results/rtx4070/measurement/summary.md). Preflight
again requires a clean pinned reference source and a passing matched smoke
before a full `run`; that campaign predates this stricter gate.
