# DCVC-UF engines for the RTX 4070 at five more sizes (2026-12-24)

`engine-assets-dcvcuf` had DCVC-UF for the `rtx4070-ubuntu2404` target at `1080p` only. The
archives of 16 November for `qcif`, `cif`, `360p`, `540p` and `720p` pass the
[admission gate](../docs/releasing.md#engine-catalog-admission-gate) with NVCR 1.9.3 and needed
no rebuild. **Status: published on 2026-12-24**
([workflow run](https://github.com/0elghati/nvcr/actions/runs/51662003865)).

## The archives

`nvcr-engines-rtx4070-ubuntu2404-dcvcuf-cvpr2026-hts-<size>.tar.gz`, exact target, TensorRT
10.9.0, CUDA runtime 12.8:

| Size | Bytes | SHA-256 |
|---|---:|---|
| qcif | 834,798,546 | `94d1e1f2c596548eb8d81f5ec27a5f5de6aa3247f87680811e002539b6adc16e` |
| cif | 837,189,369 | `1855a849e9c9017592f30d2399efc69214b49bdbc12bbc5e1c5ffc9555408f41` |
| 360p | 839,602,928 | `542d8f88d4ccc76c6e7cf91d3bc2699d2692ca845535bc94fe90cb1caa2588ec` |
| 540p | 839,034,308 | `49934798daa8c7788f4e6d1ae1787b79d267cf8eda52480147185e47eec84ded` |
| 720p | 837,314,607 | `e3d9345da53d6a7046eaeee0fbc3324b34223b7da7aae554ae4467861fa186b3` |

How they were built is in the [November evidence](fx-engine-bundles-rtx4070-20261116.md).

## Why no rebuild

- Since then the build scripts changed only in packaging: today's leave out the 13 exact
  TensorRT plans, which NVCR 1.9.2 and newer ignore. The plan settings, tables and exact
  programs are the same.
- The bundles have no [FP16 pack](../docs/spec/fp16-pack.md). With it exact mode is faster, but
  installers up to 1.9.2 reject a bundle that has one. Native mode does not use it.
- The published `1080p` archive (`241e8b1f…92c7`) is from 14 November, two days older than the
  local one. Packing its bundle again gives the same digest. It stays: other plans could make
  existing native 1080p files undecodable.

## Gate

RTX 4070, driver 580.178.04, the released `nvcr-v1.9.3-linux-x86_64-nvidia` package. Clips are
those of the November evidence.

| Step | Result |
|---|---|
| Archive digests, file checksums and bundle validation | 5 of 5 pass; the target profile is the registered one |
| Each of the 25 ordinary plans per size loaded alone with `trtexec` | 125 of 125, no warnings |
| Each exact plan against the CPU reference, at its size and at 64x64 | 13 of 13 per size, bit-identical |
| 33 pictures, GOP 16, encoded and decoded at the bundle's size, native and exact | Pass, no warnings; streams and pictures identical in every repeat (11 runs at QCIF, 4 at the others) |
| Packing the bundles again | Same five digests |
| Dry run of the catalog merge against the live catalog | 12 entries; the 7 existing ones unchanged |
| Installing each size from that catalog with the installers of 1.7.0 and 1.9.3 | 10 of 10 |
| Distribution terms | Covered by [MODEL_LICENSES.md](../MODEL_LICENSES.md); the archives carry the licence and notice |

PSNR-Y, native / exact: 37.04 / 36.95 dB (qcif), 32.51 / 32.50 (cif), 32.05 / 32.05 (360p),
32.75 / 32.77 (540p), 26.65 / 26.64 (720p).

## After publishing

- The catalog has 12 entries and the 7 earlier ones are unchanged. GitHub's own digest and size
  equal the catalog's for all 12.
- The released 1.9.3 installer finds and installs all five sizes through the live catalog, and
  each encodes and decodes 17 pictures at its size. The download links answer with the right
  size; the archive contents were taken from the local files with the same digests.

## Small pictures need a small engine

With an engine for `360p` or larger, native DCVC-UF at 176x144 can write a file that does not
decode (`malformed bitstream`), and the encoder reports no error. With the published `1080p`
engine none of 7 files decoded. This is the nondeterministic stage
[found under C13](phase-c11-dcvcuf-tensorrt-20261102.md).

| Engine | Native files at 176x144 that decode | At the engine's own size |
|---|---:|---:|
| qcif | 21 of 21 | the same |
| cif | 14 of 14 | 14 of 14 |
| 360p | 12 of 13 | 14 of 14 |
| 540p | 1 of 3 | 9 of 9 |
| 720p | 0 of 3 | 9 of 9 |
| 1080p, published | 0 of 7 | 1 of 1 |

At CIF and above, native files decoded with every engine that is large enough. Exact files
(`nvcr.fx.v1`) decoded in every case tried. Runs that ended because the GPU was out of memory
(several at a time) are not counted; the affected cases passed when repeated one at a time.

A later measurement found the same fault from 320x240 to 480x272 on the 720p engine, and at stage
level on the 1080p one, when other work uses the GPU. NVCR now refuses such sizes for native
encoding ([evidence](dcvcuf-native-picture-size-rtx4070-20261224.md)).

## Shared SM 8.6 engines

The six `linux-amd64-sm86` entries in `engine-assets` (962 MB, TensorRT 10.7.0) cannot be used
with a released NVCR:

- An RTX 3080 with the documented TensorRT 10.9 matches none of them. The RTX 3050 Laptop gets
  its own 10.9 engines.
- NVCR also compares an engine's TensorRT version with the one it was built with, 10.9, so
  installing TensorRT 10.7 does not help.

TensorRT builds such engines only on an SM 8.6 GPU. The machines at hand have SM 8.9
(RTX 4070), SM 12.0 (RTX 5060 Laptop) and SM 8.7 (Orin). An Ampere-plus engine could be built
on the RTX 4070, but not run on an SM 8.6 GPU here, which the gate asks for. Without the six
entries every other target still finds the same engines.

## Not checked

- Downloading an 840 MB archive from GitHub in full.
- Whether the RTX 5060 Laptop's larger engines have the same problem at QCIF.
