# DCVC-RT and DCVC-UF without TensorRT on a Jetson (2026-12-26)

The `cuda` provider runs both codecs in exact mode on a Jetson Orin Nano Super, from the model
files that are published for desktop GPUs:

- **Same pictures as on an RTX 4070:** streams made on the Jetson decode to identical pictures on
  both devices, at six sizes for each codec, and streams made on the RTX 4070 decode on the Jetson
  to the pictures recorded there.
- **Nothing to install but JetPack 6's driver:** the binaries need `libcuda.so.1` and the usual C
  and C++ libraries, no CUDA toolkit and no TensorRT.
- **Real time only for smaller pictures:** with the published models, DCVC-UF codes 720p at about
  30 pictures per second and DCVC-RT 540p at about 24. Every size is listed under
  [Speed](#speed).

## Setup

Jetson Orin Nano Super developer kit (GPU with 8 cores, 8 GB of memory), JetPack 6.2.1 (L4T
36.4.7), power mode MAXN_SUPER, CUDA 12.6 to build, Release build,
`-DNVCR_ENABLE_CUDA=ON -DNVCR_ENABLE_TENSORRT=OFF`. The model files are those of the
`engine-assets-cuda` release. The RTX 4070 runs driver 580.178.04.

## What a Jetson needed

- **Kernels in a form its driver reads.** The published FP16 programs name PTX 8.7, and JetPack 6
  reads up to 8.5. They use nothing newer than PTX 7.0, so NVCR now names that version when the
  driver refuses the file's own.
- **Memory that the file cache holds.** GPU and CPU share the memory of a Jetson. Right after
  reading large files the driver can refuse an allocation although most memory is only cached
  files. NVCR then makes the system give that memory back and asks again.
- **Kernels that fit few cores.** The exact products choose how they split their work by the
  shared memory and the number of cores of the GPU.
- **Less work for the processor.** The entropy decoder looks up where to start its search for a
  symbol, and collects and spreads the coded symbols without a branch for each. Its results are the same.

## Streams and pictures

SHA-256 of all decoded pictures, 1080p to QCIF, QP 21, a keyframe every 32 pictures, 65 to 257
pictures per stream:

| Made on | Decoded on | Codecs and sizes | Result |
|---|---|---|---|
| Jetson | Jetson and RTX 4070 | DCVC-RT and DCVC-UF at 1080p, 720p, 540p, 360p, CIF, QCIF | identical |
| RTX 4070 | Jetson | the ten recorded streams in `tests/streams` | the recorded pictures |

The exact programs of both codecs, 22 of DCVC-RT and 26 of DCVC-UF, give the same numbers as the
CPU's reference implementation on both devices.

## Speed

Diagnostic single runs, codec pictures per second as printed by the CLI after the first output,
QP 21, GOP 32.

| Size | DCVC-RT encode | DCVC-RT decode | DCVC-UF encode | DCVC-UF decode |
|---|---:|---:|---:|---:|
| 1080p | 6.4 | 6.3 | 13.5 | 12.2 |
| 720p | 14.3 | 13.9 | 31.5 | 28.1 |
| 540p | 24.6 | 23.6 | 53.2 | 48.2 |
| 360p | 51.1 | 49.6 | 115.0 | 100.1 |
| CIF | 95.3 | 95.5 | 225.7 | 193.8 |
| QCIF | 194.2 | 199.1 | 519.0 | 426.3 |

## Package

`linux-aarch64-cuda`, built from this code, has 2.7 MB. Unpacked under an empty home directory, it
encodes and decodes with the published model files and nothing else. FFmpeg with NVCR in it is not
part of it yet.

## Limits

- One Jetson of one kind was tested. Other Orin modules have the same kind of GPU, but no result yet.
- Run one program on the GPU at a time. Next to a second one, exact DCVC-UF stopped with "out of memory"
  in 4 of 4 runs, although the system had about 4 GB available. The other program went on, and alone the
  same test passed 3 of 3 times.
- The module draws up to 25 W. Encoding 1080p with DCVC-UF makes it report over-current events,
  after which it lowers its clocks for a moment.
- Installing with `install.sh --provider cuda` needs a release that has the package; until then
  only the unpacked package was tested.
