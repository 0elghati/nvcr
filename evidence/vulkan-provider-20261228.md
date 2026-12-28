# The `vulkan` provider: 8-bit models on the GPU of a phone (2026-12-28)

The new `vulkan` provider decodes [`dcvc-uf-edge` and `dcvc-rt-edge`](edge-codecs-20261228.md) with Vulkan
compute shaders:

- **The same pictures:** twelve streams, both codecs from CIF to 1080p, decode on a Galaxy S25 and on an
  RTX 4070 to exactly the pictures of the `cuda` provider.
- **Decoding only.** Encoding, and the normal models, are refused before the first picture.
- **Not real time at 720p yet:** 25 pictures per second with DCVC-UF and 14 with DCVC-RT on the phone; 46
  and 24 at 540p. A warm phone is two to three times slower.
- **Not released:** the models are not published, and [`nvcr.fx.v2`](../docs/spec/numerics-fx-v2.md) is a draft.

## Setup

| Device | GPU and driver | Build |
|---|---|---|
| Galaxy S25 | Adreno 830, Vulkan driver 2150760512 | NDK r26b, arm64, Release |
| PC | RTX 4070, driver 580.178.04 | GCC, Release |
| PC without a GPU | llvmpipe (software) | GCC, Release |

The `cuda` provider on the RTX 4070 made the streams and the reference pictures.

## Conformance

- **Every kind of layer** (`nvcr_fx_vulkan_tests`, 9 groups, damaged weights among them): equal to the CPU
  reference on all three devices, with the quick shaders and with the plain ones.
- **Every network of both models** (13 of DCVC-UF, 11 of DCVC-RT) on seeded inputs: identical at 176x144 on
  all three, on the RTX 4070 also at 640x360.
- **Repairs:** when the test reports a failed check or a full list, the result is computed again and is right.
  After three failed checks the session stays with the plain shaders and prints a warning.
- **The `cuda` provider**, whose bundle reader is now shared, passes the same cases and networks as before.

## Streams

QP 21; one keyframe, or one every 32 pictures (marked 32). Bytes, and the start of the SHA-256 of the decoded
pictures:

| Clip | Pictures | `dcvc-uf-edge` | `dcvc-rt-edge` |
|---|---:|---|---|
| crew, CIF | 97 | 7,754, `cba29f5f` | 15,974, `52dcfc43` |
| crew, CIF, 32 | 97 | 10,227, `b4d94b45` | 20,125, `7afa850e` |
| Jockey, 360p | 97 | 17,147, `ce59af61` | 25,299, `9f235915` |
| BasketballDrive, 540p | 97 | 43,372, `1c499d4e` | 64,839, `ab5fca8f` |
| FourPeople, 720p | 97 | 29,406, `28da3b9c` | 44,878, `cc86f7cf` |
| BasketballDrive, 1080p | 33 | 45,497, `49be6cd6` | 55,700, `26f7cb66` |

All twelve have the same SHA-256 on the phone and on the RTX 4070. The CIF
streams with one keyframe were also decoded on llvmpipe.

**Damaged streams:** 60 cut or altered CIF streams, on the RTX 4070: `vulkan` shows the same pictures as
`cuda` and ends the same way in all 60.

## Refusals

Each of these ends before the first picture, and the error names what is missing: no integer dot products, no
64-bit integers in shaders, Vulkan 1.0, too few storage buffers, a storage limit that is too small, no such
device, encoding, a normal model. Missing GPU features were simulated by a layer in front of llvmpipe. With
small uniform buffers or without dynamic indexing the plain shaders decode to the same pictures.

## Speed on the phone

Diagnostic, not the protocol of `docs/performance.md`: pictures per second after the first output, one run
each, six for DCVC-RT at 1080p, with the GPU at 1200 MHz most of the time. Writing the pictures to a file is not
counted. The start takes about 2 s.

| | 540p | 720p | 1080p |
|---|---:|---:|---:|
| `dcvc-uf-edge` | 45.6 | 25.2 | 11.9 |
| `dcvc-rt-edge` | 23.5 | 14.3 | 4.1 to 6.7 |

- **The first version** reached 15.2 and 9.2 at 720p at the same clock.
- **Heat decides:** after a few decodes in a row the phone lowers the GPU's clock. At 443 MHz it was 10.9
  pictures per second at 720p with DCVC-UF and about 6 with DCVC-RT. It lowers the processor's clock as well,
  which may be why DCVC-RT varies at 1080p. The phone's power saving makes no real difference.
- **GPU time of a picture at 720p,** each layer timed alone: 40 ms with DCVC-UF and 69 ms with DCVC-RT. The
  8-bit layers take over 80 % of it. They are limited by how fast the GPU reads their inputs: 17 % fewer
  instructions in the layers with a residual made them only 3 % faster.

## A lost device on the RTX 4070

Between 19:38 and 19:46 the NVIDIA driver lost the Vulkan device in seven programs (Xid 32 in the kernel log).
Four of them were a bare test program that only creates a device, so the cause is not in NVCR; it is unknown. It
did not happen in the 400 starts after that, then once more at 20:36, while a stream was decoded. That decode ended
with an error. The same stream was right in the final round, in which no device was lost.

- **While the device is created:** the next try worked in the bare program, so the provider now tries up to three
  times.
- **While it works:** the provider ends with an error. Simulated at four points of a video, every picture written
  before the loss was right.
- **Open:** one test program that lost its device while working did not end by itself within about 85 s. That did
  not happen again, also not in the simulation.
- **Afterwards:** 391 decodes in ten minutes, each in a new process, all gave the same pictures. Then the
  whole test round passed again.

## Limits

- One phone was tested. Other GPUs are untested; `docs/building-from-source.md` says how to test one.
- Integer dot products and 64-bit integers in shaders are required, which excludes older phones.
- No CI job builds or runs the provider.
- The tests on the phone were short; long playback was not tested, and heat will slow it down.
