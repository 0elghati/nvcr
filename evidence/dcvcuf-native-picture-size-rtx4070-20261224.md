# Native DCVC-UF at small picture sizes on TensorRT (2026-12-24)

Native DCVC-UF (`--codec dcvc-uf` without `--numerics`) could write a file that does not
decode, without an error from the encoder. NVCR now refuses the picture sizes where this
happens. Decoding and exact numerics (`nvcr.fx.v1`) are unchanged.

## Cause

The FP16 plans that TensorRT builds for engines above CIF do not give the same output twice
for the same input when the picture is small. The decoder then picks other entropy tables than
the encoder and loses the stream. `p_prior`, `i_decoder`, the spatial priors and the reference
stages are all affected, not only the spatial priors that
[C13 named](phase-c11-dcvcuf-tensorrt-20261102.md#stage-determinism-at-the-qcif-latent).

NVCR cannot repair it in a session. At 176x144 the 1080p engine varied as before with zeroed and
padded stage buffers, with a zeroed TensorRT workspace before every run, with both, and with
`CUDA_LAUNCH_BLOCKING=1`.

## Setup

RTX 4070, driver 580.178.04, TensorRT 10.9.0, CUDA 12.8. Engines: the published `1080p` one and
the local `qcif` to `720p` ones of the [bundle evidence](fx-engine-bundles-rtx4070-20261116.md).
A patched `nvcr_tensorrt_stage_runner` repeated the decoder's stages on fixed random input and
compared every output with the first. Each process kept one picture size, as a session does.

## Stage results

Outputs that differ / rounds, where a round runs 8 to 16 stages once. Three or four other
processes used the GPU. "Blocks" are 16x16 pixels.

| Picture | Blocks | 360p | 540p | 720p | 1080p |
|---|---:|---:|---:|---:|---:|
| 176x144 | 99 | 7 / 216 | 51 / 247 | not run | 3994 / 616 (idle GPU) |
| 240x176 | 165 | 2 / 242 | 160 / 247 | 1601 / 245 | 1605 / 259 |
| 320x240 | 300 | 0 / 1880 | 0 / 1691 | 9 / 1669 | 1 / 1688 |
| 352x288 | 396 | 0 / 372 | 0 / 1681 | 8 / 1651 | 8 / 1663 |
| 368x304 | 437 | 0 / 778 | 219 / 209 | 1 / 401 | 0 / 210 |
| 480x272 | 510 | not run | 0 / 293 | 125 / 2644 | 0 / 259 |
| 640x360 | 920 | not run | not run | 0 / 1182 | 0 / 1189 |
| 656x368 | 943 | | not run | 0 / 2578 | not run |
| 848x480 | 1590 | | not run | 0 / 2451 | 0 / 2455 |
| 864x480 | 1620 | | not run | 0 / 937 | not run |
| 720x576 | 1620 | | not run | not run | 0 / 944 |

- Heavier work on the GPU raises the rate. 320x240 and 352x288 on the 720p and 1080p engines
  showed nothing in 6,700 rounds of `p_prior` and `i_decoder` beside small jobs, and the numbers above beside 1080p work.
  That is why these sizes looked safe before.
- The `cif` engine did not vary at 11 sizes from 80x80 to 352x288 (542 rounds each, one process) or at 176x144
  beside 1080p work (1,939 rounds). The spatial priors of the `qcif` engine did not vary at 15
  sizes (80 rounds each).
- When one process switches between sizes, failures reach 496x368 (713 blocks). None was seen from
  496x400 (775 blocks) up.

## Files from the released 1.9.3

BasketballDrive scaled down, QP 32. "Load" is a loop of 1080p stages in another process.

| Engine | Picture | Pictures | GPU | Files that decode |
|---|---|---:|---|---:|
| 1080p | 176x144 | 17 | idle | 0 of 4 |
| 720p | 480x272 | 297 | load | 0 of 6 |
| 720p | 352x288 | 297 | load | 3 of 5 |
| 720p | 320x240 | 297 | load | 3 of 5 |
| 1080p | 352x288 | 297 | load | 9 of 9 |

## The rule

Native encoding on TensorRT refuses a picture with fewer 16x16 blocks than

- 640x360 (920) on engines above `360p`;
- 320x240 (300) on the `360p` engine.

The `qcif` and `cif` engines take every size. The error names `--numerics nvcr.fx.v1` and the
smaller engine that fits, if there is one. The rule is a little stricter than the table for the
`540p` engine, where 320x240, 352x288 and 480x272 did not vary but sizes between them did.

Other fixes compared:

- **Padding the picture** to a safe size: the stream would hold the padded size, and existing
  decoders would return a larger picture. It needs a format change.
- **New plans:** they would make existing native files of the published `1080p` engine undecodable.

## Check of the new build

- At 12 sizes from 64x64 to 1280x720 on each engine: every size is refused or gives the stream of
  1.9.3 byte for byte, and that stream decodes. 24 accepted, 28 refused.
- Files that 1.9.3 wrote at accepted sizes decode to the same pictures. At refused sizes old files
  are still tried. One such file can decode on one try and fail on the next, with 1.9.3 as well,
  so a retry can recover it.
- 48 of 48 round trips of 297 pictures decode at accepted sizes close to the limits: 17 beside 1080p
  work, 31 beside other encodes.
- Exact numerics still code 176x144 on the 1080p engine and 352x288 on the 720p engine (5 of 5 each).
- CTest: 50 of 50 with TensorRT, 45 of 45 with the CUDA kernels only, 42 of 42 without CUDA.

## Not checked

- Other GPUs. C13 saw the same fault on an RTX 5060 Laptop at 176x144; the rule applies to every GPU,
  but its limits come from the RTX 4070 only.
- Pictures that are refused only because they are narrow strips, such as 1280x64.
- An application that codes a second sequence at another size in the same session.
