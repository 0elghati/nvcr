# Fewer bits for exact streams, and live encoding (2026-12-24)

What [#336](https://github.com/0elghati/nvcr/pull/336), [#337](https://github.com/0elghati/nvcr/pull/337) and
[#338](https://github.com/0elghati/nvcr/pull/338) change for DCVC-RT and DCVC-UF under `nvcr.fx.v1`, with
[#339](https://github.com/0elghati/nvcr/pull/339) on top, and which ideas did not work. Diagnostic measurements, not the `docs/performance.md` protocol.

## Setup

RTX 4070, driver 580.178.04, CUDA 12.8, Release builds with the `cuda` provider and the published model files
(`engine-assets-cuda`). "Before" is `880159a`; "all" has the three pull requests. Quality is the mean over pictures
of PSNR-YUV, 6:1:1, against 8-bit 4:2:0 input. BD-rate: PCHIP on the logarithm of complete-file bytes, QPs 0, 21, 42
and 63. One keyframe per clip.

## Rate at equal quality

DCVC-RT, 96 pictures. Upstream is `1feb52a5` with `--force_zero_thres 0.12`, from the
[C16 data](dcvcrt-upstream-gap-rtx4070-20261223.md):

| | BasketballDrive | Jockey | Kimono | FourPeople | Johnny | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Chroma rounded to the nearest, against before | -2.2 % | -2.7 % | -2.0 % | -4.5 % | -5.7 % | -3.4 % |
| Skipping, against before | -0.4 % | -1.4 % | -0.7 % | -1.7 % | -2.7 % | -1.4 % |
| All, against before | -2.6 % | -4.1 % | -2.6 % | -6.1 % | -8.3 % | -4.7 % |
| All, against upstream | +0.3 % | +0.5 % | +0.5 % | +1.0 % | +3.4 % | +1.1 % |
| **With one entropy coder for small frames, against upstream** | +0.1 % | +0.1 % | +0.3 % | +0.1 % | +1.8 % | **+0.5 %** |

DCVC-UF, 385 pictures:

| | BasketballDrive | FourPeople | Jockey | Johnny | park_joy | old_town_cross | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory reset every 128 pictures, not 32 | -6.0 % | -29.1 % | -6.4 % | -26.8 % | -5.3 % | -19.0 % | -15.4 % |
| **All, against before** | -8.1 % | -35.7 % | -8.5 % | -38.9 % | -6.9 % | -24.0 % | **-20.4 %** |

Skipping gives DCVC-UF 1.3 % over 97 pictures. The rest comes from compact units, which matter most where a group
has few bits: a full unit spends 123 bytes on framing, 14 % of Johnny at QP 0.

Native DCVC-UF, whose encoder has the same schedule and units, on TensorRT engines: -7.2 % for BasketballDrive and
-33.8 % for FourPeople.

**Reset interval.** Against 32 pictures, mean of BasketballDrive and FourPeople, DCVC-UF: 64 -11.6 %, 128 -17.5 %,
256 +11.2 %, never +342 %. 96 is worse than 128 on the four other clips (-12.7 against -14.4 %). At QP 21 and 42 the
worst picture with 128 is within 0.2 dB of the worst with 32, or better, on four clips. DCVC-RT's 64 stays:
against it 16 gives +18.7 %, 32 +4.8 %, 48 +0.9 %, 96 +46 %.

## Live encoding

Median time from picture to packet, pictures arriving at 30 per second, QP 24:

| | Before | Now |
|---|---:|---:|
| DCVC-RT 1080p | 16.1 ms | 7.0 ms |
| DCVC-RT 720p | 5.3 ms | 3.6 ms |
| DCVC-RT 1080p, keyframe | 53.6 ms | 23.5 ms |
| DCVC-RT 720p, keyframe | 23.9 ms | 11.5 ms |
| DCVC-UF 1080p, group of eight | 44.5 ms | 33.0 ms |
| DCVC-UF 720p, group of eight | 19.9 ms | 14.8 ms |

Throughput does not change: at 1080p DCVC-RT encodes 61 and decodes 58 pictures per second, DCVC-UF 139 and 121.

Rate control, 241 pictures at 30 per second, one keyframe. The last column compares luma PSNR with a fixed QP that
gives the same size:

| | Goal | Rate | Worst second | Luma |
|---|---:|---:|---:|---:|
| DCVC-RT BasketballDrive 1080p | 1 Mbit/s | +0.9 % | 1.15x | -0.14 dB |
| | 4 Mbit/s | +0.5 % | 1.10x | -0.01 dB |
| DCVC-RT FourPeople 720p | 0.3 Mbit/s | +3.3 % | 1.40x | -0.54 dB |
| DCVC-RT park_joy 720p | 1 Mbit/s | +2.7 % | 1.45x | -0.48 dB |
| | 5 Mbit/s | +0.7 % | 1.30x | -0.11 dB |
| DCVC-UF BasketballDrive 1080p | 1 Mbit/s | -0.3 % | 1.13x | +0.02 dB |
| DCVC-UF FourPeople 720p | 0.3 Mbit/s | +0.1 % | 1.57x | -0.52 dB |
| DCVC-UF park_joy 720p | 1 Mbit/s | +0.2 % | 1.40x | -0.16 dB |
| | 5 Mbit/s | -0.0 % | 1.12x | +0.03 dB |

Three more goals were above what the clip needs at QP 63; there the encoder stays at the best quality.

**A link that loses packets.** For 150 seconds each, as fast as it goes: FourPeople 720p in a loop, 1 % of the
packets lost and 0.3 % with a flipped bit, a new rate from 0.2 to 2 Mbit/s every 100 pictures, and a keyframe five
pictures after the receiver first reports a packet it cannot use. A second receiver without losses says what each
picture should be.

| | Pictures | Lost or damaged | Keyframes | Wrong without an error | Longest gap | Memory |
|---|---:|---:|---:|---:|---:|---|
| DCVC-RT | 6,420 | 83 | 77 | 0 | 12 pictures | constant |
| DCVC-UF | 13,297 | 25 | 49 | 0 | 18 pictures | constant from picture 3,000 on |

**Through FFmpeg.** Raw pictures at 30 per second into `ffmpeg`, Matroska over TCP on one machine, `ffmpeg` to raw
pictures, 240 pictures. Time from writing a picture to reading it back:

| | Median | 95th percentile |
|---|---:|---:|
| DCVC-RT 720p, 1 Mbit/s, options of [the live recipe](../docs/ffmpeg.md#live-over-a-network) | 83 ms | 84 ms |
| The same without `-live 1 -cluster_time_limit 1 -flush_packets 1` | 320 ms | 462 ms |
| DCVC-UF 720p, 1 Mbit/s | 630 ms | 762 ms |
| DCVC-UF 1080p, 3 Mbit/s | 669 ms | 797 ms |

The Matroska writer keeps every packet until the next one comes. That is one picture for DCVC-RT and a group of
eight for DCVC-UF.

## Compatibility

QCIF, 46 pictures, GOP 16: files from before decode with the new build, DCVC-UF to identical pictures, DCVC-RT to
identical luma and chroma that differs by at most 1, which is the new rounding. The build from before refuses new
DCVC-UF files before decoding (`invalid DCVC-UF payload fields`) and fails on new DCVC-RT files with
`malformed_bitstream`. Of 63 damaged DCVC-UF streams 61 are refused; the other two are valid units that state one
picture less.

## What did not help

| Idea | Result |
|---|---|
| Rounding symbols towards zero where that saves more bits than it costs, as in classic encoders | Every setting loses: 1 to 6 % for DCVC-RT, 3 to 19 % for DCVC-UF. Later pictures pay for the coarser reference |
| Another QP for keyframes than for predicted pictures | Nothing to gain: from -0.1 to +3 % for offsets of -6, +6 and +12 |
| Another QP pattern for DCVC-RT's predicted pictures than 0, 8 and 4 above the base | Nothing to gain: from +0.1 to +5 % |
| 8-bit weights in every exact layer, half the products | An upper bound of 17 % faster encoding and 13 % faster decoding for DCVC-RT, 20 and 13 % for DCVC-UF, before any loss of quality is repaired. Products are no longer what limits the kernels |

## Not measured

Jetson, and any GPU but the RTX 4070; MLVC's rate control; energy.
[The JSON file next to this one](exact-bits-and-live-rtx4070-20261224.json) has the bytes and PSNR of every point.
