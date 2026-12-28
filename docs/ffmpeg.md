# FFmpeg

NVCR comes with an FFmpeg that has the `libnvcr` encoder and decoder. It reads any
video FFmpeg knows, encodes it with a neural codec, and stores it in Matroska with
audio and subtitles next to it:

```bash
nvcr-ffmpeg -i input.mp4 -c:v libnvcr -qp 32 -c:a copy output.mkv
nvcr-ffmpeg -i output.mkv -c:v h264_nvenc playable.mp4
```

Files made with the defaults, DCVC-RT in exact mode, go on playing with every later NVCR, and
so do those of DCVC-UF (formats: [DCVC-RT](spec/dcvc-rt-v1.md), [DCVC-UF](spec/dcvc-uf-v1.md)).
Exact mode is made for playing them on another GPU model ([what is tested](compatibility.md)).
MLVC, native mode and the 8-bit models (`dcvc-rt-edge`, `dcvc-uf-edge`) can still change, and FFmpeg
warns when you use them.

The wrapper is experimental. It works with FFmpeg 8.1.2 and Matroska on Linux; nothing
else has been tested. Files need an FFmpeg with NVCR in it to play. Test results: [DCVC-RT](../evidence/ffmpeg-matroska-rtx4070-20261223.md),
[DCVC-UF and MLVC](../evidence/ffmpeg-dcvcuf-mlvc-rtx4070-20261224.md).

| `-nvcr_codec` | Engine | Largest picture | Packets |
|---|---|---|---|
| `dcvc-rt` (default) | Installed model files, or `-engine_dir` | 1920x1080 | One picture each |
| `dcvc-uf` | `-engine_dir`, `NVCR_DCVCUF_BUNDLE`, or the installed directory for the `cuda` provider | Set by the bundle | A keyframe, then groups of up to eight pictures |
| `dcvc-rt-edge`, `dcvc-uf-edge` | The installed [8-bit models for small devices](cli.md#8-bit-models-for-small-devices), or `-engine_dir`. Experimental; not published yet | As without `-edge` | As without `-edge` |
| `mlvc` | `-engine_dir` or `NVCR_ENGINE_DIR`; add `-provider tensorrt` to run on the GPU | 960x544 with Microsoft's bundles | One picture each |

A file says which codec it needs, so decoding takes only the engine options.

## Install

On Ubuntu 24.04 with an NVIDIA GPU from the RTX 30 series on and its driver, the
[package for the driver alone](installation.md#package-without-cuda-and-tensorrt) has everything,
from NVCR 1.11.0 on:

```bash
curl -fsSLO https://raw.githubusercontent.com/0elghati/nvcr/main/scripts/install.sh
bash install.sh --provider cuda
export PATH="$HOME/.local/nvcr/bin:$PATH"
```

It installs `nvcr-ffmpeg` and `nvcr-ffprobe`, which leave an `ffmpeg` of your own alone, and the
model files of DCVC-RT. Those of DCVC-UF are another download: `nvcr-artifacts install --backend dcvcuf`.
This FFmpeg has FFmpeg's own codecs and NVIDIA's (`h264_nvenc`, `hevc_nvenc`, `av1_nvenc`, and
`-hwaccel cuda` for decoding), but no other libraries such as x264.

## Build your own

[`build.sh`](../integrations/ffmpeg/build.sh) builds the same FFmpeg, with more options if you
like, and puts it next to the `nvcr` command. The package has all it needs of NVCR. For x264:

```bash
sudo apt-get install build-essential curl nasm pkg-config xz-utils zlib1g-dev \
  libffmpeg-nvenc-dev libx264-dev
~/.local/nvcr/share/nvcr/ffmpeg/build.sh ~/.local/nvcr ffmpeg-build --enable-gpl --enable-libx264
```

**Don't pass on a binary with GPL parts** such as x264. NVCR has NVIDIA's CUDA runtime or
TensorRT in it, whose licenses don't go with the GPL. `libnvcr.c` and the patch carry FFmpeg's
LGPL 2.1+ license, not NVCR's MIT license.

- **Another FFmpeg tree:** apply `register.patch`, copy `libnvcr.c` to `libavcodec/`, set
  `PKG_CONFIG_PATH=$HOME/.local/nvcr/lib/pkgconfig`, and configure with `--enable-libnvcr`. All
  are in `~/.local/nvcr/share/nvcr/ffmpeg`. Versions other than 8.1.2 are not tested.
- **Native mode, and MLVC on the GPU**, need NVCR [with TensorRT](building-from-source.md). Build
  it with `-DBUILD_SHARED_LIBS=ON`, run `cmake --install`, and give `build.sh` that prefix. Native
  mode also needs an engine for each size and GPU model, for example
  `nvcr-artifacts install --profile 1080p`.
- **MLVC on ONNX Runtime:** enable that provider too, with
  `-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON` so the library finds it.

## Options

| Option | For | Meaning |
|---|---|---|
| `-nvcr_codec` | encoder | See the table above |
| `-qp 0..63` | encoder | Quality; **higher is better**, unlike x264. Default 32 |
| `-b:v RATE` | encoder | Bits per second to keep to instead of a QP, e.g. `2M`. An application can change `bit_rate` at any time |
| `-force_key_frames` | encoder | Extra keyframes, as with other encoders. Each starts a new GOP |
| `-g N` | encoder | Keyframe distance. Default 32; for MLVC, the bundle's own (1024 for MLVC-S). For DCVC-UF, N is 1 or a multiple of 8 and counts the pictures after the keyframe |
| `-numerics` | encoder | `nvcr.fx.v1`: exact arithmetic, for decoding on a different GPU model; the default for `dcvc-rt` and `dcvc-uf`, not for MLVC. The `-edge` names have `nvcr.fx.v2` and take no other. `native`: for this GPU model and engine only; can be faster. The decoder reads it from the stream |
| `-engine_dir DIR` | both | Engine bundle |
| `-provider ID` | both | What runs the engine. Default: the codec's own; for MLVC, ONNX Runtime on the CPU |

For the decoder, options go before `-i`: `nvcr-ffmpeg -c:v libnvcr -engine_dir DIR -i in.mkv ...`.
Choose a GPU with `CUDA_VISIBLE_DEVICES`.

Limits: 8-bit YUV 4:2:0 (FFmpeg converts other formats), even dimensions, one size
per stream. The DCVC-UF encoder holds back up to eight pictures; a forced keyframe
completes the packet that is open.

## How FFmpeg calls map to NVCR

The wrapper uses only the [C interface](reference.md#c-interface). NVCR knows
nothing about FFmpeg or containers.

| FFmpeg | NVCR | Notes |
|---|---|---|
| Encoder init | `nvcr_open`, `nvcr_stream_header` | Codec, size, QP, GOP, and numerics are fixed here. A missing engine or unknown profile fails before any output |
| Encode a frame | `nvcr_send_picture`, `nvcr_receive_packet` | One packet at once, or none while DCVC-UF fills a group |
| A frame of type I | `nvcr_request_keyframe` | With DCVC-UF, the packet of the open group comes out first |
| `bit_rate` set or changed | `nvcr_set_bit_rate` | From the next packet on |
| Encoder drain | `nvcr_flush_encoder`, `nvcr_receive_packet` | DCVC-UF's unfinished group |
| Encoder flush | `nvcr_reset_encoder` | The next frame is a keyframe |
| Decoder init | `nvcr_probe_header` | Refuses a file that needs a newer NVCR. Engines load with the first keyframe, so `ffprobe` needs no GPU |
| Decode a packet | `nvcr_probe`, `nvcr_send_packet`, `nvcr_receive_picture` | All pictures of the packet, one per call |
| Decoder drain | none | No decoder holds pictures back |
| Decoder flush, as after a seek | `nvcr_reset_decoder` | Packets are skipped up to the next keyframe |
| Close | `nvcr_close` | |

FFmpeg calls a codec from one thread at a time, which is what NVCR requires.
Several encoders and decoders can run in one process.

**Time.** No codec here reorders, so decode and presentation time are equal, and
variable frame rates work. A packet has the time of its first picture and the
duration of all of them. DCVC-UF packets also store the time of every picture, in
microseconds. The decoder takes only the distances from it, so moving a packet to
another time moves its pictures along. Inside a group, a picture lasts until the
next one.

**Errors.** Each NVCR status becomes the matching `AVERROR` with NVCR's message
in the log. After a decode error the wrapper drops everything up to the next
keyframe, because later pictures depend on the broken one. NVCR packets have no
frame counter: a lost packet shows up when the next one does not decode. MLVC
decodes on regardless, so its pictures are wrong until the next keyframe.

## Matroska mapping

| Matroska | Value |
|---|---|
| `CodecID` | `V_NVCR` |
| `CodecPrivate` | The [stream header](spec/dcvc-rt-v1.md#stream-header), for DCVC-RT and DCVC-UF under `nvcr.fx.v1`; absent otherwise |
| Block | One [NVCR access unit](bitstream.md), unchanged |
| Keyframe flag, cues | Set for random-access units |

A keyframe unit carries the model, size, and numerics profile, so decoding can
start at any of them without other configuration. The model ID also gives the
codec. The provider and GPU model are not in the file.

Matroska came first because it accepts a new codec by name and already provides
seeking, audio, and variable frame rates. The alternatives:

- **MP4** needs a sample entry and a configuration box with a fixed layout.
  Players rely on both, so they should wait until the stream format is stable.
- **`.nvcr` files** would need their own FFmpeg demuxer and hold video only.

`V_NVCR` is not registered yet: the [registry of codec IDs](https://datatracker.ietf.org/doc/draft-ietf-cellar-codec/)
is still a draft. The ID follows its naming rules and is meant to stay. Files from before
the stream header was added have no `CodecPrivate` and play as before.

## Test

`api_tests.c` drives the codecs through libavcodec, as an application does.
`test_ffmpeg.py` runs the commands and compares their pictures with those of `nvcr`.
CI builds the package on every change to the code and runs both on it, for DCVC-RT and
DCVC-UF on an RTX 4070. Native mode and MLVC are tested by hand. `test.sh` runs both for one
codec, with the prefix and the work directory that `build.sh` had:

```bash
integrations/ffmpeg/test.sh ~/.local/nvcr ffmpeg-build dcvc-uf \
  ~/.local/share/nvcr/engines/profiles/dcvcuf/any cuda
```

## Live over a network

Matroska over TCP carries a live stream. The receiver listens first:

```bash
nvcr-ffmpeg -c:v libnvcr -i "tcp://0.0.0.0:5000?listen=1" -fps_mode passthrough -f rawvideo out.yuv
```

```bash
nvcr-ffmpeg -f v4l2 -i /dev/video0 -pix_fmt yuv420p -c:v libnvcr -numerics nvcr.fx.v1 -b:v 1M -g 300 \
  -fps_mode passthrough -f matroska -live 1 -cluster_time_limit 1 -flush_packets 1 tcp://RECEIVER:5000
```

- `-live 1 -cluster_time_limit 1 -flush_packets 1` make the Matroska writer send each packet when the next one comes.
  Without them it collects packets, for up to five seconds. An application that calls `av_write_frame` with no packet
  after each one sends it at once.
- `-numerics nvcr.fx.v1` lets a receiver with another GPU decode the stream.
- Don't use `-fflags nobuffer` on the receiver. FFmpeg then throws away the packets it looks at first, and with them the
  keyframe, so nothing is shown until the next one.
- A receiver that joins late waits for the next keyframe: up to `-g` pictures.
- DCVC-RT is the codec for low delay. DCVC-UF sends groups of eight pictures.
