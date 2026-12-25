# FFmpeg

NVCR can be built into FFmpeg as the `libnvcr` encoder and decoder. FFmpeg then
reads any video it knows, encodes it with a neural codec, and stores it in
Matroska with audio and subtitles next to it:

```bash
ffmpeg -i input.mp4 -c:v libnvcr -qp 32 -c:a copy output.mkv
ffmpeg -i output.mkv -c:v libx264 playable.mp4
```

Files made with the defaults, DCVC-RT in exact mode, go on playing with every later NVCR
([format](spec/dcvc-rt-v1.md)), and exact mode is made for playing them on another GPU model
([what is tested](compatibility.md)). The other codecs and native mode can still change, and
FFmpeg warns when you use them.

The wrapper is experimental. It works with FFmpeg 8.1.2 and Matroska on Linux; nothing
else has been tested. Files need an FFmpeg built this way to play. Test results: [DCVC-RT](../evidence/ffmpeg-matroska-rtx4070-20261223.md),
[DCVC-UF and MLVC](../evidence/ffmpeg-dcvcuf-mlvc-rtx4070-20261224.md).

| `-nvcr_codec` | Engine | Largest picture | Packets |
|---|---|---|---|
| `dcvc-rt` (default) | Installed model files, or `-engine_dir` | 1920x1080 | One picture each |
| `dcvc-uf` | `-engine_dir`, `NVCR_DCVCUF_BUNDLE`, or the installed directory for the `cuda` provider | Set by the bundle | A keyframe, then groups of up to eight pictures |
| `mlvc` | `-engine_dir` or `NVCR_ENGINE_DIR`; add `-provider tensorrt` to run on the GPU | 960x544 with Microsoft's bundles | One picture each |

A file says which codec it needs, so decoding takes only the engine options.

## Build

1. Build NVCR [without TensorRT](building-from-source.md#cuda-build-without-tensorrt-experimental),
   adding `-DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=$HOME/nvcr-shared`, and run
   `cmake --install` on the build. Only shared builds install the `nvcr.pc` file
   that FFmpeg looks for. Native mode and MLVC on the GPU need the
   [build with TensorRT](building-from-source.md) instead. To run MLVC on ONNX Runtime,
   enable that provider too, with `-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON` so the
   library finds it.
2. Unpack [FFmpeg 8.1.2](https://ffmpeg.org/releases/ffmpeg-8.1.2.tar.xz) and, in
   its directory, add NVCR and build:

   ```bash
   patch -p1 < "$NVCR_SOURCE/integrations/ffmpeg/register.patch"
   cp "$NVCR_SOURCE/integrations/ffmpeg/libnvcr.c" libavcodec/
   PKG_CONFIG_PATH=$HOME/nvcr-shared/lib/pkgconfig ./configure --enable-libnvcr \
     --extra-ldflags="-Wl,-rpath,$HOME/nvcr-shared/lib"
   make -j"$(nproc)"
   ```

   Without `nasm`, add `--disable-x86asm`; other codecs in that FFmpeg are then
   slower.
3. Install the model files: `nvcr-artifacts install --provider cuda`. One set serves every
   picture size. Native mode needs an engine for each size and GPU model instead, for
   example `nvcr-artifacts install --profile 1080p`.

`libnvcr.c` carries FFmpeg's LGPL 2.1+ license, not NVCR's MIT license. NVCR links
to NVIDIA's proprietary TensorRT, so do not redistribute a binary that also
enables GPL parts such as libx264.

## Options

| Option | For | Meaning |
|---|---|---|
| `-nvcr_codec` | encoder | See the table above |
| `-qp 0..63` | encoder | Quality; **higher is better**, unlike x264. Default 32 |
| `-b:v RATE` | encoder | Bits per second to keep to instead of a QP, e.g. `2M`. An application can change `bit_rate` at any time |
| `-force_key_frames` | encoder | Extra keyframes, as with other encoders. Each starts a new GOP |
| `-g N` | encoder | Keyframe distance. Default 32; for MLVC, the bundle's own (1024 for MLVC-S). For DCVC-UF, N is 1 or a multiple of 8 and counts the pictures after the keyframe |
| `-numerics` | encoder | `nvcr.fx.v1`: exact arithmetic, for decoding on a different GPU model; the default for DCVC-RT, not for MLVC. `native`: for this GPU model and engine only; can be faster. The decoder reads it from the stream |
| `-engine_dir DIR` | both | Engine bundle |
| `-provider ID` | both | What runs the engine. Default: the codec's own; for MLVC, ONNX Runtime on the CPU |

For the decoder, options go before `-i`: `ffmpeg -c:v libnvcr -engine_dir DIR -i in.mkv ...`.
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
| `CodecPrivate` | The [stream header](spec/dcvc-rt-v1.md#stream-header), for DCVC-RT under `nvcr.fx.v1`; absent otherwise |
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

`api_tests.c` drives the codecs through libavcodec; `test_ffmpeg.py` runs the
`ffmpeg` command and compares its pictures with those of `nvcr`. Both need an
engine bundle, and all but MLVC a GPU, so they are not part of CI. Run them for
each codec after changing the wrapper, the C interface, or the stream format:

```bash
cd "$NVCR_SOURCE/integrations/ffmpeg"
export PKG_CONFIG_PATH=$FFMPEG_PREFIX/lib/pkgconfig:$HOME/nvcr-shared/lib/pkgconfig
cc api_tests.c -o api_tests $(pkg-config --cflags --static --libs libavcodec) \
  -Wl,-rpath,$HOME/nvcr-shared/lib
./api_tests BUNDLE CLIP.yuv 176 144 mlvc tensorrt
python3 test_ffmpeg.py --ffmpeg-dir "$FFMPEG_PREFIX/bin" --nvcr NVCR \
  --engine-dir BUNDLE --input CLIP.yuv --size 176x144 --codec mlvc --provider tensorrt
```

## Live over a network

Matroska over TCP carries a live stream. The receiver listens first:

```bash
ffmpeg -c:v libnvcr -i "tcp://0.0.0.0:5000?listen=1" -fps_mode passthrough -f rawvideo out.yuv
```

```bash
ffmpeg -f v4l2 -i /dev/video0 -pix_fmt yuv420p -c:v libnvcr -numerics nvcr.fx.v1 -b:v 1M -g 300 \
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
