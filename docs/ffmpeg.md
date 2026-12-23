# FFmpeg

NVCR can be built into FFmpeg as the `libnvcr` encoder and decoder. FFmpeg then
reads any video it knows, encodes it with DCVC-RT, and stores it in Matroska
with audio and subtitles next to it:

```bash
ffmpeg -i input.mp4 -c:v libnvcr -qp 32 -c:a copy output.mkv
ffmpeg -i output.mkv -c:v libx264 playable.mp4
```

This is experimental. It works with FFmpeg 8.1.2, Matroska, DCVC-RT, and
TensorRT on Linux; nothing else has been tested. Files need an FFmpeg built this
way to play, and the format can still change. Test results:
[FFmpeg evidence](../evidence/ffmpeg-matroska-rtx4070-20261223.md).

## Build

1. Build NVCR with TensorRT as described in
   [Building from source](building-from-source.md), adding
   `-DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=$HOME/nvcr-shared`, and run
   `cmake --install` on the build. Only shared builds install the `nvcr.pc` file
   that FFmpeg looks for.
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
3. Install the engine for your picture size, for example
   `nvcr-artifacts install --profile 1080p`.

`libnvcr.c` carries FFmpeg's LGPL 2.1+ license, not NVCR's MIT license. NVCR links
to NVIDIA's proprietary TensorRT, so do not redistribute a binary that also
enables GPL parts such as libx264.

## Options

| Option | For | Meaning |
|---|---|---|
| `-qp 0..63` | encoder | Quality; **higher is better**, unlike x264. Default 32 |
| `-g N` | encoder | Keyframe distance. Default 32 |
| `-numerics nvcr.fx.v1` | encoder | Exact arithmetic, for decoding on a different GPU model. The decoder reads it from the stream |
| `-engine_dir DIR` | both | Engine bundle. Default: `NVCR_ENGINE_DIR`, then the installed bundle for the picture size |

For the decoder, options go before `-i`: `ffmpeg -c:v libnvcr -engine_dir DIR -i in.mkv ...`.
Choose a GPU with `CUDA_VISIBLE_DEVICES`.

Limits: 8-bit YUV 4:2:0 (FFmpeg converts other formats), even dimensions up to
1920x1080, one size per stream. There is no rate control, so `-b:v` is ignored
with a warning. Keyframes cannot be forced.

## How FFmpeg calls map to NVCR

The wrapper uses only the [C interface](reference.md#c-interface). NVCR knows
nothing about FFmpeg or containers.

| FFmpeg | NVCR | Notes |
|---|---|---|
| Encoder init | `nvcr_open` | Size, QP, GOP, and numerics are fixed here. A missing engine or unknown profile fails before any output |
| Encode a frame | `nvcr_send_picture`, `nvcr_receive_packet` | One packet per frame, at once |
| Encoder flush | `nvcr_reset_encoder` | The next frame is a keyframe |
| Decoder init | none | Engines load with the first keyframe, so `ffprobe` needs no GPU |
| Decode a packet | `nvcr_probe`, `nvcr_send_packet`, `nvcr_receive_picture` | One picture per packet, at once |
| Decoder flush, as after a seek | `nvcr_reset_decoder` | Packets are skipped up to the next keyframe |
| Drain | none | DCVC-RT holds nothing back |
| Close | `nvcr_close` | |

FFmpeg calls a codec from one thread at a time, which is what NVCR requires.
Several encoders and decoders can run in one process.

**Time.** DCVC-RT does not reorder, so decode and presentation time are equal.
FFmpeg keeps timestamps and durations itself; NVCR never sees them. Variable
frame rates work.

**Errors.** Each NVCR status becomes the matching `AVERROR` with NVCR's message
in the log. After a decode error the wrapper drops everything up to the next
keyframe, because later pictures depend on the broken one. NVCR packets have no
frame counter: a lost packet shows up when the next one fails its entropy check.

## Matroska mapping

| Matroska | Value |
|---|---|
| `CodecID` | `V_NVCR` |
| `CodecPrivate` | Absent |
| Block | One [NVCR access unit](bitstream.md), unchanged |
| Keyframe flag, cues | Set for random-access units |

A keyframe unit carries the model, size, and numerics profile, so decoding can
start at any of them without other configuration. The provider and GPU model are
not in the file.

Matroska came first because it accepts a new codec by name and already provides
seeking, audio, and variable frame rates. The alternatives:

- **MP4** needs a sample entry and a configuration box with a fixed layout.
  Players rely on both, so they should wait until the stream format is stable.
- **`.nvcr` files** would need their own FFmpeg demuxer and hold video only.

`V_NVCR` is not a registered Matroska codec ID. Registering it, or adding
`CodecPrivate`, would be a visible format change: files written today would need
remuxing or a decoder that accepts both.

## Test

`api_tests.c` drives the codecs through libavcodec; `test_ffmpeg.py` runs the
`ffmpeg` command and compares its pictures with those of `nvcr`. Both need a GPU
and an engine bundle, so they are not part of CI. Run them after changing the
wrapper, the C interface, or the stream format:

```bash
cd "$NVCR_SOURCE/integrations/ffmpeg"
export PKG_CONFIG_PATH=$FFMPEG_PREFIX/lib/pkgconfig:$HOME/nvcr-shared/lib/pkgconfig
cc api_tests.c -o api_tests $(pkg-config --cflags --static --libs libavcodec) \
  -Wl,-rpath,$HOME/nvcr-shared/lib
./api_tests BUNDLE CLIP.yuv 176 144
python3 test_ffmpeg.py --ffmpeg-dir "$FFMPEG_PREFIX/bin" --nvcr NVCR \
  --engine-dir BUNDLE --input CLIP.yuv --size 176x144
```
