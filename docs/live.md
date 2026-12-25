# Live streaming

NVCR can send video from one device to another while it is being recorded, over a link that loses packets and changes
its speed, such as Wi-Fi or a mobile network. This page is for developers who build that into an application. The
interface is experimental, C++ only, and tested on Linux.

It works with DCVC-RT and DCVC-UF under exact numerics (`nvcr.fx.v1`), and shows its strength there: sender and viewer
have the same state, bit for bit, on different devices. When the viewer loses a packet for good, the sender goes back to
the last state the viewer has and predicts the next picture from it. No keyframe is needed.

## Try it on one machine

[Install model files without TensorRT](cli.md#without-tensorrt), then start the viewer, and the sender in another
terminal:

```bash
nvcr receive --listen 5004 -o - |
  ffplay -f rawvideo -pixel_format yuv420p -video_size 1280x720 -framerate 60 -
nvcr send -i input.yuv -s 1280x720 -r 30 --to 127.0.0.1:5004 -v
```

The player's frame rate is higher than the stream's, so that it shows each picture when it comes.

For a camera, let FFmpeg or GStreamer write raw pictures to the sender:

```bash
ffmpeg -f v4l2 -video_size 1280x720 -framerate 30 -i /dev/video0 -f rawvideo -pix_fmt yuv420p - |
  nvcr send -i - -s 1280x720 --to VIEWER:5004 --record flight.nvcr
```

`--record` also writes everything that is sent to a file, whatever the link loses. `nvcr decode` plays it.

**There is no encryption or authentication.** Anyone who can reach the ports can watch or disturb the stream. Use a VPN
such as WireGuard, or another protected channel.

## What happens on a bad link

| Trouble | Reaction |
|---|---|
| A packet is lost | The sender sees it in the viewer's reports and sends it again |
| Packets are lost all the time, and a round trip takes more than 40 ms | The sender adds redundant packets, as many as the losses call for. The viewer computes what is missing without waiting |
| It is lost again, or many are missing | The viewer gives the unit up and names the last one it decoded. The next unit builds on that |
| The encoder no longer has that state | The next unit is a keyframe |
| The link gets slower | Packets wait longer on the way. The sender lowers the encoder's bit rate, and raises it again step by step |
| The link is so far behind that a new picture would only wait | The sender leaves pictures out |
| The decoder does not keep up | The viewer skips to the newest picture in the same way as after a loss |
| A viewer joins late, or the sender starts again | It gets a keyframe |

## Choose the options

**Codec.** DCVC-RT codes picture by picture, with the least delay. DCVC-UF needs less than half the computing time per
picture, but codes groups of eight, so pictures come at least eight picture times late.

**Kept states** (`--kept-states`, `RuntimeConfiguration::codec.kept_states`). How many units back the encoder can go. They
should cover the time until the sender hears of a loss: a round trip plus the viewer's patience. 16 pictures are half a
second at 30 pictures per second. A state takes 15 MB of GPU memory at 1280x720 with DCVC-RT, and 30 MB for each group
with DCVC-UF. Without kept states every repair is a keyframe.

**Patience** (`--patience`). The longest time that the viewer waits for a lost packet to come again. It has to be longer
than the round trip.

**Bit rates.** The rate the stream starts with should be one the link can surely carry. It rises by a quarter per second.

## In your application

`nvcr/live.hpp` has a `Sender` and a `Receiver`. They open no socket and start no thread: your program moves the
datagrams and says what time it is. [`cli/live.cpp`](../cli/live.cpp) is a complete program with both.

The sender, for each picture:

```cpp
auto room = sender.steer(encoder);              // bit rate, repairs, keyframes
if (room && room.value()) {
    encoder.send_frame(picture);                // with its time in microseconds
    while (auto unit = encoder.receive_access_unit()) sender.send(unit.value());
}
```

and all the time, in the same thread or another:

```cpp
while (auto datagram = sender.next(now())) socket.send(*datagram);   // until sender.due()
if (auto datagram = socket.receive()) sender.receive(*datagram, now());
```

The viewer:

```cpp
if (auto datagram = socket.receive()) receiver.receive(*datagram, now());
while (auto unit = receiver.unit(now())) {
    receiver.decoded(decoder.send_access_unit(*unit).has_value(), now());
    while (auto picture = decoder.receive_frame()) show(picture.value());
}
while (auto datagram = receiver.next(now())) socket.send(*datagram);  // back to the sender
```

The encoder's configuration needs `codec.numerics_profile = "nvcr.fx.v1"`, `codec.kept_states`, and a large
`codec.gop_size`, because keyframes at fixed distances only cost bits here. The decoder needs no kept states.

If you have a transport already, use only the encoder's part: [`Runtime::recover`](reference.md) goes back to a state,
`request_keyframe` and `set_bit_rate` do what they say.

## Packets

Units travel in RTP packets ([RFC 3550](https://www.rfc-editor.org/rfc/rfc3550)) with the dynamic payload type 96, and
come back as RTCP packets of reduced size ([RFC 5506](https://www.rfc-editor.org/rfc/rfc5506)) on the same ports. Numbers
are big-endian. The payload format is NVCR's own and can still change.

| Bytes | Field |
|---:|---|
| 12 | RTP header. The marker says that this is the last packet of a unit, and the timestamp, at 90 kHz, is the time of its first picture |
| 1 | Flags: `0x80` first packet of a unit, `0x40` the unit is a keyframe, `0x20` the unit builds on the one that the viewer named. The others are 0 |
| 1 | The round trip that the sender sees, in units of 4 ms, or 0 before it knows |
| rest | A part of one [access unit](bitstream.md) |

Redundant packets have the payload type 97, sequence numbers of their own, and the source identifier plus one. They
follow the packets that they protect, up to 48 of one unit:

| Bytes | Field |
|---:|---|
| 12 | RTP header, with the time of the unit |
| 2 | Sequence number of the first packet they protect |
| 1 | How many packets they protect |
| 1 | Row, from 0: which of the redundant packets this is |
| rest | The sum, over the protected packets `i` from 0, of `block i` divided by `(255 - row) xor i` in GF(256) with the polynomial 0x11D |

A block is the length of a packet's payload (2 bytes), its flags as above, with `0x01` for the marker (1 byte), and the
payload, followed by zeros to the size of the longest one.

From the viewer, at least every 50 ms:

- What arrived and when: congestion control feedback, [RFC 8888](https://www.rfc-editor.org/rfc/rfc8888), for one stream.
  A packet that was computed from redundant ones counts as arrived at an unknown time, `0x1FFF`.
- When it needs a repair, a reference picture selection indication
  ([RFC 4585](https://www.rfc-editor.org/rfc/rfc4585), section 6.3.3). Its bit string is the sequence number, 16 bits, of the
  last packet of the last unit that was decoded. If there is none, a picture loss indication (section 6.3.1).

At the end the sender sends an RTCP goodbye three times.

## Limits

- One viewer for each `Sender`. Several viewers need one each, and an encoder each, since repairs differ.
- Redundancy takes bits from the pictures. For units of 17 packets, which is 5 Mbit/s at 30 pictures per second, it adds
  12 % at 1 % loss and 29 % at 5 %. Smaller units need a larger share, up to half.
- No playout delay: the viewer shows pictures as they come. For even motion, let the application hold them back a little.
- Measured on an RTX 4070 with a simulated link ([evidence](../evidence/live-link-rtx4070-20261225.md)). A real radio
  link, small devices and mobile viewers are not measured yet.
