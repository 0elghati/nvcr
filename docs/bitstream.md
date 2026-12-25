# Bitstream and access units

Most NVCR users do not need this page to encode or decode video. It is the
reference for developers who need to inspect, parse, or transport an NVCR
stream.

Exact streams of [DCVC-RT](spec/dcvc-rt-v1.md) and [DCVC-UF](spec/dcvc-uf-v1.md) have a
frozen format: every later NVCR plays them. All others can still change.

NVCR writes compressed video as bounded access units called `NVAU`. Each unit
identifies the codec and carries the compressed payload. NVCR uses `NVAU` to
keep codec data separate from application or container metadata. All integers
in the layouts below are little-endian.

The writer defaults to NVAU v1 to preserve compatibility with the evaluated
production path. NVAU v2 is experimental, with no stable public format guarantee.
`AccessUnitIO::serialize` writes v1; `serialize_sectioned` writes v2. The current
reader accepts v1 and v2 and rejects other versions. Compatibility with older
readers or future format versions is not guaranteed.
Neither version is an upstream DCVC-RT stream or a standard multimedia container.

## Codec access unit: `NVAU` version 1

| Field | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII `NVAU` |
| Version | `u16` | `1` |
| Frame type | `u8` | `0` intra, `1` predicted |
| Flags | `u8` | bit 0 = reset state; other bits rejected |
| Model ID size | `u16` | 1–128 bytes |
| Reserved | `u16` | zero |
| Width | `u32` | even visible width |
| Height | `u32` | even visible height |
| Effective QP | `u32` | I: 0–63; P: 0–71 |
| Payload size | `u64` | bounded codec payload length |
| Model ID | variable | portable ASCII profile ID |
| Payload | variable | DCVC-RT codec payload |

The parser bounds the complete access unit before allocation, limits dimensions
to 16,384 per axis and 256 Mi pixels, rejects odd YUV420 dimensions, validates
model-ID characters, and rejects unknown flags, invalid QP/frame/reset
combinations, zero/truncated/oversized payloads, and trailing data.

Every encoded access unit carries the configured public bitstream model ID. The
DCVC-RT integration defaults this value to `dcvcrt`; internal research,
checkpoint, and engine-profile identifiers are not written into `NVAU`. Runtime
decode compares the access-unit model ID with the configured bitstream model ID
before backend execution. An I-frame marks a state reset. Timestamps, time bases,
packet side data, and container metadata are not part of `NVAU`.

The TensorRT backend currently encapsulates entropy data in isolated internal
`NVI1` and `NVP1` payload layouts, each a magic value, width, height, effective
QP and flags (`u32` each) before the rANS stream. Bit 0 of the flags selects two
entropy coders and, in `NVP1`, bit 1 a frame reference. The next bit (`NVI1`
bit 1, `NVP1` bit 2) says the frame leaves out every latent whose predicted
scale is at most 0.12; the decoder sets those to zero residuals. Under
`nvcr.fx.v1` it leaves out those with entropy index 0 or 1 instead, a scale below
0.119, so that every decoder agrees exactly. Native and `nvcr.fx.v1` encoders set
it, `nvcr.intconv.v1` ones do not. Readers up to 1.7.0 reject it as malformed, and
readers up to 1.9.3 fail on exact streams that have it. DCVC-UF says the same with bit 1
of the flags byte of its intra payload, `UFI1`, for the whole sequence and only under
`nvcr.fx.v1`: entropy indexes 0 to 7, a scale below 0.15. They are NVCR implementation formats, not
upstream DCVC-RT frame records. A pinned framing-only bidirectional probe decoded
structurally but failed reconstruction quality from the first I frame, so v1
makes no upstream byte or payload-interchangeability promise. `NVAU` versioning
permits replacing these inner layouts without pretending they are standardized
DCVC-RT streams.

## Compact predicted access unit

DCVC-RT and DCVC-UF write the predicted units of a sequence in a compact form. A
random-access unit keeps the full `NVAU` layout; a predicted unit after it
states only what that unit does not:

| Field | Size | Meaning |
|---|---:|---|
| Marker | 1 | `0xC3`; a full unit starts with `N` |
| Effective QP | `u8` | 0–71 in bits 0–6; bit 7 says that a number and a distance follow |
| Number | `u16` | only with bit 7: the unit's place in its sequence, modulo 65536; its random-access unit has 0 |
| Distance | `u8` | only with bit 7: how many units back, 1–255, the one is that this unit builds on |
| Payload | variable | codec payload, to the end of the unit |

The model ID and dimensions are those of the last random-access unit, and the
length comes from the container. A compact unit without a random-access unit
before it is malformed. In a compact DCVC-RT unit the 20-byte `NVP1` header
becomes one byte holding its flags. The three bytes replace 58.

An encoder numbers its units if it keeps earlier states (`kept_states`, only under
`nvcr.fx.v1`). Usually a unit builds on the one before it. After a receiver has lost
units, `nvcr_recover` makes the next one build on the last that the receiver decoded.
A decoder refuses a unit that builds on another state than its own, before it decodes
anything and with an error of its own, and keeps its state. Readers from before numbers
were added reject numbered units as malformed.

The random-access unit of such a sequence has a codec configuration section, version 1:
one byte with the number of states that the encoder keeps. A decoder that gets every unit
that was sent, as from a recording, meets units that go back, and needs as many states
to follow. A live receiver never does, because the sender goes back only to its last state.

The payload of a compact DCVC-UF unit, a group of up to eight frames, has a head byte,
the times of its frames, and the entropy stream:

| Bits of the head | Meaning |
|---|---|
| 0-2 | number of frames, less one |
| 3-5 | number of entropy coders, less one |
| 6 | the group resets the feature memory |
| 7 | the frames are not evenly spaced |

The first frame has the time of the packet. If there are more, a varint gives the time
from each to the next. If they are not evenly spaced, there is one varint for each
further frame, with the change of that time; it starts at zero. Varints and signs are
those of [`NVCS`](#development-sequence-file-nvcs-version-2). At a constant frame rate a
group has 5 to 7 bytes besides its entropy stream, where a full unit has 123.

A DCVC-RT encoder writes the full form when a predicted frame's dimensions differ from
its sequence's. `AccessUnitIO::serialize_compact` and `deserialize_compact` are
separate from the full-unit functions because the reader must supply the
sequence. Readers up to 1.7.0 reject compact units, and DCVC-UF readers up to 1.9.3
too. MLVC still writes full units.

## Sectioned codec access unit: `NVAU` version 2

`NVAU` version 2 is an implemented experimental NVCR-side sectioned envelope that can be
mapped to future NVIF or standard-container work. It keeps codec samples independent of file/container concerns while
adding codec identity, ordering, dependency, and typed-section metadata. The
current runtime can parse v1 and v2 access units. `AccessUnitIO::serialize` still
writes v1 for compatibility; `AccessUnitIO::serialize_sectioned` writes v2.
Version 2 has no stable public format guarantee.

Fixed header, 64 bytes:

| Field | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII `NVAU` |
| Version | `u16` | `2` |
| Header size | `u16` | `64` |
| Flags | `u32` | bit 0 = reset state, bit 1 = random access, bit 2 = discontinuity |
| Frame type | `u8` | `0` intra, `1` predicted |
| Pixel format | `u8` | `1` YUV420P8 |
| Bit depth | `u8` | `8` |
| Reserved | `u8` | zero |
| Width | `u32` | even visible width |
| Height | `u32` | even visible height |
| Effective QP | `u32` | I: 0-63; P: 0-71 |
| Decode order index | `u64` | access-unit decode order within the elementary stream |
| Presentation order index | `u64` | presentation order within the elementary stream |
| Dependency count | `u16` | number of following `u64` dependency indexes, max 32 |
| Section count | `u16` | number of section table entries, max 64 |
| Codec ID size | `u16` | 1-128 bytes |
| Codec profile ID size | `u16` | 1-128 bytes |
| Model ID size | `u16` | 1-128 bytes |
| Reserved | `u16` | zero |
| Total size | `u64` | complete `NVAU` byte size |

The fixed header is followed by codec ID, codec profile ID, model ID, dependency
indexes, section table entries, and then section payloads in table order. IDs use
the same portable ASCII character set as v1 model IDs. These are stream-facing
identities: they describe the codec family and public decoder contract, not the
private checkpoint or internal build label used to create TensorRT artifacts.

Each section table entry is 16 bytes:

| Field | Size | Meaning |
|---|---:|---|
| Section type | `u16` | typed payload class |
| Section version | `u16` | section-local syntax version |
| Section flags | `u32` | bit 0 = required section |
| Section size | `u64` | following section payload bytes |

Known section types:

| Type | Meaning |
|---:|---|
| `1` | codec payload, exactly one required section |
| `2` | codec configuration |
| `3` | dependency map |
| `4` | quality/rate side data |
| `5` | color metadata |
| `6` | encoder statistics |
| `0x8000` | private extension |

Unknown required sections are rejected. Unknown optional sections are bounded and
preserved by the parser so tools can inspect or forward them without executing a
codec backend. v2 still does not define tracks, time bases, file indexes, edit
lists, audio/subtitle streams, or mux metadata; those belong to a future NVIF or
standard container mapping.

## Development packet envelope: `NVCR` version 1

`PacketIO` wraps access units in a generic packet envelope. The CLI wrote it up
to 1.7.0, in `NVCS` version 1 files:

| Field | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII `NVCR` |
| Version | `u16` | `1` |
| Frame type | `u8` | intra or predicted |
| Flags | `u8` | zero |
| Timestamp | `i64` bits | application timestamp |
| Metadata count | `u16` | bounded key/value count |
| Metadata entries | variable | `u16` key/value lengths and bytes |
| Payload size | `u64` | bounded `NVAU` size |
| Payload | variable | one complete codec access unit |

Metadata is limited to 1,024 entries and 1 MiB aggregate encoded metadata. The
parser rejects invalid magic/version/type/flags, duplicate keys, aggregate or
individual bounds, truncation, trailing bytes, and total/payload length overflow
before large allocation.

## Development sequence file: `NVCS` version 2

A recording, `.nvcr`. It starts with a streaming sequence header, `NVCS`, version `2`
(`u16`) and zero flags (`u16`), followed by one record per access unit:

| Field | Size | Meaning |
|---|---:|---|
| Size | varint | access-unit length, at most 65 MiB |
| Frame type | `u8` | `0` intra, `1` predicted |
| Timestamp | varint | zigzag change of the frame period, in microseconds |
| Access unit | variable | one complete codec access unit |

Varints are little-endian base 128 with at most 64 bits. The period is the
difference between consecutive timestamps; both start at zero, so a constant
frame rate costs one byte per record. Records carry no packet metadata, and the
writer refuses a packet that has some.

Applications don't need to parse this. `SequenceWriter` and `SequenceReader` in
[`nvcr/bitstream/sequence_file.hpp`](../include/nvcr/bitstream/sequence_file.hpp), which the
CLI uses too, write version 2 and read versions 1 and 2. See
[Recordings](reference.md#recordings).

### `NVCS` version 1

A version 1 file has the same header with version `1`, followed by repeated
bounded `NVCR` records:

| Field | Size | Meaning |
|---|---:|---|
| Magic | 4 | ASCII `NVCS` |
| Version | `u16` | `1` |
| Flags | `u16` | zero |
| Packet size | `u64` | following packet length |
| Packet | variable | one `NVCR` packet |

`NVCR`/`NVCS` are application/development formats, not an upstream DCVC-RT
container. [FFmpeg with Matroska](ffmpeg.md) stores access units directly, without
them. Compatibility is limited to
the explicitly versioned formats and tested migration paths documented here.
Temporary legacy raw `NVI1`/`NVP1` decode can be enabled per session for isolated
development migration.

## Compatibility position

NVCR does not claim upstream DCVC-RT byte or payload interchangeability.
That claim requires clean bidirectional Python/native golden vectors. Additional
codec adapters will need their own access-unit compatibility position and tests.
See [Compatibility](compatibility.md).
