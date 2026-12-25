# C++ API

The public C++ surface is a runtime API for neural video codecs, not a
DCVC-RT-specific wrapper. Public API compatibility follows the release policy
below. Pin the NVCR revision, codec/provider IDs, stream versions, and artifact
manifest when integrating.

## Values and ownership

- `Frame` owns pixels, dimensions, format, and timestamp.
- `Packet` owns one application payload, timestamp, frame type, and metadata.
- `AccessUnit` is a bounded codec unit; `AccessUnitIO` reads NVAU v1/v2 and
  writes the selected supported form.
- `Result<T>` returns a value or a structured `Error`.

The current CLI boundary is planar 8-bit YUV420. Other format enum values are
not independent product support.

## Session lifecycle

Encoder and decoder sessions expose send/receive, flush, and reset. The Runtime
facade also exposes aggregate state and statistics. Draining means receiving
until `end_of_stream` after `flush()`; there is no separate `drain()` method.
The generic contract permits delayed output, grouped access units, multiple
decoded frames per access unit, and frame reordering even though the current
DCVC-RT runtime emits one output per input. A successful send consumes its
input; output readiness is reported by the matching receive method. Callers
must not resubmit input after receive returns `try_again`.

```cpp
#include <nvcr/nvcr.hpp>
#include <iostream>

int submit(nvcr::Runtime& runtime, const nvcr::Frame& frame) {
    if (auto sent = runtime.send_frame(frame); !sent) {
        std::cerr << sent.error().describe() << '\n';
        return 1;
    }

    for (;;) {
        auto packet = runtime.receive_access_unit();
        if (packet) {
            // Forward packet.value() to the application/container mapping.
            continue;
        }
        if (packet.error().code() == nvcr::ErrorCode::try_again) {
            return 0;
        }
        std::cerr << packet.error().describe() << '\n';
        return 1;
    }
}
```

After the final input, flush the relevant direction and keep receiving until
`ErrorCode::end_of_stream`. Use `flush_encoder()`, `reset_encoder()`,
`flush_decoder()`, and `reset_decoder()` when the directions must be controlled
independently. The facade's `flush()` and `reset()` remain shared compatibility
operations. `try_again` means output is not ready; it is not a backend failure.

Convenience `encode(const Frame&)` and `decode(const Packet&)` methods remain
available to callers that require exactly one immediate output. The CLI uses
the session lifecycle above so it can drive delayed and multi-output codecs.
Calls are serialized per runtime because codec state is mutable.

## Recordings

`SequenceWriter` and `SequenceReader` handle the [`.nvcr` files](bitstream.md#development-sequence-file-nvcs-version-2)
of the CLI, so an application needs no parser of its own and reads files from earlier
versions too:

```cpp
std::ifstream file("clip.nvcr", std::ios::binary);
nvcr::SequenceReader reader(file);
if (!reader.read_header()) return not_a_recording();
for (;;) {
    auto packet = reader.read();
    if (!packet) return report(packet.error());  // damaged, or cut off
    if (!packet.value()) break;                  // the end
    play(*packet.value());
}
```

To play from another time, reset the decoder and call `reader.seek(time)`. The next packet is
then the last keyframe that is not after that time; decode from there and show the pictures
from `time` on.

## Construction and registration

`nvcr/open.hpp` covers the common case: `register_builtin_components()`, then
`configuration_for(options)`, which finds the engine bundle for a codec and
picture size as the CLI does, then `Runtime::create(configuration)`.

Applications that need more control register their built-in codec and provider
entries, set `RuntimeConfiguration::codec.id` and `provider.id`, then call
`Runtime::create(configuration)`. The runtime resolves the codec adapter and
provider-session factories through `RuntimeServices` and gives the selected
provider session to the adapter. The adapter returns complete encoder and
decoder sessions. Generic runtime code does not name DCVC-RT or TensorRT.

The registry is static in the current release. Test codec/provider entries are
linked only for contract coverage. They do not establish additional products
or CPU neural inference.

## C interface

`nvcr/nvcr_c.h` exposes the same sessions to C and to languages that call C. It
compiles as C99 and is part of the `nvcr` library.

```c
#include <nvcr/nvcr_c.h>

nvcr_options options;
nvcr_context* encoder;
char error[256];

nvcr_options_init(&options);
options.width = 1920;
options.height = 1080;
if (nvcr_open(&options, &encoder, error, sizeof error) != NVCR_OK) {
    fprintf(stderr, "%s\n", error);
    return 1;
}
/* For each picture, and once more after nvcr_flush_encoder(encoder): */
nvcr_send_picture(encoder, &picture);
while (nvcr_receive_packet(encoder, &packet) == NVCR_OK) {
    write_packet(packet.data, packet.size, packet.pts, packet.keyframe);
}
nvcr_close(encoder);
```

- Pictures are 8-bit YUV 4:2:0 planes with a stride each; input is copied. Output
  pointers belong to the context and last until the next receive of the same kind.
- Timestamps are opaque: whatever goes in with a picture comes out with it.
- A decoder calls `nvcr_probe` on the first keyframe packet and passes what it
  returns to `nvcr_open`: the size, the numerics, and `model_id` as the codec.
- A packet is one access unit. Containers must keep packet boundaries and order,
  and start playback at a packet marked `keyframe`.
- DCVC-UF holds pictures back and returns packets of up to eight, which store the
  timestamps of their pictures. Give those in microseconds.
- Failures return a negative status; `nvcr_last_error` has the message. C++
  exceptions do not cross the interface.

`tests/c_api_tests.c` is a complete encoder and decoder.

## Codec/provider ownership

`codec::ICodecAdapter` owns codec semantics through the sessions it creates:
options, GOP/frame types, reference state, buffering, output cardinality,
entropy meaning, and codec-private payloads.

`provider::experimental::IProviderSession` owns executable stages, buffers,
synchronization, execution, and provider failures. CUDA, TensorRT, and DCVC-RT
implementation types do not cross the public provider headers.

The TensorRT registry entry creates the real provider session used by
production. The selected DCVC-RT adapter composes that session with its codec
orchestration behind the current backend facade. The older component-level
`IExecutionProvider` API remains available to artifact clients and fixtures,
but TensorRT no longer registers an unused implementation of it.

## Configuration and errors

`RuntimeConfiguration` separates runtime, codec, provider, artifact-selection,
and stream-policy scopes. Together they cover public model/bitstream IDs,
provider and device, engine selection, QP/GOP, packet bounds, memory policy,
TensorRT mode, and diagnostics. The complete configuration is validated before
provider-session and codec-session initialization.

For rebuilt 1.0.x clients, the original flat `RuntimeConfiguration` fields,
`codec::Components`, `ICodecAdapter::create_components()`, and provider
`component_factory` remain source-compatible shims. Runtime construction
reconciles flat fields into the scoped groups before validation. New
integrations should use the scoped configuration and codec/provider sessions.

Structured errors cover invalid state, malformed stream, missing artifact or
provider, incompatible target/version/precision, digest mismatch, distribution
restriction, and backend failure. Preserve category, subsystem, and message
when mapping errors into an application.

## Stability boundary

NVCR follows semantic versioning: patch and minor releases preserve public API
compatibility, while breaking changes require a major release. Applications
should be rebuilt when upgrading; cross-release ABI compatibility is not
guaranteed.

A live sender can steer a running encoder, always with effect on the next packet:

- `nvcr_set_bit_rate` whenever the link changes, or `nvcr_set_qp`.
- `nvcr_request_keyframe` when a receiver joins.
- `nvcr_recover` when a receiver lost a packet, with the time of the last picture it
  decoded. The next packet then builds on that picture's state, which takes far fewer bits
  than a keyframe ([evidence](../evidence/recovery-rtx4070-20261225.md)). It needs exact
  numerics, `nvcr.fx.v1`, and an encoder that keeps enough earlier states: set
  `kept_states` to the pictures, or for DCVC-UF the groups of eight, that pass from a loss
  until the sender hears of it, a round trip and a little more. Without that, or if the
  state is gone, the next packet is a keyframe.

A recording of all packets that such an encoder sent plays if the decoder's `kept_states`
is what `nvcr_probe` reports; `nvcr decode` sets it. The decoder of a live stream needs none.

A receiver sees a lost packet as `NVCR_ERROR_MISSING_REFERENCE` at the next one, or as
`NVCR_ERROR_INVALID_DATA` if the packets have no numbers, and until the sender reacts it can go on
handing packets to its decoder. The C++ `Runtime` has the same functions.

`nvcr_stream_header` gives a container what to store about the whole stream, if later NVCR
versions will go on reading it: exact [DCVC-RT](spec/dcvc-rt-v1.md) and
[DCVC-UF](spec/dcvc-uf-v1.md). `NVCR_ERROR_UNSUPPORTED_FORMAT`
says that a stream needs a newer NVCR; damaged data is `NVCR_ERROR_INVALID_DATA`.

The C interface changes incompatibly only together with `NVCR_C_API_VERSION`. Its
functions are additive between releases, but binaries should still be rebuilt when
upgrading.

A hardware-frame ownership contract and a native Windows interface are planned
work, not current API guarantees. The [FFmpeg wrapper](ffmpeg.md) is experimental. See
[Architecture](architecture.md) and [Scope and support](scope-and-support.md).
