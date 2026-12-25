# NVCR architecture

NVCR is a runtime for neural video codecs, not a codec model itself. A codec
integration supplies compression behaviour; an execution provider runs that
integration on the available hardware. Today, NVCR integrates DCVC-RT through
TensorRT. The same boundaries leave room for other codecs and providers.

The [front-page system diagram](../README.md#architecture) shows the main
components: application, NVCR runtime, codec integration, execution provider,
engine catalog, and `NVAU` output. The diagrams below explain what happens to a
video and how NVCR can grow without becoming tied to DCVC-RT.

## Encode and decode flow

```mermaid
flowchart TB
    subgraph Encode
        Raw[Raw video frames] --> E1[NVCR]
        E1 --> E2[DCVC-RT]
        E2 --> E3[TensorRT]
        E3 --> E4[rANS]
        E4 --> Stream[NVAU / .nvcr]
    end
    subgraph Decode
        Stream2[NVAU / .nvcr] --> D1[NVCR]
        D1 --> D2[DCVC-RT]
        D2 --> D3[TensorRT]
        D3 --> D4[rANS]
        D4 --> Output[Reconstructed video frames]
    end
```

For encoding, the NVCR facade passes frames to the selected codec session.
DCVC-RT chooses I/P semantics, uses TensorRT for learned-model execution and
rANS for entropy coding, then writes the result through the common bounded
`NVAU` format. Decoding follows the same ownership path in reverse. Buffering
and output queues stay in the codec sessions, so the facade does not assume one
output per input.

## Extensibility

```mermaid
flowchart TB
    Runtime[NVCR Runtime]
    Runtime --> Codecs[Codecs]
    Runtime --> Providers[Providers]
    Codecs --> DCVCRT[DCVC-RT]
    Codecs --> FutureCodec[Future codec]
    Providers --> TensorRT[TensorRT]
    Providers --> FutureProvider[Future provider]
    Runtime --> Contract[Common runtime and NVAU contract]
    Codecs --> Contract
    Providers --> Contract
```

DCVC-RT and TensorRT are the current working pair, not NVCR's definition. New
integrations use the same runtime and `NVAU` contract while keeping their own
codec payload and hardware implementation details.

## Where NVCR ends

NVCR turns pictures into access units, and access units back into pictures. Getting the units
from one device to another is the job of a streaming layer above it. One rule separates the two:

> The streaming layer never looks inside a unit, and NVCR never looks at the network.

Packets, resending, redundancy, measuring the link, clocks, sessions, encryption, cameras and
screens are therefore not part of NVCR. Where a feature needs both, the streaming layer decides
and NVCR carries it out:

| | The streaming layer | NVCR |
|---|---|---|
| Bit rate | measures the link and picks a rate | keeps the units to that rate: `set_bit_rate` |
| Receiver that joins | asks for a keyframe | makes the next unit one: `request_keyframe` |
| Lost unit | gets it again, or gives it up | refuses a unit that builds on it: `missing_reference` |
| Repair | says which picture the receiver had last | continues from that picture: `recover` |
| Recording | sends it, jumps in it, changes quality | writes and reads the file: `SequenceWriter`, `SequenceReader` |

Of a unit, the streaming layer knows the bytes, the time, and whether it is a keyframe. If it has
to know more than that, a call is missing in NVCR. The [API reference](reference.md#stability-boundary)
describes the calls for live encoding.

For public C++ types, see the [API reference](reference.md). For the current
DCVC-RT integration, see [DCVC-RT integration](dcvcrt-integration.md). For
`NVAU` fields and byte layout, see [Bitstreams and access units](bitstream.md).
