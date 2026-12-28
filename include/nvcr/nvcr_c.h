#ifndef NVCR_NVCR_C_H
#define NVCR_NVCR_C_H

/*
 * C interface to NVCR's codec sessions.
 *
 * One nvcr_context encodes, decodes, or does both. Each direction follows the
 * same pattern: send input, receive until NVCR_TRY_AGAIN, and at the end flush
 * and receive until NVCR_END_OF_STREAM. A successful send consumes its input;
 * sending never returns NVCR_TRY_AGAIN.
 *
 * Use a context from one thread at a time. No C++ exception leaves a function.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Changes when a declaration here changes incompatibly. */
#define NVCR_C_API_VERSION 1

typedef struct nvcr_context nvcr_context;

typedef enum nvcr_status {
    NVCR_OK = 0,
    NVCR_TRY_AGAIN = 1,              /* receive: no output yet, send more input */
    NVCR_END_OF_STREAM = 2,          /* receive: flushed and drained */
    NVCR_ERROR_INVALID_ARGUMENT = -1,
    NVCR_ERROR_INVALID_STATE = -2,   /* for example, sending after a flush */
    NVCR_ERROR_INVALID_DATA = -3,    /* corrupt or truncated packet */
    NVCR_ERROR_NOT_FOUND = -4,       /* codec, provider or engine bundle is missing */
    NVCR_ERROR_INCOMPATIBLE = -5,    /* the stream, engine or device do not fit together */
    NVCR_ERROR_NO_MEMORY = -6,
    NVCR_ERROR_EXTERNAL = -7,        /* the inference runtime or device failed */
    NVCR_ERROR_INTERNAL = -8,
    NVCR_ERROR_MISSING_REFERENCE = -9, /* the packet builds on one that was not decoded */
    NVCR_ERROR_UNSUPPORTED_FORMAT = -10 /* the stream needs a newer NVCR */
} nvcr_status;

/* Set with nvcr_options_init, then change what you need. */
typedef struct nvcr_options {
    size_t struct_size;       /* set by nvcr_options_init */
    const char* codec;        /* NULL: "dcvc-rt"; "<codec>-edge": its 8-bit models for small devices,
                                 experimental; a decoder passes model_id from nvcr_probe */
    const char* provider;     /* NULL: the codec's default */
    const char* engine_dir;   /* NULL: NVCR_ENGINE_DIR, then the installed bundle for the size */
    const char* numerics;     /* NULL: that of the codec's name or model files, else native; a decoder
                                 takes it from nvcr_probe */
    int32_t device_id;        /* other than 0: use the context only on the thread that opened it */
    uint32_t width;           /* picture size; selects an installed bundle */
    uint32_t height;
    uint32_t qp;              /* 0 to 63, encoder only */
    uint32_t gop_size;        /* 0: the codec's default, encoder only */
    /*
     * How many earlier states to keep, at most 64. An encoder can go back so many
     * packets in nvcr_recover. A decoder of a live stream needs none; one of a
     * recording of all that was sent needs what nvcr_probe says.
     */
    uint32_t kept_states;
} nvcr_options;

/* YUV 4:2:0, 8 bits, planes Y, U, V. A stride may be negative. */
typedef struct nvcr_picture {
    const uint8_t* planes[3];
    ptrdiff_t strides[3];
    uint32_t width;           /* even */
    uint32_t height;          /* even */
    int64_t pts;              /* returned unchanged with the matching output */
} nvcr_picture;

typedef struct nvcr_packet {
    const uint8_t* data;
    size_t size;
    int64_t pts;
    int keyframe;             /* decoding can start here */
} nvcr_packet;

typedef struct nvcr_stream_info {
    uint32_t width;
    uint32_t height;
    char model_id[129];
    char numerics[129];       /* empty: native */
    uint8_t kept_states;      /* of the encoder; for the decoder of a recording */
} nvcr_stream_info;

/* The library version, for example "1.8.0". */
const char* nvcr_version(void);
const char* nvcr_status_string(nvcr_status status);

void nvcr_options_init(nvcr_options* options);

/*
 * Loads the engines. On failure *context is NULL and, if error is not NULL, it
 * receives a message of at most error_size bytes including the terminator.
 */
nvcr_status nvcr_open(
    const nvcr_options* options, nvcr_context** context, char* error, size_t error_size);
void nvcr_close(nvcr_context* context);

/* The message of the last failed call on this context; never NULL. */
const char* nvcr_last_error(const nvcr_context* context);

/*
 * What a container should store about the whole stream, such as CodecPrivate in
 * Matroska. *size is 0 if the format of the stream can still change: such a
 * stream may not play with another NVCR version. *header stays valid until the
 * next call or nvcr_close.
 */
nvcr_status nvcr_stream_header(nvcr_context* context, const uint8_t** header, size_t* size);

/* Encoding. The picture is copied. */
nvcr_status nvcr_send_picture(nvcr_context* context, const nvcr_picture* picture);
/* packet->data stays valid until the next nvcr_receive_packet or nvcr_close. */
nvcr_status nvcr_receive_packet(nvcr_context* context, nvcr_packet* packet);
nvcr_status nvcr_flush_encoder(nvcr_context* context);
/* Drops pending output; the next picture starts a new sequence. */
nvcr_status nvcr_reset_encoder(nvcr_context* context);

/*
 * Live encoding, between any two pictures. After nvcr_request_keyframe the next
 * picture becomes a keyframe, for a receiver that joins late or lost a packet;
 * packets the encoder still held back come out before it. nvcr_set_bit_rate
 * chooses the QP of every packet from the next one on to keep to a rate; call it
 * again when the link changes, and give each pts in microseconds. nvcr_set_qp
 * ends that and sets a QP, 0 to 63.
 */
nvcr_status nvcr_request_keyframe(nvcr_context* context);
/*
 * For a receiver that lost a packet. last_pts is that of the last picture it
 * decoded: the next packet builds on the state from there, and the receiver can
 * decode it. That takes far fewer bits than a keyframe. It needs numerics
 * "nvcr.fx.v1" or "nvcr.fx.v2" and kept_states in the options; if the encoder
 * does not go back that far, it is as after nvcr_request_keyframe. Until then the
 * receiver gets NVCR_ERROR_MISSING_REFERENCE for each packet, which leaves its
 * state as it was.
 */
nvcr_status nvcr_recover(nvcr_context* context, int64_t last_pts);
nvcr_status nvcr_set_bit_rate(nvcr_context* context, uint64_t bits_per_second);
nvcr_status nvcr_set_qp(nvcr_context* context, uint32_t qp);

/*
 * Reads what a decoder needs from a keyframe packet, before nvcr_open. Returns
 * NVCR_TRY_AGAIN for a packet that is not a keyframe.
 */
nvcr_status nvcr_probe(const uint8_t* data, size_t size, nvcr_stream_info* info);
/*
 * The same from what nvcr_stream_header gave, but for the picture size and the
 * kept states, which are 0. NVCR_ERROR_UNSUPPORTED_FORMAT if this version cannot
 * read the stream.
 */
nvcr_status nvcr_probe_header(const uint8_t* header, size_t size, nvcr_stream_info* info);

/*
 * Decoding. The packet is one nvcr_packet, whole; it is copied. Its pts comes
 * back with its picture. A codec that puts several pictures in a packet stores
 * the pts of each in the stream instead; give those in microseconds.
 */
nvcr_status nvcr_send_packet(nvcr_context* context, const uint8_t* data, size_t size, int64_t pts);
/* picture->planes stay valid until the next nvcr_receive_picture or nvcr_close. */
nvcr_status nvcr_receive_picture(nvcr_context* context, nvcr_picture* picture);
nvcr_status nvcr_flush_decoder(nvcr_context* context);
/* For seeking: drops pending output; the next packet must be a keyframe. */
nvcr_status nvcr_reset_decoder(nvcr_context* context);

#ifdef __cplusplus
}
#endif

#endif /* NVCR_NVCR_C_H */
