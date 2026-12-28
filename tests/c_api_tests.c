/*
 * The C interface, from C.
 *
 * nvcr_c_api_tests                                    test codec, no engine
 * nvcr_c_api_tests ENGINE_DIR IN.yuv WIDTH HEIGHT FRAMES OUT.yuv [NUMERICS]
 *                                                     DCVC-RT round trip, GOP 4
 */

#include <nvcr/nvcr_c.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void register_delayed_test_codec(void);

static int failures = 0;

static void expect(int condition, const char* message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

enum { WIDTH = 6, HEIGHT = 4, FRAMES = 5, PAD = 3 };

static uint8_t sample(int frame, int plane, int row, int column) {
    return (uint8_t)(frame * 50 + plane * 17 + row * 7 + column);
}

/* Planes with padded rows; stored bottom-up when flipped. */
static void fill(uint8_t* store, nvcr_picture* picture, int frame, int flipped) {
    memset(store, 0xEE, 3 * (WIDTH + PAD) * HEIGHT);
    memset(picture, 0, sizeof *picture);
    for (int plane = 0; plane < 3; ++plane) {
        const int rows = plane == 0 ? HEIGHT : HEIGHT / 2;
        const int columns = plane == 0 ? WIDTH : WIDTH / 2;
        const int stride = columns + PAD;
        uint8_t* base = store + plane * (WIDTH + PAD) * HEIGHT;
        for (int row = 0; row < rows; ++row) {
            uint8_t* line = base + (flipped ? rows - 1 - row : row) * stride;
            for (int column = 0; column < columns; ++column) line[column] = sample(frame, plane, row, column);
        }
        picture->planes[plane] = flipped ? base + (rows - 1) * stride : base;
        picture->strides[plane] = flipped ? -stride : stride;
    }
    picture->width = WIDTH;
    picture->height = HEIGHT;
    picture->pts = 1000 - frame * 333; /* opaque: any value and order comes back */
}

static int same(const nvcr_picture* picture, int frame) {
    if (picture->width != WIDTH || picture->height != HEIGHT || picture->pts != 1000 - frame * 333) return 0;
    for (int plane = 0; plane < 3; ++plane) {
        for (int row = 0; row < (plane == 0 ? HEIGHT : HEIGHT / 2); ++row) {
            for (int column = 0; column < (plane == 0 ? WIDTH : WIDTH / 2); ++column) {
                if (picture->planes[plane][row * picture->strides[plane] + column] !=
                    sample(frame, plane, row, column)) return 0;
            }
        }
    }
    return 1;
}

static nvcr_context* open_test_codec(void) {
    nvcr_options options;
    nvcr_context* context = NULL;
    char error[256];
    nvcr_options_init(&options);
    options.codec = "delayed-test-codec";
    options.provider = "test-cpu";
    options.engine_dir = ".";
    if (nvcr_open(&options, &context, error, sizeof error) != NVCR_OK) {
        fprintf(stderr, "FAIL: open: %s\n", error);
        ++failures;
    }
    return context;
}

static void lifecycle(void) {
    uint8_t store[3 * (WIDTH + PAD) * HEIGHT];
    uint8_t packets[FRAMES][256];
    size_t sizes[FRAMES];
    int64_t times[FRAMES];
    int count = 0;
    nvcr_picture picture;
    nvcr_packet packet;
    nvcr_status status;
    nvcr_context* context = open_test_codec();
    if (context == NULL) return;

    expect(nvcr_receive_packet(context, &packet) == NVCR_TRY_AGAIN, "no output before input");
    for (int frame = 0; frame <= FRAMES; ++frame) {
        if (frame < FRAMES) {
            fill(store, &picture, frame, frame % 2);
            expect(nvcr_send_picture(context, &picture) == NVCR_OK, "a picture is accepted");
            memset(store, 0, sizeof store); /* the picture was copied */
        } else {
            expect(nvcr_flush_encoder(context) == NVCR_OK, "the encoder flushes");
        }
        while ((status = nvcr_receive_packet(context, &packet)) == NVCR_OK) {
            if (count < FRAMES && packet.size <= sizeof packets[0]) {
                memcpy(packets[count], packet.data, packet.size);
                sizes[count] = packet.size;
                times[count] = packet.pts;
                expect(packet.keyframe == (count == 0), "only the first packet is a keyframe");
            }
            ++count;
        }
        expect(status == (frame < FRAMES ? NVCR_TRY_AGAIN : NVCR_END_OF_STREAM), "receive drains with a status");
        if (frame == 0) expect(count == 0, "the test codec delays its output");
    }
    expect(count == FRAMES, "every picture became a packet");
    fill(store, &picture, 0, 0);
    expect(nvcr_send_picture(context, &picture) == NVCR_ERROR_INVALID_STATE, "a flushed encoder refuses input");
    expect(nvcr_last_error(context)[0] != '\0', "a failure leaves a message");
    if (count != FRAMES) {
        nvcr_close(context);
        return;
    }

    for (int pass = 0; pass < 2; ++pass) {
        int decoded = 0;
        for (int index = 0; index <= FRAMES; ++index) {
            if (index < FRAMES) {
                expect(nvcr_send_packet(context, packets[index], sizes[index], times[index]) == NVCR_OK,
                       "a packet is accepted");
            } else {
                expect(nvcr_flush_decoder(context) == NVCR_OK, "the decoder flushes");
            }
            while ((status = nvcr_receive_picture(context, &picture)) == NVCR_OK) {
                expect(same(&picture, decoded), "a picture round-trips");
                ++decoded;
            }
        }
        expect(status == NVCR_END_OF_STREAM && decoded == FRAMES, "the decoder drains");
        expect(nvcr_reset_decoder(context) == NVCR_OK, "the decoder starts over after a reset");
    }
    expect(nvcr_reset_encoder(context) == NVCR_OK && nvcr_send_picture(context, &picture) != NVCR_ERROR_INVALID_STATE,
           "the encoder starts over after a reset");

    {
        nvcr_stream_info info;
        expect(nvcr_probe(packets[0], sizes[0], &info) == NVCR_OK && info.width == WIDTH &&
                   info.height == HEIGHT && strcmp(info.model_id, "test-codec") == 0 && info.numerics[0] == '\0',
               "a keyframe describes its stream");
        expect(nvcr_probe(packets[1], sizes[1], &info) == NVCR_TRY_AGAIN, "a predicted packet does not");
        expect(nvcr_probe(packets[0], 10, &info) == NVCR_ERROR_INVALID_DATA, "a truncated keyframe is invalid data");
        packets[0][0] = 0xC3; /* the marker of a compact predicted unit */
        expect(nvcr_probe(packets[0], sizes[0], &info) == NVCR_TRY_AGAIN, "a compact packet is predicted");
    }
    expect(nvcr_send_packet(context, packets[1], 7, 0) == NVCR_ERROR_INVALID_DATA, "a truncated packet is refused");
    nvcr_close(context);
}

/* A keyframe asked for in the middle: nothing is lost, and decoding can start there. */
static void live(void) {
    enum { REQUESTED = 2 };
    uint8_t store[3 * (WIDTH + PAD) * HEIGHT];
    int count = 0;
    nvcr_picture picture;
    nvcr_packet packet;
    nvcr_context* context = open_test_codec();
    nvcr_context* viewer = open_test_codec();
    if (context == NULL || viewer == NULL) return;
    for (int frame = 0; frame <= FRAMES; ++frame) {
        if (frame == REQUESTED) expect(nvcr_request_keyframe(context) == NVCR_OK, "a keyframe can be requested");
        if (frame < FRAMES) {
            fill(store, &picture, frame, 0);
            expect(nvcr_send_picture(context, &picture) == NVCR_OK, "and encoding goes on");
        } else {
            expect(nvcr_flush_encoder(context) == NVCR_OK, "up to the end");
        }
        while (nvcr_receive_packet(context, &packet) == NVCR_OK) {
            expect(packet.keyframe == (count == 0 || count == REQUESTED), "the next picture is the keyframe");
            if (count >= REQUESTED) { /* a viewer that joins there */
                expect(nvcr_send_packet(viewer, packet.data, packet.size, packet.pts) == NVCR_OK &&
                           nvcr_receive_picture(viewer, &picture) == NVCR_OK && same(&picture, count),
                       "a viewer can start at it");
            }
            ++count;
        }
    }
    expect(count == FRAMES, "pictures held back come out before it");
    expect(nvcr_request_keyframe(NULL) == NVCR_ERROR_INVALID_ARGUMENT, "a request needs a context");
    expect(nvcr_set_qp(context, 64) == NVCR_ERROR_INVALID_ARGUMENT, "a QP beyond 63 is refused");
    nvcr_close(viewer);
    nvcr_close(context);
}

static void arguments(void) {
    uint8_t store[3 * (WIDTH + PAD) * HEIGHT];
    nvcr_options options;
    nvcr_context* context = (nvcr_context*)store;
    nvcr_picture picture;
    char error[24];
    char message[256];

    expect(nvcr_version()[0] != '\0', "the version is known");
    expect(strcmp(nvcr_status_string(NVCR_ERROR_INVALID_DATA), "invalid data") == 0, "a status has a name");
    nvcr_options_init(NULL);
    nvcr_close(NULL);
    expect(nvcr_last_error(NULL)[0] == '\0', "no context, no message");
    expect(nvcr_send_picture(NULL, NULL) == NVCR_ERROR_INVALID_ARGUMENT, "a context is required");
    expect(nvcr_open(NULL, &context, NULL, 0) == NVCR_ERROR_INVALID_ARGUMENT && context == NULL,
           "options are required and the context is cleared");

    memset(&options, 0, sizeof options);
    expect(nvcr_open(&options, &context, NULL, 0) == NVCR_ERROR_INVALID_ARGUMENT, "options must be initialized");
    nvcr_options_init(&options);
    options.codec = "no-such-codec";
    memset(error, 'x', sizeof error);
    expect(nvcr_open(&options, &context, error, sizeof error) == NVCR_ERROR_NOT_FOUND, "an unknown codec is not found");
    expect(error[0] != '\0' && strlen(error) == sizeof error - 1, "a long message is cut to the buffer");
    nvcr_options_init(&options);
    options.engine_dir = "no-such-bundle";
    options.codec = "dcvcrt"; /* the model ID in a DCVC-RT stream */
    expect(nvcr_open(&options, &context, message, sizeof message) < 0 && strstr(message, "engine bundle") != NULL,
           "a stream's model ID selects its codec");
    options.codec = "any_mlvc_bundle-320x192";
    expect(nvcr_open(&options, &context, message, sizeof message) < 0 &&
               strstr(message, "any_mlvc_bundle") == NULL,
           "also when it names an MLVC bundle and canvas");
    options.codec = "dcvc-rt-edge";
    options.numerics = "nvcr.fx.v1";
    expect(nvcr_open(&options, &context, message, sizeof message) == NVCR_ERROR_INVALID_ARGUMENT &&
               strstr(message, "nvcr.fx.v2") != NULL,
           "a codec's 8-bit models have numerics of their own");
    options.numerics = NULL;
    expect(nvcr_open(&options, &context, message, sizeof message) == NVCR_ERROR_NOT_FOUND &&
               strstr(message, "dcvcrt-edge") != NULL,
           "without them a message says what to install");
    nvcr_options_init(&options);
    options.width = 4096;
    options.height = 2160;
    expect(nvcr_open(&options, &context, NULL, 0) < 0 && context == NULL, "a size without an engine fails to open");

    context = open_test_codec();
    if (context == NULL) return;
    fill(store, &picture, 0, 0);
    picture.strides[1] = 1;
    expect(nvcr_send_picture(context, &picture) == NVCR_ERROR_INVALID_ARGUMENT, "a stride shorter than a row is refused");
    fill(store, &picture, 0, 0);
    picture.planes[2] = NULL;
    expect(nvcr_send_picture(context, &picture) == NVCR_ERROR_INVALID_ARGUMENT, "all three planes are required");
    fill(store, &picture, 0, 0);
    picture.width = 5;
    expect(nvcr_send_picture(context, &picture) == NVCR_ERROR_INVALID_ARGUMENT, "odd sizes are refused");
    picture.width = 0;
    expect(nvcr_send_picture(context, &picture) == NVCR_ERROR_INVALID_ARGUMENT, "empty sizes are refused");
    expect(nvcr_send_packet(context, NULL, 5, 0) == NVCR_ERROR_INVALID_ARGUMENT, "packet data is required");
    nvcr_close(context);
}

/* What a container stores about the stream, and players read before anything else. */
static void stream_header(void) {
    enum { ID = 1, SYNTAX = 9, DIGEST = 32 };
    static const char text[] = "\1\7dcvc-rt\12dcvc-rt.v1\6dcvcrt\12nvcr.fx.v1";
    uint8_t header[sizeof text - 1 + DIGEST] = {0};
    const uint8_t* written = NULL;
    size_t size = 1;
    nvcr_stream_info info;
    nvcr_context* context = open_test_codec();
    expect(nvcr_stream_header(context, &written, &size) == NVCR_OK && size == 0,
           "a codec whose format can change has no stream header");
    nvcr_close(context);
    memcpy(header, text, sizeof text - 1);
    expect(nvcr_probe_header(header, sizeof header, &info) == NVCR_OK && strcmp(info.model_id, "dcvcrt") == 0 &&
               strcmp(info.numerics, "nvcr.fx.v1") == 0,
           "a stream header describes its stream");
    expect(nvcr_probe_header(header, sizeof header - 1, &info) == NVCR_ERROR_INVALID_DATA, "a cut one is invalid data");
    header[SYNTAX + 10] = '2';
    expect(nvcr_probe_header(header, sizeof header, &info) == NVCR_ERROR_UNSUPPORTED_FORMAT,
           "a newer syntax needs a newer NVCR");
    header[SYNTAX + 10] = '1';
    header[ID + 1] = 'x';
    expect(nvcr_probe_header(header, sizeof header, &info) == NVCR_ERROR_UNSUPPORTED_FORMAT, "and so does another codec");
}

static int check(nvcr_status status, const nvcr_context* context, const char* what) {
    if (status >= 0) return 1;
    fprintf(stderr, "%s: %s: %s\n", what, nvcr_status_string(status), nvcr_last_error(context));
    return 0;
}

/* Encodes and decodes with separate contexts, as FFmpeg does. */
static int round_trip(char** argv, const char* numerics) {
    const uint32_t width = (uint32_t)atoi(argv[3]);
    const uint32_t height = (uint32_t)atoi(argv[4]);
    const int frames = atoi(argv[5]);
    const size_t luma = (size_t)width * height;
    uint8_t* input = malloc(luma * 3 / 2);
    FILE* source = fopen(argv[2], "rb");
    FILE* output = fopen(argv[6], "wb");
    nvcr_options options;
    nvcr_context* encoder = NULL;
    nvcr_context* decoder = NULL;
    char error[512];
    int decoded = 0;
    size_t total = 0;
    if (input == NULL || source == NULL || output == NULL) return 1;
    nvcr_options_init(&options);
    options.engine_dir = argv[1];
    options.numerics = numerics;
    options.gop_size = 4;
    if (nvcr_open(&options, &encoder, error, sizeof error) != NVCR_OK) {
        fprintf(stderr, "open encoder: %s\n", error);
        return 1;
    }
    for (int frame = 0; frame < frames; ++frame) {
        nvcr_picture picture = {0};
        nvcr_packet packet;
        if (fread(input, 1, luma * 3 / 2, source) != luma * 3 / 2) return 1;
        picture.planes[0] = input;
        picture.planes[1] = input + luma;
        picture.planes[2] = input + luma + luma / 4;
        picture.strides[0] = (ptrdiff_t)width;
        picture.strides[1] = picture.strides[2] = (ptrdiff_t)width / 2;
        picture.width = width;
        picture.height = height;
        picture.pts = frame;
        if (!check(nvcr_send_picture(encoder, &picture), encoder, "send picture")) return 1;
        while (nvcr_receive_packet(encoder, &packet) == NVCR_OK) {
            nvcr_picture result;
            if (decoder == NULL) {
                nvcr_stream_info info;
                if (nvcr_probe(packet.data, packet.size, &info) != NVCR_OK || info.width != width ||
                    info.height != height) return 1;
                nvcr_options_init(&options);
                options.codec = info.model_id;
                options.engine_dir = argv[1];
                options.numerics = info.numerics;
                if (nvcr_open(&options, &decoder, error, sizeof error) != NVCR_OK) {
                    fprintf(stderr, "open decoder: %s\n", error);
                    return 1;
                }
            }
            total += packet.size;
            if (!check(nvcr_send_packet(decoder, packet.data, packet.size, packet.pts), decoder, "send packet")) return 1;
            while (nvcr_receive_picture(decoder, &result) == NVCR_OK) {
                if (result.pts != decoded++) return 1;
                for (int plane = 0; plane < 3; ++plane) {
                    for (uint32_t row = 0; row < (plane == 0 ? height : height / 2); ++row) {
                        fwrite(result.planes[plane] + (ptrdiff_t)row * result.strides[plane], 1,
                               plane == 0 ? width : width / 2, output);
                    }
                }
            }
        }
    }
    nvcr_close(encoder);
    nvcr_close(decoder);
    fclose(source);
    free(input);
    printf("%d of %d frames, %zu packet bytes\n", decoded, frames, total);
    return fclose(output) != 0 || decoded != frames;
}

int main(int argc, char** argv) {
    if (argc == 7 || argc == 8) return round_trip(argv, argc == 8 ? argv[7] : NULL);
    if (argc != 1) return 2;
    register_delayed_test_codec();
    arguments();
    lifecycle();
    live();
    stream_header();
    if (failures == 0) printf("NVCR C interface tests passed\n");
    return failures == 0 ? 0 : 1;
}
