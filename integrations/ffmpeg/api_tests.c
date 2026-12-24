/* Drives libnvcr through libavcodec the way a player or transcoder would:
 * delayed output, drain, flush, reuse, and starting between keyframes.
 *
 *     api_tests ENGINE_DIR CLIP.yuv WIDTH HEIGHT [CODEC [PROVIDER]]
 */
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FRAMES = 20, GOP = 8, STEP = 512, START = 1000 };

static const char *codec = "dcvc-rt", *provider;

static void expect(int condition, const char *message) {
    if (condition) return;
    fprintf(stderr, "FAILED: %s\n", message);
    exit(1);
}

static AVCodecContext *open_codec(const AVCodec *implementation, const char *engine_dir, int width, int height) {
    expect(implementation != NULL, "libnvcr is registered");
    AVCodecContext *context = avcodec_alloc_context3(implementation);
    if (av_codec_is_encoder(implementation)) {
        context->width = width;
        context->height = height;
        context->pix_fmt = AV_PIX_FMT_YUV420P;
        context->time_base = (AVRational){1, 25 * STEP};
        context->gop_size = GOP;
        context->flags |= AV_CODEC_FLAG_FRAME_DURATION;
        av_opt_set(context->priv_data, "nvcr_codec", codec, 0);
    } else {
        context->pkt_timebase = (AVRational){1, 25 * STEP};
    }
    av_opt_set(context->priv_data, "engine_dir", engine_dir, 0);
    if (provider != NULL) av_opt_set(context->priv_data, "provider", provider, 0);
    expect(avcodec_open2(context, implementation, NULL) == 0, "the codec opens");
    return context;
}

/* Encodes the clip and returns the number of packets. */
static int encode(AVCodecContext *encoder, const char *clip, AVPacket *packets[FRAMES]) {
    FILE *input = fopen(clip, "rb");
    expect(input != NULL, "the clip opens");
    AVFrame *frame = av_frame_alloc();
    int64_t next = START;
    int count = 0;
    for (int index = 0; index <= FRAMES; ++index) {
        av_frame_unref(frame);
        frame->format = encoder->pix_fmt;
        frame->width = encoder->width;
        frame->height = encoder->height;
        frame->pts = START + index * STEP;
        frame->duration = STEP;
        expect(av_frame_get_buffer(frame, 0) == 0, "a frame is allocated");
        for (int plane = 0; index < FRAMES && plane < 3; ++plane)
            for (int row = 0; row < frame->height >> (plane > 0); ++row)
                expect(fread(frame->data[plane] + row * frame->linesize[plane], frame->width >> (plane > 0), 1,
                             input) == 1, "the clip is long enough");
        expect(avcodec_send_frame(encoder, index < FRAMES ? frame : NULL) == 0, "a frame is accepted");
        AVPacket *packet = av_packet_alloc();
        int status;
        while ((status = avcodec_receive_packet(encoder, packet)) == 0) {
            expect(packet->pts == next && packet->dts == next, "each packet starts where the last one ended");
            expect(packet->duration > 0 && packet->duration % STEP == 0, "a packet lasts as long as its pictures");
            expect(count > 0 || (packet->flags & AV_PKT_FLAG_KEY), "the first packet is a keyframe");
            next += packet->duration;
            packets[count++] = packet;
            packet = av_packet_alloc();
        }
        expect(status == (index < FRAMES ? AVERROR(EAGAIN) : AVERROR_EOF), "the encoder asks for input, then ends");
        av_packet_free(&packet);
    }
    expect(next == START + FRAMES * STEP, "draining delivers every picture");
    expect(avcodec_send_frame(encoder, frame) == AVERROR_EOF, "a drained encoder takes no frames");
    av_frame_free(&frame);
    fclose(input);
    return count;
}

/* Decodes the packets from first on. Returns the pictures by index; NULL where none came out. */
static void decode(AVCodecContext *decoder, AVPacket **packets, int first, int count, AVFrame *pictures[FRAMES]) {
    int64_t last = -1;
    memset(pictures, 0, FRAMES * sizeof(*pictures));
    for (int index = first; index <= count; ++index) {
        expect(avcodec_send_packet(decoder, index < count ? packets[index] : NULL) == 0, "a packet is accepted");
        AVFrame *frame = av_frame_alloc();
        int status;
        while ((status = avcodec_receive_frame(decoder, frame)) == 0) {
            const int64_t position = (frame->pts - START) / STEP;
            expect(frame->pts == START + position * STEP && frame->duration == STEP, "a picture has its own time");
            expect(position > last && position < FRAMES, "pictures come in order");
            expect(!!(frame->flags & AV_FRAME_FLAG_KEY) == !!(packets[index]->flags & AV_PKT_FLAG_KEY),
                   "keyframes are flagged");
            last = position;
            pictures[position] = frame;
            frame = av_frame_alloc();
        }
        expect(status == (index < count ? AVERROR(EAGAIN) : AVERROR_EOF), "the decoder asks for input, then ends");
        av_frame_free(&frame);
    }
}

static void expect_same_picture(const AVFrame *left, const AVFrame *right) {
    for (int plane = 0; plane < 3; ++plane)
        for (int row = 0; row < left->height >> (plane > 0); ++row)
            expect(memcmp(left->data[plane] + row * left->linesize[plane],
                          right->data[plane] + row * right->linesize[plane], left->width >> (plane > 0)) == 0,
                   "pictures are identical");
}

int main(int argc, char **argv) {
    expect(argc >= 5 && argc <= 7, "usage: api_tests ENGINE_DIR CLIP.yuv WIDTH HEIGHT [CODEC [PROVIDER]]");
    if (argc > 5) codec = argv[5];
    if (argc > 6) provider = argv[6];
    const int width = atoi(argv[3]), height = atoi(argv[4]);
    AVPacket *packets[FRAMES], *again[FRAMES];
    AVFrame *pictures[FRAMES], *late[FRAMES];

    AVCodecContext *encoder = open_codec(avcodec_find_encoder_by_name("libnvcr"), argv[1], width, height);
    const int count = encode(encoder, argv[2], packets);
    avcodec_flush_buffers(encoder);
    expect(encode(encoder, argv[2], again) == count, "a flushed encoder starts afresh");
    int second = 1; /* keyframe */
    while (second < count && !(packets[second]->flags & AV_PKT_FLAG_KEY)) ++second;
    expect(second < count, "keyframes repeat");
    const int restart = (int)((packets[second]->pts - START) / STEP);
    for (int index = 0; index < count; ++index) {
        expect(packets[index]->size == again[index]->size &&
                   memcmp(packets[index]->data, again[index]->data, packets[index]->size) == 0,
               "and repeats its packets");
        av_packet_free(&again[index]);
    }

    AVCodecContext *decoder = open_codec(avcodec_find_decoder_by_name("libnvcr"), argv[1], width, height);
    decode(decoder, packets, 0, count, pictures);
    avcodec_flush_buffers(decoder);
    decode(decoder, packets, 1, count, late);
    for (int index = 0; index < FRAMES; ++index) {
        expect(pictures[index] != NULL, "every picture comes back");
        expect((late[index] != NULL) == (index >= restart), "decoding starts at the next keyframe");
        if (late[index] != NULL) expect_same_picture(pictures[index], late[index]);
        av_frame_free(&pictures[index]);
        av_frame_free(&late[index]);
    }
    for (int index = 0; index < count; ++index) av_packet_free(&packets[index]);
    avcodec_free_context(&encoder);
    avcodec_free_context(&decoder);
    printf("libnvcr passes the libavcodec checks with %s: %d pictures in %d packets\n", codec, FRAMES, count);
    return 0;
}
