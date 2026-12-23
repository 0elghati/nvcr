/* Drives libnvcr through libavcodec the way a player or transcoder would:
 * delayed drain, flush, reuse, and starting between keyframes.
 *
 *     api_tests ENGINE_DIR CLIP.yuv WIDTH HEIGHT
 */
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FRAMES = 10, GOP = 4, STEP = 512 };

static void expect(int condition, const char *message) {
    if (condition) return;
    fprintf(stderr, "FAILED: %s\n", message);
    exit(1);
}

static AVCodecContext *open_codec(const AVCodec *codec, const char *engine_dir, int width, int height) {
    expect(codec != NULL, "libnvcr is registered");
    AVCodecContext *context = avcodec_alloc_context3(codec);
    if (av_codec_is_encoder(codec)) {
        context->width = width;
        context->height = height;
        context->pix_fmt = AV_PIX_FMT_YUV420P;
        context->time_base = (AVRational){1, 25 * STEP};
        context->gop_size = GOP;
        context->flags |= AV_CODEC_FLAG_FRAME_DURATION;
    }
    av_opt_set(context->priv_data, "engine_dir", engine_dir, 0);
    expect(avcodec_open2(context, codec, NULL) == 0, "the codec opens");
    return context;
}

static void encode(AVCodecContext *encoder, const char *clip, AVPacket *packets[FRAMES]) {
    FILE *input = fopen(clip, "rb");
    expect(input != NULL, "the clip opens");
    AVFrame *frame = av_frame_alloc();
    for (int index = 0; index < FRAMES; ++index) {
        av_frame_unref(frame);
        frame->format = encoder->pix_fmt;
        frame->width = encoder->width;
        frame->height = encoder->height;
        frame->pts = 1000 + index * STEP;
        frame->duration = STEP;
        expect(av_frame_get_buffer(frame, 0) == 0, "a frame is allocated");
        for (int plane = 0; plane < 3; ++plane)
            for (int row = 0; row < frame->height >> (plane > 0); ++row)
                expect(fread(frame->data[plane] + row * frame->linesize[plane], frame->width >> (plane > 0), 1,
                             input) == 1, "the clip is long enough");
        expect(avcodec_send_frame(encoder, frame) == 0, "a frame is accepted");
        packets[index] = av_packet_alloc();
        expect(avcodec_receive_packet(encoder, packets[index]) == 0, "every frame gives a packet");
        expect(packets[index]->pts == frame->pts && packets[index]->dts == frame->pts, "timestamps pass through");
        expect(packets[index]->duration == STEP, "the duration passes through");
        expect(!!(packets[index]->flags & AV_PKT_FLAG_KEY) == (index % GOP == 0), "keyframes follow the GOP");
    }
    AVPacket *extra = av_packet_alloc();
    expect(avcodec_receive_packet(encoder, extra) == AVERROR(EAGAIN), "no packet without a frame");
    expect(avcodec_send_frame(encoder, NULL) == 0, "the encoder drains");
    expect(avcodec_receive_packet(encoder, extra) == AVERROR_EOF, "nothing is delayed");
    expect(avcodec_send_frame(encoder, frame) == AVERROR_EOF, "a drained encoder takes no frames");
    av_packet_free(&extra);
    av_frame_free(&frame);
    fclose(input);
}

/* Decodes packets [first, FRAMES) and returns the pictures by packet index; NULL where none came out. */
static void decode(AVCodecContext *decoder, AVPacket *packets[FRAMES], int first, AVFrame *pictures[FRAMES]) {
    memset(pictures, 0, FRAMES * sizeof(*pictures));
    for (int index = first; index <= FRAMES; ++index) {
        expect(avcodec_send_packet(decoder, index < FRAMES ? packets[index] : NULL) == 0, "a packet is accepted");
        AVFrame *frame = av_frame_alloc();
        const int status = avcodec_receive_frame(decoder, frame);
        if (status == 0) {
            expect(index < FRAMES && frame->pts == packets[index]->pts, "pictures come in order with their time");
            expect(!!(frame->flags & AV_FRAME_FLAG_KEY) == (index % GOP == 0), "keyframes are flagged");
            pictures[index] = frame;
            continue;
        }
        expect(status == (index < FRAMES ? AVERROR(EAGAIN) : AVERROR_EOF), "only a skipped packet gives nothing");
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
    expect(argc == 5, "usage: api_tests ENGINE_DIR CLIP.yuv WIDTH HEIGHT");
    const int width = atoi(argv[3]), height = atoi(argv[4]);
    AVPacket *packets[FRAMES], *again[FRAMES];
    AVFrame *pictures[FRAMES], *late[FRAMES];

    AVCodecContext *encoder = open_codec(avcodec_find_encoder_by_name("libnvcr"), argv[1], width, height);
    encode(encoder, argv[2], packets);
    avcodec_flush_buffers(encoder);
    encode(encoder, argv[2], again);
    for (int index = 0; index < FRAMES; ++index)
        expect(packets[index]->size == again[index]->size &&
                   memcmp(packets[index]->data, again[index]->data, packets[index]->size) == 0,
               "a flushed encoder starts afresh");

    AVCodecContext *decoder = open_codec(avcodec_find_decoder_by_name("libnvcr"), argv[1], width, height);
    decode(decoder, packets, 0, pictures);
    avcodec_flush_buffers(decoder);
    decode(decoder, packets, 1, late);
    for (int index = 0; index < FRAMES; ++index) {
        expect(pictures[index] != NULL, "every packet gives a picture");
        expect((late[index] != NULL) == (index >= GOP), "decoding starts at the next keyframe");
        if (late[index] != NULL) expect_same_picture(pictures[index], late[index]);
        av_frame_free(&pictures[index]);
        av_frame_free(&late[index]);
        av_packet_free(&packets[index]);
        av_packet_free(&again[index]);
    }
    avcodec_free_context(&encoder);
    avcodec_free_context(&decoder);
    puts("libnvcr passes the libavcodec checks");
    return 0;
}
