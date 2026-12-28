/*
 * NVCR neural video encoder and decoder
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * Neural codecs through NVCR's C interface. Pictures are never reordered, but a
 * packet can hold several: DCVC-UF codes groups of up to eight.
 */

#include "config_components.h"

#include <string.h>

#include <nvcr/nvcr_c.h>

#include "libavutil/common.h"
#include "libavutil/imgutils.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"
#include "encode.h"
#include "internal.h"

typedef struct NVCRContext {
    const AVClass *class;
    nvcr_context *nvcr;
    /* encoder: the pictures since the last packet */
    AVFrame *frame;
    int pending;
    int64_t start, end;
    /* and those of the packet that a forced keyframe completed */
    int has_earlier;
    int64_t earlier_start, earlier_end;
    int64_t bit_rate;
    /* decoder: the next picture of the last packet */
    nvcr_picture picture;
    int has_picture;
    int64_t first_pts;
    int keyframe;
    int wait_for_keyframe;
    /* options */
    char *codec;
    char *provider;
    char *engine_dir;
    char *numerics;
    int qp;
} NVCRContext;

static int nvcr_error(AVCodecContext *avctx, nvcr_status status, const char *message)
{
    if (!message || !message[0])
        message = nvcr_status_string(status);
    av_log(avctx, AV_LOG_ERROR, "%s\n", message);
    switch (status) {
    case NVCR_ERROR_INVALID_ARGUMENT: return AVERROR(EINVAL);
    case NVCR_ERROR_INVALID_STATE:    /* a packet's reference was lost */
    case NVCR_ERROR_MISSING_REFERENCE:
    case NVCR_ERROR_INVALID_DATA:     return AVERROR_INVALIDDATA;
    case NVCR_ERROR_NO_MEMORY:        return AVERROR(ENOMEM);
    case NVCR_ERROR_NOT_FOUND:        return AVERROR(ENOENT);
    case NVCR_ERROR_UNSUPPORTED_FORMAT:
    case NVCR_ERROR_INCOMPATIBLE:     return AVERROR(ENOSYS);
    case NVCR_ERROR_EXTERNAL:         return AVERROR_EXTERNAL;
    default:                          return AVERROR_BUG;
    }
}

static int nvcr_open_context(AVCodecContext *avctx, const char *codec,
                             const char *numerics, int width, int height, int kept_states)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_options options;
    char error[512];
    nvcr_status status;

    nvcr_options_init(&options);
    options.codec      = codec;
    options.provider   = s->provider;
    options.engine_dir = s->engine_dir;
    options.numerics   = numerics;
    options.width      = width;
    options.height     = height;
    options.kept_states = kept_states;
    if (av_codec_is_encoder(avctx->codec)) {
        options.qp = s->qp;
        if (avctx->gop_size >= 0)
            options.gop_size = FFMAX(avctx->gop_size, 1);
    }
    status = nvcr_open(&options, &s->nvcr, error, sizeof(error));
    if (status != NVCR_OK)
        return nvcr_error(avctx, status, error);
    av_log(avctx, AV_LOG_VERBOSE, "NVCR %s, %s, %dx%d, numerics %s\n", nvcr_version(),
           codec, width, height, numerics && numerics[0] ? numerics : "default");
    return 0;
}

static av_cold int nvcr_close_codec(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    nvcr_close(s->nvcr);
    s->nvcr = NULL;
    av_frame_free(&s->frame);
    return 0;
}

#define OFFSET(x) offsetof(NVCRContext, x)
#define COMMON_OPTIONS(flags) \
    { "engine_dir", "Engine bundle directory (default: the installed bundle for the picture size)", \
      OFFSET(engine_dir), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, flags }, \
    { "provider", "Execution provider, e.g. tensorrt (default: the codec's own)", \
      OFFSET(provider), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, flags }

#if CONFIG_LIBNVCR_ENCODER
static av_cold int nvcr_encode_init(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;
    /* Only its files play with every later NVCR, and on every device with the profile. MLVC does not have it, and the
     * names that end in -edge stand for another one. */
    const char *numerics = s->numerics ? s->numerics :
                           !strcmp(s->codec, "dcvc-rt") || !strcmp(s->codec, "dcvc-uf") ? "nvcr.fx.v1" : NULL;
    const uint8_t *header;
    size_t size;
    nvcr_status status;
    int ret;

    if (avctx->width & 1 || avctx->height & 1) {
        av_log(avctx, AV_LOG_ERROR, "Width and height must be even, not %dx%d.\n",
               avctx->width, avctx->height);
        return AVERROR(EINVAL);
    }
    s->frame = av_frame_alloc();
    if (!s->frame)
        return AVERROR(ENOMEM);
    if ((ret = nvcr_open_context(avctx, s->codec, numerics, avctx->width, avctx->height, 0)) < 0)
        return ret;
    if ((status = nvcr_stream_header(s->nvcr, &header, &size)) != NVCR_OK)
        return nvcr_error(avctx, status, nvcr_last_error(s->nvcr));
    if (!size) {
        av_log(avctx, AV_LOG_WARNING, "The format of this stream can still change. It may not play with "
               "another NVCR version or, with native numerics, on another GPU model.\n");
        return 0;
    }
    if (!(avctx->extradata = av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE)))
        return AVERROR(ENOMEM);
    memcpy(avctx->extradata, header, size);
    avctx->extradata_size = size;
    return 0;
}

static nvcr_status nvcr_send_frame(AVCodecContext *avctx, const AVFrame *frame)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_picture picture = { .width = frame->width, .height = frame->height };
    nvcr_status status;

    /* A live application changes it whenever the link does. */
    if (avctx->bit_rate > 0 && avctx->bit_rate != s->bit_rate) {
        if ((status = nvcr_set_bit_rate(s->nvcr, avctx->bit_rate)) != NVCR_OK)
            return status;
        s->bit_rate = avctx->bit_rate;
    }
    if (frame->pict_type == AV_PICTURE_TYPE_I) {
        if ((status = nvcr_request_keyframe(s->nvcr)) != NVCR_OK)
            return status;
        s->has_earlier   = s->pending > 0;
        s->earlier_start = s->start;
        s->earlier_end   = s->end;
        s->pending       = 0;
    }
    for (int i = 0; i < 3; i++) {
        picture.planes[i]  = frame->data[i];
        picture.strides[i] = frame->linesize[i];
    }
    /* Packets of several pictures store these times, for the decoder to space them. */
    picture.pts = av_rescale_q_rnd(frame->pts, avctx->time_base, AV_TIME_BASE_Q,
                                   AV_ROUND_NEAR_INF | AV_ROUND_PASS_MINMAX);
    if (!s->pending++)
        s->start = frame->pts;
    s->end = frame->duration > 0 ? frame->pts + frame->duration : AV_NOPTS_VALUE;
    return nvcr_send_picture(s->nvcr, &picture);
}

static int nvcr_encode_packet(AVCodecContext *avctx, AVPacket *pkt)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_packet packet;
    nvcr_status status;
    int ret;

    while ((status = nvcr_receive_packet(s->nvcr, &packet)) == NVCR_TRY_AGAIN) {
        ret = ff_encode_get_frame(avctx, s->frame);
        if (ret < 0 && ret != AVERROR_EOF)
            return ret;
        status = ret == AVERROR_EOF ? nvcr_flush_encoder(s->nvcr) : nvcr_send_frame(avctx, s->frame);
        av_frame_unref(s->frame);
        if (status != NVCR_OK)
            break;
    }
    if (status == NVCR_END_OF_STREAM)
        return AVERROR_EOF;
    if (status != NVCR_OK)
        return nvcr_error(avctx, status, nvcr_last_error(s->nvcr));

    if ((ret = ff_get_encode_buffer(avctx, pkt, packet.size, 0)) < 0)
        return ret;
    memcpy(pkt->data, packet.data, packet.size);
    if (packet.keyframe)
        pkt->flags |= AV_PKT_FLAG_KEY;
    if (s->has_earlier) {
        pkt->pts = s->earlier_start;
        if (s->earlier_end > s->earlier_start)
            pkt->duration = s->earlier_end - s->earlier_start;
        s->has_earlier = 0;
    } else {
        pkt->pts = s->start;
        if (s->end > s->start)
            pkt->duration = s->end - s->start;
        s->pending = 0;
    }
    pkt->dts = pkt->pts;
    return 0;
}

static void nvcr_encode_flush(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    nvcr_reset_encoder(s->nvcr);
    s->pending     = 0;
    s->has_earlier = 0;
}

#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption encoder_options[] = {
    { "nvcr_codec", "Neural codec: dcvc-rt, dcvc-uf or mlvc; dcvc-rt-edge or dcvc-uf-edge: "
      "8-bit models for small devices, experimental", OFFSET(codec),
      AV_OPT_TYPE_STRING, { .str = "dcvc-rt" }, 0, 0, VE },
    { "qp", "Quantization parameter; higher means better quality", OFFSET(qp),
      AV_OPT_TYPE_INT, { .i64 = 32 }, 0, 63, VE },
    { "numerics", "nvcr.fx.v1: exact, for every supported device (default for dcvc-rt and dcvc-uf); "
      "native: for this GPU model and engine alone", OFFSET(numerics), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VE },
    COMMON_OPTIONS(VE),
    { NULL },
};

static const AVClass encoder_class = {
    .class_name = "libnvcr encoder",
    .item_name  = av_default_item_name,
    .option     = encoder_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const FFCodecDefault encoder_defaults[] = {
    { "b", "0" },
    { "g", "-1" },
    { NULL },
};

const FFCodec ff_libnvcr_encoder = {
    .p.name         = "libnvcr",
    CODEC_LONG_NAME("NVCR neural video (DCVC-RT, DCVC-UF, MLVC)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_NVCR,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY |
                      AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_ENCODER_FLUSH,
    .p.priv_class   = &encoder_class,
    .p.wrapper_name = "libnvcr",
    .priv_data_size = sizeof(NVCRContext),
    .init           = nvcr_encode_init,
    FF_CODEC_RECEIVE_PACKET_CB(nvcr_encode_packet),
    .flush          = nvcr_encode_flush,
    .close          = nvcr_close_codec,
    .defaults       = encoder_defaults,
    .caps_internal  = FF_CODEC_CAP_NOT_INIT_THREADSAFE | FF_CODEC_CAP_INIT_CLEANUP,
    CODEC_PIXFMTS(AV_PIX_FMT_YUV420P),
};
#endif

#if CONFIG_LIBNVCR_DECODER
static av_cold int nvcr_decode_init(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_stream_info info;

    /* Every keyframe repeats what it says, so damage here does not matter. */
    if (avctx->extradata_size > 0 &&
        nvcr_probe_header(avctx->extradata, avctx->extradata_size, &info) == NVCR_ERROR_UNSUPPORTED_FORMAT)
        return nvcr_error(avctx, NVCR_ERROR_UNSUPPORTED_FORMAT, NULL);
    /* The engines load with the first keyframe, so probing a file stays cheap. */
    avctx->pix_fmt       = AV_PIX_FMT_YUV420P;
    s->wait_for_keyframe = 1;
    return 0;
}

static void nvcr_decode_flush(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    if (s->nvcr)
        nvcr_reset_decoder(s->nvcr);
    s->has_picture       = 0;
    s->wait_for_keyframe = 1;
}

static int nvcr_decode_packet(AVCodecContext *avctx, const AVPacket *avpkt)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_stream_info info;
    nvcr_status status = nvcr_probe(avpkt->data, avpkt->size, &info);
    int ret;

    if (status != NVCR_OK && status != NVCR_TRY_AGAIN)
        return nvcr_error(avctx, status, NULL);
    s->keyframe = status == NVCR_OK;
    if (!s->keyframe && s->wait_for_keyframe) {
        av_log(avctx, AV_LOG_DEBUG, "Skipping a packet before the next keyframe.\n");
        return 0;
    }
    if (!s->nvcr && (ret = nvcr_open_context(avctx, info.model_id, info.numerics,
                                             info.width, info.height, info.kept_states)) < 0)
        return ret;
    s->wait_for_keyframe = 0;

    status = nvcr_send_packet(s->nvcr, avpkt->data, avpkt->size, 0);
    if (status == NVCR_OK)
        status = nvcr_receive_picture(s->nvcr, &s->picture);
    if (status != NVCR_OK)
        return nvcr_error(avctx, status, nvcr_last_error(s->nvcr));
    s->has_picture = 1;
    s->first_pts   = s->picture.pts;
    return 0;
}

/* Where the next picture starts within its packet. */
static int64_t nvcr_picture_offset(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    if (s->picture.pts == s->first_pts)
        return 0;
    if (!avctx->pkt_timebase.num)
        return AV_NOPTS_VALUE;
    /* Rounding the times, not their distance, repeats what the muxer did to the packet's. */
    return av_sat_sub64(av_rescale_q(s->picture.pts, AV_TIME_BASE_Q, avctx->pkt_timebase),
                        av_rescale_q(s->first_pts,   AV_TIME_BASE_Q, avctx->pkt_timebase));
}

static int nvcr_receive_frame(AVCodecContext *avctx, AVFrame *frame)
{
    NVCRContext *s = avctx->priv_data;
    AVPacket *pkt = avctx->internal->in_pkt;
    int64_t start, end;
    int ret;

    while (!s->has_picture) {
        if ((ret = ff_decode_get_packet(avctx, pkt)) < 0)
            return ret;
        ret = nvcr_decode_packet(avctx, pkt);
        av_packet_unref(pkt);
        if (ret < 0)
            goto fail;
    }

    if (avctx->width != s->picture.width || avctx->height != s->picture.height) {
        if ((ret = ff_set_dimensions(avctx, s->picture.width, s->picture.height)) < 0)
            goto fail;
    }
    if ((ret = ff_get_buffer(avctx, frame, 0)) < 0)
        goto fail;
    for (int i = 0; i < 3; i++)
        av_image_copy_plane(frame->data[i], frame->linesize[i],
                            s->picture.planes[i], s->picture.strides[i],
                            AV_CEIL_RSHIFT(frame->width, i ? 1 : 0),
                            AV_CEIL_RSHIFT(frame->height, i ? 1 : 0));
    frame->pict_type = s->keyframe ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_P;
    if (s->keyframe)
        frame->flags |= AV_FRAME_FLAG_KEY;

    /* So far the frame has the time and duration of the whole packet. */
    start = nvcr_picture_offset(avctx);
    s->has_picture = nvcr_receive_picture(s->nvcr, &s->picture) == NVCR_OK;
    end = s->has_picture ? nvcr_picture_offset(avctx) : frame->duration;
    frame->duration = start == AV_NOPTS_VALUE || end <= start ? 0 : av_sat_sub64(end, start);
    if (start == AV_NOPTS_VALUE)
        frame->pts = AV_NOPTS_VALUE;
    else if (frame->pts != AV_NOPTS_VALUE)
        frame->pts = av_sat_add64(frame->pts, start);
    return 0;

fail:
    /* The references are gone; predicted packets would decode to wrong pictures. */
    nvcr_decode_flush(avctx);
    return ret;
}

#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption decoder_options[] = {
    COMMON_OPTIONS(VD),
    { NULL },
};

static const AVClass decoder_class = {
    .class_name = "libnvcr decoder",
    .item_name  = av_default_item_name,
    .option     = decoder_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_libnvcr_decoder = {
    .p.name         = "libnvcr",
    CODEC_LONG_NAME("NVCR neural video (DCVC-RT, DCVC-UF, MLVC)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_NVCR,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE,
    .p.priv_class   = &decoder_class,
    .p.wrapper_name = "libnvcr",
    .priv_data_size = sizeof(NVCRContext),
    .init           = nvcr_decode_init,
    FF_CODEC_RECEIVE_FRAME_CB(nvcr_receive_frame),
    .flush          = nvcr_decode_flush,
    .close          = nvcr_close_codec,
};
#endif
