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
 * DCVC-RT through NVCR's C interface. The codec has no delay and does not
 * reorder: every picture gives one packet and every packet one picture.
 */

#include "config_components.h"

#include <string.h>

#include <nvcr/nvcr_c.h>

#include "libavutil/imgutils.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"
#include "encode.h"

#define DCVC_RT_MODEL_ID "dcvcrt"

typedef struct NVCRContext {
    const AVClass *class;
    nvcr_context *nvcr;
    int wait_for_keyframe;
    int warned_forced_keyframe;
    /* options */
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
    case NVCR_ERROR_INVALID_DATA:     return AVERROR_INVALIDDATA;
    case NVCR_ERROR_NO_MEMORY:        return AVERROR(ENOMEM);
    case NVCR_ERROR_NOT_FOUND:        return AVERROR(ENOENT);
    case NVCR_ERROR_INCOMPATIBLE:     return AVERROR(ENOSYS);
    case NVCR_ERROR_EXTERNAL:         return AVERROR_EXTERNAL;
    default:                          return AVERROR_BUG;
    }
}

static int nvcr_open_context(AVCodecContext *avctx, const char *numerics,
                             int width, int height)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_options options;
    char error[512];
    nvcr_status status;

    nvcr_options_init(&options);
    options.engine_dir = s->engine_dir;
    options.numerics   = numerics;
    options.width      = width;
    options.height     = height;
    if (av_codec_is_encoder(avctx->codec)) {
        options.qp       = s->qp;
        options.gop_size = FFMAX(avctx->gop_size, 1);
    }
    status = nvcr_open(&options, &s->nvcr, error, sizeof(error));
    if (status != NVCR_OK)
        return nvcr_error(avctx, status, error);
    av_log(avctx, AV_LOG_VERBOSE, "NVCR %s, %dx%d, numerics %s\n", nvcr_version(),
           width, height, numerics && numerics[0] ? numerics : "native");
    return 0;
}

static av_cold int nvcr_close_codec(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    nvcr_close(s->nvcr);
    s->nvcr = NULL;
    return 0;
}

#define OFFSET(x) offsetof(NVCRContext, x)
#define ENGINE_DIR_OPTION(flags) \
    { "engine_dir", "Engine bundle directory (default: the installed bundle for the picture size)", \
      OFFSET(engine_dir), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, flags }

#if CONFIG_LIBNVCR_ENCODER
static av_cold int nvcr_encode_init(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    if (avctx->width & 1 || avctx->height & 1) {
        av_log(avctx, AV_LOG_ERROR, "Width and height must be even, not %dx%d.\n",
               avctx->width, avctx->height);
        return AVERROR(EINVAL);
    }
    if (avctx->bit_rate > 0)
        av_log(avctx, AV_LOG_WARNING, "There is no rate control: -b:v is ignored, use -qp.\n");
    return nvcr_open_context(avctx, s->numerics, avctx->width, avctx->height);
}

static int nvcr_encode_frame(AVCodecContext *avctx, AVPacket *pkt,
                             const AVFrame *frame, int *got_packet)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_picture picture = { .width = frame->width, .height = frame->height };
    nvcr_packet packet;
    nvcr_status status;
    int ret;

    if (frame->pict_type == AV_PICTURE_TYPE_I && !s->warned_forced_keyframe) {
        av_log(avctx, AV_LOG_WARNING, "Keyframes cannot be forced; they follow -g.\n");
        s->warned_forced_keyframe = 1;
    }
    for (int i = 0; i < 3; i++) {
        picture.planes[i]  = frame->data[i];
        picture.strides[i] = frame->linesize[i];
    }
    status = nvcr_send_picture(s->nvcr, &picture);
    if (status == NVCR_OK)
        status = nvcr_receive_packet(s->nvcr, &packet);
    if (status != NVCR_OK)
        return nvcr_error(avctx, status, nvcr_last_error(s->nvcr));

    if ((ret = ff_get_encode_buffer(avctx, pkt, packet.size, 0)) < 0)
        return ret;
    memcpy(pkt->data, packet.data, packet.size);
    if (packet.keyframe)
        pkt->flags |= AV_PKT_FLAG_KEY;
    *got_packet = 1;
    return 0;
}

static void nvcr_encode_flush(AVCodecContext *avctx)
{
    NVCRContext *s = avctx->priv_data;

    nvcr_reset_encoder(s->nvcr);
}

#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption encoder_options[] = {
    { "qp", "Quantization parameter; higher means better quality", OFFSET(qp),
      AV_OPT_TYPE_INT, { .i64 = 32 }, 0, 63, VE },
    { "numerics", "Exact numerics profile, for streams that decode alike on every supported "
      "device (e.g. nvcr.fx.v1)", OFFSET(numerics), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VE },
    ENGINE_DIR_OPTION(VE),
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
    { "g", "32" },
    { NULL },
};

const FFCodec ff_libnvcr_encoder = {
    .p.name         = "libnvcr",
    CODEC_LONG_NAME("NVCR neural video (DCVC-RT)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_NVCR,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE |
                      AV_CODEC_CAP_ENCODER_FLUSH,
    .p.priv_class   = &encoder_class,
    .p.wrapper_name = "libnvcr",
    .priv_data_size = sizeof(NVCRContext),
    .init           = nvcr_encode_init,
    FF_CODEC_ENCODE_CB(nvcr_encode_frame),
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
    s->wait_for_keyframe = 1;
}

/* Returns 1 to decode the packet, 0 to skip it. */
static int nvcr_prepare(AVCodecContext *avctx, const AVPacket *avpkt, int *keyframe)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_stream_info info;
    nvcr_status status = nvcr_probe(avpkt->data, avpkt->size, &info);
    int ret;

    *keyframe = status == NVCR_OK;
    if (status == NVCR_TRY_AGAIN)
        return !s->wait_for_keyframe;
    if (status != NVCR_OK)
        return nvcr_error(avctx, status, NULL);
    if (strcmp(info.model_id, DCVC_RT_MODEL_ID)) {
        avpriv_report_missing_feature(avctx, "NVCR model \"%s\"", info.model_id);
        return AVERROR_PATCHWELCOME;
    }
    if (!s->nvcr && (ret = nvcr_open_context(avctx, info.numerics, info.width, info.height)) < 0)
        return ret;
    s->wait_for_keyframe = 0;
    return 1;
}

static int nvcr_decode_frame(AVCodecContext *avctx, AVFrame *frame,
                             int *got_frame, AVPacket *avpkt)
{
    NVCRContext *s = avctx->priv_data;
    nvcr_picture picture;
    nvcr_status status;
    int keyframe;
    int ret = nvcr_prepare(avctx, avpkt, &keyframe);

    if (ret < 0)
        goto fail;
    if (!ret) {
        av_log(avctx, AV_LOG_DEBUG, "Skipping a packet before the next keyframe.\n");
        return avpkt->size;
    }
    status = nvcr_send_packet(s->nvcr, avpkt->data, avpkt->size, 0);
    if (status == NVCR_OK)
        status = nvcr_receive_picture(s->nvcr, &picture);
    if (status != NVCR_OK) {
        ret = nvcr_error(avctx, status, nvcr_last_error(s->nvcr));
        goto fail;
    }

    if (avctx->width != picture.width || avctx->height != picture.height) {
        if ((ret = ff_set_dimensions(avctx, picture.width, picture.height)) < 0)
            return ret;
    }
    if ((ret = ff_get_buffer(avctx, frame, 0)) < 0)
        return ret;
    for (int i = 0; i < 3; i++)
        av_image_copy_plane(frame->data[i], frame->linesize[i],
                            picture.planes[i], picture.strides[i],
                            AV_CEIL_RSHIFT(frame->width, i ? 1 : 0),
                            AV_CEIL_RSHIFT(frame->height, i ? 1 : 0));
    frame->pict_type = keyframe ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_P;
    if (keyframe)
        frame->flags |= AV_FRAME_FLAG_KEY;
    *got_frame = 1;
    return avpkt->size;

fail:
    /* The references are gone; predicted packets would decode to wrong pictures. */
    nvcr_decode_flush(avctx);
    return ret;
}

#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption decoder_options[] = {
    ENGINE_DIR_OPTION(VD),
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
    CODEC_LONG_NAME("NVCR neural video (DCVC-RT)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_NVCR,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_HARDWARE,
    .p.priv_class   = &decoder_class,
    .p.wrapper_name = "libnvcr",
    .priv_data_size = sizeof(NVCRContext),
    .init           = nvcr_decode_init,
    FF_CODEC_DECODE_CB(nvcr_decode_frame),
    .flush          = nvcr_decode_flush,
    .close          = nvcr_close_codec,
};
#endif
