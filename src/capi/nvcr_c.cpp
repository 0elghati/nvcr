#include "nvcr/nvcr_c.h"

#include "nvcr/bitstream/access_unit.hpp"
#include "nvcr/bitstream/numerics_identity.hpp"
#include "nvcr/bitstream/stream_header.hpp"
#include "nvcr/common/versions.hpp"
#include "nvcr/open.hpp"
#include "nvcr/runtime/registry.hpp"
#include "nvcr/runtime/runtime.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

struct nvcr_context {
    explicit nvcr_context(nvcr::Runtime opened) : runtime(std::move(opened)) {}

    nvcr::Runtime runtime;
    nvcr::Packet packet;    // the last packet handed out
    nvcr::Frame picture;    // the last picture handed out
    std::vector<std::byte> header;  // the last stream header handed out
    std::string error;
};

namespace {

// A program built with an earlier header gives these structures only so much room.
static_assert(sizeof(void*) != 8 || (sizeof(nvcr_options) == 64 && sizeof(nvcr_stream_info) == 268));

nvcr_status status_of(nvcr::ErrorCode code) noexcept {
    using nvcr::ErrorCode;
    switch (code) {
    case ErrorCode::try_again: return NVCR_TRY_AGAIN;
    case ErrorCode::end_of_stream: return NVCR_END_OF_STREAM;
    case ErrorCode::invalid_argument: return NVCR_ERROR_INVALID_ARGUMENT;
    case ErrorCode::invalid_state: return NVCR_ERROR_INVALID_STATE;
    case ErrorCode::malformed_bitstream: return NVCR_ERROR_INVALID_DATA;
    case ErrorCode::missing_reference: return NVCR_ERROR_MISSING_REFERENCE;
    case ErrorCode::unsupported_format: return NVCR_ERROR_UNSUPPORTED_FORMAT;
    case ErrorCode::dependency_unavailable:
    case ErrorCode::missing_artifact:
    case ErrorCode::missing_codec:
    case ErrorCode::missing_provider:
    case ErrorCode::missing_model_set: return NVCR_ERROR_NOT_FOUND;
    case ErrorCode::incompatible_target:
    case ErrorCode::incompatible_precision:
    case ErrorCode::incompatible_version:
    case ErrorCode::digest_mismatch:
    case ErrorCode::license_restricted: return NVCR_ERROR_INCOMPATIBLE;
    case ErrorCode::resource_exhausted: return NVCR_ERROR_NO_MEMORY;
    case ErrorCode::io_error:
    case ErrorCode::backend_error: return NVCR_ERROR_EXTERNAL;
    case ErrorCode::not_implemented:
    case ErrorCode::internal_error: break;
    }
    return NVCR_ERROR_INTERNAL;
}

// Runs one operation and stores its error message, whatever it throws.
template <class Operation>
nvcr_status guarded(std::string& message, Operation&& operation) noexcept {
    try {
        nvcr::Result<void> result = operation();
        if (result) return NVCR_OK;
        const auto status = status_of(result.error().code());
        if (status < 0) message = result.error().describe();
        return status;
    } catch (const std::bad_alloc&) {
        return NVCR_ERROR_NO_MEMORY;
    } catch (const std::exception& exception) {
        try {
            message = exception.what();
        } catch (...) {
        }
        return NVCR_ERROR_INTERNAL;
    } catch (...) {
        return NVCR_ERROR_INTERNAL;
    }
}

nvcr::Error invalid(const char* message) {
    return nvcr::Error(nvcr::ErrorCode::invalid_argument, message, "c-api");
}

std::string text(const char* value) { return value == nullptr ? std::string{} : std::string(value); }

std::span<const std::byte> bytes(const uint8_t* data, size_t size) {
    return std::as_bytes(std::span(data, size));
}

// The three planes of a contiguous YUV 4:2:0 frame.
struct Plane {
    std::size_t offset, width, height;
};
std::array<Plane, 3> planes_of(std::uint32_t width, std::uint32_t height) {
    const std::size_t w = width, h = height;
    return {{{0, w, h}, {w * h, w / 2, h / 2}, {w * h + (w / 2) * (h / 2), w / 2, h / 2}}};
}

template <std::size_t Size>
nvcr::Result<void> copy_text(const std::string& value, char (&output)[Size]) {
    if (value.size() >= Size) return invalid("stream identity is too long");
    std::memcpy(output, value.c_str(), value.size() + 1);
    return {};
}

}  // namespace

extern "C" {

const char* nvcr_version(void) { return nvcr::current_software_version_string.data(); }

const char* nvcr_status_string(nvcr_status status) {
    switch (status) {
    case NVCR_OK: return "success";
    case NVCR_TRY_AGAIN: return "more input needed";
    case NVCR_END_OF_STREAM: return "end of stream";
    case NVCR_ERROR_INVALID_ARGUMENT: return "invalid argument";
    case NVCR_ERROR_INVALID_STATE: return "invalid state";
    case NVCR_ERROR_INVALID_DATA: return "invalid data";
    case NVCR_ERROR_NOT_FOUND: return "codec, provider or engine not found";
    case NVCR_ERROR_INCOMPATIBLE: return "incompatible stream, engine or device";
    case NVCR_ERROR_NO_MEMORY: return "out of memory";
    case NVCR_ERROR_EXTERNAL: return "inference runtime or device error";
    case NVCR_ERROR_INTERNAL: return "internal error";
    case NVCR_ERROR_MISSING_REFERENCE: return "missing reference";
    case NVCR_ERROR_UNSUPPORTED_FORMAT: return "the stream needs a newer NVCR";
    }
    return "unknown status";
}

void nvcr_options_init(nvcr_options* options) {
    if (options == nullptr) return;
    *options = nvcr_options{};
    options->struct_size = sizeof(nvcr_options);
    options->qp = 32;
}

nvcr_status nvcr_open(
    const nvcr_options* options, nvcr_context** context, char* error, size_t error_size) {
    if (context != nullptr) *context = nullptr;
    std::string message;
    const auto status = guarded(message, [&]() -> nvcr::Result<void> {
        if (options == nullptr || context == nullptr) return invalid("options and context are required");
        if (options->struct_size != sizeof(nvcr_options)) {
            return invalid("options were not set with nvcr_options_init of this library version");
        }
        nvcr::OpenOptions open;
        if (options->codec != nullptr) open.codec_id = options->codec;
        open.provider_id = text(options->provider);
        open.engine_dir = text(options->engine_dir);
        open.width = options->width;
        open.height = options->height;
        nvcr::register_builtin_components();
        auto configuration = nvcr::configuration_for(open);
        if (!configuration) return configuration.error();
        auto& selected = configuration.value();
        selected.provider.device_id = options->device_id;
        selected.codec.intra_qp = options->qp;
        if (options->gop_size != 0) selected.codec.gop_size = options->gop_size;
        selected.codec.kept_states = options->kept_states;
        if (const auto numerics = text(options->numerics); !numerics.empty()) {
            selected.codec.numerics_profile = numerics;
        }
        selected.runtime.log_level = nvcr::LogLevel::warning;
        auto runtime = nvcr::Runtime::create(std::move(selected));
        if (!runtime) return runtime.error();
        *context = new nvcr_context(std::move(runtime.value()));
        return {};
    });
    if (error != nullptr && error_size > 0) {
        if (message.empty() && status != NVCR_OK) message = nvcr_status_string(status);
        const auto length = std::min(message.size(), error_size - 1);
        std::memcpy(error, message.data(), length);
        error[length] = '\0';
    }
    return status;
}

void nvcr_close(nvcr_context* context) { delete context; }

const char* nvcr_last_error(const nvcr_context* context) {
    return context == nullptr ? "" : context->error.c_str();
}

nvcr_status nvcr_stream_header(nvcr_context* context, const uint8_t** header, size_t* size) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&]() -> nvcr::Result<void> {
        if (header == nullptr || size == nullptr) return invalid("header and size are required");
        auto written = context->runtime.stream_header();
        if (!written) return written.error();
        context->header = std::move(written.value());
        *header = reinterpret_cast<const uint8_t*>(context->header.data());
        *size = context->header.size();
        return {};
    });
}

nvcr_status nvcr_send_picture(nvcr_context* context, const nvcr_picture* picture) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&]() -> nvcr::Result<void> {
        if (picture == nullptr) return invalid("picture is required");
        auto frame = nvcr::Frame::create(
            picture->width, picture->height, nvcr::PixelFormat::yuv420p8,
            nvcr::Timestamp(picture->pts));
        if (!frame) return frame.error();
        const auto layout = planes_of(picture->width, picture->height);
        for (std::size_t index = 0; index < layout.size(); ++index) {
            const auto& plane = layout[index];
            const auto stride = picture->strides[index];
            if (picture->planes[index] == nullptr ||
                static_cast<std::size_t>(stride < 0 ? -stride : stride) < plane.width) {
                return invalid("picture needs three planes with strides that cover a row");
            }
            for (std::size_t row = 0; row < plane.height; ++row) {
                std::memcpy(
                    frame.value().data().data() + plane.offset + row * plane.width,
                    picture->planes[index] + static_cast<std::ptrdiff_t>(row) * stride, plane.width);
            }
        }
        return context->runtime.send_frame(frame.value());
    });
}

nvcr_status nvcr_receive_packet(nvcr_context* context, nvcr_packet* packet) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&]() -> nvcr::Result<void> {
        if (packet == nullptr) return invalid("packet is required");
        auto received = context->runtime.receive_access_unit();
        if (!received) return received.error();
        context->packet = std::move(received.value());
        const auto data = context->packet.data();
        *packet = {reinterpret_cast<const uint8_t*>(data.data()), data.size(),
                   context->packet.timestamp().count(),
                   context->packet.frame_type() == nvcr::FrameType::intra ? 1 : 0};
        return {};
    });
}

nvcr_status nvcr_flush_encoder(nvcr_context* context) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.flush_encoder(); });
}

nvcr_status nvcr_reset_encoder(nvcr_context* context) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.reset_encoder(); });
}

nvcr_status nvcr_request_keyframe(nvcr_context* context) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.request_keyframe(); });
}

nvcr_status nvcr_recover(nvcr_context* context, int64_t last_pts) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&]() -> nvcr::Result<void> {
        auto recovered = context->runtime.recover(nvcr::Timestamp(last_pts));
        if (!recovered) return recovered.error();
        return {};
    });
}

nvcr_status nvcr_set_bit_rate(nvcr_context* context, uint64_t bits_per_second) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.set_bit_rate(bits_per_second); });
}

nvcr_status nvcr_set_qp(nvcr_context* context, uint32_t qp) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.set_qp(qp); });
}

nvcr_status nvcr_probe(const uint8_t* data, size_t size, nvcr_stream_info* info) {
    std::string message;
    return guarded(message, [&]() -> nvcr::Result<void> {
        if (data == nullptr || info == nullptr) return invalid("data and info are required");
        *info = nvcr_stream_info{};
        const auto packet = bytes(data, size);
        const nvcr::Error predicted(nvcr::ErrorCode::try_again, "not a keyframe", "c-api");
        if (nvcr::AccessUnitIO::is_compact(packet)) return predicted;
        auto unit = nvcr::AccessUnitIO::deserialize(packet);
        if (!unit) return unit.error();
        if (unit.value().frame_type != nvcr::FrameType::intra) return predicted;
        for (const auto& section : unit.value().sections) {
            if (section.type !=
                static_cast<std::uint16_t>(nvcr::AccessUnitSectionType::numerics_identity)) {
                continue;
            }
            auto identity = nvcr::NumericsIdentityIO::deserialize(section.payload);
            if (!identity) return identity.error();
            auto copied = copy_text(identity.value().profile, info->numerics);
            if (!copied) return copied.error();
        }
        info->width = unit.value().width;
        info->height = unit.value().height;
        info->kept_states = static_cast<uint8_t>(nvcr::kept_states(unit.value()));
        return copy_text(unit.value().model_id, info->model_id);
    });
}

nvcr_status nvcr_probe_header(const uint8_t* header, size_t size, nvcr_stream_info* info) {
    std::string message;
    return guarded(message, [&]() -> nvcr::Result<void> {
        if (header == nullptr || info == nullptr) return invalid("header and info are required");
        *info = nvcr_stream_info{};
        const auto parsed = nvcr::StreamHeaderIO::deserialize(bytes(header, size));
        if (!parsed) return parsed.error();
        nvcr::register_builtin_components();
        const auto codec = nvcr::runtime::Registry::instance().find_codec(parsed.value().codec_id);
        if (!codec || codec->capabilities.stream_profile != parsed.value().codec_profile_id ||
            std::ranges::find(codec->capabilities.numerics_profiles, parsed.value().numerics.profile) ==
                codec->capabilities.numerics_profiles.end()) {
            return nvcr::Error(nvcr::ErrorCode::unsupported_format, parsed.value().codec_profile_id, "c-api");
        }
        if (auto copied = copy_text(parsed.value().numerics.profile, info->numerics); !copied) return copied.error();
        return copy_text(parsed.value().model_id, info->model_id);
    });
}

nvcr_status nvcr_send_packet(nvcr_context* context, const uint8_t* data, size_t size, int64_t pts) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&]() -> nvcr::Result<void> {
        if (data == nullptr || size == 0) return invalid("packet data is required");
        const auto packet = bytes(data, size);
        auto type = nvcr::FrameType::predicted;
        if (!nvcr::AccessUnitIO::is_compact(packet)) {
            auto unit = nvcr::AccessUnitIO::deserialize(packet);
            if (!unit) return unit.error();
            type = unit.value().frame_type;
        }
        return context->runtime.send_access_unit(
            nvcr::Packet({packet.begin(), packet.end()}, nvcr::Timestamp(pts), type));
    });
}

nvcr_status nvcr_receive_picture(nvcr_context* context, nvcr_picture* picture) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&]() -> nvcr::Result<void> {
        if (picture == nullptr) return invalid("picture is required");
        auto received = context->runtime.receive_frame();
        if (!received) return received.error();
        if (received.value().pixel_format() != nvcr::PixelFormat::yuv420p8) {
            return nvcr::Error(
                nvcr::ErrorCode::internal_error, "decoder returned a picture that is not YUV420P8", "c-api");
        }
        context->picture = std::move(received.value());
        const auto& frame = context->picture;
        const auto* data = reinterpret_cast<const uint8_t*>(frame.data().data());
        const auto layout = planes_of(frame.width(), frame.height());
        *picture = nvcr_picture{};
        for (std::size_t index = 0; index < layout.size(); ++index) {
            picture->planes[index] = data + layout[index].offset;
            picture->strides[index] = static_cast<std::ptrdiff_t>(layout[index].width);
        }
        picture->width = frame.width();
        picture->height = frame.height();
        picture->pts = frame.timestamp().count();
        return {};
    });
}

nvcr_status nvcr_flush_decoder(nvcr_context* context) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.flush_decoder(); });
}

nvcr_status nvcr_reset_decoder(nvcr_context* context) {
    if (context == nullptr) return NVCR_ERROR_INVALID_ARGUMENT;
    return guarded(context->error, [&] { return context->runtime.reset_decoder(); });
}

}  // extern "C"
