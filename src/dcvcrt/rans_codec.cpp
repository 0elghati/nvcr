#include "nvcr/dcvcrt/rans_codec.hpp"

#include "rans.h"
#include "scale_index.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace nvcr::dcvcrt {
namespace {

static_assert(RansCodec::skipped_index == skipped_scale_index);

constexpr std::int32_t cdf_total = 1 << 16;
// Two-coder streams overlap at most this many identical trailing bytes.
constexpr std::size_t max_split_overlap = 8;

Error invalid(std::string message) {
    return Error(ErrorCode::invalid_argument, std::move(message), "dcvcrt.rans");
}

Error desynchronized(std::string_view detail) {
    return Error(
        ErrorCode::malformed_bitstream,
        "DCVC-RT entropy decoding desynchronized (" + std::string(detail) +
            "): the stream is corrupt, or was encoded on a provider or target whose "
            "entropy parameters differ from this decoder's.",
        "dcvcrt.rans");
}

Error failure(std::string_view operation, const std::exception& exception) {
    return Error(
        ErrorCode::internal_error,
        std::string(operation) + " failed: " + exception.what(),
        "dcvcrt.rans");
}

Result<void> validate_cdf(const RansCdfTable& table) {
    if (table.values.empty()) return invalid("CDF table cannot be empty");
    if (table.values.size() != table.sizes.size() ||
        table.values.size() != table.offsets.size()) {
        return invalid("CDF values, sizes, and offsets must have the same row count");
    }
    for (std::size_t row_index = 0; row_index < table.values.size(); ++row_index) {
        const auto& row = table.values[row_index];
        const auto declared_size = table.sizes[row_index];
        if (declared_size < 2 || static_cast<std::size_t>(declared_size) > row.size()) {
            return invalid("CDF row " + std::to_string(row_index) + " has an invalid size");
        }
        if (row.front() != 0 || row[static_cast<std::size_t>(declared_size - 1)] != cdf_total) {
            return invalid("CDF row " + std::to_string(row_index) + " must span [0, 65536]");
        }
        for (std::int32_t index = 1; index < declared_size; ++index) {
            if (row[static_cast<std::size_t>(index)] <=
                row[static_cast<std::size_t>(index - 1)]) {
                return invalid("CDF row " + std::to_string(row_index) + " is not increasing");
            }
        }
    }
    return {};
}

template <typename T>
std::shared_ptr<std::vector<T>> copy_span(std::span<const T> values) {
    return std::make_shared<std::vector<T>>(values.begin(), values.end());
}

// Moves the symbols that are coded, whose CDF is their low byte, to `out`, and returns how many there are; none if one of
// them has no CDF. These loops have no branch per symbol, which no processor could predict, and keep their pointers in
// registers, which writing bytes would otherwise prevent.
template <typename T>
std::optional<std::size_t> collect_coded(std::span<const T> from, std::size_t cdfs, T* const out) {
    const T* const in = from.data();
    const std::size_t size = from.size();
    std::size_t count = 0;
    for (std::size_t i = 0; i < size; ++i) {
        out[count] = in[i];
        count += static_cast<std::uint8_t>(in[i]) != RansCodec::skipped_index;
    }
    std::uint8_t largest = 0;
    for (std::size_t i = 0; i < count; ++i) largest = std::max(largest, static_cast<std::uint8_t>(out[i]));
    return count == 0 || largest < cdfs ? std::optional(count) : std::nullopt;
}
// The coded symbols at their positions, and 0 between them. `coded` ends with one value more, which may be read.
void spread_coded(std::span<const std::uint8_t> indexes, const std::int8_t* coded, std::int8_t* const out) {
    const std::uint8_t* const in = indexes.data();
    const std::size_t size = indexes.size();
    for (std::size_t i = 0; i < size; ++i) {
        const int is_coded = in[i] != RansCodec::skipped_index;
        out[i] = static_cast<std::int8_t>(*coded & -is_coded);
        coded += is_coded;
    }
}

}  // namespace

struct RansCodec::Impl final {
    Impl()
        : encoder0(std::make_unique<RansEncoderLib>()),
          encoder1(std::make_unique<RansEncoderLibMultiThread>()),
          decoder0(std::make_unique<RansDecoderLib>()),
          decoder1(std::make_unique<RansDecoderLibMultiThread>()) {}

    std::unique_ptr<RansEncoderLib> encoder0;
    std::unique_ptr<RansEncoderLibMultiThread> encoder1;
    std::unique_ptr<RansDecoderLib> decoder0;
    std::unique_ptr<RansDecoderLibMultiThread> decoder1;
    std::vector<std::size_t> cdf_rows;
    bool use_two_coders{false};
    bool encoder_has_symbols{false};
    bool encoder_finished{false};
    bool stream_set{false};
    std::size_t stream_size{0};

    // Decoder corruption is sticky; once seen, the stream must be set again.
    Result<void> check_decoders() {
        if (decoder0->corrupt() || (use_two_coders && decoder1->corrupt())) {
            stream_set = false;
            return desynchronized(
                "read past the end of the stream or decoded an impossible symbol");
        }
        return {};
    }
};

RansCodec::RansCodec() : impl_(std::make_unique<Impl>()) {}
RansCodec::~RansCodec() = default;
RansCodec::RansCodec(RansCodec&&) noexcept = default;
RansCodec& RansCodec::operator=(RansCodec&&) noexcept = default;

Result<void> RansCodec::set_use_two_coders(bool enabled) {
    if (impl_->encoder_has_symbols || impl_->encoder_finished) {
        return Error(
            ErrorCode::invalid_state,
            "coder mode cannot change during an encode session",
            "dcvcrt.rans");
    }
    impl_->use_two_coders = enabled;
    return {};
}

bool RansCodec::uses_two_coders() const noexcept { return impl_->use_two_coders; }

Result<std::size_t> RansCodec::add_cdf(RansCdfTable table) {
    auto valid = validate_cdf(table);
    if (!valid) return valid.error();
    try {
        auto values = std::make_shared<std::vector<std::vector<std::int32_t>>>(
            std::move(table.values));
        auto sizes = std::make_shared<std::vector<std::int32_t>>(std::move(table.sizes));
        auto offsets = std::make_shared<std::vector<std::int32_t>>(std::move(table.offsets));
        const auto rows = values->size();
        const int group = impl_->encoder0->add_cdf(values, sizes, offsets);
        const int encoder1_group = impl_->encoder1->add_cdf(values, sizes, offsets);
        const int decoder0_group = impl_->decoder0->add_cdf(values, sizes, offsets);
        const int decoder1_group = impl_->decoder1->add_cdf(values, sizes, offsets);
        if (group < 0 || encoder1_group != group || decoder0_group != group ||
            decoder1_group != group || static_cast<std::size_t>(group) != impl_->cdf_rows.size()) {
            return Error(ErrorCode::internal_error, "upstream CDF group mismatch", "dcvcrt.rans");
        }
        impl_->cdf_rows.push_back(rows);
        return static_cast<std::size_t>(group);
    } catch (const std::exception& exception) {
        return failure("adding CDF", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "adding CDF failed", "dcvcrt.rans");
    }
}

void RansCodec::clear_cdfs() noexcept {
    impl_->encoder0->empty_cdf_buffer();
    impl_->encoder1->empty_cdf_buffer();
    impl_->decoder0->empty_cdf_buffer();
    impl_->decoder1->empty_cdf_buffer();
    impl_->cdf_rows.clear();
    reset_encoder();
    impl_->stream_set = false;
}

Result<void> RansCodec::encode_y(
    std::span<const std::int16_t> combined_symbols,
    std::size_t cdf_group) {
    if (cdf_group >= impl_->cdf_rows.size()) return invalid("unknown CDF group");
    if (impl_->encoder_finished) {
        return Error(ErrorCode::invalid_state, "reset encoder before reuse", "dcvcrt.rans");
    }
    try {
        std::vector<std::int16_t> coded(combined_symbols.size());
        const auto collected = collect_coded(combined_symbols, impl_->cdf_rows[cdf_group], coded.data());
        if (!collected) return invalid("y symbol has invalid CDF index");
        const auto count = *collected;
        const std::span<const std::int16_t> symbols(coded.data(), count);
        const auto half = count / 2;
        impl_->encoder0->encode_y(
            copy_span(symbols.first(impl_->use_two_coders ? half : count)),
            static_cast<int>(cdf_group));
        if (impl_->use_two_coders) {
            impl_->encoder1->encode_y(
                copy_span(symbols.subspan(half)), static_cast<int>(cdf_group));
        }
        if (count > 0) impl_->encoder_has_symbols = true;
        return {};
    } catch (const std::exception& exception) {
        return failure("encoding y", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "encoding y failed", "dcvcrt.rans");
    }
}

Result<void> RansCodec::encode_z(
    std::span<const std::int8_t> symbols,
    std::size_t cdf_group,
    std::size_t start_offset,
    std::size_t per_channel_size) {
    if (cdf_group >= impl_->cdf_rows.size()) return invalid("unknown CDF group");
    if (impl_->encoder_finished) {
        return Error(ErrorCode::invalid_state, "reset encoder before reuse", "dcvcrt.rans");
    }
    if (per_channel_size == 0 || symbols.size() % per_channel_size != 0) {
        return invalid("z symbols must contain complete non-empty channels");
    }
    const auto channel_count = symbols.size() / per_channel_size;
    if (start_offset > impl_->cdf_rows[cdf_group] ||
        channel_count > impl_->cdf_rows[cdf_group] - start_offset) {
        return invalid("z symbols exceed CDF rows");
    }
    if (symbols.empty()) return {};
    const auto half = symbols.size() / 2;
    if (impl_->use_two_coders && (half == 0 || half % per_channel_size != 0)) {
        return invalid("two-coder z input must split on a channel boundary");
    }
    try {
        impl_->encoder0->encode_z(
            copy_span(symbols.first(impl_->use_two_coders ? half : symbols.size())),
            static_cast<int>(cdf_group),
            static_cast<int>(start_offset),
            static_cast<int>(per_channel_size));
        if (impl_->use_two_coders) {
            const auto channel_half = half / per_channel_size;
            impl_->encoder1->encode_z(
                copy_span(symbols.subspan(half)),
                static_cast<int>(cdf_group),
                static_cast<int>(start_offset + channel_half),
                static_cast<int>(per_channel_size));
        }
        impl_->encoder_has_symbols = true;
        return {};
    } catch (const std::exception& exception) {
        return failure("encoding z", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "encoding z failed", "dcvcrt.rans");
    }
}

Result<std::vector<std::byte>> RansCodec::finish_encode() {
    if (impl_->encoder_finished) {
        return Error(ErrorCode::invalid_state, "encode session is already finished", "dcvcrt.rans");
    }
    if (!impl_->encoder_has_symbols) {
        impl_->encoder_finished = true;
        return std::vector<std::byte>{};
    }
    try {
        if (impl_->use_two_coders) impl_->encoder1->flush();
        impl_->encoder0->flush();
        const auto stream0 = impl_->encoder0->get_encoded_stream();
        if (!impl_->use_two_coders) {
            impl_->encoder_finished = true;
            std::vector<std::byte> output(stream0->size());
            std::memcpy(output.data(), stream0->data(), stream0->size());
            return output;
        }
        std::vector<std::uint8_t> merged(stream0->begin(), stream0->end());
        {
            const auto stream1 = impl_->encoder1->get_encoded_stream();
            if (stream0->empty() || stream1->empty()) {
                return Error(ErrorCode::internal_error, "empty split rANS stream", "dcvcrt.rans");
            }
            std::size_t identical = 0;
            const auto check = std::min<std::size_t>({stream0->size(), stream1->size(), 8});
            while (identical < check && (*stream0)[stream0->size() - 1 - identical] == 0 &&
                   (*stream1)[stream1->size() - 1 - identical] == 0) {
                ++identical;
            }
            if (identical == 0 && stream0->back() == stream1->back()) identical = 1;
            merged.reserve(stream0->size() + stream1->size() - identical);
            std::reverse_copy(
                stream1->begin(), stream1->end() - static_cast<std::ptrdiff_t>(identical),
                std::back_inserter(merged));
        }
        impl_->encoder_finished = true;
        std::vector<std::byte> output(merged.size());
        std::memcpy(output.data(), merged.data(), merged.size());
        return output;
    } catch (const std::exception& exception) {
        return failure("finishing encode", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "finishing encode failed", "dcvcrt.rans");
    }
}

void RansCodec::reset_encoder() noexcept {
    impl_->encoder0->reset();
    impl_->encoder1->reset();
    impl_->encoder_has_symbols = false;
    impl_->encoder_finished = false;
}

Result<void> RansCodec::set_stream(std::span<const std::byte> bitstream) {
    if (bitstream.size() < 4) {
        return Error(ErrorCode::malformed_bitstream, "rANS stream is shorter than its state", "dcvcrt.rans");
    }
    try {
        auto stream0 = std::make_shared<std::vector<std::uint8_t>>(bitstream.size());
        std::memcpy(stream0->data(), bitstream.data(), bitstream.size());
        impl_->decoder0->set_stream(stream0);
        if (impl_->use_two_coders) {
            auto stream1 = std::make_shared<std::vector<std::uint8_t>>(
                stream0->rbegin(), stream0->rend());
            impl_->decoder1->set_stream(stream1);
        }
        impl_->stream_set = true;
        impl_->stream_size = bitstream.size();
        if (impl_->decoder0->corrupt() ||
            (impl_->use_two_coders && impl_->decoder1->corrupt())) {
            impl_->stream_set = false;
            return Error(
                ErrorCode::malformed_bitstream, "rANS stream has an invalid initial state",
                "dcvcrt.rans");
        }
        return {};
    } catch (const std::exception& exception) {
        return failure("setting stream", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "setting stream failed", "dcvcrt.rans");
    }
}

Result<std::vector<std::int8_t>> RansCodec::decode_y(
    std::span<const std::uint8_t> indexes,
    std::size_t cdf_group) {
    if (!impl_->stream_set) {
        return Error(ErrorCode::invalid_state, "set rANS stream before decoding", "dcvcrt.rans");
    }
    if (cdf_group >= impl_->cdf_rows.size()) return invalid("unknown CDF group");
    try {
        std::vector<std::uint8_t> coded(indexes.size());
        const auto collected = collect_coded(indexes, impl_->cdf_rows[cdf_group], coded.data());
        if (!collected) return invalid("y decode index exceeds CDF rows");
        const auto count = *collected;
        const std::span<const std::uint8_t> rows(coded.data(), count);
        const auto half = count / 2;
        if (impl_->use_two_coders) {
            impl_->decoder1->decode_y(
                copy_span(rows.subspan(half)), static_cast<int>(cdf_group));
        }
        impl_->decoder0->decode_y(
            copy_span(rows.first(impl_->use_two_coders ? half : count)),
            static_cast<int>(cdf_group));
        const auto result0 = impl_->decoder0->get_decoded_tensor();
        std::vector<std::int8_t> symbols = std::move(*result0);
        if (impl_->use_two_coders) {
            const auto result1 = impl_->decoder1->get_decoded_tensor();
            symbols.insert(symbols.end(), result1->begin(), result1->end());
        }
        if (auto valid = impl_->check_decoders(); !valid) return valid.error();
        symbols.push_back(0);
        std::vector<std::int8_t> output(indexes.size());
        spread_coded(indexes, symbols.data(), output.data());
        return output;
    } catch (const std::exception& exception) {
        return failure("decoding y", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "decoding y failed", "dcvcrt.rans");
    }
}

Result<std::vector<std::int8_t>> RansCodec::decode_z(
    std::size_t symbol_count,
    std::size_t cdf_group,
    std::size_t start_offset,
    std::size_t per_channel_size) {
    if (!impl_->stream_set) {
        return Error(ErrorCode::invalid_state, "set rANS stream before decoding", "dcvcrt.rans");
    }
    if (cdf_group >= impl_->cdf_rows.size()) return invalid("unknown CDF group");
    if (per_channel_size == 0 || symbol_count % per_channel_size != 0) {
        return invalid("z decode count must contain complete non-empty channels");
    }
    const auto channel_count = symbol_count / per_channel_size;
    if (start_offset > impl_->cdf_rows[cdf_group] ||
        channel_count > impl_->cdf_rows[cdf_group] - start_offset) {
        return invalid("z decode count exceeds CDF rows");
    }
    if (symbol_count == 0) return std::vector<std::int8_t>{};
    const auto half = symbol_count / 2;
    if (impl_->use_two_coders && (half == 0 || half % per_channel_size != 0)) {
        return invalid("two-coder z decode must split on a channel boundary");
    }
    try {
        if (impl_->use_two_coders) {
            const auto channel_half = half / per_channel_size;
            impl_->decoder1->decode_z(
                static_cast<int>(symbol_count - half),
                static_cast<int>(cdf_group),
                static_cast<int>(start_offset + channel_half),
                static_cast<int>(per_channel_size));
        }
        impl_->decoder0->decode_z(
            static_cast<int>(impl_->use_two_coders ? half : symbol_count),
            static_cast<int>(cdf_group),
            static_cast<int>(start_offset),
            static_cast<int>(per_channel_size));
        const auto result0 = impl_->decoder0->get_decoded_tensor();
        std::vector<std::int8_t> output = std::move(*result0);
        if (impl_->use_two_coders) {
            const auto result1 = impl_->decoder1->get_decoded_tensor();
            output.insert(output.end(), result1->begin(), result1->end());
        }
        if (auto valid = impl_->check_decoders(); !valid) return valid.error();
        return output;
    } catch (const std::exception& exception) {
        return failure("decoding z", exception);
    } catch (...) {
        return Error(ErrorCode::internal_error, "decoding z failed", "dcvcrt.rans");
    }
}

Result<void> RansCodec::finish_decode() {
    if (!impl_->stream_set) {
        return Error(ErrorCode::invalid_state, "set rANS stream before finishing decode", "dcvcrt.rans");
    }
    if (auto valid = impl_->check_decoders(); !valid) return valid.error();
    impl_->stream_set = false;
    const auto& decoder0 = *impl_->decoder0;
    if (!impl_->use_two_coders) {
        if (!decoder0.at_initial_state() || decoder0.consumed_bytes() != impl_->stream_size) {
            return desynchronized("the rANS stream did not end at its initial state");
        }
        return {};
    }
    const auto& decoder1 = *impl_->decoder1;
    const auto consumed = decoder0.consumed_bytes() + decoder1.consumed_bytes();
    if (!decoder0.at_initial_state() || !decoder1.at_initial_state() ||
        consumed < impl_->stream_size || consumed > impl_->stream_size + max_split_overlap) {
        return desynchronized("the split rANS streams did not end at their initial states");
    }
    return {};
}

}  // namespace nvcr::dcvcrt
