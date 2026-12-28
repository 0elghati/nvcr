#include "nvcr/runtime/runtime.hpp"

#include "rate_control.hpp"

#include "nvcr/codec/runtime.hpp"
#include "nvcr/logging/logger.hpp"
#include "nvcr/memory/memory_pool.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "nvcr/runtime/registry.hpp"

#include <algorithm>
#include <deque>
#include <mutex>
#include <new>
#include <optional>
#include <utility>

namespace nvcr {

struct Runtime::Impl final {
    Impl(
        RuntimeConfiguration runtime_configuration,
        codec::Sessions sessions,
        std::shared_ptr<LoggerFactory> logger_factory)
        : configuration(std::move(runtime_configuration)),
          logger(logger_factory->create("runtime")),
          stats(sessions.statistics ? std::move(sessions.statistics) :
                                      std::make_shared<Statistics>()),
          host_pool(make_host_memory_resource(), configuration.runtime.memory_pool_bytes),
          encoder(std::move(sessions.encoder)),
          decoder(std::move(sessions.decoder)) {}

    RuntimeConfiguration configuration;
    std::shared_ptr<Logger> logger;
    std::shared_ptr<Statistics> stats;
    MemoryPool host_pool;
    std::unique_ptr<IEncoderSession> encoder;
    std::unique_ptr<IDecoderSession> decoder;
    std::deque<Packet> earlier;  // units from before a requested keyframe
    std::optional<runtime::RateControl> rate_control;
    mutable std::mutex mutex;
    RuntimeState state{RuntimeState::initializing};

    Result<Packet> receive_unit() {
        auto packet = encoder->receive_access_unit();
        if (packet && rate_control) {
            rate_control->coded(packet.value().size(), packet.value().frame_type() == FrameType::intra);
        }
        return packet;
    }

    // Ends the sequence. What the codec still held back comes out before the next one.
    Result<void> start_over() {
        if (auto flushed = encoder->flush(); !flushed) return flushed;
        for (;;) {
            auto packet = receive_unit();
            if (!packet) {
                if (packet.error().code() != ErrorCode::end_of_stream) return packet.error();
                return encoder->reset();
            }
            earlier.push_back(std::move(packet.value()));
        }
    }
};

Runtime::Runtime(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Runtime::~Runtime() = default;
Runtime::Runtime(Runtime&&) noexcept = default;
Runtime& Runtime::operator=(Runtime&&) noexcept = default;
Result<Runtime> Runtime::create(RuntimeConfiguration configuration) {
    configuration.reconcile_legacy_fields();
    auto valid = ConfigurationLoader::validate(configuration);
    if (!valid) return valid.error();

    auto& registry = runtime::Registry::instance();
    auto adapter = registry.create_codec(configuration.codec.id);
    if (!adapter) return adapter.error();

    // The codec runs only under a profile it declares (the first is its default),
    // and an exact profile only on a provider that implements it.
    const auto profiles = adapter.value()->capabilities().numerics_profiles;
    auto& profile = configuration.codec.numerics_profile;
    if (profile.empty() && !profiles.empty()) profile = profiles.front();
    if (std::find(profiles.begin(), profiles.end(), profile) == profiles.end()) {
        return Error(ErrorCode::incompatible_precision,
                     configuration.codec.id + " does not run under numerics profile '" + profile + "'",
                     "runtime");
    }
    const bool exact = profile != nvcr::numerics::native;
    if (configuration.codec.kept_states > 0 && !nvcr::numerics::is_fx(profile)) {
        return Error(ErrorCode::incompatible_precision,
                     "an encoder can keep earlier states under " + std::string(nvcr::numerics::fx_v1) + " and " +
                         std::string(nvcr::numerics::fx_v2) + " only",
                     "runtime");
    }

    if (!registry.compatible(configuration.codec.id, configuration.provider.id)) {
        return Error(
            ErrorCode::missing_provider,
            "codec/provider selection is not registered: " + configuration.codec.id +
                "/" + configuration.provider.id,
            "runtime");
    }

    runtime::RuntimeServices services(registry, configuration.provider.id);
    auto provider_session = services.create_provider_session(configuration);
    if (provider_session) {
        if (exact && !provider_session.value()->supports_numerics_profile(profile)) {
            return Error(ErrorCode::incompatible_precision,
                         configuration.provider.id + " does not implement numerics profile '" + profile + "'",
                         "runtime");
        }
        auto sessions = adapter.value()->create_sessions(
            configuration, std::move(provider_session.value()));
        if (sessions) {
            return create(std::move(configuration), std::move(sessions.value()));
        }
        if (sessions.error().code() != ErrorCode::not_implemented) {
            return sessions.error();
        }
    } else if (provider_session.error().code() != ErrorCode::not_implemented) {
        return provider_session.error();
    }

    if (exact) {
        return Error(ErrorCode::incompatible_precision,
                     "numerics profile '" + profile + "' needs a provider session", "runtime");
    }
    auto components = adapter.value()->create_components(configuration, services);
    if (!components) return components.error();
    return create(std::move(configuration), std::move(components.value()));
}

Result<Runtime> Runtime::create(
    RuntimeConfiguration configuration, codec::Sessions sessions) {
    configuration.reconcile_legacy_fields();
    auto valid = ConfigurationLoader::validate(configuration);
    if (!valid) {
        return valid.error();
    }
    if (!sessions.encoder || !sessions.decoder) {
        return Error(
            ErrorCode::dependency_unavailable,
            "codec encoder and decoder sessions must be provided",
            "runtime");
    }

    try {
        auto logger_factory = make_default_logger_factory(configuration.runtime.log_level);
        auto impl = std::make_unique<Impl>(
            std::move(configuration), std::move(sessions), std::move(logger_factory));
        impl->state = RuntimeState::ready;
        impl->logger->log(LogLevel::info, "NVCR runtime is ready");
        return Runtime(std::move(impl));
    } catch (const std::bad_alloc&) {
        return Error(
            ErrorCode::resource_exhausted,
            "unable to allocate runtime resources",
            "runtime");
    } catch (const std::exception& exception) {
        return Error(ErrorCode::internal_error, exception.what(), "runtime");
    }
}

Result<Runtime> Runtime::create(
    RuntimeConfiguration configuration, codec::Components components) {
    configuration.reconcile_legacy_fields();
    auto sessions = codec::make_legacy_sessions(configuration, std::move(components));
    if (!sessions) return sessions.error();
    return create(std::move(configuration), std::move(sessions.value()));
}

// ---------------------------------------------------------------------------
// IEncoderSession
// ---------------------------------------------------------------------------

Result<void> Runtime::send_frame(const Frame& frame) {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    if (frame.size_bytes() == 0) {
        return Error(ErrorCode::invalid_argument, "cannot encode an empty frame", "runtime");
    }
    try {
        if (impl_->rate_control) {
            const auto qp = impl_->rate_control->qp(
                frame.timestamp(), static_cast<double>(frame.width()) * frame.height(),
                impl_->encoder->starts_sequence());
            if (auto set = impl_->encoder->set_qp(qp); !set) return set;
        }
        return impl_->encoder->send_frame(frame);
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<Packet> Runtime::receive_access_unit() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (!impl_->earlier.empty()) {
        auto packet = std::move(impl_->earlier.front());
        impl_->earlier.pop_front();
        return packet;
    }
    return impl_->receive_unit();
}

Result<void> Runtime::request_keyframe() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    // All under one lock: a frame that another thread sends comes before the request or after it.
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    try {
        return impl_->start_over();
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<bool> Runtime::recover(Timestamp last_decoded) {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    try {
        auto returned = impl_->encoder->return_to(last_decoded);
        if (!returned || returned.value()) return returned;
        if (auto started = impl_->start_over(); !started) return started.error();
        return false;
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<void> Runtime::set_qp(std::uint32_t qp) {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    if (qp > 63U) {
        return Error(ErrorCode::invalid_argument, "the QP must be in [0, 63]", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    impl_->rate_control.reset();
    return impl_->encoder->set_qp(qp);
}

Result<void> Runtime::set_bit_rate(std::uint64_t bits_per_second) {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    if (bits_per_second == 0U) {
        return Error(ErrorCode::invalid_argument, "the bit rate must be positive", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    const auto rate = static_cast<double>(bits_per_second);
    if (impl_->rate_control) impl_->rate_control->set_rate(rate);
    else impl_->rate_control.emplace(rate);
    return {};
}

Result<std::vector<std::byte>> Runtime::stream_header() const {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (nvcr::numerics::is_draft(impl_->configuration.codec.numerics_profile)) return std::vector<std::byte>{};
    return impl_->encoder->stream_header();
}

// ---------------------------------------------------------------------------
// IDecoderSession
// ---------------------------------------------------------------------------

Result<void> Runtime::send_access_unit(const Packet& packet) {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    try {
        return impl_->decoder->send_access_unit(packet);
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<Frame> Runtime::receive_frame() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    return impl_->decoder->receive_frame();
}

// ---------------------------------------------------------------------------
// Shared flush / reset (both directions)
// ---------------------------------------------------------------------------

Result<void> Runtime::flush() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    try {
        auto encoder = impl_->encoder->flush();
        auto decoder = impl_->decoder->flush();
        if (!encoder) return encoder.error();
        return decoder;
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<void> Runtime::reset() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    impl_->earlier.clear();
    auto encoder = impl_->encoder->reset();
    auto decoder = impl_->decoder->reset();
    if (!encoder) return encoder.error();
    return decoder;
}

// ---------------------------------------------------------------------------
// Compatibility aliases (preserved for CLI / tests that call encode/decode)
// ---------------------------------------------------------------------------

Result<Packet> Runtime::encode(const Frame& frame) {
    auto sent = send_frame(frame);
    if (!sent) return sent.error();
    return receive_access_unit();
}

Result<Frame> Runtime::decode(const Packet& packet) {
    auto sent = send_access_unit(packet);
    if (!sent) return sent.error();
    return receive_frame();
}

Result<void> Runtime::flush_encoder() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    try {
        return impl_->encoder->flush();
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<void> Runtime::reset_encoder() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    impl_->earlier.clear();
    return impl_->encoder->reset();
}

Result<void> Runtime::flush_decoder() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    try {
        return impl_->decoder->flush();
    } catch (const std::exception& e) {
        return Error(ErrorCode::backend_error, e.what(), "runtime");
    } catch (...) {
        return Error(ErrorCode::backend_error, "unknown backend failure", "runtime");
    }
}

Result<void> Runtime::reset_decoder() {
    if (!impl_) {
        return Error(ErrorCode::invalid_state, "runtime was moved from", "runtime");
    }
    std::scoped_lock lock(impl_->mutex);
    if (impl_->state != RuntimeState::ready) {
        return Error(ErrorCode::invalid_state, "runtime is not ready", "runtime");
    }
    return impl_->decoder->reset();
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

RuntimeState Runtime::state() const noexcept {
    if (!impl_) {
        return RuntimeState::stopped;
    }
    std::scoped_lock lock(impl_->mutex);
    return impl_->state;
}

StatisticsSnapshot Runtime::statistics() const noexcept {
    if (!impl_) {
        return {};
    }
    return impl_->stats->snapshot();
}

}  // namespace nvcr
