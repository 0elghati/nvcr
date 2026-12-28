#include "nvcr/dcvcrt/adapter.hpp"

#include "nvcr/dcvcrt/backend.hpp"
#include "nvcr/runtime/registry.hpp"

#include "fx_backend.hpp"
#include "host_backend.hpp"
#include "session.hpp"

#if defined(NVCR_HAS_CUDA)
#include "backend/cuda/backend.hpp"
#endif
#if defined(NVCR_HAS_TENSORRT)
#include "nvcr/dcvcrt/tensorrt_backend.hpp"
#endif

#include <memory>

namespace nvcr::dcvcrt {
namespace {

class DcvcrtAdapter final : public codec::ICodecAdapter {
public:
    [[nodiscard]] codec::CodecDescriptor descriptor() const override {
        return codec_descriptor();
    }

    [[nodiscard]] codec::CodecCapabilities capabilities() const override {
        register_codec();
        const auto entry = runtime::Registry::instance().find_codec(codec_descriptor().id);
        return entry ? entry->capabilities : codec::CodecCapabilities{};
    }

    [[nodiscard]] codec::OptionSchema encoder_options() const override {
        register_codec();
        const auto entry = runtime::Registry::instance().find_codec(codec_descriptor().id);
        return entry ? entry->encoder_options : codec::OptionSchema{};
    }

    [[nodiscard]] codec::OptionSchema decoder_options() const override {
        register_codec();
        const auto entry = runtime::Registry::instance().find_codec(codec_descriptor().id);
        return entry ? entry->decoder_options : codec::OptionSchema{};
    }

    [[nodiscard]] Result<codec::Sessions>
    create_sessions(
        const RuntimeConfiguration& configuration,
        std::shared_ptr<provider::experimental::IProviderSession>
            provider_session) override {
        // Under nvcr.fx.v1 and v2 one provider-neutral flow serves every provider that implements them.
        if (numerics::is_fx(configuration.codec.numerics_profile)) {
            auto backend = make_fx_backend(std::move(provider_session));
            if (!backend) return backend.error();
            return make_sessions(configuration, std::move(backend.value()));
        }
#if defined(NVCR_HAS_TENSORRT)
        if (configuration.provider.id == tensorrt_provider_descriptor().id) {
            auto backend = make_tensorrt_backend(std::move(provider_session));
            if (!backend) return backend.error();
            return make_sessions(configuration, std::move(backend.value()));
        }
#endif
#if defined(NVCR_HAS_CUDA)
        if (configuration.provider.id == "cuda") {
            auto backend = make_cuda_backend(provider_session);
            if (!backend) return backend.error();
            return make_sessions(configuration, std::move(backend.value()));
        }
#endif
        // Other providers run DCVC-RT's inter-stage transforms on the host.
        auto backend = make_host_backend(std::move(provider_session));
        if (!backend) return backend.error();
        return make_sessions(configuration, std::move(backend.value()));
    }
};

}  // namespace

Result<std::unique_ptr<codec::ICodecAdapter>> make_adapter() {
    return std::unique_ptr<codec::ICodecAdapter>(std::make_unique<DcvcrtAdapter>());
}

}  // namespace nvcr::dcvcrt
