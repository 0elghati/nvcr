#include "provider.hpp"

#include "../program_bundle.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "nvcr/runtime/registry.hpp"
#include "session.hpp"

#include <future>
#include <new>

namespace nvcr::cuda {
namespace {

constexpr std::string_view subsystem = "cuda";

class CudaSession final : public ProgramSession {
public:
    CudaSession() : ProgramSession(std::string(subsystem)) {}

    [[nodiscard]] Result<void> initialize(const RuntimeConfiguration& configuration) {
        const auto& profile = configuration.codec.numerics_profile;
        const bool native = profile == numerics::native;
        if (!native && !numerics::is_fx(profile)) {
            return Error(ErrorCode::incompatible_precision,
                         "the cuda provider runs nvcr.fx.v1, nvcr.fx.v2 and native only, not " + profile, provider_);
        }
        bundle_root_ = configuration.artifacts.intra_engine_path;
        // Native networks are programs of the FP16 packs in a directory for nvcr.fx.v1. The codec knows which it needs.
        auto files = provider::program_files(bundle_root_, configuration.artifacts.model_id,
                                             native ? std::string(numerics::fx_v1) : profile, subsystem);
        if (!files) return files.error();
        // Both take a tenth of a second or more. Nothing reads the files before they are verified.
        auto verifying = std::async([&] { return provider::verify_files(bundle_root_, files.value(), subsystem); });
        const auto opened = open(configuration.provider.device_id);
        if (auto verified = verifying.get(); !verified) return verified;
        if (!opened) return opened;
        bundle_files_ = std::move(files.value());
        profiler_ = BackendProfiler(configuration.provider.enable_profiling);
        if (native) scratch_arena_.expect(configuration.provider.device_arena_bytes);
        return {};
    }
};

Result<std::shared_ptr<session_api::IProviderSession>> make_session(const RuntimeConfiguration& configuration) {
    try {
        auto session = std::make_shared<CudaSession>();
        if (auto initialized = session->initialize(configuration); !initialized) return initialized.error();
        return std::static_pointer_cast<session_api::IProviderSession>(std::move(session));
    } catch (const std::bad_alloc&) {
        return Error(ErrorCode::resource_exhausted, "cannot allocate the provider session", std::string(subsystem));
    }
}

}  // namespace

void register_provider() {
    runtime::Registry::instance().register_provider({
        provider::ProviderDescriptor{provider::ProviderKind::cuda, std::string(subsystem),
                                     std::string(current_software_version_string), "NVCR's own CUDA kernels"},
        provider::ProviderCapabilities{
            .supports_fp16 = true,
            .supports_int8 = false,
            .supports_dynamic_shapes = true,
            .supports_cuda_graphs = false,
            .target_device = "cuda",
        },
        {},
        {},
        make_session,
    });
}

}  // namespace nvcr::cuda
