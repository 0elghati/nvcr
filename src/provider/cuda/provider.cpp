#include "provider.hpp"

#include "../../common/json.hpp"
#include "../../common/sha256.hpp"
#include "../bundle.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "nvcr/runtime/registry.hpp"
#include "session.hpp"

#include <new>

namespace nvcr::cuda {
namespace {

constexpr std::string_view subsystem = "cuda";

Error invalid(std::string message) {
    return Error(ErrorCode::incompatible_version,
                 std::string(provider::cuda_manifest) + ": " + std::move(message), std::string(subsystem));
}

// The manifest's files with their digests (docs/spec/cuda-bundle.md).
Result<std::map<std::string, std::string>> read_manifest(const fs::path& root, const std::string& model_id,
                                                         const std::string& numerics_profile) {
    auto manifest = detail::json::parse_file(root / provider::cuda_manifest, subsystem);
    if (!manifest) return manifest.error();
    const auto is = [&](std::string_view key, std::string_view expected) {
        const auto* value = manifest.value().find(key);
        return value != nullptr && value->string_value == expected;
    };
    if (!is("schema", "nvcr.cuda-bundle.v1")) return invalid("not a nvcr.cuda-bundle.v1 manifest");
    if (!is("model_profile_id", model_id)) return invalid("the bundle is not for the model " + model_id);
    if (!is("numerics_profile", numerics_profile)) return invalid("the bundle's programs are not for " + numerics_profile);
    if (!is("shape_profile", "any")) return invalid("the bundle's programs do not take pictures of any size");
    std::map<std::string, std::string> files;
    if (const auto* listed = manifest.value().find("files"); listed != nullptr) {
        for (const auto& [name, digest] : listed->object_value) {
            const fs::path path(name);
            if (name.empty() || name.find('\\') != std::string::npos || path.is_absolute() || path.lexically_normal() != path ||
                *path.begin() == ".." || !detail::sha256_bytes(digest.string_value)) {
                return invalid("invalid file entry '" + name + "'");
            }
            files.emplace(name, digest.string_value);
        }
    }
    if (files.empty()) return invalid("lists no files");
    return files;
}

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
        // Native networks are programs of the FP16 pack in a directory for nvcr.fx.v1. The codec knows which it needs.
        auto files = read_manifest(bundle_root_, configuration.artifacts.model_id,
                                   native ? std::string(numerics::fx_v1) : profile);
        if (!files) return files.error();
        if (auto verified = verify_files(bundle_root_, files.value(), subsystem); !verified) return verified;
        bundle_files_ = std::move(files.value());
        profiler_ = BackendProfiler(configuration.provider.enable_profiling);
        if (auto opened = open(configuration.provider.device_id); !opened) return opened;
        return native ? scratch_arena_.initialize(configuration.provider.device_arena_bytes) : Result<void>{};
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
