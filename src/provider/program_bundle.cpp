#include "program_bundle.hpp"

#include "../common/sha256.hpp"
#include "../deterministic/parallel.hpp"
#include "bundle.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace nvcr::provider {

namespace fs = std::filesystem;

Result<std::map<std::string, std::string>> program_files(
    const fs::path& root, const std::string& model_id, const std::string& numerics_profile, std::string_view subsystem) {
    const auto invalid = [&](std::string message) {
        return Error(ErrorCode::incompatible_version, std::string(cuda_manifest) + ": " + std::move(message), std::string(subsystem));
    };
    auto manifest = detail::json::parse_file(root / cuda_manifest, subsystem);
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

Result<void> verify_files(const fs::path& root, const std::map<std::string, std::string>& digests, std::string_view subsystem) {
    // Bundles have hundreds of megabytes.
    const std::vector<std::pair<std::string, std::string>> files(digests.begin(), digests.end());
    std::vector<Result<void>> checked(files.size());
    deterministic::parallel_for(static_cast<std::int32_t>(files.size()), [&](std::int32_t item) {
        const auto index = static_cast<std::size_t>(item);
        const auto& [name, digest] = files[index];
        const auto actual = detail::sha256_file(root / name, subsystem);
        if (!actual || actual.value() != digest) {
            checked[index] = Error(actual ? ErrorCode::digest_mismatch : ErrorCode::missing_artifact,
                                   "engine bundle file " + name +
                                       (actual ? " is damaged (SHA-256 mismatch)" : " is missing or unreadable"),
                                   std::string(subsystem));
        }
    });
    for (const auto& file : checked) {
        if (!file) return file;
    }
    return {};
}

Result<void> has_tensors(const deterministic::fx::Program& program, const experimental::ExecutableStageDescriptor& descriptor,
                         std::string_view subsystem) {
    const auto& names = program.tensor_names;
    for (const auto& contract : descriptor.tensors) {
        if (std::find(names.begin(), names.end(), contract.name) == names.end()) {
            return Error(ErrorCode::invalid_argument, descriptor.artifact.component_id + " has no tensor " + contract.name,
                         std::string(subsystem));
        }
    }
    return {};
}

Result<deterministic::fx::Program> exact_program(const experimental::ExecutableStageDescriptor& descriptor, std::string_view subsystem) {
    const fs::path directory = descriptor.artifact.path;
    const auto& component = descriptor.artifact.component_id;
    auto digest = deterministic::fx::program_digest(directory, component);
    if (!digest) return digest.error();
    std::string expected;
    for (const auto byte : descriptor.artifact.expected_digest) {
        constexpr char digits[] = "0123456789abcdef";
        expected += digits[static_cast<unsigned>(byte) >> 4U];
        expected += digits[static_cast<unsigned>(byte) & 15U];
    }
    if (digest.value() != expected) {
        return Error(ErrorCode::digest_mismatch, component + " is not the program the stream requires", std::string(subsystem));
    }
    return deterministic::fx::load_program(directory, component, descriptor.numerics_profile);
}

}  // namespace nvcr::provider
