#pragma once

// Directories of portable programs (docs/spec/cuda-bundle.md), for the providers that run them.

#include "../deterministic/fx_program.hpp"
#include "nvcr/common/error.hpp"
#include "nvcr/provider/experimental/session.hpp"

#include <filesystem>
#include <map>
#include <string>
#include <string_view>

namespace nvcr::provider {

// The manifest's files with their digests, if the programs are for this model and profile.
[[nodiscard]] Result<std::map<std::string, std::string>> program_files(
    const std::filesystem::path& root, const std::string& model_id, const std::string& numerics_profile, std::string_view subsystem);

// Checks the SHA-256 of files in a bundle, given by name.
[[nodiscard]] Result<void> verify_files(
    const std::filesystem::path& root, const std::map<std::string, std::string>& digests, std::string_view subsystem);

// The program of an exact stage: <component>.fxprog.json in the directory its artifact names, if it is the one the stream
// requires.
[[nodiscard]] Result<deterministic::fx::Program> exact_program(
    const experimental::ExecutableStageDescriptor& descriptor, std::string_view subsystem);
// Whether a program has the tensors that a stage names.
[[nodiscard]] Result<void> has_tensors(
    const deterministic::fx::Program& program, const experimental::ExecutableStageDescriptor& descriptor, std::string_view subsystem);

}  // namespace nvcr::provider
