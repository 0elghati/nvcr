#pragma once

// DCVC-RT under native numerics on a CUDA stream: everything between its networks, whichever provider runs those.

#include "../../../provider/cuda/session.hpp"

#include "nvcr/dcvcrt/backend.hpp"
#include "nvcr/configuration/configuration.hpp"

#include <functional>
#include <memory>
#include <string_view>
#include <vector>

namespace nvcr::dcvcrt {

// FP16 programs of the networks; where a bundle has them they run instead of TensorRT plans.
inline constexpr std::string_view fp16_pack = "dcvcrt.fp16";

struct NativeStages final {
    std::shared_ptr<cuda::ProgramSession> session;
    std::vector<provider::experimental::ExecutableStage> stages;
};
using StageLoader = std::function<Result<NativeStages>(const RuntimeConfiguration&)>;

// Calls `load` when it is initialized.
[[nodiscard]] std::unique_ptr<codec::CodecBackend> make_device_backend(StageLoader load);

// All networks from the FP16 pack of the session's bundle.
[[nodiscard]] Result<std::unique_ptr<codec::CodecBackend>> make_cuda_backend(
    const std::shared_ptr<provider::experimental::IProviderSession>& provider_session);

}  // namespace nvcr::dcvcrt
