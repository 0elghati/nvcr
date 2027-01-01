#pragma once

// Experimental provider-session vocabulary for the NVCR v2 boundary.
//
// This contract is intentionally separate from provider_api.hpp. Production
// construction uses it through the registry while the API remains experimental
// pending a public C++ API/ABI policy.

#include "nvcr/common/error.hpp"
#include "nvcr/provider/provider_api.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nvcr::provider::experimental {

enum class MemoryDomain : std::uint8_t {
    host = 0,
    pinned_host,
    provider_device,
};

enum class TensorDataType : std::uint8_t {
    uint8 = 0,
    int8,
    int32,
    float16,
    float32,
    int16,
};

enum class TensorAccess : std::uint8_t {
    read = 0,
    write,
    read_write,
};

struct DimensionBounds final {
    std::int64_t minimum{};
    std::int64_t maximum{};
};

// A provider buffer is opaque to the codec. The shared handle keeps the
// storage alive through every submission and completion that retains it.
// owner_id is a stable identity for the creating session and must be unique
// among live sessions.
class IProviderBuffer {
public:
    virtual ~IProviderBuffer() = default;

    [[nodiscard]] virtual std::size_t size_bytes() const noexcept = 0;
    [[nodiscard]] virtual MemoryDomain domain() const noexcept = 0;
    [[nodiscard]] virtual std::string_view owner_id() const noexcept = 0;

    // Host-addressable storage for host and pinned_host buffers whose provider
    // allows codec-side access; empty for device storage.
    [[nodiscard]] virtual std::span<std::byte> host_bytes() noexcept { return {}; }
};

using BufferHandle = std::shared_ptr<IProviderBuffer>;

struct BufferSlice final {
    BufferHandle buffer;
    std::size_t offset_bytes{};
    std::size_t size_bytes{};
};

struct TensorContract final {
    std::string name;
    TensorDataType data_type{};
    TensorAccess access{};
    std::vector<DimensionBounds> dimensions;
};

struct TensorView final {
    // Metadata is borrowed only for submit(); the buffer handle may be retained
    // until the returned Completion finishes.
    std::string_view name;
    TensorDataType data_type{};
    std::vector<std::int64_t> shape;
    TensorAccess access{};
    BufferSlice storage;
};

// The descriptor and tensor contract are immutable after the stage is loaded.
struct ExecutableStageDescriptor final {
    std::string stage_id;
    ArtifactDescriptor artifact;
    std::vector<TensorContract> tensors;
    // Codec-requested settings keyed by target, e.g. "qnn.htp_performance_mode".
    // A stage that chooses an encoder's symbols takes lowest_index_option: it must
    // choose 0 wherever the entropy index is lower, or not load.
    std::map<std::string, std::string, std::less<>> provider_options;
    // Empty: the provider's native arithmetic. Otherwise an NVCR exact numerics
    // profile id (for example "nvcr.intconv.v1"): the artifact is a portable
    // program, artifact.expected_digest is its required SHA-256, and the
    // provider must reproduce the profile's reference bits or refuse the stage
    // with incompatible_precision. It never falls back to native arithmetic.
    std::string numerics_profile;
};

inline constexpr std::string_view lowest_index_option = "symbols.lowest_index";

class IExecutableStage {
public:
    virtual ~IExecutableStage() = default;

    [[nodiscard]] virtual const ExecutableStageDescriptor& descriptor() const noexcept = 0;
    [[nodiscard]] virtual std::string_view owner_id() const noexcept = 0;
};

using ExecutableStage = std::shared_ptr<const IExecutableStage>;

// Completion represents provider work without exposing a provider event type.
// wait() reports asynchronous failures and may be called more than once.
class ICompletion {
public:
    virtual ~ICompletion() = default;

    [[nodiscard]] virtual std::string_view owner_id() const noexcept = 0;
    [[nodiscard]] virtual bool ready() const noexcept = 0;
    [[nodiscard]] virtual Result<void> wait() = 0;
};

using Completion = std::shared_ptr<ICompletion>;

struct ExecutionDependency final {
    Completion completion;
};

class IProviderSession {
public:
    virtual ~IProviderSession() = default;

    [[nodiscard]] virtual std::string_view owner_id() const noexcept = 0;

    [[nodiscard]] virtual Result<BufferHandle> allocate(
        std::size_t size_bytes,
        MemoryDomain domain) = 0;

    [[nodiscard]] virtual Result<ExecutableStage> load_stage(
        ExecutableStageDescriptor descriptor) = 0;

    // The same for some stages at once, which a provider can load side by side.
    // Returns them in the same order, or the first error.
    [[nodiscard]] virtual Result<std::vector<ExecutableStage>> load_stages(
        std::vector<ExecutableStageDescriptor> descriptors) {
        std::vector<ExecutableStage> stages;
        for (auto& descriptor : descriptors) {
            auto loaded = load_stage(std::move(descriptor));
            if (!loaded) return loaded.error();
            stages.push_back(std::move(loaded.value()));
        }
        return stages;
    }

    // True only when this session executes the profile exactly and its
    // implementation passes the profile's conformance suite.
    [[nodiscard]] virtual bool supports_numerics_profile(std::string_view profile) const noexcept {
        static_cast<void>(profile);
        return false;
    }

    // Whether submit() takes any tensor of a stage's program as an input or output,
    // by its name in the program, and runs only what lies between. A codec can then
    // split a stage and let the host work while a part of it runs.
    [[nodiscard]] virtual bool splits_stages() const noexcept { return false; }

    // An nvcr.fx.v1 or v2 stage takes and returns int32 tensors. In host memory they can
    // also be int8 or uint8; an output that does not fit then fails the stage.
    //
    // All stages, buffers, and dependencies must belong to this session.
    // Implementations validate names, shapes, access modes, and byte bounds
    // before enqueueing work.
    [[nodiscard]] virtual Result<Completion> submit(
        const ExecutableStage& stage,
        std::span<const TensorView> tensors,
        std::span<const ExecutionDependency> dependencies) = 0;

    // For profiling only. Between these two calls, which come from one thread, a codec codes
    // one unit, and a provider that profiles reports what it does in between together.
    virtual void begin_unit(std::string_view operation, bool intra, std::uint64_t index) {
        static_cast<void>(operation);
        static_cast<void>(intra);
        static_cast<void>(index);
    }
    virtual void end_unit() noexcept {}
    // Time the codec itself spent on the host within the unit.
    virtual void record_host_time(std::string_view name, double milliseconds) {
        static_cast<void>(name);
        static_cast<void>(milliseconds);
    }

    // Wait for this session's outstanding work and clear transient execution
    // state. Loaded stages and retained buffers remain valid. Destruction has
    // the same wait-for-owned-work rule but cannot report completion errors.
    [[nodiscard]] virtual Result<void> reset() = 0;
};

}  // namespace nvcr::provider::experimental
