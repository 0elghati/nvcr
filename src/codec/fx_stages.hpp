#pragma once

// Running a codec's stages on a generic provider session: provider buffers,
// a pool that reuses them across frames, and one call per stage. Shared by the
// codecs that run under nvcr.fx.v1 or v2, whatever provider implements it.

#include "stream_numerics.hpp"

#include "nvcr/common/error.hpp"
#include "nvcr/configuration/configuration.hpp"
#include "nvcr/provider/experimental/session.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nvcr::codec::fx {

namespace api = provider::experimental;

struct Buffer final {
    api::BufferHandle handle;
    std::array<std::int64_t, 4> shape{};
    api::TensorDataType type{api::TensorDataType::int32};
    bool host{false};

    [[nodiscard]] std::size_t count() const {
        return static_cast<std::size_t>(shape[0] * shape[1] * shape[2] * shape[3]);
    }
    [[nodiscard]] std::size_t bytes() const;
    // The elements of a host buffer.
    template <class T>
    [[nodiscard]] std::span<T> as() const {
        return {reinterpret_cast<T*>(handle->host_bytes().data()), count()};
    }
    [[nodiscard]] std::span<std::int32_t> ints() const { return as<std::int32_t>(); }
    [[nodiscard]] std::span<std::uint16_t> halves() const { return as<std::uint16_t>(); }
};

// host: the codec reads or writes the values; otherwise device memory is preferred.
[[nodiscard]] Result<Buffer> allocate(api::IProviderSession& session, std::array<std::int64_t, 4> shape, bool host,
                                      api::TensorDataType type = api::TensorDataType::int32);

// Storage is reused across frames: a pooled buffer is free when only the pool holds it.
class BufferPool final {
public:
    [[nodiscard]] Result<Buffer> take(api::IProviderSession& session, std::array<std::int64_t, 4> shape, bool host,
                                      api::TensorDataType type = api::TensorDataType::int32);

private:
    std::vector<Buffer> pool_;
};

struct Bind final {
    std::string_view name;
    const Buffer* buffer;
};

// Submits stages that run one after the other. Keeps their buffers until they are done, so a pooled buffer comes
// back when neither the codec nor a stage needs it any more. When a stage fails, the next call says so, and whatever
// was submitted up to then is over.
class Queue final {
public:
    [[nodiscard]] Result<api::Completion> submit(api::IProviderSession& session, const api::ExecutableStage& stage,
                                                 const std::vector<Bind>& in, const std::vector<Bind>& out);
    // Until this stage and all before it are done.
    [[nodiscard]] Result<void> wait(const api::Completion& last);
    // Until every stage is done.
    [[nodiscard]] Result<void> finish();

private:
    Result<void> finish_first();
    std::deque<api::Completion> running_;
};

// A codec's normative stage: its program and the program's tensors (empty names pad).
struct StageTensors final {
    std::string_view component;
    std::array<std::string_view, 7> inputs;
    std::array<std::string_view, 5> outputs;
};

// The codec's stages under the configured profile from the programs in directory, bound by component,
// and the stream identity over their digests and the entropy rules the codec
// keeps next to them (entropy_file).
[[nodiscard]] Result<NormativeStages> normative_stages(const RuntimeConfiguration& configuration,
                                                       std::string_view codec_id,
                                                       const std::filesystem::path& directory,
                                                       std::span<const StageTensors> stages,
                                                       std::string_view entropy_file);

// An FP16 stage around the exact ones: its name in the bundle and its tensors, whose size is not fixed.
struct Fp16Stage final {
    std::string component;
    std::vector<api::TensorContract> tensors;
    std::map<std::string, std::string, std::less<>> options{};
};
[[nodiscard]] api::TensorContract reads(std::string name, api::TensorDataType type, std::int64_t channels);
[[nodiscard]] api::TensorContract writes(std::string name, api::TensorDataType type, std::int64_t channels);
[[nodiscard]] api::TensorContract factors(std::string name, std::int64_t channels);  // one half per channel, read

using Stages = std::map<std::string, api::ExecutableStage, std::less<>>;
// Loads stages from the codec's bundle, up to the first one that is missing.
[[nodiscard]] Result<void> load(api::IProviderSession& session, const RuntimeConfiguration& configuration,
                                std::string_view codec_id, std::span<const Fp16Stage> wanted, Stages& stages);
// The same for stages that only an encoder needs. not_implemented: one is missing, so this provider can only decode.
[[nodiscard]] Result<void> load_encoder(api::IProviderSession& session, const RuntimeConfiguration& configuration,
                                        std::string_view codec_id, std::span<const Fp16Stage> wanted, Stages& stages);

// Runs a stage and waits for it.
[[nodiscard]] Result<void> run(api::IProviderSession& session, const api::ExecutableStage& stage,
                               const std::vector<Bind>& in, const std::vector<Bind>& out);

}  // namespace nvcr::codec::fx
