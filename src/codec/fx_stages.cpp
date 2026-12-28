#include "fx_stages.hpp"

#include "../common/sha256.hpp"
#include "../deterministic/fx_program.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace nvcr::codec::fx {

std::size_t Buffer::bytes() const {
    switch (type) {
    case api::TensorDataType::int32: return count() * 4U;
    case api::TensorDataType::int16:
    case api::TensorDataType::float16: return count() * 2U;
    default: return count();
    }
}

Result<Buffer> allocate(api::IProviderSession& session, std::array<std::int64_t, 4> shape, bool host,
                        api::TensorDataType type) {
    Buffer buffer{nullptr, shape, type, host};
    const std::array<api::MemoryDomain, 3> domains{api::MemoryDomain::provider_device, api::MemoryDomain::pinned_host,
                                                   api::MemoryDomain::host};
    for (std::size_t i = host ? 1 : 0; i < domains.size(); ++i) {
        auto allocated = session.allocate(buffer.bytes(), domains[i]);
        if (allocated && (!host || !allocated.value()->host_bytes().empty())) {
            buffer.handle = std::move(allocated.value());
            return buffer;
        }
    }
    return Error(ErrorCode::backend_error, "cannot allocate a provider buffer", "codec.fx");
}

Result<Buffer> BufferPool::take(api::IProviderSession& session, std::array<std::int64_t, 4> shape, bool host,
                                api::TensorDataType type) {
    Buffer wanted{nullptr, shape, type, host};
    for (const auto& pooled : pool_) {
        if (pooled.handle.use_count() == 1 && pooled.host == host && pooled.bytes() == wanted.bytes()) {
            wanted.handle = pooled.handle;
            return wanted;
        }
    }
    auto made = allocate(session, shape, host, type);
    if (made) pool_.push_back(made.value());
    return made;
}

Result<NormativeStages> normative_stages(const RuntimeConfiguration& configuration, std::string_view codec_id,
                                        const std::filesystem::path& directory, std::span<const StageTensors> stages,
                                        std::string_view entropy_file) {
    const auto& profile = configuration.codec.numerics_profile;
    NormativeStages result;
    std::vector<NormativeStageIdentity> identities;
    for (const auto& [component, inputs, outputs] : stages) {
        auto digest = deterministic::fx::program_digest(directory, component);
        if (!digest) {
            return Error(ErrorCode::missing_artifact,
                         "the engine bundle has no " + profile + " program " +
                             std::string(component) + " in " + directory.string() +
                             "; install a bundle for exact numerics (docs/cross-target-decode.md), or encode with "
                             "numerics native, for this GPU model alone",
                         "codec.fx");
        }
        auto bytes = detail::sha256_bytes(digest.value());
        if (!bytes) return Error(ErrorCode::internal_error, "program digest is not SHA-256", "codec.fx");
        identities.push_back(NormativeStageIdentity{std::string(component), *bytes});
        api::ExecutableStageDescriptor descriptor;
        descriptor.stage_id = std::string(component);
        descriptor.artifact.codec_id = std::string(codec_id);
        descriptor.artifact.model_set_id = configuration.artifacts.model_id;
        descriptor.artifact.component_id = std::string(component);
        descriptor.artifact.provider_id = configuration.provider.id;
        descriptor.artifact.precision = "int32";
        descriptor.artifact.path = directory.string();
        descriptor.artifact.expected_digest.assign(bytes->begin(), bytes->end());
        descriptor.numerics_profile = profile;
        const auto add = [&](std::string_view name, api::TensorAccess access) {
            if (name.empty()) return;
            descriptor.tensors.push_back(api::TensorContract{std::string(name), api::TensorDataType::int32, access,
                                                             {{1, 1}, {1, 65535}, {1, 65535}, {1, 65535}}});
        };
        for (const auto name : inputs) add(name, api::TensorAccess::read);
        for (const auto name : outputs) add(name, api::TensorAccess::write);
        result.descriptors.push_back(std::move(descriptor));
    }
    auto entropy = detail::sha256_file(directory / entropy_file, "codec.fx");
    if (!entropy) return entropy.error();
    identities.push_back(NormativeStageIdentity{"fx_entropy", *detail::sha256_bytes(entropy.value())});
    auto identity = NumericsIdentityIO::make(profile, identities);
    if (!identity) return identity.error();
    result.identity = std::move(identity.value());
    return result;
}

namespace {

api::TensorContract tensor(std::string name, api::TensorDataType type, std::int64_t channels, api::TensorAccess access,
                           std::int64_t most) {
    return {std::move(name), type, access, {{1, 1}, {channels, channels}, {1, most}, {1, most}}};
}
constexpr std::int64_t largest_side = 65535;

}  // namespace

api::TensorContract reads(std::string name, api::TensorDataType type, std::int64_t channels) {
    return tensor(std::move(name), type, channels, api::TensorAccess::read, largest_side);
}
api::TensorContract writes(std::string name, api::TensorDataType type, std::int64_t channels) {
    return tensor(std::move(name), type, channels, api::TensorAccess::write, largest_side);
}
api::TensorContract factors(std::string name, std::int64_t channels) {
    return tensor(std::move(name), api::TensorDataType::float16, channels, api::TensorAccess::read, 1);
}

Result<void> load(api::IProviderSession& session, const RuntimeConfiguration& configuration, std::string_view codec_id,
                  std::span<const Fp16Stage> wanted, Stages& stages) {
    for (const auto& [component, tensors, options] : wanted) {
        api::ExecutableStageDescriptor descriptor;
        descriptor.stage_id = component + ".plan";
        descriptor.artifact.codec_id = std::string(codec_id);
        descriptor.artifact.model_set_id = configuration.artifacts.model_id;
        descriptor.artifact.component_id = component;
        descriptor.artifact.provider_id = configuration.provider.id;
        descriptor.artifact.precision = "fp16";
        descriptor.artifact.path = configuration.artifacts.intra_engine_path.string();
        descriptor.tensors = tensors;
        descriptor.provider_options = options;
        auto loaded = session.load_stage(std::move(descriptor));
        if (!loaded) return loaded.error();
        stages[component] = std::move(loaded.value());
    }
    return {};
}

Result<void> load_encoder(api::IProviderSession& session, const RuntimeConfiguration& configuration, std::string_view codec_id,
                          std::span<const Fp16Stage> wanted, Stages& stages) {
    auto loaded = load(session, configuration, codec_id, wanted, stages);
    if (loaded || loaded.error().code() != ErrorCode::missing_artifact) return loaded;
    return Error(ErrorCode::not_implemented,
                 "the provider " + configuration.provider.id + " can decode these streams but not encode them: " +
                     std::string(loaded.error().message()),
                 "codec.fx");
}

Result<void> Queue::finish_first() {
    auto finished = running_.front()->wait();
    running_.pop_front();
    if (!finished) {
        for (const auto& later : running_) static_cast<void>(later->wait());
        running_.clear();
    }
    return finished;
}

Result<void> Queue::wait(const api::Completion& last) {
    while (std::find(running_.begin(), running_.end(), last) != running_.end()) {
        if (auto finished = finish_first(); !finished) return finished;
    }
    return {};
}

Result<void> Queue::finish() { return running_.empty() ? Result<void>{} : wait(running_.back()); }

Result<api::Completion> Queue::submit(api::IProviderSession& session, const api::ExecutableStage& stage,
                                      const std::vector<Bind>& in, const std::vector<Bind>& out) {
    while (!running_.empty() && running_.front()->ready()) {
        if (auto finished = finish_first(); !finished) return finished.error();
    }
    std::vector<api::TensorView> views;
    for (const auto* list : {&in, &out}) {
        for (const auto& b : *list) {
            views.push_back({b.name, b.buffer->type, {b.buffer->shape.begin(), b.buffer->shape.end()},
                             list == &in ? api::TensorAccess::read : api::TensorAccess::write,
                             {b.buffer->handle, 0, b.buffer->bytes()}});
        }
    }
    std::vector<api::ExecutionDependency> dependencies;
    if (!running_.empty()) dependencies.push_back({running_.back()});
    auto completion = session.submit(stage, views, dependencies);
    if (completion) running_.push_back(completion.value());
    return completion;
}

Result<void> run(api::IProviderSession& session, const api::ExecutableStage& stage, const std::vector<Bind>& in,
                 const std::vector<Bind>& out) {
    Queue queue;
    auto completion = queue.submit(session, stage, in, out);
    if (!completion) return completion.error();
    return queue.wait(completion.value());
}

}  // namespace nvcr::codec::fx
