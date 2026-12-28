#include "session.hpp"

#include "../../deterministic/parallel.hpp"
#include "../program_bundle.hpp"
#include "nvcr/numerics/profiles.hpp"
#include "provider.hpp"
#include "nvcr/runtime/registry.hpp"
#include "self_test.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <optional>

namespace nvcr::vulkan {
namespace {

constexpr std::string_view subsystem = "vulkan";

void warn(const std::string& message) { std::clog << "[nvcr.vulkan] [warning] " << message << '\n'; }

// Host memory is a buffer of the size that was asked for. What a tensor takes in the device's own memory depends on its
// shape, so that is found when a stage writes one. Each time it can be another place: what is still running may need the
// old numbers.
class SessionBuffer final : public session_api::IProviderBuffer {
public:
    SessionBuffer(std::string_view owner, std::size_t size, session_api::MemoryDomain domain) : owner_id_(owner), size_(size), domain_(domain) {}

    [[nodiscard]] std::size_t size_bytes() const noexcept override { return size_; }
    [[nodiscard]] session_api::MemoryDomain domain() const noexcept override { return domain_; }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] std::span<std::byte> host_bytes() noexcept override {
        return host() ? std::span<std::byte>(held.memory->data(), size_) : std::span<std::byte>{};
    }
    [[nodiscard]] bool host() const noexcept { return domain_ != session_api::MemoryDomain::provider_device; }

    FxTensor held;  // of host memory only `memory`

private:
    std::string owner_id_;
    std::size_t size_;
    session_api::MemoryDomain domain_;
};

class Stage final : public session_api::IExecutableStage {
public:
    Stage(session_api::ExecutableStageDescriptor descriptor, std::string_view owner, std::size_t number)
        : program(number), descriptor_(std::move(descriptor)), owner_id_(owner) {}
    [[nodiscard]] const session_api::ExecutableStageDescriptor& descriptor() const noexcept override { return descriptor_; }
    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    const std::size_t program;

private:
    session_api::ExecutableStageDescriptor descriptor_;
    std::string owner_id_;
};

}  // namespace

struct Session::Submission final {
    std::string stage;
    std::size_t program{0};
    std::vector<FxTensor> tensors;
    std::vector<session_api::BufferHandle> retained;
    std::unique_ptr<Run> run;
    bool settled{false};
    Result<void> result;
};

class Completion final : public session_api::ICompletion {
public:
    Completion(std::shared_ptr<Session> session, std::shared_ptr<Session::Submission> submission)
        : session_(std::move(session)), submission_(std::move(submission)) {}
    [[nodiscard]] std::string_view owner_id() const noexcept override { return session_->owner_id(); }
    [[nodiscard]] bool ready() const noexcept override {
        const std::scoped_lock lock(session_->mutex_);
        return submission_->settled || submission_->run->done();
    }
    [[nodiscard]] Result<void> wait() override {
        const std::scoped_lock lock(session_->mutex_);
        if (auto settled = session_->settle(submission_.get()); !settled) return settled;
        return submission_->result;
    }

private:
    std::shared_ptr<Session> session_;
    std::shared_ptr<Session::Submission> submission_;
};

Result<std::shared_ptr<Session>> Session::create(std::int32_t device_id) {
    auto device = Device::open(device_id);
    if (!device) return device.error();
    std::shared_ptr<Session> session(new Session);
    static std::atomic<std::uint64_t> next{1U};
    session->owner_id_ = "vulkan-session-" + std::to_string(next.fetch_add(1U, std::memory_order_relaxed));
    session->device_ = std::move(device.value());
    session->executor_ = std::make_unique<FxExecutor>(session->device_);
    if (auto passed = self_test(session->device_, *session->executor_, false); !passed) return passed.error();
    const char* wanted = std::getenv("NVCR_VULKAN_QUICK");  // 0: only the shaders that need no checks and repairs
    if (session->device_->quick() && (wanted == nullptr || std::string_view(wanted) != "0")) {
        if (auto passed = self_test(session->device_, *session->executor_, true); passed) session->quick_ = true;
        else warn(std::string(passed.error().message()) + "; decoding goes on with slower shaders");
    }
    return session;
}

void Session::open_bundle(std::filesystem::path root, std::map<std::string, std::string> files) {
    bundle_root_ = std::move(root);
    bundle_files_ = std::move(files);
}

Session::~Session() {
    for (const auto& submission : running_) static_cast<void>(submission->run->wait());
}

bool Session::supports_numerics_profile(std::string_view profile) const noexcept { return numerics::is_fx(profile); }

Result<session_api::BufferHandle> Session::allocate(std::size_t size_bytes, session_api::MemoryDomain domain) {
    if (size_bytes == 0U) return Error(ErrorCode::invalid_argument, "provider buffer size must be non-zero", std::string(subsystem));
    auto buffer = std::make_shared<SessionBuffer>(owner_id_, size_bytes, domain);
    if (buffer->host()) {
        auto memory = device_->allocate(size_bytes, true);
        if (!memory) return memory.error();
        buffer->held.memory = std::move(memory.value());
    }
    return std::static_pointer_cast<session_api::IProviderBuffer>(std::move(buffer));
}

Result<session_api::ExecutableStage> Session::load_stage(session_api::ExecutableStageDescriptor descriptor) {
    const auto& component = descriptor.artifact.component_id;
    if (!descriptor.numerics_profile.empty() && !supports_numerics_profile(descriptor.numerics_profile)) {
        return Error(ErrorCode::incompatible_precision,
                     descriptor.stage_id + " requires " + descriptor.numerics_profile + ", which the vulkan provider does not implement",
                     std::string(subsystem));
    }
    if (descriptor.numerics_profile.empty() && !bundle_files_.contains(component + ".fxprog.json")) {
        return Error(ErrorCode::missing_artifact,
                     "the vulkan provider has no " + component + ": there is no program for it in " + bundle_root_.string(), std::string(subsystem));
    }
    auto program = descriptor.numerics_profile.empty() ? fx::load_program(bundle_root_, component) : provider::exact_program(descriptor, subsystem);
    if (!program) return program.error();
    if (auto complete = provider::has_tensors(program.value(), descriptor, subsystem); !complete) return complete.error();
    auto loaded = executor_->load(std::move(program.value()));
    if (!loaded) return loaded.error();
    return session_api::ExecutableStage(std::make_shared<const Stage>(std::move(descriptor), owner_id_, loaded.value()));
}

Result<std::vector<session_api::ExecutableStage>> Session::load_stages(std::vector<session_api::ExecutableStageDescriptor> descriptors) {
    std::vector<session_api::ExecutableStage> stages(descriptors.size());
    std::vector<Result<void>> loaded(descriptors.size());
    deterministic::parallel_for(static_cast<std::int32_t>(descriptors.size()), [&](std::int32_t item) {
        const auto index = static_cast<std::size_t>(item);
        try {
            auto stage = load_stage(std::move(descriptors[index]));
            if (stage) stages[index] = std::move(stage.value());
            else loaded[index] = stage.error();
        } catch (const std::exception& exception) {  // must not leave its thread
            loaded[index] = Error(ErrorCode::resource_exhausted, std::string("cannot load an exact stage: ") + exception.what(), std::string(subsystem));
        }
    });
    for (const auto& stage : loaded) {
        if (!stage) return stage.error();
    }
    return stages;
}

Result<std::shared_ptr<Buffer>> Session::storage(std::size_t bytes) {
    const std::shared_ptr<Buffer>* best = nullptr;
    for (const auto& each : storages_) {
        if (each.use_count() == 1 && each->size() >= bytes && (best == nullptr || each->size() < (*best)->size())) best = &each;
    }
    if (best != nullptr && (*best)->size() <= 2U * bytes + 65536U) return *best;
    // Free ones that did not fit would only pile up when pictures change their size.
    std::erase_if(storages_, [](const auto& each) { return each.use_count() == 1; });
    auto made = device_->allocate(bytes, false);
    if (made) storages_.push_back(made.value());
    return made;
}

Result<void> Session::start(Submission& submission) {
    return executor_->start(submission.program, submission.tensors, quick_, *submission.run);
}

// Looks at the reports of the runs in their order.
Result<void> Session::settle(const Submission* last) {
    while (!running_.empty() && (last == nullptr || !last->settled)) {
        auto& first = *running_.front();
        auto report = Result<std::uint32_t>(0U);
        if (auto waited = first.run->wait(); !waited) report = waited.error();
        else report = first.run->report();
        if (!report) {  // the device is lost or hangs: nothing after this can be right
            for (const auto& each : running_) {
                each->settled = true;
                each->result = report.error();
            }
            running_.clear();
            return report.error();
        }
        const auto bits = report.value() | std::exchange(pretended_, 0U);
        if ((bits & (check_failed | list_full)) != 0U && quick_) {
            for (const auto& each : running_) {
                if (auto waited = each->run->wait(); !waited) return waited;
            }
            // Drivers can load a value too early now and then. One that keeps doing so costs less without the quick shaders.
            if ((bits & check_failed) != 0U && ++failed_checks_ == 3) {
                warn(device_->name() + " repeatedly failed a check of its results; from now on slower shaders are used");
            }
            const bool again = failed_checks_ < 3;
            ++repeated_;
            for (const auto& each : running_) {
                quick_ = again && each != running_.front();
                if (auto started = start(*each); !started) return started;
            }
            quick_ = again;
            continue;
        }
        if ((bits & out_of_range) != 0U) {
            first.result = Error(ErrorCode::malformed_bitstream, first.stage + ": a value left the range of exact numerics", std::string(subsystem));
        }
        for (const auto& tensor : first.tensors) {
            if (!tensor.output || !tensor.host) continue;
            if (auto seen = tensor.memory->invalidate(); !seen) return seen;
        }
        first.settled = true;
        first.retained.clear();
        first.tensors.clear();
        runs_.push_back(std::move(first.run));
        running_.pop_front();
    }
    return {};
}

Result<session_api::Completion> Session::submit(
    const session_api::ExecutableStage& stage, std::span<const session_api::TensorView> tensors,
    std::span<const session_api::ExecutionDependency> dependencies) {
    const std::scoped_lock lock(mutex_);
    const auto* mine = dynamic_cast<const Stage*>(stage.get());
    if (mine == nullptr || mine->owner_id() != owner_id_) {
        return Error(ErrorCode::invalid_argument, "the stage belongs to another provider session", std::string(subsystem));
    }
    for (const auto& dependency : dependencies) {  // stages run in the order of their submissions anyway
        if (!dependency.completion || dependency.completion->owner_id() != owner_id_) {
            return Error(ErrorCode::invalid_argument, "the dependency belongs to another provider session", std::string(subsystem));
        }
    }
    auto submission = std::make_shared<Submission>();
    submission->stage = mine->descriptor().stage_id;
    submission->program = mine->program;
    std::vector<std::pair<SessionBuffer*, FxTensor>> replaced;  // what device buffers hold afterwards
    for (const auto& tensor : tensors) {
        const auto invalid = [&](std::string_view problem) {
            return Error(ErrorCode::invalid_argument, submission->stage + ", " + std::string(tensor.name) + ": " + std::string(problem), std::string(subsystem));
        };
        const auto buffer = std::dynamic_pointer_cast<SessionBuffer>(tensor.storage.buffer);
        if (!buffer || buffer->owner_id() != owner_id_) return invalid("needs a buffer of this session");
        if (tensor.shape.size() != 4U || tensor.shape[0] != 1 ||
            !std::all_of(tensor.shape.begin(), tensor.shape.end(), [](std::int64_t size) { return size > 0 && size <= 65535; })) {
            return invalid("wrong shape");
        }
        FxTensor made;
        made.name = std::string(tensor.name);
        made.channels = static_cast<int>(tensor.shape[1]);
        made.height = static_cast<int>(tensor.shape[2]);
        made.width = static_cast<int>(tensor.shape[3]);
        made.output = tensor.access != session_api::TensorAccess::read;
        made.host = buffer->host();
        std::size_t bytes = 1;
        switch (tensor.data_type) {
        case session_api::TensorDataType::int32: bytes = 4; break;
        case session_api::TensorDataType::int8: made.type = HostType::int8; break;
        case session_api::TensorDataType::uint8: made.type = HostType::uint8; break;
        case session_api::TensorDataType::float16:  // which stages exchange that are not normative
            if (!mine->descriptor().numerics_profile.empty()) return invalid("wrong type");
            made.type = HostType::half;
            bytes = 2;
            break;
        default: return invalid("wrong type");
        }
        if (!made.host && made.type != HostType::int32) return invalid("bytes and halves need memory that the host sees");
        for (const auto size : tensor.shape) bytes *= static_cast<std::size_t>(size);
        made.offset = tensor.storage.offset_bytes;
        if (made.offset > buffer->size_bytes() || tensor.storage.size_bytes > buffer->size_bytes() - made.offset || tensor.storage.size_bytes < bytes) {
            return invalid("its buffer is too small");
        }
        if (bytes > static_cast<std::size_t>(INT32_MAX) || made.offset % 4U != 0U || (!made.host && made.offset != 0U)) {
            return invalid("it is too large or does not start where it can");
        }
        if (made.host) {
            made.memory = buffer->held.memory;
            if (!made.output) {
                if (auto flushed = made.memory->flush(); !flushed) return flushed.error();
            }
        } else if (made.output) {
            made.form = executor_->form(mine->program, tensor.name);
            auto memory = storage(held_bytes(made.form, made.channels, made.height, made.width));
            if (!memory) return memory.error();
            made.memory = std::move(memory.value());
            replaced.emplace_back(buffer.get(), made);
        } else {
            const auto& held = buffer->held;
            if (!held.memory) return invalid("nothing was written to its buffer yet");
            if (held.channels != made.channels || held.height != made.height || held.width != made.width) return invalid("its buffer holds a tensor of another shape");
            made.memory = held.memory;
            made.form = held.form;
        }
        submission->tensors.push_back(std::move(made));
        submission->retained.push_back(tensor.storage.buffer);
    }
    if (runs_.empty()) {
        auto run = Run::create(device_);
        if (!run) return run.error();
        runs_.push_back(std::move(run.value()));
    }
    submission->run = std::move(runs_.back());
    runs_.pop_back();
    if (auto started = start(*submission); !started) return started.error();
    for (auto& [buffer, tensor] : replaced) buffer->held = std::move(tensor);
    running_.push_back(submission);
    return std::static_pointer_cast<session_api::ICompletion>(std::make_shared<Completion>(shared_from_this(), std::move(submission)));
}

Result<void> Session::reset() {
    const std::scoped_lock lock(mutex_);
    return settle(nullptr);
}

// ---- the provider -------------------------------------------------------------------------------------------------------

namespace {

Result<std::shared_ptr<session_api::IProviderSession>> make_session(const RuntimeConfiguration& configuration) {
    try {
        const auto& profile = configuration.codec.numerics_profile;
        if (!numerics::is_fx(profile)) {
            return Error(ErrorCode::incompatible_precision, "the vulkan provider runs nvcr.fx.v1 and nvcr.fx.v2 only, not " + profile, std::string(subsystem));
        }
        const std::filesystem::path root = configuration.artifacts.intra_engine_path;
        auto files = provider::program_files(root, configuration.artifacts.model_id, profile, subsystem);
        if (!files) return files.error();
        // Stages for CUDA alone are of no use here, so they need not be there.
        std::erase_if(files.value(), [](const auto& file) { return file.first.ends_with(".fp16"); });
        if (auto verified = provider::verify_files(root, files.value(), subsystem); !verified) return verified.error();
        auto session = Session::create(configuration.provider.device_id);
        if (!session) return session.error();
        session.value()->open_bundle(root, std::move(files.value()));
        return std::static_pointer_cast<session_api::IProviderSession>(std::move(session.value()));
    } catch (const std::bad_alloc&) {
        return Error(ErrorCode::resource_exhausted, "cannot allocate the provider session", std::string(subsystem));
    }
}

}  // namespace

void register_provider() {
    runtime::Registry::instance().register_provider({
        provider::ProviderDescriptor{provider::ProviderKind::vulkan, std::string(subsystem),
                                     std::string(current_software_version_string), "NVCR's own Vulkan shaders"},
        provider::ProviderCapabilities{
            .supports_fp16 = false,
            .supports_int8 = true,
            .supports_dynamic_shapes = true,
            .supports_cuda_graphs = false,
            .target_device = "vulkan",
        },
        {},
        {},
        make_session,
    });
}

}  // namespace nvcr::vulkan
