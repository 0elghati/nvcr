#pragma once

#include "fx_executor.hpp"

#include "nvcr/configuration/configuration.hpp"
#include "nvcr/provider/experimental/session.hpp"

#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace nvcr::vulkan {

namespace session_api = provider::experimental;

// Runs programs in the order of their submissions. The quick shaders report when a result may be wrong. Then the session
// computes it again with others, and all that was submitted after it, before anybody sees a number.
class Session final : public session_api::IProviderSession, public std::enable_shared_from_this<Session> {
public:
    [[nodiscard]] static Result<std::shared_ptr<Session>> create(std::int32_t device_id);
    // Lets the session also find programs of stages that are not normative.
    void open_bundle(std::filesystem::path root, std::map<std::string, std::string> files);
    ~Session() override;

    [[nodiscard]] std::string_view owner_id() const noexcept override { return owner_id_; }
    [[nodiscard]] Result<session_api::BufferHandle> allocate(std::size_t size_bytes, session_api::MemoryDomain domain) override;
    [[nodiscard]] Result<session_api::ExecutableStage> load_stage(session_api::ExecutableStageDescriptor descriptor) override;
    [[nodiscard]] Result<std::vector<session_api::ExecutableStage>> load_stages(
        std::vector<session_api::ExecutableStageDescriptor> descriptors) override;
    [[nodiscard]] bool supports_numerics_profile(std::string_view profile) const noexcept override;
    [[nodiscard]] bool splits_stages() const noexcept override { return true; }
    [[nodiscard]] Result<session_api::Completion> submit(
        const session_api::ExecutableStage& stage, std::span<const session_api::TensorView> tensors,
        std::span<const session_api::ExecutionDependency> dependencies) override;
    [[nodiscard]] Result<void> reset() override;

    // For tests: adds these bits to the report of the next run that is looked at, and says how often runs were repeated.
    void pretend(std::uint32_t report) { pretended_ = report; }
    [[nodiscard]] int repeated() const noexcept { return repeated_; }
    [[nodiscard]] const Device& device() const noexcept { return *device_; }

private:
    friend class Completion;
    struct Submission;
    Session() = default;
    [[nodiscard]] Result<void> start(Submission& submission);
    [[nodiscard]] Result<void> settle(const Submission* last);  // up to this one, or all
    [[nodiscard]] Result<std::shared_ptr<Buffer>> storage(std::size_t bytes);

    std::string owner_id_;
    std::shared_ptr<Device> device_;
    std::unique_ptr<FxExecutor> executor_;
    std::filesystem::path bundle_root_;
    std::map<std::string, std::string> bundle_files_;
    std::mutex mutex_;
    bool quick_{false};
    int failed_checks_{0};
    int repeated_{0};
    std::uint32_t pretended_{0};
    std::deque<std::shared_ptr<Submission>> running_;
    std::vector<std::unique_ptr<Run>> runs_;           // that can be used again
    std::vector<std::shared_ptr<Buffer>> storages_;    // for tensors in the device's memory
};

}  // namespace nvcr::vulkan
