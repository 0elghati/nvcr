// The queue behind a codec's exact stages: order, buffers that stay alive until their stage is done, and failures.

#include "codec/fx_stages.hpp"

#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace api = nvcr::provider::experimental;
using nvcr::Error;
using nvcr::ErrorCode;
using nvcr::Result;

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

class HostBuffer final : public api::IProviderBuffer {
public:
    explicit HostBuffer(std::size_t bytes) : bytes_(bytes) {}
    std::size_t size_bytes() const noexcept override { return bytes_.size(); }
    api::MemoryDomain domain() const noexcept override { return api::MemoryDomain::host; }
    std::string_view owner_id() const noexcept override { return "test"; }
    std::span<std::byte> host_bytes() noexcept override { return bytes_; }

private:
    std::vector<std::byte> bytes_;
};

// Work that ends when somebody says so or waits for it.
class Work final : public api::ICompletion {
public:
    Work(std::vector<api::BufferHandle> buffers, bool good) : buffers_(std::move(buffers)), good_(good) {}
    std::string_view owner_id() const noexcept override { return "test"; }
    bool ready() const noexcept override { return done; }
    Result<void> wait() override {
        done = true;
        if (good_) return {};
        return Error(ErrorCode::malformed_bitstream, "out of range", "test");
    }
    bool done{false};

private:
    std::vector<api::BufferHandle> buffers_;
    bool good_;
};

class Session final : public api::IProviderSession {
public:
    std::string_view owner_id() const noexcept override { return "test"; }
    Result<api::BufferHandle> allocate(std::size_t bytes, api::MemoryDomain) override {
        return api::BufferHandle(std::make_shared<HostBuffer>(bytes));
    }
    Result<api::ExecutableStage> load_stage(api::ExecutableStageDescriptor) override { return api::ExecutableStage{}; }
    Result<api::Completion> submit(const api::ExecutableStage&, std::span<const api::TensorView> tensors,
                                   std::span<const api::ExecutionDependency> dependencies) override {
        std::vector<api::BufferHandle> buffers;
        for (const auto& tensor : tensors) buffers.push_back(tensor.storage.buffer);
        ordered = ordered && (work.empty() || work.back()->done || (dependencies.size() == 1U && dependencies[0].completion == work.back()));
        work.push_back(std::make_shared<Work>(std::move(buffers), !fails));
        return api::Completion(work.back());
    }
    Result<void> reset() override { return {}; }

    std::vector<std::shared_ptr<Work>> work;
    bool ordered{true};
    bool fails{false};
};

}  // namespace

int main() {
    using namespace nvcr::codec::fx;
    Session session;
    Queue queue;
    BufferPool pool;
    const auto submit = [&](const Buffer& buffer) { return queue.submit(session, {}, {}, {{"y", &buffer}}); };
    const auto take = [&] { return pool.take(session, {1, 1, 2, 2}, true).value(); };

    auto first = take();
    const auto* storage = first.handle.get();
    auto a = submit(first);
    first = {};
    expect(take().handle.get() != storage, "a buffer is not reused while its stage runs");
    auto b = submit(take());
    expect(a && b && session.ordered, "each stage follows the one before");
    expect(static_cast<bool>(queue.wait(a.value())) && session.work[0]->done && !session.work[1]->done,
           "waiting for a stage does not wait for later ones");
    a = b;
    session.work[0].reset();
    expect(take().handle.get() == storage, "a buffer comes back when its stage is done");

    // The second of these fails. Whoever waits for the third hears of it, once.
    auto c = submit(take());
    session.fails = true;
    auto d = submit(take());
    session.fails = false;
    auto e = submit(take());
    auto f = submit(take());
    expect(c && d && e && f, "stages are accepted while others run");
    expect(!queue.wait(e.value()), "the failure of an earlier stage shows");
    expect(session.work.back()->done, "and nothing submitted before it was noticed is still running");
    expect(static_cast<bool>(submit(take())), "the next picture starts afresh");

    // A stage that failed without anybody waiting for it shows at the next submission.
    session.fails = true;
    auto g = submit(take());
    session.fails = false;
    for (auto& work : session.work) {
        if (work) work->done = true;
    }
    expect(g && !submit(take()), "a submission reports a stage that has failed");
    expect(static_cast<bool>(submit(take())), "and the one after it does not");
    if (failures == 0) std::cout << "exact stage queue tests passed\n";
    return failures == 0 ? 0 : 1;
}
