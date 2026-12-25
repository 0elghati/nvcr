#include "live.hpp"

#include "sequence_file.hpp"

#include <nvcr/bitstream/access_unit.hpp>
#include <nvcr/live.hpp>
#include <nvcr/nvcr.hpp>

#include <iostream>

#if defined(__unix__)

#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace nvcr::cli {
namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Options final {
    std::string input, output, record;
    std::string host, port;
    OpenOptions open;
    std::uint32_t kept_states{16};
    double fps{30};
    std::size_t frames{0};
    live::SenderOptions sender;
    live::ReceiverOptions receiver;
    bool verbose{false};
};

void usage(std::ostream& out) {
    out << "NVCR live stream over UDP, with exact numerics (nvcr.fx.v1)\n\n"
        << "Usage:\n"
        << "  nvcr send -i INPUT.yuv -s WIDTHxHEIGHT --to HOST:PORT [-r FPS] [--record FILE.nvcr]\n"
        << "            [--bitrate N] [--max-bitrate N] [--kept-states N] [--frames N]\n"
        << "  nvcr receive --listen [HOST:]PORT -o OUTPUT.yuv [--patience MS]\n"
        << "  Both: [--codec ID] [--provider ID] [--engine-dir DIR] [-v]\n\n"
        << "Video is planar 8-bit YUV 4:2:0; - stands for standard input or output. There is\n"
        << "no encryption: use a VPN or another protected channel.\n\n"
        << "  -i, --input FILE       Pictures to send. A file plays at its frame rate\n"
        << "  -r, --fps FPS          Frame rate of a file (default: 30)\n"
        << "      --bitrate N        Bits per second to begin with, e.g. 800k (default: 1M);\n"
        << "                         then the rate follows the link\n"
        << "      --max-bitrate N    Its limit (default: 8M)\n"
        << "      --kept-states N    How many packets back the encoder can go to repair the\n"
        << "                         picture without a keyframe, up to 64 (default: 16)\n"
        << "      --record FILE      Also write all that is sent to a file\n"
        << "      --patience MS      Longest wait for a lost packet (default: 250); more than\n"
        << "                         the round trip\n"
        << "  -v, --verbose          Print the state of the link every second\n";
}

int fail(const std::string& message) {
    std::cerr << "nvcr: " << message << '\n';
    return 1;
}

template <class T>
bool number(std::string_view text, T& value) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

bool bit_rate(std::string_view text, std::uint64_t& value) {
    const double unit = text.ends_with('k') ? 1e3 : text.ends_with('M') ? 1e6 : 1;
    if (unit > 1) text.remove_suffix(1);
    double count = 0;
    if (!number(text, count) || !(count * unit >= 1000 && count * unit < 1e10)) return false;
    value = static_cast<std::uint64_t>(count * unit);
    return true;
}

bool address(std::string_view text, bool needs_host, Options& options) {
    const auto colon = text.rfind(':');
    options.port = text.substr(colon == std::string_view::npos ? 0 : colon + 1);
    options.host = colon == std::string_view::npos ? "" : text.substr(0, colon);
    if (options.host.starts_with('[') && options.host.ends_with(']')) {
        options.host = options.host.substr(1, options.host.size() - 2);
    }
    std::uint16_t port = 0;
    return number(std::string_view(options.port), port) && port != 0 && (!needs_host || !options.host.empty());
}

bool parse(int argc, char* argv[], bool sends, Options& options) {
    for (int index = 2; index < argc; ++index) {
        const std::string_view name = argv[index];
        if (name == "-v" || name == "--verbose") {
            options.verbose = true;
            continue;
        }
        if (index + 1 >= argc) return false;
        const std::string_view value = argv[++index];
        bool good = !value.empty();
        if (name == "--codec") options.open.codec_id = value;
        else if (name == "--provider") options.open.provider_id = value;
        else if (name == "--engine-dir") options.open.engine_dir = value;
        else if (sends && (name == "-i" || name == "--input")) options.input = value;
        else if (sends && (name == "-s" || name == "--size")) {
            const auto x = value.find('x');
            good = x != std::string_view::npos && number(value.substr(0, x), options.open.width) &&
                number(value.substr(x + 1), options.open.height);
        } else if (sends && name == "--to") good = address(value, true, options);
        else if (sends && (name == "-r" || name == "--fps"))
            good = number(value, options.fps) && options.fps > 0.1 && options.fps <= 1000;
        else if (sends && name == "--bitrate") good = bit_rate(value, options.sender.bits_per_second);
        else if (sends && name == "--max-bitrate") good = bit_rate(value, options.sender.most_bits_per_second);
        else if (sends && name == "--kept-states") good = number(value, options.kept_states);
        else if (sends && name == "--record") options.record = value;
        else if (sends && name == "--frames") good = number(value, options.frames);
        else if (!sends && name == "--listen") good = address(value, false, options);
        else if (!sends && (name == "-o" || name == "--output")) options.output = value;
        else if (!sends && name == "--patience") {
            std::uint32_t milliseconds = 0;
            good = number(value, milliseconds);
            options.receiver.patience = std::chrono::milliseconds(milliseconds);
        } else good = false;
        if (!good) {
            std::cerr << "nvcr: " << name << " does not take " << value << '\n';
            return false;
        }
    }
    return !options.port.empty() && (sends ? !options.input.empty() && options.open.width > 0 : !options.output.empty());
}

// A UDP socket, connected to the receiver or bound to a port of this machine.
class Socket final {
public:
    Socket() = default;
    ~Socket() {
        if (handle_ >= 0) ::close(handle_);
    }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;

    [[nodiscard]] std::string open(const Options& options, bool sends) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_DGRAM;
        hints.ai_flags = sends ? 0 : AI_PASSIVE;
        addrinfo* found = nullptr;
        const auto* host = options.host.empty() ? nullptr : options.host.c_str();
        if (const auto error = ::getaddrinfo(host, options.port.c_str(), &hints, &found); error != 0) {
            return "cannot use " + options.host + ":" + options.port + ": " + ::gai_strerror(error);
        }
        std::string problem = "no address";
        for (auto* each = found; each != nullptr && handle_ < 0; each = each->ai_next) {
            const int made = ::socket(each->ai_family, each->ai_socktype | SOCK_NONBLOCK, each->ai_protocol);
            if (made < 0) continue;
            const int buffer = 4 << 20;  // a keyframe that arrives while nobody reads
            static_cast<void>(::setsockopt(made, SOL_SOCKET, sends ? SO_SNDBUF : SO_RCVBUF, &buffer, sizeof buffer));
            const auto use = sends ? ::connect : ::bind;
            if (use(made, each->ai_addr, each->ai_addrlen) == 0) {
                handle_ = made;
            } else {
                problem = std::strerror(errno);
                ::close(made);
            }
        }
        ::freeaddrinfo(found);
        return handle_ < 0 ? "cannot use " + options.host + ":" + options.port + ": " + problem : std::string{};
    }

    // Waits for a datagram, for at most this long or until `wake` can be read. The peer is who sent the last one.
    [[nodiscard]] std::optional<std::vector<std::byte>> receive(Clock::duration wait, int wake = -1) {
        std::array<pollfd, 2> waiting{pollfd{handle_, POLLIN, 0}, pollfd{wake, POLLIN, 0}};
        const auto bounded = std::clamp<Clock::duration>(wait, 0ms, 1s);
        const auto milliseconds = std::chrono::ceil<std::chrono::milliseconds>(bounded).count();
        if (::poll(waiting.data(), wake < 0 ? 1 : 2, static_cast<int>(milliseconds)) <= 0) return std::nullopt;
        if ((waiting[1].revents & POLLIN) != 0) {
            std::array<char, 64> ignored{};
            static_cast<void>(!::read(wake, ignored.data(), ignored.size()));
        }
        std::vector<std::byte> datagram(65536);
        socklen_t length = sizeof peer_;
        const auto size =
            ::recvfrom(handle_, datagram.data(), datagram.size(), 0, reinterpret_cast<sockaddr*>(&peer_), &length);
        if (size < 0) return std::nullopt;  // nothing there, or an earlier datagram found nobody
        peer_length_ = length;
        datagram.resize(static_cast<std::size_t>(size));
        return datagram;
    }
    // What the system cannot take is lost like on the way.
    void send(const std::vector<std::byte>& datagram) const {
        static_cast<void>(::send(handle_, datagram.data(), datagram.size(), 0));
    }
    void reply(const std::vector<std::byte>& datagram) const {
        if (peer_length_ == 0) return;
        static_cast<void>(::sendto(handle_, datagram.data(), datagram.size(), 0,
                                   reinterpret_cast<const sockaddr*>(&peer_), peer_length_));
    }

private:
    int handle_{-1};
    sockaddr_storage peer_{};
    socklen_t peer_length_{0};
};

struct Opened final {
    Runtime runtime;
    std::string model_id;  // of its streams
};

// For the size in `options`, or without one only if the model serves every size.
Result<Opened> open_runtime(const OpenOptions& options, std::uint32_t kept_states, bool verbose) {
    auto configuration = configuration_for(options);
    if (!configuration) return configuration.error();
    if (options.width == 0 && configuration.value().provider.id != "cuda") {
        return Error(ErrorCode::missing_artifact, "this model needs the picture size", "live");
    }
    auto& codec = configuration.value().codec;
    codec.numerics_profile = numerics::fx_v1;
    codec.kept_states = kept_states;
    codec.gop_size = 1U << 30U;  // keyframes only when a receiver needs one
    configuration.value().runtime.log_level = verbose ? LogLevel::info : LogLevel::warning;
    auto model_id = configuration.value().stream.bitstream_model_id;
    auto runtime = Runtime::create(std::move(configuration.value()));
    if (!runtime) return runtime.error();
    return Opened{std::move(runtime.value()), std::move(model_id)};
}

int send(const Options& options) {
    std::ifstream file;
    const bool piped = options.input == "-";
    if (!piped) file.open(options.input, std::ios::binary);
    std::istream& input = piped ? std::cin : file;
    if (!input) return fail("cannot open " + options.input);
    std::ofstream record;
    if (!options.record.empty()) record.open(options.record, std::ios::binary | std::ios::trunc);
    SequenceWriter writer(record);
    if (!options.record.empty() && (!record || !writer.write_header())) return fail("cannot write " + options.record);
    auto opened = open_runtime(options.open, options.kept_states, options.verbose);
    if (!opened) return fail(opened.error().describe());
    auto& encoder = opened.value().runtime;
    Socket socket;
    if (const auto problem = socket.open(options, true); !problem.empty()) return fail(problem);
    std::array<int, 2> wake{};
    if (::pipe(wake.data()) != 0) return fail(std::strerror(errno));

    live::Sender sender(options.sender);
    std::atomic<bool> done{false};
    std::thread network([&] {
        auto printed = Clock::now();
        while (!done) {
            while (const auto datagram = sender.next(Clock::now())) socket.send(*datagram);
            const auto due = sender.due();
            if (const auto datagram = socket.receive(due ? *due - Clock::now() : Clock::duration(100ms), wake[0])) {
                sender.receive(*datagram, Clock::now());
            }
            if (options.verbose && Clock::now() - printed >= 1s) {
                printed = Clock::now();
                const auto now = sender.statistics();
                std::cerr << now.bits_per_second / 1000 << " kbit/s, round trip " << now.round_trip.count() / 1000 << " ms, "
                          << now.packets_lost << " of " << now.packets << " packets lost, " << now.repairs << " repairs, "
                          << now.keyframes << " keyframes\n";
            }
        }
    });
    const auto finish = [&](int code) {
        done = true;
        static_cast<void>(!::write(wake[1], "", 1));
        network.join();
        ::close(wake[0]);
        ::close(wake[1]);
        return code;
    };

    const auto send_units = [&] {
        while (auto unit = encoder.receive_access_unit()) {
            sender.send(unit.value());
            static_cast<void>(!::write(wake[1], "", 1));
            if (record.is_open() && !writer.write(unit.value())) return false;
        }
        return true;
    };

    const auto start = Clock::now();
    auto picture = Frame::create(options.open.width, options.open.height, PixelFormat::yuv420p8);
    if (!picture) return finish(fail(picture.error().describe()));
    std::vector<char> bytes(picture.value().size_bytes());
    std::size_t left_out = 0, index = 0;
    for (; options.frames == 0 || index < options.frames; ++index) {
        if (!input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) break;
        if (!piped) {
            std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                      std::chrono::duration<double>(static_cast<double>(index) / options.fps)));
        }
        auto room = sender.steer(encoder);
        if (!room) return finish(fail(room.error().describe()));
        if (!room.value()) {
            ++left_out;
            continue;
        }
        auto frame = Frame::copy_from(options.open.width, options.open.height, PixelFormat::yuv420p8,
                                      std::as_bytes(std::span(bytes)),
                                      std::chrono::duration_cast<Timestamp>(Clock::now() - start));
        if (!frame) return finish(fail(frame.error().describe()));
        if (auto sent = encoder.send_frame(frame.value()); !sent) return finish(fail(sent.error().describe()));
        if (!send_units()) return finish(fail("cannot write " + options.record));
    }
    if (auto flushed = encoder.flush_encoder(); !flushed) return finish(fail(flushed.error().describe()));
    if (!send_units()) return finish(fail("cannot write " + options.record));
    // The rest of the last unit goes out at the rate of the link, and then the receiver can still ask for what it misses.
    for (const auto limit = Clock::now() + 10s; sender.due() && Clock::now() < limit;) std::this_thread::sleep_for(10ms);
    std::this_thread::sleep_for(1s);
    for (int time = 0; time < 3; ++time, std::this_thread::sleep_for(20ms)) socket.send(sender.goodbye());
    const auto count = sender.statistics();
    std::cerr << "Sent " << index - left_out << " of " << index << " pictures in " << count.packets << " packets, " << count.packets_lost
              << " lost; " << count.repairs << " repairs, " << count.keyframes << " keyframes\n";
    return finish(0);
}

int receive(const Options& options) {
    std::ofstream file;
    const bool piped = options.output == "-";
    if (!piped) file.open(options.output, std::ios::binary | std::ios::trunc);
    std::ostream& output = piped ? std::cout : file;
    if (!output) return fail("cannot write " + options.output);
    Socket socket;
    if (const auto problem = socket.open(options, false); !problem.empty()) return fail(problem);
    // Loading a model takes longer than a viewer should wait. One that serves every picture size can be loaded now;
    // otherwise the first keyframe says what is needed.
    std::optional<Opened> decoder;
    if (auto opened = open_runtime(options.open, 0, options.verbose)) decoder.emplace(std::move(opened.value()));
    live::Receiver receiver(options.receiver);
    std::mutex mutex;
    std::condition_variable arrived;
    std::uint64_t arrivals = 0;
    std::atomic<bool> done{false};
    std::thread network([&] {
        while (!done) {
            const auto due = receiver.due();
            if (const auto datagram = socket.receive(due ? *due - Clock::now() : Clock::duration(100ms))) {
                receiver.receive(*datagram, Clock::now());
                {
                    const std::scoped_lock lock(mutex);
                    ++arrivals;
                }
                arrived.notify_one();
            }
            while (const auto datagram = receiver.next(Clock::now())) socket.reply(*datagram);
        }
    });

    std::size_t pictures = 0;
    std::string problem;
    std::uint64_t seen = 0;
    while (problem.empty()) {
        if (const auto unit = receiver.unit(Clock::now())) {
            const auto needs = unit->frame_type() == FrameType::intra
                ? AccessUnitIO::deserialize(unit->data()) : Result<AccessUnit>(Error(ErrorCode::try_again, "not a keyframe"));
            if (needs && (!decoder || decoder->model_id != needs.value().model_id)) {
                auto opening = options.open;
                opening.codec_id = needs.value().model_id;
                opening.width = needs.value().width;
                opening.height = needs.value().height;
                auto opened = open_runtime(opening, 0, options.verbose);
                if (!opened) {
                    problem = opened.error().describe();
                    break;
                }
                decoder.emplace(std::move(opened.value()));
            }
            if (!decoder) {
                receiver.decoded(false, Clock::now());
                continue;
            }
            const auto taken = decoder->runtime.send_access_unit(*unit);
            receiver.decoded(taken.has_value(), Clock::now());
            if (!taken) {
                // Damage repairs itself. A stream for another decoder does not.
                const auto code = taken.error().code();
                if (code != ErrorCode::malformed_bitstream && code != ErrorCode::missing_reference) problem = taken.error().describe();
                else if (options.verbose) std::cerr << "nvcr: " << taken.error().describe() << '\n';
            }
            while (auto frame = decoder->runtime.receive_frame()) {
                const auto data = frame.value().data();
                output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
                if (piped) output.flush();
                ++pictures;
            }
            if (!output) problem = "cannot write " + options.output;
            continue;
        }
        if (receiver.ended()) break;
        std::unique_lock lock(mutex);
        arrived.wait_for(lock, 20ms, [&] { return arrivals != seen; });
        seen = arrivals;
    }
    done = true;
    network.join();
    const auto count = receiver.statistics();
    std::cerr << "Received " << pictures << " pictures in " << count.packets << " packets, with " << count.interruptions << " interruptions\n";
    return problem.empty() ? 0 : fail(problem);
}

}  // namespace

int live(int argc, char* argv[]) {
    const bool sends = std::string_view(argv[1]) == "send";
    if (argc == 3 && (std::string_view(argv[2]) == "-h" || std::string_view(argv[2]) == "--help")) return usage(std::cout), 0;
    Options options;
    if (!parse(argc, argv, sends, options)) return usage(std::cerr), 2;
    std::signal(SIGPIPE, SIG_IGN);
    std::ios::sync_with_stdio(false);
    register_builtin_components();
    return sends ? send(options) : receive(options);
}

}  // namespace nvcr::cli

#else

int nvcr::cli::live(int, char*[]) {
    std::cerr << "nvcr: live streams need a POSIX system\n";
    return 2;
}

#endif
