#include "canary_protocol.hpp"
#include "runtime.hpp"

#include <cuda_runtime_api.h>
#include <strata/prefill/own_only_switches.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace {
using infer::Runtime;
namespace wire = infer::canary;

struct Options {
    Runtime::CanaryPaths paths;
    bool guarded = false;
};

Options parse(int argc, char** argv) {
    Options options;
    auto& paths = options.paths;
    const auto usage = "expected --pack PATH --native PATH --ple-gguf PATH [--guarded]";
    if (argc != 7 && argc != 8) throw std::runtime_error(usage);
    for (int i = 1; i < argc;) {
        const std::string_view key(argv[i++]);
        if (key == "--guarded" && !options.guarded) {
            options.guarded = true;
            continue;
        }
        auto* path = key == "--pack" ? &paths.pack : key == "--native" ? &paths.native :
                     key == "--ple-gguf" ? &paths.ple_gguf : nullptr;
        if (!path || !path->empty() || i == argc || argv[i][0] == '\0')
            throw std::runtime_error(usage);
        *path = argv[i++];
    }
    if (paths.pack.empty() || paths.native.empty() || paths.ple_gguf.empty()) throw std::runtime_error(usage);
    if (!std::filesystem::is_directory(paths.pack)) throw std::runtime_error("pack must be an existing directory");
    if (!std::filesystem::is_regular_file(paths.native) || !std::filesystem::is_regular_file(paths.ple_gguf))
        throw std::runtime_error("native and ple-gguf must be existing files");
    return options;
}

void pin_environment() {
    // The SDK may inject its own compiled defaults before main, but these
    // names are recorded only when they were absent from the incoming env.
    const auto& injected = strata::prefill::own_only_recorded();
    for (char** entry = environ; *entry; ++entry) {
        const std::string_view value(*entry);
        const auto eq = value.find('=');
        const auto name = value.substr(0, eq);
        if ((name.starts_with("STRATA_") &&
             (eq == std::string_view::npos || value.substr(eq) != "=1" ||
              std::find(injected.begin(), injected.end(), name) == injected.end())) ||
            name.starts_with("QWEN4_") || name == "VOLTA_FOREVER" || name == "CUDA_LAUNCH_BLOCKING")
            throw std::runtime_error("canary disallows inherited experimental environment settings");
    }
    if (::setenv("STRATA_VHEAD_BITPLANE", "0", 1) != 0 || ::setenv("STRATA_PREFILL_CPU_SHARE", "0", 1) != 0)
        throw std::runtime_error("cannot pin canary verifier settings");
}

struct Fd {
    const int value;
    explicit Fd(int fd) : value(fd) {}
    ~Fd() { if (value >= 0) ::close(value); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
};

void require_pipe(int fd, int direction) {
    struct stat status{};
    const auto flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != direction || ::fstat(fd, &status) != 0 || !S_ISFIFO(status.st_mode))
        throw std::runtime_error("canary stdin and stdout must be pipes");
}

void cuda_check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("CUDA startup: ") + cudaGetErrorString(result));
}

int run(int argc, char** argv) {
    auto options = parse(argc, argv);
    require_pipe(STDIN_FILENO, O_RDONLY);
    require_pipe(STDOUT_FILENO, O_WRONLY);
    pin_environment();
    wire::Signals signals;

    // Only the protocol owns the original stdout; SDK/library messages must
    // not be mistaken for frames.
    const Fd output(::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3));
    {
        const Fd sink(::open("/dev/null", O_WRONLY | O_CLOEXEC));
        if (output.value < 0 || sink.value < 0 || ::dup2(sink.value, STDOUT_FILENO) < 0)
            throw std::runtime_error("cannot isolate canary stdout");
    }
    wire::Input input(STDIN_FILENO, options.guarded);
    if (options.guarded) {
        input.grant(output.value, 'R');
        cuda_check(cudaSetDevice(0));
        cuda_check(cudaFree(nullptr));
        input.grant(output.value, 'G');
    }
    Runtime runtime(std::move(options.paths));
    wire::write_line(output.value, "{\"ready\":true,\"context\":262144}\n");

    struct Channel {
        int fd;
        const wire::Signals& signals;
    } channel{output.value, signals};
    const Runtime::TokenStream stream{
        &channel,
        [](void* p) { return static_cast<Channel*>(p)->signals.cancelled(); },
        [](void* p, std::int32_t id) { wire::write_token(static_cast<Channel*>(p)->fd, id); },
    };
    wire::Request request;
    for (;;) {
        switch (input.next(request)) {
        case wire::Frame::eof:
            if (options.guarded) throw std::runtime_error("canary guard drain missing");
            return 0;
        case wire::Frame::drain:
            input.grant(output.value, 'D');
            return 0;
        case wire::Frame::request:
            break;
        }
        // Do not drain SIGUSR1 at frame acceptance: the sender may cancel
        // immediately after writing the line, before we even read its first byte.
        auto result = runtime.generate_canary(request.ids, request.max_tokens, stream);
        if (signals.cancelled()) {
            result.finish_reason = "cancelled";
            result.stop_id = -1;
        }
        // A sender signals at most once per fully sent, in-flight frame. If it
        // races this terminal and sees stop/length, it must retire the worker;
        // a cancelled terminal acknowledges the signal and the completed reset.
        wire::write_finish(output.value, result);
    }
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::fprintf(stderr, "infer-canary: %s\n", e.what()); return 1; }
}
