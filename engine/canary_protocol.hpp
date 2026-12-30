#pragma once

#include "config.hpp"

#include <array>
#include <csignal>
#include <string_view>

namespace infer::canary {

static_assert(max_context == 262144 && vocabulary_size == 248320);
inline constexpr std::size_t max_frame = 2u * 1024 * 1024; // Excludes the newline.
inline constexpr int max_output = 8192;

struct Request {
    std::vector<std::int32_t> ids;
    int max_tokens = 0;
};

enum class Frame { request, eof, drain };

// Borrowed pipe, one request at a time. Clean EOF is only between frames.
class Input {
public:
    explicit Input(int fd, bool guarded = false) : fd_(fd), guarded_(guarded) {}
    Frame next(Request& request);
    void grant(int output_fd, char marker);

private:
    Frame parse(std::string_view line, Request& request) const;
    int fd_;
    bool guarded_;
    std::array<char, 16384> buffer_;
    std::size_t pos_ = 0;
    std::size_t end_ = 0;
    std::string partial_;
};

// Install before the runtime starts any threads. SIGUSR1 is consumed only by
// the serving thread, never by a worker or an asynchronous handler.
class Signals {
public:
    Signals();
    bool cancelled() const;

private:
    sigset_t set_{};
};

void write_line(int fd, std::string_view line);
void write_token(int fd, std::int32_t id);
void write_finish(int fd, const Completion& result);

} // namespace infer::canary
