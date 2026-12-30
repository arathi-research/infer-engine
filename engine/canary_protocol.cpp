#include "canary_protocol.hpp"

#include <cerrno>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <system_error>

#include <unistd.h>

namespace infer::canary {
namespace {
[[noreturn]] void malformed() { throw std::runtime_error("invalid canary request JSON"); }

class Parser {
public:
    explicit Parser(std::string_view line) : line_(line) {}

    void read(Request& request) {
        expect('{');
        request.ids.clear();
        request.max_tokens = 0;
        for (int i = 0; i != 2; ++i) {
            if (i != 0) expect(',');
            char name[10]; // Length of the longer of the two allowed names.
            const auto key = member_name(name);
            expect(':');
            if (key == "ids" && request.ids.empty()) {
                expect('[');
                do {
                    if (request.ids.size() == max_context - 1) malformed();
                    request.ids.push_back(integer(0, vocabulary_size - 1));
                } while (eat(','));
                expect(']');
            } else if (key == "max_tokens" && request.max_tokens == 0) {
                request.max_tokens = integer(1, max_output);
            } else malformed();
        }
        expect('}');
        space();
        if (!line_.empty() || request.ids.size() + request.max_tokens > max_context) malformed();
    }

private:
    void space() {
        while (!line_.empty() && (line_.front() == ' ' || line_.front() == '\t' || line_.front() == '\r'))
            line_.remove_prefix(1);
    }

    bool eat(char c) {
        space();
        if (line_.empty() || line_.front() != c) return false;
        line_.remove_prefix(1);
        return true;
    }

    void expect(char c) { if (!eat(c)) malformed(); }

    char take() {
        if (line_.empty()) malformed();
        const char c = line_.front();
        line_.remove_prefix(1);
        return c;
    }

    static unsigned hex(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        malformed();
    }

    std::string_view member_name(char (&name)[10]) {
        expect('"');
        std::size_t size = 0;
        for (char c; (c = take()) != '"';) {
            if (size == sizeof(name)) malformed();
            if (c == '\\') {
                // Only a Unicode escape can spell a character in either allowed name.
                if (take() != 'u') malformed();
                unsigned code = 0;
                for (int i = 0; i != 4; ++i) code = 16 * code + hex(take());
                if (code > 0x7f) malformed();
                c = static_cast<char>(code);
            }
            name[size++] = c;
        }
        return {name, size};
    }

    int integer(int minimum, int maximum) {
        space();
        if (line_.empty() || line_.front() < '0' || line_.front() > '9') malformed();
        int value;
        const auto start = line_.data();
        const auto [end, error] = std::from_chars(start, start + line_.size(), value);
        if (error != std::errc{} || (*start == '0' && end != start + 1) ||
            value < minimum || value > maximum) malformed();
        line_.remove_prefix(end - start);
        return value;
    }

    std::string_view line_;
};

[[noreturn]] void io_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

std::size_t read_pipe(int fd, char* buffer, std::size_t size) {
    ssize_t count;
    do { count = ::read(fd, buffer, size); } while (count < 0 && errno == EINTR);
    if (count < 0) io_error("canary pipe read");
    return static_cast<std::size_t>(count);
}
} // namespace

Frame Input::parse(std::string_view line, Request& request) const {
    if (guarded_ && line == "D") return Frame::drain;
    Parser(line).read(request);
    return Frame::request;
}

Frame Input::next(Request& request) {
    for (;;) {
        if (pos_ == end_) {
            const auto count = read_pipe(fd_, buffer_.data(), buffer_.size());
            if (count == 0) {
                if (!partial_.empty()) throw std::runtime_error("truncated canary request");
                return Frame::eof;
            }
            pos_ = 0;
            end_ = count;
        }
        const auto begin = buffer_.data() + pos_;
        const auto newline = static_cast<const char*>(std::memchr(begin, '\n', end_ - pos_));
        const std::string_view chunk(begin, newline ? newline - begin : end_ - pos_);
        pos_ += chunk.size() + (newline != nullptr);
        if (chunk.size() > max_frame - partial_.size()) throw std::runtime_error("canary request exceeds 2 MiB");
        if (newline && partial_.empty()) return parse(chunk, request);
        partial_.append(chunk);
        if (newline) {
            const auto frame = parse(partial_, request);
            partial_.clear();
            return frame;
        }
    }
}

void Input::grant(int output_fd, char marker) {
    write_line(output_fd, {&marker, 1});
    char byte;
    if (pos_ != end_) {
        byte = buffer_[pos_++];
    } else if (read_pipe(fd_, &byte, 1) != 1) {
        throw std::runtime_error("canary guard grant missing");
    }
    if (byte != marker) throw std::runtime_error("invalid canary guard grant");
}

Signals::Signals() {
    if (::sigemptyset(&set_) != 0 || ::sigaddset(&set_, SIGUSR1) != 0 ||
        ::sigprocmask(SIG_BLOCK, &set_, nullptr) != 0)
        io_error("block canary cancellation signal");
    struct sigaction action{};
    if (::sigemptyset(&action.sa_mask) != 0) io_error("initialize canary signal action");
    action.sa_handler = SIG_DFL; // The launcher could have inherited SIG_IGN.
    if (::sigaction(SIGUSR1, &action, nullptr) != 0) io_error("configure canary cancellation signal");
    action.sa_handler = SIG_IGN;
    if (::sigaction(SIGPIPE, &action, nullptr) != 0) io_error("ignore canary broken-pipe signal");
}

bool Signals::cancelled() const {
    const timespec no_wait{};
    for (;;) {
        if (::sigtimedwait(&set_, nullptr, &no_wait) == SIGUSR1) return true;
        if (errno == EAGAIN) return false;
        if (errno != EINTR) io_error("check canary cancellation signal");
    }
}

void write_line(int fd, std::string_view line) {
    while (!line.empty()) {
        const auto count = ::write(fd, line.data(), line.size());
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) io_error("canary pipe write");
        if (count == 0) throw std::runtime_error("canary pipe made no write progress");
        line.remove_prefix(static_cast<std::size_t>(count));
    }
}

namespace {
template <std::size_t N>
void write_number(int fd, const char (&prefix)[N], std::int32_t value) {
    char line[N + 12]; // Up to 11 decimal characters and two terminators.
    std::memcpy(line, prefix, N - 1);
    auto end = std::to_chars(line + N - 1, line + sizeof(line) - 2, value).ptr;
    *end++ = '}';
    *end++ = '\n';
    write_line(fd, {line, static_cast<std::size_t>(end - line)});
}
} // namespace

void write_token(int fd, std::int32_t id) {
    write_number(fd, "{\"id\":", id);
}

void write_finish(int fd, const Completion& result) {
    if (result.finish_reason == "stop" && (result.stop_id == end_of_text || result.stop_id == end_of_turn)) {
        write_number(fd, "{\"finish\":\"stop\",\"stop_id\":", result.stop_id);
    } else if (result.finish_reason == "length" && result.stop_id == -1) {
        write_line(fd, "{\"finish\":\"length\",\"stop_id\":null}\n");
    } else if (result.finish_reason == "cancelled" && result.stop_id == -1) {
        write_line(fd, "{\"finish\":\"cancelled\",\"stop_id\":null}\n");
    } else throw std::runtime_error("invalid canary completion");
}

} // namespace infer::canary
