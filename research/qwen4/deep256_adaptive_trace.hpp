// Private Linux/SM86 diagnostic. The serial serve thread owns both streams.
#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace deep256_adaptive_trace {

inline constexpr int layers = 40, experts = 256, pairs = layers * experts;
inline constexpr int slots = 9400, cap = 96, requests = 24;
inline constexpr off_t event_limit = 128L << 20, route_limit = 256L << 20;

inline uint32_t bits(float value) {
    uint32_t word;
    static_assert(sizeof value == sizeof word);
    std::memcpy(&word, &value, sizeof word);
    return word;
}

template <typename GetWord>
uint64_t digest(GetWord word) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int i = 0; i < pairs; ++i) {
        uint32_t value = word(i);
        for (int byte = 0; byte < 4; ++byte, value >>= 8) {
            hash ^= value & 255U;
            hash *= UINT64_C(1099511628211);
        }
    }
    return hash;
}

class Trace {
public:
    explicit Trace(const char* path) {
        require(path && *path, "route_path");
        const std::string full(path);
        const auto sep = full.rfind('/');
        const std::string folder = sep == std::string::npos ? "." : sep == 0 ? "/" : full.substr(0, sep);
        route_name_ = sep == std::string::npos ? full : full.substr(sep + 1);
        require(!route_name_.empty(), "route_name");
        event_name_ = route_name_ + ".events";
        dir_ = open(folder.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
        struct stat st{};
        require(dir_ >= 0 && fstat(dir_, &st) == 0 && st.st_uid == geteuid() &&
                (st.st_mode & 0777) == 0700, "route_directory");
        constexpr int flags = O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW;
        const int events = openat(dir_, event_name_.c_str(), O_WRONLY | flags, 0600);
        require(events >= 0 && fchmod(events, 0600) == 0, "open_events");
        events_ = fdopen(events, "wb");
        require(events_ != nullptr, "open_events");
        route_ = openat(dir_, route_name_.c_str(), O_RDONLY | flags, 0600);
        require(route_ >= 0 && fchmod(route_, 0600) == 0, "open_routes");
    }

    Trace(const Trace&) = delete;
    Trace& operator=(const Trace&) = delete;
    ~Trace() {
        std::fclose(events_);
        close(route_);
        close(dir_);
    }

    [[noreturn]] void fail(const char* reason) const {
        if (std::this_thread::get_id() == owner_ && events_ && event_bytes_ + 128 <= event_limit) {
            std::fprintf(events_, "ERROR %s\n", reason);
            std::fflush(events_);
        }
        std::fprintf(stderr, "strata adaptive trace: %s\n", reason);
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }

    void require(bool valid, const char* reason) const {
        if (!valid) fail(reason);
    }

    template <typename... Number>
    void record(const char* tag, Number... field) {
        char line[256];
        const auto prefix = std::strlen(tag);
        std::memcpy(line, tag, prefix);
        char* at = line + prefix;
        (append(at, line + sizeof(line) - 1, field), ...);
        write(line, at);
    }

    template <typename GetWord>
    void array(const char* tag, GetWord word) {
        char line[pairs * 11 + 16]; // space and up to ten decimal digits per 32-bit word
        const auto prefix = std::strlen(tag);
        std::memcpy(line, tag, prefix);
        char* at = line + prefix;
        for (int i = 0; i < pairs; ++i) append(at, line + sizeof(line) - 1, word(i));
        write(line, at);
    }

    void pre(bool copied, int64_t mismatches, const int32_t* readback) {
        require(copied && mismatches == 0, "residency_readback");
        require(!in_window_ && (request_ < 0 || request_open_), "unexpected_pre");
        record("PRE", sequence_++, digest([&](int i) { return uint32_t(readback[i]); }));
        in_window_ = true;
    }

    void window(int width, int64_t calls, int64_t entries, int64_t offloads) {
        require(in_window_ && width >= 1 && width <= 12 && calls == layers * (width > 8 ? 2 : 1) &&
                entries == layers * 8 * width && offloads == 0, "verifier_routes");
        in_window_ = false;
        physical_ += calls;
        if (request_ < 0) {
            constexpr int startup[] = {1, 2, 3, 4, 5, 6, 12};
            require(sequence_ <= 7 && width == startup[sequence_ - 1], "startup_width");
        }
    }

    void ready() {
        require(sequence_ == 7 && !in_window_, "startup_incomplete");
        flush();
    }

    void request(int64_t resume) {
        require(!request_open_ && !in_window_ && resume == 0 && request_ + 1 < requests, "unexpected_request");
        request_open_ = true;
        request_start_round_ = decode_round_;
        record("REQUEST", ++request_);
    }

    void decode(int64_t round, int width) {
        require(request_open_ && !in_window_ && round == decode_round_ + 1, "decode_round");
        record("DEC", ++decode_round_, width);
    }

    void end(int64_t hits, int64_t lookups, int64_t offloads, size_t pending) {
        require(request_open_ && !in_window_ && decode_round_ > request_start_round_ && hits >= 0 &&
                lookups > 0 && hits <= lookups && offloads == 0 && pending <= cap, "request_counters");
        record("END", request_, hits, lookups, offloads, pending);
        flush();
        request_open_ = false;
    }

    void complete() const {
        require(!request_open_ && !in_window_ && request_ == requests - 1, "incomplete_panel");
    }

private:
    template <typename Number>
    void append(char*& at, char* end, Number field) const {
        require(at < end, "line_limit");
        *at++ = ' ';
        const auto out = std::to_chars(at, end, field);
        require(out.ec == std::errc{}, "line_limit");
        at = out.ptr;
    }

    void write(char* line, char* at) {
        require(std::this_thread::get_id() == owner_, "non_owner_write");
        *at++ = '\n';
        const auto size = at - line;
        require(event_bytes_ + size <= event_limit, "event_limit");
        require(std::fwrite(line, 1, size, events_) == static_cast<size_t>(size), "event_write");
        event_bytes_ += size;
    }

    off_t size(int fd, const std::string& name) const {
        struct stat st{}, named{};
        require(fstat(fd, &st) == 0 && fstatat(dir_, name.c_str(), &named, AT_SYMLINK_NOFOLLOW) == 0 &&
                S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600 && st.st_nlink == 1 && st.st_uid == geteuid() &&
                st.st_dev == named.st_dev && st.st_ino == named.st_ino, "stream_identity");
        return st.st_size;
    }

    void flush() {
        // The native route sink is private to expert_source.cpp. All verifiers and their
        // adaptation worker are joined by this boundary; fflush(nullptr) includes that sink.
        require(std::fflush(nullptr) == 0 && !std::ferror(events_), "flush");
        require(size(fileno(events_), event_name_) == event_bytes_, "event_size");
        const off_t limit = size(route_, route_name_);
        require(route_bytes_ < limit && limit <= route_limit && physical_ > 0, "route_size");
        int64_t lines = 0;
        char last = 0;
        for (char buf[8192]; route_bytes_ < limit;) {
            const off_t left = limit - route_bytes_;
            const auto n = pread(route_, buf, left < off_t(sizeof(buf)) ? size_t(left) : sizeof(buf), route_bytes_);
            require(n > 0, "route_read");
            for (ssize_t i = 0; i < n; ++i) lines += buf[i] == '\n';
            last = buf[n - 1];
            route_bytes_ += n;
        }
        require(lines == physical_ && last == '\n', "route_lines");
        physical_ = 0;
    }

    const std::thread::id owner_ = std::this_thread::get_id();
    std::string route_name_, event_name_;
    int dir_ = -1, route_ = -1;
    std::FILE* events_ = nullptr;
    off_t event_bytes_ = 0, route_bytes_ = 0;
    int64_t sequence_ = 0, physical_ = 0, decode_round_ = 0, request_start_round_ = 0;
    int request_ = -1;
    bool in_window_ = false, request_open_ = false;
};

// Filled by the existing adaptation worker; the owner consumes it only after joining.
struct Round {
    struct Pick { int in, out, slot; uint32_t gain; bool exchange; int kind; };
    std::array<Pick, cap> picks;
    uint64_t snapshot = 0;
    size_t selected = 0, next = 0, kept = 0;
    int exchanged = 0;

    void begin(uint64_t hash) {
        snapshot = hash;
        selected = next = kept = 0;
        exchanged = 0;
    }

    bool select(int in, int out, int slot, float gain, bool exchange) {
        if (selected == cap || in < 0 || in >= pairs || out < 0 || out >= pairs || in == out ||
            in / experts != out / experts || slot < 0 || slot >= slots || !std::isfinite(gain) || gain < 0.0f)
            return false;
        picks[selected++] = {in, out, slot, bits(gain), exchange, 0};
        return true;
    }

    bool keep(int in, int out, float gain) {
        while (next < selected && picks[next].in != in) {
            if (!picks[next].exchange) return false; // only the D2H exchange staging can drop a pick
            ++next;
        }
        if (next == selected || picks[next].out != out || picks[next].gain != bits(gain)) return false;
        auto& pick = picks[next++];
        pick.kind = pick.exchange ? 2 : 1;
        exchanged += pick.exchange;
        ++kept;
        return true;
    }

    template <typename Pending>
    void publish(Trace& trace, int64_t round, const Pending& pending, const int32_t* host) const {
        trace.require(pending.size() == kept, "swap_queue_count");
        size_t n = 0;
        for (size_t j = 0; j < selected; ++j) {
            const Pick& s = picks[j];
            trace.require(host[s.in] == -1, "swap_entrant_visible");
            if (s.kind) {
                trace.require(host[s.out] == -1 && pending[n].first == s.in && pending[n].second == s.slot,
                              "swap_retirement");
                ++n;
            } else {
                trace.require(s.exchange && host[s.out] == s.slot, "swap_filtered");
            }
        }
        trace.record("ROUND", round, snapshot, selected, kept);
        for (size_t j = 0; j < selected; ++j) {
            const Pick& s = picks[j];
            trace.record("SWAP", s.in, s.out, s.slot, s.gain, s.kind);
        }
    }

    template <typename HasRam>
    bool committed(HasRam has_ram) const {
        for (size_t j = 0; j < selected; ++j) {
            const Pick& s = picks[j];
            if (s.kind == 2 && (has_ram(s.in) || !has_ram(s.out))) return false;
        }
        return true;
    }
};

} // namespace deep256_adaptive_trace
