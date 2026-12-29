#include "boundary.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <fcntl.h>
#include <linux/openat2.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>

namespace infer {
namespace {
constexpr std::size_t line_limit = 16384;
constexpr std::size_t file_limit = 32 * 1024 * 1024;
constexpr char hex[] = "0123456789abcdef";

void number(std::string& line, std::uint64_t value) {
    char digits[20];  // UINT64_MAX fits in 20 decimal digits.
    auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    line.append(digits, end);
}

void nullable_id(std::string& line, std::int32_t id) {
    if (id < 0) line += "null";
    else number(line, id);
}

void tokens(std::string& line, std::span<const std::int32_t> ids) {
    line += '[';
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= vocabulary_size)
            throw std::runtime_error("boundary token outside vocabulary");
        if (i) line += ',';
        number(line, ids[i]);
    }
    line += ']';
}
}  // namespace

BoundaryFile::BoundaryFile(const std::string& path, const std::string& binding) {
    if (binding.size() != 64 || binding.find_first_not_of(hex) != std::string::npos)
        throw std::runtime_error("invalid boundary binding");
    if (path.empty() || path.find('\0') != std::string::npos)
        throw std::runtime_error("invalid boundary path");
    open_how how{};
    how.flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW;
    how.mode = 0600;
    how.resolve = RESOLVE_NO_SYMLINKS;
    output_.fd = static_cast<int>(::syscall(SYS_openat2, AT_FDCWD, path.c_str(), &how, sizeof(how)));
    if (output_.fd < 0 || ::fchmod(output_.fd, 0600) != 0)
        throw std::runtime_error("cannot create private boundary file");
    line_.reserve(line_limit);
    line_ = R"({"event":"open","version":1,"binding":")";
    line_ += binding;
    line_ += '"';
    emit();
}

// Unwinding, including failure in the constructor, never fabricates a terminal record.
BoundaryFile::Output::~Output() {
    if (fd >= 0) ::close(fd);
}

void BoundaryFile::enter(State required) {
    // Only a fully validated, fully written event advances out of the failed state.
    if (std::exchange(state_, State::failed) != required)
        throw std::runtime_error("out-of-order boundary event");
}

void BoundaryFile::emit() {
    using namespace std::chrono;
    auto ns = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    if (ns < last_ns_) throw std::runtime_error("boundary clock rollback");
    last_ns_ = ns;
    line_ += R"(,"ns":)";
    number(line_, ns);
    line_ += "}\n";
    if (line_.size() > line_limit || line_.size() > file_limit - bytes_)
        throw std::runtime_error("boundary byte limit exceeded");
    ssize_t n;
    do { n = ::write(output_.fd, line_.data(), line_.size()); } while (n < 0 && errno == EINTR);
    if (n != static_cast<ssize_t>(line_.size()))
        throw std::runtime_error("incomplete boundary write");
    bytes_ += line_.size();
}

void BoundaryFile::begin(std::uint64_t generation, int context, int max_tokens,
                         std::size_t prompt_tokens) {
    enter(State::ready);
    if (generation != generation_ + 1 || context <= 0 || context > max_context ||
        (context_ && context != context_) || max_tokens <= 0 || !prompt_tokens ||
        prompt_tokens >= static_cast<std::size_t>(context))
        throw std::runtime_error("invalid boundary request");
    generation_ = generation;
    context_ = context;
    prompt_ = static_cast<std::int64_t>(prompt_tokens);
    position_ = 0;
    limit_ = std::min(max_tokens, context - static_cast<int>(prompt_tokens));
    expected_.ids.clear();
    expected_.finish_reason = limit_ < static_cast<std::size_t>(max_tokens) ? "context" : "length";
    expected_.stop_id = -1;

    line_ = R"({"event":"begin","generation":)";
    number(line_, generation);
    line_ += R"(,"context":)";
    number(line_, context);
    line_ += R"(,"max_tokens":)";
    number(line_, max_tokens);
    line_ += R"(,"prompt_tokens":)";
    number(line_, prompt_tokens);
    emit();
    state_ = State::active;
}

void BoundaryFile::append_routes(std::span<const std::uint16_t> routes, std::size_t width) {
    if (routes.size() != 40 * width * 8)
        throw std::runtime_error("wrong boundary route count");
    for (auto& layer : seen_) {
        for (std::size_t token = 0; token < width; ++token) {
            std::bitset<256> row;
            for (auto word : routes.first(8)) {
                auto expert = word & 255;
                auto gpu = word >> 8;
                if (gpu > 1 || row[expert] || layer[!gpu][expert])
                    throw std::runtime_error("invalid boundary route or placement");
                row.set(expert);
                layer[gpu].set(expert);
                char encoded[] = {'0', hex[gpu], hex[expert >> 4], hex[expert & 15]};
                line_.append(encoded, sizeof(encoded));
            }
            routes = routes.subspan(8);
        }
    }
}

void BoundaryFile::window(std::int64_t position, std::span<const std::int32_t> inputs,
                          std::span<const std::int32_t> picks,
                          std::span<const std::uint16_t> routes) {
    enter(State::active);
    bool prompt = position_ < prompt_;
    std::size_t width = prompt ? std::min<std::int64_t>(8, prompt_ - position_) : 1;
    if (position != position_ || inputs.size() != width || picks.size() != width ||
        (!prompt && inputs.front() != expected_.ids.back()))
        throw std::runtime_error("invalid boundary window or decode input");

    line_ = R"({"event":"window","generation":)";
    number(line_, generation_);
    line_ += R"(,"phase":")";
    line_ += prompt ? "prompt" : "decode";
    line_ += R"(","position":)";
    number(line_, position);
    line_ += R"(,"width":)";
    number(line_, width);
    line_ += R"(,"inputs":)";
    tokens(line_, inputs);
    line_ += R"(,"picks":)";
    tokens(line_, picks);
    line_ += R"(,"commit":)";
    number(line_, width);
    line_ += R"(,"routes":")";
    append_routes(routes, width);
    line_ += '"';

    // Only the final prompt pick and subsequent decode picks drive generation.
    position_ += width;
    if (position_ >= prompt_) {
        auto next = picks.back();
        if (next == end_of_text || next == end_of_turn) {
            expected_.stop_id = next;
            expected_.finish_reason = "stop";
        } else {
            expected_.ids.push_back(next);
        }
    }
    emit();
    state_ = expected_.stop_id >= 0 || expected_.ids.size() == limit_ ? State::terminal : State::active;
}

void BoundaryFile::fence(const Completion& result, std::int64_t committed, std::int32_t pending) {
    enter(State::terminal);
    if (committed != position_ || result.finish_reason != expected_.finish_reason ||
        result.ids != expected_.ids || (result.stop_id < 0 ? -1 : result.stop_id) != expected_.stop_id ||
        (expected_.stop_id >= 0 ? pending >= 0 : pending != expected_.ids.back()))
        throw std::runtime_error("boundary fence disagrees with windows");

    line_ = R"({"event":"fence","generation":)";
    number(line_, generation_);
    line_ += R"(,"committed":)";
    number(line_, committed);
    line_ += R"(,"pending":)";
    nullable_id(line_, pending);
    line_ += R"(,"finish_reason":")";
    line_ += result.finish_reason;
    line_ += R"(","stop_id":)";
    nullable_id(line_, result.stop_id);
    emit();
    state_ = State::ready;
}

void BoundaryFile::close() {
    enter(State::ready);
    if (!generation_) throw std::runtime_error("empty boundary file");
    line_ = R"({"event":"close","requests":)";
    number(line_, generation_);
    emit();
    if (::fdatasync(output_.fd) != 0 || ::close(std::exchange(output_.fd, -1)) != 0)
        throw std::runtime_error("cannot finalize boundary file");
    state_ = State::closed;
}

}  // namespace infer
