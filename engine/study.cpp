#include "study.hpp"
#include "study_row.hpp"

#include <strata/core/verify.hpp>
#include <cuda_runtime.h>

#include <cerrno>
#include <charconv>
#include <fcntl.h>
#include <linux/openat2.h>
#include <string_view>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <utility>

namespace infer {
namespace {
using namespace study_detail;
constexpr auto json_limit = 32 * 1024 * 1024u;
constexpr auto request_limit = 32u;
constexpr auto pick_limit = 8192u;
constexpr std::int64_t chunk_limit = 2048;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void number(std::string& out, std::int64_t value) {
    char digits[20]; // INT64_MIN fits in 20 characters, including the sign.
    out.append(digits, std::to_chars(digits, digits + sizeof(digits), value).ptr);
}

void field(std::string& out, std::string_view key, std::int64_t value) {
    out += ",\"";
    out += key;
    out += "\":";
    number(out, value);
}

::iovec part(const void* data, std::size_t size) {
    return {const_cast<void*>(data), size}; // writev does not modify the source.
}

void write_once(int fd, std::span<const ::iovec> parts, std::size_t size) {
    ssize_t n;
    do { n = ::writev(fd, parts.data(), static_cast<int>(parts.size())); } while (n < 0 && errno == EINTR);
    if (n != static_cast<ssize_t>(size)) throw std::runtime_error("incomplete study write");
}
}  // namespace

StudyFile::Output::~Output() {
    if (fd >= 0) ::close(fd);
}

void StudyFile::Output::create(const std::string& path) {
    open_how how{};
    how.flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW;
    how.mode = 0600;
    how.resolve = RESOLVE_NO_SYMLINKS;
    fd = static_cast<int>(::syscall(SYS_openat2, AT_FDCWD, path.c_str(), &how, sizeof(how)));
    if (fd < 0 || ::fchmod(fd, 0600) != 0)
        throw std::runtime_error("cannot create private study file");
}

void StudyFile::Output::seal(std::size_t bytes) {
    struct stat status{};
    if (::fstat(fd, &status) != 0 || !S_ISREG(status.st_mode) || (status.st_mode & 07777) != 0600 ||
        status.st_uid != ::geteuid() || status.st_nlink != 1 || status.st_size != static_cast<off_t>(bytes) ||
        ::fdatasync(fd) != 0 || ::close(std::exchange(fd, -1)) != 0)
        throw std::runtime_error("cannot finalize private study file");
}

StudyFile::StudyFile(const std::string& path, const std::string& binding) : binding_(binding) {
    if (binding.size() != 64 || binding.find_first_not_of(hex) != std::string::npos ||
        path.empty() || path.find('\0') != std::string::npos || path.back() == '/')
        throw std::runtime_error("invalid study output parameters");
    json_.create(path);
    logits_output_.create(path + ".logits");
}

void StudyFile::enter(State required) {
    // Any invalid event or I/O error permanently disables successful close.
    if (std::exchange(state_, State::failed) != required)
        throw std::runtime_error("out-of-order study event");
}

std::int64_t StudyFile::elapsed_ns() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count();
}

void StudyFile::begin(std::uint64_t generation, std::span<const std::int32_t> prompt,
                      int limit, bool batched, int slots) {
    enter(State::ready);
    start_ = Clock::now();
    if (generation != generation_ + 1 || generation > request_limit || panel_picks_ == pick_limit ||
        prompt.empty() || std::ssize(prompt) >= max_context || limit < 1 ||
        static_cast<unsigned>(limit) > pick_limit || limit > max_context - std::ssize(prompt) ||
        slots < 0 || slots >= static_cast<int>(route_layers * route_experts))
        throw std::runtime_error("invalid study request");
    generation_ = generation;
    prompt_ = prompt;
    limit_ = limit;
    batched_ = batched;
    slots_ = slots;
    picks_.clear();
    routes_.clear();
    windows_ = prefill_ns_ = 0;
    state_ = State::prefix;
}

void StudyFile::prefix(const PrefillStats& stats) {
    enter(State::prefix);
    const auto tokens = batched_ ? std::ssize(prompt_) - 1 : 0;
    if (stats.tokens != tokens || stats.chunks != (tokens + chunk_limit - 1) / chunk_limit ||
        stats.cpu || stats.readings || stats.resident < 0 || stats.streamed < 0 ||
        (!slots_ && stats.resident) || (static_cast<bool>(tokens) != (stats.resident || stats.streamed)) ||
        !std::ranges::all_of(prompt_.first(tokens), generation_detail::valid_token))
        throw std::runtime_error("invalid study prefill prefix");
    prefix_ = stats;
    position_ = tokens;
    state_ = State::active;
}

void StudyFile::step(const strata::core::Verifier& verifier, std::int64_t position,
                     std::span<const std::int32_t> inputs, std::span<const std::int32_t> picks,
                     std::span<const std::uint16_t> routes) {
    enter(State::active);
    const auto prompt_end = std::ssize(prompt_);
    const bool in_prompt = position_ < prompt_end;
    const auto width = in_prompt ? std::min<std::int64_t>(generation_detail::verifier_width, prompt_end - position_) : 1;
    if (position != position_ || std::ssize(inputs) != width || std::ssize(picks) != width ||
        routes.size() != route_words * inputs.size() || width > verifier.max_t() ||
        !verifier.last_stage() || verifier.vocab() != vocabulary_size || verifier.nonfinite_row() >= 0 ||
        !std::ranges::all_of(inputs, generation_detail::valid_token) ||
        !std::ranges::all_of(picks, generation_detail::valid_token) ||
        (in_prompt ? !std::ranges::equal(inputs, prompt_.subspan(position_, width)) : inputs.front() != picks_.back()))
        throw std::runtime_error("invalid study verifier window or input");
    position_ += width;
    ++windows_;
    if (position_ < prompt_end) {
        state_ = State::active;
        return;
    }
    if (panel_picks_ == pick_limit || routes_.size() + route_chars > json_limit - json_bytes_)
        throw std::runtime_error("study capture limit exceeded");

    const auto index = inputs.size() - 1;
    const auto pick = picks[index];
    if (position_ == prompt_end) {
        cuda_check(cudaGetDevice(&device_), "study verifier device");
        if (device_ != verifier.device()) throw std::runtime_error("study verifier is on another device");
        cuda_check(cudaStreamSynchronize(verifier.stream()), "study prompt fence");
        // Instrumented time to the first prediction, not benchmark latency. Stop before
        // the logits readback and the final prompt commit (the runtime commits after step).
        prefill_ns_ = elapsed_ns();
        if (prefill_ns_ <= 0) throw std::runtime_error("invalid study prefill clock");
        if (!logits_) logits_ = std::make_unique_for_overwrite<float[]>(vocabulary_size);
        if (!verifier.copy_logits(static_cast<int>(index), logits_.get()))
            throw std::runtime_error("study prompt logits readback failed");
        validate_logits({logits_.get(), vocabulary_size}, pick);
    }
    append_route_row(routes_, routes, inputs.size(), index, slots_ != 0);
    picks_.push_back(pick);
    ++panel_picks_;
    state_ = generation_detail::stop_token(pick) || std::ssize(picks_) == limit_ ? State::terminal : State::active;
}

void StudyFile::fence(const Completion& result, std::int64_t committed, std::int32_t pending) {
    enter(State::terminal);
    // The caller has completed the actual commit wait. Total includes study overhead.
    const auto total_ns = elapsed_ns();
    validate_fence(result, picks_, std::ssize(prompt_), position_, limit_, committed, pending);
    if (total_ns < prefill_ns_) throw std::runtime_error("study clock went backwards");
    int device = -1;
    cuda_check(cudaGetDevice(&device), "study fence device");
    if (device != device_) throw std::runtime_error("study device changed before fence");
    std::size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total), "study fence memory");

    std::string head, tail;
    head.reserve(512 + picks_.size() * 7);
    head = R"({"binding":")";
    head += binding_;
    head += '"';
    field(head, "generation", generation_);
    head += batched_ ? R"(,"mode":"batched")" : R"(,"mode":"verifier")";
    field(head, "slots", slots_);
    field(head, "prompt", std::ssize(prompt_));
    field(head, "limit", limit_);
    head += R"(,"prefix":{"tokens":)";
    number(head, prefix_.tokens);
    field(head, "chunks", prefix_.chunks);
    field(head, "resident", prefix_.resident);
    field(head, "streamed", prefix_.streamed);
    field(head, "cpu", prefix_.cpu);
    field(head, "readings", prefix_.readings);
    head += '}';
    field(head, "windows", windows_);
    head += R"(,"picks":[)";
    for (auto id : picks_) {
        number(head, id);
        head += ',';
    }
    head.back() = ']';
    head += R"(,"routes":")";
    tail = '"';
    field(tail, "committed", committed);
    field(tail, "pending", pending);
    field(tail, "prefill_ns", prefill_ns_);
    field(tail, "total_ns", total_ns);
    field(tail, "free_mib", free >> 20);
    tail += "}\n";

    const auto bytes = head.size() + routes_.size() + tail.size();
    if (bytes > json_limit - json_bytes_) throw std::runtime_error("study JSON byte limit exceeded");
    const auto logits = little_endian_logits({logits_.get(), vocabulary_size});
    const std::array logit_parts{part(logits.data(), logits.size())};
    const std::array json_parts{part(head.data(), head.size()), part(routes_.data(), routes_.size()),
                                part(tail.data(), tail.size())};
    write_once(logits_output_.fd, logit_parts, logits.size());
    write_once(json_.fd, json_parts, bytes);
    json_bytes_ += bytes;
    prompt_ = {};
    state_ = State::ready;
}

void StudyFile::close() {
    enter(State::ready);
    if (!generation_) throw std::runtime_error("empty study file");
    logits_output_.seal(generation_ * vocabulary_size * sizeof(float));
    json_.seal(json_bytes_);
    state_ = State::closed;
}

}  // namespace infer
