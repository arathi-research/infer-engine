#pragma once

#include "first_profile.hpp"
#include "prefix_store.hpp"
#include "session_request.hpp"
#include "session_tape.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infer {

struct SessionResult {
    Completion completion;
    std::int64_t committed = 0;
    std::int32_t pending = -1;
    std::size_t reused = 0, captured_bytes = 0, restored_bytes = 0, cache_bytes = 0;
    std::int64_t first_ns = 0, elapsed_ns = 0;
    std::int64_t capture_ns = 0, restore_ns = 0;
    std::size_t gdn_device_bytes = 0, gdn_d2d_bytes = 0, gdn_status_bytes = 0;
    FirstProfile first{};
};

// One serialized caller, backend and cache for the lifetime of the driver.
class SessionDriver {
public:
    explicit SessionDriver(const Config& cfg)
        : tape_(cfg.context), context_(cfg.context), measure_gdn_(cfg.session_gdn != SessionGdn::off),
          measure_first_(cfg.session_first), slots_(cfg.expert_slots) {
        scope_.model = std::to_string(cfg.native.size()) + ':' + cfg.native +
                       std::to_string(cfg.pack.size()) + ':' + cfg.pack + cfg.ple_gguf;
        scope_.config = std::to_string(cfg.context) + ':' + std::to_string(cfg.workers) + ':' +
                        std::to_string(cfg.expert_slots);
        scope_.render = "native-chat";
        scope_.kv_layout = "native-k8v4";
    }
    SessionDriver(const SessionDriver&) = delete;
    SessionDriver& operator=(const SessionDriver&) = delete;

    template <class Backend, class Cache>
    SessionResult run(const SessionRequest& request, std::span<const std::int32_t> ids, Backend& b, Cache& cache) {
        if (failed_) throw std::runtime_error("session cannot be reused after inference failure");
        const auto started = Clock::now();
        try {
            validate(request, ids.size());
            const auto op = request.op;
            if (measure_first_ && op != SessionOp::save && op != SessionOp::reuse && op != SessionOp::reset)
                throw std::runtime_error("unsupported first-token session operation");
            const bool continuing = op == SessionOp::append || op == SessionOp::replay;
            if (continuing) {
                if (!tape_.valid() || (op == SessionOp::replay && !reset_prompt_size_) ||
                    request.owner != scope_.owner || request.workspace != scope_.workspace ||
                    request.revision != scope_.revision || request.share != scope_.branch ||
                    request.generation != scope_.generation || request.branch != private_branch_)
                    throw std::runtime_error("session continuation does not match the previous private branch");
            } else {
                scope_.owner = request.owner;
                scope_.workspace = request.workspace;
                scope_.revision = request.revision;
                scope_.branch = request.share;
                scope_.generation = request.generation;
                private_branch_ = request.branch;
            }

            SessionResult result;
            if (measure_first_) result.first.slots = slots_;
            auto inputs = continuing ? tape_.append(ids) : tape_.begin(ids);
            auto absolute = tape_.position();
            auto native = [&](auto tokens, auto pos, auto out) {
                if (measure_first_ && !result.first_ns)
                    return b.run_first(tokens, pos, out, result.first);
                return b.run(tokens, pos, out);
            };
            const auto step = generation_detail::checked_step(native);
            const auto wait = [&] {
                if (!measure_first_) {
                    b.wait();
                    return;
                }
                const auto begin = Clock::now();
                b.wait();
                result.first.wait_ns += duration(begin);
                ++result.first.wait_calls;
            };
            const auto reset = [&] {
                wait();
                if (!measure_first_) {
                    b.reset();
                    return;
                }
                const auto begin = Clock::now();
                b.reset();
                result.first.reset_ns += duration(begin);
            };
            const auto checkpoint = [&](const auto& operation, std::int64_t& ns) {
                wait();
                if (!measure_gdn_) return operation();
                const auto checkpoint_started = Clock::now();
                const bool success = operation();
                ns = elapsed(checkpoint_started);
                result.gdn_d2d_bytes += cache.gdn_d2d_bytes();
                result.gdn_status_bytes += cache.gdn_status_bytes();
                return success;
            };
            if (op == SessionOp::replay) {
                const auto committed = tape_.committed();
                reset();
                prefill(step, committed.first(reset_prompt_size_), 0, generation_detail::verifier_width);
                prefill(step, committed.subspan(reset_prompt_size_), reset_prompt_size_, 1);
                b.wait();
            } else if (!continuing) {
                if (op == SessionOp::reset) cache.invalidate();
                reset();
                const auto cut = static_cast<std::size_t>(request.cut);
                if (cut) {
                    const auto prefix = inputs.first(cut);
                    const auto restore = [&] {
                        const bool hit = checkpoint([&] { return cache.restore(scope_, inputs, cut); }, result.restore_ns);
                        result.restored_bytes = cache.transferred();
                        if (hit) result.reused = cut;
                        return hit;
                    };
                    if (op != SessionOp::reuse || !restore()) {
                        prefill(step, prefix, 0, generation_detail::verifier_width);
                        if (op == SessionOp::save || op == SessionOp::restore) {
                            const bool captured = checkpoint([&] { return cache.capture(scope_, prefix); }, result.capture_ns);
                            result.captured_bytes = cache.transferred();
                            if (op == SessionOp::restore && captured) {
                                reset();
                                // A false restore has not written to the reset backend. A dirty
                                // failure throws; never resume generation on that destination.
                                if (!restore()) prefill(step, prefix, 0, generation_detail::verifier_width);
                            }
                        }
                    }
                    absolute = static_cast<std::int64_t>(cut);
                    inputs = inputs.subspan(cut);
                }
            }

            const generation_detail::Request generation(inputs, request.max_tokens,
                                                         context_ - static_cast<int>(absolute));
            GenerationProgress progress;
            result.completion = generation.drive([&](auto tokens, auto pos, auto out) {
                step(tokens, absolute + pos, out);
                if (!result.first_ns && pos + static_cast<std::int64_t>(tokens.size()) ==
                                            static_cast<std::int64_t>(inputs.size())) {
                    result.first_ns = elapsed(started);
                    if (measure_first_) validate_first(result);
                }
            }, &progress);
            b.wait();
            progress.committed += absolute;
            tape_.complete(result.completion, progress);
            reset_prompt_size_ = op == SessionOp::reset ? ids.size() : 0;
            result.committed = progress.committed;
            result.pending = progress.pending;
            result.cache_bytes = cache.bytes();
            if (measure_gdn_) result.gdn_device_bytes = cache.gdn_device_bytes();
            result.elapsed_ns = elapsed(started);
            return result;
        } catch (...) {
            failed_ = true;
            tape_.forget();
            cache.invalidate();
            throw;
        }
    }

private:
    using Clock = std::chrono::steady_clock;
    static std::uint64_t duration(Clock::time_point started) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());
    }

    static void validate_first(const SessionResult& result) {
        const auto& p = result.first;
        if (p.dispatch_ns > p.run_ns || p.doorbell_ns > p.run_ns - p.dispatch_ns)
            throw std::runtime_error("inconsistent first-token verifier timing");
        auto remaining = static_cast<std::uint64_t>(result.first_ns);
        for (auto value : {p.run_ns, p.commit_ns, p.wait_ns, p.reset_ns,
                           static_cast<std::uint64_t>(result.capture_ns),
                           static_cast<std::uint64_t>(result.restore_ns)}) {
            if (value > remaining) throw std::runtime_error("inconsistent first-token timing");
            remaining -= value;
        }
    }

    static std::int64_t elapsed(Clock::time_point started) {
        return std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());
    }

    static void validate(const SessionRequest& request, std::size_t count) {
        const std::string_view identities[]{request.owner, request.workspace, request.revision, request.share, request.branch};
        for (const auto field : identities)
            if (field.empty() || field.size() > 128 || field.find('\0') != std::string_view::npos)
                throw std::runtime_error("invalid session identity");
        if (!request.generation || request.generation > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
            request.max_tokens <= 0 || request.max_tokens > 8192)
            throw std::runtime_error("invalid session generation or token cap");
        switch (request.op) {
        case SessionOp::split:
        case SessionOp::save:
        case SessionOp::restore:
        case SessionOp::reuse:
            if (request.cut > 0 && static_cast<std::size_t>(request.cut) < count) return;
            break;
        case SessionOp::append:
        case SessionOp::reset:
        case SessionOp::replay:
            if (!request.cut) return;
            break;
        }
        throw std::runtime_error("invalid session operation or cut");
    }

    template <class Step>
    static void prefill(const Step& step, std::span<const std::int32_t> tokens, std::int64_t pos, std::size_t width) {
        std::array<std::int32_t, generation_detail::verifier_width> out;
        while (!tokens.empty()) {
            const auto count = std::min(width, tokens.size());
            step(tokens.first(count), pos, std::span(out).first(count));
            tokens = tokens.subspan(count);
            pos += static_cast<std::int64_t>(count);
        }
    }

    SessionTape tape_;
    int context_;
    bool measure_gdn_;
    bool measure_first_;
    int slots_;
    PrefixScope scope_;
    std::string private_branch_;
    std::size_t reset_prompt_size_ = 0;
    bool failed_ = false;
};

} // namespace infer
