#pragma once

#include "boundary.hpp"
#include "config.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>

namespace infer {

class HeadObserver;

class Reference {
public:
    explicit Reference(const Config&);
    ~Reference();
    Reference(const Reference&) = delete;
    Reference& operator=(const Reference&) = delete;

    Completion generate(std::span<const std::int32_t> prompt, int max_tokens,
                        BoundarySink* trace, HeadObserver* numerical);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace reference_detail {

inline constexpr int prompt_width = 8;

// Owns request ordering; the backend supplies only the window operations.
class Control {
public:
    explicit Control(int context) : context_(context) {}

    template<class Backend>
    Completion generate(std::span<const std::int32_t> prompt, int max_tokens,
                        BoundarySink& trace, Backend& backend) {
        if (!ready_) throw std::runtime_error("reference session is active or unusable");
        if (context_ <= 0 || context_ > max_context || max_tokens <= 0 ||
            prompt.empty() || prompt.size() >= static_cast<std::size_t>(context_))
            throw std::runtime_error("invalid reference prompt, context, or generation limit");
        if (!std::ranges::all_of(prompt, valid_token))
            throw std::runtime_error("reference prompt token outside vocabulary");

        // Only a completed fence makes the session reusable. This also rejects reentry.
        ready_ = false;
        backend.wait_commit();
        backend.reset();
        trace.begin(++generation_, context_, max_tokens, prompt.size());

        std::array<std::int32_t, prompt_width> scratch;
        auto project = [&](std::span<const std::int32_t> input, std::int64_t position) {
            auto picks = std::span(scratch).first(input.size());
            std::ranges::fill(picks, -1);
            backend.start_routes();
            if (backend.run(input, position, picks) != input.size())
                throw std::runtime_error("incomplete reference verifier window");
            backend.check_callbacks();
            if (backend.nonfinite_row() >= 0)
                throw std::runtime_error("nonfinite reference verifier logits");
            if (!std::ranges::all_of(picks, valid_token))
                throw std::runtime_error("missing or out-of-vocabulary reference pick");
            backend.capture_head(generation_, position, picks);
            backend.commit(input.size());
            trace.window(position, input, picks, backend.finish_routes());
            return picks.back();
        };

        const auto prompt_size = static_cast<std::int64_t>(prompt.size());
        std::int32_t next = -1;
        for (std::size_t offset = 0; offset < prompt.size();) {
            auto input = prompt.subspan(offset, std::min(scratch.size(), prompt.size() - offset));
            next = project(input, static_cast<std::int64_t>(offset));
            offset += input.size();
        }

        const auto room = context_ - prompt_size;
        const auto limit = std::min<std::int64_t>(max_tokens, room);
        Completion result;
        for (;;) {
            if (next == end_of_text || next == end_of_turn) {
                result.finish_reason = "stop";
                result.stop_id = next;
                break;
            }
            result.ids.push_back(next);
            const auto visible = static_cast<std::int64_t>(result.ids.size());
            if (visible == limit) {
                result.finish_reason = max_tokens > room ? "context" : "length";
                break;
            }
            // Every visible token except the last is fed back once, at its own position.
            next = project(std::span<const std::int32_t>(&result.ids.back(), 1),
                           prompt_size + visible - 1);
        }

        const bool stopped = result.stop_id >= 0;
        const auto committed = prompt_size + static_cast<std::int64_t>(result.ids.size()) - (stopped ? 0 : 1);
        backend.wait_commit();
        trace.fence(result, committed, stopped ? -1 : result.ids.back());
        ready_ = true;
        return result;
    }

private:
    static bool valid_token(std::int32_t id) { return id >= 0 && id < vocabulary_size; }

    int context_;
    std::uint64_t generation_ = 0;
    bool ready_ = true;
};

}  // namespace reference_detail
}  // namespace infer
