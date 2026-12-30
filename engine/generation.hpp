#pragma once

#include "config.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

namespace infer {

// A logical enqueued cursor, not proof of device completion.
struct GenerationProgress {
    std::int64_t committed = 0;
    std::int32_t pending = -1;
};

namespace generation_detail {

inline constexpr int verifier_width = 8;

inline bool valid_token(std::int32_t id) {
    return id >= 0 && id < vocabulary_size;
}

inline bool stop_token(std::int32_t id) {
    return id == end_of_text || id == end_of_turn;
}

struct IgnoreWindow {
    void operator()(std::int64_t, std::span<const std::int32_t>,
                    std::span<const std::int32_t>) const {}
};

struct CollectTokens {
    bool cancelled() const { return false; }
    void token(Completion& result, std::int32_t id) const { result.ids.push_back(id); }
};

template <class Run, class Observe = IgnoreWindow>
auto checked_step(Run& run, Observe observe = {}) {
    return [&run, observe](std::span<const std::int32_t> tokens, std::int64_t position,
                          std::span<std::int32_t> out) {
        std::fill(out.begin(), out.end(), -1);
        if (run(tokens, position, out) != tokens.size())
            throw std::runtime_error("verifier enqueued the wrong window width");
        for (auto id : out)
            if (!valid_token(id))
                throw std::runtime_error("missing or out-of-vocabulary verifier pick");
        observe(position, tokens, std::span<const std::int32_t>(out));
    };
}

template <class Step>
std::int32_t consume(GenerationProgress& cursor, const Step& step) {
    // Never retry a token whose window might have been enqueued before failure.
    const auto at = std::exchange(cursor, {});
    std::int32_t pick;
    step(std::span<const std::int32_t>(&at.pending, 1), at.committed,
         std::span<std::int32_t>(&pick, 1));
    cursor.committed = at.committed + 1;
    return pick;
}

class Request {
public:
    Request(std::span<const std::int32_t> prompt, int max_tokens, int context) : prompt_(prompt) {
        if (context <= 0 || context > max_context || prompt.empty() ||
            prompt.size() >= static_cast<std::size_t>(context) || max_tokens <= 0)
            throw std::runtime_error("invalid prompt, context, or generation limit");
        for (auto id : prompt)
            if (!valid_token(id))
                throw std::runtime_error("prompt token outside vocabulary");
        limit_ = std::min(max_tokens, context - static_cast<int>(prompt.size()));
        context_limited_ = limit_ < max_tokens;
    }

    template <class Step, class Output = CollectTokens>
    Completion drive(const Step& step, GenerationProgress* progress, bool batched = false,
                     const Output& output = {}) const {
        GenerationProgress cursor;
        Completion result;
        result.finish_reason = context_limited_ ? "context" : "length";
        const auto cancelled = [&] {
            if (!output.cancelled()) return false;
            result.finish_reason = "cancelled";
            return true;
        };
        std::array<std::int32_t, verifier_width> out;
        auto left = prompt_;
        if (batched) {
            cursor.committed = static_cast<std::int64_t>(prompt_.size() - 1);
            left = prompt_.last(1);
        }
        while (!left.empty()) {
            if (cancelled()) {
                if (progress) *progress = cursor;
                return result;
            }
            const auto count = std::min(out.size(), left.size());
            step(left.first(count), cursor.committed, std::span(out).first(count));
            cursor.committed += static_cast<std::int64_t>(count);
            left = left.subspan(count);
        }
        auto next = out[batched ? 0 : (prompt_.size() - 1) % out.size()];
        for (int i = 0; i < limit_;) {
            if (cancelled()) break;
            if (stop_token(next)) {
                result.finish_reason = "stop";
                result.stop_id = next;
                break;
            }
            output.token(result, next);
            cursor.pending = next;
            if (++i == limit_ || cancelled()) break;
            next = consume(cursor, step);
        }
        if (progress) *progress = cursor;
        return result;
    }

private:
    std::span<const std::int32_t> prompt_;
    int limit_;
    bool context_limited_;
};

// Share the publication ordering and failure latch with the portable harness.
template <class Session, class Output = CollectTokens>
Completion run_session(std::span<const std::int32_t> prompt, int max_tokens, int context,
                       bool& failed, Session& session, bool batched = false, const Output& output = {}) {
    const Request request(prompt, max_tokens, context);
    if (failed) throw std::runtime_error("runtime cannot be reused after inference failure");
    try {
        session.wait();
        if constexpr (requires { session.begin(max_tokens, prompt); })
            session.begin(max_tokens, prompt);
        else if constexpr (requires { session.begin(max_tokens, prompt.size()); })
            session.begin(max_tokens, prompt.size());
        if constexpr (requires { session.prefix(prompt, batched); })
            session.prefix(prompt, batched);
        else if (batched)
            throw std::runtime_error("session does not support batched prefill");
        auto run = [&session](auto tokens, auto pos, auto out) { return session.run(tokens, pos, out); };
        const auto step = checked_step(run, [&session](auto pos, auto tokens, auto picks) {
            if constexpr (requires { session.window(pos, tokens, picks); })
                session.window(pos, tokens, picks);
        });
        GenerationProgress progress;
        auto result = request.drive(step, &progress, batched, output);
        session.wait();
        session.fence(result, progress);
        return result;
    } catch (...) {
        failed = true;
        throw;
    }
}

}  // namespace generation_detail

// run(tokens, position, outputs) returns the successfully enqueued width.
// Outputs are the greedy successor of each input token, not the inputs themselves.
template <class Run>
Completion drive_generation(std::span<const std::int32_t> prompt, int max_tokens,
                            int context, Run&& run, GenerationProgress* progress = nullptr) {
    if (progress) *progress = {};
    return generation_detail::Request(prompt, max_tokens, context)
        .drive(generation_detail::checked_step(run), progress);
}

// Feed the visible tail into the existing cursor explicitly. The returned pick
// is not visible or pending; the caller must decide whether to expose it.
template <class Run>
std::int32_t consume_pending(GenerationProgress& progress, int context, Run&& run) {
    using namespace generation_detail;
    if (context <= 0 || context > max_context || progress.committed <= 0 ||
        progress.committed >= context || !valid_token(progress.pending) || stop_token(progress.pending))
        throw std::runtime_error("no valid pending token to consume");
    return consume(progress, checked_step(run));
}

}  // namespace infer
