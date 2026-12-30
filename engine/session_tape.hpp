#pragma once

#include "generation.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace infer {

// Host-side token ledger only. Device work and its fence belong to the caller.
// A begun operation destroys the published cursor until complete() succeeds.
class SessionTape {
public:
    explicit SessionTape(int context) : context_(context) {
        if (context <= 0 || context > max_context) throw std::runtime_error("invalid context");
    }

    void reset() { committed_.clear(); inputs_.clear(); pending_ = -1; active_ = false; valid_ = false; }
    void forget() { reset(); }
    bool valid() const { return valid_; }
    std::span<const std::int32_t> committed() const { return committed_; }
    std::int32_t pending() const { return pending_; }
    std::int64_t position() const { return static_cast<std::int64_t>(committed_.size()); }

    // begin() starts an independent session; no previous KV state is reused.
    std::span<const std::int32_t> begin(std::span<const std::int32_t> prompt) {
        reset();
        return prepare(prompt, false);
    }

    // The returned inputs begin with the previous visible pending token, if any.
    // Submit them at position(), once, and discard this tape on any failure.
    std::span<const std::int32_t> append(std::span<const std::int32_t> tokens) {
        if (!valid_ || active_) throw std::runtime_error("no reusable session");
        return prepare(tokens, true);
    }

    // Call only after all enqueued work is fenced. progress is the absolute cursor.
    void complete(const Completion& result, const GenerationProgress& progress) {
        if (!active_) throw std::runtime_error("no session operation");
        active_ = false;
        const bool stop = result.finish_reason == "stop";
        const bool bounded = result.finish_reason == "length" || result.finish_reason == "context";
        if ((!stop && !bounded) || (stop ? !generation_detail::stop_token(result.stop_id) : result.stop_id != -1))
            throw std::runtime_error("invalid completion");
        for (auto id : result.ids)
            if (!generation_detail::valid_token(id) || generation_detail::stop_token(id))
                throw std::runtime_error("invalid completion token");
        const auto count = committed_.size() + inputs_.size();
        const bool has_pending = !stop && !result.ids.empty();
        const auto consumed = result.ids.size() - static_cast<std::size_t>(has_pending);
        if ((bounded && result.ids.empty()) || count > static_cast<std::size_t>(context_) ||
            consumed > static_cast<std::size_t>(context_) - count ||
            progress.committed != static_cast<std::int64_t>(count + consumed) ||
            progress.pending != (has_pending ? result.ids.back() : -1) ||
            (has_pending && progress.committed >= context_))
            throw std::runtime_error("inconsistent session cursor");
        committed_.insert(committed_.end(), inputs_.begin(), inputs_.end());
        committed_.insert(committed_.end(), result.ids.begin(), result.ids.begin() + consumed);
        inputs_.clear();
        pending_ = progress.pending;
        valid_ = true;
    }

private:
    std::span<const std::int32_t> prepare(std::span<const std::int32_t> tokens, bool reuse) {
        if (tokens.empty()) throw std::runtime_error("empty session input");
        for (auto id : tokens)
            if (!generation_detail::valid_token(id)) throw std::runtime_error("invalid session token");
        const auto tail = reuse && pending_ != -1 ? std::size_t{1} : std::size_t{0};
        const auto left = static_cast<std::size_t>(context_) - committed_.size();
        if (tail >= left || tokens.size() >= left - tail)
            throw std::runtime_error("session context exhausted");
        inputs_.clear();
        if (tail) inputs_.push_back(pending_);
        inputs_.insert(inputs_.end(), tokens.begin(), tokens.end());
        pending_ = -1;
        valid_ = false;
        active_ = true;
        return inputs_;
    }

    int context_;
    std::vector<std::int32_t> committed_, inputs_;
    std::int32_t pending_ = -1;
    bool valid_ = false, active_ = false;
};

}  // namespace infer
