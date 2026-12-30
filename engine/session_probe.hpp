#pragma once

#include "generation.hpp"
#include "session_request.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

namespace infer {

inline constexpr std::size_t session_probe_max_requests = 8;
inline constexpr std::size_t session_probe_max_prompt = 2048;

inline void validate_session_probe_request(const SessionRequest& request) {
    if (request.op != SessionOp::save && request.op != SessionOp::reuse)
        throw std::runtime_error("--session-probe accepts only save and reuse requests");
    if (request.max_tokens < 2 || request.max_tokens > 64)
        throw std::runtime_error("--session-probe requires max_tokens between 2 and 64");
}

inline void validate_session_probe_prompt(std::size_t tokens) {
    if (tokens > session_probe_max_prompt)
        throw std::runtime_error("--session-probe prompt exceeds 2048 tokens");
}

struct ProbeWindow {
    static constexpr int layers = 40, embedding = 2048, ranks = 8;
    static constexpr int max_width = generation_detail::verifier_width;

    std::int64_t pos = -1;
    int width = 0;
    std::array<std::uint64_t, layers> activations{};
    std::array<std::uint16_t, layers * max_width * ranks> routes{};

    std::span<const std::uint16_t> layer_routes(int layer) const {
        return std::span(routes).subspan(layer * width * ranks, width * ranks);
    }

    void begin(std::int64_t position, int count) noexcept {
        pos = position;
        width = count;
        next_layer_ = 0;
    }

    // Called after the SDK's full mapped publication and before dispatch can
    // release its flags. Read only the first published FP32 token row.
    void activation(std::int64_t layer, std::int64_t count, std::int64_t k, const float* x) noexcept {
        static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == sizeof(std::uint32_t));
        if (next_layer_ < 0) return;
        if (layer != next_layer_ || layer >= layers || count != width || k != ranks || !x) {
            next_layer_ = -1;
            return;
        }
        // FNV-1a, in canonical little-endian bit order (including signed zero).
        std::uint64_t hash = 14695981039346656037ull;
        for (int i = 0; i < embedding; ++i) {
            const auto bits = std::bit_cast<std::uint32_t>(x[i]);
            if ((bits & 0x7f800000u) == 0x7f800000u) {
                next_layer_ = -1;
                return;
            }
            for (unsigned shift = 0; shift < 32; shift += 8)
                hash = (hash ^ ((bits >> shift) & 0xffu)) * 1099511628211ull;
        }
        activations[layer] = hash;
        ++next_layer_;
    }

    void finish(std::span<const std::uint16_t> words) {
        if (next_layer_ != layers || words.size() != static_cast<std::size_t>(layers * width * ranks))
            throw std::runtime_error("invalid or incomplete session probe window");
        std::ranges::copy(words, routes.begin());
    }

private:
    int next_layer_ = -1;
};

struct ProbeScore {
    int id;
    float score;
};
using ProbeTop = std::array<ProbeScore, 2>;

inline ProbeTop session_probe_top(std::span<const float> logits, int actual) {
    if (logits.size() < 2 || logits.size() > vocabulary_size)
        throw std::runtime_error("invalid session probe logit row");
    ProbeTop top{{{-1, -std::numeric_limits<float>::infinity()},
                  {-1, -std::numeric_limits<float>::infinity()}}};
    for (int id = 0; id < static_cast<int>(logits.size()); ++id) {
        const float score = logits[id];
        if (!std::isfinite(score)) throw std::runtime_error("nonfinite session probe logits");
        // Increasing token IDs plus strict comparison match the verifier's
        // lower-ID tie break, including a tie between the two signs of zero.
        if (score > top[0].score) {
            top[1] = top[0];
            top[0] = {id, score};
        } else if (score > top[1].score) {
            top[1] = {id, score};
        }
    }
    if (top[0].id != actual) throw std::runtime_error("session probe top score disagrees with verifier pick");
    return top;
}

// One collector, reused serially across the guarded diagnostic batch. It never
// retains input tokens, raw activations, or more than one logit row.
class SessionProbe {
public:
    void begin(const SessionRequest& request, std::size_t prompt) {
        validate_session_probe_request(request);
        validate_session_probe_prompt(prompt);
        cut_ = request.cut;
        prompt_ = static_cast<std::int64_t>(prompt);
        for (auto& window : windows_) window.width = 0;
        final_window_ = -1;
        top_.reset();
    }

    ProbeWindow* watch(std::int64_t pos, int width) {
        if (pos < 0 || pos >= max_context || width < 1 || width > ProbeWindow::max_width)
            throw std::runtime_error("invalid session probe window geometry");
        if (!first().width) watched_ = first_slot;
        else if (pos == cut_) watched_ = suffix_slot;
        else if (pos + width >= prompt_) watched_ = tail_slot;
        else return nullptr;
        auto& window = windows_[watched_];
        window.begin(pos, width);
        return &window;
    }

    template<class CopyLogits>
    void observe(std::span<const std::uint16_t> routes, int pick, const CopyLogits& copy_logits) {
        auto& window = windows_[watched_];
        window.finish(routes);
        if (window.pos + window.width < prompt_) return;

        final_window_ = watched_;
        final_pick_ = pick;
        // A stop decision is not emitted. Preserve the previous visible pick
        // (or null for an immediate stop) rather than reporting its stop score.
        if (generation_detail::stop_token(pick)) return;
        if (!logits_) logits_ = std::make_unique_for_overwrite<float[]>(vocabulary_size);
        const auto row = std::span(logits_.get(), static_cast<std::size_t>(vocabulary_size));
        if (!copy_logits(window.width - 1, row.data()))
            throw std::runtime_error("cannot copy session probe logits");
        top_ = session_probe_top(row, pick);
    }

    void finish(std::int64_t committed, std::size_t reused, const Completion& completion) {
        const int visible = completion.ids.empty() ? -1 : completion.ids.back();
        const int final_pick = completion.finish_reason == "stop" ? completion.stop_id : visible;
        if (!first().width || first().pos != static_cast<std::int64_t>(reused) ||
            !suffix().width || suffix().pos != cut_ || final_window_ < 0 ||
            final().pos + final().width != committed ||
            (visible < 0 ? top_.has_value() : !top_ || (*top_)[0].id != visible) || final_pick_ != final_pick)
            throw std::runtime_error("session probe disagrees with committed generation");
        committed_ = committed;
    }

    std::int64_t committed() const { return committed_; }
    const ProbeWindow& first() const { return windows_[first_slot]; }
    const ProbeWindow& suffix() const { return first().pos == cut_ ? first() : windows_[suffix_slot]; }
    const ProbeWindow& final() const { return windows_[final_window_]; }
    const std::optional<ProbeTop>& top() const { return top_; }

private:
    enum { first_slot, suffix_slot, tail_slot };
    std::unique_ptr<float[]> logits_;
    std::array<ProbeWindow, 3> windows_;
    std::optional<ProbeTop> top_;
    std::int64_t cut_ = 0, prompt_ = 0, committed_ = 0;
    int watched_ = first_slot, final_window_ = -1, final_pick_ = -1;
};

} // namespace infer
