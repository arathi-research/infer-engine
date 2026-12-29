#pragma once

#include "config.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace infer {

// run(tokens, position, outputs) must execute one verifier window and commit it.
// Outputs are the greedy successor of each input token, not the inputs themselves.
template <class Run>
Completion drive_generation(std::span<const std::int32_t> prompt, int max_tokens,
                            int context, Run&& run) {
    if (context <= 0 || context > max_context || prompt.empty() ||
        prompt.size() >= static_cast<std::size_t>(context) || max_tokens <= 0)
        throw std::runtime_error("invalid prompt, context, or generation limit");
    for (auto id : prompt)
        if (id < 0 || id >= vocabulary_size)
            throw std::runtime_error("prompt token outside vocabulary");

    const int limit = std::min(max_tokens, context - static_cast<int>(prompt.size()));
    Completion result;
    result.finish_reason = limit < max_tokens ? "context" : "length";
    std::array<std::int32_t, 8> out{};
    std::size_t position = 0;
    while (position < prompt.size()) {
        const auto count = std::min(out.size(), prompt.size() - position);
        run(prompt.subspan(position, count), static_cast<std::int64_t>(position),
            std::span<std::int32_t>(out.data(), count));
        position += count;
    }
    auto next = out[(prompt.size() - 1) % out.size()];
    for (int i = 0; i < limit; ++i) {
        if (next < 0 || next >= vocabulary_size)
            throw std::runtime_error("generated token outside vocabulary");
        if (next == end_of_text || next == end_of_turn) {
            result.finish_reason = "stop";
            result.stop_id = next;
            break;
        }
        result.ids.push_back(next);
        if (i + 1 == limit) break;
        const std::int32_t token = next;
        run(std::span<const std::int32_t>(&token, 1), static_cast<std::int64_t>(position),
            std::span<std::int32_t>(out.data(), 1));
        ++position;
        next = out[0];
    }
    return result;
}

}  // namespace infer
