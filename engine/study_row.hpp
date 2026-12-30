#pragma once

#include "generation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <iterator>
#include <limits>

namespace infer::study_detail {

inline constexpr std::size_t route_layers = 40;
inline constexpr std::size_t route_experts = 256;
inline constexpr std::size_t route_ranks = 8;
inline constexpr std::size_t route_words = route_layers * route_ranks;
inline constexpr std::size_t route_chars = route_words * 4;
inline constexpr char hex[] = "0123456789abcdef";

// The verifier hook publishes layer -> token -> rank. Select just one token,
// keeping its layer and rank order and writing the low byte of each word first.
inline void append_route_row(std::string& out, std::span<const std::uint16_t> window,
                             std::size_t width, std::size_t row, bool has_residency) {
    if (width > generation_detail::verifier_width || row >= width || window.size() != width * route_words)
        throw std::runtime_error("invalid study route window");
    std::array<char, route_chars> encoded;
    auto* dst = encoded.data();
    for (std::size_t layer = 0; layer < route_layers; ++layer) {
        std::bitset<route_experts> seen;
        for (auto word : window.subspan((layer * width + row) * route_ranks, route_ranks)) {
            auto expert = word & 255;
            auto resident = word >> 8;
            if (resident > 1 || (resident && !has_residency) || seen[expert])
                throw std::runtime_error("invalid study expert route");
            seen.set(expert);
            *dst++ = hex[expert >> 4];
            *dst++ = hex[expert & 15];
            *dst++ = '0';
            *dst++ = hex[resident];
        }
    }
    out.append(encoded.data(), encoded.size());
}

inline void validate_logits(std::span<const float> row, std::int32_t pick) {
    if (row.size() != vocabulary_size || !generation_detail::valid_token(pick))
        throw std::runtime_error("invalid study logit row geometry or pick");
    std::int32_t best = 0;
    for (std::int32_t i = 0; i < vocabulary_size; ++i) {
        if (!std::isfinite(row[i])) throw std::runtime_error("nonfinite study logits");
        if (row[i] > row[best]) best = i;  // Native greedy resolves ties to the lowest ID.
    }
    if (best != pick) throw std::runtime_error("study logit argmax disagrees with verifier pick");
}

// The mutable row is no longer needed as floats after this conversion.
inline std::span<const std::byte> little_endian_logits(std::span<float> row) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);
    auto bytes = std::as_writable_bytes(row);
    if constexpr (std::endian::native == std::endian::big)
        for (std::size_t i = 0; i < bytes.size(); i += sizeof(float))
            std::ranges::reverse(bytes.subspan(i, sizeof(float)));
    return bytes;
}

inline void validate_fence(const Completion& result, std::span<const std::int32_t> picks,
                           std::int64_t prompt, std::int64_t position, int limit,
                           std::int64_t committed, std::int32_t pending) {
    if (picks.empty() || committed != position || committed - prompt + 1 != std::ssize(picks))
        throw std::runtime_error("study fence does not cover the observed windows");
    const auto last = picks.back();
    const auto stopped = generation_detail::stop_token(last);
    const auto ids = picks.first(picks.size() - stopped);
    if (!std::ranges::equal(result.ids, ids) || (stopped
            ? result.finish_reason != "stop" || result.stop_id != last || pending != -1
            : (result.finish_reason != "length" && result.finish_reason != "context") ||
              result.stop_id != -1 || pending != last || std::ssize(picks) != limit))
        throw std::runtime_error("study fence disagrees with observed picks");
}

}  // namespace infer::study_detail
