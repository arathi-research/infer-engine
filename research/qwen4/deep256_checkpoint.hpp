#pragma once

#include <strata/core/conversation_cache.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace replay31 {

struct Key {
    std::string owner, model, draft, render, layout;
    uint64_t generation = 0;
    int64_t layer_lo = 0, layer_hi = 0;
    std::array<int64_t, 18> geometry{};
    std::vector<int32_t> ids;
    int32_t draft_next = -1; // MTP's last prefill cell also consumes the following token.

    bool operator==(const Key&) const = default;
};

// Native admission before capture allocation. Requires the complete q4_lite geometry.
void validate_key(const Key& key);

struct Difference {
    std::string component;
    int64_t layer;    // trunk index, layer_hi for the draft, -1 for global PLE
    size_t position;  // cell or block start; prefix length for running state
    size_t byte;      // within the component at that position, heads concatenated
};

// Synchronized, host-only prefill images of the same text history. Structural
// incompatibility throws std::invalid_argument, not a model-value divergence.
std::optional<Difference> compare(const strata::core::SavedConversation& before,
                                  const strata::core::SavedConversation& after);

// One exclusively owned capture, no prefix reuse. The caller must join producers
// and relinquish all writable aliases. The limit covers retained image allocations.
class Checkpoint {
public:
    Checkpoint(Key key, strata::core::SavedConversation&& image, size_t limit);
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;
    const strata::core::SavedConversation& get(const Key& key, size_t limit) const;

private:
    const Key key_;
    const strata::core::SavedConversation image_;
};

} // namespace replay31
