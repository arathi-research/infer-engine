#pragma once

#include "deep256_checkpoint.hpp"
#include <strata/core/conversation_snapshot.hpp>
#include <strata/core/mtp.hpp>
#include <span>

namespace replay31 {

// Fresh, exclusive worker. Bindings come from the loaded runtime and the
// actual prefill, not from the image. Keep allocations and environment stable,
// and stop all producers (including host submitters) for this call.
struct NativeSession {
    const Key& binding;
    const strata::core::ModelGeometry& geometry;
    strata::core::SessionState& session;
    const strata::core::MtpDrafter& mtp;
    std::span<const int32_t> request;  // full branch B, including draft lookahead
    int64_t& next;  // driver's committed position; Strata has no session cursor
    int64_t& draft_end;  // end of the contiguous draft KV actually materialized
    int32_t draft_lookahead;  // last next_tokens entry consumed by successful draft_kv/prefill
};

struct ImageLimits {
    size_t per_image;
    size_t combined;  // available snapshot bytes after runtime and safety reserves
};

enum class SplitMode { capture, restore };

// Pass the frozen key by move, the trusted fixture's complete branch-B IDs
// (independent of the driver's request), and an empty evidence slot. S captures
// only; R also poisons and restores the same session, then captures read-back.
// Only fully resident identity pages, plain INT8 draft and synchronous host
// images are supported. A mismatch returns its location; other failures throw.
// On either failure both cursors are -1: discard the session and stop the worker.
// Evidence, if populated, is the immutable pre-reset image.
[[nodiscard]] std::optional<Difference> native_split(
    SplitMode mode, Key frozen, std::span<const int32_t> frozen_request, const NativeSession& native,
    const strata::core::ConversationView& live, ImageLimits limits, std::optional<Checkpoint>& evidence);

} // namespace replay31
