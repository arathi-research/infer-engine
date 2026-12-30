#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infer {
enum class SessionOp { split, save, restore, reuse, append, reset, replay };

struct SessionRequest {
    SessionOp op;
    std::string owner, workspace, revision, share, branch, prompt;
    std::uint64_t generation;
    int cut, max_tokens;
};

// Parses an entire batch or throws std::runtime_error. Append extends the
// immediately preceding request's private conversation in exactly the same scope.
// Replay independently reconstructs a reset immediately preceding it in that scope.
std::vector<SessionRequest> session_requests(std::string_view json);
} // namespace infer
