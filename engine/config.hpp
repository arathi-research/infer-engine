#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace infer {

inline constexpr int max_context = 262144;
inline constexpr int vocabulary_size = 248320;
inline constexpr int end_of_text = 248044;
inline constexpr int end_of_turn = 248046;

enum class SessionGdn { off, host, device };

struct Config {
    std::string pack;
    std::string native;
    std::string ple_gguf;
    int context = max_context;
    int workers = 13;
    int expert_slots = 4096;
    bool batched_prefill = false;
    bool auto_expert_slots = false;
    std::size_t session_cache_bytes = 0;
    SessionGdn session_gdn = SessionGdn::off;
    bool session_first = false;
    bool session_probe = false;
};

struct Completion {
    std::vector<std::int32_t> ids;
    std::string finish_reason;
    int stop_id = -1;
};

}  // namespace infer
