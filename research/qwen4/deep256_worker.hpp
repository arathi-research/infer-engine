#pragma once

#include "deep256_native.hpp"
#include <memory>
#include <string_view>

namespace replay31 {

// A nonnegative result exits main before any engine initialization.
int startup(int argc, char** argv) noexcept;
bool observing() noexcept;
void observer_failed() noexcept;
bool failed() noexcept;

// One serial request, no reuse even after rejection or a failed observation.
class Worker {
public:
    static constexpr int64_t split = 20'017;
    static constexpr int64_t cap = 64;
    bool begin(std::span<const int64_t> ids) noexcept;
    bool needs_split() const noexcept { return segmented_ && !split_done_; }
    bool select_windows(int64_t start, int64_t end, bool native);
    bool sample_prefill(int64_t start, int64_t rows, const float* residual) noexcept;
    bool drafted(int64_t start, int64_t rows, const int32_t* next_tokens, bool windows) noexcept;
    bool boundary(int64_t& at, const strata::core::ModelGeometry& geometry,
                  strata::core::SessionState& session, const strata::core::MtpDrafter& mtp,
                  const std::vector<strata::core::ConversationImageKey>& images,
                  const std::vector<strata::core::ConversationCheckpoint>& checks, bool cvec) noexcept;
    void emit(int32_t token) noexcept { emitted_[count_++] = token; } // GEN is capped at cap
    bool complete(int64_t produced, std::string_view finish) noexcept;

private:
    std::vector<int32_t> request_;
    bool segmented_ = false, split_done_ = false;
    bool track_tail_ = false, native_windows_ = false, actual_windows_ = false;
    std::array<int, 32> widths_{};
    size_t chunks_ = 0;
    std::unique_ptr<float[]> samples_;
    int64_t sampled_ = 0;
    int64_t draft_end_ = 0;
    int32_t lookahead_ = -1;
    std::array<int32_t, cap> emitted_{};
    int64_t count_ = 0;
};

} // namespace replay31
