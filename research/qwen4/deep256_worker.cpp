#include "deep256_worker.hpp"
#include "deep256_worker_io.hpp"
#include "deep256_worker_state.hpp"
#include "deep256_worker_verify.hpp"

#include <strata/core/conversation_memory.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace replay31 {
namespace {
using namespace strata::core;

// Only the serial serve loop runs the verifier. During engine startup and
// short teacher-forced suffix windows it must not collect decode evidence.
bool armed = false, fault = false;
constexpr int64_t last_prompt = 20'049;
constexpr int64_t sample_rows = last_prompt - Worker::split + 1;
constexpr int64_t row_words = verify_detail::geometry.hc_dim();
static_assert(row_words > 0);

Key binding(const ModelGeometry& g, const SessionState& s, std::span<const int32_t> ids, int32_t next) {
    const auto& f = input();
    return {f.worker, f.recipe, f.recipe, f.render, "k8v4", 1, s.layer_lo, s.layer_hi,
            {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
             g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
             g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
             g.hc, g.hc_lr, g.n_expert, g.n_ff},
            {ids.begin(), ids.begin() + Worker::split}, next};
}

void record(const Difference& d) {
    write_private("difference.json", "{\"component\":\"" + d.component + "\",\"layer\":" + std::to_string(d.layer) +
                  ",\"position\":" + std::to_string(d.position) + ",\"byte\":" + std::to_string(d.byte) + "}");
}
} // namespace

int startup(int argc, char** argv) noexcept {
    try {
        const auto& f = input();
        if (argc == 2 && std::string_view(argv[1]) == "--replay31-check") {
            std::printf("replay31 ready %s\n", f.arm.c_str());
            return 0;
        }
        if (argc < 2 || std::string_view(argv[1]) != "--serve") return 2;
        for (int i = 2; i < argc; ++i)
            if (std::string_view(argv[i]) == "--replay31-check" || std::string_view(argv[i]) == "--serve") return 2;
        for (const char* flag : {"STRATA_FOLLOW", "STRATA_FOLLOW_DIR", "STRATA_FOLLOW_LOGPOS",
                                 "STRATA_DUMP_TOKENS_DIR", "STRATA_DUMP_FIRST_LOGITS", "STRATA_LOGPOS",
                                 "STRATA_CKPT_REREAD", "STRATA_PIPELINE_SWITCH"})
            if (std::getenv(flag)) return 2;
        return -1;
    } catch (const std::exception&) {
        std::fputs("replay31: invalid private input\n", stderr);
        return 2;
    }
}

bool observing() noexcept { return armed; }
void observer_failed() noexcept { armed = false; fault = true; }
bool failed() noexcept { return fault; }

bool Worker::begin(std::span<const int64_t> ids) noexcept {
    try {
        if (!request_.empty() || ids.size() != last_prompt + 1 || !std::ranges::equal(ids, input().ids)) return false;
        // Narrow only after exact comparison. Keep the driver's actual sequence
        // independent from the frozen IDs passed to native_split.
        request_.assign(ids.begin(), ids.end());
        segmented_ = segmented();
        if (input().arm.front() == 'P')
            samples_ = std::make_unique_for_overwrite<float[]>(sample_rows * row_words);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool Worker::select_windows(int64_t start, int64_t end, bool native) {
    if (!split_done_ || start != split || end != last_prompt) return native;
    const char arm = input().arm.front();
    if (arm != 'D' && arm != 'W' && arm != 'B' && !samples_) return native;
    track_tail_ = true;
    native_windows_ = native;
    return arm == 'D' ? native : arm == 'W';
}

// on_chunk has synchronized the prefill stream. Read the completed trunk
// rows before the drafter runs, then hash off the critical path at completion.
bool Worker::sample_prefill(int64_t start, int64_t rows, const float* residual) noexcept {
    if (!samples_) return true;
    const auto end = start + rows;
    if (end < split) return true;
    const auto first = split - 1 + sampled_;
    if (start != draft_end_ || start > first || end <= first ||
        end != (sampled_ == 0 ? split : last_prompt)) return false;
    const auto words = (end - first) * row_words;
    if (cudaMemcpy(samples_.get() + sampled_ * row_words, residual + (first - start) * row_words,
                   words * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    sampled_ += end - first;
    return true;
}

bool Worker::drafted(int64_t start, int64_t rows, const int32_t* next_tokens, bool windows) noexcept {
    const int64_t limit = needs_split() ? split : last_prompt;
    if (start != draft_end_ || rows <= 0 || rows > limit - start ||
        !std::equal(next_tokens, next_tokens + rows, request_.begin() + start + 1)) {
        observer_failed();
        return false;
    }
    // Record completed callbacks, not the requested dispatch. Contiguous
    // nonempty chunks in the validated 32-cell tail bound the array.
    if (track_tail_) {
        if (chunks_ && windows != actual_windows_) {
            observer_failed();
            return false;
        }
        actual_windows_ = windows;
        widths_[chunks_++] = static_cast<int>(rows);
    }
    draft_end_ += rows;
    lookahead_ = next_tokens[rows - 1];
    return true;
}

bool Worker::boundary(int64_t& at, const ModelGeometry& g, SessionState& session, const MtpDrafter& mtp,
                      const std::vector<ConversationImageKey>& images,
                      const std::vector<ConversationCheckpoint>& checks, bool cvec) noexcept {
    try {
        if (fault || at != draft_end_ || !checks.empty() || !images.empty() || !cvec) return false;
        if (!needs_split()) {
            if (at != last_prompt || lookahead_ != request_.back()) return false;
            armed = true;
            return true;
        }
        if (at != split || lookahead_ != request_[split]) return false;
        // T follows the same two read segments without a snapshot, host
        // memory probe, extra device fence or capture file.
        if (!captures()) {
            split_done_ = true;
            return true;
        }
        const auto memory = sample_host_memory();
        constexpr size_t floor = 8ull << 30;
        if (!memory || memory->available <= floor) return false;
        const ImageLimits limits{512ull << 20, std::min<size_t>(1ull << 30, memory->available - floor)};
        const auto& f = input();
        const Key live = binding(g, session, request_, lookahead_);
        const NativeSession native{live, g, session, mtp, request_, at, draft_end_, lookahead_};
        std::optional<Checkpoint> evidence;
        const auto difference = native_split(f.arm == "R" ? SplitMode::restore : SplitMode::capture,
            binding(g, session, f.ids, f.ids[split]), f.ids, native, {live.ids, images, checks, cvec}, limits, evidence);
        write_capture(evidence.value().get(live, limits.per_image));
        if (difference) {
            record(*difference);
            return false;
        }
        split_done_ = true;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool Worker::complete(int64_t produced, std::string_view finish) noexcept {
    if (!armed || produced != count_ || !count_ ||
        !(finish == "stop" || (finish == "length" && produced == cap))) return false;
    armed = false;
    try {
        std::string json = "{\"emitted\":[";
        for (int64_t i = 0; i < count_; ++i) {
            if (i) json += ',';
            json += std::to_string(emitted_[i]);
        }
        json += "],\"finish\":\"";
        json += finish;
        json += '"';
        if (track_tail_) {
            json += ",\"route\":{\"native\":\"";
            json += native_windows_ ? "windows" : "batch";
            json += "\",\"path\":\"";
            json += actual_windows_ ? "windows" : "batch";
            json += "\",\"widths\":[";
            for (size_t i = 0; i < chunks_; ++i) {
                if (i) json += ',';
                json += std::to_string(widths_[i]);
            }
            json += "]}";
        }
        if (samples_) {
            if (sampled_ != sample_rows) return false;
            json += ",\"residuals\":[";
            for (int64_t i = 0; i < sample_rows; ++i) {
                if (i) json += ',';
                json += '"' + sha256(samples_.get() + i * row_words, row_words * sizeof(float)) + '"';
            }
            json += ']';
        }
        json += '}';
        write_private("completion.json", json);
        return verified_anchor(emitted_[0]);
    } catch (const std::exception&) {
        return false;
    }
}

} // namespace replay31
