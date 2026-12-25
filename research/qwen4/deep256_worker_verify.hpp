#pragma once

#include "deep256_worker.hpp"
#include "deep256_worker_io.hpp"
#include <strata/kernels/fused_gr.hpp>
#include <strata/kernels/qsa.hpp>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

namespace replay31 {
namespace verify_detail {

constexpr int max_rows = 12;
constexpr int64_t prompt = 20'050;
inline constexpr auto& geometry = strata::core::kCompiledGeometry;

// One serial verifier. A graph may already exist when the request is armed.
// Track the dispatch recorded into each executable, not the most recently
// captured T's mutable head_bitplane_used_ flag. No observations at capture.
enum class Head { unsupported, logits, reduction };
struct Graph {
    cudaGraphExec_t exec;
    Head head;
};
inline Graph graphs[2][2][max_rows + 1]{};
inline int32_t anchor = -1;
inline bool complete = false;

inline bool pending() noexcept { return !complete && observing(); }

inline bool fail(std::string& err) {
    observer_failed();
    err = "replay verifier observation failed";
    return false;
}

inline void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid verifier observation");
}

inline void copy(void* dst, const void* src, size_t bytes) {
    require(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
}

inline std::string digest(const void* device, size_t bytes) {
    auto host = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    copy(host.get(), device, bytes);
    return sha256(host.get(), bytes);
}

inline std::string reduction(const uint8_t* xq, int rows) {
    // vhead_bitplane.cu reads the low half (scale) and 32 signed codes
    // per Q81Block, not the high half (sum). xq_ holds only the last chunk.
    require(rows <= strata::kernels::kFusedGrMaxT);
    constexpr size_t stride = 36, active = 34;
    const size_t blocks = rows * (geometry.n_embd / 32);
    auto host = std::make_unique_for_overwrite<uint8_t[]>(blocks * active);
    require(cudaMemcpy2D(host.get(), active, xq, stride, 2, blocks, cudaMemcpyDeviceToHost) == cudaSuccess);
    require(cudaMemcpy2D(host.get() + 2, active, xq + 4, stride, 32, blocks, cudaMemcpyDeviceToHost) == cudaSuccess);
    return sha256(host.get(), blocks * active);
}

inline std::string ids(std::span<const int32_t> values) {
    std::string result = "[";
    for (int32_t id : values) {
        if (result.size() > 1) result += ',';
        result += std::to_string(id);
    }
    return result + ']';
}

inline void observe(Head path, int rows, int64_t position,
                    const int32_t* tokens, const int32_t* selected, const int32_t* tok,
                    const int32_t* step, const int32_t* pos, int capacity, const float* emb, const float* ple,
                    const float* residual, const float* logits, const uint8_t* xq) {
    using namespace strata::kernels;
    const bool suffix = anchor < 0;
    require(suffix ? position == prompt - 1 && rows == 1 && tokens[0] == input().ids.back()
                   : position == prompt && tokens[0] == anchor);

    // The device token and step arrays are the graph's actual inputs. emb_
    // and ple_ retain all active gathered rows; R_ no longer holds the input.
    static_assert(sizeof(float) == sizeof(int32_t));
    const size_t prefix = rows * (1 + kStepCount);
    const size_t positions = suffix ? 0 : rows * (geometry.n_head + geometry.n_head_kv + geometry.idx_q_heads);
    const size_t elements = suffix ? 0 : rows * geometry.n_embd;
    const size_t words = prefix + positions + 2 * elements;
    auto host = std::make_unique_for_overwrite<int32_t[]>(words);
    copy(host.get(), tok, rows * sizeof(int32_t));
    copy(host.get() + rows, step, rows * kStepCount * sizeof(int32_t));
    for (int t = 0; t < rows; ++t) {
        require(host[t] == tokens[t] && tokens[t] >= 0 && tokens[t] < geometry.n_vocab &&
                host[rows + t * kStepCount + kStepPos] == position + t &&
                selected[t] >= 0 && selected[t] < geometry.n_vocab);
    }
    if (suffix) {
        write_private("suffix.sha256", digest(residual, geometry.hc_dim() * sizeof(float)));
        anchor = selected[0];
        return;
    }
    // Each RoPE input group is capacity-strided. Never include the tail
    // reserved for wider graphs, even though the graph staged it too.
    auto* dst = host.get() + prefix;
    for (auto heads : {geometry.n_head, geometry.n_head_kv, geometry.idx_q_heads}) {
        copy(dst, pos, rows * heads * sizeof(int32_t));
        pos += capacity * heads;
        dst += rows * heads;
    }
    copy(dst, emb, elements * sizeof(float));
    copy(dst + elements, ple, elements * sizeof(float));
    const auto inputs = sha256(host.get(), words * sizeof(int32_t));
    const bool full = path == Head::logits;
    const auto head = full ? digest(logits, rows * geometry.n_vocab * sizeof(float)) : reduction(xq, rows);
    const auto n = static_cast<size_t>(rows);
    write_private("window.json", "{\"position\":" + std::to_string(position) +
                  ",\"proposals\":" + ids({tokens + 1, n - 1}) + ",\"input\":\"" + inputs +
                  "\",\"selected\":" + ids({selected, n}) + (full ? ",\"logits\":\"" : ",\"reduction\":\"") + head + "\"}");
    complete = true;
}

} // namespace verify_detail

inline bool verified_anchor(int32_t emitted_first) noexcept {
    return verify_detail::complete && emitted_first == verify_detail::anchor;
}

} // namespace replay31
