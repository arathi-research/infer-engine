#include "prefill.hpp"

#include "experts.hpp"
#include "model.hpp"

#include <strata/core/expert_cache.hpp>
#include <strata/core/session.hpp>
#include <strata/core/sm120_series.hpp>
#include <strata/prefill/kva.hpp>
#include <strata/prefill/prefill.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace infer {
namespace core = strata::core;
namespace sdk = strata::prefill;
namespace {

constexpr std::int64_t chunk_cap = 2048;
constexpr std::uint64_t mib = 1ull << 20;
constexpr std::uint64_t device_floor = 1536 * mib;
constexpr std::uint64_t allocator_margin = 64 * mib;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t device_free() {
    std::size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total), "batched prefill VRAM query");
    return free;
}

void check_mode(const core::ModelGeometry& g, const core::SessionState& ss) {
    if (g.n_layers != 40 || g.n_expert != 256 || g.n_expert_used != 8 || ss.k != g.n_expert_used ||
        ss.layer_lo != 0 || ss.layer_hi != g.n_layers || !ss.ple.ready() || ss.ple.hist != ss.ple_hist ||
        ss.qsa_primary() != 0 || ss.qsa_alloc == 0) {
        throw std::runtime_error("batched prefill requires the full Q4_LITE session with PLE");
    }
    for (std::int64_t q = 0; q < ss.qsa_alloc; ++q) {
        const auto& state = ss.qsa_states[q];
        if (state.kv_mode != 0 || state.kv_elastic >= 0 || !state.kv_hybrid)
            throw std::runtime_error("batched prefill requires resident K8V4");
    }

    const auto& kva = sdk::kva_config();
    if (kva.on || kva.capture || strata::prefill_layer_major_resolve(
                                     std::getenv("STRATA_PREFILL_LAYER_MAJOR"), false, 1)) {
        throw std::runtime_error("batched prefill requires the exact chunk-major prompt path");
    }
    const char* share = std::getenv("STRATA_PREFILL_CPU_SHARE");
    if (sdk::Prefill::cpu_share_balancing() || (share && std::atof(share) > 0.0))
        throw std::runtime_error("batched prefill does not support a CPU expert share");
}

}  // namespace

PrefillStats BatchedPrefill::run(std::span<const std::int32_t> tokens, std::int64_t position) {
    auto& ss = model_.session();
    const auto& g = model_.geometry();
    if (position != 0 || ss.ple_prev[0] != -1 || ss.ple_prev[1] != -1 || tokens.empty() ||
        tokens.size() >= static_cast<std::size_t>(ss.max_cells)) {
        throw std::runtime_error("batched prefill requires a fresh, nonempty prefix with room for the final token");
    }
    check_mode(g, ss);
    const auto binding = experts_.prefill_binding();

    int device = -1;
    cuda_check(cudaGetDevice(&device), "batched prefill CUDA device");
    if (device != binding.device)
        throw std::runtime_error("batched prefill requires the verifier's CUDA device to be current");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, device), "batched prefill CUDA device properties");
    if (prop.major != 8 || prop.minor != 6)
        throw std::runtime_error("batched prefill requires CUDA SM86");
    if (binding.cache && sdk::Prefill::slot_guard_bytes() > static_cast<std::uint64_t>(binding.cache->slot_guard()))
        throw std::runtime_error("batched prefill cache does not have the requested MMQ slot guards");

    const auto count = static_cast<std::int64_t>(tokens.size());
    const auto chunk = std::min(count, chunk_cap);
    const auto need = sdk::Prefill::bytes_needed_owned(g, ss, chunk);
    const auto free = device_free();
    if (free < device_floor + allocator_margin || need > free - device_floor - allocator_margin)
        throw std::runtime_error("insufficient free VRAM for owned batched prefill scratch");

    // The pinned SDK takes int64_t IDs. Widen them once so its PLE gather can
    // overlap successive chunks. No lending, peer, CPU pool, or draft callbacks.
    const std::vector<std::int64_t> wide_tokens(tokens.begin(), tokens.end());
    sdk::Prefill prefill;
    std::string err;
    if (!prefill.init(model_.weights(), g, ss, binding.source, binding.cache, binding.residency, chunk,
                      binding.stream, err)) {
        throw std::runtime_error("batched prefill init: " + err);
    }
    cuda_check(cudaGetLastError(), "batched prefill init");
    if (device_free() < device_floor)
        throw std::runtime_error("batched prefill initialization breached the free VRAM floor");

    if (!prefill.run(wide_tokens.data(), count, position, err))
        throw std::runtime_error("batched prefill run: " + err);
    // Runtime has already waited for earlier work and fenced its session reset.
    // The compute stream is the verifier's; idle also fences the SDK copy streams.
    if (!prefill.idle(err)) throw std::runtime_error("batched prefill fence: " + err);
    cuda_check(cudaGetLastError(), "batched prefill fence");
    if (device_free() < device_floor)
        throw std::runtime_error("batched prefill run breached the free VRAM floor");

    const auto& stats = prefill.stats();
    const auto previous = tokens.size() == 1 ? -1 : tokens[tokens.size() - 2];
    if (stats.tokens != count || stats.chunks != (count + chunk - 1) / chunk ||
        ss.ple_prev[0] != previous || ss.ple_prev[1] != tokens.back()) {
        throw std::runtime_error("batched prefill did not complete the entire prefix and advance PLE");
    }
    if (stats.experts_cpu != 0 || stats.cpu_share_readings != 0 || stats.experts_resident < 0 ||
        stats.experts_streamed < 0 || (!binding.cache && stats.experts_resident != 0) ||
        (!stats.experts_resident && !stats.experts_streamed)) {
        throw std::runtime_error("batched prefill reported invalid GPU expert statistics");
    }
    // Prefill destroys its own scratch before the caller runs the final token.
    return {stats.tokens, stats.chunks, stats.experts_resident, stats.experts_streamed,
            stats.experts_cpu, stats.cpu_share_readings};
}

}  // namespace infer
