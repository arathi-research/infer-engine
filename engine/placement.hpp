#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace strata::core { struct VerifyHits; }

namespace infer {
struct Config;
class Model;

inline constexpr int static_placement_slot_cap = 9350;
inline constexpr int static_placement_workers = 13;
inline constexpr std::uint64_t placement_mib = 1ull << 20;
inline constexpr std::uint64_t placement_vram_floor = 1536 * placement_mib;
inline constexpr std::uint64_t placement_vram_target = 2048 * placement_mib;
inline constexpr std::uint64_t placement_host_floor = 8192 * placement_mib;
inline constexpr std::uint64_t placement_cuda_page = 2 * placement_mib;

// Net of device and host allocations already owned by Model. Pinned/mapped
// host buffers are charged to RAM, not counted again as device buffers.
struct PlacementCost {
    std::uint64_t device = 0;
    std::uint64_t pinned = 0;
    std::uint64_t pageable = 0;
};

struct PlacementInputs {
    std::uint64_t device_free = 0;
    std::uint64_t host_available = 0;
    std::uint64_t slot_bytes = 0;    // ExpertCache::open's uniform stride, not sized-slot alignment
    std::uint64_t ranked_pairs = 0;  // usable pairs, not the profile header's nominal slot count
    PlacementCost experts;          // excluding the slot slab
    PlacementCost verifier;
    PlacementCost graphs;           // lazy capture, upload and launch resources
    PlacementCost prefill;          // peak owned scratch, zero for verifier-only prefill
};

enum class PlacementReject { none, empty_profile, insufficient_ranks, invalid_stride, overflow, host_headroom, device_headroom };

struct PlacementBudget {
    PlacementReject reject = PlacementReject::none;
    int slots = 0;
    std::uint64_t cache_bytes = 0;
    std::uint64_t cache_charge = 0;  // one rounded CUDA allocation, not one allocation per expert
    std::uint64_t minimum_device_free = 0;  // fixed outstanding costs + target, before cache
    std::uint64_t minimum_host_available = 0;
    std::uint64_t projected_device_free = 0;
    explicit constexpr operator bool() const noexcept { return slots > 0; }
};

namespace placement_detail {
constexpr bool add(std::uint64_t& total, std::uint64_t bytes) noexcept {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - total) return false;
    total += bytes;
    return true;
}

constexpr bool charge(std::uint64_t& device, std::uint64_t& host, const PlacementCost& cost) noexcept {
    return add(device, cost.device) && add(host, cost.pinned) && add(host, cost.pageable);
}
}  // namespace placement_detail

// Zero selects the largest safe ranked prefix. A fixed comparison must fit the
// requested prefix exactly: no smaller fallback or retry at reduced headroom.
constexpr PlacementBudget budget_static_residency(const PlacementInputs& in, std::uint64_t fixed_slots = 0) noexcept {
    PlacementBudget out;
    if (!in.ranked_pairs) {
        out.reject = PlacementReject::empty_profile;
        return out;
    }
    const auto ranks = std::min(in.ranked_pairs, std::uint64_t{static_placement_slot_cap});
    if (fixed_slots > ranks) {
        out.reject = PlacementReject::insufficient_ranks;
        return out;
    }
    if (!in.slot_bytes) {
        out.reject = PlacementReject::invalid_stride;
        return out;
    }
    out.minimum_device_free = placement_vram_target;
    out.minimum_host_available = placement_host_floor;
    for (const auto* cost : {&in.experts, &in.verifier, &in.graphs, &in.prefill}) {
        if (!placement_detail::charge(out.minimum_device_free, out.minimum_host_available, *cost)) {
            out.reject = PlacementReject::overflow;
            return out;
        }
    }
    if (in.host_available < out.minimum_host_available) {
        out.reject = PlacementReject::host_headroom;
        return out;
    }
    if (in.device_free < out.minimum_device_free) {
        out.reject = PlacementReject::device_headroom;
        return out;
    }
    // Round the available cache budget DOWN before dividing. This bounds both
    // the slot product and its rounded-up charge even at UINT64_MAX inputs.
    const auto room = in.device_free - out.minimum_device_free;
    const auto pages = room / placement_cuda_page;
    const auto capacity = std::min<std::uint64_t>(ranks, pages * placement_cuda_page / in.slot_bytes);
    if (!capacity || fixed_slots > capacity) {
        out.reject = PlacementReject::device_headroom;
        return out;
    }
    out.slots = static_cast<int>(fixed_slots ? fixed_slots : capacity);
    out.cache_bytes = static_cast<std::uint64_t>(out.slots) * in.slot_bytes;
    out.cache_charge = (out.cache_bytes / placement_cuda_page + (out.cache_bytes % placement_cuda_page != 0))
                       * placement_cuda_page;
    out.projected_device_free = room - out.cache_charge + placement_vram_target;
    return out;
}

struct PlacementMemory {
    int device = -1;
    std::uint64_t device_free = 0;
    std::uint64_t device_total = 0;
    std::uint64_t host_available = 0;           // cgroup-aware Strata reading
    std::uint64_t physical_host_available = 0;  // Linux MemAvailable before cgroup limit
};

struct PlacementPlan {
    PlacementMemory before;
    PlacementInputs inputs;
    PlacementBudget budget;
    std::uint64_t session_device_bytes = 0;  // already paid; reported, not subtracted again
    std::uint64_t ple_device_bytes = 0;      // separate model-owned PLE buffers, already paid
    std::uint64_t prefill_owned_bytes = 0;   // SDK carve only, before reserving its other costs
    std::int64_t context = 0;
    int workers = 0;
    int prefill_chunk = 0;
};

enum class PlacementPhase { after_experts, after_verifier, request_fence };

struct PlacementHeadroom {
    PlacementMemory actual;
    std::uint64_t device_required = 0;
    std::uint64_t host_required = 0;
    bool hard_floor_met = false;
    constexpr bool acceptable() const noexcept {
        return hard_floor_met && actual.device_free >= device_required && actual.host_available >= host_required;
    }
};

// A successful startup budget proves these subset sums fit. Keep the final
// raw floor distinct from the projected target after outstanding allocations.
constexpr PlacementHeadroom static_residency_headroom(const PlacementPlan& plan, PlacementMemory actual,
                                                      PlacementPhase phase) noexcept {
    PlacementHeadroom out{actual, placement_vram_target, placement_host_floor,
                          actual.device_free >= placement_vram_floor};
    const auto charge = [&](const PlacementCost& cost) {
        out.device_required += cost.device;
        out.host_required += cost.pinned + cost.pageable;
    };
    if (phase == PlacementPhase::after_experts) charge(plan.inputs.verifier);
    if (phase != PlacementPhase::request_fence) charge(plan.inputs.graphs);
    charge(plan.inputs.prefill);
    return out;
}

// Opt-in only. Called on the model's CUDA device after Model has synchronized
// loading and before Experts is constructed. Set cfg.expert_slots to the result's
// budget.slots. Keep the profile, context, workers and prefill mode fixed.
// Throws on an unsupported runtime, unavailable measurements or infeasibility.
PlacementPlan plan_static_residency(const Config&, Model&, bool batched_prefill);

// Call after allocating Experts, again after initializing the Verifier, and at
// a completed request fence (no active doorbell waits; owned prefill scratch
// released). The first two readings retain budget for still-lazy graph capture;
// the fence retains budget for the next prefill. Refuse work if !acceptable().
// These are measurements, not reservations against other CUDA/host consumers.
PlacementHeadroom measure_static_residency(const PlacementPlan&, const strata::core::VerifyHits&, PlacementPhase);
}  // namespace infer
