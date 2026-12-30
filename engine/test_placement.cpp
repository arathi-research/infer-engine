#include "placement.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace infer;
constexpr auto huge = std::numeric_limits<std::uint64_t>::max();
constexpr auto stride = 1703936ull;  // Q4_LITE IQ4_XS gate/up + Q4_K down

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

PlacementInputs baseline() {
    PlacementInputs in;
    in.slot_bytes = stride;
    in.ranked_pairs = 10240;
    in.device_free = 24 * 1024 * placement_mib;
    in.host_available = 32 * 1024 * placement_mib;
    in.experts = {2 * placement_mib, 0, 120 * placement_mib};
    in.verifier = {80 * placement_mib, 2 * placement_mib, 4 * placement_mib};
    in.graphs = {512 * placement_mib, 0, 64 * placement_mib};
    return in;
}

void hard_boundaries() {
    PlacementInputs in;
    require(budget_static_residency(in).reject == PlacementReject::empty_profile, "empty profile accepted");
    in.ranked_pairs = 10;
    require(budget_static_residency(in).reject == PlacementReject::invalid_stride, "zero stride accepted");
    in.slot_bytes = stride;
    in.host_available = placement_host_floor;
    require(budget_static_residency(in).reject == PlacementReject::device_headroom, "zero VRAM accepted");
    in.device_free = placement_vram_floor + placement_cuda_page;
    require(!budget_static_residency(in), "hard floor used as the sizing target");
    in.device_free = placement_vram_target + placement_cuda_page - 1;
    require(!budget_static_residency(in), "a partial CUDA allocation page was spent");
    ++in.device_free;
    const auto one = budget_static_residency(in);
    require(one.slots == 1 && one.cache_bytes == stride && one.cache_charge == placement_cuda_page &&
            one.projected_device_free == placement_vram_target, "one full page at the target boundary must fit");
    in.device_free = placement_vram_target + 5 * placement_cuda_page;
    require(budget_static_residency(in).slots == 6, "uniform slot slab was incorrectly rounded per expert");

    in.experts.pinned = 2 * placement_mib;
    in.verifier.pageable = 3 * placement_mib;
    in.host_available += 5 * placement_mib - 1;
    require(budget_static_residency(in).reject == PlacementReject::host_headroom, "mixed host costs were not held back");
    ++in.host_available;
    require(budget_static_residency(in).slots == 6, "mapped host memory was also charged to device");
}

void limits_and_overflow() {
    auto in = baseline();
    require(budget_static_residency(in).slots == 9350, "fixed slot cap was not applied");
    in.ranked_pairs = 3517;
    require(budget_static_residency(in).slots == 3517, "slot count exceeded the actual ranked prefix");
    in.device_free = huge;
    in.host_available = huge;
    in.ranked_pairs = huge;
    in.slot_bytes = 1;
    require(budget_static_residency(in).slots == 9350, "narrowing before the cap changed selection");
    in.slot_bytes = huge;
    require(!budget_static_residency(in), "overflowing cache product was allowed to fit");
    in.slot_bytes = huge / 2;
    const auto extreme = budget_static_residency(in);
    require(extreme.slots == 1 && extreme.cache_bytes == huge / 2 &&
            extreme.cache_charge == huge / 2 + 1 && extreme.projected_device_free >= placement_vram_target,
            "large one-slot charge overflowed or was rounded down");

    in.prefill.device = huge;
    require(budget_static_residency(in).reject == PlacementReject::overflow, "device sum wrapped");
    in.prefill.device = 0;
    in.prefill.pinned = huge - placement_host_floor - in.experts.pageable - in.verifier.pinned -
                        in.verifier.pageable - in.graphs.pageable;
    require(budget_static_residency(in).minimum_host_available == huge, "exact host byte limit was truncated");
    in.prefill.pageable = 1;
    require(budget_static_residency(in).reject == PlacementReject::overflow, "host sum wrapped across pin types");
}

void context_and_transients() {
    auto short_ctx = baseline();
    short_ctx.device_free = 16 * 1024 * placement_mib;
    const auto short_budget = budget_static_residency(short_ctx);
    require(short_budget.slots == 8456, "fixed post-model cost was omitted or double charged");

    auto long_ctx = short_ctx;
    // Resident K8V4 and RoPE have already reduced the measured free space.
    // QSA now needs larger scores and a batched prompt needs owned workspace.
    long_ctx.device_free -= 3 * 1024 * placement_mib;
    long_ctx.verifier.device += 2 * placement_mib;
    const auto long_budget = budget_static_residency(long_ctx);
    require(long_budget.slots == 6564, "long-context device space was not reflected in the selection");
    long_ctx.prefill = {1280 * placement_mib, 240 * placement_mib, 256 * placement_mib};
    const auto batched = budget_static_residency(long_ctx);
    require(batched.slots == 5777 && batched.projected_device_free >= placement_vram_target,
            "owned transient prefill workspace was not held alongside the cache");
    long_ctx.host_available = batched.minimum_host_available - 1;
    require(budget_static_residency(long_ctx).reject == PlacementReject::host_headroom,
            "batched placement admitted insufficient host space for the pinned stager");
}

void fixed_prefix() {
    auto in = baseline();
    const auto control = budget_static_residency(in, 4096);
    const auto expanded = budget_static_residency(in, 8192);
    require(control.slots == 4096 && expanded.slots == 8192 &&
            control.cache_charge == 6656 * placement_mib && expanded.cache_charge == 13312 * placement_mib &&
            control.projected_device_free - expanded.projected_device_free == control.cache_charge,
            "fixed budgets did not charge the requested ranked prefix");

    in.device_free = expanded.minimum_device_free + expanded.cache_charge;
    require(budget_static_residency(in, 8192).projected_device_free == placement_vram_target,
            "refused exact expanded capacity");
    --in.device_free;
    require(budget_static_residency(in, 8192).reject == PlacementReject::device_headroom &&
            budget_static_residency(in, 4096).slots == 4096,
            "fixed run resized or spent its graph reserve");
    in.ranked_pairs = 8191;
    require(budget_static_residency(in, 8192).reject == PlacementReject::insufficient_ranks,
            "partial ranking accepted for fixed run");
    in = baseline();
    require(budget_static_residency(in, static_placement_slot_cap + 1).reject == PlacementReject::insufficient_ranks,
            "fixed placement exceeded its cap");
    in.host_available = control.minimum_host_available - 1;
    require(budget_static_residency(in, 4096).reject == PlacementReject::host_headroom,
            "fixed control bypassed the host floor");
}

void allocation_phases() {
    PlacementPlan plan;
    plan.inputs = baseline();
    plan.inputs.prefill = {1280 * placement_mib, 240 * placement_mib, 256 * placement_mib};
    plan.budget = budget_static_residency(plan.inputs);
    PlacementMemory reading;
    reading.device_free = 3840 * placement_mib;  // 2048 target + 512 graphs + 1280 next prefill
    reading.host_available = (8192 + 64 + 240 + 256) * placement_mib;
    require(!static_residency_headroom(plan, reading, PlacementPhase::after_experts).acceptable(),
            "allowed startup without space for the verifier");
    require(static_residency_headroom(plan, reading, PlacementPhase::after_verifier).acceptable(),
            "charged the verifier again after it was allocated");

    reading.device_free -= plan.inputs.graphs.device;
    reading.host_available -= plan.inputs.graphs.pageable;
    require(static_residency_headroom(plan, reading, PlacementPhase::request_fence).acceptable(),
            "charged already-captured graphs again at the fence");
    --reading.host_available;
    require(!static_residency_headroom(plan, reading, PlacementPhase::request_fence).acceptable(),
            "did not reserve pinned host bytes for the next prefill");
    reading.device_free = placement_vram_floor;
    require(static_residency_headroom(plan, reading, PlacementPhase::request_fence).hard_floor_met,
            "exact hard VRAM floor was misclassified");
    --reading.device_free;
    require(!static_residency_headroom(plan, reading, PlacementPhase::request_fence).hard_floor_met,
            "actual VRAM below the hard floor was accepted");
}
}  // namespace

int main() {
    try {
        hard_boundaries();
        limits_and_overflow();
        context_and_transients();
        fixed_prefix();
        allocation_phases();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
