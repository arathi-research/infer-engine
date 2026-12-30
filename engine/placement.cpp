#include "placement.hpp"

#include "config.hpp"
#include "generation.hpp"
#include "model.hpp"

#include <strata/core/conversation_memory.hpp>
#include <strata/core/expert_cache.hpp>
#include <strata/core/geometry.hpp>
#include <strata/core/layer.hpp>
#include <strata/core/session.hpp>
#include <strata/core/verify.hpp>
#include <strata/kernels/cpu/expert_layout.hpp>
#include <strata/kernels/ngram.hpp>
#include <strata/kernels/qsa.hpp>
#include <strata/kernels/qsa_decode_attn.hpp>
#include <strata/prefill/prefill.hpp>
#include <strata/quant/types.hpp>

#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <bitset>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infer {
namespace core = strata::core;
namespace kernels = strata::kernels;
namespace {
constexpr int prefill_cap = 2048;
constexpr auto width = generation_detail::verifier_width;
constexpr auto geom = core::kCompiledGeometry;
constexpr auto pairs = geom.n_layers * geom.n_expert;
static_assert(std::string_view(core::kGeometryName) == "q4_lite" && width == 8 && kernels::kVerifyMaxT == width);
static_assert(geom.n_layers == 40 && geom.n_expert == 256 && geom.n_expert_used == 8);
static_assert(std::endian::native == std::endian::little);

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

PlacementMemory sample_memory(int expected_device) {
    PlacementMemory m;
    cuda_check(cudaGetDevice(&m.device), "placement CUDA device");
    if (m.device != expected_device) throw std::runtime_error("static placement CUDA device changed");
    cuda_check(cudaDeviceSynchronize(), "placement CUDA fence");
    std::size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total), "placement VRAM measurement");
    if (!total || free > total) throw std::runtime_error("invalid placement VRAM measurement");
    const auto host = core::sample_host_memory();
    if (!host || !host->mem_available) throw std::runtime_error("placement host memory telemetry unavailable");
    m.device_free = free;
    m.device_total = total;
    m.physical_host_available = host->mem_available;
    m.host_available = std::min(host->available, host->mem_available);
    return m;
}

std::size_t profile_ranks(const Config& cfg, const core::ModelGeometry& g) {
    const auto path = cfg.pack + "/expert-profile-40x256.bin";
    {
        // Bound the trusted pack reader's allocation before letting it size a
        // vector from n_ranked. The caller must keep the sealed pack unchanged.
        std::ifstream profile(path, std::ios::binary);
        std::array<std::uint32_t, 6> header{};
        if (!profile.read(reinterpret_cast<char*>(header.data()), sizeof(header)) || header.back() > pairs)
            throw std::runtime_error("invalid static placement profile size");
    }
    std::vector<std::pair<std::int32_t, std::int32_t>> ranked;
    std::int64_t nominal_slots = 0;
    std::string err;
    if (!core::read_expert_profile(path, g.n_layers, g.n_expert, ranked, nominal_slots, err))
        throw std::runtime_error("static placement profile: " + err);
    std::bitset<pairs> seen;
    for (const auto& [layer, expert] : ranked) {
        const auto pair = static_cast<std::size_t>(layer * g.n_expert + expert);
        if (seen.test(pair)) throw std::runtime_error("duplicate ranked expert in static placement profile");
        seen.set(pair);
    }
    return ranked.size();
}

std::uint64_t expert_stride(const core::ModelGeometry& g) {
    const auto& layout = kernels::cpu::expert_layout();
    constexpr int gu = static_cast<int>(strata::quant::Type::IQ4_XS);
    constexpr int down = static_cast<int>(strata::quant::Type::Q4_K);
    const auto gu_bytes = strata::quant::row_bytes(gu, g.n_embd) * g.n_ff;
    const auto down_bytes = strata::quant::row_bytes(down, g.n_ff) * g.n_embd;
    if (!gu_bytes || !down_bytes || !layout.native || layout.n_layers != g.n_layers || layout.n_expert != g.n_expert ||
        layout.bytes.size() != geom.n_layers || layout.fmt.size() != geom.n_layers ||
        layout.max_blob != 2 * gu_bytes + down_bytes || layout.total != pairs * layout.max_blob ||
        layout.max_blob % 256 != 0)
        throw std::runtime_error("static placement requires the uniform Q4_LITE IQ4_XS/Q4_K layout");
    for (std::size_t l = 0; l < layout.fmt.size(); ++l) {
        const auto& f = layout.fmt[l];
        if (f.gu_type != gu || f.d_type != down || f.up_off != gu_bytes || f.down_off != 2 * gu_bytes ||
            layout.bytes[l] != layout.max_blob)
            throw std::runtime_error("unexpected expert slot layout in static placement");
    }
    return layout.max_blob;
}

void check_allocation_modes(bool batched) {
    // The operator owns the guarded single-session environment. These opt-ins
    // put this particular budget outside the pinned arena/graph/host bounds.
    const auto reject = [](const char* name) {
        if (std::getenv(name) != nullptr)
            throw std::runtime_error(std::string("static placement does not support ") + name);
    };
    for (const char* name : {"STRATA_SELECT_LONG", "STRATA_TAP_FILE", "STRATA_TEST_PIN_BUDGET_MIB"}) reject(name);
    if (batched) {
        for (const char* name : {"STRATA_STAGER_RING", "STRATA_PREFILL_STREAM_MIN",
                                 "STRATA_IDX_FP16_CHECK", "STRATA_SELECT_TWO_PASS_CHECK"}) reject(name);
    }
}

PlacementCost expert_cost(std::uint64_t stride) {
    constexpr auto table = pairs * sizeof(std::int32_t);
    static_assert(table <= placement_cuda_page);
    // Both host maps, source/rank/dispatch metadata, the first-slot readback,
    // and a per-worker stack allowance (affinity-pinned is not page-locked).
    return {placement_cuda_page, 0, 2 * table + stride + (8 * static_placement_workers + 16) * placement_mib};
}

PlacementCost verifier_cost(const core::ModelGeometry& g, const core::SessionState& ss, std::uint64_t stride) {
    const auto sh = core::qsa_shapes(g);
    const auto cap = kernels::qsa_selection_width(kernels::kTopkMaxCells, sh);
    const auto blocks = ss.qsa_states[ss.qsa_primary()].max_cells / sh.idx_block + 2;
    // Dominant terms in the pinned Verifier::init carve: its 16-blob staged
    // expert area, both GDN conv snapshots, QSA scores and attention reduction,
    // and one FP32 vocabulary row per verifier token (not another head matrix).
    const auto arena = 16 * stride + sizeof(float) * width *
        (2 * g.n_gdn_layers() * g.ssm_conv_channels + blocks +
         kernels::qsa_decode_attn_scratch_floats(cap, sh) + g.n_vocab);
    // The remaining fixed tensors are under 16 MiB for Q4_LITE/width 8.
    // Separately allow rounded small allocations and setup/stream resources.
    const auto rounded = ((arena + placement_cuda_page - 1) / placement_cuda_page) * placement_cuda_page;
    return {rounded + 32 * placement_mib, 2 * placement_mib, 4 * placement_mib};
}

std::uint64_t prefill_owned_bytes(const core::ModelGeometry& g, const core::SessionState& ss, int chunk) {
    // The owned sibling of Prefill::bytes_needed includes the device staging
    // ring and per-allocation rounding; borrowing from the expert slab is off.
    using strata::prefill::Prefill;
    const auto stream_floor = Prefill::stream_all_min_tokens();
    auto owned = Prefill::bytes_needed_owned(g, ss, chunk, true);
    // The layout switches at the stream floor, so price the top of each
    // regime when shorter requests may allocate a different layout.
    if (stream_floor > 1 && stream_floor <= chunk)
        owned = std::max(owned, Prefill::bytes_needed_owned(g, ss, stream_floor - 1, true));
    return owned;
}

PlacementCost prefill_cost(const core::ModelGeometry& g, int chunk, std::uint64_t stride, std::uint64_t owned) {
    // Out-of-carve token buffer, optional compact PLE staging, first-use i8
    // buffers, CUDA events/streams and GEMM library/workspace transients.
    auto device = owned;
    if (!owned || !placement_detail::add(device, 256 * placement_mib))
        throw std::runtime_error("invalid owned prefill workspace size for static placement");
    // GGUF copy staging: up to 32 producer threads * 4 blobs, since the
    // stager-ring override is excluded. Two PLE upload slabs plus the token,
    // step and routing uploads are separate from that pinned blob ring.
    const auto pinned = 128 * stride + 2 * sizeof(float) * chunk * g.n_embd + 4 * placement_mib;
    return {device, pinned, 256 * placement_mib};  // workers' stacks, pageable vectors, staging fallback
}

const char* rejection(PlacementReject reason) {
    switch (reason) {
    case PlacementReject::none: return "none";
    case PlacementReject::empty_profile: return "no ranked experts";
    case PlacementReject::insufficient_ranks: return "fixed slot count exceeds ranked placement limit";
    case PlacementReject::invalid_stride: return "empty expert blobs";
    case PlacementReject::overflow: return "byte budget overflow";
    case PlacementReject::host_headroom: return "insufficient host headroom";
    case PlacementReject::device_headroom: return "insufficient device headroom for expert cache";
    }
    return "invalid budget";
}
}  // namespace

PlacementPlan plan_static_residency(const Config& cfg, Model& model, bool batched_prefill) {
    if (cfg.workers != static_placement_workers || cfg.context < 1 || cfg.context > max_context)
        throw std::runtime_error("static placement requires 13 pinned CPU workers and a supported context");
    check_allocation_modes(batched_prefill);
    int device = -1;
    cuda_check(cudaGetDevice(&device), "static placement current CUDA device");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, device), "static placement CUDA properties");
    if (prop.major != 8 || prop.minor != 6 || prop.integrated || !prop.canMapHostMemory ||
        !prop.unifiedAddressing || prop.computeMode == cudaComputeModeProhibited)
        throw std::runtime_error("static placement requires a discrete SM86 CUDA GPU with mapped host memory");

    const auto& g = model.geometry();
    const auto& ss = model.session();
    if (ss.max_cells != cfg.context || ss.k != geom.n_expert_used || ss.layer_lo != 0 || ss.layer_hi != geom.n_layers ||
        ss.qsa_ord0 != 0 || ss.qsa_alloc != geom.n_qsa_layers() || !ss.qsa_states || !ss.ple.ready())
        throw std::runtime_error("static placement requires one full Q4_LITE session");
    for (std::int64_t q = 0; q < ss.qsa_alloc; ++q) {
        const auto& kv = ss.qsa_states[q];
        if (!kv.kv_hybrid || kv.kv_mode != 0 || kv.kv_elastic >= 0 || kv.n_slots != kv.n_pages ||
            kv.max_cells != ss.max_cells)
            throw std::runtime_error("static placement requires fully allocated K8V4 session storage");
    }

    PlacementPlan plan;
    plan.context = cfg.context;
    plan.workers = cfg.workers;
    plan.prefill_chunk = batched_prefill ? std::min(prefill_cap, cfg.context - 1) : 0;
    plan.session_device_bytes = core::session_bytes(g, ss.max_cells, ss.k);
    plan.ple_device_bytes = sizeof(float) * kernels::NG_N_EMBD + core::ple_run_scratch_bytes();
    auto& in = plan.inputs;
    in.slot_bytes = expert_stride(g);
    in.ranked_pairs = profile_ranks(cfg, g);
    in.experts = expert_cost(in.slot_bytes);
    in.verifier = verifier_cost(g, ss, in.slot_bytes);
    // Driver allocations do not expose a byte-sizing API. Hold an explicit
    // allowance for all eight lazy window graphs, commit, and upload/first launch.
    in.graphs = {512 * placement_mib, 0, 64 * placement_mib};
    if (plan.prefill_chunk) {
        plan.prefill_owned_bytes = prefill_owned_bytes(g, ss, plan.prefill_chunk);
        in.prefill = prefill_cost(g, plan.prefill_chunk, in.slot_bytes, plan.prefill_owned_bytes);
    }
    // Take the sample last, after sizing. Model's dense weights, embed/head,
    // doorbell, resident session/KV and PLE buffers are already in the reading.
    plan.before = sample_memory(device);
    in.device_free = plan.before.device_free;
    in.host_available = plan.before.host_available;
    plan.budget = budget_static_residency(in, cfg.session_first ? cfg.expert_slots : 0);
    if (!plan.budget) {
        throw std::runtime_error(std::string("static placement: ") + rejection(plan.budget.reject) +
            " (VRAM free " + std::to_string(in.device_free) + ", minimum before cache " +
            std::to_string(plan.budget.minimum_device_free) + ", stride " + std::to_string(in.slot_bytes) +
            "; host available " + std::to_string(in.host_available) + ", minimum " +
            std::to_string(plan.budget.minimum_host_available) + "; bytes)");
    }
    return plan;
}

PlacementHeadroom measure_static_residency(const PlacementPlan& plan, const core::VerifyHits& hits, PlacementPhase phase) {
    if (!plan.budget || hits.n_slots != plan.budget.slots || hits.slot_off != nullptr || hits.blob <= 0 ||
        static_cast<std::uint64_t>(hits.blob) != plan.inputs.slot_bytes || !hits.cache_base || !hits.d_res || !hits.h_res)
        throw std::runtime_error("static placement allocation differs from planned uniform cache");
    return static_residency_headroom(plan, sample_memory(plan.before.device), phase);
}
}  // namespace infer
