#include "model.hpp"

#include "config.hpp"
#include "ple.hpp"

#include <strata/artifact/gguf_reader.hpp>
#include <strata/core/family_layout.hpp>
#include <strata/core/native_dense.hpp>
#include <strata/core/native_head.hpp>
#include <strata/core/session.hpp>
#include <strata/core/weights.hpp>
#include <strata/kernels/cpu/expert_layout.hpp>
#include <strata/kernels/gr.hpp>
#include <strata/kernels/iq_kernels.hpp>
#include <strata/kernels/native_gdn.hpp>
#include <strata/kernels/native_moe.hpp>
#include <strata/kernels/native_qsa.hpp>
#include <strata/kernels/native_qsa_indexer.hpp>
#include <strata/kernels/native_rope.hpp>
#include <strata/kernels/native_router.hpp>
#include <strata/kernels/ngram.hpp>
#include <strata/kernels/ple.hpp>
#include <strata/kernels/rope_scaling.hpp>
#include <strata/kernels/shared_expert.hpp>
#include <strata/quant/types.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace infer {
namespace core = strata::core;
namespace kernels = strata::kernels;
namespace {
static_assert(std::string_view(core::kGeometryName) == "q4_lite", "native engine requires Q4_LITE kernels");

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct DeviceFree {
    void operator()(void* ptr) const noexcept { (void)cudaFree(ptr); }
};
using DeviceBuffer = std::unique_ptr<void, DeviceFree>;

DeviceBuffer allocate(std::uint64_t bytes, const char* operation) {
    void* ptr = nullptr;
    cuda_check(cudaMalloc(&ptr, bytes), operation);
    return DeviceBuffer(ptr);
}

kernels::RopeScaling read_rope(const strata::GgufFile& metadata) {
    using Type = strata::MetaType;
    using ScalingType = kernels::RopeScalingType;
    kernels::RopeScaling rope;
    if (const auto* v = metadata.get("qwen4exp.rope.scaling.type")) {
        if (v->type != Type::STRING)
            throw std::runtime_error("RoPE scaling type is not a string");
        if (v->s == "linear") rope.type = ScalingType::Linear;
        else if (v->s == "yarn") rope.type = ScalingType::YaRN;
        else if (v->s != "none") throw std::runtime_error("unsupported RoPE scaling type: " + v->s);
    }
    auto read = [&](const char* key, double& dst, double minimum) {
        const auto* v = metadata.get(key);
        if (!v) return;
        const bool signed_int = v->type == Type::I8 || v->type == Type::I16 ||
                                v->type == Type::I32 || v->type == Type::I64;
        const double value = signed_int ? static_cast<double>(static_cast<std::int64_t>(v->u)) : v->num();
        if (!v->is_num() || v->type == Type::BOOL || !std::isfinite(value) || value < minimum)
            throw std::runtime_error(std::string("invalid RoPE metadata: ") + key);
        dst = value;
    };
    read("qwen4exp.rope.freq_base", rope.freq_base, 1.0);
    read("qwen4exp.rope.scaling.factor", rope.factor, 1.0);
    read("qwen4exp.rope.scaling.original_context_length", rope.orig_ctx, 1.0);
    rope.ext_factor = rope.type == ScalingType::YaRN ? 1.0 : 0.0;
    if (const char* why = kernels::rope_scaling_invalid(rope))
        throw std::runtime_error(std::string("invalid RoPE configuration: ") + why);
    return rope;
}

void configure_native_kernels(const kernels::RopeScaling& rope) {
    kernels::rope_scaling_set(rope);
    core::qsa_set_kv_resident(0);
    core::qsa_set_kv_elastic(false, 0);
    core::qsa_set_kv_hybrid(true);
    core::layer_set_fast_attn(true);
    core::layer_set_fused_gdn(true);
    core::layer_set_fast_select(true);
    core::layer_set_fused_gr(true);
    core::layer_set_native_bf16(true);
    kernels::gr_set_native_mmvf(true);
    kernels::ple_set_native_bf16(true);
    kernels::ple_set_native_postops(true);
    kernels::shared_expert_set_native_bf16(true);
    kernels::native_moe_combine_set_enabled(true);
    kernels::native_gdn_set_enabled(true);
    kernels::native_router_set_enabled(true);
    kernels::native_qsa_set_enabled(true);
    kernels::native_qsa_indexer_set_enabled(true);
    kernels::native_rope_set_enabled(true);
}

void load_expert_layout(const std::string& pack, const core::ModelGeometry& g) {
    std::string err;
    if (!kernels::cpu::expert_layout_load(pack, g.n_layers, g.n_expert, err))
        throw std::runtime_error("expert layout: " + err);
    const auto& layout = kernels::cpu::expert_layout();
    if (!layout.native || layout.n_layers != g.n_layers || layout.n_expert != g.n_expert ||
        layout.fmt.size() != static_cast<std::size_t>(g.n_layers))
        throw std::runtime_error("pack does not provide the native Q4_LITE expert layout");
    using Type = strata::quant::Type;
    for (const auto& f : layout.fmt) {
        if (f.gu_type != static_cast<int>(Type::IQ4_XS) || f.d_type != static_cast<int>(Type::Q4_K) ||
            f.n_embd != g.n_embd || f.n_ff != g.n_ff ||
            !kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff))
            throw std::runtime_error("invalid IQ4_XS/Q4_K experts in layer " + std::to_string(f.layer));
    }
}

bool same_file(const std::string& a, const std::string& b) {
    std::error_code ec;
    return a == b || std::filesystem::equivalent(a, b, ec);
}

void validate_weights(const core::WeightTable& weights, const core::ModelGeometry& g) {
    auto check = [&](const std::string& name, const std::vector<std::int64_t>& shape, bool external) {
        const auto* w = weights.find(name);
        if (!w || w->ne0 != shape[0] || w->ne1 != (shape.size() == 2 ? shape[1] : 0) || w->ne2 != 0 ||
            (!external && !w->data && !w->native_data && !w->hc_q8))
            throw std::runtime_error("missing or incompatible model weight: " + name);
    };
    for (const auto& want : core::global_tensors(g))
        check(want.name, want.shape, want.name == "token_embd.weight" || want.name == "output.weight");
    for (std::int64_t l = 0; l < g.n_layers; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + '.';
        for (const auto& want : core::layer_tensors(g, l))
            if (!want.name.ends_with("_exps.weight")) check(prefix + want.name, want.shape, false);
    }
}
}  // namespace

struct Model::Impl {
    core::ModelGeometry geometry;
    DeviceBuffer arena;
    DeviceBuffer session_arena;
    core::WeightTable weights;
    core::NativeDense dense;
    core::NativeEmbed embedding;
    core::NativeHead head;
    cudaStream_t main_stream = nullptr;
    core::Doorbell doorbell;
    core::SessionState session;
    std::unique_ptr<Ple> ple;

    ~Impl() {
        // The verifier (including its captured graphs) is destroyed before Model.
        if (arena) (void)cudaDeviceSynchronize();
        if (core::native_embed() == &embedding) core::set_native_embed(nullptr);
        ple.reset();
        core::session_release(session);
        // session_release unregisters RoPE, but leaves the QSA descriptors and staging to the caller.
        if (session.qsa_states) {
            for (std::int64_t q = 0; q < session.qsa_alloc; ++q) {
                auto& state = session.qsa_states[q];
                if (state.host_step) (void)cudaFreeHost(state.host_step);
                if (state.host_pos) (void)cudaFreeHost(state.host_pos);
            }
            delete[] session.qsa_states;
        }
        core::doorbell_free(doorbell);
        if (main_stream) (void)cudaStreamDestroy(main_stream);
    }

    void initialize(const Config& cfg) {
        if (cfg.pack.empty() || cfg.native.empty() || cfg.ple_gguf.empty() ||
            cfg.context < 1 || cfg.context > max_context)
            throw std::runtime_error("invalid model configuration");
        if (core::native_embed()) throw std::runtime_error("only one model session may be active");

        const auto shards = strata::gguf_split_paths(cfg.native);
        kernels::RopeScaling rope;
        std::string err;
        {
            const strata::GgufFile metadata(shards.front());
            err = strata::read_geometry(metadata, geometry);
            if (err.empty()) err = strata::geometry_unsupported(geometry);
            if (!err.empty()) throw std::runtime_error("model geometry: " + err);
            if (geometry.n_expert != core::kCompiledGeometry.n_expert ||
                geometry.n_expert_used != core::kCompiledGeometry.n_expert_used ||
                geometry.n_vocab != vocabulary_size)
                throw std::runtime_error("model experts, top-k or vocabulary do not match Q4_LITE");
            rope = read_rope(metadata);
        }
        load_expert_layout(cfg.pack, geometry);

        std::vector<std::string> extra_shards;
        if (std::none_of(shards.begin(), shards.end(), [&](const auto& s) { return same_file(s, cfg.ple_gguf); })) {
            const strata::GgufFile ple_shard(cfg.ple_gguf);
            if (!kernels::ple_gguf_table_only(ple_shard)) {
                extra_shards = shards;
                extra_shards.push_back(cfg.ple_gguf);
            }
        }
        const auto& dense_shards = extra_shards.empty() ? shards : extra_shards;
        (void)core::NativeDense::apply_hc_q8_default(dense_shards);
        std::set<std::string> skip{"output.weight", "token_embd.weight"};
        if (!core::NativeDense::served_names(dense_shards, true, skip, err) ||
            !core::NativeDense::keep_unquantized_ple_key(cfg.pack, skip, err))
            throw std::runtime_error("native weight selection: " + err);
        if (core::NativeDense::hc_q8_requested() && !core::NativeDense::add_hc_skip(cfg.pack, skip))
            throw std::runtime_error("cannot read hyper-connection weights from pack index");

        std::uint64_t arena_bytes = 0;
        if (!core::WeightTable::pool_bytes(cfg.pack, arena_bytes, err, &skip))
            throw std::runtime_error("weight arena sizing: " + err);
        if (!arena_bytes) throw std::runtime_error("empty weight arena");
        configure_native_kernels(rope);
        // cudaMalloc supplies the base alignment for the pack loader's compact offsets.
        arena = allocate(arena_bytes, "weight arena allocation");
        if (!weights.load(cfg.pack, arena.get(), arena_bytes, err, &skip))
            throw std::runtime_error("pack weights: " + err);
        if (!dense.load(dense_shards, weights, err, true))
            throw std::runtime_error("native dense: " + err);
        validate_weights(weights, geometry);
        if (!embedding.load(shards, geometry.n_embd, geometry.n_vocab, err))
            throw std::runtime_error("native embedding: " + err);
        if (!head.load(shards, geometry.n_embd, geometry.n_vocab, err))
            throw std::runtime_error("native head: " + err);

        cuda_check(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking), "session stream creation");
        const auto k = geometry.n_expert_used;
        if (!core::doorbell_init(geometry, k, doorbell)) throw std::runtime_error("session doorbell allocation failed");
        session.db = &doorbell;
        ple = std::make_unique<Ple>(cfg, geometry, weights, session);

        const auto bytes = core::session_bytes(geometry, cfg.context, k);
        session_arena = allocate(bytes, "session arena allocation");
        const auto used = core::session_init(geometry, cfg.context, k, session_arena.get(), session);
        if (!used || used > bytes) throw std::runtime_error("K8V4 session initialization failed");
        ple->finish(session);
        cuda_check(cudaGetLastError(), "K8V4 session initialization");
        cuda_check(cudaDeviceSynchronize(), "K8V4 session initialization");
        core::set_native_embed(&embedding);
    }
};

Model::Model(const Config& config) : impl_(std::make_unique<Impl>()) {
    impl_->initialize(config);
}

Model::~Model() = default;

const core::ModelGeometry& Model::geometry() const { return impl_->geometry; }
const core::WeightTable& Model::weights() const { return impl_->weights; }
core::SessionState& Model::session() { return impl_->session; }
const core::NativeHead* Model::head() const { return &impl_->head; }

void Model::reset() {
    auto& m = *impl_;
    core::session_zero(m.session, m.geometry, nullptr, m.main_stream);
    m.ple->reset(m.session);
    cuda_check(cudaGetLastError(), "session reset");
    cuda_check(cudaStreamSynchronize(m.main_stream), "session reset");
    core::doorbell_reset(m.doorbell);
}
}  // namespace infer
