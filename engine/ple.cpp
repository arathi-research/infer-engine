#include "ple.hpp"
#include "config.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace infer {
namespace core = strata::core;
namespace kernels = strata::kernels;

struct Ple::Impl {
    kernels::PleTable table;
    std::array<float, kernels::NG_N_EMBD> host{};
    float* device = nullptr;
    float* scratch = nullptr;
    ~Impl() {
        if (scratch) cudaFree(scratch);
        if (device) cudaFree(device);
    }
};

namespace {
const core::WeightRef& weight(const core::WeightTable& table, const char* name,
                              int64_t n0, int64_t n1, bool allow_native = false) {
    const auto* w = table.find(name);
    if (!w || (!w->data && !(allow_native && w->native_data)) ||
        w->ne0 != n0 || w->ne1 != n1 || w->elements != n0 * (n1 ? n1 : 1))
        throw std::runtime_error(std::string("missing or invalid PLE weight: ") + name);
    return *w;
}
void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}
}

Ple::Ple(const Config& cfg, const core::ModelGeometry& g, const core::WeightTable& weights,
         core::SessionState& ss) : impl_(std::make_unique<Impl>()) {
    if (g.n_embd != kernels::NG_N_EMBD || g.hc * g.n_embd != kernels::NG_HC_DIM)
        throw std::runtime_error("incompatible PLE geometry");
    const auto& key = weight(weights, "blk.1.ple_key.weight", kernels::NG_N_EMBD, kernels::NG_HC_DIM, true);
    const auto& value = weight(weights, "blk.1.ple_value.weight", kernels::NG_N_EMBD, kernels::NG_N_EMBD);
    const auto& nk = weight(weights, "blk.1.ple_norm_key.weight", kernels::NG_HC_DIM, 0);
    const auto& nq = weight(weights, "blk.1.ple_norm_query.weight", kernels::NG_HC_DIM, 0);
    const auto& nc = weight(weights, "blk.1.ple_norm_conv.weight", kernels::NG_HC_DIM, 0);
    const auto& conv = weight(weights, "blk.1.ple_conv1d.weight", kernels::PLE_CONV_KERNEL, kernels::NG_HC_DIM);
    if (value.kind != core::WeightKind::Bf16InF32 || value.bytes != static_cast<uint64_t>(value.elements) * 2 ||
        nk.kind != core::WeightKind::F32 || nq.kind != core::WeightKind::F32 || nc.kind != core::WeightKind::F32 ||
        nk.bytes != static_cast<uint64_t>(nk.elements) * 4 || nq.bytes != static_cast<uint64_t>(nq.elements) * 4 ||
        nc.bytes != static_cast<uint64_t>(nc.elements) * 4 ||
        !(conv.kind == core::WeightKind::F16InF32 || (conv.kind == core::WeightKind::Verbatim && !conv.quantized())) ||
        conv.bytes != static_cast<uint64_t>(conv.elements) * 2)
        throw std::runtime_error("invalid PLE weight storage");
    kernels::PleWeights pw{};
    if (key.quantized()) {
        if (key.native_data) {
            if ((key.native_type != 42 && key.native_type != 18 && key.native_type != 23 &&
                 key.native_type != 8) || !key.native_q8_1)
                throw std::runtime_error("invalid native PLE key");
            pw.key_native_data = key.native_data;
            pw.key_native_type = key.native_type;
            pw.key_native_q8_1 = key.native_q8_1;
        } else {
            if (!key.data || key.code_bits != 2 || key.group_elems != 64 || key.code_bias != -1 ||
                !key.codes_bytes || !key.scales_bytes || key.codes_bytes + key.scales_bytes > key.bytes)
                throw std::runtime_error("invalid PLE key quantization");
            pw.key_codes = static_cast<const uint8_t*>(key.data);
            pw.key_scales = reinterpret_cast<const float*>(pw.key_codes + key.codes_bytes);
        }
    } else {
        if (!key.data) throw std::runtime_error("missing PLE key");
        if (key.kind != core::WeightKind::Bf16InF32 || key.bytes != static_cast<uint64_t>(key.elements) * 2)
            throw std::runtime_error("invalid PLE key storage");
        pw.key_bf16 = static_cast<const uint16_t*>(key.data);
    }
    pw.value_bf16 = static_cast<const uint16_t*>(value.data);
    pw.norm_key = static_cast<const float*>(nk.data);
    pw.norm_query = static_cast<const float*>(nq.data);
    pw.norm_conv = static_cast<const float*>(nc.data);
    pw.conv1d_f16 = static_cast<const uint16_t*>(conv.data);

    kernels::PleIoOptions io;
    io.mode = kernels::PleIo::Mmap;
    io.lock = false;
    io.cache_rows = 0;
    std::string err;
    if (!impl_->table.open(cfg.ple_gguf, err, io)) throw std::runtime_error("PLE table: " + err);
    auto constants = kernels::ple_artifact_consts();
    strata::GgufFile model(cfg.native);
    const std::string prefix = std::string(strata::model_family_arch(g.family)) + ".ple.";
    const char* names[] = {"layer_multipliers", "head_vocab_sizes", "head_offsets"};
    std::vector<uint64_t> arrays[3];
    int present = 0;
    for (int i = 0; i < 3; ++i) {
        const auto* v = model.get(prefix + names[i]);
        if (!v) continue;
        ++present;
        if (v->type != strata::MetaType::ARRAY ||
            !(v->elem == strata::MetaType::U64 || v->elem == strata::MetaType::U32 ||
              v->elem == strata::MetaType::I64 || v->elem == strata::MetaType::I32))
            throw std::runtime_error("invalid PLE hash metadata");
        for (const auto& item : v->items) {
            if ((v->elem == strata::MetaType::I64 || v->elem == strata::MetaType::I32) &&
                static_cast<int64_t>(item.u) < 0)
                throw std::runtime_error("negative PLE hash metadata");
            arrays[i].push_back(item.u);
        }
    }
    if (present && (present != 3 || !kernels::ple_consts_from_arrays(arrays[0], arrays[1], arrays[2],
                                                                      impl_->table.rows(), constants, err)))
        throw std::runtime_error("invalid PLE hash constants: " + err);
    for (int h = 0; h < kernels::PLE_N_HEADS; ++h)
        if (constants.offset[h] > impl_->table.rows() || constants.vocab[h] > impl_->table.rows() - constants.offset[h])
            throw std::runtime_error("PLE hash exceeds table");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&impl_->device), sizeof(float) * impl_->host.size()), "PLE embedding allocation");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&impl_->scratch), core::ple_run_scratch_bytes()), "PLE scratch allocation");
    ss.ple.w = pw;
    ss.ple.table = &impl_->table;
    ss.ple.consts = constants;
    ss.ple.token = &ss.ple_token;
    ss.ple.prev = ss.ple_prev;
    ss.ple.emb_host = impl_->host.data();
    ss.ple.emb_dev = impl_->device;
    ss.ple.scratch = impl_->scratch;
}

Ple::~Ple() = default;

void Ple::finish(core::SessionState& ss) {
    ss.ple.hist = ss.ple_hist;
    if (!ss.ple.ready()) throw std::runtime_error("PLE session is not ready");
}

void Ple::reset(core::SessionState& ss) {
    if (!ss.ple.ready() || ss.ple.hist != ss.ple_hist)
        throw std::runtime_error("PLE session is not ready for reset");
    ss.ple_token = -1;
    ss.ple_prev[0] = ss.ple_prev[1] = -1;
}
}  // namespace infer
