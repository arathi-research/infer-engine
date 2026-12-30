#include "experts.hpp"

#include "config.hpp"
#include "first_profile.hpp"
#include "routes.hpp"
#include "session_probe.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infer {
namespace core = strata::core;
namespace cpu = strata::kernels::cpu;

namespace {

void cuda_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

struct DeviceFree {
    void operator()(std::int32_t* table) const noexcept { cudaFree(table); }
};

}  // namespace

struct Experts::Impl {
    core::FileExpertSource source;
    core::ExpertCache cache;
    std::vector<std::int32_t> residency;
    std::unique_ptr<std::int32_t, DeviceFree> device_residency;
    std::optional<cpu::ExpertPool> pool;
    core::ExpertDispatch work;
    core::VerifyHits hits;
    const core::Verifier* verifier = nullptr;
    std::exception_ptr callback_error;
    std::unique_ptr<RouteWindow> routes;
    ProbeWindow* probe_window = nullptr;
    FirstMeter first;

    template<class Counters = RouteWindow::Counters>
    Counters counters() const noexcept {
        return {work.cache_hits, work.multi_entries, work.multi_misses,
                work.offload_entries, work.tail_skipped};
    }

    bool static_local() const noexcept {
        return work.plan && work.n_expert == 256 && work.host_res == residency.data() &&
               !work.pcie_num && !work.pcie_model.on && !work.peer && !work.remote_count &&
               !work.fs && !work.res_mut && core::tail_skip_rank() == 0;
    }

    Impl(const Config& cfg, const core::ModelGeometry& g) {
        const auto& layout = cpu::expert_layout();
        if (!layout.native) throw std::runtime_error("experts require a native expert layout");
        const auto pair_count = g.n_layers * g.n_expert;
        if (cfg.expert_slots < 0 || cfg.expert_slots > pair_count) {
            throw std::runtime_error("expert slots must be between zero and the model's expert count");
        }
        if (cfg.workers <= 0) throw std::runtime_error("expert worker count must be positive");

        std::string err;
        source.set_gguf(cfg.native);
        if (!source.open(cfg.pack, g.n_layers, g.n_expert, err)) throw std::runtime_error(err);
        if (!source.gguf_mode()) throw std::runtime_error("experts require GGUF shards mapped in place");

        residency.assign(static_cast<std::size_t>(pair_count), core::kNotResident);
        const auto stride = static_cast<std::int64_t>(layout.max_blob);
        if (cfg.expert_slots > 0) fill_cache(cfg, g, layout, stride);

        void* table = nullptr;
        const auto bytes = residency.size() * sizeof(residency.front());
        cuda_check(cudaMalloc(&table, bytes), "allocate expert residency table");
        device_residency.reset(static_cast<std::int32_t*>(table));
        cuda_check(cudaMemcpy(table, residency.data(), bytes, cudaMemcpyHostToDevice), "upload expert residency table");
        cuda_check(cudaStreamSynchronize(nullptr), "complete expert residency upload");

        hits.d_res = device_residency.get();
        hits.h_res = residency.data();
        hits.cache_base = cache.device_slot(0);
        hits.slot_off = cache.slot_offsets();
        hits.n_slots = cache.slots();
        hits.blob = stride;

        pool.emplace(cfg.workers, /*pin=*/true, /*host_works=*/true);
        work.pool = &*pool;
        work.src = &source;
        work.n_expert = g.n_expert;
        work.host_res = hits.h_res;
        work.cache_base = hits.cache_base;
        work.cache_slot_off = hits.slot_off;
        work.cache_blob = hits.blob;
        constexpr auto rows = strata::kernels::kVerifyMaxT;
        work.act_multi.resize(rows);
        work.nact_multi.resize(rows * cpu::kNativeActBytes);
        work.jobs_multi.resize(static_cast<std::size_t>(rows * g.n_expert_used));
        work.job_of.assign(static_cast<std::size_t>(g.n_expert), -1);
        core::set_tail_skip_rank(0);
    }

    void fill_cache(const Config& cfg, const core::ModelGeometry& g, const cpu::ExpertLayout& layout,
                    std::int64_t stride) {
        std::string err;
        std::vector<std::pair<std::int32_t, std::int32_t>> ranked;
        std::int64_t profile_slots = 0;
        if (!core::read_expert_profile(cfg.pack + "/expert-profile-40x256.bin", g.n_layers, g.n_expert,
                                       ranked, profile_slots, err)) {
            throw std::runtime_error(err);
        }
        if (ranked.size() < static_cast<std::size_t>(cfg.expert_slots)) {
            throw std::runtime_error("expert profile ranks fewer pairs than the requested slots");
        }
        if (!cache.open(cfg.expert_slots, g.n_layers, g.n_expert, stride, err)) throw std::runtime_error(err);

        core::BlobPart first_parts[3]{};
        for (std::int32_t i = 0; i < cfg.expert_slots; ++i) {
            const auto [layer, expert] = ranked[static_cast<std::size_t>(i)];
            const auto slot = cache.admit(layer, expert);
            if (slot != i) throw std::runtime_error("expert profile has a duplicate pair at rank " + std::to_string(i));
            core::BlobPart parts[3];
            auto* const mapped = i == 0 ? first_parts : parts;
            const int n = source.blob_parts(layer, expert, mapped);
            if (n != 3) throw std::runtime_error("missing GGUF expert slices at profile rank " + std::to_string(i));
            if (!cache.fill_slot_queued_parts(slot, mapped, n, err)) throw std::runtime_error(err);
            residency[static_cast<std::size_t>(layer * g.n_expert + expert)] = slot;
        }
        if (!cache.sync_queued(err)) throw std::runtime_error(err);

        // Read a populated slot back and compare the raw tensor slices, without staging copies for the fill.
        const auto first_bytes = static_cast<std::size_t>(layout.blob_bytes(ranked.front().first));
        const auto readback = std::make_unique_for_overwrite<std::uint8_t[]>(first_bytes);
        cuda_check(cudaMemcpy(readback.get(), cache.device_slot(0), first_bytes, cudaMemcpyDeviceToHost),
                   "read back the first resident expert");
        for (const auto& part : first_parts) {
            if (std::memcmp(readback.get() + part.at, part.p, part.n) != 0) {
                throw std::runtime_error("the first resident expert differs from its GGUF slices");
            }
        }
    }
};

Experts::Experts(const Config& cfg, const core::ModelGeometry& geometry)
    : impl_(std::make_unique<Impl>(cfg, geometry)) {}

Experts::~Experts() = default;

const core::VerifyHits& Experts::hits() const { return impl_->hits; }

void Experts::bind(core::Verifier& verifier) {
    verifier.set_no_pcie_share(true);
    impl_->work.plan = verifier.plan_sink();
    impl_->verifier = &verifier;
}

Experts::PrefillBinding Experts::prefill_binding() const {
    auto& p = *impl_;
    const auto slots = p.cache.slots();
    if (!p.static_local() || !p.verifier->stream() || p.cache.sealed() ||
        slots != p.hits.n_slots || slots != p.cache.full_slots() || slots != p.cache.resident() ||
        p.cache.valid() != (slots != 0) || p.hits.h_res != p.residency.data()) {
        throw std::runtime_error("batched prefill requires static local GGUF expert placement and a bound verifier");
    }
    if (slots == static_cast<std::int64_t>(p.residency.size()))
        throw std::runtime_error("batched prefill does not support full expert residency");

    // Use the verifier's host table and original cache, not a second map or
    // slot-stride arithmetic. With zero slots every entry is kNotResident.
    return {&p.source, slots == 0 ? nullptr : &p.cache, p.hits.h_res,
            p.verifier->stream(), p.verifier->device()};
}

void Experts::start_routes(ProbeWindow* probe) {
    auto& p = *impl_;
    if (!p.static_local()) {
        throw std::runtime_error("route recording requires static local expert placement");
    }
    if (!p.routes) p.routes = std::make_unique<RouteWindow>(p.residency, p.hits.n_slots);
    p.routes->start(p.counters());
    p.probe_window = probe;
}

std::span<const std::uint16_t> Experts::finish_routes() {
    if (!impl_->routes) throw std::runtime_error("no expert route window");
    check();
    impl_->probe_window = nullptr;
    return impl_->routes->finish();
}

void Experts::begin_first(FirstProfile& profile, int width) {
    auto& p = *impl_;
    if (!p.static_local()) {
        throw std::runtime_error("first profile requires static local expert placement");
    }
    p.first.begin(profile, width, p.counters<FirstMeter::Counters>());
}

void Experts::end_first() { impl_->first.end(); }
void Experts::discard_first() noexcept { impl_->first.discard(); }

void Experts::dispatch(void* user, const float* x, const std::int32_t* ids, std::int64_t n_tok,
                       std::int64_t k, float* out, std::int64_t layer) noexcept {
    auto& p = *static_cast<Experts*>(user)->impl_;
    if (p.work.failed) return;
    p.work.layers = layer;
    if (p.work.plan == nullptr) {
        p.work.failed = true;
        p.work.fail = "no verifier GPU plan is bound";
        p.work.fail_layer = layer;
        return;
    }
    // Probe validation latches errors without interrupting the flag handshake.
    if (p.probe_window) [[unlikely]]
        p.probe_window->activation(layer, n_tok, k, x);
    // Let the verifier finish its host/device handshake before propagating a callback failure.
    try {
        if (p.first.active()) [[unlikely]] {
            const auto start = std::chrono::steady_clock::now();
            core::expert_pool_dispatch_multi(p.work, x, ids, n_tok, k, out);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (!p.work.failed) {
                p.first.record(layer, n_tok, k, p.counters<FirstMeter::Counters>(),
                               std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
            }
        } else {
            core::expert_pool_dispatch_multi(p.work, x, ids, n_tok, k, out);
        }
        // Inside the callback, after the pool returns but before the verifier releases
        // this ring slot (and can reset cpu_jobs). Never interrupt the flag handshake.
        if (p.routes && p.routes->active() && !p.work.failed) {
            const auto& plan = *p.work.plan;
            p.routes->record(layer, n_tok, k, ids, p.counters(),
                             {plan.cap, plan.cpu_jobs, plan.device_hits_only,
                              plan.counts, plan.dst, plan.tok});
        }
    } catch (...) {
        p.callback_error = std::current_exception();
        p.work.failed = true;
        p.work.fail_layer = layer;
    }
}

void Experts::check() const {
    const auto& p = *impl_;
    if (!p.work.failed) {
        if (p.routes && p.routes->active()) p.routes->check();
        return;
    }
    auto message = "expert dispatch failed at layer " + std::to_string(p.work.fail_layer);
    if (p.work.fail_expert != -1) message += ", expert " + std::to_string(p.work.fail_expert);
    if (p.callback_error) {
        try {
            std::rethrow_exception(p.callback_error);
        } catch (const std::exception& e) {
            message += ": ";
            message += e.what();
        } catch (...) {
            message += ": unknown callback exception";
        }
    } else if (p.work.fail != nullptr) {
        message += ": ";
        message += p.work.fail;
    }
    throw std::runtime_error(message);
}

}  // namespace infer
