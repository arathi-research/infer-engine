#include "runtime.hpp"

#include "boundary.hpp"
#include "experts.hpp"
#include "generation.hpp"
#include "head_observer.hpp"
#include "model.hpp"
#include "placement.hpp"
#include "prefill.hpp"
#include "study.hpp"

#include <strata/core/native_head.hpp>
#include <strata/core/verify.hpp>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

namespace infer {
namespace core = strata::core;
namespace {
const Config& validate_config(const Config& config) {
    if (config.context <= 0 || config.context > max_context || config.workers <= 0 || config.expert_slots < 0)
        throw std::runtime_error("invalid runtime configuration");
    if (config.auto_expert_slots && config.workers != static_placement_workers)
        throw std::runtime_error("automatic expert placement requires 13 CPU workers");
    if (!core::Verifier::nan_guard_on())
        throw std::runtime_error("verifier nonfinite guard is disabled");
    return config;
}

void report_placement(const char* phase, const PlacementPlan& plan, const PlacementHeadroom& reading) {
    std::fprintf(stderr,
        "placement {\"phase\":\"%s\",\"slots\":%d,\"stride\":%" PRIu64 ",\"cache_bytes\":%" PRIu64
        ",\"device_free\":%" PRIu64 ",\"host_free\":%" PRIu64
        ",\"device_required\":%" PRIu64 ",\"host_required\":%" PRIu64
        ",\"device_floor\":%" PRIu64 ",\"device_target\":%" PRIu64
        ",\"verifier_bytes\":%" PRIu64 ",\"prefill_bytes\":%" PRIu64 ",\"graph_bytes\":%" PRIu64
        ",\"session_bytes\":%" PRIu64 ",\"ple_bytes\":%" PRIu64 ",\"planned_device_free\":%" PRIu64
        ",\"hard_floor_met\":%s,\"acceptable\":%s}\n",
        phase, plan.budget.slots, plan.inputs.slot_bytes, plan.budget.cache_bytes,
        reading.actual.device_free, reading.actual.host_available, reading.device_required, reading.host_required,
        placement_vram_floor, placement_vram_target, plan.inputs.verifier.device, plan.inputs.prefill.device,
        plan.inputs.graphs.device, plan.session_device_bytes, plan.ple_device_bytes, plan.budget.projected_device_free,
        reading.hard_floor_met ? "true" : "false", reading.acceptable() ? "true" : "false");
}

std::optional<PlacementPlan> configure_placement(Config& config, Model& model) {
    if (!config.auto_expert_slots) return std::nullopt;
    auto plan = plan_static_residency(config, model, config.batched_prefill);
    config.expert_slots = plan.budget.slots;
    report_placement("plan", plan, {plan.before, plan.budget.minimum_device_free + plan.budget.cache_charge,
                                    plan.budget.minimum_host_available,
                                    plan.before.device_free >= placement_vram_floor});
    return plan;
}
}  // namespace

struct Runtime::Impl {
    Config config;
    Model model;
    const std::optional<PlacementPlan> placement;
    Experts experts;
    core::Verifier verifier;
    std::uint64_t generation = 0;
    bool failed = false;

    explicit Impl(const Config& cfg)
        : config(validate_config(cfg)), model(config), placement(configure_placement(config, model)),
          experts(config, model.geometry()) {
        check_placement(PlacementPhase::after_experts);
        std::string err;
        if (!verifier.init(model.weights(), model.geometry(), model.session(), experts.hits(), model.head(),
                           generation_detail::verifier_width, err))
            throw std::runtime_error("verifier init: " + err);
        if (verifier.vocab() != vocabulary_size)
            throw std::runtime_error("verifier vocabulary does not match model contract");
        experts.bind(verifier);
        check_placement(PlacementPhase::after_verifier);
    }

    void check_placement(PlacementPhase phase) const {
        if (!placement) return;
        const char* name = phase == PlacementPhase::after_experts ? "after_experts" :
                           phase == PlacementPhase::after_verifier ? "after_verifier" : "request_fence";
        const auto reading = measure_static_residency(*placement, experts.hits(), phase);
        report_placement(name, *placement, reading);
        if (!reading.acceptable())
            throw std::runtime_error(std::string("automatic expert placement: insufficient headroom at ") + name);
    }
};

Runtime::Runtime(const Config& config) : impl_(std::make_unique<Impl>(config)) {}
Runtime::~Runtime() = default;

Completion Runtime::generate(std::span<const std::int32_t> prompt, int max_tokens,
                             BoundarySink* trace, HeadObserver* numerical, StudyFile* study) {
    struct NativeSession {
        Impl& p;
        BoundarySink* trace;
        HeadObserver* numerical;
        StudyFile* study;

        void wait() {
            std::string err;
            if (!p.verifier.wait_commit(err))
                throw std::runtime_error("verifier wait: " + err);
        }

        void begin(int max_tokens, std::span<const std::int32_t> prompt) {
            if (p.placement && (trace || numerical))
                throw std::runtime_error("automatic expert placement does not support legacy observers");
            if (numerical && !trace) throw std::runtime_error("head capture requires boundary capture");
            if ((p.config.batched_prefill || study) && (trace || numerical))
                throw std::runtime_error("batched prefill and study do not support legacy observers");
            if (study) {
                const auto* head = p.model.head();
                if (!head || !head->loaded() || head->on_host() || head->is_split() || head->bitplane() ||
                    head->type() != 14 || head->row_bytes() != 1680 ||
                    head->weight_bytes() != std::uint64_t(vocabulary_size) * 1680 || head->device() < 0 ||
                    head->device() != p.verifier.device())
                    throw std::runtime_error("unsupported study head");
            }
            // Zero-doorbell graphs bypass the callbacks that supply route evidence.
            if ((trace || study) && (p.config.expert_slots == 40 * 256 || p.verifier.ar_live()))
                throw std::runtime_error("route capture does not support full expert residency");
            p.model.reset();
            ++p.generation;
            if (trace) trace->begin(p.generation, p.config.context, max_tokens, prompt.size());
            if (study) study->begin(p.generation, prompt,
                                    std::min(max_tokens, p.config.context - static_cast<int>(prompt.size())),
                                    p.config.batched_prefill, p.config.expert_slots);
        }

        void prefix(std::span<const std::int32_t> prompt, bool batched) {
            PrefillStats stats;
            if (batched && prompt.size() > 1) {
                BatchedPrefill prefill(p.model, p.experts);
                stats = prefill.run(prompt.first(prompt.size() - 1), 0);
            }
            if (study) study->prefix(stats);
        }

        std::size_t run(std::span<const std::int32_t> tokens, std::int64_t pos, std::span<std::int32_t> out) {
            std::string err;
            const auto width = static_cast<int>(tokens.size());
            if (trace || study) p.experts.start_routes();
            if (!p.verifier.run(width, tokens.data(), pos, &Experts::dispatch, &p.experts, out.data(), err))
                throw std::runtime_error("verifier run: " + err);
            p.experts.check();
            if (p.verifier.nonfinite_row() >= 0)
                throw std::runtime_error("nonfinite verifier logits");
            for (auto id : out)
                if (!generation_detail::valid_token(id))
                    throw std::runtime_error("missing or out-of-vocabulary verifier pick");
            if (numerical) numerical->capture(p.model.head(), p.verifier, p.generation, pos, out);
            if (study) study->step(p.verifier, pos, tokens, out, p.experts.finish_routes());
            if (!p.verifier.commit(width, err))
                throw std::runtime_error("verifier commit: " + err);
            return tokens.size();
        }

        void window(std::int64_t pos, std::span<const std::int32_t> tokens, std::span<const std::int32_t> picks) {
            if (trace) trace->window(pos, tokens, picks, p.experts.finish_routes());
        }

        void fence(const Completion& result, const GenerationProgress& progress) {
            p.check_placement(PlacementPhase::request_fence);
            if (trace) trace->fence(result, progress.committed, progress.pending);
            if (study) study->fence(result, progress.committed, progress.pending);
        }
    } session{*impl_, trace, numerical, study};

    return generation_detail::run_session(prompt, max_tokens, impl_->config.context, impl_->failed, session,
                                          impl_->config.batched_prefill);
}

}  // namespace infer
