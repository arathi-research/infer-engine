#include "runtime.hpp"

#include "boundary.hpp"
#include "experts.hpp"
#include "generation.hpp"
#include "head_observer.hpp"
#include "model.hpp"
#include "placement.hpp"
#include "prefill.hpp"
#include "session_cache.hpp"
#include "session_probe.hpp"
#include "study.hpp"

#include <strata/core/geometry.hpp>
#include <strata/core/native_head.hpp>
#include <strata/core/verify.hpp>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace infer {
namespace core = strata::core;
namespace {
const Config& validate_config(const Config& config) {
    if (config.context <= 0 || config.context > max_context || config.workers <= 0 || config.expert_slots < 0)
        throw std::runtime_error("invalid runtime configuration");
    if (config.auto_expert_slots && config.workers != static_placement_workers)
        throw std::runtime_error("automatic expert placement requires 13 CPU workers");
    if (config.session_gdn != SessionGdn::off &&
        (config.context != max_context || config.session_cache_bytes != (std::size_t{512} << 20)))
        throw std::runtime_error("GDN placement requires a 256K session with a 512 MiB cache");
    if (config.session_probe && !config.session_first)
        throw std::runtime_error("session probe requires the first-token session profile");
    if (config.session_first &&
        (config.context != max_context || config.workers != 13 ||
         (config.expert_slots != 4096 && config.expert_slots != 8192) ||
         config.session_cache_bytes != (std::size_t{512} << 20) ||
         config.session_gdn != SessionGdn::host || config.auto_expert_slots || config.batched_prefill))
        throw std::runtime_error("unsupported first-token session configuration");
    if (config.session_cache_bytes &&
        (config.session_cache_bytes > std::uint64_t{4096} * 1024 * 1024 ||
         config.workers != 13 || (!config.session_first && config.expert_slots != 4096) ||
         config.auto_expert_slots || config.batched_prefill))
        throw std::runtime_error("unsupported native session configuration");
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
    if (!config.auto_expert_slots && !config.session_first) return std::nullopt;
    auto plan = plan_static_residency(config, model, config.batched_prefill);
    if (config.session_first && plan.budget.slots != config.expert_slots)
        throw std::runtime_error("first-token placement changed the requested slot count");
    config.expert_slots = plan.budget.slots;
    report_placement("plan", plan, {plan.before, plan.budget.minimum_device_free + plan.budget.cache_charge,
                                    plan.budget.minimum_host_available,
                                    plan.before.device_free >= placement_vram_floor});
    return plan;
}
}  // namespace

struct Runtime::Impl {
    struct SessionMode {
        SessionDriver driver;
        SessionCache cache;

        SessionMode(const Config& config, Model& model)
            : driver(config), cache(model, config.session_cache_bytes, config.session_gdn == SessionGdn::device) {}
    };

    Config config;
    Model model;
    const std::optional<PlacementPlan> placement;
    Experts experts;
    core::Verifier verifier;
    std::optional<SessionMode> session;
    std::uint64_t generation = 0;
    bool failed = false;
    const bool canary;

    explicit Impl(const Config& cfg, bool canary_mode = false)
        : config(validate_config(cfg)), model(config), placement(configure_placement(config, model)),
          experts(config, model.geometry()), canary(canary_mode) {
        check_placement(PlacementPhase::after_experts);
        std::string err;
        if (!verifier.init(model.weights(), model.geometry(), model.session(), experts.hits(), model.head(),
                           generation_detail::verifier_width, err))
            throw std::runtime_error("verifier init: " + err);
        if (verifier.vocab() != vocabulary_size)
            throw std::runtime_error("verifier vocabulary does not match model contract");
        experts.bind(verifier);
        if (config.session_probe) {
            const auto& g = model.geometry();
            if (g.n_layers != ProbeWindow::layers || g.n_embd != ProbeWindow::embedding ||
                g.n_expert != 256 || verifier.device_hits_active() || std::getenv("STRATA_VERIFY_DEVICE_PLAN"))
                throw std::runtime_error("session probe requires the native host-planned expert geometry");
            // Ordinary doorbells can omit x on all-hit layers. Request full
            // mapped x publication before graph capture; the SDK also uses
            // explicit commit for width 1 in this mode, leaving logits precommit.
            verifier.set_always_publish(true);
        }
        if (config.session_cache_bytes) {
            if (!has_full_head() || !verifier.last_stage() || verifier.ar_live())
                throw std::runtime_error("unsupported native session verifier or head");
            session.emplace(config, model);
        }
        if (canary) {
            if (!has_full_head() || !verifier.last_stage() || verifier.ar_live())
                throw std::runtime_error("unsupported canary verifier or head");
            reset();
        }
        check_placement(PlacementPhase::after_verifier);
    }

    bool has_full_head() const {
        const auto* head = model.head();
        return head && head->loaded() && !head->on_host() && !head->is_split() && !head->bitplane() &&
               head->type() == 14 && head->row_bytes() == 1680 &&
               head->weight_bytes() == std::uint64_t(vocabulary_size) * 1680 &&
               head->device() >= 0 && head->device() == verifier.device();
    }

    void wait() {
        std::string err;
        if (!verifier.wait_commit(err))
            throw std::runtime_error("verifier wait: " + err);
    }

    void reset() { model.reset(); }

    template<class BeforeCommit>
    std::size_t run(std::span<const std::int32_t> tokens, std::int64_t pos,
                    std::span<std::int32_t> out, const BeforeCommit& before_commit, FirstProfile* first = nullptr) {
        using Clock = std::chrono::steady_clock;
        const auto ns_since = [](Clock::time_point start) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        };
        std::string err;
        const auto width = static_cast<int>(tokens.size());
        const auto verify = [&] {
            if (!verifier.run(width, tokens.data(), pos, &Experts::dispatch, &experts, out.data(), err))
                throw std::runtime_error("verifier run: " + err);
        };
        if (first) {
            // The SDK times each doorbell wait before dispatching that layer.
            // Its broader pool timer includes PLE gathers, so time dispatch separately.
            const double before = verifier.ms_wait;
            experts.begin_first(*first, width);
            try {
                const auto started = Clock::now();
                verify();
                first->run_ns += ns_since(started);
                experts.check();
            } catch (...) {
                experts.discard_first();
                throw;
            }
            experts.end_first();
            const double delta = (verifier.ms_wait - before) * 1000000.0;
            if (!std::isfinite(delta) || delta < 0 ||
                delta >= static_cast<double>(std::numeric_limits<std::int64_t>::max()))
                throw std::runtime_error("invalid verifier doorbell timing");
            first->doorbell_ns += static_cast<std::uint64_t>(std::llround(delta));
        } else {
            verify();
            experts.check();
        }
        if (verifier.nonfinite_row() >= 0)
            throw std::runtime_error("nonfinite verifier logits");
        for (auto id : out)
            if (!generation_detail::valid_token(id))
                throw std::runtime_error("missing or out-of-vocabulary verifier pick");
        before_commit();
        const auto started = first ? Clock::now() : Clock::time_point{};
        if (!verifier.commit(width, err))
            throw std::runtime_error("verifier commit: " + err);
        if (first) first->commit_ns += ns_since(started);
        return tokens.size();
    }

    struct SessionBackend {
        Impl& p;
        SessionProbe* probe;

        void wait() { p.wait(); }
        void reset() { p.reset(); }

        std::size_t run(std::span<const std::int32_t> tokens, std::int64_t pos,
                        std::span<std::int32_t> out, FirstProfile* profile = nullptr) {
            auto* window = probe ? probe->watch(pos, static_cast<int>(tokens.size())) : nullptr;
            if (window) p.experts.start_routes(window);
            return p.run(tokens, pos, out, [&] {
                if (window)
                    probe->observe(p.experts.finish_routes(), out.back(), [&](int row, float* scores) {
                        return p.verifier.copy_logits(row, scores);
                    });
            }, profile);
        }

        std::size_t run_first(std::span<const std::int32_t> tokens, std::int64_t pos,
                              std::span<std::int32_t> out, FirstProfile& profile) {
            return run(tokens, pos, out, &profile);
        }
    };

    void check_placement(PlacementPhase phase) const {
        if (!placement) return;
        const char* name = phase == PlacementPhase::after_experts ? "after_experts" :
                           phase == PlacementPhase::after_verifier ? "after_verifier" : "request_fence";
        const auto reading = measure_static_residency(*placement, experts.hits(), phase);
        report_placement(name, *placement, reading);
        if (!reading.acceptable())
            throw std::runtime_error(std::string("expert placement: insufficient headroom at ") + name);
    }
};

Runtime::Runtime(const Config& config) : impl_(std::make_unique<Impl>(config)) {}

Runtime::Runtime(CanaryPaths paths)
    : impl_(std::make_unique<Impl>(Config{
          .pack = std::move(paths.pack), .native = std::move(paths.native),
          .ple_gguf = std::move(paths.ple_gguf), .context = max_context, .workers = 13,
          .expert_slots = 4096, .batched_prefill = false, .auto_expert_slots = false,
          .session_cache_bytes = 0, .session_gdn = SessionGdn::off, .session_first = false,
      }, true)) {}

Runtime::~Runtime() = default;

Completion Runtime::generate(std::span<const std::int32_t> prompt, int max_tokens,
                             BoundarySink* trace, HeadObserver* numerical, StudyFile* study) {
    if (impl_->session)
        throw std::runtime_error("ordinary generation is disabled in native session mode");
    if (impl_->canary)
        throw std::runtime_error("ordinary generation is disabled in canary mode");

    struct NativeSession {
        Impl& p;
        BoundarySink* trace;
        HeadObserver* numerical;
        StudyFile* study;

        void wait() { p.wait(); }

        void begin(int max_tokens, std::span<const std::int32_t> prompt) {
            if (p.placement && (trace || numerical))
                throw std::runtime_error("automatic expert placement does not support legacy observers");
            if (numerical && !trace) throw std::runtime_error("head capture requires boundary capture");
            if ((p.config.batched_prefill || study) && (trace || numerical))
                throw std::runtime_error("batched prefill and study do not support legacy observers");
            if (study && !p.has_full_head()) throw std::runtime_error("unsupported study head");
            // Zero-doorbell graphs bypass the callbacks that supply route evidence.
            if ((trace || study) && (p.config.expert_slots == 40 * 256 || p.verifier.ar_live()))
                throw std::runtime_error("route capture does not support full expert residency");
            p.reset();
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
            if (trace || study) p.experts.start_routes();
            return p.run(tokens, pos, out, [&] {
                if (numerical) numerical->capture(p.model.head(), p.verifier, p.generation, pos, out);
                if (study) study->step(p.verifier, pos, tokens, out, p.experts.finish_routes());
            });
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

Completion Runtime::generate_canary(std::span<const std::int32_t> prompt, int max_tokens, TokenStream stream) {
    auto& p = *impl_;
    if (!p.canary) throw std::runtime_error("canary generation is disabled");
    struct ThrowawaySession : Impl::SessionBackend {
        // Startup resets the first request; each fenced request resets its successor.
        void fence(const Completion&, const GenerationProgress&) { reset(); }
    } session{{p, nullptr}};
    struct StreamOutput {
        TokenStream stream;
        bool cancelled() const { return stream.cancelled(stream.context); }
        void token(Completion&, std::int32_t id) const { stream.token(stream.context, id); }
    };

    return generation_detail::run_session(prompt, max_tokens, p.config.context, p.failed, session, false,
                                          StreamOutput{stream});
}

SessionResult Runtime::generate_session(const SessionRequest& request, std::span<const std::int32_t> ids,
                                       SessionProbe* probe) {
    auto& p = *impl_;
    if (!p.session) throw std::runtime_error("native session mode is disabled");
    if (p.failed) throw std::runtime_error("runtime cannot be reused after inference failure");
    if (p.config.session_probe != (probe != nullptr)) throw std::runtime_error("native session probe mode mismatch");
    try {
        if (probe) probe->begin(request, ids.size());
        Impl::SessionBackend backend{p, probe};
        auto result = p.session->driver.run(request, ids, backend, p.session->cache);
        if (probe) probe->finish(result.committed, result.reused, result.completion);
        if (p.config.session_first) p.check_placement(PlacementPhase::request_fence);
        return result;
    } catch (...) {
        p.failed = true;
        throw;
    }
}

}  // namespace infer
