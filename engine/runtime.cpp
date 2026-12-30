#include "runtime.hpp"

#include "boundary.hpp"
#include "experts.hpp"
#include "generation.hpp"
#include "head_observer.hpp"
#include "model.hpp"

#include <strata/core/verify.hpp>

#include <stdexcept>
#include <string>

namespace infer {
namespace core = strata::core;
namespace {
const Config& validate_config(const Config& config) {
    if (config.context <= 0 || config.context > max_context || config.workers <= 0 || config.expert_slots < 0)
        throw std::runtime_error("invalid runtime configuration");
    if (!core::Verifier::nan_guard_on())
        throw std::runtime_error("verifier nonfinite guard is disabled");
    return config;
}
}  // namespace

struct Runtime::Impl {
    Config config;
    Model model;
    Experts experts;
    core::Verifier verifier;
    std::uint64_t generation = 0;
    bool failed = false;

    explicit Impl(const Config& cfg)
        : config(validate_config(cfg)), model(config), experts(config, model.geometry()) {
        std::string err;
        if (!verifier.init(model.weights(), model.geometry(), model.session(), experts.hits(), model.head(),
                           generation_detail::verifier_width, err))
            throw std::runtime_error("verifier init: " + err);
        if (verifier.vocab() != vocabulary_size)
            throw std::runtime_error("verifier vocabulary does not match model contract");
        experts.bind(verifier);
    }
};

Runtime::Runtime(const Config& config) : impl_(std::make_unique<Impl>(config)) {}
Runtime::~Runtime() = default;

Completion Runtime::generate(std::span<const std::int32_t> prompt, int max_tokens,
                             BoundarySink* trace, HeadObserver* numerical) {
    if (numerical && !trace) throw std::runtime_error("head capture requires boundary capture");
    struct NativeSession {
        Impl& p;
        BoundarySink* trace;
        HeadObserver* numerical;

        void wait() {
            std::string err;
            if (!p.verifier.wait_commit(err))
                throw std::runtime_error("verifier wait: " + err);
        }

        void begin(int max_tokens, std::size_t prompt_tokens) {
            // Zero-doorbell graphs bypass the callbacks that supply route evidence.
            if (trace && (p.config.expert_slots == 40 * 256 || p.verifier.ar_live()))
                throw std::runtime_error("boundary capture does not support full expert residency");
            p.model.reset();
            ++p.generation;
            if (trace) trace->begin(p.generation, p.config.context, max_tokens, prompt_tokens);
        }

        std::size_t run(std::span<const std::int32_t> tokens, std::int64_t pos, std::span<std::int32_t> out) {
            std::string err;
            const auto width = static_cast<int>(tokens.size());
            if (trace) p.experts.start_routes();
            if (!p.verifier.run(width, tokens.data(), pos, &Experts::dispatch, &p.experts, out.data(), err))
                throw std::runtime_error("verifier run: " + err);
            p.experts.check();
            if (p.verifier.nonfinite_row() >= 0)
                throw std::runtime_error("nonfinite verifier logits");
            for (auto id : out)
                if (!generation_detail::valid_token(id))
                    throw std::runtime_error("missing or out-of-vocabulary verifier pick");
            if (numerical) numerical->capture(p.model.head(), p.verifier, p.generation, pos, out);
            if (!p.verifier.commit(width, err))
                throw std::runtime_error("verifier commit: " + err);
            return tokens.size();
        }

        void window(std::int64_t pos, std::span<const std::int32_t> tokens, std::span<const std::int32_t> picks) {
            if (trace) trace->window(pos, tokens, picks, p.experts.finish_routes());
        }

        void fence(const Completion& result, const GenerationProgress& progress) {
            if (trace) trace->fence(result, progress.committed, progress.pending);
        }
    } session{*impl_, trace, numerical};

    return generation_detail::run_session(prompt, max_tokens, impl_->config.context, impl_->failed, session);
}

}  // namespace infer
