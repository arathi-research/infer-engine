#include "runtime.hpp"

#include "experts.hpp"
#include "generation.hpp"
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
    bool failed = false;

    explicit Impl(const Config& cfg)
        : config(validate_config(cfg)), model(config), experts(config, model.geometry()) {
        std::string err;
        if (!verifier.init(model.weights(), model.geometry(), model.session(), experts.hits(), model.head(), 8, err))
            throw std::runtime_error("verifier init: " + err);
        if (verifier.vocab() != vocabulary_size)
            throw std::runtime_error("verifier vocabulary does not match model contract");
        experts.bind(verifier);
    }
};

Runtime::Runtime(const Config& config) : impl_(std::make_unique<Impl>(config)) {}
Runtime::~Runtime() = default;

Completion Runtime::generate(std::span<const std::int32_t> prompt, int max_tokens) {
    // Reject invalid requests before touching any device state.
    if (prompt.empty() || prompt.size() >= static_cast<std::size_t>(impl_->config.context) || max_tokens <= 0)
        throw std::runtime_error("invalid prompt or generation limit");
    for (auto id : prompt)
        if (id < 0 || id >= vocabulary_size)
            throw std::runtime_error("prompt token outside vocabulary");
    if (impl_->failed) throw std::runtime_error("runtime cannot be reused after inference failure");
    try {
        std::string err;
        if (!impl_->verifier.wait_commit(err))
            throw std::runtime_error("verifier wait: " + err);
        impl_->model.reset();
        auto completion = drive_generation(prompt, max_tokens, impl_->config.context,
            [this](std::span<const std::int32_t> tokens, std::int64_t pos, std::span<std::int32_t> out) {
                std::string run_err;
                if (!impl_->verifier.run(static_cast<int>(tokens.size()), tokens.data(), pos,
                                         &Experts::dispatch, &impl_->experts, out.data(), run_err))
                    throw std::runtime_error("verifier run: " + run_err);
                impl_->experts.check();
                if (impl_->verifier.nonfinite_row() >= 0)
                    throw std::runtime_error("nonfinite verifier logits");
                if (!impl_->verifier.commit(static_cast<int>(tokens.size()), run_err))
                    throw std::runtime_error("verifier commit: " + run_err);
            });
        if (!impl_->verifier.wait_commit(err))
            throw std::runtime_error("verifier wait: " + err);
        return completion;
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

}  // namespace infer
