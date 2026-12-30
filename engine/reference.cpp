#include "reference.hpp"

#include "experts.hpp"
#include "head_observer.hpp"
#include "model.hpp"

#include <strata/core/verify.hpp>

#include <string>

namespace infer {
namespace core = strata::core;
namespace {

const Config& checked_config(const Config& config) {
    if (config.context != max_context || config.expert_slots != 4096 || config.workers != 13)
        throw std::runtime_error("reference requires the pinned diagnostic configuration");
    if (!core::Verifier::nan_guard_on())
        throw std::runtime_error("reference requires the verifier nonfinite guard");
    return config;
}

}  // namespace

struct Reference::Impl {
    Model model;
    Experts experts;
    core::Verifier verifier;
    reference_detail::Control control;

    explicit Impl(const Config& config)
        : model(checked_config(config)), experts(config, model.geometry()), control(config.context) {
        std::string error;
        if (!verifier.init(model.weights(), model.geometry(), model.session(), experts.hits(), model.head(),
                           reference_detail::prompt_width, error))
            throw std::runtime_error("reference verifier init: " + error);
        if (verifier.vocab() != vocabulary_size)
            throw std::runtime_error("reference verifier vocabulary does not match model contract");
        experts.bind(verifier);
    }

    struct Backend {
        Impl& session;
        HeadObserver& numerical;
        std::string error;

        void wait_commit() {
            if (!session.verifier.wait_commit(error))
                throw std::runtime_error("reference verifier wait: " + error);
        }

        void reset() { session.model.reset(); }
        void start_routes() { session.experts.start_routes(); }

        std::size_t run(std::span<const std::int32_t> inputs, std::int64_t position,
                        std::span<std::int32_t> picks) {
            // Successful native run covers all T rows; it has no partial-success return.
            if (!session.verifier.run(static_cast<int>(inputs.size()), inputs.data(), position,
                                      &Experts::dispatch, &session.experts, picks.data(), error))
                throw std::runtime_error("reference verifier run: " + error);
            return inputs.size();
        }

        void check_callbacks() { session.experts.check(); }
        int nonfinite_row() const { return session.verifier.nonfinite_row(); }

        void capture_head(std::uint64_t generation, std::int64_t position,
                          std::span<const std::int32_t> picks) {
            numerical.capture(session.model.head(), session.verifier, generation, position, picks);
        }

        void commit(std::size_t width) {
            if (!session.verifier.commit(static_cast<int>(width), error))
                throw std::runtime_error("reference verifier commit: " + error);
        }

        std::span<const std::uint16_t> finish_routes() { return session.experts.finish_routes(); }
    };
};

Reference::Reference(const Config& config) : impl_(std::make_unique<Impl>(config)) {}
Reference::~Reference() = default;

Completion Reference::generate(std::span<const std::int32_t> prompt, int max_tokens,
                               BoundarySink* trace, HeadObserver* numerical) {
    if (!trace || !numerical) throw std::runtime_error("reference requires boundary and head observation");
    Impl::Backend backend{*impl_, *numerical, {}};
    return impl_->control.generate(prompt, max_tokens, *trace, backend);
}

}  // namespace infer
