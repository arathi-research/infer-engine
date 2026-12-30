#pragma once

#include <cstdint>
#include <memory>
#include <span>

namespace strata::core {
class ExpertCache;
class ExpertSource;
struct ModelGeometry;
struct VerifyHits;
class Verifier;
}  // namespace strata::core

namespace infer {

class BatchedPrefill;
struct Config;
struct FirstProfile;
struct ProbeWindow;

class Experts {
public:
    Experts(const Config& cfg, const strata::core::ModelGeometry& geometry);
    ~Experts();
    Experts(const Experts&) = delete;
    Experts& operator=(const Experts&) = delete;

    const strata::core::VerifyHits& hits() const;
    void bind(strata::core::Verifier& verifier);
    static void dispatch(void* user, const float* x, const std::int32_t* ids, std::int64_t n_tok,
                         std::int64_t k, float* out, std::int64_t layer) noexcept;
    void check() const;

    void start_routes(ProbeWindow* probe = nullptr);
    std::span<const std::uint16_t> finish_routes();
    void begin_first(FirstProfile& profile, int width);
    void end_first();
    void discard_first() noexcept;

private:
    friend class BatchedPrefill;
    struct PrefillBinding {
        strata::core::ExpertSource* source;
        const strata::core::ExpertCache* cache;
        const std::int32_t* residency;
        void* stream;
        int device;
    };
    PrefillBinding prefill_binding() const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infer
