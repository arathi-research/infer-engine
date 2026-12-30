#pragma once

#include "config.hpp"
#include "prefill.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::core { class Verifier; }

namespace infer {

class StudyFile {
public:
    StudyFile(const std::string& path, const std::string& binding);
    StudyFile(const StudyFile&) = delete;
    StudyFile& operator=(const StudyFile&) = delete;

    // The prompt must remain live and unchanged through the request fence.
    void begin(std::uint64_t generation, std::span<const std::int32_t> prompt,
               int limit, bool batched, int slots);
    void prefix(const PrefillStats& stats);
    // Observe the live result after run() and before commit() or another run().
    void step(const strata::core::Verifier& verifier, std::int64_t position,
              std::span<const std::int32_t> inputs, std::span<const std::int32_t> picks,
              std::span<const std::uint16_t> routes);
    void fence(const Completion& result, std::int64_t committed, std::int32_t pending);
    void close();

private:
    struct Output {
        int fd = -1;
        ~Output();
        void create(const std::string& path);
        void seal(std::size_t bytes);
    } json_, logits_output_;

    enum class State { ready, prefix, active, terminal, failed, closed };
    using Clock = std::chrono::steady_clock;
    void enter(State required);
    std::int64_t elapsed_ns() const;

    State state_ = State::ready;
    Clock::time_point start_;
    std::string binding_;
    std::span<const std::int32_t> prompt_;
    PrefillStats prefix_;
    std::vector<std::int32_t> picks_;
    std::string routes_;
    std::unique_ptr<float[]> logits_;
    std::uint64_t generation_ = 0;
    std::size_t json_bytes_ = 0, panel_picks_ = 0;
    std::int64_t position_ = 0, windows_ = 0, prefill_ns_ = 0;
    int limit_ = 0, slots_ = 0, device_ = -1;
    bool batched_ = false;
};

}  // namespace infer
