#pragma once

#include "config.hpp"

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace infer {

struct BoundarySink {
    virtual ~BoundarySink() = default;
    virtual void begin(std::uint64_t generation, int context, int max_tokens,
                       std::size_t prompt_tokens) = 0;
    virtual void window(std::int64_t position, std::span<const std::int32_t> inputs,
                        std::span<const std::int32_t> picks,
                        std::span<const std::uint16_t> routes) = 0;
    virtual void fence(const Completion& result, std::int64_t committed, std::int32_t pending) = 0;
};

class BoundaryFile final : public BoundarySink {
public:
    BoundaryFile(const std::string& path, const std::string& binding);
    BoundaryFile(const BoundaryFile&) = delete;
    BoundaryFile& operator=(const BoundaryFile&) = delete;

    void begin(std::uint64_t generation, int context, int max_tokens,
               std::size_t prompt_tokens) override;
    void window(std::int64_t position, std::span<const std::int32_t> inputs,
                std::span<const std::int32_t> picks,
                std::span<const std::uint16_t> routes) override;
    void fence(const Completion& result, std::int64_t committed, std::int32_t pending) override;
    void close();

private:
    struct Output {
        int fd = -1;
        ~Output();
    } output_;
    enum class State { ready, active, terminal, failed, closed };
    State state_ = State::ready;
    std::string line_;
    std::size_t bytes_ = 0;
    std::int64_t last_ns_ = 0;
    std::uint64_t generation_ = 0;
    int context_ = 0;
    std::int64_t prompt_ = 0, position_ = 0;
    std::size_t limit_ = 0;
    Completion expected_;
    std::bitset<256> seen_[40][2];  // layer, CPU/GPU; placement is static across requests

    void enter(State required);
    void emit();
    void append_routes(std::span<const std::uint16_t> routes, std::size_t width);
};

}  // namespace infer
