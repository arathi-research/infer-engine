#pragma once

#include "head_observer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace infer {
// Portable row recorder. A failed operation permanently prevents finalization.
class HeadRowWriter {
public:
    HeadRowWriter(const std::string& path, const std::string& binding);
    ~HeadRowWriter();
    HeadRowWriter(const HeadRowWriter&) = delete;
    HeadRowWriter& operator=(const HeadRowWriter&) = delete;
    void row(std::uint64_t generation, std::int64_t position, std::int32_t pick,
             int type, std::span<const float> logits);
    void close();
    void fail() noexcept { failed_ = true; }
private:
    void write_bytes(const void* data, std::size_t size);
    int fd_ = -1;
    bool failed_ = false;
    bool closed_ = false;
    std::uint32_t count_ = 0;
    std::uint64_t generation_ = 0;
    std::int64_t next_position_ = 0;
};

class HeadFile final : public HeadObserver {
public:
    HeadFile(const std::string& path, const std::string& binding);
    void close();
    void capture(const strata::core::NativeHead* head, const strata::core::Verifier& verifier,
                 std::uint64_t generation, std::int64_t position,
                 std::span<const std::int32_t> picks) override;
private:
    HeadRowWriter writer_;
    std::vector<float> scratch_;
};
}
