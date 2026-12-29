#pragma once

#include <cstdint>
#include <span>

namespace strata::core { class NativeHead; class Verifier; }

namespace infer {
class HeadObserver {
public:
    virtual ~HeadObserver() = default;
    virtual void capture(const strata::core::NativeHead* head, const strata::core::Verifier& verifier,
                         std::uint64_t generation, std::int64_t position,
                         std::span<const std::int32_t> picks) = 0;
};
}
