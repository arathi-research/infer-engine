#pragma once

#include "config.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace infer {

class Runtime {
public:
    explicit Runtime(const Config& config);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    Completion generate(std::span<const std::int32_t> prompt, int max_tokens);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infer
