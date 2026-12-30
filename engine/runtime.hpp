#pragma once

#include "config.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace infer {

struct BoundarySink;
class HeadObserver;
class StudyFile;

class Runtime {
public:
    explicit Runtime(const Config& config);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    Completion generate(std::span<const std::int32_t> prompt, int max_tokens,
                        BoundarySink* trace = nullptr, HeadObserver* numerical = nullptr,
                        StudyFile* study = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infer
