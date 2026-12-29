#pragma once

#include <memory>

namespace strata::core {
struct ModelGeometry;
class WeightTable;
struct SessionState;
}

namespace infer {
struct Config;

class Ple {
public:
    Ple(const Config&, const strata::core::ModelGeometry&, const strata::core::WeightTable&,
        strata::core::SessionState&);
    ~Ple();
    Ple(const Ple&) = delete;
    Ple& operator=(const Ple&) = delete;
    void finish(strata::core::SessionState&);
    void reset(strata::core::SessionState&);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace infer
