#pragma once

#include <cstdint>
#include <span>

namespace infer {

class Experts;
class Model;

struct PrefillStats {
    std::int64_t tokens = 0;
    std::int64_t chunks = 0;
    std::int64_t resident = 0;  // expert-layer groups, not token routes
    std::int64_t streamed = 0;  // expert blob copies, including any speculative reads
    std::int64_t cpu = 0;
    std::int64_t readings = 0;  // CPU share balance measurements
};

class BatchedPrefill {
public:
    BatchedPrefill(Model& model, Experts& experts) : model_(model), experts_(experts) {}

    // Run a nonempty cold prefix of a reset session. The caller has validated
    // the token IDs and will run the final prompt token through the verifier.
    PrefillStats run(std::span<const std::int32_t> tokens, std::int64_t position);

private:
    Model& model_;
    Experts& experts_;
};

}  // namespace infer
