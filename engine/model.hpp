#pragma once

#include <memory>

namespace strata::core {
struct ModelGeometry;
class NativeHead;
struct SessionState;
class WeightTable;
}  // namespace strata::core

namespace infer {
struct Config;

class Model {
public:
    explicit Model(const Config&);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const strata::core::ModelGeometry& geometry() const;
    const strata::core::WeightTable& weights() const;
    strata::core::SessionState& session();
    const strata::core::NativeHead* head() const;
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace infer
