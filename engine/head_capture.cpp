#include "head.hpp"
#include "config.hpp"

#include <strata/core/native_head.hpp>
#include <strata/core/verify.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infer {
HeadFile::HeadFile(const std::string& path, const std::string& binding)
    : writer_(path, binding), scratch_(vocabulary_size) {}

void HeadFile::close() { writer_.close(); }

void HeadFile::capture(const strata::core::NativeHead* head, const strata::core::Verifier& verifier,
                       std::uint64_t generation, std::int64_t position,
                       std::span<const std::int32_t> picks) {
    try {
        int device = -1;
        if (!head || !head->loaded() || head->on_host() || head->is_split() || head->bitplane() ||
            head->type() != 14 || head->row_bytes() != 1680 ||
            head->weight_bytes() != std::uint64_t(vocabulary_size) * 1680 ||
            !verifier.last_stage() || verifier.vocab() != vocabulary_size ||
            head->device() < 0 || verifier.device() != head->device() ||
            cudaGetDevice(&device) != cudaSuccess || device != head->device() ||
            picks.empty() || picks.size() > 8 || picks.size() > static_cast<std::size_t>(verifier.max_t()) ||
            position < 0 || position >= max_context || picks.size() > static_cast<std::size_t>(max_context - position))
            throw std::runtime_error("unsupported head capture");
        for (std::size_t i = 0; i < picks.size(); ++i) {
            std::fill(scratch_.begin(), scratch_.end(), std::numeric_limits<float>::quiet_NaN());
            if (!verifier.copy_logits(static_cast<int>(i), scratch_.data()))
                throw std::runtime_error("head readback failed");
            writer_.row(generation, position + static_cast<std::int64_t>(i), picks[i], head->type(), scratch_);
        }
    } catch (...) {
        writer_.fail();
        throw;
    }
}
}
