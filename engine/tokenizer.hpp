#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infer {

class Tokenizer {
public:
    explicit Tokenizer(const std::string& pack);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<std::int32_t> encode(std::string_view text, bool raw) const;
    std::string decode(std::span<const std::int32_t> ids) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infer
