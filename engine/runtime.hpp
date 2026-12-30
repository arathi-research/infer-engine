#pragma once

#include "config.hpp"
#include "session_driver.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace infer {

struct BoundarySink;
class HeadObserver;
class SessionProbe;
class StudyFile;

class Runtime {
public:
    struct CanaryPaths {
        std::string pack;
        std::string native;
        std::string ple_gguf;
    };

    struct TokenStream {
        void* context;
        bool (*cancelled)(void*);
        void (*token)(void*, std::int32_t);
    };

    explicit Runtime(const Config& config);
    explicit Runtime(CanaryPaths paths);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    Completion generate(std::span<const std::int32_t> prompt, int max_tokens,
                        BoundarySink* trace = nullptr, HeadObserver* numerical = nullptr,
                        StudyFile* study = nullptr);
    // IDs go to stream.token, not to the return value. The return is fenced and the session reset.
    Completion generate_canary(std::span<const std::int32_t> prompt, int max_tokens, TokenStream stream);
    SessionResult generate_session(const SessionRequest& request, std::span<const std::int32_t> ids,
                                   SessionProbe* probe = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infer
