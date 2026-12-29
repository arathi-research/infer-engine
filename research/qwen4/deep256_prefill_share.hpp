// Cold prompt witness owned by the serial serve thread in the private Linux experiment.
#pragma once

#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace deep256_prefill_share {

class Capture {
public:
    explicit Capture(bool fixed_tape) {
        if (!enabled()) return;
        require(fixed_tape && path_[0] == '/', "expected fixed tape and absolute prefill path");
        const char* share = std::getenv("STRATA_PREFILL_CPU_SHARE");
        require(!share || std::strcmp(share, "0") == 0, "expected default or disabled prefill CPU sharing");
        mode_ = share ? "off" : "auto";
    }

    bool enabled() const { return path_ != nullptr; }

    void begin(int64_t prompt, int64_t embd, int64_t streams, const strata::prefill::PrefillStats& stats) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        const uint32_t one = 1;
        require(*reinterpret_cast<const unsigned char*>(&one) == 1, "little-endian host required");
        require(!rows_ && pos_ == 0 && prompt == tokens + 1 && embd == n_embd && streams == hc,
                "expected one cold prompt with registered geometry");
        before_ = counters(stats);
        rows_.reset(new float[tokens * row_width]);
    }

    void chunk(const float* device_rows, int64_t t, int64_t p, int64_t kva_floor) {
        require(rows_ && device_rows && p == pos_ && t > 0 && t <= tokens - pos_ && kva_floor == 0,
                "unexpected prefill chunk");
        require(cudaMemcpy(rows_.get() + pos_ * row_width, device_rows, t * row_width * sizeof(float),
                           cudaMemcpyDeviceToHost) == cudaSuccess, "copy prefill rows");
        pos_ += t;
        ++chunks_;
    }

    void finish(const strata::prefill::PrefillStats& stats) {
        require(rows_ && pos_ == tokens, "incomplete prefill rows");
        auto delta = counters(stats);
        for (size_t i = 0; i < delta.size(); ++i) {
            require(before_[i] >= 0 && delta[i] >= before_[i], "prefill counters rolled back");
            delta[i] -= before_[i];
        }
        require(delta[0] == tokens && delta[1] == chunks_, "prefill counters disagree with callbacks");

        uint32_t header[] = {0, tokens, n_embd, hc};
        std::memcpy(header, "PRF1", 4);
        const int fd = ::open(path_, O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        require(fd >= 0, "create prefill rows");
        constexpr size_t payload = tokens * row_width * sizeof(float);
        const bool wrote = ::fchmod(fd, 0600) == 0 &&
                           ::write(fd, header, sizeof header) == static_cast<ssize_t>(sizeof header) &&
                           ::write(fd, rows_.get(), payload) == static_cast<ssize_t>(payload);
        const int closed = ::close(fd);
        require(wrote && closed == 0, "write or close prefill rows");
        rows_.reset();

        require(std::fprintf(stderr, "deep256 prefill: %s %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64
                                     " %" PRId64 " %" PRId64 " %" PRId64 "\n",
                             mode_, delta[0], delta[1], delta[2], delta[3], delta[4], delta[5], delta[6]) >= 0 &&
                std::fflush(stderr) == 0, "write prefill marker");
    }

private:
    static constexpr int64_t tokens = 192, n_embd = 2048, hc = 4;
    static constexpr size_t row_width = hc * n_embd;

    static void require(bool ok, const char* reason) {
        if (ok) return;
        std::fprintf(stderr, "deep256 prefill error: %s\n", reason);
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }

    using Counters = std::array<int64_t, 7>;

    static Counters counters(const strata::prefill::PrefillStats& stats) {
        return {stats.tokens, stats.chunks, stats.experts_cpu, stats.experts_resident, stats.experts_streamed,
                stats.experts_dma, stats.cpu_share_readings};
    }

    const char* const path_ = std::getenv("STRATA_PREFILL_ROWS");
    const char* mode_ = nullptr;
    std::unique_ptr<float[]> rows_;
    Counters before_{};
    int64_t pos_ = 0, chunks_ = 0;
};

} // namespace deep256_prefill_share
