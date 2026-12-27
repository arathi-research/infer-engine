// Offline singleton down-projection replay on one pinned hybrid core.
#include "deep256_single_common.hpp"

#include <algorithm>
#include <limits>

namespace {
struct Slice {
    const char* name;
    size_t first, count;
};
constexpr size_t kReplayJobs = 192;
constexpr std::array<Slice, 4> kSlices{{
    {"early", 0, kReplayJobs},
    {"late", kReplayJobs, kReplayJobs},
    {"warm", 2 * kReplayJobs, kExperts},
    {"rotating", 2 * kReplayJobs + kExperts, kExperts},
}};
constexpr size_t kPlanJobs = 2 * kReplayJobs + 2 * kExperts;
constexpr size_t kMatrixStorage = kMatrixBytes + kPrefetchPad;

enum Arm { kStock, kGeneric, kK512, kRecent };
constexpr std::array<Arm, 7> kOrder{kStock, kGeneric, kK512, kRecent, kK512, kGeneric, kStock};
using Counts = std::array<size_t, kRecent>;
using Checksums = std::array<uint64_t, kPlanJobs>;
using ReuseSamples = std::array<std::array<double, kOrder.size()>, kSamples>;

struct Job {
    uint64_t offset;
    size_t matrix;
    bool reset;
};
struct Plan {
    std::array<Job, kPlanJobs> jobs;
    std::array<uint64_t, kPlanJobs> offsets;
    size_t distinct;
};

Plan read_plan(const char* file) {
    auto* stream = std::fopen(file, "r");
    if (!stream) fail("plan open failed");
    Plan plan{};
    for (const auto& slice : kSlices) {
        for (size_t i = slice.first; i < slice.first + slice.count; ++i) {
            char line[std::numeric_limits<uint64_t>::digits10 + 5];  // offset, space, reset, LF, NUL
            if (!std::fgets(line, sizeof(line), stream)) fail("short plan");
            const char* sep = std::strchr(line, ' ');
            if (!sep || (sep[1] != '0' && sep[1] != '1') || sep[2] != '\n' || sep[3] != '\0')
                fail("invalid plan row");
            auto& job = plan.jobs[i];
            const auto parsed = std::from_chars(line, sep, job.offset);
            if (parsed.ec != std::errc{} || parsed.ptr != sep) fail("invalid plan offset");
            job.reset = sep[1] == '1';
            if (i == slice.first && !job.reset) fail("slice does not start with a reset");
            plan.offsets[i] = job.offset;
        }
    }
    if (std::fgetc(stream) != EOF || std::ferror(stream) || std::fclose(stream)) fail("invalid plan length");

    std::sort(plan.offsets.begin(), plan.offsets.end());
    const auto end = std::unique(plan.offsets.begin(), plan.offsets.end());
    plan.distinct = size_t(end - plan.offsets.begin());
    for (auto& job : plan.jobs)
        job.matrix = size_t(std::lower_bound(plan.offsets.begin(), end, job.offset) - plan.offsets.begin());

    const auto& warm = kSlices[2];
    const auto& rotating = kSlices[3];
    const size_t first = plan.jobs[rotating.first].matrix;
    std::array<bool, kPlanJobs> seen{};
    for (size_t i = 0; i < rotating.count; ++i) {
        if (plan.jobs[warm.first + i].matrix != first) fail("warm slice changed matrix");
        const size_t matrix = plan.jobs[rotating.first + i].matrix;
        if (seen[matrix]) fail("rotating slice repeated a matrix");
        seen[matrix] = true;
    }
    return plan;
}

std::unique_ptr<uint8_t[]> read_replay_weights(const char* file, const Plan& plan) {
    const int fd = open(file, O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("pack open failed");
    struct stat status {};
    if (fstat(fd, &status) || !S_ISREG(status.st_mode) || status.st_size < 0)
        fail("invalid pack file");
    const auto size = uint64_t(status.st_size);
    for (size_t i = 0; i < plan.distinct; ++i) {
        const uint64_t offset = plan.offsets[i];
        if (offset > size || kMatrixBytes > size - offset) fail("down range missing from pack");
        if (i && offset - plan.offsets[i - 1] < kMatrixBytes) fail("overlapping down ranges");
    }

    std::unique_ptr<uint8_t[]> weights(new uint8_t[plan.distinct * kMatrixStorage]);
    for (size_t i = 0; i < plan.distinct; ++i) {
        auto* matrix = weights.get() + i * kMatrixStorage;
        for (size_t read = 0; read < kMatrixBytes;) {
            const auto n = pread(fd, matrix + read, kMatrixBytes - read, off_t(plan.offsets[i] + read));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("down range read failed");
            read += size_t(n);
        }
        std::memset(matrix + kMatrixBytes, 0, kPrefetchPad);
    }
    if (close(fd)) fail("pack close failed");
    return weights;
}

constexpr uint64_t kChecksumSeed = 14695981039346656037ULL;
uint64_t mix_row(uint64_t sum, const float* row) {
    return (sum ^ load<uint32_t>(row)) * 1099511628211ULL;
}

Checksums check_matrices(const Plan& plan, const Arms& arms, const uint8_t* weights, const uint8_t* act) {
    Checksums sums{};
    for (size_t i = 0; i < plan.distinct; ++i, weights += kMatrixStorage) {
        uint64_t sum = kChecksumSeed;
        bool nonzero = false;
        for (int r = 0; r < kRows; ++r) {
            const auto* row = weights + r * kRowBytes;
            const float expected = oracle(2, row, act);
            check_row(arms, kWidth, row, act, expected);
            nonzero |= expected != 0;
            sum = mix_row(sum, &expected);
        }
        if (!nonzero) fail("all-zero down matrix output");
        sums[i] = sum;
    }
    return sums;
}

void poison(float* out) {
    for (int r = 0; r < kRows + 2; ++r) store(out + r, kPoison);
}

void verify_output(const float* out, uint64_t expected) {
    if (load<uint32_t>(out) != kPoison || load<uint32_t>(out + kRows + 1) != kPoison)
        fail("matrix output guard changed");
    uint64_t sum = kChecksumSeed;
    for (int r = 1; r <= kRows; ++r) sum = mix_row(sum, out + r);
    if (sum != expected) fail("matrix output checksum mismatch");
}

// Derive the expected choice from neighboring plan records, independently of
// the mutable history used by the measured arm.
bool planned_hit(const Plan& plan, const Slice& slice, size_t i) {
    const auto& job = plan.jobs[i];
    if (job.reset || i == slice.first) return false;
    const auto& previous = plan.jobs[i - 1];
    return job.offset == previous.offset ||
           (i - slice.first >= 2 && !previous.reset && job.offset == plan.jobs[i - 2].offset);
}

struct Replay {
    const Plan& plan;
    const Arms& arms;
    const Checksums& sums;
    const uint8_t* weights;
    const uint8_t* act;
    Arm hot;
};

template <bool CheckJobs, bool UseRecent>
Counts run_slice(const Replay& replay, const Slice& slice, Arm arm, float* out) {
    // Valid pack offsets cannot equal this sentinel. Both records advance even
    // when this offset duplicates the immediately preceding offset.
    constexpr auto empty = std::numeric_limits<uint64_t>::max();
    uint64_t last = empty, second = empty;
    Counts counts{};
    for (size_t i = slice.first; i < slice.first + slice.count; ++i) {
        const auto& job = replay.plan.jobs[i];
        Arm selected = arm;
        if constexpr (UseRecent) {
            if (job.reset) last = second = empty;
            selected = (job.offset == last || job.offset == second) ? replay.hot : kK512;
            second = last;
            last = job.offset;
            if constexpr (CheckJobs) {
                if (selected != (planned_hit(replay.plan, slice, i) ? replay.hot : kK512))
                    fail("recent choice differs from plan");
            }
        }
        const auto fn = replay.arms[selected];
        ++counts[selected];
        const auto* matrix = replay.weights + job.matrix * kMatrixStorage;
        if constexpr (CheckJobs) poison(out);
        for (int r = 0; r < kRows; ++r) fn(kWidth, out + r + 1, matrix + r * kRowBytes, replay.act);
        // Observe the scratch vector before each overwrite, with no timed checksum.
        asm volatile("" : : "r"(out) : "memory");
        if constexpr (CheckJobs) verify_output(out, replay.sums[job.matrix]);
    }
    return counts;
}

template <bool CheckJobs>
Counts dispatch(const Replay& replay, const Slice& slice, Arm arm, float* out) {
    return arm == kRecent ? run_slice<CheckJobs, true>(replay, slice, arm, out)
                          : run_slice<CheckJobs, false>(replay, slice, arm, out);
}

void verify_counts(const Counts& actual, const Slice& slice, Arm arm, Arm hot, size_t recent) {
    Counts expected{};
    if (arm == kRecent) {
        expected[hot] = recent;
        expected[kK512] = slice.count - recent;
    } else {
        expected[arm] = slice.count;
    }
    if (actual != expected) fail("matrix dispatch counts differ from plan");
}

struct Result {
    size_t recent = 0;
    ReuseSamples samples{};
};

void replay_slice(const Replay& replay, const Slice& slice, bool timing, Result& result) {
    for (size_t i = slice.first; i < slice.first + slice.count; ++i)
        result.recent += planned_hit(replay.plan, slice, i);
    alignas(64) float out[kRows + 2];
    for (Arm arm : {kStock, kGeneric, kK512, kRecent})
        verify_counts(dispatch<true>(replay, slice, arm, out), slice, arm, replay.hot, result.recent);
    if (!timing) return;

    const uint64_t expected = replay.sums[replay.plan.jobs[slice.first + slice.count - 1].matrix];
    using Clock = std::chrono::steady_clock;
    for (auto& bracket : result.samples) {
        for (size_t i = 0; i < kOrder.size(); ++i) {
            const Arm arm = kOrder[i];
            poison(out);
            const auto start = Clock::now();
            const auto counts = dispatch<false>(replay, slice, arm, out);
            const auto stop = Clock::now();
            verify_counts(counts, slice, arm, replay.hot, result.recent);
            verify_output(out, expected);
            const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / (kRows * slice.count);
            if (!std::isfinite(ns) || ns <= 0) fail("invalid sample duration");
            bracket[i] = ns;
        }
    }
}

void emit(const Slice& slice, const Result& result, bool timing) {
    std::printf(",\"%s\":{\"recent\":%zu,\"samples\":[", slice.name, result.recent);
    if (timing) {
        for (size_t i = 0; i < result.samples.size(); ++i) {
            const auto& row = result.samples[i];
            std::printf("%s[%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g]", i ? "," : "",
                        row[0], row[1], row[2], row[3], row[4], row[5], row[6]);
        }
    }
    std::printf("]}");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5 || (std::strcmp(argv[1], "check") && std::strcmp(argv[1], "measure")) ||
        (std::strcmp(argv[4], "0") && std::strcmp(argv[4], "16")))
        fail("usage: probe check|measure pack_file plan_file core (0 or 16)");
    const bool timing = !std::strcmp(argv[1], "measure");
    const int core = !std::strcmp(argv[4], "0") ? 0 : 16;
    pin(core);
    const uint64_t llc = last_level_cache();
    if (llc <= kMatrixBytes || llc >= kWorkingSet) fail("unexpected cache geometry");
    const auto arms = select_arms();
    check_synthetic(arms);
    const auto plan = read_plan(argv[3]);
    const auto weights = read_replay_weights(argv[2], plan);
    alignas(64) uint8_t act[2 * kActBlock]{};
    make_activation(act);
    const auto sums = check_matrices(plan, arms, weights.get(), act);
    const Replay replay{plan, arms, sums, weights.get(), act, core == 0 ? kGeneric : kStock};
    std::array<Result, kSlices.size()> results{};
    for (size_t i = 0; i < kSlices.size(); ++i) replay_slice(replay, kSlices[i], timing, results[i]);

    std::printf("{\"core\":%d,\"kind\":\"%c\",\"llc_bytes\":%llu,\"checked_rows\":%zu,"
                "\"nonzero_matrices\":%zu,\"synthetic_rows\":%d,\"parity\":true",
                core, core == 0 ? 'P' : 'E', static_cast<unsigned long long>(llc), plan.distinct * kRows,
                plan.distinct, kSyntheticCases * kSyntheticWidths);
    for (size_t i = 0; i < kSlices.size(); ++i) emit(kSlices[i], results[i], timing);
    std::puts("}");
    if (std::fflush(stdout) || std::ferror(stdout)) fail("JSON write failed");
}
