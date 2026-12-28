#include "deep256_single_common.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/kernels/cpu/row_prefetch.hpp"
#include "strata/quant/dot_x4_policy.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>
#include <thread>
#include <vector>

namespace c = strata::kernels::cpu;

// Only pool.cpp's references to the default native down rows are wrapped.
extern "C" void real_down_rows(const c::NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int)
    asm("__real__ZN6strata7kernels3cpu16native_down_rowsERKNS1_9NativeFmtEPKhPKPKviPKPfii");
extern "C" void wrapped_down_rows(const c::NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int)
    asm("__wrap__ZN6strata7kernels3cpu16native_down_rowsERKNS1_9NativeFmtEPKhPKPKviPKPfii");

namespace {
constexpr int kWorkers = 13, kParticipants = kWorkers + 1, kMaxJobs = 48, kTokens = 8;
constexpr int kPrimaryCalls = 128, kControlCalls = 32, kCases = 2 + 2 * kTokens;
constexpr size_t kGateRow = 1088, kGateBytes = kWidth * kGateRow;
constexpr size_t kBlobBytes = 2 * kGateBytes + kMatrixBytes;
constexpr size_t kMaxExperts = 2 * kPrimaryCalls * kMaxJobs + 2 * kTokens * kControlCalls;
constexpr std::array<size_t, 3> kOffsets{0, kGateBytes, 2 * kGateBytes};
constexpr std::array<size_t, 3> kSizes{kGateBytes, kGateBytes, kMatrixBytes};
static_assert(kGateBytes == 557056 && kBlobBytes == 1703936);
static_assert(c::MAXT >= kTokens && c::ExpertPool::kMaxSplitMulti >= kMaxJobs);
using Clock = std::chrono::steady_clock;
using Samples = std::array<std::array<double, 5>, kSamples>;
enum Arm { Stock, Fixed, Recent };
enum RecentPath { Miss, HotP, HotE };

struct alignas(64) Counts {
    uint64_t stock = 0, fixed = 0;
    std::array<uint64_t, 3> recent{}, wide{};
#ifdef DEEP256_PACED
    std::array<uint64_t, 3> hot_age{};
#endif
};
struct Local {
    const uint8_t* last = nullptr;
    const uint8_t* previous = nullptr;
    uint64_t generation = 0;
#ifdef DEEP256_PACED
    uint64_t last_call = 0, previous_call = 0;
#endif
    Counts* counts = nullptr;
    bool p_core = false;
};
thread_local Local local;
Arms dots;
// The sole publisher writes only between native calls. Pool phase publication
// acquires these settings in each worker; run_phase joins every reader.
struct alignas(64) Control {
    uint64_t generation = 0;
    Arm arm = Stock;
    bool count = false;
    bool singleton_eligible = false;
#ifdef DEEP256_PACED
    uint64_t call = 0;
#endif
} control;

bool target_format(const c::NativeFmt& f) {
    return f.gu_type == 23 && f.d_type == 12 && f.d_act == c::pq::kTQ8_K && f.n_embd == kRows && f.n_ff == kWidth &&
           f.gu_row == kGateRow && f.d_row == kRowBytes && f.up_off == kOffsets[1] && f.down_off == kOffsets[2] &&
           f.bytes == kBlobBytes && f.h_bytes == 2 * kActBlock && f.tail_off == 0;
}
}  // namespace

extern "C" void wrapped_down_rows(const c::NativeFmt& f, const uint8_t* blob, const void* const* hq,
                                  int nt, float* const* out, int r0, int r1) {
    const auto arm = control.arm;
    if (arm == Recent && nt > 1) local.last = local.previous = nullptr;
    if (arm == Stock || nt != 1 || !control.singleton_eligible || !target_format(f) || r0 < 0 || r0 >= r1 || r1 > kRows) {
        if (control.count) {
            auto& counts = *local.counts;
            if (nt > 1) counts.wide[arm] += uint64_t(r1 - r0) * nt;
            else if (arm == Stock) counts.stock += r1 - r0;
        }
        real_down_rows(f, blob, hq, nt, out, r0, r1);
        return;
    }

    auto dot = dots[2];
    if (arm == Fixed) {
        if (control.count) local.counts->fixed += r1 - r0;
    } else {
        const uint64_t generation = control.generation;
        if (local.generation != generation) {
            local.last = local.previous = nullptr;
            local.generation = generation;
        }
        // A two-range history, not two distinct experts. A hot range still
        // advances it, including another range of the very same pool call.
        const bool hot = local.last == blob || local.previous == blob;
#ifdef DEEP256_PACED
        if (control.count) {
            if (hot) {
                const uint64_t seen = local.last == blob ? local.last_call : local.previous_call;
                const size_t age = seen == control.call ? 0 : seen + 1 == control.call ? 1 : 2;
                local.counts->hot_age[age] += r1 - r0;
            }
            local.previous_call = local.last_call;
            local.last_call = control.call;
        }
#endif
        local.previous = local.last;
        local.last = blob;
        const auto path = !hot ? Miss : local.p_core ? HotP : HotE;
        if (control.count) local.counts->recent[path] += r1 - r0;
        if (path == HotE) {
            real_down_rows(f, blob, hq, nt, out, r0, r1);
            return;
        }
        if (path == HotP) dot = dots[1];
    }

    const auto* w = blob + f.down_off + size_t(r0) * kRowBytes;
    const void* act = hq[0];
    float* dest = out[0];
    for (int r = r0; r < r1; ++r, w += kRowBytes) {
        float value = 0.f;
        dot(kWidth, &value, w, act);
        dest[r] = value;
    }
}

namespace {
struct Placement {
    std::array<int, kParticipants> cpus{}, observed{};
    std::array<Counts, kParticipants> counts{};
    std::array<bool, kParticipants> p_cores{};
    std::atomic<int> arrived{0};
};

void identify(void* context, int task) {
    auto& p = *static_cast<Placement*>(context);
    cpu_set_t mask;
    const int cpu = sched_getcpu();
    const auto it = std::find(p.cpus.begin(), p.cpus.end(), cpu);
    if (it == p.cpus.end() || sched_getaffinity(0, sizeof(mask), &mask) ||
        CPU_COUNT(&mask) != 1 || !CPU_ISSET(cpu, &mask))
        fail("pool thread affinity mismatch");
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) || eax < 1 || !(edx & (1u << 15)) ||
        !__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx) || !(eax & (1u << 4)) ||
        !__get_cpuid_count(0x1a, 0, &eax, &ebx, &ecx, &edx))
        fail("pool thread lacks hybrid AVX-VNNI");
    const unsigned kind = eax >> 24;
    if (kind != 0x40 && kind != 0x20) fail("unexpected pool core type");
    local.counts = &p.counts[it - p.cpus.begin()];
    local.p_core = p.p_cores[task] = kind == 0x40;
    p.observed[task] = cpu;
    // One callback per participant, including the host: none may return to
    // claim a second callback until all fourteen have registered.
    p.arrived.fetch_add(1, std::memory_order_release);
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    while (p.arrived.load(std::memory_order_acquire) != kParticipants) {
        if (Clock::now() >= deadline) fail("not all pool threads participated");
        std::this_thread::yield();
    }
}

void verify_placement(c::ExpertPool& pool, int host, Placement& p) {
    if (pool.workers() != kWorkers || !pool.host_works() || !pool.is_hybrid() || pool.numa_slices() != 0 ||
        pool.worker_cores().size() < kWorkers)
        fail("unexpected native pool configuration");
    p.cpus[0] = host;
    std::copy_n(pool.worker_cores().begin(), kWorkers, p.cpus.begin() + 1);
    auto sorted = p.cpus;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.front() < 0 || sorted.back() >= CPU_SETSIZE || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        fail("pool placement collision");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(host, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask)) fail("host pin failed");
    pool.run_range(kParticipants, identify, &p);
    std::sort(p.observed.begin(), p.observed.end());
    if (p.observed != sorted) fail("pool thread placement mismatch");
    const auto p_count = std::count(p.p_cores.begin(), p.p_cores.end(), true);
    if (p_count == 0 || p_count == kParticipants) fail("pool did not span P and E cores");
    const uint64_t llc = last_level_cache();
    if (llc <= kBlobBytes || llc >= kControlCalls * kBlobBytes) fail("rotating control must exceed LLC");
}

struct Job { size_t expert; int width; };
struct Call { size_t first; int size; bool reset; };
struct Slice {
    std::vector<Call> calls;
    std::vector<Job> jobs;
    uint64_t tokens = 0, single_rows = 0, wide_rows = 0;
    std::array<uint64_t, 3> recent{};
#ifdef DEEP256_PACED
    std::array<uint64_t, 3> hot_age{};
#endif
    Samples samples{};
};
struct Range { uint64_t source; size_t dest, bytes; };
struct Plan {
    size_t experts;
    std::vector<Range> ranges;
    std::array<Slice, kCases> slices;
};

uint64_t decimal(std::string_view& text) {
    if (text.empty()) fail("missing pool plan number");
    const char* const end = text.data() + text.size();
    uint64_t value;
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{}) fail("invalid pool plan number");
    if (parsed.ptr == end) text = {};
    else {
        if (*parsed.ptr != ' ' || parsed.ptr + 1 == end) fail("invalid pool plan separator");
        text.remove_prefix(parsed.ptr + 1 - text.data());
    }
    return value;
}

Plan read_plan(const char* path) {
    std::ifstream input(path);
    std::string line;
    auto next = [&]() -> std::string_view {
        if (!std::getline(input, line) || input.eof() || line.size() > 1024) fail("invalid pool plan line");
        return line;
    };
    auto text = next();
    if (!text.starts_with("POOL1 ")) fail("pool plan header");
    text.remove_prefix(6);
    const auto experts = decimal(text);
    if (!text.empty() || experts < kControlCalls || experts > kMaxExperts) fail("pool plan expert count");
    Plan plan{};
    plan.experts = experts;
    plan.ranges.reserve(3 * experts);
    for (size_t e = 0; e < experts; ++e) {
        text = next();
        for (size_t role = 0; role < kOffsets.size(); ++role)
            plan.ranges.push_back({decimal(text), e * kBlobBytes + kOffsets[role], kSizes[role]});
        if (!text.empty()) fail("extra pool plan offset field");
    }
    for (int s = 0; s < kCases; ++s) {
        auto& slice = plan.slices[s];
        const bool control_case = s >= 2;
        const bool rotating = s >= 2 + kTokens;
        const int calls = control_case ? kControlCalls : kPrimaryCalls;
        const int width = control_case ? (s - 2) % kTokens + 1 : 0;
        slice.calls.reserve(calls);
        if (control_case) slice.jobs.reserve(calls);
        for (int i = 0; i < calls; ++i) {
            text = next();
            const auto reset = decimal(text), n = decimal(text);
            if (reset > 1 || (i == 0 && !reset) || n < 1 || n > kMaxJobs || (control_case && n != 1))
                fail("invalid pool call shape");
            const size_t first = slice.jobs.size();
            slice.calls.push_back({first, int(n), reset != 0});
            for (size_t j = 0; j < n; ++j) {
                const auto e = decimal(text), w = decimal(text);
                if (e >= experts || w < 1 || w > kTokens || (control_case && w != uint64_t(width)))
                    fail("invalid pool plan job");
                auto duplicate = [&](size_t start) {
                    return std::any_of(slice.jobs.begin() + start, slice.jobs.end(),
                                       [&](const Job& job) { return job.expert == e; });
                };
                if (duplicate(first) || (rotating && duplicate(0)) ||
                    (control_case && !rotating && i && e != slice.jobs.front().expert))
                    fail("pool plan expert schedule mismatch");
                slice.jobs.push_back({size_t(e), int(w)});
                slice.tokens += w;
                if (w == 1) slice.single_rows += kRows;
                else slice.wide_rows += w * kRows;
            }
            if (!text.empty()) fail("extra pool call field");
        }
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) fail("extra pool plan data");
    return plan;
}

std::unique_ptr<uint8_t[]> read_weights(const char* path, Plan& plan) {
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("pack open failed");
    struct stat status {};
    if (fstat(fd, &status) || !S_ISREG(status.st_mode) || status.st_size < 0) fail("invalid pack file");
    const auto size = uint64_t(status.st_size);
    std::sort(plan.ranges.begin(), plan.ranges.end(), [](const Range& a, const Range& b) { return a.source < b.source; });
    uint64_t end = 0;
    for (const auto& range : plan.ranges) {
        if (range.source < end || range.source > size || range.bytes > size - range.source)
            fail("overlapping or out-of-bounds expert slices");
        end = range.source + range.bytes;
    }
    auto weights = std::make_unique_for_overwrite<uint8_t[]>(plan.experts * kBlobBytes + kPrefetchPad);
    for (const auto& range : plan.ranges) {
        for (size_t done = 0; done < range.bytes;) {
            const auto n = pread(fd, weights.get() + range.dest + done, range.bytes - done, off_t(range.source + done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("short expert slice read");
            done += size_t(n);
        }
    }
    if (close(fd)) fail("pack close failed");
    return weights;
}

using JobOutputs = std::array<std::array<float, kRows + 2>, kTokens>;

void set_outputs(c::ExpertJobMulti& job, JobOutputs& output) {
    for (int t = 0; t < kTokens; ++t) job.out[t] = output[t].data() + 1;
}

void poison(JobOutputs* outputs, int count) {
    for (int j = 0; j < count; ++j)
        for (auto& row : outputs[j]) row.fill(std::bit_cast<float>(kPoison));
}

void verify_rows(const c::ExpertJobMulti* jobs, int count, const JobOutputs* baseline) {
    auto poisoned = [](float f) { return std::bit_cast<uint32_t>(f) == kPoison; };
    for (int j = 0; j < count; ++j)
        for (int t = 0; t < kTokens; ++t) {
            const float* p = jobs[j].out[t];
            if (!poisoned(p[-1]) || !poisoned(p[kRows])) fail("native pool output guard changed");
            if (t >= jobs[j].nt) {
                if (!std::all_of(p, p + kRows, poisoned)) fail("native pool inactive output changed");
            } else if (baseline) {
                // The stock bytes were all checked finite before either alternative ran.
                if (std::memcmp(p, baseline[j][t].data() + 1, kRows * sizeof(float))) fail("native pool output mismatch");
            } else {
                if (!std::all_of(p, p + kRows, [](float f) { return std::isfinite(f); })) fail("native pool nonfinite output");
            }
        }
}

struct Outputs {
    std::unique_ptr<JobOutputs[]> stock = std::make_unique_for_overwrite<JobOutputs[]>(kMaxJobs);
    std::unique_ptr<JobOutputs[]> alternative = std::make_unique_for_overwrite<JobOutputs[]>(kMaxJobs);
};

#ifdef DEEP256_PACED
void admit(c::ExpertPool& pool, Placement& p, const char* request) {
    if (std::fputs(request, stdout) < 0 || std::fflush(stdout)) fail("paced request failed");
    if (std::getchar() != 'W' || std::getchar() != '\n') fail("paced grant failed");
    p.arrived.store(0, std::memory_order_relaxed);
    pool.run_range(kParticipants, identify, &p);
}
#endif

void check_slice(c::ExpertPool& pool, const c::NativeFmt& f, Slice& slice, Placement& p,
                 c::ExpertJobMulti* jobs, const Outputs& buf, bool warm_singleton) {
    std::array<c::ExpertJobMulti, kMaxJobs> candidate;
    p.counts.fill({});
    control.count = true;
    for (const auto& call : slice.calls) {
#ifdef DEEP256_PACED
        admit(pool, p, "Q\n");
#endif
        if (call.reset) ++control.generation;
        auto* const stock = jobs + call.first;
        control.arm = Stock;
        poison(buf.stock.get(), call.size);
        pool.run_split_multi_native(f, stock, call.size);
        verify_rows(stock, call.size, nullptr);
        for (int j = 0; j < call.size; ++j) {
            candidate[j] = stock[j];
            set_outputs(candidate[j], buf.alternative[j]);
        }
        for (const Arm arm : {Fixed, Recent}) {
#ifdef DEEP256_PACED
            admit(pool, p, "Q\n");
#endif
            control.arm = arm;
#ifdef DEEP256_PACED
            if (arm == Recent) ++control.call;
#endif
            poison(buf.alternative.get(), call.size);
            pool.run_split_multi_native(f, candidate.data(), call.size);
            verify_rows(candidate.data(), call.size, buf.stock.get());
        }
    }
    control.count = false;
    Counts total;
    for (const auto& each : p.counts) {
        total.stock += each.stock;
        total.fixed += each.fixed;
        for (size_t i = 0; i < total.wide.size(); ++i) total.wide[i] += each.wide[i];
        for (size_t i = 0; i < total.recent.size(); ++i) total.recent[i] += each.recent[i];
#ifdef DEEP256_PACED
        for (size_t i = 0; i < total.hot_age.size(); ++i) total.hot_age[i] += each.hot_age[i];
#endif
    }
    if (total.stock != slice.single_rows || total.fixed != slice.single_rows ||
        total.recent[Miss] + total.recent[HotP] + total.recent[HotE] != slice.single_rows ||
        (slice.single_rows != 0 && total.recent[Miss] == 0) ||
        (warm_singleton && total.recent[HotP] + total.recent[HotE] == 0) ||
        !std::all_of(total.wide.begin(), total.wide.end(), [&](uint64_t n) { return n == slice.wide_rows; }))
        fail("native down dispatch reconciliation failed");
    slice.recent = total.recent;
#ifdef DEEP256_PACED
    slice.hot_age = total.hot_age;
#endif
}

void measure_slice(c::ExpertPool& pool, const c::NativeFmt& f, Slice& slice, c::ExpertJobMulti* jobs,
                   [[maybe_unused]] Placement& placement) {
    constexpr std::array<Arm, 5> order{Stock, Fixed, Recent, Fixed, Stock};
    for (auto& sample : slice.samples)
        for (size_t a = 0; a < order.size(); ++a) {
#ifdef DEEP256_PACED
            admit(pool, placement, "P\n");
#endif
            control.arm = order[a];
            Clock::duration elapsed{};
            for (const auto& call : slice.calls) {
                if (order[a] == Recent && call.reset) ++control.generation;
                auto* first = jobs + call.first;
                const int size = call.size;
                const auto start = Clock::now();
                pool.run_split_multi_native(f, first, size);
                elapsed += Clock::now() - start;
            }
            const auto ns = std::chrono::duration<double, std::nano>(elapsed).count() / slice.calls.size();
            if (!std::isfinite(ns) || ns <= 0) fail("invalid pool timing");
            sample[a] = ns;
#ifdef DEEP256_PACED
            if (a + 1 == order.size()) {
                if (std::fputs("C\n", stdout) < 0 || std::fflush(stdout)) fail("paced cooldown failed");
            }
#endif
        }
}

void emit(const Plan& plan, const Placement& p, bool timing) {
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << "{\"workers\":" << kWorkers << ",\"placement\":[";
    for (size_t i = 0; i < p.cpus.size(); ++i) json << (i ? "," : "") << p.cpus[i];
    json << "],\"synthetic_rows\":" << kSyntheticCases * kSyntheticWidths << ",\"parity\":true,\"cases\":{";
    json << std::fixed << std::setprecision(3);
    for (int s = 0; s < kCases; ++s) {
        const auto& slice = plan.slices[s];
        const auto& r = slice.recent;
        json << (s ? ",\"" : "\"");
        if (s < 2) json << (s == 0 ? "early" : "late");
        else json << (s < 2 + kTokens ? "warm" : "rotating") << (s - 2) % kTokens + 1;
        json << "\":{\"calls\":" << slice.calls.size() << ",\"jobs\":" << slice.jobs.size()
             << ",\"tokens\":" << slice.tokens << ",\"fixed_rows\":" << slice.single_rows << ",\"wide_rows\":" << slice.wide_rows
             << ",\"recent_rows\":[" << r[Miss] << ',' << r[HotP] << ',' << r[HotE] << ']';
#ifdef DEEP256_PACED
        json << ",\"hot_age\":[" << slice.hot_age[0] << ',' << slice.hot_age[1] << ',' << slice.hot_age[2] << ']';
#endif
        json << ",\"samples\":[";
        if (timing)
            for (size_t i = 0; i < slice.samples.size(); ++i) {
                const auto& v = slice.samples[i];
                json << (i ? ",[" : "[") << v[0] << ',' << v[1] << ',' << v[2] << ',' << v[3] << ',' << v[4] << ']';
            }
        json << "]}";
    }
    json << "}}\n";
    const auto line = std::move(json).str();
    if (line.size() >= 65536 || std::fwrite(line.data(), 1, line.size(), stdout) != line.size() || std::fflush(stdout))
        fail("pool JSON output failed");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 || (std::strcmp(argv[1], "check") && std::strcmp(argv[1], "measure")))
        fail("usage: probe check|measure pack_file plan_file");
    const bool timing = !std::strcmp(argv[1], "measure");
    auto plan = read_plan(argv[3]);
    Placement placement;
    c::NativeFmt fmt;
    std::string why;
    if (!c::native_fmt(23, 12, kRows, kWidth, fmt, why) || !target_format(fmt) || fmt.had_block ||
        fmt.act_bytes > c::kNativeActBytes || !c::cpu_avx2_ok() || c::cpu_vnni_ok() || !c::pq::flavour_avx2())
        fail("unexpected stock CPU format or ISA");
    dots = select_arms();
    check_synthetic(dots);
    const auto traits = c::pq::traits(12);
    if (!traits.k || traits.k->fn != dots[0]) fail("stock native down dispatch mismatch");
    control.singleton_eligible = c::row_pf_bytes() == 0 &&
        !q::dot_x4_enabled(std::getenv("STRATA_DOT_X4"), std::getenv("STRATA_NO_DOT_X4"), 1);
    const auto weights = read_weights(argv[2], plan);
    alignas(64) std::array<std::array<uint8_t, c::kNativeActBytes>, kTokens> acts;
    std::array<float, kRows> x;
    std::mt19937 rng(173);
    for (auto& a : acts) {
        for (float& v : x) v = float(int(rng() & 65535) - 32768) * 0x1p-15f;
        c::native_quant_act(fmt, x.data(), a.data());
    }
    const auto topo = c::detect_cpu_topology(true, c::PoolAffinity::All);
    const Outputs buffers;
    {
        c::ExpertPool pool(kWorkers, true, true, c::PoolAffinity::All, 0);
        verify_placement(pool, topo.host_core, placement);
        for (auto& slice : plan.slices) {
            std::vector<c::ExpertJobMulti> jobs(slice.jobs.size());
            for (const auto& call : slice.calls)
                for (int j = 0; j < call.size; ++j) {
                    const size_t index = call.first + j;
                    auto& job = jobs[index];
                    job.blob = weights.get() + slice.jobs[index].expert * kBlobBytes;
                    job.nt = slice.jobs[index].width;
                    for (int t = 0; t < kTokens; ++t) job.nact[t] = acts[t].data();
                    set_outputs(job, buffers.stock[j]);
                }
            check_slice(pool, fmt, slice, placement, jobs.data(), buffers, &slice == &plan.slices[2]);
            if (timing) measure_slice(pool, fmt, slice, jobs.data(), placement);
        }
    }
    emit(plan, placement, timing);
}
