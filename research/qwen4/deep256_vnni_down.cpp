// Real separate expert tensors, seeded synthetic activations. One fresh process per ISA arm.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include <cpuid.h>
#include <immintrin.h>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <dirent.h>
#include <sched.h>
#include <set>
#include <unistd.h>
namespace c = strata::kernels::cpu;
namespace q = strata::quant;
extern "C" void deep256_vnni_count_reset() __attribute__((weak));
extern "C" unsigned long long deep256_vnni_count_one() __attribute__((weak));
extern "C" unsigned long long deep256_vnni_count_four() __attribute__((weak));
namespace strata::quant::avx2 {
void dot_q4_K_q8_K_opt(int, float*, const void*, const void*);
void dot_q4_K_q8_K_x4_avx2(int, float*, const void*, size_t, const void*);
void dot_q4_K_q8_K_vnni(int, float*, const void*, const void*) __attribute__((weak));
void dot_q4_K_q8_K_x4_vnni(int, float*, const void*, size_t, const void*) __attribute__((weak));
} // namespace strata::quant::avx2
static constexpr int H = 2048, F = 512, N = 8, E = 96, WARM = 32, CALLS = 128;
static constexpr uint32_t PAD = 0x7f812345;
static void fail(const char* s) {
    std::fprintf(stderr, "%s\n", s);
    std::exit(1);
}
static void pad(std::vector<float>& x) {
    for (auto& f : x)
        std::memcpy(&f, &PAD, 4);
}
static bool ispad(float f) {
    uint32_t n;
    std::memcpy(&n, &f, 4);
    return n == PAD;
}
static float oracle(const uint8_t* w, const uint8_t* a, int blocks) {
    float sums[8] = {}, mins[4] = {};
    for (int b = 0; b < blocks; ++b, w += 144, a += 292) {
        uint16_t hw, hm;
        float da;
        std::memcpy(&hw, w, 2);
        std::memcpy(&hm, w + 2, 2);
        std::memcpy(&da, a, 4);
        const float d = _cvtsh_ss(hw) * da, dm = _cvtsh_ss(hm) * da;
        int lanes[8] = {}, m[4] = {};
        for (int j = 0; j < 8; ++j) {
            const uint8_t* sc = w + 4;
            int scale = j < 4 ? (sc[j] & 63) : ((sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4));
            int min = j < 4 ? (sc[j + 4] & 63) : ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
            int16_t bs0, bs1;
            std::memcpy(&bs0, a + 260 + 4 * j, 2);
            std::memcpy(&bs1, a + 262 + 4 * j, 2);
            int16_t bs = static_cast<int16_t>(uint16_t(bs0) + uint16_t(bs1));
            m[j / 2] += min * int(bs);
            for (int i = 0; i < 32; ++i) {
                uint8_t packed = w[16 + 32 * (j / 2) + i];
                int quant = (j & 1) ? packed >> 4 : packed & 15;
                int8_t act;
                std::memcpy(&act, a + 4 + 32 * j + i, 1);
                lanes[i / 4] += scale * quant * int(act);
            }
        }
        for (int i = 0; i < 8; ++i)
            sums[i] = std::fma(d, float(lanes[i]), sums[i]);
        for (int i = 0; i < 4; ++i)
            mins[i] = std::fma(dm, float(m[i]), mins[i]);
    }
    return ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7])) -
           ((mins[0] + mins[2]) + (mins[1] + mins[3]));
}
static void dot_oracle(const q::DotKernel* one, const q::DotX4Kernel* four) {
    std::mt19937 rng(17301);
    constexpr size_t stride = 320;
    std::array<uint8_t, stride * 4 + 512> w{};
    std::array<uint8_t, 584> a{};
    for (int sample = 0; sample < 160; ++sample) {
        int blocks = 1 + sample % 2;
        for (auto& x : w)
            x = uint8_t(rng());
        for (auto& x : a)
            x = uint8_t(rng());
        for (int r = 0; r < 4; ++r)
            for (int b = 0; b < blocks; ++b) {
                auto* p = w.data() + r * stride + b * 144;
                uint16_t hw = (sample % 11 == 0 ? 0x8000 : 0x3c00), hm = (sample % 13 == 0 ? 0 : 0x3800);
                std::memcpy(p, &hw, 2);
                std::memcpy(p + 2, &hm, 2);
                if (sample % 4 == 0) std::memset(p + 16, 0xff, 128);
            }
        for (int b = 0; b < blocks; ++b) {
            auto* p = a.data() + b * 292;
            float d = sample % 7 == 0 ? -0.0f : 0.125f;
            std::memcpy(p, &d, 4);
            for (int i = 0; i < 256; ++i) {
                if (sample % 4 == 0) p[4 + i] = 0x80;
                if (sample % 4 == 1) p[4 + i] = 0x7f;
                if (sample % 4 == 2) p[4 + i] = (i & 1) ? 0x80 : 0x7f;
            }
            if (sample % 3)
                for (int k = 0; k < 16; ++k) {
                    int16_t sum = 0;
                    for (int i = 0; i < 16; ++i) {
                        int8_t x;
                        std::memcpy(&x, p + 4 + 16 * k + i, 1);
                        sum += x;
                    }
                    std::memcpy(p + 260 + 2 * k, &sum, 2);
                }
        }
        float out[6] = {-99, 0, 0, 0, 0, -99};
        four->fn(blocks * 256, out + 1, w.data(), stride, a.data());
        if (out[0] != -99 || out[5] != -99) fail("x4 guard");
        for (int r = 0; r < 4; ++r) {
            float got = 0, expected = oracle(w.data() + r * stride, a.data(), blocks);
            one->fn(blocks * 256, &got, w.data() + r * stride, a.data());
            if (std::memcmp(&got, &expected, 4) || std::memcmp(&out[r + 1], &expected, 4))
                fail("dot oracle mismatch");
        }
    }
}
int main(int argc, char** argv) {
    if (argc != 9 || (std::strcmp(argv[1], "avx2") && std::strcmp(argv[1], "vnni")) ||
        (std::strcmp(argv[2], "parity") && std::strcmp(argv[2], "timing")))
        fail("usage: ISA parity|timing parity-output pack offsets-file schedule-file P-core E-core");
    const bool vnni = !std::strcmp(argv[1], "vnni");
    const bool timing = !std::strcmp(argv[2], "timing");
    const bool counted = deep256_vnni_count_reset && deep256_vnni_count_one && deep256_vnni_count_four;
    if (counted && timing) fail("instrumented archive cannot be timed");
    auto one = q::dot_kernel(q::Type::Q4_K, q::Arith::Avx2, q::Isa::Avx2);
    auto four = q::dot_x4_kernel(q::Type::Q4_K, q::Arith::Avx2, q::Isa::Avx2);
    if (!c::cpu_avx2_ok() || c::cpu_vnni_ok() || !c::iq256_supported(23) || !one || !four ||
        (vnni && (!c::cpu_avxvnni_ok() || !q::caps().avx_vnni)) ||
        one->fn != (vnni ? q::avx2::dot_q4_K_q8_K_vnni : q::avx2::dot_q4_K_q8_K_opt) ||
        four->fn != (vnni ? q::avx2::dot_q4_K_q8_K_x4_vnni : q::avx2::dot_q4_K_q8_K_x4_avx2) ||
        std::getenv("STRATA_IQ_MT_MIN") || c::native_gu_mt_min(23) != 2)
        fail("unsupported dispatch");
#if defined(STRATA_OWN_CPU_QUANT)
    const auto checked = c::pq::traits(12);
    if (!checked.k || checked.k->fn != one->fn ||
        q::dot_x4_kernel(q::Type::Q4_K, q::Arith::Avx2)->fn != four->fn)
        fail("native dispatch mismatch");
#else
    fail("own quant required");
#endif
    dot_oracle(one, four);
    std::array<std::array<unsigned long long, 3>, E> offsets{};
    std::ifstream ranges(argv[5]);
    std::string line, extra;
    if (!std::getline(ranges, line) || line != "OFFSETS1 96") fail("offset header");
    for (auto& row : offsets) {
        if (!std::getline(ranges, line)) fail("offset rows");
        std::istringstream in(line);
        if (!(in >> row[0] >> row[1] >> row[2]) || (in >> extra) || !row[0] || !row[1] || !row[2])
            fail("offset row");
    }
    if (std::getline(ranges, line)) fail("extra offset row");
    std::array<std::vector<int>, CALLS> schedule;
    std::ifstream mix(argv[6]);
    if (!std::getline(mix, line) || line != "MIX1 128") fail("schedule header");
    for (auto& row : schedule) {
        if (!std::getline(mix, line)) fail("schedule rows");
        std::istringstream in(line);
        int count = 0, value = 0, sum = 0;
        if (!(in >> count) || count < 1 || count > 6) fail("schedule count");
        for (int i = 0; i < count; ++i) {
            if (!(in >> value) || value < 1 || value > 6) fail("schedule width");
            row.push_back(value);
            sum += value;
        }
        if ((in >> extra) || sum > 48) fail("schedule trailing fields");
    }
    if (std::getline(mix, line)) fail("extra schedule row");
    auto parse_core = [](const char* s) {
        char* end = nullptr;
        long core = std::strtol(s, &end, 10);
        if (!*s || *end || core < 0 || core >= CPU_SETSIZE) fail("invalid core");
        return int(core);
    };
    const int pcore = parse_core(argv[7]), ecore = parse_core(argv[8]);
    if (pcore == ecore) fail("cores must differ");
    c::NativeFmt f;
    std::string err;
    if (!c::native_fmt(23, 12, H, F, f, err) || f.gu_row != 1088 || f.d_row != 288 || f.up_off != 557056 ||
        f.down_off != 1114112 || f.bytes != 1703936 || c::MAXT < N)
        fail("format mismatch");
    std::mt19937 rng(173);
    std::vector<uint8_t> weights(size_t(E) * f.bytes + 4096);
    FILE* pack = std::fopen(argv[4], "rb");
    if (!pack) fail("pack open");
    const size_t lengths[3] = {f.up_off, f.down_off - f.up_off, f.bytes - f.down_off};
    const size_t dests[3] = {0, f.up_off, f.down_off};
    for (int role = 0; role < 3; ++role)
        for (int e = 0; e < E; ++e) {
            const auto pos = offsets[e][role];
            if (fseeko(pack, static_cast<off_t>(pos), SEEK_SET) ||
                std::fread(weights.data() + size_t(e) * f.bytes + dests[role], 1, lengths[role], pack) !=
                    lengths[role])
                fail("pack range read");
        }
    if (std::fclose(pack)) fail("pack close");
    std::array<std::array<uint8_t, c::kNativeActBytes>, N> aq{};
    std::array<const void*, N> acts{};
    std::array<float, H> x{};
    for (int t = 0; t < N; ++t) {
        for (auto& v : x)
            v = (int(rng() % 65536) - 32768) / 32768.f;
        c::native_quant_act(f, x.data(), aq[t].data());
        acts[t] = aq[t].data();
    }
    auto topo = c::detect_cpu_topology(true, c::PoolAffinity::All);
    if (topo.host_core < 0 || topo.worker_cores.size() < 13) fail("host placement unavailable");
    c::ExpertPool pool(13, true, true, c::PoolAffinity::All, 0);
    if (pool.workers() != 13 || pool.worker_cores().size() < 13 || pool.placement_line().empty())
        fail("pool placement unavailable");
    cpu_set_t host;
    CPU_ZERO(&host);
    CPU_SET(topo.host_core, &host);
    if (sched_setaffinity(0, sizeof(host), &host)) fail("host pin failed");
    FILE* out = std::fopen(argv[3], "wbx");
    if (!out) fail("parity file");
    std::vector<float> gu(N * (F + 2)), gu2(N * (F + 2)), down(N * (H + 2)), down2(N * (H + 2));
    std::array<std::array<uint8_t, c::kNativeHBytes>, N> hq{};
    std::array<const void*, N> hp{};
    std::array<float*, N> gp{}, g2p{}, dp{}, d2p{};
    for (int t = 0; t < N; ++t) {
        gp[t] = &gu[t * (F + 2) + 1];
        g2p[t] = &gu2[t * (F + 2) + 1];
        dp[t] = &down[t * (H + 2) + 1];
        d2p[t] = &down2[t * (H + 2) + 1];
        hp[t] = hq[t].data();
    }
    // Enumerate the complete rotating set outside the timed benchmark.
    std::vector<float> pooled(N * (H + 2));
    for (int sample = 0; sample < (timing ? 1 : E) * N; ++sample) {
        const int nt = sample % N + 1;
        auto* blob = weights.data() + size_t(sample / N) * f.bytes;
        pad(gu);
        pad(gu2);
        pad(down);
        pad(down2);
        c::native_gu_rows(f, blob, acts.data(), nt, gp.data(), 0, F);
        c::native_gu_rows(f, blob, acts.data(), nt, g2p.data(), 0, 137);
        c::native_gu_rows(f, blob, acts.data(), nt, g2p.data(), 137, F);
        for (int t = nt; t < N; ++t)
            for (int r = 0; r < F + 2; ++r)
                if (!ispad(gu[t * (F + 2) + r]) || !ispad(gu2[t * (F + 2) + r]))
                    fail("inactive gate overwritten");
        for (int t = 0; t < nt; ++t) {
            if (!ispad(gu[t * (F + 2)]) || !ispad(gu[t * (F + 2) + F + 1]) || !ispad(gu2[t * (F + 2)]) ||
                !ispad(gu2[t * (F + 2) + F + 1]) || std::memcmp(gp[t], g2p[t], F * 4))
                fail("gate rows or sentinel");
            for (int r = 0; r < F; ++r)
                if (!std::isfinite(gp[t][r])) fail("nonfinite gate");
            c::native_quant_h(f, gp[t], hq[t].data());
        }
        c::native_down_rows(f, blob, hp.data(), nt, dp.data(), 0, 731);
        c::native_down_rows(f, blob, hp.data(), nt, dp.data(), 731, H);
        c::native_down_rows(f, blob, hp.data(), nt, d2p.data(), 0, H);
        for (int t = nt; t < N; ++t)
            for (int r = 0; r < H + 2; ++r)
                if (!ispad(down[t * (H + 2) + r]) || !ispad(down2[t * (H + 2) + r]))
                    fail("inactive down overwritten");
        for (int t = 0; t < nt; ++t) {
            if (!ispad(down[t * (H + 2)]) || !ispad(down[t * (H + 2) + H + 1]) ||
                !ispad(down2[t * (H + 2)]) || !ispad(down2[t * (H + 2) + H + 1]) ||
                std::memcmp(dp[t], d2p[t], H * 4))
                fail("down rows or sentinel");
            for (int r = 0; r < H; ++r)
                if (!std::isfinite(dp[t][r])) fail("nonfinite down");
            if (std::fwrite(gp[t], 4, F, out) != F || std::fwrite(dp[t], 4, H, out) != H)
                fail("parity write");
        }
        c::ExpertJobMulti job{};
        job.blob = blob;
        job.nt = nt;
        pad(pooled);
        for (int t = 0; t < nt; ++t) {
            job.nact[t] = acts[t];
            job.out[t] = &pooled[t * (H + 2) + 1];
        }
        pool.run_split_multi_native(f, &job, 1);
        for (int t = nt; t < N; ++t)
            for (int r = 0; r < H + 2; ++r)
                if (!ispad(pooled[t * (H + 2) + r])) fail("inactive pool output overwritten");
        for (int t = 0; t < nt; ++t) {
            if (!ispad(pooled[t * (H + 2)]) || !ispad(pooled[t * (H + 2) + H + 1]) ||
                std::memcmp(job.out[t], dp[t], H * 4))
                fail("pool parity or sentinel");
        }
    }
    if (counted) {
        deep256_vnni_count_reset();
        c::native_down_rows(f, weights.data(), hp.data(), 1, dp.data(), 0, 5);
        if (deep256_vnni_count_one() != 5 || deep256_vnni_count_four() != 0) fail("singleton call count");
        deep256_vnni_count_reset();
        c::native_down_rows(f, weights.data(), hp.data(), 2, dp.data(), 0, 5);
        if (deep256_vnni_count_one() != 2 || deep256_vnni_count_four() != 2) fail("x4 and tail call count");
    }
    if (std::fclose(out)) fail("parity close");
    DIR* dir = opendir("/proc/self/task");
    if (!dir) fail("thread inventory");
    std::set<int> cores;
    int threads = 0;
    while (auto ent = readdir(dir)) {
        char* end = nullptr;
        long tid = std::strtol(ent->d_name, &end, 10);
        if (!end || *end || tid <= 0) continue;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(tid, sizeof(mask), &mask) || CPU_COUNT(&mask) != 1) fail("thread affinity");
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &mask)) cores.insert(i);
        ++threads;
    }
    closedir(dir);
    if (threads != 14 || cores.size() != 14 || !cores.count(topo.host_core))
        fail("thread placement collision");
    for (int i = 0; i < 13; ++i)
        if (!cores.count(pool.worker_cores()[i])) fail("worker placement drift");
    out = std::fopen(argv[3], "ab");
    if (!out) fail("parity append");
    std::array<c::ExpertJobMulti, 6> jobs{};
    std::vector<float> destinations(6 * N * (H + 2));
    double pool_seconds = 0;
    size_t ordinal = 0;
    for (int call = 0; call < WARM + CALLS; ++call) {
        if (call == WARM) ordinal = 0;
        const auto& row = schedule[call < WARM ? call : call - WARM];
        pad(destinations);
        for (size_t j = 0; j < row.size(); ++j) {
            auto& job = jobs[j];
            job = {};
            job.blob = weights.data() + (ordinal++ % E) * f.bytes;
            job.nt = row[j];
            for (int t = 0; t < job.nt; ++t) {
                job.nact[t] = acts[t];
                job.out[t] = destinations.data() + (j * N + t) * (H + 2) + 1;
            }
        }
        auto a = std::chrono::steady_clock::now();
        pool.run_split_multi_native(f, jobs.data(), int(row.size()));
        auto b = std::chrono::steady_clock::now();
        if (call >= WARM) {
            if (timing) pool_seconds += std::chrono::duration<double>(b - a).count();
            for (size_t j = 0; j < row.size(); ++j)
                for (int t = 0; t < N; ++t) {
                    float* p = destinations.data() + (j * N + t) * (H + 2);
                    if (!ispad(p[0]) || !ispad(p[H + 1])) fail("pool sentinel");
                    if (t >= jobs[j].nt) {
                        for (int r = 1; r <= H; ++r)
                            if (!ispad(p[r])) fail("inactive pool row changed");
                    } else {
                        for (int r = 1; r <= H; ++r)
                            if (!std::isfinite(p[r])) fail("pool nonfinite");
                        if ((!timing || call == WARM + CALLS - 1) && std::fwrite(p + 1, 4, H, out) != H)
                            fail("pool parity write");
                    }
                }
        }
    }
    double pool_secondary[2][N] = {};
    for (int rotating = 0; rotating < 2; ++rotating)
        for (int nt = 1; nt <= N; ++nt) {
            for (int call = 0; call < WARM + CALLS; ++call) {
                pad(destinations);
                for (int j = 0; j < 6; ++j) {
                    auto& job = jobs[j];
                    job = {};
                    const size_t expert = rotating ? size_t(call * 6 + j) % E : size_t(j);
                    job.blob = weights.data() + expert * f.bytes;
                    job.nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        job.nact[t] = acts[t];
                        job.out[t] = destinations.data() + (j * N + t) * (H + 2) + 1;
                    }
                }
                auto a = std::chrono::steady_clock::now();
                pool.run_split_multi_native(f, jobs.data(), 6);
                auto b = std::chrono::steady_clock::now();
                if (call >= WARM) {
                    if (timing)
                        pool_secondary[rotating][nt - 1] += std::chrono::duration<double>(b - a).count();
                    for (int j = 0; j < 6; ++j)
                        for (int t = 0; t < N; ++t) {
                            float* p = destinations.data() + (j * N + t) * (H + 2);
                            if (!ispad(p[0]) || !ispad(p[H + 1])) fail("secondary pool sentinel");
                            if (t < nt) {
                                for (int r = 1; r <= H; ++r)
                                    if (!std::isfinite(p[r])) fail("secondary pool nonfinite");
                                if (call == WARM + CALLS - 1 && std::fwrite(p + 1, 4, H, out) != H)
                                    fail("secondary pool parity write");
                            } else
                                for (int r = 1; r <= H; ++r)
                                    if (!ispad(p[r])) fail("secondary inactive row");
                        }
                }
            }
        }
    // Use identical stock-quantized hidden activations for each down-only arm.
    c::native_gu_rows(f, weights.data(), acts.data(), N, gp.data(), 0, F);
    for (int t = 0; t < N; ++t)
        c::native_quant_h(f, gp[t], hq[t].data());
    double down_times[2][2][N] = {};
    const int down_cores[2] = {pcore, ecore};
    for (int core = 0; core < 2; ++core) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(down_cores[core], &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask)) fail("down core pin");
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid_count(0x1a, 0, &eax, &ebx, &ecx, &edx) || (eax >> 24) != (core == 0 ? 0x40u : 0x20u))
            fail("wrong hybrid core type");
        for (int rotating = 0; rotating < 2; ++rotating)
            for (int nt = 1; nt <= N; ++nt) {
                for (int call = 0; call < WARM + CALLS; ++call) {
                    pad(down);
                    auto* blob = weights.data() + size_t(rotating ? call % E : 0) * f.bytes;
                    auto a = std::chrono::steady_clock::now();
                    c::native_down_rows(f, blob, hp.data(), nt, dp.data(), 0, H);
                    auto b = std::chrono::steady_clock::now();
                    if (call >= WARM) {
                        if (timing)
                            down_times[core][rotating][nt - 1] +=
                                std::chrono::duration<double>(b - a).count();
                        for (int t = 0; t < N; ++t) {
                            if (!ispad(down[t * (H + 2)]) || !ispad(down[t * (H + 2) + H + 1]))
                                fail("down sentinel");
                            if (t < nt) {
                                for (int r = 0; r < H; ++r)
                                    if (!std::isfinite(dp[t][r])) fail("down nonfinite");
                                if (call == WARM + CALLS - 1 && std::fwrite(dp[t], 4, H, out) != H)
                                    fail("down parity write");
                            } else
                                for (int r = 0; r < H; ++r)
                                    if (!ispad(dp[t][r])) fail("inactive down changed");
                        }
                    }
                }
            }
    }
    if (std::fclose(out)) fail("parity close");
    std::printf(
        "{\"working_set\":%zu,\"workers\":%d,\"selected\":\"%s\",\"call_count_checked\":%s,\"placement\":[",
        size_t(E) * f.bytes, pool.workers(), vnni ? "vnni" : "avx2", counted ? "true" : "false");
    std::printf("%d", topo.host_core);
    for (int i = 0; i < 13; ++i)
        std::printf(",%d", pool.worker_cores()[i]);
    std::printf("],\"pool_seconds\":%.17g,\"pool_secondary\":[", pool_seconds / CALLS);
    for (int rotating = 0; rotating < 2; ++rotating) {
        std::printf("%s[", rotating ? "," : "");
        for (int i = 0; i < N; ++i)
            std::printf("%s%.17g", i ? "," : "", pool_secondary[rotating][i] / CALLS);
        std::printf("]");
    }
    std::printf("],\"down_seconds\":[");
    for (int core = 0; core < 2; ++core) {
        std::printf("%s[", core ? "," : "");
        for (int rotating = 0; rotating < 2; ++rotating) {
            std::printf("%s[", rotating ? "," : "");
            for (int i = 0; i < N; ++i)
                std::printf("%s%.17g", i ? "," : "", down_times[core][rotating][i] / CALLS);
            std::printf("]");
        }
        std::printf("]");
    }
    std::printf("]}\n");
}
