// Stock native expert arithmetic, not a serving, routing, or timing measurement.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

extern char** environ;
namespace cpu = strata::kernels::cpu;
namespace gpu = strata::kernels;

namespace {
constexpr int kExperts = 8, kH = 2048, kF = 512, kGU = 23, kD = 12, kQ8K = 15;
constexpr std::array kWidths{1, 2, 4, 6};
constexpr int kWidth = kWidths.back(), kCapacity = 8;
constexpr size_t kGate = 557056, kDown = 589824, kBlob = 2 * kGate + kDown, kPad = 256;
constexpr std::array<size_t, 3> kLengths{kGate, kGate, kDown};
constexpr std::array<int32_t, kCapacity> kDest{6, 1, 4, 0, 7, 3, -1, -1};
constexpr std::array<int32_t, kCapacity> kToken{0, 1, 2, 3, 4, 5, -1, -1};
static_assert(cpu::MAXT >= kWidth && std::endian::native == std::endian::little &&
              sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);

[[noreturn]] void fail(const char* code) {
    std::fprintf(stderr, "%s\n", code);
    std::exit(2);
}
void need(bool test, const char* code) { if (!test) fail(code); }
void ck(cudaError_t status) { need(status == cudaSuccess, "E_CUDA"); }

void checkpoint(char phase) {
    need(std::putchar(phase) == phase && std::fflush(stdout) == 0 && std::getchar() == phase,
         "E_PROTOCOL");
}

bool env_eq(const char* key, std::string_view expected) {
    const char* value = std::getenv(key);
    return value && value == expected;
}

using Offsets = std::array<std::array<uint64_t, kLengths.size()>, kExperts>;
Offsets offsets(char** argv, uint64_t size) {
    Offsets result;
    std::array<std::pair<uint64_t, uint64_t>, kExperts * kLengths.size()> ranges;
    size_t i = 0;
    for (auto& expert : result) {
        for (size_t role = 0; role < kLengths.size(); ++role, ++i) {
            const std::string_view arg(argv[i]);
            const char* end = arg.data() + arg.size();
            auto& start = expert[role];
            const auto parsed = std::from_chars(arg.data(), end, start, 10);
            need(parsed.ec == std::errc{} && parsed.ptr == end && start != 0 &&
                 kLengths[role] <= size && start <= size - kLengths[role], "E_OFFSET");
            ranges[i] = {start, start + kLengths[role]};
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t j = 1; j < ranges.size(); ++j) need(ranges[j - 1].second <= ranges[j].first, "E_OFFSET");
    return result;
}

void read_blob(int fd, const Offsets::value_type& expert, uint8_t* dst) {
    for (size_t role = 0; role < kLengths.size(); ++role) {
        for (size_t done = 0; done < kLengths[role];) {
            const ssize_t n = pread(fd, dst + done, kLengths[role] - done,
                                    static_cast<off_t>(expert[role] + done));
            if (n < 0 && errno == EINTR) continue;
            need(n > 0, "E_READ");
            done += static_cast<size_t>(n);
        }
        dst += kLengths[role];
    }
}

// Native block images, confirmed by the installed quant definitions. Decode
// only d * qs for apples-to-apples activation vectors; q8_1's s and Q8_K's
// integer subsums are metadata, not reconstructed vector components.
struct Q8K { float d; int8_t qs[256]; int16_t sums[16]; };
struct Q81 { uint16_t d, s; int8_t qs[32]; };
static_assert(sizeof(Q8K) == 292 && offsetof(Q8K, qs) == 4 && sizeof(Q81) == 36 && offsetof(Q81, qs) == 4);
template<class Block, size_t N>
constexpr size_t quant_bytes = (N / sizeof(Block::qs)) * sizeof(Block);

template<size_t N> using Rows = std::array<std::array<float, N>, kWidth>;
struct Result { Rows<kH> act; Rows<kF> hidden; Rows<kH> down; };

void check_signal(const void* row, size_t count) {
    const auto* bytes = static_cast<const uint8_t*>(row);
    bool nonzero = false;
    for (size_t i = 0; i < count; ++i) {
        float v;
        std::memcpy(&v, bytes + i * sizeof(v), sizeof(v));
        need(std::isfinite(v), "E_FINITE");
        nonzero |= v != 0;
    }
    need(nonzero, "E_ZERO");
}

float scale(const Q8K& block) { return block.d; }
float scale(const Q81& block) {
    need(std::isfinite(gpu::f32_from_f16(block.s)), "E_FINITE");
    return gpu::f32_from_f16(block.d);
}
template<class Block, size_t N>
void reconstruct(const uint8_t* src, std::array<float, N>& row) {
    constexpr size_t q = sizeof(Block::qs);
    static_assert(N % q == 0);
    for (size_t base = 0; base < N; base += q, src += sizeof(Block)) {
        Block block;
        std::memcpy(&block, src, sizeof(block));
        const float d = scale(block);
        need(std::isfinite(d), "E_FINITE");
        for (size_t j = 0; j < q; ++j) row[base + j] = d * block.qs[j];
    }
    check_signal(row.data(), N);
}

bool poisoned(const uint8_t* bytes, size_t len) {
    return std::all_of(bytes, bytes + len, [](uint8_t b) { return b == 0xff; });
}

template<size_t N>
struct CpuOutput {
    std::array<std::array<float, N + 2>, kWidth> rows;
    std::array<float*, kWidth> ptr;
    CpuOutput() {
        std::memset(rows.data(), 0xff, sizeof(rows));
        for (int t = 0; t < kWidth; ++t) ptr[t] = rows[t].data() + 1;
    }
    void check(int width) const {
        for (int t = 0; t < kWidth; ++t) {
            if (t < width) {
                need(std::bit_cast<uint32_t>(rows[t].front()) == UINT32_MAX &&
                     std::bit_cast<uint32_t>(rows[t].back()) == UINT32_MAX, "E_GUARD");
                check_signal(ptr[t], N);
            } else {
                need(poisoned(reinterpret_cast<const uint8_t*>(rows[t].data()), sizeof(rows[t])), "E_GUARD");
            }
        }
    }
};

void cpu_run(const cpu::NativeFmt& fmt, const uint8_t* blob, const Rows<kH>& x, int width, Result& result) {
    alignas(64) std::array<std::array<uint8_t, cpu::kNativeActBytes>, kWidth> aq;
    alignas(64) std::array<std::array<uint8_t, cpu::kNativeHBytes>, kWidth> hq;
    std::array<const void*, kWidth> ap{}, hp{};
    CpuOutput<kF> hidden;
    CpuOutput<kH> down;
    for (int t = 0; t < width; ++t) {
        std::memset(aq[t].data(), 0xff, aq[t].size());
        cpu::native_quant_act(fmt, x[t].data(), aq[t].data());
        need(poisoned(aq[t].data() + fmt.act_bytes, aq[t].size() - fmt.act_bytes), "E_GUARD");
        reconstruct<Q8K>(aq[t].data(), result.act[t]);
        ap[t] = aq[t].data();
    }
    cpu::native_gu_rows(fmt, blob, ap.data(), width, hidden.ptr.data(), 0, kF);
    hidden.check(width);
    for (int t = 0; t < width; ++t) {
        std::memset(hq[t].data(), 0xff, hq[t].size());
        cpu::native_quant_h(fmt, hidden.ptr[t], hq[t].data());
        need(poisoned(hq[t].data() + fmt.h_bytes, hq[t].size() - fmt.h_bytes), "E_GUARD");
        reconstruct<Q8K>(hq[t].data(), result.hidden[t]);
        hp[t] = hq[t].data();
    }
    cpu::native_down_rows(fmt, blob, hp.data(), width, down.ptr.data(), 0, kH);
    down.check(width);
    for (int t = 0; t < width; ++t) std::copy_n(down.ptr[t], kH, result.down[t].data());
}

struct Stream {
    cudaStream_t value{};
    Stream() { ck(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { ck(cudaStreamDestroy(value)); }
};

template<size_t N>
struct Device {
    uint8_t* ptr{};
    Device() { ck(cudaMalloc(&ptr, N)); }
    ~Device() { ck(cudaFree(ptr)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    template<class T> T* as(size_t off = 0) const { return reinterpret_cast<T*>(ptr + off); }
    void put(const void* src, cudaStream_t s) const { ck(cudaMemcpyAsync(ptr, src, N, cudaMemcpyHostToDevice, s)); }
    void reset(cudaStream_t s) const { ck(cudaMemsetAsync(ptr, 0xff, N, s)); }
    void get(std::array<uint8_t, N>& dest) const { ck(cudaMemcpy(dest.data(), ptr, N, cudaMemcpyDeviceToHost)); }
};

struct GpuProbe {
    static constexpr size_t kXq = quant_bytes<Q81, kH>, kHq = quant_bytes<Q81, kF>;
    static constexpr size_t kField = kCapacity * kF * sizeof(float), kHqOff = 3 * kField;
    static constexpr size_t kScratch = kHqOff + ((kCapacity * kHq + kPad - 1) & ~(kPad - 1));
    static constexpr size_t kRow = kH * sizeof(float);
    static_assert(kField % kPad == 0 && kRow % kPad == 0);

    cudaStream_t s;
    gpu::NativeExpertLayout layout = gpu::native_expert_layout(kGU, kD, kH, kF);
    Device<kBlob> weight;
    Device<sizeof(Rows<kH>)> x;
    Device<sizeof(unsigned long long)> ptr;
    Device<sizeof(int32_t)> groups;
    Device<2 * sizeof(int32_t)> starts;
    Device<sizeof(kDest)> dst, tokens;
    Device<2 * kPad + kCapacity * kXq> xq;
    Device<2 * kPad + kScratch> scratch;
    Device<2 * kPad + kCapacity * kRow> out;

    GpuProbe(cudaStream_t stream, const Rows<kH>& inputs) : s(stream) {
        need(layout.gu_type == kGU && layout.d_type == kD && layout.n_embd == kH && layout.n_ff == kF &&
             layout.gu_row == 1088 && layout.d_row == 288 && layout.up_off == kGate &&
             layout.down_off == 2 * kGate && layout.bytes == kBlob && !layout.tail_off &&
             !layout.had_block && !layout.gu_nib && !layout.d_signs &&
             gpu::native_expert_scratch_bytes(kCapacity, kF) == kScratch, "E_FORMAT");
        const auto address = reinterpret_cast<unsigned long long>(weight.ptr);
        const int32_t count = 1;
        ptr.put(&address, s);
        groups.put(&count, s);
        dst.put(kDest.data(), s);
        tokens.put(kToken.data(), s);
        x.put(inputs.data(), s);
        ck(cudaStreamSynchronize(s));
    }

    void set_width(int width) const {
        const int32_t range[]{0, width};
        starts.put(range, s);
        ck(cudaStreamSynchronize(s));
    }

    void launch(int width) const {
        gpu::quantize_q8_1_rows(x.as<float>(), width, kH, xq.ptr + kPad, s);
        gpu::native_expert_grouped(layout, ptr.as<unsigned long long>(), starts.as<int32_t>(), groups.as<int32_t>(),
                                   dst.as<int32_t>(), tokens.as<int32_t>(), 1, kCapacity, xq.ptr + kPad,
                                   scratch.ptr + kPad, out.as<float>(kPad), s);
    }

    void verify_dispatch(int width) const {
        // Observe what the archive actually launches; this graph is never executed.
        // cap_entries is fixed, and the group width is device data, so only the
        // input quantizer grid depends on the width at this call boundary.
        cudaGraph_t graph{};
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        launch(width);
        ck(cudaStreamEndCapture(s, &graph));
        const std::array<std::string_view, 4> names{
            "quantize_q8_1_kernel", "native_gu_multi_kernelILi23ELb0ELb0EE",
            "swiglu_q8_1_entries_kernel", "native_down_kernelILi12EE"};
        const std::array<unsigned, names.size()> grids{
            static_cast<unsigned>(width * kH / 256), 2 * kF / 8, kCapacity * kF / 256, kH / 8};
        size_t count = 0;
        ck(cudaGraphGetNodes(graph, nullptr, &count));
        need(count == names.size(), "E_DISPATCH");
        std::array<cudaGraphNode_t, names.size()> nodes{};
        std::array<bool, names.size()> seen{};
        ck(cudaGraphGetNodes(graph, nodes.data(), &count));
        for (const auto node : nodes) {
            cudaGraphNodeType type;
            ck(cudaGraphNodeGetType(node, &type));
            need(type == cudaGraphNodeTypeKernel, "E_DISPATCH");
            cudaKernelNodeParams params{};
            ck(cudaGraphKernelNodeGetParams(node, &params));
            const char* name{};
            ck(cudaFuncGetName(&name, params.func));
            need(name, "E_DISPATCH");
            const auto it = std::find_if(names.begin(), names.end(), [name](std::string_view expected) {
                return std::string_view(name).find(expected) != std::string_view::npos;
            });
            need(it != names.end(), "E_DISPATCH");
            const auto i = it - names.begin();
            need(!seen[i] && params.gridDim.x == grids[i] && params.gridDim.y == 1 && params.gridDim.z == 1 &&
                 params.blockDim.x == 256 && params.blockDim.y == 1 && params.blockDim.z == 1 &&
                 params.sharedMemBytes == 0, "E_DISPATCH");
            seen[i] = true;
        }
        ck(cudaGraphDestroy(graph));
    }

    void run(int width, Result& result) const {
        xq.reset(s);
        scratch.reset(s);
        out.reset(s);
        launch(width);
        ck(cudaStreamSynchronize(s));
        std::array<uint8_t, 2 * kPad + kCapacity * kXq> act;
        std::array<uint8_t, 2 * kPad + kScratch> aux;
        std::array<uint8_t, 2 * kPad + kCapacity * kRow> down;
        xq.get(act);
        scratch.get(aux);
        out.get(down);
        const size_t active_f = width * kF * sizeof(float);
        const auto guarded = [](const auto& buf, size_t end) {
            need(poisoned(buf.data(), kPad) && poisoned(buf.data() + end, buf.size() - end), "E_GUARD");
        };
        guarded(act, kPad + width * kXq);
        guarded(aux, kPad + kHqOff + width * kHq);
        guarded(down, down.size() - kPad);
        // Stock SwiGLU writes quantized hidden directly; the float h field is unused.
        need(poisoned(aux.data() + kPad + active_f, kField - active_f) &&
             poisoned(aux.data() + kPad + kField + active_f, 2 * kField - active_f), "E_GUARD");
        for (int t = 0; t < width; ++t) {
            const auto* gate = aux.data() + kPad + t * kF * sizeof(float);
            check_signal(gate, kF);
            check_signal(gate + kField, kF);
            reconstruct<Q81>(act.data() + kPad + t * kXq, result.act[t]);
            reconstruct<Q81>(aux.data() + kPad + kHqOff + t * kHq, result.hidden[t]);
            std::memcpy(result.down[t].data(), down.data() + kPad + kDest[t] * kRow, kRow);
            check_signal(result.down[t].data(), kH);
        }
        for (int dst_row = 0; dst_row < kCapacity; ++dst_row) {
            if (std::find(kDest.begin(), kDest.begin() + width, dst_row) == kDest.begin() + width)
                need(poisoned(down.data() + kPad + dst_row * kRow, kRow), "E_GUARD");
        }
    }
};

struct Metric {
    int n = 0, mismatch = 0, bit_mismatch = 0, cpu_repeat = 0, gpu_repeat = 0;
    double l1_num = 0, l1_den = 0, max_abs = 0;
};

bool bits_differ(float a, float b) { return std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b); }

template<size_t N>
Metric compare(const Rows<N>& a, const Rows<N>& b, int width) {
    Metric m;
    m.n = width * N;
    for (int t = 0; t < width; ++t) for (size_t j = 0; j < N; ++j) {
        const float x = a[t][j], y = b[t][j];
        const double err = std::abs(static_cast<double>(x) - y);
        m.mismatch += x != y;
        m.bit_mismatch += bits_differ(x, y);
        m.l1_num += err;
        m.l1_den += std::abs(static_cast<double>(x));
        m.max_abs = std::max(m.max_abs, err);
    }
    return m;
}

template<size_t N>
int repeat_mismatch(const Rows<N>& a, const Rows<N>& b, int width) {
    int count = 0;
    for (int t = 0; t < width; ++t) for (size_t j = 0; j < N; ++j)
        count += bits_differ(a[t][j], b[t][j]);
    return count;
}

struct Cell {
    Metric act, hidden, down;
    void repeat(const Result& first, const Result& again, int width, int Metric::* field) {
        act.*field = repeat_mismatch(first.act, again.act, width);
        hidden.*field = repeat_mismatch(first.hidden, again.hidden, width);
        down.*field = repeat_mismatch(first.down, again.down, width);
    }
};

void emit_metric(const char* key, const Metric& m) {
    need(std::printf(",\"%s\":{\"n\":%d,\"mismatch\":%d,\"bit_mismatch\":%d,\"l1_num\":%.17g,"
                     "\"l1_den\":%.17g,\"max_abs\":%.17g,\"cpu_repeat\":%d,\"gpu_repeat\":%d}",
                     key, m.n, m.mismatch, m.bit_mismatch, m.l1_num, m.l1_den, m.max_abs,
                     m.cpu_repeat, m.gpu_repeat) >= 0, "E_OUTPUT");
}
} // namespace

int main(int argc, char** argv) {
    const bool cpu_only = argc > 1 && std::string_view(argv[1]) == "--cpu-control";
    if (cpu_only) { --argc; ++argv; }
    need(argc == 2 + kExperts * static_cast<int>(kLengths.size()), "E_ARGS");
    for (char** e = environ; *e; ++e) need(!std::string_view(*e).starts_with("STRATA_"), "E_ENV");
    need(cpu_only ? env_eq("CUDA_VISIBLE_DEVICES", "") :
         env_eq("CUDA_VISIBLE_DEVICES", "0") && env_eq("CUDA_DISABLE_PTX_JIT", "1") &&
         env_eq("CUDA_DEVICE_ORDER", "PCI_BUS_ID"), "E_ENV");
    const int fd = open(argv[1], O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat st{};
    need(fd >= 0 && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0, "E_FILE");
    const auto ranges = offsets(argv + 2, static_cast<uint64_t>(st.st_size));
    need(cpu::cpu_avx2_ok() && !cpu::cpu_vnni_ok() && cpu::cpu_avxvnni_ok() && cpu::iq256_supported(kGU) &&
         (cpu::iq256_variant() & cpu::kIq256Vnni) && cpu::native_gu_mt_min(kGU) == 2, "E_CPU");
    cpu::NativeFmt fmt;
    std::string reason;
    need(cpu::native_fmt(kGU, kD, kH, kF, fmt, reason) && fmt.gu_type == kGU && fmt.d_type == kD &&
         fmt.n_embd == kH && fmt.n_ff == kF && fmt.gu_act == kQ8K && fmt.d_act == kQ8K &&
         fmt.act_bytes == quant_bytes<Q8K, kH> && fmt.h_bytes == quant_bytes<Q8K, kF> &&
         fmt.gu_row == 1088 && fmt.d_row == 288 && fmt.up_off == kGate && fmt.down_off == 2 * kGate &&
         fmt.bytes == kBlob && !fmt.tail_off && !fmt.had_block && !fmt.had_gu && !fmt.had_d, "E_FORMAT");
    const auto blob = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[kBlob]);
    need(blob != nullptr, "E_MEMORY");
    std::mt19937 rng(173);
    Rows<kH> x;
    for (auto& row : x) for (float& v : row) v = (static_cast<int>(rng() % 65536) - 32768) / 32768.f;

    Result a, b, again;
    if (cpu_only) {
        for (const auto& range : ranges) {
            read_blob(fd, range, blob.get());
            for (const int width : kWidths) {
                cpu_run(fmt, blob.get(), x, width, a);
                cpu_run(fmt, blob.get(), x, width, again);
                need(!repeat_mismatch(a.act, again.act, width) &&
                     !repeat_mismatch(a.hidden, again.hidden, width) &&
                     !repeat_mismatch(a.down, again.down, width), "E_REPEAT");
            }
        }
        need(close(fd) == 0, "E_IO");
        std::puts("cpu-control: 32 repeat pairs");
        return 0;
    }

    checkpoint('R');
    int devices = 0;
    ck(cudaGetDeviceCount(&devices));
    need(devices == 1, "E_DEVICE");
    ck(cudaSetDevice(0));
    cudaDeviceProp dev{};
    ck(cudaGetDeviceProperties(&dev, 0));
    need(dev.major == 8 && dev.minor == 6, "E_DEVICE");
    const Stream stream;
    checkpoint('G');
    need(gpu::native_expert_supported(kGU, kD, kH, kF) && !gpu::iq_old_kernels(), "E_DISPATCH");
    const GpuProbe probe(stream.value, x);

    std::array<std::array<Cell, kWidths.size()>, kExperts> cells;
    for (int e = 0; e < kExperts; ++e) {
        read_blob(fd, ranges[e], blob.get());
        probe.weight.put(blob.get(), stream.value);
        for (size_t j = 0; j < kWidths.size(); ++j) {
            const int width = kWidths[j];
            probe.set_width(width);
            if (e == 0) probe.verify_dispatch(width);
            cpu_run(fmt, blob.get(), x, width, a);
            probe.run(width, b);
            auto& cell = cells[e][j];
            cell = {compare(a.act, b.act, width), compare(a.hidden, b.hidden, width), compare(a.down, b.down, width)};
            probe.run(width, again);
            cell.repeat(b, again, width, &Metric::gpu_repeat);
            cpu_run(fmt, blob.get(), x, width, again);
            cell.repeat(a, again, width, &Metric::cpu_repeat);
        }
    }
    need(close(fd) == 0, "E_IO");
    // Fixed field names, <= 12288 components per metric, finite doubles with
    // bounded %g fields: 32 lines well below 64 KiB, never raw values or paths.
    for (int e = 0; e < kExperts; ++e) for (size_t j = 0; j < kWidths.size(); ++j) {
        const auto& cell = cells[e][j];
        need(std::printf("{\"expert\":%d,\"width\":%d", e, kWidths[j]) >= 0, "E_OUTPUT");
        emit_metric("act", cell.act);
        emit_metric("hidden", cell.hidden);
        emit_metric("down", cell.down);
        need(std::fputs("}\n", stdout) >= 0, "E_OUTPUT");
    }
    checkpoint('D'); // Stream and primary context are still live until the grant.
}
