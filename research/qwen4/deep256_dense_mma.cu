// Standalone SM86 IQ4_XS dense crossover diagnostic. Link the stock CUDA archive.
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cxxabi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern char** environ;
namespace k = strata::kernels;

// A and B have contiguous K in each row and column, respectively. Four
// consecutive lanes own four 4-byte fragments from each half of K.
extern "C" __global__ void deep256_dense_mma_fragment(const uint32_t* a, const uint32_t* b, int32_t* out) {
    const int row = threadIdx.x / 4;
    const int word = threadIdx.x % 4;
    const int col = 2 * word;
    a += blockIdx.x * 16 * 8 + row * 8 + word;
    b += blockIdx.x * 8 * 8 + row * 8 + word;
    out += blockIdx.x * 16 * 8 + row * 8 + col;
    int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(a00), "+r"(a01), "+r"(a10), "+r"(a11)
                 : "r"(a[0]), "r"(a[64]), "r"(a[4]), "r"(a[68]), "r"(b[0]), "r"(b[4]));
    out[0] = a00;
    out[1] = a01;
    out[64] = a10;
    out[65] = a11;
}

extern "C" __global__ void deep256_dense_dp4a_fragment(const uint32_t* a, const uint32_t* b, int32_t* out) {
    const int i = threadIdx.x;
    a += (blockIdx.x * 16 + i / 8) * 8;
    b += (blockIdx.x * 8 + i % 8) * 8;
    int32_t dot = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(a[j]), "r"(b[j]));
    }
    out[blockIdx.x * 16 * 8 + i] = dot;
}

namespace {
constexpr int K = 2048, N = 1024, TYPE = 23, CAP = 8, MAX_T = 16;
constexpr int Q_BLOCKS = K / 32, W_BLOCKS = K / 256, IQ_BYTES = 136, Q_BYTES = 36;
constexpr size_t W_SIZE = size_t(N) * W_BLOCKS * IQ_BYTES;
constexpr size_t X_COL = K * sizeof(float), Q_COL = Q_BLOCKS * Q_BYTES, Y_COL = N * sizeof(float);
constexpr size_t GUARD = 256;
constexpr uint8_t INPUT_GUARD = 0x6d;
constexpr uint32_t SEED = 173;
constexpr int SLOTS = 96, PARITY_SLOTS = 2, WARMUPS = 32, TRIPLETS = 12, CALLS = 128;
// Keep the registered widths' order and rotating offsets. T6 was the dominant #49 writer width.
constexpr std::array<int, 7> WIDTHS{1, 4, 8, 9, 12, 16, 6};
constexpr std::array<int8_t, 16> IQ_CODE{-127, -104, -83, -65, -49, -35, -22, -10,
                                          1,   13,  25,  38,  53,  69,  89, 113};
constexpr int FRAGMENT_CASES = 9, FRAGMENT_CELLS = FRAGMENT_CASES * 16 * 8;
constexpr const char* MMA_SYMBOL = "deep256_dense_mma_fragment";
constexpr const char* DP4A_SYMBOL = "deep256_dense_dp4a_fragment";

enum class Arm { control, tc, router };
constexpr std::array<Arm, 3> ARMS{Arm::control, Arm::tc, Arm::router};
constexpr std::array<const char*, 3> ARM_NAMES{"control", "tc", "default"};

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void ck(cudaError_t code, const char* what) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
}
void checkpoint(char phase) {
    need(std::putchar(phase) == phase && std::fflush(stdout) == 0 && std::getchar() == phase,
         "missing owner grant");
}
bool env_eq(const char* name, std::string_view expected) {
    const char* value = std::getenv(name);
    return value && expected == value;
}

struct Buffer {
    uint8_t* data{};
    explicit Buffer(size_t bytes) { ck(cudaMalloc(&data, bytes), "allocate device buffer"); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void poison(size_t bytes, uint8_t value, cudaStream_t stream) const {
        ck(cudaMemsetAsync(data, value, bytes, stream), "poison device buffer");
    }
    void upload(size_t at, const void* src, size_t bytes, cudaStream_t stream) const {
        ck(cudaMemcpyAsync(data + at, src, bytes, cudaMemcpyHostToDevice, stream), "upload fixture");
    }
    void download(size_t at, void* dst, size_t bytes) const {
        ck(cudaMemcpy(dst, data + at, bytes, cudaMemcpyDeviceToHost), "download fixture");
    }
};

struct Stream {
    cudaStream_t s{};
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { cudaStreamDestroy(s); }
    void sync() const { ck(cudaStreamSynchronize(s), "synchronize stream"); }
};

struct Event {
    cudaEvent_t e{};
    Event() { ck(cudaEventCreate(&e), "create timing event"); }
    ~Event() { cudaEventDestroy(e); }
};

struct Rng {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

int signed_byte(uint8_t v) { return v < 128 ? int(v) : int(v) - 256; }
uint16_t le16(const uint8_t* p) { return uint16_t(p[0] | (uint16_t(p[1]) << 8)); }
void store16(uint8_t* p, uint16_t bits) {
    p[0] = uint8_t(bits);
    p[1] = uint8_t(bits >> 8);
}

bool all_bytes(const uint8_t* first, const uint8_t* last, uint8_t value) {
    return std::all_of(first, last, [value](uint8_t b) { return b == value; });
}

struct IntCase {
    std::array<int8_t, 16 * 32> a{};
    std::array<int8_t, 8 * 32> b{};
};

IntCase integer_case(int test) {
    IntCase c;
    Rng rng{SEED};
    switch (test) {
    case 0: // One decoded IQ4_XS subblock per row, spanning the signed codebook.
        for (size_t j = 0; j < c.a.size(); ++j) c.a[j] = IQ_CODE[(rng.next() + j) & 15];
        for (auto& v : c.b) v = int8_t(signed_byte(uint8_t(rng.next())));
        break;
    case 1:
    case 2:
        c.a.fill(-128);
        c.b.fill(test == 1 ? -128 : 127);
        break;
    case 3: // The two halves contribute opposite dots, including full signed weight extrema.
        for (size_t j = 0; j < c.a.size(); ++j) c.a[j] = (j % 2) ? 127 : -128;
        for (size_t j = 0; j < c.b.size(); ++j) c.b[j] = (j % 32 < 16) ? 127 : -127;
        break;
    case 4:
    case 5:
    case 6:
    case 7: {
        // Asymmetric one-hots cover every K coordinate and all fragment rows/columns.
        const int band = test - 4;
        for (int r = 0; r < 16; ++r) c.a[r * 32 + 8 * band + (r + 3 * band) % 8] = int8_t(3 * r - 31);
        for (int col = 0; col < 8; ++col) c.b[col * 32 + 8 * band + (3 * col + band) % 8] = int8_t(37 - 11 * col);
        break;
    }
    default:
        for (auto& v : c.a) v = int8_t(signed_byte(uint8_t(rng.next())));
        for (auto& v : c.b) v = int8_t(signed_byte(uint8_t(rng.next())));
    }
    return c;
}

// Explicit byte packing, independent of the scalar reference's layout.
template<size_t NBytes>
void pack(const std::array<int8_t, NBytes>& src, uint32_t* dst) {
    static_assert(NBytes % 4 == 0);
    for (size_t i = 0; i < NBytes; i += 4) {
        dst[i / 4] = 0;
        for (int j = 0; j < 4; ++j) dst[i / 4] |= uint32_t(uint8_t(src[i + j])) << (8 * j);
    }
}

struct IntegerResult {
    int mma_mismatches{}, dp4a_mismatches{};
    bool guards{}, inputs{};
    bool ok() const { return mma_mismatches == 0 && dp4a_mismatches == 0 && guards && inputs; }
};

IntegerResult integer_parity(const Stream& stream) {
    std::array<IntCase, FRAGMENT_CASES> cases;
    std::array<uint32_t, FRAGMENT_CASES * 16 * 8> a;
    std::array<uint32_t, FRAGMENT_CASES * 8 * 8> b;
    for (int test = 0; test < FRAGMENT_CASES; ++test) {
        cases[test] = integer_case(test);
        pack(cases[test].a, a.data() + test * 16 * 8);
        pack(cases[test].b, b.data() + test * 8 * 8);
    }
    constexpr size_t ACTIVE = FRAGMENT_CELLS * sizeof(int32_t), FRAME = ACTIVE + 2 * GUARD;
    Buffer da(sizeof(a)), db(sizeof(b)), mma(FRAME), dp4a(FRAME);
    da.upload(0, a.data(), sizeof(a), stream.s);
    db.upload(0, b.data(), sizeof(b), stream.s);
    mma.poison(FRAME, 0x5a, stream.s);
    dp4a.poison(FRAME, 0xa5, stream.s);
    const auto* ap = reinterpret_cast<const uint32_t*>(da.data);
    const auto* bp = reinterpret_cast<const uint32_t*>(db.data);
    deep256_dense_mma_fragment<<<FRAGMENT_CASES, 32, 0, stream.s>>>(ap, bp, reinterpret_cast<int32_t*>(mma.data + GUARD));
    ck(cudaGetLastError(), "launch signed MMA fragment");
    deep256_dense_dp4a_fragment<<<FRAGMENT_CASES, 128, 0, stream.s>>>(ap, bp, reinterpret_cast<int32_t*>(dp4a.data + GUARD));
    ck(cudaGetLastError(), "launch signed DP4A fragment");
    stream.sync();
    std::array<int32_t, FRAME / sizeof(int32_t)> ma, dp;
    mma.download(0, ma.data(), FRAME);
    dp4a.download(0, dp.data(), FRAME);
    auto guards = [&](const auto& frame, uint8_t poison) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(frame.data());
        return all_bytes(bytes, bytes + GUARD, poison) && all_bytes(bytes + GUARD + ACTIVE, bytes + FRAME, poison);
    };
    decltype(a) after_a;
    decltype(b) after_b;
    da.download(0, after_a.data(), sizeof(a));
    db.download(0, after_b.data(), sizeof(b));
    IntegerResult result{0, 0, guards(ma, 0x5a) && guards(dp, 0xa5), a == after_a && b == after_b};
    for (int test = 0; test < FRAGMENT_CASES; ++test) {
        for (int r = 0; r < 16; ++r) {
            for (int col = 0; col < 8; ++col) {
                int32_t want = 0;
                for (int j = 0; j < 32; ++j) want += int(cases[test].a[r * 32 + j]) * int(cases[test].b[col * 32 + j]);
                const size_t idx = GUARD / sizeof(int32_t) + (test * 16 + r) * 8 + col;
                result.mma_mismatches += ma[idx] != want;
                result.dp4a_mismatches += dp[idx] != want;
            }
        }
    }
    return result;
}

void fill_weights(std::vector<uint8_t>& w, int slot) {
    Rng rng{SEED + uint32_t(slot) * 0x9e3779b9u};
    for (int r = 0; r < N; ++r) {
        for (int blk = 0; blk < W_BLOCKS; ++blk) {
            uint8_t* p = w.data() + (r * W_BLOCKS + blk) * IQ_BYTES;
            const uint32_t d = rng.next();
            // Vary sign and mantissa at a bounded scale. Slot 0 adds signed
            // zero, zero subscale and exact cancellation rows to the same layout.
            store16(p, slot == 0 && r == 0 ? 0x8000 : uint16_t(0x1800 | (d & 0x83ff)));
            for (int i = 2; i < IQ_BYTES; ++i) p[i] = uint8_t(rng.next());
            if (slot == 0 && r == 1) {
                store16(p + 2, 0xaaaa); // Every subscale encodes 32, hence signed scale zero.
                std::fill(p + 4, p + 8, 0);
            } else if (slot == 0 && r == 2) {
                for (int i = 8; i < IQ_BYTES; ++i) p[i] = uint8_t((p[i] & 15) * 17);
            }
        }
    }
}

void fill_activations(std::vector<float>& x, int slot) {
    Rng rng{SEED + 1 + uint32_t(slot) * 0x85ebca6bu};
    for (int col = 0; col < MAX_T; ++col) {
        for (int j = 0; j < K; ++j) {
            float v = float(int(rng.next() % 4097) - 2048) / 2048.0f;
            if (slot == 0 && col == 0) v = (j % 32 < 16) ? 1.0f : -1.0f;
            if (slot == 0 && col == 1) v = (j % 2) ? -0.0f : 0.0f;
            x[col * K + j] = v;
        }
    }
}

struct Fixture {
    static constexpr size_t W_STRIDE = W_SIZE + 2 * GUARD, X_SIZE = MAX_T * X_COL;
    static constexpr size_t X_STRIDE = X_SIZE + 2 * GUARD;
    static constexpr size_t Q_FRAME = MAX_T * Q_COL + 2 * GUARD, Y_FRAME = MAX_T * Y_COL + 2 * GUARD;
    Stream stream;
    Buffer weights, inputs, q8{Q_FRAME}, output{Y_FRAME};
    size_t slots;

    explicit Fixture(size_t count) : weights(count * W_STRIDE), inputs(count * X_STRIDE), slots(count) {
        weights.poison(count * W_STRIDE, INPUT_GUARD, stream.s);
        inputs.poison(count * X_STRIDE, INPUT_GUARD, stream.s);
        std::vector<uint8_t> w(W_SIZE);
        std::vector<float> x(MAX_T * K);
        for (size_t slot = 0; slot < slots; ++slot) {
            fill_weights(w, int(slot));
            fill_activations(x, int(slot));
            weights.upload(slot * W_STRIDE + GUARD, w.data(), W_SIZE, stream.s);
            inputs.upload(slot * X_STRIDE + GUARD, x.data(), X_SIZE, stream.s);
            stream.sync(); // The next slot reuses both pageable staging buffers.
        }
    }

    bool inputs_intact(int slot, const std::vector<uint8_t>& w) const {
        std::vector<float> x(MAX_T * K);
        fill_activations(x, slot);
        std::vector<uint8_t> got(W_STRIDE);
        const auto same_guarded = [&](const Buffer& buffer, size_t stride, const void* expected, size_t active) {
            buffer.download(slot * stride, got.data(), stride);
            return all_bytes(got.data(), got.data() + GUARD, INPUT_GUARD) &&
                   all_bytes(got.data() + GUARD + active, got.data() + stride, INPUT_GUARD) &&
                   std::memcmp(got.data() + GUARD, expected, active) == 0;
        };
        return same_guarded(weights, W_STRIDE, w.data(), W_SIZE) && same_guarded(inputs, X_STRIDE, x.data(), X_SIZE);
    }

    void launch(Arm arm, int t, size_t slot) const {
        const auto* w = weights.data + slot * W_STRIDE + GUARD;
        const auto* x = reinterpret_cast<const float*>(inputs.data + slot * X_STRIDE + GUARD);
        auto* quant = q8.data + GUARD;
        auto* y = reinterpret_cast<float*>(output.data + GUARD);
        for (int col = 0; col < t; col += CAP) {
            k::native_quantize_q8_1(x + col * K, quant + col * Q_COL, K, std::min(CAP, t - col), stream.s);
        }
        switch (arm) {
        case Arm::control:
            for (int col = 0; col < t; col += CAP) {
                k::native_iq4_xs_mmvq(w, quant + col * Q_COL, y + col * N, K, N, std::min(CAP, t - col), stream.s);
            }
            break;
        case Arm::tc:
            need(k::dense_i8_tc_mmvq(TYPE, w, quant, y, K, N, t, stream.s), "forced dense TC declined");
            break;
        case Arm::router:
            k::native_mmvq(TYPE, w, quant, y, K, N, t, stream.s);
            break;
        }
    }
};

struct Node {
    std::string symbol;
    dim3 grid, block;
    unsigned shared{};
};

struct Dispatch {
    std::vector<Node> nodes;
    size_t node_count{};
    bool linear{}, matches{};
};

std::string name_for_match(const std::string& symbol) {
    int status{};
    const std::unique_ptr<char, decltype(&std::free)> decoded(
        abi::__cxa_demangle(symbol.c_str(), nullptr, nullptr, &status), &std::free);
    return status == 0 ? std::string(decoded.get()) : symbol;
}

bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

bool geometry(const Node& n, unsigned grid, unsigned bx, unsigned by = 1) {
    return n.grid.x == grid && n.grid.y == 1 && n.grid.z == 1 &&
           n.block.x == bx && n.block.y == by && n.block.z == 1 && n.shared == 0;
}

bool graph_matches(const Dispatch& d, Arm arm, int t) {
    const bool tc = arm == Arm::tc || (arm == Arm::router && t >= 9);
    const size_t chunks = (t + CAP - 1) / CAP;
    if (!d.linear || d.nodes.size() != chunks + (tc ? 1 : chunks)) return false;
    for (size_t i = 0; i < chunks; ++i) {
        const auto& n = d.nodes[i];
        const int cols = std::min(CAP, t - int(i) * CAP);
        if (!geometry(n, K * cols / 256, 256) ||
            !has(name_for_match(n.symbol), "::native_quantize_q8_1_kernel(")) return false;
    }
    if (tc) {
        const auto& n = d.nodes[chunks];
        const auto name = name_for_match(n.symbol);
        return geometry(n, N / 16, 256) &&
               has(name, t <= 8 ? "::dense_i8_tc_decode_ksplit_kernel<23, 1>(" : "::dense_i8_tc_decode_ksplit_kernel<23, 2>(");
    }
    for (size_t i = 0; i < chunks; ++i) {
        const auto& n = d.nodes[chunks + i];
        const int cols = std::min(CAP, t - int(i) * CAP);
        const auto name = name_for_match(n.symbol);
        if (cols == 1) {
            if (!geometry(n, N / 4, 32, 4) || !has(name, "::native_iq4_xs_mmvq_kernel<true>(")) return false;
        } else if (!geometry(n, N / 2, 32, 4) || !has(name, "::b6_mmvq_rows_kernel<") ||
                   !has(name, "::IQ4XSTraits, " + std::to_string(cols) + ", 2>(")) {
            return false;
        }
    }
    return true;
}

Dispatch capture(const Fixture& f, Arm arm, int t) {
    ck(cudaStreamBeginCapture(f.stream.s, cudaStreamCaptureModeThreadLocal), "begin dispatch graph");
    f.launch(arm, t, 0);
    cudaGraph_t graph{};
    ck(cudaStreamEndCapture(f.stream.s, &graph), "end dispatch graph");
    size_t n = 0;
    ck(cudaGraphGetNodes(graph, nullptr, &n), "count dispatch nodes");
    // All supported arms are single-stream chains with at most four kernels.
    std::array<cudaGraphNode_t, 8> nodes{}, parent{};
    Dispatch result;
    result.node_count = n;
    if (n == 0 || n > nodes.size()) {
        ck(cudaGraphDestroy(graph), "destroy unexpected dispatch graph");
        return result;
    }
    ck(cudaGraphGetNodes(graph, nodes.data(), &n), "get dispatch nodes");
    bool linear = true;
    for (size_t i = 0; i < n; ++i) {
        size_t count = 0;
        ck(cudaGraphNodeGetDependencies(nodes[i], nullptr, &count), "count graph dependencies");
        if (count > 1) linear = false;
        if (count == 1) ck(cudaGraphNodeGetDependencies(nodes[i], &parent[i], &count), "get graph dependency");
    }
    std::array<size_t, 8> order{};
    cudaGraphNode_t previous{};
    for (size_t i = 0; i < n && linear; ++i) {
        size_t found = n;
        for (size_t j = 0; j < n; ++j) {
            if (parent[j] != previous) continue;
            if (found != n) { linear = false; break; }
            found = j;
        }
        if (found == n) linear = false;
        if (linear) { order[i] = found; previous = nodes[found]; }
    }
    result.linear = linear;
    for (size_t i = 0; i < n; ++i) {
        const auto node = nodes[linear ? order[i] : i];
        cudaGraphNodeType type;
        ck(cudaGraphNodeGetType(node, &type), "read graph node type");
        if (type != cudaGraphNodeTypeKernel) { result.linear = false; continue; }
        cudaKernelNodeParams p{};
        ck(cudaGraphKernelNodeGetParams(node, &p), "read graph launch parameters");
        const char* symbol = nullptr;
        ck(cudaFuncGetName(&symbol, p.func), "read graph launch symbol");
        const std::string_view name = symbol ? symbol : "";
        if (name.empty() || name.size() > 512 ||
            name.find_first_not_of("_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") != name.npos) {
            result.linear = false;
            continue;
        }
        result.nodes.push_back({std::string(name), p.gridDim, p.blockDim, p.sharedMemBytes});
    }
    ck(cudaGraphDestroy(graph), "destroy dispatch graph");
    result.matches = graph_matches(result, arm, t);
    return result;
}

struct Readback {
    std::vector<uint8_t> frame;
    size_t size;
    const uint8_t* data() const { return frame.data() + GUARD; }

    bool operator==(const Readback& rhs) const {
        return size == rhs.size && std::memcmp(data(), rhs.data(), size) == 0;
    }
};

struct Frame {
    Readback q, y;
};

Frame run_frame(const Fixture& f, Arm arm, int t, int slot, uint8_t poison, bool& guards) {
    f.q8.poison(Fixture::Q_FRAME, poison, f.stream.s);
    f.output.poison(Fixture::Y_FRAME, poison, f.stream.s);
    f.launch(arm, t, slot);
    f.stream.sync();
    auto read = [&](const Buffer& buffer, size_t capacity, size_t active) {
        std::vector<uint8_t> frame(capacity);
        buffer.download(0, frame.data(), capacity);
        guards &= all_bytes(frame.data(), frame.data() + GUARD, poison) &&
                  all_bytes(frame.data() + GUARD + active, frame.data() + capacity, poison);
        return Readback{std::move(frame), active};
    };
    return {read(f.q8, Fixture::Q_FRAME, t * Q_COL), read(f.output, Fixture::Y_FRAME, t * Y_COL)};
}

float result_value(const Frame& f, size_t out) {
    float v;
    std::memcpy(&v, f.y.data() + out * sizeof(float), sizeof(float));
    return v;
}

struct Error {
    double max_abs{}, sum_sq{}, ref_sq{};
    size_t nonfinite{}, outside{};

    void add(double got, double ref, double bound) {
        if (!std::isfinite(got) || !std::isfinite(ref) || !std::isfinite(bound)) { ++nonfinite; return; }
        const double err = std::abs(got - ref);
        max_abs = std::max(max_abs, err);
        sum_sq += err * err;
        ref_sq += ref * ref;
        outside += err > bound;
    }
    bool ok() const { return !nonfinite && !outside; }
};

struct Parity {
    size_t cells{}, bit_differences{}, signed_zero_only{}, default_differences{};
    bool guards{true}, reproducible{true}, q8_exact{true}, q8_fixture{true};
    Error control, tc, difference;

    const char* rejection() const {
        if (!guards) return "dense-guards";
        if (!reproducible) return "dense-repeat";
        if (!q8_exact || !q8_fixture) return "quantized-activation";
        if (default_differences) return "default-output";
        if (!control.ok() || !tc.ok() || !difference.ok()) return "floating-bound";
        return nullptr;
    }
    const char* classification() const {
        if (rejection()) return "rejected";
        if (!bit_differences) return "exact";
        if (signed_zero_only == bit_differences) return "signed_zero_only";
        return "bounded_fp_difference";
    }
};

bool sanity_q8(const Frame& a, int t, int slot) {
    for (size_t pos = 0; pos < a.q.size; pos += Q_BYTES) {
        const auto* b = a.q.data() + pos;
        const float d = k::f32_from_f16(le16(b));
        const float sum = k::f32_from_f16(le16(b + 2));
        if (!std::isfinite(d) || !std::isfinite(sum) || d < 0) return false;
        if (slot != 0 || pos >= size_t(std::min(2, t)) * Q_COL) continue;
        const bool canceled = pos < Q_COL;
        const float want = k::f32_from_f16(k::f16_from_f32(1.0f / 127.0f));
        if (sum != 0 || d != (canceled ? want : 0.0f)) return false;
        for (int j = 0; j < 32; ++j) {
            if (signed_byte(b[4 + j]) != (canceled ? (j < 16 ? 127 : -127) : 0)) return false;
        }
    }
    return true;
}

struct DotRef {
    double value{}, abs_terms{};
    // The dot and integer subscale are exact, and both reductions combine 64
    // subblock terms. Allow 128 binary32 roundings along any contribution path.
    double bound() const { return 128 * double(std::numeric_limits<float>::epsilon()) * abs_terms; }
};

DotRef oracle(const std::array<int8_t, K>& code, const std::array<double, Q_BLOCKS>& scales, const uint8_t* q) {
    DotRef ref;
    for (int b = 0; b < Q_BLOCKS; ++b) {
        const uint8_t* xb = q + b * Q_BYTES;
        double dx = k::f32_from_f16(le16(xb));
        int32_t dot = 0;
        for (int j = 0; j < 32; ++j) dot += int(code[b * 32 + j]) * signed_byte(xb[4 + j]);
        const double term = scales[b] * dx * dot;
        ref.value += term;
        ref.abs_terms += std::abs(term);
    }
    return ref;
}

void dense_parity(const Fixture& f, int t, int slot, const std::vector<uint8_t>& weights, Parity& p) {
    std::array<Frame, ARMS.size()> frames;
    for (size_t i = 0; i < ARMS.size(); ++i) {
        frames[i] = run_frame(f, ARMS[i], t, slot, 0xa5, p.guards);
        const auto again = run_frame(f, ARMS[i], t, slot, 0x5a, p.guards);
        p.reproducible &= again.q == frames[i].q && again.y == frames[i].y;
    }
    const auto& a = frames[0];
    const auto& b = frames[1];
    const auto& d = frames[2];
    const auto& routed = t >= 9 ? b : a;
    const bool same_q8 = a.q == b.q;
    p.q8_exact &= same_q8 && a.q == d.q;
    p.q8_fixture &= sanity_q8(a, t, slot) && (same_q8 || sanity_q8(b, t, slot));

    for (int r = 0; r < N; ++r) {
        std::array<int8_t, K> code;
        std::array<double, Q_BLOCKS> scales;
        for (int blk = 0; blk < W_BLOCKS; ++blk) {
            const uint8_t* w = weights.data() + (r * W_BLOCKS + blk) * IQ_BYTES;
            const double dw = k::f32_from_f16(le16(w));
            const uint16_t hi = le16(w + 2);
            for (int sub = 0; sub < 8; ++sub) {
                const int idx = blk * 8 + sub;
                const int lo = (w[4 + sub / 2] >> (4 * (sub % 2))) & 15;
                const int ls = (lo | (((hi >> (2 * sub)) & 3) << 4)) - 32;
                scales[idx] = dw * ls;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t packed = w[8 + 16 * sub + j % 16];
                    code[idx * 32 + j] = IQ_CODE[(packed >> (j >= 16 ? 4 : 0)) & 15];
                }
            }
        }
        for (int col = 0; col < t; ++col) {
            const size_t at = size_t(col) * N + r;
            const auto ar = oracle(code, scales, a.q.data() + col * Q_COL);
            const auto br = same_q8 ? ar : oracle(code, scales, b.q.data() + col * Q_COL);
            const double av = result_value(a, at), bv = result_value(b, at);
            const bool different = std::memcmp(a.y.data() + at * sizeof(float), b.y.data() + at * sizeof(float), sizeof(float)) != 0;
            ++p.cells;
            p.bit_differences += different;
            p.signed_zero_only += different && av == 0.0 && bv == 0.0;
            p.default_differences += std::memcmp(d.y.data() + at * sizeof(float), routed.y.data() + at * sizeof(float), sizeof(float)) != 0;
            p.control.add(av, ar.value, ar.bound());
            p.tc.add(bv, br.value, br.bound());
            p.difference.add(bv, av, ar.bound() + br.bound());
        }
    }
}

using Samples = std::array<std::array<std::array<float, 3>, TRIPLETS>, WIDTHS.size()>;

size_t slot_offset(size_t width_index, size_t triplet) {
    return (width_index * 31 + triplet * 17) % SLOTS;
}

Samples time(const Fixture& f) {
    Event start, stop;
    Samples samples{};
    for (size_t wi = 0; wi < WIDTHS.size(); ++wi) {
        for (int i = 0; i < TRIPLETS; ++i) {
            // Same starting slot and identical activations in all three flanks.
            const size_t offset = slot_offset(wi, i);
            for (size_t flank = 0; flank < 3; ++flank) {
                const Arm arm = flank == 1 ? Arm::tc : Arm::control;
                for (int j = 0; j < WARMUPS; ++j) f.launch(arm, WIDTHS[wi], (offset + j) % f.slots);
                f.stream.sync();
                ck(cudaEventRecord(start.e, f.stream.s), "record timing start");
                for (int j = 0; j < CALLS; ++j) f.launch(arm, WIDTHS[wi], (offset + WARMUPS + j) % f.slots);
                ck(cudaEventRecord(stop.e, f.stream.s), "record timing stop");
                f.stream.sync();
                float& ms = samples[wi][i][flank];
                ck(cudaEventElapsedTime(&ms, start.e, stop.e), "measure complete calls");
                need(std::isfinite(ms) && ms > 0, "invalid CUDA event interval");
            }
        }
    }
    return samples;
}

void json_error(std::ostream& out, const Error& e) {
    out << "{\"max_abs\":" << e.max_abs << ",\"relative_rms\":";
    if (e.nonfinite || (e.ref_sq == 0 && e.sum_sq != 0)) out << "null";
    else out << (e.ref_sq ? std::sqrt(e.sum_sq / e.ref_sq) : 0.0);
    out << ",\"out_of_bound\":" << e.outside << ",\"nonfinite\":" << e.nonfinite << '}';
}

void json_dims(std::ostream& out, dim3 d) { out << '[' << d.x << ',' << d.y << ',' << d.z << ']'; }

std::string run(const Fixture& fixture, const cudaDeviceProp& dev, bool measure) {
    const auto integer = integer_parity(fixture.stream);
    std::array<Parity, WIDTHS.size()> parity;
    std::array<std::array<Dispatch, ARMS.size()>, WIDTHS.size()> dispatch;
    const char* reason = integer.ok() ? nullptr : "signed-integer-parity";
    bool inputs = true;
    std::vector<uint8_t> weights(W_SIZE);
    for (int slot = 0; slot < PARITY_SLOTS; ++slot) {
        fill_weights(weights, slot);
        for (size_t i = 0; i < WIDTHS.size(); ++i) dense_parity(fixture, WIDTHS[i], slot, weights, parity[i]);
        inputs &= fixture.inputs_intact(slot, weights);
    }
    for (size_t i = 0; i < WIDTHS.size(); ++i) {
        for (size_t arm = 0; arm < ARMS.size(); ++arm) {
            dispatch[i][arm] = capture(fixture, ARMS[arm], WIDTHS[i]);
            if (!reason && !dispatch[i][arm].matches) reason = "dispatch-graph";
        }
    }
    if (!reason && !inputs) reason = "dense-inputs";
    for (const auto& p : parity) if (!reason) reason = p.rejection();
    const size_t working_bytes = fixture.slots * W_SIZE;
    const bool rotate_ok = working_bytes > size_t(dev.l2CacheSize) && dev.l2CacheSize > 0 && CALLS >= SLOTS;
    if (!reason && measure && !rotate_ok) reason = "rotating-working-set";
    Samples samples{};
    if (measure && !reason) samples = time(fixture);
    ck(cudaDeviceSynchronize(), "synchronize before owner drain grant");

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha << std::setprecision(12) << "{\"schema\":1,\"parity\":" << !reason << ",\"reason\":";
    if (reason) out << '"' << reason << '"';
    else out << "null";
    out << ",\"shape\":{\"sm\":86,\"type\":" << TYPE << ",\"k\":" << K << ",\"n\":" << N
        << ",\"b6\":" << k::native_mmvq_b6_rows() << ",\"chunk_limit\":" << CAP << ",\"seed\":" << SEED
        << ",\"weight_bytes\":" << W_SIZE << ",\"activation_bytes_per_col\":" << X_COL
        << ",\"q8_bytes_per_col\":" << Q_COL << ",\"output_bytes_per_col\":" << Y_COL
        << ",\"parity_slots\":" << PARITY_SLOTS << ",\"slots\":" << fixture.slots
        << ",\"l2_bytes\":" << dev.l2CacheSize << ",\"rotating_weight_bytes\":" << working_bytes
        << ",\"beyond_l2\":" << rotate_ok << ",\"warmups\":" << WARMUPS << ",\"calls\":" << CALLS
        << ",\"triplets\":" << TRIPLETS << ",\"timing_unit\":\"ms_per_128_complete_calls\",\"widths\":[";
    for (size_t i = 0; i < WIDTHS.size(); ++i) out << (i ? "," : "") << WIDTHS[i];
    out << "]},\"integer\":{\"cases\":" << FRAGMENT_CASES << ",\"cells\":" << FRAGMENT_CELLS
        << ",\"mma_symbol\":\"" << MMA_SYMBOL << "\",\"dp4a_symbol\":\"" << DP4A_SYMBOL
        << "\",\"mma_mismatches\":" << integer.mma_mismatches << ",\"dp4a_mismatches\":" << integer.dp4a_mismatches
        << ",\"guards\":" << integer.guards << ",\"inputs_unchanged\":" << integer.inputs << "},\"dispatch\":{";
    for (size_t i = 0; i < WIDTHS.size(); ++i) {
        out << (i ? "," : "") << "\"t" << WIDTHS[i] << "\":{";
        for (size_t arm = 0; arm < ARMS.size(); ++arm) {
            const auto& d = dispatch[i][arm];
            out << (arm ? "," : "") << '"' << ARM_NAMES[arm] << "\":{\"linear\":" << d.linear
                << ",\"matches\":" << d.matches << ",\"node_count\":" << d.node_count << ",\"nodes\":[";
            for (size_t j = 0; j < d.nodes.size(); ++j) {
                const auto& node = d.nodes[j];
                out << (j ? "," : "") << "{\"symbol\":\"" << node.symbol << "\",\"grid\":";
                json_dims(out, node.grid);
                out << ",\"block\":";
                json_dims(out, node.block);
                out << ",\"dynamic_shared_bytes\":" << node.shared << '}';
            }
            out << "]}";
        }
        out << '}';
    }
    out << "},\"floating\":{\"inputs_unchanged\":" << inputs;
    for (size_t i = 0; i < WIDTHS.size(); ++i) {
        const auto& p = parity[i];
        out << ",\"t" << WIDTHS[i] << "\":{\"cells\":" << p.cells << ",\"classification\":\"" << p.classification()
            << "\",\"useful_columns\":" << WIDTHS[i] << ",\"tile_columns\":" << ((WIDTHS[i] + 7) / 8) * 8
            << ",\"bit_differences\":" << p.bit_differences << ",\"signed_zero_only\":" << p.signed_zero_only
            << ",\"default_differences\":" << p.default_differences << ",\"guards\":" << p.guards
            << ",\"reproducible\":" << p.reproducible << ",\"q8_exact\":" << p.q8_exact
            << ",\"q8_fixture\":" << p.q8_fixture << ",\"control_error\":";
        json_error(out, p.control);
        out << ",\"tc_error\":";
        json_error(out, p.tc);
        out << ",\"tc_vs_control\":";
        json_error(out, p.difference);
        out << '}';
    }
    out << "},\"timings\":";
    if (measure && !reason) {
        out << '{';
        for (size_t i = 0; i < WIDTHS.size(); ++i) {
            out << (i ? "," : "") << "\"t" << WIDTHS[i] << "\":[";
            for (size_t j = 0; j < TRIPLETS; ++j) {
                const auto& triplet = samples[i][j];
                out << (j ? "," : "") << "{\"index\":" << j << ",\"slot_offset\":" << slot_offset(i, j)
                    << ",\"ms\":[" << triplet[0] << ',' << triplet[1] << ',' << triplet[2] << "]}";
            }
            out << ']';
        }
        out << '}';
    } else {
        out << "null";
    }
    out << "}\n";
    return out.str();
}

void publish(const std::string& payload) {
    need(payload.size() <= (1u << 20) && !payload.empty() && payload.back() == '\n' &&
         std::fwrite(payload.data(), 1, payload.size(), stdout) == payload.size(), "write JSON evidence");
    checkpoint('D');
}
} // namespace

int main(int argc, char** argv) {
    try {
        need(argc == 2 && (std::string_view(argv[1]) == "--parity" || std::string_view(argv[1]) == "--both"),
             "usage: deep256_dense_mma --parity|--both");
        const bool measure = std::string_view(argv[1]) == "--both";
        for (char** e = environ; *e; ++e) {
            need(std::strncmp(*e, "STRATA_", 7) != 0, "unexpected Strata override");
        }
        need(env_eq("CUDA_VISIBLE_DEVICES", "0") && env_eq("CUDA_DEVICE_ORDER", "PCI_BUS_ID") &&
             env_eq("CUDA_DISABLE_PTX_JIT", "1"), "unbound CUDA environment");
        checkpoint('R');
        int count = 0;
        ck(cudaGetDeviceCount(&count), "count visible devices");
        need(count == 1, "one bounded device required");
        ck(cudaSetDevice(0), "establish sole CUDA context");
        cudaDeviceProp dev{};
        ck(cudaGetDeviceProperties(&dev, 0), "read SM86 device properties");
        need(dev.major == 8 && dev.minor == 6, "SM86 required");
        checkpoint('G');
        k::native_mmvq_set_b6_rows(1);
        if (k::native_mmvq_weight_bytes(TYPE, K, N) != W_SIZE || k::native_q8_1_bytes(K, CAP) != CAP * Q_COL) {
            ck(cudaDeviceSynchronize(), "synchronize rejected block layout");
            publish("{\"schema\":1,\"parity\":false,\"reason\":\"stock-block-layout\",\"timings\":null}\n");
        } else {
            Fixture fixture(measure ? SLOTS : PARITY_SLOTS);
            publish(run(fixture, dev, measure));
        }
        ck(cudaDeviceReset(), "release sole CUDA context");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dense MMA probe: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
