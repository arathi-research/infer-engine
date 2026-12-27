// Standalone synthetic SM86 fixture. Run only inside the owner's bounded device probe.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

extern char** environ;
extern "C" void native_expert_fused_ptx_set(int alternate);
extern "C" void native_expert_fused_ptx_witness(const void* w, const void* x, int* out, int n, void* stream);
extern "C" void native_expert_fused_ptx_compare(const void* a, const void* b, size_t bytes,
                                                const void* c, const void* d, size_t out_bytes,
                                                int* different, void* stream);

namespace k = strata::kernels;
namespace {
constexpr int H = 2048, FF = 512, GU = 23, D = 12, TOKENS = 8;
constexpr size_t GU_BLOCK = 136, D_BLOCK = 144, GU_ROW = H / 256 * GU_BLOCK, D_ROW = FF / 256 * D_BLOCK;
constexpr size_t GU_BYTES = FF * GU_ROW, BLOB = 2 * GU_BYTES + H * D_ROW;
constexpr size_t PAD = 256, QB = 36, HQ_ROW = FF / 32 * QB, XQ_ROW = H / 32 * QB;
constexpr size_t O_ROW = H * sizeof(float), FLOAT_FIELDS = 3 * FF * sizeof(float);
constexpr int SLOTS = 96, SEED = 173, TRIPLETS = 12, WARMUPS = 32, LAUNCHES = 128, CAP_MAX = 48;
constexpr uint8_t A_POISON = 0xff, B_POISON = 0xfe, INPUT_GUARD = 0xa5;
constexpr std::array<std::string_view, 3> KERNELS{
    "native_gu_fused_kernelILi23EE", "native_gu_fused_kernelILin23EE", "native_down_lds_kernelILi12EE"};

[[noreturn]] void fail(const char* label) {
    std::fprintf(stderr, "fused-ptx: %s\n", label);
    std::exit(3);
}
void need(bool test, const char* label) { if (!test) fail(label); }
void ck(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "fused-ptx: %s: %s\n", label, cudaGetErrorString(status));
        std::exit(3);
    }
}
void checkpoint(char phase) {
    need(std::putchar(phase) == phase && std::fflush(stdout) == 0 && std::getchar() == phase,
         "missing owner grant");
}
void emit(std::string_view json) {
    need(!json.empty() && json.size() < (1u << 20) && json.find('\n') == json.npos, "invalid JSON frame");
    ck(cudaDeviceSynchronize(), "final context barrier");
    need(std::fwrite(json.data(), 1, json.size(), stdout) == json.size() && std::putchar('\n') == '\n',
         "write evidence");
    checkpoint('D');
}
void parity(bool test, const char* label) {
    if (!test) {
        // Rejections publish no times and still hand the healthy context back in protocol order.
        std::string json = "{\"parity\":false,\"reason\":\"";
        for (const char c : std::string_view(label)) {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) json += c;
            else if (c >= 'A' && c <= 'Z') json += static_cast<char>(c - 'A' + 'a');
            else json += '-';
        }
        emit(json + "\"}");
        std::exit(0);
    }
}

bool env_eq(const char* name, std::string_view value) {
    const char* env = std::getenv(name);
    return env && env == value;
}

using Counts = std::vector<int>;
using Mix = std::array<Counts, LAUNCHES>;
Mix read_mix(const char* path) {
    std::ifstream in(path, std::ios::binary);
    auto line = [&] (char (&buf)[128]) {
        need(static_cast<bool>(in.getline(buf, sizeof(buf))) && !in.eof() &&
             std::strlen(buf) + 1 == static_cast<size_t>(in.gcount()), "invalid MIX1 line or missing LF");
        return std::string_view(buf);
    };
    auto field = [](std::string_view& text, int limit) {
        const auto sep = text.find(' ');
        const auto s = text.substr(0, sep);
        need(!s.empty() && s.front() >= '1' && s.front() <= '9', "invalid MIX1 field");
        int n = 0;
        const auto parsed = std::from_chars(s.data(), s.data() + s.size(), n);
        need(parsed.ec == std::errc{} && parsed.ptr == s.data() + s.size() && n <= limit, "invalid MIX1 number");
        if (sep == text.npos) text = {};
        else {
            text.remove_prefix(sep + 1);
            need(!text.empty(), "trailing MIX1 separator");
        }
        return n;
    };
    char buf[128];
    need(line(buf) == "MIX1 128", "unexpected MIX1 version or row count");
    Mix rows;
    for (auto& row : rows) {
        auto text = line(buf);
        int groups = field(text, CAP_MAX);
        row.reserve(groups);
        while (groups--) row.push_back(field(text, 6));
        need(text.empty() && std::accumulate(row.begin(), row.end(), 0) <= CAP_MAX, "unexpected MIX1 entry count");
    }
    need(in.peek() == std::char_traits<char>::eof() && in.eof() && !in.bad(), "trailing MIX1 data");
    return rows;
}

struct Buffer {
    uint8_t* p{};
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) { ck(cudaMalloc(&p, size), "allocate fixture"); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { ck(cudaFree(p), "free fixture"); }
    template<class T> T* at(size_t offset = 0) const { return reinterpret_cast<T*>(p + offset); }
    void upload(const void* src) { ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), "upload fixture"); }
    void download(void* dst, size_t n, size_t offset = 0) const {
        ck(cudaMemcpy(dst, p + offset, n, cudaMemcpyDeviceToHost), "download fixture");
    }
    std::vector<uint8_t> read() const {
        std::vector<uint8_t> bytes_out(bytes);
        download(bytes_out.data(), bytes);
        return bytes_out;
    }
    void fill(uint8_t value, cudaStream_t s) const { ck(cudaMemsetAsync(p, value, bytes, s), "fill fixture"); }
};

struct Stream {
    cudaStream_t s{};
    cudaEvent_t begin{}, end{};
    Stream() {
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create stream");
        ck(cudaEventCreate(&begin), "create start event");
        ck(cudaEventCreate(&end), "create stop event");
    }
    ~Stream() {
        ck(cudaEventDestroy(begin), "destroy start event");
        ck(cudaEventDestroy(end), "destroy stop event");
        ck(cudaStreamDestroy(s), "destroy stream");
    }
    void sync() const { ck(cudaStreamSynchronize(s), "stream barrier"); }
};

void put16(uint8_t* p, uint16_t bits) {
    p[0] = static_cast<uint8_t>(bits);
    p[1] = static_cast<uint8_t>(bits >> 8);
}
uint16_t get16(const uint8_t* p) { return p[0] | static_cast<uint16_t>(p[1]) << 8; }
int byte_signed(uint8_t b) { return b < 128 ? b : static_cast<int>(b) - 256; }

constexpr size_t WEIGHT_STRIDE = PAD + BLOB + PAD;
std::vector<uint8_t> seed_weights() {
    std::vector<uint8_t> host(SLOTS * WEIGHT_STRIDE, INPUT_GUARD);
    for (int slot = 0; slot < SLOTS; ++slot) {
        auto* blob = host.data() + slot * WEIGHT_STRIDE + PAD;
        std::mt19937 rng(SEED + slot);
        for (size_t i = 0; i < BLOB; ++i) blob[i] = static_cast<uint8_t>(rng());
        auto scale = [&](size_t i) {
            const int q = 1 + static_cast<int>(rng() % 15);
            put16(blob + i, k::f16_from_f32(static_cast<float>(rng() & 1 ? q : -q) / 4096));
        };
        for (size_t i = 0; i < 2 * GU_BYTES; i += GU_BLOCK) scale(i);
        for (size_t i = 2 * GU_BYTES; i < BLOB; i += D_BLOCK) { scale(i); scale(i + 2); }
        put16(blob, 0x0000);
        put16(blob + GU_BYTES, 0x8000);
    }
    return host;
}

struct Inputs {
    const std::vector<uint8_t>& host_weights;
    Buffer weights{SLOTS * WEIGHT_STRIDE}, xq{PAD + TOKENS * XQ_ROW + PAD};
    std::vector<uint8_t> original_xq;
    const k::NativeExpertLayout layout = k::native_expert_layout(GU, D, H, FF);
    Inputs(const std::vector<uint8_t>& host, const Stream& stream) : host_weights(host) {
        parity(layout.gu_type == GU && layout.d_type == D && layout.n_embd == H && layout.n_ff == FF &&
               layout.gu_row == GU_ROW && layout.d_row == D_ROW && layout.up_off == GU_BYTES &&
               layout.down_off == 2 * GU_BYTES && layout.bytes == BLOB && !layout.tail_off &&
               !layout.had_block && !layout.gu_nib && !layout.d_signs, "unexpected raw layout");
        weights.upload(host.data());
        std::mt19937 rng(SEED);
        std::array<float, TOKENS * H> act;
        for (float& x : act) x = static_cast<float>(static_cast<int>(rng() % 513) - 256) / 256;
        std::fill_n(act.begin(), 32, 0.0f);
        for (int j = 0; j < 32; ++j) act[32 + j] = j % 2 ? -1.0f : 1.0f;
        Buffer src(sizeof(act));
        src.upload(act.data());
        xq.fill(INPUT_GUARD, stream.s);
        k::quantize_q8_1_rows(src.at<float>(), TOKENS, H, xq.p + PAD, stream.s);
        stream.sync();
        original_xq = xq.read();
        const auto guard = [](uint8_t b) { return b == INPUT_GUARD; };
        parity(std::all_of(original_xq.begin(), original_xq.begin() + PAD, guard) &&
               std::all_of(original_xq.end() - PAD, original_xq.end(), guard), "activation quantizer wrote guards");
    }
    unsigned long long address(int slot) const {
        return reinterpret_cast<unsigned long long>(weights.p + slot * WEIGHT_STRIDE + PAD);
    }
    void verify() const {
        parity(xq.read() == original_xq, "activation input changed");
        std::vector<uint8_t> blob(WEIGHT_STRIDE);
        for (int slot = 0; slot < SLOTS; ++slot) {
            const size_t offset = slot * WEIGHT_STRIDE;
            weights.download(blob.data(), blob.size(), offset);
            parity(std::memcmp(blob.data(), host_weights.data() + offset, blob.size()) == 0,
                   "expert input or blob guard changed");
        }
    }
};

int integer_witness(const Stream& stream) {
    constexpr int CASES = 64 * 8;
    constexpr std::array<int, 16> table{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    constexpr std::array<float, 8> dw{0.25f, 0.25f, -0.5f, 0.5f, -0.0f, 0.0f, 0.25f, -0.25f};
    constexpr std::array<float, 8> dx{0.125f, -0.125f, 0.5f, 0.125f, 0.5f, -0.5f, -0.0f, 0.0f};
    std::vector<uint8_t> w(CASES * GU_BLOCK), x(CASES * 8 * QB);
    std::array<int, 3 * CASES> expected{}, got{};
    std::mt19937 rng(SEED);
    for (int i = 0; i < CASES; ++i) {
        const int scale = i / 8, pattern = i % 8, sub = i & 7;
        auto* wi = w.data() + i * GU_BLOCK;
        auto* xi = x.data() + (8 * i + sub) * QB;
        // Raw IQ4_XS: d | scales_h | scales_l[4] | qs[128]. Raw Q8_1: ds | qs[32].
        put16(wi, k::f16_from_f32(dw[pattern]));
        put16(wi + 2, static_cast<uint16_t>((scale >> 4) << (2 * sub)));
        wi[4 + sub / 2] = static_cast<uint8_t>((scale & 15) << (4 * (sub & 1)));
        put16(xi, k::f16_from_f32(dx[pattern]));
        for (int j = 0; j < 16; ++j) {
            const int lo = pattern < 4 ? 0 : rng() & 15;
            const int hi = pattern < 3 ? 0 : pattern == 3 ? 15 : rng() & 15;
            wi[8 + 16 * sub + j] = static_cast<uint8_t>(lo | hi << 4);
        }
        for (int j = 0; j < 32; ++j) {
            xi[4 + j] = pattern == 0 ? 128 : pattern == 1 ? 127 : pattern == 2 ? (j < 16 ? 127 : 129)
                                                                                : static_cast<uint8_t>(rng());
            const uint8_t packed = wi[8 + 16 * sub + (j % 16)];
            expected[3 * i] += table[j < 16 ? packed & 15 : packed >> 4] * byte_signed(xi[4 + j]);
        }
        expected[3 * i + 1] = expected[3 * i] * (scale - 32);
        expected[3 * i + 2] = std::bit_cast<int>((dw[pattern] * dx[pattern]) * expected[3 * i + 1]);
    }
    Buffer wdev(w.size()), xdev(x.size()), result(sizeof(got));
    wdev.upload(w.data());
    xdev.upload(x.data());
    result.fill(INPUT_GUARD, stream.s);
    native_expert_fused_ptx_witness(wdev.p, xdev.p, result.at<int>(), CASES, stream.s);
    ck(cudaPeekAtLastError(), "launch integer witness");
    stream.sync();
    result.download(got.data(), sizeof(got));
    parity(got == expected, "signed dot subscale or signed zero mismatch");
    parity(wdev.read() == w && xdev.read() == x, "integer witness inputs changed");
    return CASES;
}

struct Descriptor {
    unsigned long long ptr[CAP_MAX]{};
    int32_t start[CAP_MAX + 1]{}, tok[CAP_MAX]{}, dst[CAP_MAX]{}, groups{};
};
static_assert(sizeof(Descriptor) == CAP_MAX * sizeof(unsigned long long) + (3 * CAP_MAX + 2) * sizeof(int32_t));

struct Row {
    int entries{}, cap{};
    size_t scratch{}, out{};
    uint64_t active{};
    size_t scratch_size() const { return 2 * PAD + cap * FLOAT_FIELDS + ((cap * HQ_ROW + PAD - 1) & ~(PAD - 1)); }
    size_t out_size() const { return 2 * PAD + cap * O_ROW; }
};

struct Staged {
    std::vector<Descriptor> desc;
    std::vector<Row> rows;
    size_t scratch_bytes{}, out_bytes{}, covered{};
};

Staged stage(const Counts* counts, size_t n, const Inputs& in, bool sparse) {
    Staged batch;
    batch.desc.resize(n);
    batch.rows.resize(n);
    int ordinal = 0;
    std::array<bool, SLOTS> seen{};
    for (size_t i = 0; i < n; ++i) {
        const auto& groups = counts[i];
        auto& d = batch.desc[i];
        auto& r = batch.rows[i];
        d.groups = static_cast<int>(groups.size());
        r.entries = std::accumulate(groups.begin(), groups.end(), 0);
        const int destinations = sparse ? r.entries + r.entries / 4 + 1 : r.entries;
        r.cap = std::max(8, (std::max(d.groups, destinations) + 7) & ~7);
        need(r.cap <= CAP_MAX, "unsupported physical cap");
        r.scratch = batch.scratch_bytes;
        r.out = batch.out_bytes;
        batch.scratch_bytes += r.scratch_size();
        batch.out_bytes += r.out_size();
        for (int g = 0; g < d.groups; ++g) {
            d.start[g + 1] = d.start[g] + groups[g];
            if (!groups[g]) continue;
            const int slot = ordinal++ % SLOTS;
            d.ptr[g] = in.address(slot);
            seen[slot] = true;
        }
        std::fill(d.start + d.groups + 1, d.start + CAP_MAX + 1, r.entries);
        std::fill_n(d.tok, CAP_MAX, -1);
        std::fill_n(d.dst, CAP_MAX, -1);
        for (int j = 0; j < r.entries; ++j) {
            const int scatter = (r.entries - 1 - j + r.entries / 2) % r.entries;
            const int dst = sparse ? 1 + scatter + scatter / 4 : scatter;
            d.dst[j] = dst;
            d.tok[j] = static_cast<int>((i + j / 2) % TOKENS);
            r.active |= uint64_t{1} << dst;
        }
    }
    batch.covered = static_cast<size_t>(std::count(seen.begin(), seen.end(), true));
    return batch;
}

struct Image {
    Buffer scratch, out;
    explicit Image(const Staged& data) : scratch(data.scratch_bytes), out(data.out_bytes) {}
    void reset(uint8_t p, const Stream& stream) const { scratch.fill(p, stream.s); out.fill(p, stream.s); }
};

struct Batch {
    const Inputs& in;
    const Stream& stream;
    const Staged data;
    Buffer device_desc;
    Image stock, candidate;
    Buffer changed{sizeof(int)};
    std::vector<uint8_t> desc_image;

    Batch(const Counts* counts, size_t n, const Inputs& inputs, const Stream& s, bool sparse = false)
        : in(inputs), stream(s), data(stage(counts, n, in, sparse)),
          device_desc(2 * PAD + n * sizeof(Descriptor)), stock(data), candidate(data),
          desc_image(device_desc.bytes, INPUT_GUARD) {
        std::memcpy(desc_image.data() + PAD, data.desc.data(), n * sizeof(Descriptor));
        device_desc.upload(desc_image.data());
        for (const auto& r : data.rows) {
            parity(k::native_expert_scratch_bytes(r.cap, FF) + 2 * PAD == r.scratch_size(), "unexpected scratch size");
        }
    }
    void call(size_t i, const Image& image, int grid = 0, int group_cap = 0) const {
        const auto* d = device_desc.at<Descriptor>(PAD) + i;
        const auto& r = data.rows[i];
        k::native_expert_grouped(in.layout, d->ptr, d->start, &d->groups, d->dst, d->tok,
                                 group_cap ? group_cap : r.cap, r.cap, in.xq.p + PAD, image.scratch.p + r.scratch + PAD,
                                 image.out.at<float>(r.out + PAD), stream.s, grid);
    }
    void all(const Image& image) const { for (size_t i = 0; i < data.rows.size(); ++i) call(i, image); }
    void verify_descriptors() const {
        parity(device_desc.read() == desc_image, "descriptor or descriptor guard changed");
    }
};

using Symbols = std::array<std::string, 3>;
void capture(const Batch& batch, size_t i, bool alternate, int phase, Symbols& symbols, int grid = 0, int group_cap = 0) {
    const auto& stream = batch.stream;
    stream.sync();
    cudaGraph_t graph{};
    ck(cudaStreamBeginCapture(stream.s, cudaStreamCaptureModeThreadLocal), "begin dispatch capture");
    batch.call(i, batch.candidate, grid, group_cap);
    ck(cudaStreamEndCapture(stream.s, &graph), "end dispatch capture");
    size_t n = 0;
    ck(cudaGraphGetNodes(graph, nullptr, &n), "count graph nodes");
    parity(n == (phase == 1 ? 1u : 2u), "unexpected verifier launch count");
    std::array<cudaGraphNode_t, 2> nodes{};
    ck(cudaGraphGetNodes(graph, nodes.data(), &n), "read graph nodes");
    cudaGraphNode_t gu = nullptr, down = nullptr;
    for (size_t j = 0; j < n; ++j) {
        cudaGraphNodeType type;
        ck(cudaGraphNodeGetType(nodes[j], &type), "read graph node type");
        parity(type == cudaGraphNodeTypeKernel, "unexpected non-kernel node");
        cudaKernelNodeParams p{};
        ck(cudaGraphKernelNodeGetParams(nodes[j], &p), "read graph kernel geometry");
        const char* name = nullptr;
        ck(cudaFuncGetName(&name, p.func), "read graph kernel name");
        const std::string_view symbol(name ? name : "");
        parity(symbol.starts_with("_Z") && symbol.size() <= 256 &&
               symbol.find_first_not_of("_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") == symbol.npos,
               "invalid CUDA kernel name");
        const size_t arm = alternate ? 1 : 0;
        const bool is_down = symbol.find(KERNELS[2]) != symbol.npos;
        const size_t slot = is_down ? 2 : arm;
        parity(symbol.find(KERNELS[slot]) != symbol.npos, "unexpected CUDA kernel dispatch");
        auto& observed = symbols[slot];
        if (observed.empty()) observed = symbol;
        parity(observed == symbol, "inconsistent CUDA kernel dispatch");
        const auto cap = static_cast<unsigned>(group_cap ? group_cap : batch.data.rows[i].cap);
        parity(p.gridDim.x == (is_down ? 32u : 16u) && p.gridDim.y == cap &&
               p.gridDim.z == 1 && p.blockDim.x == 256 && p.blockDim.y == 1 && p.blockDim.z == 1 &&
               p.sharedMemBytes == (is_down ? 2304u : 9216u), "unexpected verifier grid block or shared memory");
        auto& position = is_down ? down : gu;
        parity(!position, "duplicate verifier kernel");
        position = nodes[j];
    }
    parity(gu && ((phase == 0) == (down != nullptr)), "missing fused or down kernel");
    size_t deps = 0;
    ck(cudaGraphNodeGetDependencies(gu, nullptr, &deps), "count fused dependencies");
    parity(deps == 0, "unexpected fused predecessor");
    if (down) {
        ck(cudaGraphNodeGetDependencies(down, nullptr, &deps), "count down dependencies");
        parity(deps == 1, "missing unique fused to down dependency");
        cudaGraphNode_t predecessor{};
        ck(cudaGraphNodeGetDependencies(down, &predecessor, &deps), "read down predecessor");
        parity(deps == 1 && predecessor == gu, "incorrect fused to down dependency");
    }
    ck(cudaGraphDestroy(graph), "destroy launch graph");
}

bool untouched(const uint8_t* p, size_t n, uint8_t poison) {
    return std::all_of(p, p + n, [=](uint8_t b) { return b == poison; });
}
void verify_images(const Batch& batch, int phase, uint8_t stock_poison, uint8_t candidate_poison) {
    const auto a_s = batch.stock.scratch.read(), b_s = batch.candidate.scratch.read();
    const auto a_o = batch.stock.out.read(), b_o = batch.candidate.out.read();
    for (const auto& row : batch.data.rows) {
        const size_t hq_off = PAD + row.cap * FLOAT_FIELDS, live = row.entries * HQ_ROW;
        const auto* a = a_s.data() + row.scratch;
        const auto* b = b_s.data() + row.scratch;
        const size_t tail = row.scratch_size() - hq_off - live;
        parity(untouched(a, hq_off, stock_poison) && untouched(b, hq_off, candidate_poison) &&
               untouched(a + hq_off + live, tail, stock_poison) && untouched(b + hq_off + live, tail, candidate_poison),
               "float scratch hidden padding or scratch guards changed");
        parity(std::memcmp(a + hq_off, b + hq_off, live) == 0, "hidden Q8_1 byte mismatch");
        for (int e = 0; e < row.entries; ++e) {
            bool nonzero = false;
            for (size_t i = 0; i < HQ_ROW; i += QB) {
                const auto* q = a + hq_off + e * HQ_ROW + i;
                const auto d = get16(q), s = get16(q + 2);
                parity((d & 0x7c00) != 0x7c00 && (s & 0x7c00) != 0x7c00, "nonfinite hidden Q8_1 scale or sum");
                nonzero |= (d & 0x7fff) != 0;
            }
            parity(nonzero, "empty live hidden row");
        }
        const auto* ao = a_o.data() + row.out;
        const auto* bo = b_o.data() + row.out;
        parity(untouched(ao, PAD, stock_poison) && untouched(bo, PAD, candidate_poison) &&
               untouched(ao + PAD + row.cap * O_ROW, PAD, stock_poison) &&
               untouched(bo + PAD + row.cap * O_ROW, PAD, candidate_poison), "output guard changed");
        for (int e = 0; e < row.cap; ++e) {
            const auto* x = ao + PAD + e * O_ROW;
            const auto* y = bo + PAD + e * O_ROW;
            if (phase == 1 || !(row.active & (uint64_t{1} << e))) {
                parity(untouched(x, O_ROW, stock_poison) && untouched(y, O_ROW, candidate_poison),
                       "inactive output changed");
            } else {
                parity(std::memcmp(x, y, O_ROW) == 0, "scattered output byte mismatch");
                bool nonzero = false;
                for (int j = 0; j < H; ++j) {
                    float f;
                    std::memcpy(&f, x + j * sizeof(f), sizeof(f));
                    parity(std::isfinite(f), "nonfinite active output");
                    nonzero |= f != 0;
                }
                parity(nonzero, "empty live output row");
            }
        }
    }
}

void execute_batch(const Batch& batch, int phase, uint8_t stock_poison, uint8_t candidate_poison) {
    for (bool alternate : {false, true}) {
        native_expert_fused_ptx_set(alternate);
        const auto& image = alternate ? batch.candidate : batch.stock;
        image.reset(alternate ? candidate_poison : stock_poison, batch.stream);
        batch.all(image);
        batch.stream.sync();
    }
    verify_images(batch, phase, stock_poison, candidate_poison);
    batch.verify_descriptors();
}

void verify_batch(const Batch& batch, int phase, Symbols& symbols, bool fallback = false) {
    k::native_expert_set_mode(-1, phase); // Read the sealed mode-8 environment; only the phase is forced.
    for (bool alternate : {false, true}) {
        native_expert_fused_ptx_set(alternate);
        std::array<bool, CAP_MAX / 8 + 1> seen{};
        for (size_t i = 0; i < batch.data.rows.size(); ++i) {
            const int cap = batch.data.rows[i].cap;
            if (!seen[cap / 8]) capture(batch, i, alternate, phase, symbols);
            seen[cap / 8] = true;
        }
        if (alternate && fallback) {
            // These still take stock mode 8, but are outside the private selector's remit.
            const int cap = batch.data.rows.front().cap;
            capture(batch, 0, false, phase, symbols, cap);
            capture(batch, 0, false, phase, symbols, 0, cap - 1);
        }
    }
    execute_batch(batch, phase, A_POISON, B_POISON);
}

using Times = std::array<std::array<float, 3>, TRIPLETS>;
float measure(const Batch& batch, bool alternate) {
    const auto& stream = batch.stream;
    native_expert_fused_ptx_set(alternate);
    for (int i = 0; i < WARMUPS; ++i) batch.call(i, batch.candidate);
    // Use separate warmup and measurement writes: no warmup may satisfy a timed output check.
    batch.candidate.reset(A_POISON, stream);
    ck(cudaEventRecord(stream.begin, stream.s), "record start event");
    batch.all(batch.candidate);
    ck(cudaEventRecord(stream.end, stream.s), "record stop event");
    batch.changed.fill(0, stream.s);
    native_expert_fused_ptx_compare(batch.stock.scratch.p, batch.candidate.scratch.p, batch.stock.scratch.bytes,
                                    batch.stock.out.p, batch.candidate.out.p, batch.stock.out.bytes,
                                    batch.changed.at<int>(), stream.s);
    ck(cudaPeekAtLastError(), "launch timed byte check");
    stream.sync();
    int diff = 0;
    batch.changed.download(&diff, sizeof(diff));
    parity(!diff, "timed hidden output or guards differ");
    float elapsed = 0;
    ck(cudaEventElapsedTime(&elapsed, stream.begin, stream.end), "read CUDA interval");
    parity(std::isfinite(elapsed) && elapsed > 0, "invalid CUDA event interval");
    return elapsed;
}

struct Shape {
    Times samples{};
    size_t covered{}, groups{}, entries{};
    std::array<int, CAP_MAX / 8> caps{};
};
Shape verify_shape(const Batch& batch, Symbols& symbols, int l2) {
    Shape out;
    out.covered = batch.data.covered;
    parity(out.covered == SLOTS && out.covered * 2 * GU_BYTES > static_cast<size_t>(l2),
           "sample gate up footprint does not exceed L2");
    for (size_t i = 0; i < batch.data.rows.size(); ++i) {
        const auto& row = batch.data.rows[i];
        ++out.caps[row.cap / 8 - 1];
        out.entries += row.entries;
        out.groups += batch.data.desc[i].groups;
    }
    verify_batch(batch, 0, symbols);
    return out;
}

void evidence(const std::array<Shape, 9>& shapes, const Symbols& symbols, int witness, int l2, bool timing) {
    std::ostringstream json;
    json << std::setprecision(std::numeric_limits<float>::max_digits10)
         << "{\"schema\":1,\"sm\":86,\"seed\":" << SEED << ",\"geometry\":[23,12,2048,512],"
         << "\"parity\":true,\"checks\":{\"integer_cases\":" << witness
         << ",\"phase1\":true,\"phase0\":true,\"hidden_bytes_per_entry\":" << HQ_ROW
         << ",\"scattered_output\":true,\"untouched_float_scratch\":true,\"guards\":true,"
         << "\"immutable_inputs\":true,\"different_poisons\":true,\"fused_to_down\":true,"
         << "\"grid_override_fallback\":true,\"unequal_caps_fallback\":true},"
         << "\"symbols\":{\"stock\":\"" << symbols[0] << "\",\"alternate\":\"" << symbols[1] << "\",\"down\":\""
         << symbols[2] << "\"},\"launch_geometry\":{\"grid_x\":[16,32],\"block_x\":256,\"shared_bytes\":[9216,2304]},"
         << "\"warmups\":" << WARMUPS << ",\"launches\":" << LAUNCHES << ",\"triplets\":" << TRIPLETS
         << ",\"l2_bytes\":" << l2 << ",\"cap_basis\":\"inferred\",\"shapes\":{";
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto& s = shapes[i];
        json << (i ? ",\"t" + std::to_string(i) : "\"mix") << "\":{\"unique_slots\":" << s.covered
             << ",\"gate_up_weight_bytes\":" << s.covered * 2 * GU_BYTES << ",\"groups\":" << s.groups
             << ",\"entries\":" << s.entries << ",\"cap_counts_8_to_48\":[";
        for (size_t j = 0; j < s.caps.size(); ++j) json << (j ? "," : "") << s.caps[j];
        json << "]}";
    }
    json << "},\"timings\":{";
    if (timing) {
        for (size_t i = 0; i < shapes.size(); ++i) {
            json << (i ? ",\"t" + std::to_string(i) : "\"mix") << "\":[";
            const auto& samples = shapes[i].samples;
            for (size_t j = 0; j < samples.size(); ++j) {
                const auto& s = samples[j];
                json << (j ? "," : "") << '[' << j << ',' << s[0] << ',' << s[1] << ',' << s[2] << ']';
            }
            json << ']';
        }
    }
    json << "}}";
    emit(json.str());
}
} // namespace

int main(int argc, char** argv) {
    need(argc == 3, "usage: deep256_fused_ptx --parity|--both MIX1");
    const std::string_view mode(argv[1]);
    need(mode == "--parity" || mode == "--both", "unknown probe mode");
    for (char** e = environ; *e; ++e) {
        const std::string_view var(*e);
        need(!var.starts_with("STRATA_") || var == "STRATA_EXP_MODE=8", "unexpected Strata override");
    }
    need(env_eq("STRATA_EXP_MODE", "8") && env_eq("CUDA_VISIBLE_DEVICES", "0") &&
         env_eq("CUDA_DEVICE_ORDER", "PCI_BUS_ID") && env_eq("CUDA_DISABLE_PTX_JIT", "1"), "unbound probe environment");
    const auto mix = read_mix(argv[2]);
    const auto weights = seed_weights();
    checkpoint('R');
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "visible device count");
    need(devices == 1, "one bounded device required");
    ck(cudaSetDevice(0), "select device");
    ck(cudaFree(nullptr), "establish context");
    checkpoint('G');
    cudaDeviceProp dev{};
    ck(cudaGetDeviceProperties(&dev, 0), "device properties");
    parity(dev.major == 8 && dev.minor == 6 && dev.l2CacheSize > 0 && k::native_expert_supported(GU, D, H, FF),
           "supported SM86 geometry and L2 required");
    const Stream stream;
    const Inputs in(weights, stream);
    const int witness = integer_witness(stream);
    Symbols symbols;
    {
        const std::array<Counts, 3> counts{{{0, 1, 2, 3, 4, 0, 5, 6, 7, 8}, {0, 0}, {}}};
        const Batch edges(counts.data(), counts.size(), in, stream, true);
        verify_batch(edges, 1, symbols, true);
        execute_batch(edges, 1, B_POISON, A_POISON);
        verify_batch(edges, 0, symbols);
        execute_batch(edges, 0, B_POISON, A_POISON);
    }
    const bool timing = mode == "--both";
    std::array<Shape, 9> shapes;
    std::array<std::unique_ptr<Batch>, 9> batches;
    for (size_t t = 0; t < shapes.size(); ++t) {
        Mix secondary;
        if (t) for (auto& row : secondary) row.assign(3, static_cast<int>(t));
        const auto& rows = t ? secondary : mix;
        auto batch = std::make_unique<Batch>(rows.data(), rows.size(), in, stream);
        shapes[t] = verify_shape(*batch, symbols, dev.l2CacheSize);
        if (timing) batches[t] = std::move(batch);
    }
    in.verify();
    if (timing) {
        for (size_t t = 0; t < shapes.size(); ++t) {
            const auto& batch = *batches[t];
            for (auto& triple : shapes[t].samples) {
                triple = {measure(batch, false), measure(batch, true), measure(batch, false)};
            }
            batch.verify_descriptors();
        }
        in.verify();
    }
    native_expert_fused_ptx_set(0);
    evidence(shapes, symbols, witness, dev.l2CacheSize, timing);
}
