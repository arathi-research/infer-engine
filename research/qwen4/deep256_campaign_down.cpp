// Standalone SM86 Q4_K down projection probe. Run only inside the owner's bounded device window.
// Seeded synthetic expert blobs and activations; this is not a trace replay or whole-expert timing.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <vector>

extern char** environ;
namespace k = strata::kernels;

namespace {
constexpr int H = 2048, FF = 512, GU = 23, D = 12, TOKENS = 8;
constexpr size_t GU_BLOCK = 136, D_BLOCK = 144, GU_BYTES = FF * (H / 256) * GU_BLOCK;
constexpr size_t D_BYTES = H * (FF / 256) * D_BLOCK, BLOB = 2 * GU_BYTES + D_BYTES;
constexpr size_t PAD = 256, Q8_BYTES = (FF / 32) * 36;
constexpr int SEED = 173, TRIPLETS = 12, WARMUPS = 32, LAUNCHES = 128;
constexpr uint8_t SENTINEL = 0xff;

[[noreturn]] void fail(const char* label) {
    std::fprintf(stderr, "cuda-down: %s\n", label);
    std::exit(3);
}
void parity(bool test, const char* label) {
    if (!test) {
        std::fprintf(stderr, "cuda-down: parity: %s\n", label);
        std::exit(2);
    }
}
void need(bool test, const char* label) { if (!test) fail(label); }
void ck(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cuda-down: runtime: %s: %s\n", label, cudaGetErrorString(status));
        std::exit(3);
    }
}

bool poison(const uint8_t* p, size_t n) {
    return std::all_of(p, p + n, [](uint8_t b) { return b == SENTINEL; });
}
void finite_floats(const uint8_t* p, size_t n, bool signal = false) {
    bool nonzero = false;
    for (size_t i = 0; i < n; i += sizeof(float)) {
        float x;
        std::memcpy(&x, p + i, sizeof(x));
        need(std::isfinite(x), "non-finite or unwritten active float");
        nonzero |= x != 0;
    }
    need(!signal || nonzero, "active down row is all zero");
}

struct Buffer {
    uint8_t* p{};
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) { ck(cudaMalloc(&p, bytes), "allocate fixture"); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { ck(cudaFree(p), "free fixture"); }
    template<class T> T* as() const { return reinterpret_cast<T*>(p); }
    template<class T> void upload(const T* src, size_t n, size_t offset = 0) {
        ck(cudaMemcpy(p + offset, src, n * sizeof(T), cudaMemcpyHostToDevice), "upload fixture");
    }
    void reset(cudaStream_t s) { ck(cudaMemsetAsync(p, SENTINEL, bytes, s), "reset sentinel"); }
    void read_into(std::vector<uint8_t>& h) const {
        ck(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost), "read fixture");
    }
    std::vector<uint8_t> read() const {
        std::vector<uint8_t> h(bytes);
        read_into(h);
        return h;
    }
};

// Keep random codes but replace every scale with a small, finite signed FP16 value.
void seed_weights(std::vector<uint8_t>& weight, std::mt19937& rng) {
    for (auto& b : weight) b = static_cast<uint8_t>(rng());
    auto scale = [&](size_t i) {
        const int q = 1 + static_cast<int>(rng() % 15);
        const uint16_t bits = k::f16_from_f32(static_cast<float>(rng() & 1 ? q : -q) / 4096);
        weight[i] = static_cast<uint8_t>(bits);
        weight[i + 1] = static_cast<uint8_t>(bits >> 8);
    };
    for (size_t i = 0; i < 2 * GU_BYTES; i += GU_BLOCK) scale(i);
    for (size_t i = 2 * GU_BYTES; i < BLOB; i += D_BLOCK) {
        scale(i);       // Q4_K d
        scale(i + 2);   // Q4_K dmin
    }
}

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

struct Fixture {
    const k::NativeExpertLayout layout = k::native_expert_layout(GU, D, H, FF);
    const int groups, entries, cap_g, cap_e;
    const size_t field_bytes, hq_off;
    const Stream& stream;
    Buffer weights, ptrs, starts, ng, dst, tok, xq, scratch, out;
    std::vector<bool> active;

    Fixture(const std::vector<int>& counts, int n, const Stream& stream_)
        : groups(static_cast<int>(counts.size())), entries(n), cap_g(groups + 2),
          cap_e(entries + entries / 4 + 4), field_bytes(cap_e * FF * sizeof(float)),
          hq_off(3 * field_bytes), stream(stream_), weights(groups * BLOB),
          ptrs(cap_g * sizeof(unsigned long long)), starts((cap_g + 1) * sizeof(int32_t)), ng(sizeof(int32_t)),
          dst(cap_e * sizeof(int32_t)), tok(cap_e * sizeof(int32_t)), xq(TOKENS * (H / 32) * 36),
          scratch(PAD + k::native_expert_scratch_bytes(cap_e, FF) + PAD),
          out(PAD + cap_e * H * sizeof(float) + PAD), active(cap_e) {
        need(layout.gu_type == GU && layout.d_type == D && layout.n_embd == H && layout.n_ff == FF &&
             layout.gu_row == 1088 && layout.d_row == 288 && layout.up_off == GU_BYTES &&
             layout.down_off == 2 * GU_BYTES && layout.bytes == BLOB && !layout.tail_off &&
             !layout.had_block && !layout.gu_nib && !layout.d_signs, "unexpected native layout");
        const size_t q_aligned = (cap_e * Q8_BYTES + PAD - 1) & ~(PAD - 1);
        need(field_bytes % PAD == 0 && scratch.bytes == PAD + hq_off + q_aligned + PAD, "scratch geometry");
        std::mt19937 rng(SEED);
        std::vector<uint8_t> blob(BLOB);
        std::vector<unsigned long long> addresses(cap_g);
        std::vector<int32_t> offsets(cap_g + 1), tokens(cap_e, -1), dest(cap_e, -1);
        for (int g = 0; g < groups; ++g) {
            offsets[g + 1] = offsets[g] + counts[g];
            // Deliberately leave null pointers and zero-length ranges for padded groups.
            if (!counts[g]) continue;
            const size_t off = g * BLOB;
            seed_weights(blob, rng);
            weights.upload(blob.data(), blob.size(), off);
            addresses[g] = reinterpret_cast<unsigned long long>(weights.p + off);
        }
        need(offsets[groups] == entries, "fixture entry count");
        std::fill(offsets.begin() + groups + 1, offsets.end(), entries);
        for (int i = 0; i < entries; ++i) {
            dest[i] = 1 + i + i / 4;
            active[dest[i]] = true;
            tokens[i] = rng() % TOKENS;
        }
        for (int i = entries - 1; i > 0; --i) std::swap(dest[i], dest[rng() % (i + 1)]);
        const int32_t n_groups = groups;
        ptrs.upload(addresses.data(), addresses.size());
        starts.upload(offsets.data(), offsets.size());
        ng.upload(&n_groups, 1);
        dst.upload(dest.data(), dest.size());
        tok.upload(tokens.data(), tokens.size());
        std::vector<float> act(TOKENS * H);
        for (float& x : act) x = static_cast<float>(static_cast<int>(rng() % 513) - 256) / 256;
        Buffer x(act.size() * sizeof(float));
        x.upload(act.data(), act.size());
        ck(cudaStreamSynchronize(nullptr), "complete fixture uploads");
        k::quantize_q8_1_rows(x.as<float>(), TOKENS, H, xq.p, stream.s);
        stream.sync();
    }

    void call() const {
        k::native_expert_grouped(layout, ptrs.as<unsigned long long>(), starts.as<int32_t>(), ng.as<int32_t>(),
                                 dst.as<int32_t>(), tok.as<int32_t>(), cap_g, cap_e, xq.p, scratch.p + PAD,
                                 reinterpret_cast<float*>(out.p + PAD), stream.s);
    }

    void check_scratch(const std::vector<uint8_t>& data) const {
        need(poison(data.data(), PAD) && poison(data.data() + data.size() - PAD, PAD), "scratch guard overwritten");
        const size_t live = entries * FF * sizeof(float);
        for (int i = 0; i < 2; ++i) {
            const auto* field = data.data() + PAD + i * field_bytes;
            finite_floats(field, live, entries != 0);
            need(poison(field + live, field_bytes - live), "scratch gate/up pad overwritten");
        }
        const auto* q = data.data() + PAD + hq_off;
        bool nonzero_scale = false;
        for (size_t i = 0; i < entries * Q8_BYTES; i += 36) {
            need((q[i + 1] & 0x7c) != 0x7c && (q[i + 3] & 0x7c) != 0x7c, "non-finite q8_1 scratch scale or sum");
            nonzero_scale |= (q[i] || (q[i + 1] & 0x7f));
        }
        need(!entries || nonzero_scale, "q8_1 scratch contains no signal");
        need(poison(q + entries * Q8_BYTES, data.size() - PAD - hq_off - entries * Q8_BYTES), "q8_1 pad overwritten");
    }

    std::vector<uint8_t> checked_output() const {
        auto bytes = out.read();
        need(poison(bytes.data(), PAD) && poison(bytes.data() + bytes.size() - PAD, PAD), "down guard overwritten");
        for (int i = 0; i < cap_e; ++i) {
            const auto* row = bytes.data() + PAD + i * H * sizeof(float);
            if (active[i]) finite_floats(row, H * sizeof(float), true);
            else need(poison(row, H * sizeof(float)), "inactive destination overwritten");
        }
        return bytes;
    }
};

bool ascii_symbol(std::string_view name) {
    return name.starts_with("_Z") && name.size() <= 256 &&
           name.find_first_not_of("_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") == name.npos;
}

// Observe the actual CUDA launch identities, outside the timed interval. No graph execution is timed.
size_t capture(const Fixture& f, std::string_view expected_down, std::string_view other_down, int phase,
               std::vector<std::string>* non_down = nullptr) {
    f.stream.sync();
    cudaGraph_t graph{};
    ck(cudaStreamBeginCapture(f.stream.s, cudaStreamCaptureModeThreadLocal), "begin dispatch capture");
    f.call();
    ck(cudaStreamEndCapture(f.stream.s, &graph), "end dispatch capture");
    size_t n = 0;
    ck(cudaGraphGetNodes(graph, nullptr, &n), "count launches");
    need(n > 0 && n <= 8 && (phase != 2 || n == 1) && (phase != 0 || n >= 2), "unexpected launch count");
    std::array<cudaGraphNode_t, 8> nodes{};
    ck(cudaGraphGetNodes(graph, nodes.data(), &n), "read launches");
    size_t hits = 0;
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType type;
        ck(cudaGraphNodeGetType(nodes[i], &type), "read node type");
        need(type == cudaGraphNodeTypeKernel, "non-kernel graph node");
        cudaKernelNodeParams params{};
        ck(cudaGraphKernelNodeGetParams(nodes[i], &params), "read kernel parameters");
        const char* name = nullptr;
        ck(cudaFuncGetName(&name, params.func), "read kernel name");
        need(name != nullptr, "missing runtime kernel symbol");
        if (phase != 1 && name == expected_down) {
            ++hits;
            need(params.gridDim.x == H / 8 && params.gridDim.y == static_cast<unsigned>(f.cap_g) &&
                 params.gridDim.z == 1 && params.blockDim.x == 256 && params.blockDim.y == 1 &&
                 params.blockDim.z == 1 && params.sharedMemBytes == 0, "down dispatch geometry");
        } else {
            const std::string_view symbol(name);
            need(symbol != other_down && symbol.find("down_kernel") == std::string_view::npos &&
                 symbol.find("down_multi_kernel") == std::string_view::npos, "unexpected down dispatch");
            if (non_down) {
                need(ascii_symbol(symbol), "invalid supporting kernel symbol");
                non_down->emplace_back(symbol);
            }
        }
    }
    parity(hits == static_cast<size_t>(phase != 1), "alternate Q4_K dispatch not observed");
    ck(cudaGraphDestroy(graph), "destroy dispatch capture");
    return n;
}

struct Dispatch {
    std::string_view old, multi;
};

std::vector<uint8_t> phase2_parity(Fixture& f, const Dispatch& symbols) {
    k::iq_set_old_kernels(false);
    k::native_expert_set_mode(0, 1);
    f.out.reset(f.stream.s);
    f.scratch.reset(f.stream.s);
    capture(f, {}, symbols.old, 1);
    f.call();
    f.stream.sync();
    const auto original = f.scratch.read();
    f.check_scratch(original);
    const auto output = f.out.read();
    need(poison(output.data(), output.size()), "phase 1 wrote down output");
    k::native_expert_set_mode(0, 2);
    std::vector<uint8_t> baseline;
    for (bool old : {true, false, true}) {
        f.stream.sync();
        k::iq_set_old_kernels(old);
        capture(f, old ? symbols.old : symbols.multi, old ? symbols.multi : symbols.old, 2);
        f.out.reset(f.stream.s);
        f.call();
        f.stream.sync();
        auto result = f.checked_output();
        parity(f.scratch.read() == original, "phase 2 modified phase 1 scratch");
        if (baseline.empty()) baseline = std::move(result);
        else parity(result == baseline, "phase 2 is not bitwise equal");
    }
    return original;
}

float time_arm(const Fixture& f, bool old) {
    f.stream.sync();
    k::iq_set_old_kernels(old);
    for (int i = 0; i < WARMUPS; ++i) f.call();
    f.stream.sync();
    ck(cudaEventRecord(f.stream.begin, f.stream.s), "record start");
    for (int i = 0; i < LAUNCHES; ++i) f.call();
    ck(cudaEventRecord(f.stream.end, f.stream.s), "record stop");
    f.stream.sync();
    float elapsed = 0;
    ck(cudaEventElapsedTime(&elapsed, f.stream.begin, f.stream.end), "elapsed CUDA events");
    need(std::isfinite(elapsed) && elapsed > 0, "invalid CUDA event interval");
    return elapsed;
}

void phase2(const Stream& stream, const Dispatch& symbols) {
    Fixture edge({0, 1, 2, 3, 4, 5, 6, 7, 8}, 36, stream);
    phase2_parity(edge, symbols);
    Fixture empty({0, 0}, 0, stream);
    phase2_parity(empty, symbols);
    std::printf("{\"protocol\":1,\"phase\":2,\"sm\":86,\"seed\":%d,\"geometry\":[23,12,2048,512],"
                "\"old\":\"%s\",\"multi\":\"%s\",\"counts\":[0,1,2,3,4,5,6,7,8],\"empty\":true,"
                "\"bitwise\":true,\"scratch\":true,\"sentinels\":true,\"warmups\":%d,\"launches\":%d}\n",
                SEED, symbols.old.data(), symbols.multi.data(), WARMUPS, LAUNCHES);
    std::fflush(stdout);
    // T0 denotes the mix (one T2, one T3, one T4 expert each launch); other classes run a homogeneous three-group grid.
    for (int width = 0; width <= 8; ++width) {
        Fixture f(width == 0 ? std::vector<int>{2, 3, 4} : std::vector<int>(3, width), width ? 3 * width : 9, stream);
        const auto scratch = phase2_parity(f, symbols);
        const auto before = f.checked_output();
        std::vector<uint8_t> got_out(before.size()), got_scratch(scratch.size());
        auto sample = [&](bool old) {
            const float ms = time_arm(f, old);
            f.out.read_into(got_out);
            f.scratch.read_into(got_scratch);
            parity(got_out == before && got_scratch == scratch, "timed phase changed output or scratch");
            return ms;
        };
        std::array<std::array<float, 3>, TRIPLETS> samples{};
        for (auto& s : samples) s = {sample(true), sample(false), sample(true)};
        for (int j = 0; j < TRIPLETS; ++j) {
            const auto& s = samples[j];
            std::printf("{\"width\":%d,\"triplet\":%d,\"ms\":[%.9g,%.9g,%.9g]}\n", width, j, s[0], s[1], s[2]);
        }
        std::fflush(stdout);
    }
}

void phase0(const Stream& stream, const Dispatch& symbols, bool split) {
    // Same command and same effective environment apart from the KQ switch, in two fresh processes.
    // Never use the old-kernel setter here: it also changes the IQ4_XS gate/up path.
    k::native_expert_set_mode(0, 0);
    const auto selected = split ? symbols.multi : symbols.old;
    const auto other = split ? symbols.old : symbols.multi;
    Fixture edge({0, 1, 2, 3, 4, 5, 6, 7, 8}, 36, stream);
    Fixture empty({0, 0}, 0, stream);
    std::array<std::vector<uint8_t>, 2> bytes;
    std::array<size_t, 2> launches{};
    std::array<std::vector<std::string>, 2> supporting{};
    int i = 0;
    for (auto* f : {&edge, &empty}) {
        f->scratch.reset(stream.s);
        f->out.reset(stream.s);
        launches[i] = capture(*f, selected, other, 0, &supporting[i]);
        std::sort(supporting[i].begin(), supporting[i].end());
        f->call();
        stream.sync();
        f->check_scratch(f->scratch.read());
        bytes[i++] = f->checked_output();
    }
    std::printf("{\"protocol\":1,\"phase\":0,\"sm\":86,\"seed\":%d,\"geometry\":[23,12,2048,512],"
                "\"split\":%d,\"down\":\"%s\",\"launches\":[%zu,%zu],\"supporting\":[",
                SEED, static_cast<int>(split), selected.data(), launches[0], launches[1]);
    for (size_t j = 0; j < supporting.size(); ++j) {
        std::fputs(j ? ",[" : "[", stdout);
        const char* sep = "";
        for (const auto& name : supporting[j]) {
            std::printf("%s\"%s\"", sep, name.c_str());
            sep = ",";
        }
        std::fputc(']', stdout);
    }
    std::fputs("]}\n", stdout);
    for (const auto& frame : bytes) {
        need(std::fwrite(frame.data(), 1, frame.size(), stdout) == frame.size(), "write full-phase evidence");
    }
}

// Stop outside all timed intervals. The owner checks the exact process,
// cgroup and GPU inventory before allowing each transition.
void checkpoint(char phase) {
    need(std::putchar(phase) == phase && std::fflush(stdout) == 0 &&
         std::getchar() == phase, "missing owner grant");
}

bool env_eq(const char* name, std::string_view expected) {
    const char* value = std::getenv(name);
    return value && value == expected;
}
bool symbol_ok(std::string_view name, std::string_view kernel) {
    return ascii_symbol(name) && name.find(kernel) != std::string_view::npos;
}
} // namespace

int main(int argc, char** argv) {
    need(argc == 4, "usage: cuda-down-probe --phase2|--phase0 OLD_SYMBOL MULTI_SYMBOL");
    const std::string_view mode(argv[1]);
    const Dispatch symbols{argv[2], argv[3]};
    need((mode == "--phase0" || mode == "--phase2") && symbol_ok(symbols.old, "native_down_kernelILi12EE") &&
         symbol_ok(symbols.multi, "native_down_multi_kernelILi12ELb1ELb0EE"), "unbound mode or cubin dispatch");
    for (char** e = environ; *e; ++e) {
        const std::string_view var(*e);
        need(!var.starts_with("STRATA_") || var == "STRATA_KQ_SPLIT=1", "unexpected Strata override");
    }
    const bool split = env_eq("STRATA_KQ_SPLIT", "1");
    need(mode != "--phase2" || split, "phase 2 requires KQ split fixed before startup");
    need(env_eq("CUDA_VISIBLE_DEVICES", "0") && env_eq("CUDA_DEVICE_ORDER", "PCI_BUS_ID") &&
         env_eq("CUDA_DISABLE_PTX_JIT", "1"), "unbound CUDA environment");
    checkpoint('R');
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "visible device count");
    need(devices == 1, "one bounded device required");
    ck(cudaSetDevice(0), "select device");
    cudaDeviceProp dev{};
    ck(cudaGetDeviceProperties(&dev, 0), "device properties");
    need(dev.major == 8 && dev.minor == 6, "SM86 required");
    need(k::native_expert_supported(GU, D, H, FF), "unsupported expert geometry");
    Stream stream;
    checkpoint('G');
    if (mode == "--phase2") phase2(stream, symbols);
    else phase0(stream, symbols, split);
    checkpoint('D');
}
