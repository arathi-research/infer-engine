#include "deep256_scale_oracle.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <locale>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

extern "C" __global__ void deep256_q8_aligned(const int8_t*, const __half*, const uint8_t*, float*, int);
extern char** environ;

namespace {
using namespace q8scale;
namespace k = strata::kernels;
constexpr unsigned SMS = 82, BLOCKS_PER_SM = 6;
constexpr unsigned STOCK_SHARED = T * (K + BLOCKS * sizeof(float));
static_assert(STOCK_SHARED == 13824 && sizeof(__half) == 2);

enum Arm : size_t { STOCK, SPLIT, ALIGNED, ARMS };
constexpr std::array<const char*, ARMS> NAMES{"stock", "split", "aligned"};
constexpr size_t WARMUPS = 32, LAUNCHES = 128, TRIPLETS = 12;
constexpr std::array<size_t, SHAPES.size()> COPIES{8, 1};
constexpr std::array<std::pair<Arm, Arm>, 3> PAIRS{{{STOCK, SPLIT}, {STOCK, ALIGNED}, {SPLIT, ALIGNED}}};
static_assert(WARMUPS % COPIES.front() == 0 && LAUNCHES % COPIES.front() == 0 && COPIES.back() == 1);

void need(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}
void ck(cudaError_t code, const char* what) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
}
void checkpoint(char phase) {
    need(std::putchar(phase) == phase && std::fflush(stdout) == 0 && std::getchar() == phase,
         "missing owner grant");
}
bool env_eq(const char* key, std::string_view value) {
    const char* cur = std::getenv(key);
    return cur && cur == value;
}

struct Buffer {
    uint8_t* base{};
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) { ck(cudaMalloc(&base, size), "allocate guarded buffer"); }
    ~Buffer() { cudaFree(base); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    uint8_t* active() const { return base + GUARD; }
    void upload(const std::vector<uint8_t>& src, cudaStream_t stream) const {
        ck(cudaMemcpyAsync(base, src.data(), bytes, cudaMemcpyHostToDevice, stream), "upload guarded input");
    }
    void read(void* dst) const {
        ck(cudaMemcpy(dst, base, bytes, cudaMemcpyDeviceToHost), "read guarded buffer");
    }
    void poison(uint8_t value, cudaStream_t stream) const {
        ck(cudaMemsetAsync(base, value, bytes, stream), "poison guarded buffer");
    }
};
struct Stream {
    cudaStream_t handle{};
    Stream() { ck(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "create probe stream"); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void sync() const { ck(cudaStreamSynchronize(handle), "synchronize probe stream"); }
};
struct Registration {
    const void* key;
    Registration(const void* weights, int n) : key(weights) {
        k::native_q8_0_packed_register(key, key, K, n);
    }
    ~Registration() { k::native_q8_0_packed_unregister(key); }
    Registration(const Registration&) = delete;
    Registration& operator=(const Registration&) = delete;
};
struct Node {
    std::string symbol;
    dim3 grid, block;
    unsigned shared{};
};
struct Graph {
    cudaGraph_t handle{};
    cudaGraphExec_t exec{};
    size_t node_count{};
    bool linear{}, matches{};
    std::vector<Node> nodes;
    Graph() = default;
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (handle) cudaGraphDestroy(handle);
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
};

bool geometry(const Node& node, unsigned gx, unsigned gy, unsigned bx, unsigned shared) {
    return node.grid.x == gx && node.grid.y == gy && node.grid.z == 1 &&
           node.block.x == bx && node.block.y == 1 && node.block.z == 1 && node.shared == shared;
}
void inspect(Graph& graph, Arm arm, unsigned n) {
    // Do not execute an unverified capture. Resolve the chain via dependency
    // edges, not the order returned by cudaGraphGetNodes.
    ck(cudaGraphGetNodes(graph.handle, nullptr, &graph.node_count), "count graph nodes");
    if (graph.node_count != (arm == STOCK ? 1u : 2u)) return;
    std::array<cudaGraphNode_t, 2> nodes{}, parent{};
    size_t count = graph.node_count;
    ck(cudaGraphGetNodes(graph.handle, nodes.data(), &count), "read graph nodes");
    for (size_t i = 0; i < count; ++i) {
        size_t deps = 0;
        ck(cudaGraphNodeGetDependencies(nodes[i], nullptr, &deps), "count graph dependencies");
        if (deps > 1) return;
        if (deps == 1) ck(cudaGraphNodeGetDependencies(nodes[i], &parent[i], &deps), "read graph dependency");
    }
    if (parent[0] && count == 2) {
        std::swap(nodes[0], nodes[1]);
        std::swap(parent[0], parent[1]);
    }
    if (parent[0] || (count == 2 && parent[1] != nodes[0])) return;
    graph.linear = true;
    for (size_t i = 0; i < count; ++i) {
        cudaGraphNodeType type;
        ck(cudaGraphNodeGetType(nodes[i], &type), "read graph node type");
        if (type != cudaGraphNodeTypeKernel) return;
        cudaKernelNodeParams params{};
        ck(cudaGraphKernelNodeGetParams(nodes[i], &params), "read graph launch parameters");
        const char* symbol = nullptr;
        ck(cudaFuncGetName(&symbol, params.func), "read graph launch symbol");
        const std::string_view name = symbol ? symbol : "";
        if (name.empty() || name.size() > 512 ||
            name.find_first_not_of("_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") != name.npos)
            return;
        graph.nodes.push_back({std::string(name), params.gridDim, params.blockDim, params.sharedMemBytes});
    }
    const auto& first = graph.nodes[0];
    if (arm == STOCK) {
        graph.matches = first.symbol.find("q8sm606kernelILi6ELi32EE") != std::string::npos &&
                        geometry(first, std::min(n / 8, SMS * BLOCKS_PER_SM), 1, 256, STOCK_SHARED);
    } else {
        const auto& join = graph.nodes[1];
        graph.matches = first.symbol == (arm == SPLIT ? "deep256_q8_partial" : "deep256_q8_aligned") &&
                        geometry(first, n / 16, SPLITS, 128, 0) && join.symbol == "deep256_q8_join" &&
                        geometry(join, T * n / 128, 1, 128, 0);
    }
    if (graph.matches) ck(cudaGraphInstantiateWithFlags(&graph.exec, graph.handle, 0), "instantiate verified graph");
}

struct Counts {
    size_t output_mismatches{}, partial_mismatches{}, stock_mismatches{}, split_partial_mismatches{};
    size_t guard_failures{}, input_failures{};
    bool exact() const {
        return !(output_mismatches || partial_mismatches || stock_mismatches || split_partial_mismatches);
    }
    bool intact() const { return !(guard_failures || input_failures); }
};

struct HostFixture {
    Inputs inputs;
    Digest digest;
    Result oracle;

    explicit HostFixture(int n) : inputs(n), digest(input_hash(inputs)), oracle(reference(inputs)) {}
};

struct Trial {
    const HostFixture& host;
    const Stream& stream;
    Buffer weights, x, output, partial;
    Registration registration;
    std::array<Graph, ARMS> graphs;
    std::array<Counts, ARMS> counts{};
    unsigned repeats{};

    Trial(const HostFixture& host_fixture, const Stream& probe_stream) : host(host_fixture), stream(probe_stream),
        weights(host.inputs.weights.size()), x(host.inputs.activations.size()),
        output(host.oracle.output.size() * sizeof(float) + 2 * GUARD),
        partial(host.oracle.partial.size() * sizeof(float) + 2 * GUARD),
        registration(weights.active(), host.inputs.n) {
        const auto& fixture = host.inputs;
        weights.upload(fixture.weights, stream.handle);
        x.upload(fixture.activations, stream.handle);
        stream.sync();
    }
    void capture(Arm arm) {
        const auto& fixture = host.inputs;
        Graph& graph = graphs[arm];
        const auto* qs = reinterpret_cast<const int8_t*>(weights.active());
        const auto* d = reinterpret_cast<const __half*>(weights.active() + fixture.quant_bytes());
        auto* p = reinterpret_cast<float*>(partial.active());
        auto* y = reinterpret_cast<float*>(output.active());
        const int n = fixture.n;
        ck(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), "begin launch capture");
        if (arm == STOCK) {
            k::native_q8_0_mmvq(qs, x.active(), y, K, n, T, stream.handle);
        } else {
            const dim3 grid(unsigned(n / 16), SPLITS, 1);
            if (arm == SPLIT) {
                deep256_q8_partial<<<grid, 128, 0, stream.handle>>>(qs, d, x.active(), p, n);
            } else {
                deep256_q8_aligned<<<grid, 128, 0, stream.handle>>>(qs, d, x.active(), p, n);
            }
            ck(cudaGetLastError(), "capture split producer");
            deep256_q8_join<<<T * n / 128, 128, 0, stream.handle>>>(p, y, n);
        }
        ck(cudaGetLastError(), "capture arm launch");
        ck(cudaStreamEndCapture(stream.handle, &graph.handle), "end launch capture");
        inspect(graph, arm, unsigned(n));
    }
    bool capture_all() {
        const auto& fixture = host.inputs;
        const int8_t* qs = nullptr;
        const void* d = nullptr;
        int kin = 0, nout = 0;
        need(k::native_q8_0_packed_lookup(weights.active(), &qs, &d, &kin, &nout) &&
             reinterpret_cast<const uint8_t*>(qs) == weights.active() && d == weights.active() + fixture.quant_bytes() &&
             kin == K && nout == fixture.n, "stock packed registry mismatch");
        for (size_t arm = 0; arm < ARMS; ++arm) capture(Arm(arm));
        return std::all_of(graphs.begin(), graphs.end(), [](const Graph& g) { return g.matches; });
    }
    void verify() {
        const auto& fixture = host.inputs;
        const auto& oracle = host.oracle;
        std::vector<uint8_t> readback(std::max(weights.bytes, x.bytes));
        for (uint8_t poison : POISONS) {
            Frame stock_y(oracle.output.size(), poison), candidate_y(oracle.output.size(), poison);
            Frame split_p(oracle.partial.size(), poison), other_p(oracle.partial.size(), poison);
            for (size_t arm = 0; arm < ARMS; ++arm) {
                output.poison(poison, stream.handle);
                partial.poison(poison, stream.handle);
                ck(cudaGraphLaunch(graphs[arm].exec, stream.handle), "launch verified comparison graph");
                stream.sync();
                auto& y = arm == STOCK ? stock_y : candidate_y;
                auto& p = arm == SPLIT ? split_p : other_p;
                output.read(y.words.data());
                partial.read(p.words.data());
                auto& c = counts[arm];
                c.output_mismatches += mismatches(y.data(), oracle.output.data(), y.cells);
                c.partial_mismatches += arm == STOCK ? p.changed() :
                    mismatches(p.data(), oracle.partial.data(), p.cells);
                if (arm != STOCK) c.stock_mismatches += mismatches(y.data(), stock_y.data(), y.cells);
                if (arm == ALIGNED) c.split_partial_mismatches += mismatches(p.data(), split_p.data(), p.cells);
                c.guard_failures += size_t(!y.guards()) + size_t(!p.guards());
                weights.read(readback.data());
                c.input_failures += !std::equal(fixture.weights.begin(), fixture.weights.end(), readback.begin());
                x.read(readback.data());
                c.input_failures += !std::equal(fixture.activations.begin(), fixture.activations.end(), readback.begin());
            }
            ++repeats;
        }
    }

    const char* rejection() const {
        for (const auto& c : counts) if (!c.intact()) return "memory-parity";
        for (const auto& c : counts) if (!c.exact()) return "bit-parity";
        return nullptr;
    }
};

struct Shape {
    HostFixture host;
    size_t copies;
    std::array<std::unique_ptr<Trial>, COPIES.front()> trials;

    Shape(int n, size_t count, const Stream& stream) : host(n), copies(count) {
        trials[0] = std::make_unique<Trial>(host, stream);
    }
};
using Shapes = std::array<std::unique_ptr<Shape>, SHAPES.size()>;

const char* check_primary(const Stream& stream, bool events, Shapes& shapes) {
    // Preserve the original ordering and partial witnesses on rejection.
    for (size_t i = 0; i < SHAPES.size(); ++i) {
        shapes[i] = std::make_unique<Shape>(SHAPES[i], events ? COPIES[i] : 1, stream);
        if (!shapes[i]->trials[0]->capture_all()) return "launch-graph";
    }
    for (const auto& shape : shapes) {
        auto& trial = *shape->trials[0];
        trial.verify();
        if (const char* reason = trial.rejection()) return reason;
    }
    return nullptr;
}

const char* check_rotation(const Stream& stream, const Shapes& shapes) {
    for (const auto& shape : shapes) {
        for (size_t i = 1; i < shape->copies; ++i) {
            auto& trial = shape->trials[i];
            // Reuse the host fixture and oracle, never the device buffers or graphs.
            trial = std::make_unique<Trial>(shape->host, stream);
            if (!trial->capture_all()) return "launch-graph";
            trial->verify();
            if (const char* reason = trial->rejection()) return reason;
        }
    }
    return nullptr;
}

struct Event {
    cudaEvent_t handle{};
    Event() { ck(cudaEventCreate(&handle), "create timing event"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void launch_rotating(const Stream& stream, const Shape& shape, Arm arm, size_t launches) {
    const size_t rounds = launches / shape.copies;
    for (size_t r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < shape.copies; ++i) {
            ck(cudaGraphLaunch(shape.trials[i]->graphs[arm].exec, stream.handle), "launch timed graph");
        }
    }
}

struct Sample {
    size_t round;
    Arm control, candidate;
    double a1, b, a2;
};
struct Timing {
    Event start, stop;
    std::array<std::array<Sample, TRIPLETS * PAIRS.size()>, SHAPES.size()> samples;

    Timing(const Stream& stream, const Shapes& shapes) {
        for (size_t s = 0; s < shapes.size(); ++s) {
            const auto& shape = *shapes[s];
            for (size_t arm = 0; arm < ARMS; ++arm) launch_rotating(stream, shape, Arm(arm), WARMUPS);
            stream.sync();
            size_t row = 0;
            for (size_t j = 0; j < TRIPLETS; ++j) {
                for (size_t i = 0; i < PAIRS.size(); ++i) {
                    const auto [a, b] = PAIRS[(j + i) % PAIRS.size()];
                    samples[s][row++] = {
                        j, a, b, sample(stream, shape, a), sample(stream, shape, b), sample(stream, shape, a)};
                }
            }
        }
    }

    double sample(const Stream& stream, const Shape& shape, Arm arm) const {
        ck(cudaEventRecord(start.handle, stream.handle), "record timing start");
        launch_rotating(stream, shape, arm, LAUNCHES);
        ck(cudaEventRecord(stop.handle, stream.handle), "record timing stop");
        ck(cudaEventSynchronize(stop.handle), "synchronize timing sample");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start.handle, stop.handle), "read timing sample");
        need(std::isfinite(ms) && ms > 0, "invalid timing sample");
        return double(ms) * (1000.0 / LAUNCHES);
    }
};

void json_dims(std::ostream& out, dim3 d) { out << '[' << d.x << ',' << d.y << ',' << d.z << ']'; }
void json_trial(std::ostream& out, const Trial& t) {
    out << '{';
    json_shape(out, t.host.inputs, t.host.digest, t.host.oracle);
    out << ",\"repeats\":" << t.repeats << ",\"dispatch\":{";
    for (size_t arm = 0; arm < ARMS; ++arm) {
        const auto& g = t.graphs[arm];
        out << (arm ? ",\"" : "\"") << NAMES[arm] << "\":{\"linear\":" << g.linear
            << ",\"matches\":" << g.matches << ",\"node_count\":" << g.node_count << ",\"nodes\":[";
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            const auto& node = g.nodes[i];
            out << (i ? ",{" : "{") << "\"symbol\":\"" << node.symbol << "\",\"grid\":";
            json_dims(out, node.grid);
            out << ",\"block\":";
            json_dims(out, node.block);
            out << ",\"dynamic_shared_bytes\":" << node.shared << '}';
        }
        out << "]}";
    }
    out << "},\"arms\":{";
    for (size_t arm = 0; arm < ARMS; ++arm) {
        const auto& c = t.counts[arm];
        out << (arm ? ",\"" : "\"") << NAMES[arm] << "\":{\"output_mismatches\":" << c.output_mismatches
            << ",\"partial_mismatches\":" << c.partial_mismatches << ",\"stock_mismatches\":" << c.stock_mismatches
            << ",\"split_partial_mismatches\":" << c.split_partial_mismatches
            << ",\"guard_failures\":" << c.guard_failures << ",\"input_failures\":" << c.input_failures << '}';
    }
    out << "}}";
}

void json_parity(std::ostream& out, const cudaDeviceProp& dev, const char* reason, const Shapes& shapes) {
    out << '{';
    json_prefix(out);
    out << ",\"parity\":" << !reason << ",\"reason\":";
    if (reason) out << '"' << reason << '"';
    else out << "null";
    out << ",\"device\":{\"major\":" << dev.major << ",\"minor\":" << dev.minor
        << ",\"sm_count\":" << dev.multiProcessorCount << "},\"shapes\":[";
    for (size_t i = 0; i < shapes.size() && shapes[i]; ++i) {
        if (i) out << ',';
        json_trial(out, *shapes[i]->trials[0]);
    }
    out << "]}";
}

void json_timing(std::ostream& out, const Shapes& shapes, const Timing& timing) {
    out << "{\"warmups\":" << WARMUPS << ",\"launches\":" << LAUNCHES << ",\"triplets\":" << TRIPLETS
        << ",\"shapes\":[" << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (size_t s = 0; s < shapes.size(); ++s) {
        const auto& shape = *shapes[s];
        out << (s ? ",{" : "{") << "\"n\":" << shape.host.inputs.n << ",\"copies\":" << shape.copies
            << ",\"weights_bytes\":" << shape.copies * shape.host.inputs.weight_bytes() << ",\"checks\":[";
        for (size_t i = 1; i < shape.copies; ++i) {
            if (i > 1) out << ',';
            json_trial(out, *shape.trials[i]);
        }
        out << "],\"samples\":[";
        for (size_t i = 0; i < timing.samples[s].size(); ++i) {
            const auto& row = timing.samples[s][i];
            out << (i ? ",[" : "[") << row.round << ",\"" << NAMES[row.control] << "\",\""
                << NAMES[row.candidate] << "\"," << row.a1 << ',' << row.b << ',' << row.a2 << ']';
        }
        out << "]}";
    }
    out << "]}";
}

void publish(const cudaDeviceProp& dev, const char* reason, const Shapes& shapes, bool events,
             const char* rotation_reason, const std::optional<Timing>& timing) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha;
    if (events) out << "{\"parity\":";
    json_parity(out, dev, reason, shapes);
    if (events) {
        out << ",\"timing\":";
        if (timing) json_timing(out, shapes, *timing);
        else out << "null";
        out << '}';
    }
    out << '\n';
    const auto payload = out.str();
    ck(cudaDeviceSynchronize(), "synchronize probe results");
    if (reason) std::fprintf(stderr, "scale probe: parity rejected: %s\n", reason);
    if (rotation_reason) std::fprintf(stderr, "scale probe: rotation parity rejected: %s\n", rotation_reason);
    need(payload.size() <= (1u << 20) && std::fwrite(payload.data(), 1, payload.size(), stdout) == payload.size(),
         "write probe evidence");
    checkpoint('D');
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc == 2 ? argv[1] : "";
        const bool events = mode == "--events";
        need(events || mode == "--parity", "usage: deep256_scale_probe --parity|--events");
        need(std::fegetround() == FE_TONEAREST, "round-to-nearest required");
        for (char** e = environ; *e; ++e) need(std::strncmp(*e, "STRATA_", 7) != 0, "unexpected Strata override");
        need(env_eq("CUDA_VISIBLE_DEVICES", "0") && env_eq("CUDA_DEVICE_ORDER", "PCI_BUS_ID") &&
             env_eq("CUDA_DISABLE_PTX_JIT", "1"), "unbound CUDA environment");
        // Match the applicable installed nv_defaults.cpp settings in this process only.
        need(setenv("STRATA_Q8_INPLACE", "1", 1) == 0 && setenv("STRATA_Q8_INPLACE_MIN_OUT", "1", 1) == 0 &&
             setenv("STRATA_Q8_SM60_BPS", "6", 1) == 0, "apply stock SM86 Q8 settings");
        checkpoint('R');
        int count = 0;
        ck(cudaGetDeviceCount(&count), "count visible devices");
        need(count == 1, "device mismatch: exactly one visible device required");
        ck(cudaSetDevice(0), "establish sole CUDA context");
        checkpoint('G');
        cudaDeviceProp dev{};
        ck(cudaGetDeviceProperties(&dev, 0), "read device properties");
        {
            std::optional<Stream> stream;
            Shapes shapes;
            const char* reason = nullptr;
            const char* rotation_reason = nullptr;
            std::optional<Timing> timing;
            if (dev.major != 8 || dev.minor != 6 || dev.multiProcessorCount != int(SMS)) {
                reason = "device-mismatch";
            } else if (k::native_q8_1_bytes(K, T) != X_BYTES || !k::native_q8_0_inplace_enabled()) {
                reason = "stock-block-layout";
            } else {
                stream.emplace();
                reason = check_primary(*stream, events, shapes);
                if (events && !reason) {
                    rotation_reason = check_rotation(*stream, shapes);
                    if (!rotation_reason) timing.emplace(*stream, shapes);
                }
            }
            publish(dev, reason, shapes, events, rotation_reason, timing);
        }
        ck(cudaDeviceReset(), "release sole CUDA context");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "scale probe: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
