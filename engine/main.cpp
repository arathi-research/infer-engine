#include "boundary.hpp"
#include "config.hpp"
#ifdef INFER_DIAGNOSTIC
#include "head.hpp"
#endif
#ifdef INFER_REFERENCE
#include "reference.hpp"
#else
#include "runtime.hpp"
#endif
#include "tokenizer.hpp"
#ifndef INFER_DIAGNOSTIC
#include "study.hpp"
#endif
#if !defined(INFER_DIAGNOSTIC) && !defined(INFER_REFERENCE)
#define INFER_SESSION_CLI
#include "session_probe.hpp"
#include "session_request.hpp"
#endif

#include <cuda_runtime_api.h>
#include <json-c/json.h>
#include <strata/prefill/own_only_switches.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <linux/openat2.h>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;

#ifdef INFER_REFERENCE
using Session = infer::Reference;
constexpr auto program = "infer-reference";
#else
using Session = infer::Runtime;
#ifdef INFER_DIAGNOSTIC
constexpr auto program = "infer-diagnostic";
#else
constexpr auto program = "infer-engine";
#endif
#endif

struct Options {
    infer::Config config;
    int max_tokens = 128;
    bool raw = false, json = false, tokenize = false, guarded = false;
    std::string prompt, prompt_file, requests_file;
    std::string boundary_file, boundary_id;
    std::string study_file, study_id;
    std::set<std::string, std::less<>> seen;
};

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

int number(std::string_view value, int minimum, int maximum, const std::string& name) {
    int result = 0;
    auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (value.empty() || error != std::errc{} || end != value.data() + value.size() ||
        result < minimum || result > maximum) fail("invalid " + name);
    return result;
}

// Read-only preflight. The writer repeats the no-symlink lookup and creates
// the file exclusively after the grants, even if the path changes meanwhile.
void check_boundary_path(const std::filesystem::path& path, const char* option = "--boundary-file") {
    if (!path.has_filename()) fail(std::string(option) + " requires a filename");
    const auto parent = path.parent_path();
    const auto name = path.filename();
    open_how how{};
    how.flags = O_PATH | O_DIRECTORY | O_CLOEXEC;
    how.resolve = RESOLVE_NO_SYMLINKS;
    const int fd = static_cast<int>(::syscall(SYS_openat2, AT_FDCWD, parent.empty() ? "." : parent.c_str(),
                                              &how, sizeof(how)));
    if (fd < 0) fail(std::string(option) + " requires an existing parent directory without symlinks");
    struct stat status;
    const bool missing = ::fstatat(fd, name.c_str(), &status, AT_SYMLINK_NOFOLLOW) == -1 && errno == ENOENT;
    if (::close(fd) != 0 || !missing) fail(std::string(option) + " must name a new file");
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (!o.seen.insert(key).second) fail("duplicate option: " + key);
        if (key == "--help") {
            if (argc != 2) fail("--help cannot be combined with other options");
#ifdef INFER_DIAGNOSTIC
            std::cout << "Usage: " << program << " --pack PATH --tokenize [--raw] [--prompt TEXT | --prompt-file PATH | --requests-file PATH]\n"
                      << "       " << program << " --pack PATH --native PATH --ple-gguf PATH --guarded --requests-file PATH --boundary-file PATH --boundary-id HEX\n"
                      << "Inference writes PATH and PATH.head for --boundary-file PATH. Requires context 262144, 4096 expert slots and 13 workers.\n";
#else
            std::cout << "Usage: infer-engine --pack PATH [--native PATH --ple-gguf PATH] [--context N] [--max-tokens N] [--workers N] [--expert-slots N|auto] [--raw] [--prompt TEXT | --prompt-file PATH | --requests-file PATH] [--json] [--tokenize] [--prefill-mode verifier|batched] [--guarded [--boundary-file PATH --boundary-id HEX | --study-file PATH --study-id HEX]]\n"
                      << "Expert slots: 0-10240 (default 4096), or auto for conservative static placement (13 workers; no tokenization, boundary capture or STRATA_ overrides).\n";
#ifdef INFER_SESSION_CLI
            std::cout << "Session requests: --requests-file PATH --session-cache-mib N (1-4096), optionally --guarded.\n"
                      << "GDN comparison: --guarded --session-cache-mib 512 --session-gdn host|device (context 262144, 4096 expert slots, 13 workers).\n"
                      << "First prediction profile: --pack PATH --native PATH --ple-gguf PATH --context 262144 --workers 13 --expert-slots 4096|8192 --requests-file PATH --guarded --session-cache-mib 512 --session-gdn host --session-first (save, reuse and reset only).\n"
                      << "Session probe: add --session-probe to --session-first (save and reuse only, at most 8 requests of 2048 prompt tokens and max_tokens 2-64).\n";
#endif
#endif
            return o;
        }
        if (key == "--raw") o.raw = true;
        else if (key == "--json") o.json = true;
        else if (key == "--tokenize") o.tokenize = true;
        else if (key == "--guarded") o.guarded = true;
#ifdef INFER_SESSION_CLI
        else if (key == "--session-first") o.config.session_first = true;
        else if (key == "--session-probe") o.config.session_probe = true;
#endif
        else {
            if (key != "--pack" && key != "--native" && key != "--ple-gguf" &&
                key != "--context" && key != "--max-tokens" && key != "--workers" &&
                key != "--expert-slots" && key != "--prompt" && key != "--prompt-file" &&
                key != "--requests-file" && key != "--boundary-file" && key != "--boundary-id"
#ifndef INFER_DIAGNOSTIC
                && key != "--prefill-mode" && key != "--study-file" && key != "--study-id"
#endif
#ifdef INFER_SESSION_CLI
                && key != "--session-cache-mib" && key != "--session-gdn"
#endif
                )
                fail("unknown option: " + key);
            if (++i == argc) fail("missing value for " + key);
            std::string value = argv[i];
            if (key == "--pack") o.config.pack = value;
            else if (key == "--native") o.config.native = value;
            else if (key == "--ple-gguf") o.config.ple_gguf = value;
            else if (key == "--context") o.config.context = number(value, 1, infer::max_context, key);
            else if (key == "--max-tokens") o.max_tokens = number(value, 1, INT_MAX, key);
            else if (key == "--workers") o.config.workers = number(value, 1, INT_MAX, key);
            else if (key == "--expert-slots") {
#ifndef INFER_DIAGNOSTIC
                if (value == "auto") o.config.auto_expert_slots = true;
                else
#endif
                    o.config.expert_slots = number(value, 0, 40 * 256, key);
            }
            else if (key == "--prompt") o.prompt = value;
            else if (key == "--prompt-file") o.prompt_file = value;
            else if (key == "--requests-file") o.requests_file = value;
#ifdef INFER_SESSION_CLI
            else if (key == "--session-cache-mib")
                o.config.session_cache_bytes = static_cast<size_t>(number(value, 1, 4096, key)) * 1024 * 1024;
            else if (key == "--session-gdn") {
                if (value == "host") o.config.session_gdn = infer::SessionGdn::host;
                else if (value == "device") o.config.session_gdn = infer::SessionGdn::device;
                else fail("invalid --session-gdn");
            }
#endif
            else if (key == "--boundary-file") o.boundary_file = value;
            else if (key == "--boundary-id") o.boundary_id = value;
#ifndef INFER_DIAGNOSTIC
            else if (key == "--study-file") o.study_file = value;
            else if (key == "--study-id") o.study_id = value;
            else if (key == "--prefill-mode") {
                if (value != "verifier" && value != "batched") fail("invalid --prefill-mode");
                o.config.batched_prefill = value == "batched";
            }
#endif
        }
    }
    int sources = o.seen.count("--prompt") + o.seen.count("--prompt-file") + o.seen.count("--requests-file");
    if (sources > 1) fail("prompt sources are mutually exclusive");
    if (o.seen.count("--requests-file") && (o.raw || o.seen.count("--max-tokens"))) fail("requests-file disallows raw and max-tokens");
    if (o.guarded && (!o.seen.count("--requests-file") || o.tokenize)) fail("guarded requires inference with requests-file");
#ifdef INFER_SESSION_CLI
    constexpr size_t checkpoint_bytes = 512u * 1024 * 1024;
    if (o.config.session_probe && !o.config.session_first) fail("--session-probe requires --session-first");
    if (o.config.session_first) {
        constexpr std::string_view required[] = {
            "--pack", "--native", "--ple-gguf", "--context", "--workers", "--expert-slots",
            "--requests-file", "--guarded", "--session-cache-mib", "--session-gdn", "--session-first",
        };
        if (o.seen.size() != std::size(required) + o.config.session_probe ||
            !std::ranges::all_of(required, [&](std::string_view key) { return o.seen.contains(key); }) ||
            o.config.context != infer::max_context || o.config.workers != 13 ||
            o.config.auto_expert_slots || (o.config.expert_slots != 4096 && o.config.expert_slots != 8192) ||
            o.config.session_cache_bytes != checkpoint_bytes || o.config.session_gdn != infer::SessionGdn::host)
            fail("--session-first requires guarded host sessions with explicit model and request paths, "
                 "--context 262144, --workers 13, --expert-slots 4096 or 8192, --session-cache-mib 512 "
                 "and no extra options");
    } else {
        if (o.config.session_gdn != infer::SessionGdn::off &&
            (!o.guarded || o.config.session_cache_bytes != checkpoint_bytes || o.config.context != infer::max_context))
            fail("--session-gdn requires --guarded, --session-cache-mib 512 and context 262144");
        if (o.config.session_cache_bytes) {
            if (!o.seen.count("--requests-file") || o.tokenize || o.config.batched_prefill ||
                o.seen.count("--boundary-file") || o.seen.count("--boundary-id") ||
                o.seen.count("--study-file") || o.seen.count("--study-id"))
                fail("--session-cache-mib requires --requests-file with verifier inference and no boundary or study");
            if (o.config.auto_expert_slots || o.config.expert_slots != 4096 || o.config.workers != 13)
                fail("--session-cache-mib requires 4096 expert slots and 13 workers");
        }
    }
#endif
#ifndef INFER_DIAGNOSTIC
    if (o.config.auto_expert_slots) {
        if (o.tokenize) fail("auto expert slots do not support tokenization");
        if (o.config.workers != 13) fail("auto expert slots require 13 workers");
        if (o.seen.count("--boundary-file") || o.seen.count("--boundary-id"))
            fail("auto expert slots do not support boundary capture");
    }
    if (o.tokenize && o.seen.count("--prefill-mode")) fail("tokenize does not accept --prefill-mode");
    if (o.config.batched_prefill && (o.seen.count("--boundary-file") || o.seen.count("--boundary-id")))
        fail("batched prefill does not support boundary capture");
    if (o.config.batched_prefill && o.config.expert_slots == 40 * 256)
        fail("batched prefill does not support full expert residency");
    if (o.seen.count("--study-file") || o.seen.count("--study-id")) {
        if (!o.guarded || o.study_file.empty() || o.study_id.empty())
            fail("study requires --guarded, --study-file and --study-id");
        if (o.seen.count("--boundary-file") || o.seen.count("--boundary-id"))
            fail("study does not support boundary capture");
        if (o.study_id.size() != 64 || o.study_id.find_first_not_of("0123456789abcdef") != std::string::npos)
            fail("--study-id must be 64 lowercase hexadecimal digits");
        if (o.config.expert_slots == 40 * 256) fail("study does not support full expert residency");
        check_boundary_path(o.study_file, "--study-file");
        check_boundary_path(o.study_file + ".logits", "--study-file");
    }
#endif
    if (o.seen.count("--boundary-file") || o.seen.count("--boundary-id")) {
        if (!o.guarded || o.boundary_file.empty() || o.boundary_id.empty())
            fail("boundary capture requires --guarded, --boundary-file and --boundary-id");
        if (o.boundary_id.size() != 64 || o.boundary_id.find_first_not_of("0123456789abcdef") != std::string::npos)
            fail("--boundary-id must be 64 lowercase hexadecimal digits");
        if (o.config.expert_slots == 40 * 256)
            fail("boundary capture does not support full expert residency");
        check_boundary_path(o.boundary_file);
    }
#ifdef INFER_DIAGNOSTIC
    if (!o.tokenize) {
        if (!o.guarded || o.boundary_file.empty())
            fail("diagnostics require --guarded, --requests-file, --boundary-file and --boundary-id");
        if (o.config.context != 262144 || o.config.expert_slots != 4096 || o.config.workers != 13)
            fail("diagnostics require context 262144, 4096 expert slots and 13 workers");
        check_boundary_path(o.boundary_file + ".head");
    }
#endif
    if (o.config.pack.empty() || !std::filesystem::is_directory(o.config.pack)) fail("pack must be an existing directory");
    if (o.tokenize) {
        if (o.seen.count("--native") || o.seen.count("--ple-gguf")) fail("tokenize does not accept model paths");
    } else if (o.config.native.empty() || o.config.ple_gguf.empty() ||
               !std::filesystem::is_regular_file(o.config.native) || !std::filesystem::is_regular_file(o.config.ple_gguf)) {
        fail("native and ple-gguf must be existing files");
    }
    return o;
}

std::string read_stream(std::istream& in) {
    std::string data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (in.bad()) fail("failed to read input");
    return data;
}
std::string read_file(const std::string& path) {
    if (!std::filesystem::is_regular_file(path)) fail("input must be an existing regular file");
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open input file");
    return read_stream(in);
}

#ifdef INFER_SESSION_CLI
std::string read_session_file(const std::string& path) {
    constexpr off_t limit = 8 * 1024 * 1024;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) fail("cannot open session requests file");
    struct File {
        int fd;
        ~File() { ::close(fd); }
    } file{fd};
    struct stat status{};
    if (::fstat(file.fd, &status) != 0 || !S_ISREG(status.st_mode))
        fail("session requests file must be a regular file");
    if (status.st_size < 0 || status.st_size > limit) fail("session requests file exceeds 8 MiB");

    const auto read = [fd](char* out, size_t count) {
        ssize_t n;
        do { n = ::read(fd, out, count); } while (n < 0 && errno == EINTR);
        if (n < 0) fail("cannot read session requests file");
        return static_cast<size_t>(n);
    };
    std::string data(static_cast<size_t>(status.st_size), '\0');
    for (size_t pos = 0; pos < data.size();) {
        const auto n = read(data.data() + pos, data.size() - pos);
        if (n == 0) fail("session requests file changed during read");
        pos += n;
    }
    char extra;
    if (read(&extra, 1)) fail("session requests file changed during read");
    return data;
}

bool session_raw(infer::SessionOp op) {
    return op == infer::SessionOp::append || op == infer::SessionOp::replay;
}
#endif

Json requests(const std::string& path, bool allow_empty) {
    std::string data = read_file(path);
    if (data.size() >= static_cast<size_t>(INT_MAX)) fail("requests file is too large");
    std::unique_ptr<json_tokener, decltype(&json_tokener_free)> tok(json_tokener_new(), json_tokener_free);
    if (!tok) fail("cannot allocate JSON parser");
    json_tokener_set_flags(tok.get(), JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    Json root(json_tokener_parse_ex(tok.get(), data.c_str(), static_cast<int>(data.size()) + 1), json_object_put);
    if (json_tokener_get_error(tok.get()) != json_tokener_success || !root) fail("invalid requests JSON");
    size_t end = json_tokener_get_parse_end(tok.get());
    while (end < data.size() && std::isspace(static_cast<unsigned char>(data[end]))) ++end;
    if (end != data.size() || !json_object_is_type(root.get(), json_type_array) || json_object_array_length(root.get()) == 0) fail("requests must be a nonempty JSON array");
    for (size_t i = 0; i < json_object_array_length(root.get()); ++i) {
        json_object* item = json_object_array_get_idx(root.get(), i);
        json_object *prompt = nullptr, *limit = nullptr;
        if (!json_object_is_type(item, json_type_object) || json_object_object_length(item) != 2 ||
            !json_object_object_get_ex(item, "prompt", &prompt) || !json_object_is_type(prompt, json_type_string) ||
            !json_object_object_get_ex(item, "max_tokens", &limit) || !json_object_is_type(limit, json_type_int) ||
            json_object_get_int64(limit) < 1 || json_object_get_int64(limit) > INT_MAX) fail("invalid request object");
        if (!allow_empty && json_object_get_string_len(prompt) == 0) fail("prompt must not be empty");
    }
    return root;
}

std::string_view request_prompt(json_object* item) {
    json_object* value = nullptr;
    json_object_object_get_ex(item, "prompt", &value);
    return {json_object_get_string(value), static_cast<size_t>(json_object_get_string_len(value))};
}
int request_limit(json_object* item) {
    json_object* value = nullptr;
    json_object_object_get_ex(item, "max_tokens", &value);
    return static_cast<int>(json_object_get_int64(value));
}

void grant(char marker) {
    char byte = marker;
    ssize_t n;
    do { n = ::write(STDOUT_FILENO, &byte, 1); } while (n < 0 && errno == EINTR);
    if (n != 1) fail("guard marker write failed");
    do { n = ::read(STDIN_FILENO, &byte, 1); } while (n < 0 && errno == EINTR);
    if (n != 1 || byte != marker) fail("guard grant missing or invalid");
}
void cuda_check(cudaError_t result) {
    if (result != cudaSuccess) fail(std::string("CUDA startup: ") + cudaGetErrorString(result));
}

Json ids_json(const std::vector<std::int32_t>& ids) {
    Json array(json_object_new_array(), json_object_put);
    if (!array) fail("cannot allocate JSON array");
    for (auto id : ids) json_object_array_add(array.get(), json_object_new_int(id));
    return array;
}
Json output_json(const std::vector<std::int32_t>& ids, const std::string& text,
                 const infer::Completion* completion, size_t prompt_tokens) {
    if (text.size() > static_cast<size_t>(INT_MAX)) fail("output too large for JSON");
    Json result(json_object_new_object(), json_object_put);
    if (!result) fail("cannot allocate JSON object");
    json_object_object_add(result.get(), "text", json_object_new_string_len(text.data(), static_cast<int>(text.size())));
    auto array = ids_json(ids);
    json_object_object_add(result.get(), "ids", array.release());
    if (completion) {
        json_object_object_add(result.get(), "prompt_tokens", json_object_new_int64(static_cast<int64_t>(prompt_tokens)));
        json_object_object_add(result.get(), "completion_tokens", json_object_new_int64(static_cast<int64_t>(ids.size())));
        json_object_object_add(result.get(), "finish_reason", json_object_new_string(completion->finish_reason.c_str()));
        json_object_object_add(result.get(), "stop_id", completion->stop_id < 0 ? nullptr : json_object_new_int(completion->stop_id));
    }
    return result;
}

#ifdef INFER_SESSION_CLI
const char* session_op_name(infer::SessionOp op) {
    switch (op) {
    case infer::SessionOp::split: return "split";
    case infer::SessionOp::save: return "save";
    case infer::SessionOp::restore: return "restore";
    case infer::SessionOp::reuse: return "reuse";
    case infer::SessionOp::append: return "append";
    case infer::SessionOp::reset: return "reset";
    case infer::SessionOp::replay: return "replay";
    }
    fail("invalid session operation");
}

Json first_json(const infer::FirstProfile& profile) {
    Json obj(json_object_new_object(), json_object_put);
    if (!obj) fail("cannot allocate JSON object");
    const auto add = [&](const char* key, std::uint64_t count) {
        Json value(json_object_new_uint64(count), json_object_put);
        if (!value || json_object_object_add(obj.get(), key, value.get()) != 0)
            fail("cannot write first profile JSON");
        value.release();
    };
    add("slots", profile.slots);
    add("windows", profile.windows);
    add("calls", profile.calls);
    add("cpu_jobs", profile.cpu_jobs);
    add("cpu_rows", profile.cpu_rows);
    add("gpu_rows", profile.gpu_rows);
    add("run_ns", profile.run_ns);
    add("doorbell_ns", profile.doorbell_ns);
    add("dispatch_ns", profile.dispatch_ns);
    add("commit_ns", profile.commit_ns);
    add("wait_ns", profile.wait_ns);
    add("wait_calls", profile.wait_calls);
    add("reset_ns", profile.reset_ns);

    Json widths(json_object_new_array_ext(static_cast<int>(profile.widths.size())), json_object_put);
    if (!widths) fail("cannot allocate JSON array");
    for (auto count : profile.widths) {
        Json value(json_object_new_uint64(count), json_object_put);
        if (!value || json_object_array_add(widths.get(), value.get()) != 0)
            fail("cannot write first profile widths");
        value.release();
    }
    if (json_object_object_add(obj.get(), "widths", widths.get()) != 0)
        fail("cannot write first profile widths");
    widths.release();
    return obj;
}

Json session_json(infer::SessionOp op, const infer::SessionResult& result, const infer::Config& config) {
    Json obj(json_object_new_object(), json_object_put);
    if (!obj) fail("cannot allocate JSON object");
    json_object_object_add(obj.get(), "op", json_object_new_string(session_op_name(op)));
    json_object_object_add(obj.get(), "committed", json_object_new_int64(result.committed));
    json_object_object_add(obj.get(), "pending", result.pending == -1 ? nullptr : json_object_new_int(result.pending));
    json_object_object_add(obj.get(), "reused", json_object_new_uint64(result.reused));
    json_object_object_add(obj.get(), "captured_bytes", json_object_new_uint64(result.captured_bytes));
    json_object_object_add(obj.get(), "restored_bytes", json_object_new_uint64(result.restored_bytes));
    json_object_object_add(obj.get(), "cache_bytes", json_object_new_uint64(result.cache_bytes));
    json_object_object_add(obj.get(), "first_ns", json_object_new_int64(result.first_ns));
    json_object_object_add(obj.get(), "elapsed_ns", json_object_new_int64(result.elapsed_ns));
    const auto mode = config.session_gdn;
    if (mode != infer::SessionGdn::off) {
        json_object_object_add(obj.get(), "gdn_mode", json_object_new_string(mode == infer::SessionGdn::host ? "host" : "device"));
        json_object_object_add(obj.get(), "capture_ns", json_object_new_int64(result.capture_ns));
        json_object_object_add(obj.get(), "restore_ns", json_object_new_int64(result.restore_ns));
        json_object_object_add(obj.get(), "gdn_device_bytes", json_object_new_uint64(result.gdn_device_bytes));
        json_object_object_add(obj.get(), "gdn_d2d_bytes", json_object_new_uint64(result.gdn_d2d_bytes));
        json_object_object_add(obj.get(), "gdn_status_bytes", json_object_new_uint64(result.gdn_status_bytes));
    }
    if (config.session_first) {
        auto first = first_json(result.first);
        if (json_object_object_add(obj.get(), "first", first.get()) != 0)
            fail("cannot write first profile JSON");
        first.release();
    }
    return obj;
}

void probe_hex(char* dst, int digits, std::uint64_t value) {
    constexpr char hex[] = "0123456789abcdef";
    while (digits > 0) {
        dst[--digits] = hex[value & 15];
        value >>= 4;
    }
}

json_object* probe_window_json(const infer::ProbeWindow& window) {
    auto* obj = json_object_new_object();
    json_object_object_add(obj, "pos", json_object_new_int64(window.pos));
    json_object_object_add(obj, "width", json_object_new_int(window.width));
    auto* layers = json_object_new_array_ext(infer::ProbeWindow::layers);
    std::array<char, 4 * infer::ProbeWindow::max_width * infer::ProbeWindow::ranks> routes;
    char activation[16];
    for (int l = 0; l < infer::ProbeWindow::layers; ++l) {
        probe_hex(activation, sizeof(activation), window.activations[l]);
        char* end = routes.data();
        for (auto word : window.layer_routes(l)) {
            probe_hex(end, 4, word);
            end += 4;
        }
        auto* layer = json_object_new_array_ext(2);
        json_object_array_add(layer, json_object_new_string_len(activation, sizeof(activation)));
        json_object_array_add(layer, json_object_new_string_len(routes.data(), static_cast<int>(end - routes.data())));
        json_object_array_add(layers, layer);
    }
    json_object_object_add(obj, "layers", layers);
    return obj;
}

Json probe_json(const infer::SessionProbe& probe) {
    Json obj(json_object_new_object(), json_object_put);
    json_object_object_add(obj.get(), "committed", json_object_new_int64(probe.committed()));
    json_object_object_add(obj.get(), "first", probe_window_json(probe.first()));
    json_object_object_add(obj.get(), "suffix", probe_window_json(probe.suffix()));
    json_object_object_add(obj.get(), "final", probe_window_json(probe.final()));
    json_object* top = nullptr;
    if (probe.top()) {
        top = json_object_new_array_ext(2);
        for (const auto& item : *probe.top()) {
            auto* score = json_object_new_array_ext(2);
            json_object_array_add(score, json_object_new_int(item.id));
            json_object_array_add(score, json_object_new_double(item.score));
            json_object_array_add(top, score);
        }
    }
    json_object_object_add(obj.get(), "top", top);
    return obj;
}
#endif

void print_json(const Json& result) {
    std::cout << json_object_to_json_string_ext(result.get(), JSON_C_TO_STRING_PLAIN) << '\n';
    if (!std::cout) fail("stdout write failed");
}

int run(int argc, char** argv) {
    Options o = parse(argc, argv);
    if (o.seen.count("--help")) return 0;
    const bool session_requested = o.config.session_cache_bytes != 0;
#ifdef INFER_DIAGNOSTIC
    const bool isolated = true;
#else
    const bool isolated = !o.study_file.empty() || session_requested;
#endif
#ifdef INFER_DIAGNOSTIC
    const bool check_overrides = isolated;
#else
    const bool check_overrides = isolated || o.config.auto_expert_slots;
#endif
    if (check_overrides) {
        // Own-only SDK builds inject defaults before main, but never record user-supplied values.
        const auto& injected = strata::prefill::own_only_recorded();
        for (char** entry = environ; *entry; ++entry) {
            const std::string_view variable(*entry);
            if (!variable.starts_with("STRATA_")) continue;
            const auto eq = variable.find('=');
            if (eq == std::string_view::npos || variable.substr(eq) != "=1" ||
                std::find(injected.begin(), injected.end(), variable.substr(0, eq)) == injected.end())
                fail(session_requested ? "session requests disallow STRATA_ environment overrides"
                                       : "diagnostics, study and auto expert slots disallow STRATA_ environment overrides");
        }
    }
    if (isolated) {
        if (::setenv("STRATA_VHEAD_BITPLANE", "0", 1) != 0) fail("cannot pin full-logit projection");
    }
#ifndef INFER_DIAGNOSTIC
    if ((isolated || o.config.batched_prefill) && ::setenv("STRATA_PREFILL_CPU_SHARE", "0", 1) != 0)
        fail("cannot pin prefill CPU share");
#endif
    Json batch(nullptr, json_object_put);
    std::string single;
#ifdef INFER_SESSION_CLI
    std::vector<infer::SessionRequest> session_batch;
    if (session_requested) {
        session_batch = infer::session_requests(read_session_file(o.requests_file));
        if (o.config.session_probe) {
            if (session_batch.size() > infer::session_probe_max_requests)
                fail("--session-probe batch exceeds 8 requests");
            for (const auto& row : session_batch) infer::validate_session_probe_request(row);
        } else if (o.config.session_first && std::ranges::any_of(session_batch, [](const auto& row) {
                using enum infer::SessionOp;
                return row.op != save && row.op != reuse && row.op != reset;
            }))
            fail("--session-first accepts only save, reuse and reset requests");
    } else
#endif
    if (o.seen.count("--requests-file")) batch = requests(o.requests_file, o.tokenize);
    else if (o.seen.count("--prompt")) single = o.prompt;
    else if (o.seen.count("--prompt-file")) single = read_file(o.prompt_file);
    else single = read_stream(std::cin);
    if (!session_requested && !batch && single.empty() && !o.tokenize) fail("prompt must not be empty");

    size_t count = batch ? json_object_array_length(batch.get()) : 1;
#ifdef INFER_SESSION_CLI
    if (session_requested) count = session_batch.size();
#endif
#ifndef INFER_DIAGNOSTIC
    const bool study_requested = !o.study_file.empty();
    // Match the request and panel-pick limits enforced by StudyFile.
    if (study_requested && count > 32) fail("study batch exceeds request limit");
#endif
    infer::Tokenizer tokenizer(o.config.pack);
    auto prompt_at = [&](size_t i) -> std::string_view {
        return batch ? request_prompt(json_object_array_get_idx(batch.get(), i)) : std::string_view(single);
    };
    if (o.tokenize) {
        // Validate the entire batch before output, retaining only bounded token IDs.
        constexpr size_t batch_token_limit = 4 * static_cast<size_t>(infer::max_context);
        std::vector<std::vector<std::int32_t>> encoded;
        size_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            auto ids = tokenizer.encode(prompt_at(i), o.raw);
            if (ids.size() >= static_cast<size_t>(o.config.context)) fail("prompt does not fit context");
            if (ids.size() > batch_token_limit - total) fail("tokenize batch exceeds total token limit");
            total += ids.size();
            encoded.push_back(std::move(ids));
        }
        for (const auto& ids : encoded) print_json(output_json(ids, tokenizer.decode(ids), nullptr, 0));
        return 0;
    }
    // Validate every request before acquiring a GPU or loading model weights. Do not retain batch token vectors.
    std::vector<std::int32_t> single_ids;
#ifdef INFER_DIAGNOSTIC
    size_t remaining_rows = 8192;
#else
    int remaining_picks = 8192;
#endif
#ifdef INFER_SESSION_CLI
    size_t minimum_input = 0;
#endif
    for (size_t i = 0; i < count; ++i) {
#ifdef INFER_SESSION_CLI
        if (session_requested) {
            const auto& row = session_batch[i];
            const bool raw = session_raw(row.op);
            const auto ids = tokenizer.encode(row.prompt, raw);
            if (o.config.session_probe) infer::validate_session_probe_prompt(ids.size());
            // Continuations must fit even if all earlier requests stopped immediately.
            // Runtime checks the actual cursor (including emitted tokens) at generation.
            minimum_input = (raw ? minimum_input : 0) + ids.size();
            if (ids.empty() || minimum_input >= static_cast<size_t>(o.config.context))
                fail("session prompt does not fit context");
            if (static_cast<size_t>(row.cut) >= ids.size()) fail("session cut must leave a nonempty suffix");
            continue;
        }
#endif
        auto ids = tokenizer.encode(prompt_at(i), o.raw);
        if (ids.empty() || ids.size() >= static_cast<size_t>(o.config.context)) fail("prompt does not fit context");
#ifdef INFER_DIAGNOSTIC
        const size_t rows = ids.size() + request_limit(json_object_array_get_idx(batch.get(), i));
        if (rows > remaining_rows) fail("diagnostic batch exceeds head capture limit");
        remaining_rows -= rows;
#else
        if (study_requested) {
            const int picks = std::min(request_limit(json_object_array_get_idx(batch.get(), i)),
                                       o.config.context - static_cast<int>(ids.size()));
            if (picks > remaining_picks) fail("study batch exceeds pick limit");
            remaining_picks -= picks;
        }
#endif
        if (!batch) single_ids = std::move(ids);
    }
    if (o.guarded) grant('R');
    cuda_check(cudaSetDevice(0));
    cuda_check(cudaFree(nullptr));
    if (o.guarded) grant('G');
    {
        std::optional<infer::BoundaryFile> boundary;
        if (!o.boundary_file.empty()) boundary.emplace(o.boundary_file, o.boundary_id);
#ifdef INFER_DIAGNOSTIC
        infer::HeadFile head(o.boundary_file + ".head", o.boundary_id);
        auto* numerical = &head;
#else
        infer::HeadObserver* numerical = nullptr;
#endif
#ifndef INFER_DIAGNOSTIC
        std::optional<infer::StudyFile> study;
        if (!o.study_file.empty()) study.emplace(o.study_file, o.study_id);
#endif
        Session runtime(o.config);
#ifdef INFER_SESSION_CLI
        auto probe = o.config.session_probe ? std::make_unique<infer::SessionProbe>() : nullptr;
#endif
        for (size_t i = 0; i < count; ++i) {
#ifdef INFER_SESSION_CLI
            if (session_requested) {
                const auto& row = session_batch[i];
                const auto ids = tokenizer.encode(row.prompt, session_raw(row.op));
                const auto session = runtime.generate_session(row, ids, probe.get());
                auto result = output_json(session.completion.ids, tokenizer.decode(session.completion.ids),
                                          &session.completion, ids.size());
                json_object_object_add(result.get(), "session", session_json(row.op, session, o.config).release());
                if (probe) json_object_object_add(result.get(), "probe", probe_json(*probe).release());
                print_json(result);
                continue;
            }
#endif
            auto ids = batch ? tokenizer.encode(prompt_at(i), o.raw) : std::move(single_ids);
            int limit = batch ? request_limit(json_object_array_get_idx(batch.get(), i)) : o.max_tokens;
#ifdef INFER_DIAGNOSTIC
            auto completion = runtime.generate(ids, limit, boundary ? &*boundary : nullptr, numerical);
#else
            auto completion = runtime.generate(ids, limit, boundary ? &*boundary : nullptr, numerical,
                                               study ? &*study : nullptr);
#endif
            std::string text = tokenizer.decode(completion.ids);
            if (o.json || batch) print_json(output_json(completion.ids, text, &completion, ids.size()));
            else { std::cout << text; if (!std::cout) fail("stdout write failed"); }
        }
        std::cout.flush();
        if (!std::cout) fail("stdout flush failed");
#ifdef INFER_DIAGNOSTIC
        head.close();
#endif
        if (boundary) boundary->close();
#ifndef INFER_DIAGNOSTIC
        if (study) study->close();
#endif
        if (o.guarded) grant('D');
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::cerr << program << ": " << e.what() << '\n'; return 1; }
}
