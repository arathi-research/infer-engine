#include "canary_protocol.hpp"
#include "generation.hpp"

#include <cerrno>
#include <cstdio>
#include <source_location>
#include <stdexcept>
#include <system_error>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace infer;
namespace wire = canary;

void require(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("canary test failed at line " + std::to_string(where.line()));
}

template <class F>
void rejects(F fn, std::source_location where = std::source_location::current()) {
    try { fn(); }
    catch (const std::runtime_error&) { return; }
    require(false, where);
}

class Pipe {
public:
    Pipe() { require(::pipe(fds_) == 0); }
    ~Pipe() { close_read(); close_write(); }
    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;
    int read_fd() const { return fds_[0]; }
    int write_fd() const { return fds_[1]; }
    void close_read() { if (fds_[0] >= 0) ::close(std::exchange(fds_[0], -1)); }
    void close_write() { if (fds_[1] >= 0) ::close(std::exchange(fds_[1], -1)); }

private:
    int fds_[2];
};

// Larger than the input buffer and pipe capacity, so the reader has to
// assemble the frame over multiple reads without a timing dependency.
class Writer {
public:
    explicit Writer(std::string_view text) : pid_(::fork()) {
        require(pid_ >= 0);
        if (pid_ == 0) {
            pipe.close_read();
            try {
                wire::write_line(pipe.write_fd(), text);
                _exit(0);
            } catch (const std::system_error& e) { _exit(e.code().value() == EPIPE ? 0 : 1); }
            catch (...) { _exit(1); }
        }
        pipe.close_write();
    }
    ~Writer() { if (pid_ > 0) (void)join(); }
    int join() {
        pipe.close_read();
        int status = -1;
        pid_t waited;
        do { waited = ::waitpid(pid_, &status, 0); } while (waited < 0 && errno == EINTR);
        pid_ = -1;
        return waited > 0 ? status : -1;
    }

    Pipe pipe;

private:
    pid_t pid_;
};

void fragmented_and_bounds() {
    const std::string first = R"({"ids":[0,248319],"max_tokens":8192})";
    std::string padded = first;
    padded.resize(wire::max_frame, ' ');
    {
        const auto text = padded + "\n" + R"({"max_\u0074okens":1,"\u0069ds":[7]})" + "\n";
        Writer writer(text);
        wire::Input input(writer.pipe.read_fd());
        wire::Request request;
        require(input.next(request) == wire::Frame::request && request.max_tokens == 8192 &&
                request.ids == std::vector<std::int32_t>({0, 248319}));
        require(input.next(request) == wire::Frame::request && request.max_tokens == 1 &&
                request.ids == std::vector<std::int32_t>({7}));
        require(input.next(request) == wire::Frame::eof && writer.join() == 0);
    }
    {
        Writer writer(padded + " \n");
        wire::Input input(writer.pipe.read_fd());
        wire::Request request;
        rejects([&] { input.next(request); });
        require(writer.join() == 0);
    }
    std::string prompt = "{\"ids\":[0";
    for (int i = 1; i < max_context - wire::max_output; ++i) prompt += ",0";
    const auto text = prompt + "],\"max_tokens\":8192}\n" + prompt + ",0],\"max_tokens\":8192}\n";
    Writer writer(text);
    wire::Input input(writer.pipe.read_fd());
    wire::Request request;
    require(input.next(request) == wire::Frame::request && request.ids.size() == max_context - wire::max_output &&
            request.max_tokens == wire::max_output);
    rejects([&] { input.next(request); });
    require(writer.join() == 0);
}

void malformed() {
    for (const std::string_view frame : {
             "\n", "[]\n", "D\n", "{\"ids\":[],\"max_tokens\":1}\n", "{\"ids\":[0]}\n",
             "{\"ids\":[-1],\"max_tokens\":1}\n", "{\"ids\":[248320],\"max_tokens\":1}\n",
             "{\"ids\":[1.0],\"max_tokens\":1}\n", "{\"ids\":[true],\"max_tokens\":1}\n",
             "{\"ids\":[01],\"max_tokens\":1}\n", "{\"ids\":[0,],\"max_tokens\":1}\n",
             "{\"ids\":[0],\"max_tokens\":0}\n", "{\"ids\":[0],\"max_tokens\":8193}\n",
             "{\"ids\":[0],\"max_tokens\":9999999999999999999}\n", "{\"ids\":[0],\"max_tokens\":1e0}\n",
             "{\"ids\":[0],\"max_tokens\":1,\"other\":1}\n", "{\"ids\":[0],\"\\u0069ds\":[2]}\n",
             "{\"max_tokens\":1,\"max_tokens\":2}\n", "{\"ids\":[0],\"max_tokens\":1} {}\n",
             "{\"ids\":[0],\"max_tokens\":1}", "{\"ids\":[0],\"max_tokens\":1,}\n",
         }) {
        Pipe pipes;
        wire::write_line(pipes.write_fd(), frame);
        pipes.close_write();
        wire::Input input(pipes.read_fd());
        wire::Request request;
        rejects([&] { input.next(request); });
    }
}

void guard_frames() {
    Pipe parent, child;
    wire::write_line(parent.write_fd(), "RG{\"ids\":[0],\"max_tokens\":1}\nD\nD");
    parent.close_write();
    wire::Input input(parent.read_fd(), true);
    input.grant(child.write_fd(), 'R');
    input.grant(child.write_fd(), 'G');
    wire::Request request;
    require(input.next(request) == wire::Frame::request && request.ids == std::vector<std::int32_t>({0}));
    require(input.next(request) == wire::Frame::drain);
    input.grant(child.write_fd(), 'D');
    child.close_write();
    char markers[4];
    require(::read(child.read_fd(), markers, sizeof(markers)) == 3 && std::string_view(markers, 3) == "RGD");
    require(input.next(request) == wire::Frame::eof);

    Pipe bad;
    wire::write_line(bad.write_fd(), "XD \n");
    bad.close_write();
    wire::Input invalid(bad.read_fd(), true);
    Pipe output;
    rejects([&] { invalid.grant(output.write_fd(), 'R'); });
    rejects([&] { invalid.next(request); });
}

struct Session {
    int windows = 0;
    std::int64_t cursor = 0;
    int running_sum = 0;
    bool signal_during_window = false;
    bool waited = false;

    void wait() { waited = true; }
    std::size_t run(std::span<const std::int32_t> tokens, std::int64_t pos, std::span<std::int32_t> out) {
        require(pos == cursor);
        for (std::size_t i = 0; i != tokens.size(); ++i) {
            running_sum += tokens[i];
            out[i] = running_sum;
        }
        cursor += tokens.size();
        ++windows;
        waited = false;
        if (signal_during_window) require(::kill(::getpid(), SIGUSR1) == 0);
        return tokens.size();
    }
    void fence(const Completion&, const GenerationProgress&) {
        require(waited);
        cursor = 0;
        running_sum = 0;
    }
};

void cancellations(const wire::Signals& signals) {
    Pipe pipe;
    wire::Input input(pipe.read_fd());
    wire::Request request;
    Session session;
    bool failed = false;
    std::vector<std::int32_t> visible;
    struct Output {
        const wire::Signals& signals;
        std::vector<std::int32_t>& visible;
        bool signal_during_emit = false;
        bool cancelled() const { return signals.cancelled(); }
        void token(Completion&, std::int32_t id) const {
            visible.push_back(id);
            if (signal_during_emit) require(::kill(::getpid(), SIGUSR1) == 0);
        }
    } output{signals, visible};
    const auto generate = [&] {
        require(input.next(request) == wire::Frame::request);
        return generation_detail::run_session(request.ids, request.max_tokens, max_context,
                                              failed, session, false, output);
    };
    wire::write_line(pipe.write_fd(), "{\"ids\":[1],\"max_tokens\":2}\n");
    require(::kill(::getpid(), SIGUSR1) == 0); // Full frame sent, reader has seen no bytes.
    require(generate().finish_reason == "cancelled" && session.windows == 0 && visible.empty());

    session.signal_during_window = true;
    wire::write_line(pipe.write_fd(), "{\"ids\":[1,1,1,1,1,1,1,1,1,1],\"max_tokens\":2}\n");
    require(generate().finish_reason == "cancelled" && session.windows == 1 && visible.empty());
    session.signal_during_window = false;

    output.signal_during_emit = true;
    wire::write_line(pipe.write_fd(), "{\"ids\":[2,1],\"max_tokens\":2}\n");
    require(generate().finish_reason == "cancelled" && session.windows == 2 &&
            visible == std::vector<std::int32_t>({3}));
    output.signal_during_emit = false;

    wire::write_line(pipe.write_fd(), "{\"ids\":[7],\"max_tokens\":2}\n");
    require(generate().finish_reason == "length" && session.windows == 4 &&
            visible == std::vector<std::int32_t>({3, 7, 14}));
    require(!failed && !signals.cancelled());
}

void output_frames() {
    Pipe pipe;
    wire::write_token(pipe.write_fd(), vocabulary_size - 1);
    Completion result;
    result.finish_reason = "stop";
    result.stop_id = end_of_turn;
    wire::write_finish(pipe.write_fd(), result);
    result.stop_id = -1;
    result.finish_reason = "cancelled";
    wire::write_finish(pipe.write_fd(), result);
    result.finish_reason = "length";
    wire::write_finish(pipe.write_fd(), result);
    pipe.close_write();
    std::string text;
    char buf[64];
    ssize_t n;
    while ((n = ::read(pipe.read_fd(), buf, sizeof(buf))) > 0) text.append(buf, static_cast<std::size_t>(n));
    require(n == 0 && text == "{\"id\":248319}\n{\"finish\":\"stop\",\"stop_id\":248046}\n"
                              "{\"finish\":\"cancelled\",\"stop_id\":null}\n{\"finish\":\"length\",\"stop_id\":null}\n");
    Pipe broken;
    broken.close_read();
    rejects([&] { wire::write_token(broken.write_fd(), 0); });
}
} // namespace

int main() {
    try {
        const wire::Signals signals;
        fragmented_and_bounds();
        malformed();
        guard_frames();
        cancellations(signals);
        output_frames();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
