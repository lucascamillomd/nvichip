#include "fastp.hpp"

#include <stdexcept>

#if __has_include(<nlohmann/json.hpp>)
#include <nlohmann/json.hpp>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

namespace nvichip {
namespace {

struct Fd {
    int fd = -1;
    Fd() = default;
    explicit Fd(const char* name) : fd(memfd_create(name, MFD_CLOEXEC)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), name);
    }
    Fd(Fd&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    Fd(const Fd&) = delete;
    ~Fd() { reset(); }
    void reset() { if (fd >= 0) close(std::exchange(fd, -1)); }
    std::string path() const { return "/proc/self/fd/" + std::to_string(fd); }
};

struct Pipe {
    Fd input, output;
    Pipe() {
        int fds[2];
        if (pipe2(fds, O_CLOEXEC) < 0) throw std::system_error(errno, std::generic_category(), "fastp pipe");
        input.fd = fds[0];
        output.fd = fds[1];
    }
};

struct Process {
    pid_t pid = -1;
    void start(std::vector<std::string>& args, int out, int report, int html, int unpaired) {
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        int err = posix_spawn_file_actions_init(&actions);
        if (err) throw std::system_error(err, std::generic_category(), "fastp spawn");
        // dup2(fd, fd) in a spawn action clears close-on-exec in the child only.
        for (int fd : {report, html, unpaired})
            if (!err && fd >= 0) err = posix_spawn_file_actions_adddup2(&actions, fd, fd);
        if (!err) err = posix_spawn_file_actions_adddup2(&actions, out, STDOUT_FILENO);
        pid_t child;
        if (!err) err = posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        if (err) throw std::system_error(err, std::generic_category(), "Cannot start fastp");
        pid = child;
    }
    void stop() noexcept { if (pid > 0) kill(pid, SIGKILL); }
    bool wait() noexcept {
        int status = 0;
        pid_t result;
        do { result = waitpid(pid, &status, 0); } while (result < 0 && errno == EINTR);
        pid = -1;
        return result > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    ~Process() { if (pid > 0) { stop(); wait(); } }
};

struct Counts {
    uint64_t reads = 0, bases = 0;
    void add(const ReadBatch& batch) {
        reads += batch.count;
        bases += batch.seq.size();
    }
    void check(const nlohmann::json& summary, const char* key) const {
        const auto& section = summary.at(key);
        if (section.at("total_reads") != reads || section.at("total_bases") != bases)
            throw std::runtime_error(std::string("fastp read or base count mismatch: ") + key);
    }
};

// fastp can discard malformed reads or unmatched mates without failing.
// Check the raw input concurrently, including records absent from stdout.
Counts validate_raw(const std::string& first, const std::string& second, const std::atomic_bool& stop) {
    ReadBatch a, b;
    Counts counts;
    if (second.empty()) {
        FastqReader input({first}, 6, 2, false, 2);
        while (!stop && input.next_batch(a, 65536)) counts.add(a);
    } else {
        PairedFastqReader input({first}, {second}, 6, 2, false, 4, {.check_mate_tags = true});
        while (!stop && input.next_batch(a, b, 65536)) {
            counts.add(a);
            counts.add(b);
        }
    }
    return counts;
}

std::vector<std::string> command(const FastpOptions& opt, const std::string& first,
                                 const std::string& second, const Fd& report, const Fd& html, const Fd& unpaired) {
    // Keep eight workers even for a smaller host CPU reservation. The worker
    // count determines which pairs contribute to the insert-size histogram.
    std::vector<std::string> args{opt.executable, "-i", first, "--stdout", "--thread", "8",
        "--compression", "1", "--qualified_quality_phred", "15", "--unqualified_percent_limit", "40",
        "--n_base_limit", "5", "--length_required", std::to_string(opt.min_length.value()),
        "--json", report.path(), "--html", html.path()};
    if (!second.empty()) args.insert(args.end(), {"-I", second, "--unpaired1", unpaired.path()});
    if (opt.front1) args.insert(args.end(), {"--trim_front1", std::to_string(*opt.front1),
                                             "--trim_front2", std::to_string(opt.front2.value())});
    if (opt.adapter == "none") args.push_back("--disable_adapter_trimming");
    else if (opt.adapter != "auto") {
        args.insert(args.end(), {"--adapter_sequence", opt.adapter});
        if (!opt.adapter2.empty()) args.insert(args.end(), {"--adapter_sequence_r2", opt.adapter2});
    } else if (!second.empty()) args.push_back("--detect_adapter_for_pe");
    const std::string_view poly_g = opt.poly_g.empty() ? std::string_view("auto") : std::string_view(opt.poly_g.front());
    if (poly_g == "on") args.push_back("--trim_poly_g");
    if (poly_g == "off") args.push_back("--disable_trim_poly_g");
    return args;
}

} // namespace

struct FastpStream::Impl {
    FastpOptions opt;
    AlignConfig config;
    Pipe data, singletons;
    Fd report{"fastp.json"}, html{"fastp.html"};
    Counts retained;
    std::atomic_bool stop{false};
    std::unique_ptr<FastqReader> reader;
    std::future<Counts> raw;
    std::future<uint64_t> discarded;
    Process child;

    Impl(const FastpOptions& options, const AlignConfig& cfg, std::string first, std::string second)
        : opt(options), config(cfg) {
        std::filesystem::create_directories(opt.report.parent_path());
        auto args = command(opt, first, second, report, html, singletons.output);
        child.start(args, data.output.fd, report.fd, html.fd, config.paired ? singletons.output.fd : -1);
        data.output.reset();
        singletons.output.reset();
        if (config.paired) discarded = std::async(std::launch::async, [input = std::move(singletons.input)]() mutable {
            FastqReader unpaired({input.path()});
            input.reset();
            uint64_t count = 0;
            ReadBatch batch;
            while (auto n = unpaired.next_batch(batch, 4096)) count += n;
            return count;
        });
        raw = std::async(std::launch::async, validate_raw, first, second, std::cref(stop));
    }
};

FastpStream::FastpStream(const FastpOptions& options, const AlignConfig& cfg,
                         const std::string& first, const std::string& second)
    : impl_(std::make_unique<Impl>(options, cfg, first, second)) {}

FastpStream::~FastpStream() { cancel(); }

void FastpStream::cancel() noexcept {
    impl_->stop = true;
    impl_->child.stop();
}

uint32_t FastpStream::read(ReadBatch& a, ReadBatch& b, uint32_t limit) {
    auto& s = *impl_;
    // Probe stdout on the producer thread so adapter detection overlaps index loading.
    if (!s.reader) {
        const auto& c = s.config;
        s.reader = std::make_unique<FastqReader>(std::vector{s.data.input.path()}, c.mismatch_max,
                                                  c.mismatch_min, c.emit_sam, 1, c.input);
        s.data.input.reset();
    }
    if (s.config.paired) {
        s.reader->next_interleaved(a, b, limit);
        s.retained.add(b);
    } else s.reader->next_batch(a, limit);
    s.retained.add(a);
    return a.count;
}

void FastpStream::finish() {
    auto& s = *impl_;
    if (!s.child.wait()) throw std::runtime_error("fastp failed during trimming");
    auto report = nlohmann::json::parse(std::ifstream(s.report.path()));
    const auto& summary = report.at("summary");
    if (summary.at("fastp_version") != "1.3.6") throw std::runtime_error("--fastp requires fastp 1.3.6");
    s.raw.get().check(summary, "before_filtering");
    s.retained.check(summary, "after_filtering");
    if (report.at("filtering_result").at("passed_filter_reads") != s.retained.reads)
        throw std::runtime_error("fastp passed read count mismatch");
    if (!report.at("duplication").at("rate").is_number() ||
        (s.config.paired && !report.at("insert_size").at("peak").is_number_integer()))
        throw std::runtime_error("Invalid fastp QC report");
    report["singletons_discarded"] = s.config.paired ? s.discarded.get() : 0;
    std::ofstream html(s.opt.html);
    html.exceptions(std::ios::badbit | std::ios::failbit);
    html << std::ifstream(s.html.path()).rdbuf();
    html.close();
    std::ofstream out(s.opt.report);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << report.dump(2) << '\n';
    out.close();
}

} // namespace nvichip

#else

namespace nvichip {
struct FastpStream::Impl {};
FastpStream::FastpStream(const FastpOptions&, const AlignConfig&, const std::string&, const std::string&) {
    throw std::runtime_error("--fastp requires a build with nlohmann-json3-dev");
}
FastpStream::~FastpStream() = default;
uint32_t FastpStream::read(ReadBatch&, ReadBatch&, uint32_t) { return 0; }
void FastpStream::finish() {}
void FastpStream::cancel() noexcept {}
} // namespace nvichip

#endif
