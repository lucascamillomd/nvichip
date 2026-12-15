// Host-only regression tests for the FASTQ decoder and paired stream validation.
#include "nvichip/fastq_reader.hpp"

#include <zlib.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
namespace fs = std::filesystem;
using namespace nvichip;
using std::string;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Inputs {
    fs::path dir;
    Inputs() {
        string pattern = (fs::temp_directory_path() / "nvichip-fastq-XXXXXX").string();
        check(mkdtemp(pattern.data()), "cannot create FASTQ test directory");
        dir = pattern;
    }
    ~Inputs() {
        std::error_code err;
        fs::remove_all(dir, err);
    }

    string write(const string& name, const string& contents, const char* gzip_mode = nullptr) const {
        string path = (dir / name).string();
        if (gzip_mode) {
            gzFile gz = gzopen(path.c_str(), gzip_mode);
            check(gz, "cannot create gzip fixture");
            int n = gzwrite(gz, contents.data(), static_cast<unsigned>(contents.size()));
            check(gzclose(gz) == Z_OK && n == static_cast<int>(contents.size()), "gzip write failed");
        } else {
            std::ofstream f(path, std::ios::binary);
            check(static_cast<bool>(f << contents), "FASTQ write failed");
        }
        return path;
    }
};

template<typename F>
void expect_error(F read, std::string_view contains) {
    try {
        read();
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(contains) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected error containing " + string(contains));
}

string record(const string& name, const string& seq = "ACGT", const string& qual = "IIII") {
    return "@" + name + "\n" + seq + "\n+\n" + qual + "\n";
}

void test_encoding(const Inputs& in) {
    const string symbols = "AaCcGgTtNnRYSWKMBDHVryswkmbdhv.";
    string data;
    for (int n : {1, 31, 32, 33, 64, 75, 151, 512}) {
        string seq, qual;
        for (int j = 0; j < n; ++j) {
            seq += symbols[j % symbols.size()];
            qual += static_cast<char>(33 + j % 94);
        }
        data += record("r" + std::to_string(n) + "\tcomment", seq, qual);
    }
    ReadBatch b;
    FastqReader reader({in.write("encoded", data)}, 11, 3, true);
    check(reader.next_batch(b, 20) == 8 && reader.eof(), "wrong encoded read count");
    size_t cursor = 0;
    for (size_t i = 0; i < b.count; ++i) {
        check(b.offsets[i] == cursor && b.names[i] == "r" + std::to_string(b.lengths[i]), "offset/name");
        int sum = 0;
        for (int j = 0; j < b.lengths[i]; ++j, ++cursor) {
            if (j % 94 >= 15) sum += j % 94;
            const size_t index = j % symbols.size();
            check(b.seq[cursor] == (index < 8 ? index / 2 : 4), "incorrect base encoding");
            check(b.pen[cursor] == 3 + 8 * std::min(j % 94, 40) / 40, "incorrect quality penalty");
            check(b.raw_seqs[i][j] == symbols[index] && b.raw_quals[i][j] == 33 + j % 94, "raw read changed");
        }
        check(b.quality_sums.at(i) == sum, "Phred quality sum or partial vector tail");
    }
    check(cursor == b.seq.size() && cursor == b.pen.size(), "incorrect flat buffer size");
    check(!reader.next_batch(b, 8) && b.seq.empty() && b.names.empty(), "stale data after EOF");
}

void test_boundaries(const Inputs& in) {
    const auto a = in.write("a", "@a\r\nG\r\n+a\r\n!");
    const auto b = in.write("b", record("b"), "wb");
    in.write("b", record("c"), "ab");
    ReadBatch batch;
    FastqReader reader({a, in.write("empty", ""), b}, 6, 2, true);
    check(reader.next_batch(batch, 2) == 2 && batch.names[0] == "a" && batch.names[1] == "b",
          "incorrect multi-file decoding");
    check(batch.pen[0] == 2 && batch.pen[1] == 6, "incorrect default penalties");
    check(reader.next_batch(batch, 2) == 1 && batch.names[0] == "c", "gzip member dropped");

    // Split the CR and LF of a record across the 4 MiB decoder buffer.
    const string first = record("a");
    const string split = first + "@b " + string((4 << 20) - first.size() - 4, 'x') + "\r\nG\n+\nI\n";
    FastqReader large({in.write("boundary", split)}, 6, 2, true);
    check(large.next_batch(batch, 10) == 2 && batch.names[1] == "b", "record lost at refill");
    FastqReader compressed({in.write("boundary.gz", split, "wb")}, 6, 2, true);
    check(compressed.next_batch(batch, 10) == 2 && batch.names[1] == "b", "gzip record lost at refill");
    fs::resize_file(b, fs::file_size(b) - 3);
    expect_error([&] { FastqReader({b}).next_batch(batch, 8); }, "truncated gzip member");
    const auto junk = in.write("junk", record("ok"), "wb");
    std::ofstream(junk, std::ios::app | std::ios::binary) << "broken member";
    expect_error([&] { FastqReader({junk}).next_batch(batch, 8); }, junk);
}

void test_parallel_members(const Inputs& in) {
    // Stored members exercise the parallel path even on a highly compressible
    // fixture. Member boundaries deliberately split lines and whole records.
    const auto line = record("member", string(50, 'A'), string(50, 'I'));
    string raw;
    constexpr int records = 45000;
    for (int i = 0; i < records; ++i) raw += line;
    string path;
    for (size_t i = 0; i < raw.size(); i += 92041)
        path = in.write("multi.gz", raw.substr(i, 92041), i ? "ab0" : "wb0");

    FastqReader serial({path}, 6, 2, true, 1), parallel({path}, 6, 2, true, 4);
    ReadBatch a, b;
    int seen = 0;
    while (serial.next_batch(a, 7123)) {
        check(parallel.next_batch(b, 7123) == a.count, "parallel member count");
        check(a.seq == b.seq && a.pen == b.pen && a.quality_sums == b.quality_sums &&
              a.raw_seqs == b.raw_seqs && a.names == b.names && a.offsets == b.offsets,
              "parallel and serial decoders disagreed");
        seen += b.count;
    }
    check(seen == records && !parallel.next_batch(b, 7123), "parallel end-of-stream");
    fs::resize_file(path, fs::file_size(path) - 3);
    expect_error([&] { FastqReader({path}, 6, 2, false, 4).next_batch(a, records+1); }, "truncated gzip");
}

void test_bulk_records_and_options(const Inputs& in) {
    string path;
    for (int part = 0; part < 24; ++part) {
        string data;
        for (int i = 0; i < 951 + part; ++i) {
            const int n = 41 + (i % 55);
            data += record("r", string(n, "ACGT"[part % 4]), string(n, char(33 + i % 57)));
        }
        path = in.write("bulk.gz", data, part ? "ab0" : "wb0");
    }
    ReadOptions opts;
    opts.trim5 = 3;
    opts.trim3 = 4;
    FastqReader serial({path}, 6, 2, false, 1, opts), parallel({path}, 6, 2, false, 4, opts);
    ReadBatch a, b;
    for (unsigned limit : {20000, 60000, 1}) {
        check(serial.next_batch(a, limit) == parallel.next_batch(b, limit), "bulk record count");
        check(a.seq == b.seq && a.pen == b.pen && a.lengths == b.lengths &&
              a.quality_sums == b.quality_sums && a.offsets == b.offsets, "bulk encoding changed a record");
    }
    AlignConfig cfg;
    cfg.batch_size = 2;
    cfg.emit_sam = true;
    cfg.input.skip = 2;
    cfg.input.upto = 1;
    cfg.input.trim5 = cfg.input.trim3 = 1;
    cfg.input.phred64 = cfg.input.ignore_quals = true;
    auto text = record("skip1", "ACGT", "@@@@") + record("skip2", "ACGT", "@@@@") +
                record("kept", "ACGT", "@Ah@") + record("later", "ACGT", "!!!!");
    auto f = in.write("phred64", text);
    FastqPipeline input(cfg, {f}, {f});
    double t = 0;
    const auto* batch = input.next(t);
    check(batch && batch->first.count == 1 && batch->second.count == 1, "skip/upto pair count");
    for (const auto* read : {&batch->first, &batch->second}) {
        check(read->names[0] == "kept" && read->raw_seqs[0] == "CG" &&
              read->raw_quals[0] == "\"I", "trimmed Phred+64 output");
        check(read->quality_sums[0] == 40 && read->pen[0] == 6 && read->pen[1] == 6,
              "ignore-quals must preserve duplicate ranking");
    }
    check(!input.next(t), "read beyond --upto");
    expect_error([&] { FastqReader({f}, 6, 2, false, 1, cfg.input).next_batch(a, 4); }, "quality");
    cfg.input.trim3 = 3;
    expect_error([&] { FastqReader({f}, 6, 2, false, 1, cfg.input).next_batch(a, 1); }, "entire read");
}

void test_invalid(const Inputs& in) {
    ReadBatch batch;
    for (const string& bad : {
             string("r\nAC\n+\nII\n"), string("@r\nAC\n!\nII\n"), string("@r\nAC\n+\n"),
             string("@r\nAC\n+"), record("empty", "", ""), record("short", "AC", "I"),
             record("long", "AC", "III"), record("invalid", "AC7T"), record("invalid", "ACGT", "II I"),
             record("excess", string(513, 'A'), string(513, 'I')),
             record("invalid", string(33, 'G') + '\x0e', string(34, 'I')),
             record("invalid", string(65, 'A'), string(64, 'I') + '\x7f')
         }) {
        auto f = in.write("bad", record("ok") + bad);
        auto g = in.write("next", record("next"));
        for (bool raw : {false, true})
            expect_error([&] { FastqReader({f, g}, 6, 2, raw).next_batch(batch, 8); }, "FASTQ record 2");
    }
}

void test_pipeline(const Inputs& in) {
    AlignConfig cfg;
    cfg.batch_size = 1;
    cfg.emit_sam = true;
    const auto good = in.write("pipeline", record("a") + record("b") + record("c") + record("d"));
    // An early return (e.g. failed index load) must unblock the producer.
    { FastqPipeline unopened(cfg, {good}); }
    double elapsed = 0;
    FastqPipeline stream(cfg, {good});
    for (const auto& name : {"a", "b", "c", "d"}) {
        const auto* b = stream.next(elapsed);
        check(b && b->first.names.front() == name, "incorrect prefetch order");
    }
    check(!stream.next(elapsed) && !stream.next(elapsed), "pipeline EOF");
    const auto bad = in.write("pipe-bad", record("a") + record("b") + "@c\nAC");
    FastqPipeline broken(cfg, {bad});
    check(broken.next(elapsed) && broken.next(elapsed), "error discarded earlier complete batches");
    expect_error([&] { broken.next(elapsed); }, "truncated record");
}

void test_pairs(const Inputs& in) {
    const auto r1 = in.write("r1", record("a/1 desc") + record("b 1:N:0:0"));
    const auto r2 = in.write("r2", record("a/2") + record("b 2:N:0:0"), "wb");
    ReadBatch a, b;
    PairedFastqReader reader({r1}, {r2}, 6, 2, true);
    for (auto name : {"a", "b"})
        check(reader.next_batch(a, b, 1) == 1 && a.names == b.names && a.names[0] == name, "paired names");
    check(!reader.next_batch(a, b, 1), "extra pairs");
    auto read = [&](std::vector<string> l, std::vector<string> r) {
        PairedFastqReader(l, r).next_batch(a, b, 20);
    };
    const auto fewer = in.write("fewer", record("a"));
    const auto empty = in.write("empty", "");
    const auto wrong = in.write("wrong", record("b") + record("a"));
    const auto invalid = in.write("invalid", "@broken\n");
    expect_error([&] { read({r1}, {wrong}); }, "names");
    expect_error([&] { read({r1}, {fewer}); }, "count mismatch");
    expect_error([&] { read({r2}, {r1}); }, "wrong mate");
    const auto swapped = in.write("swapped", record("a 2:N:0:0"));
    expect_error([&] {
        PairedFastqReader({swapped}, {fewer}, 6, 2, false, 2, {.check_mate_tags = true}).next_batch(a, b, 2);
    }, "Illumina mate");
    expect_error([&] { read({r1}, {invalid}); }, "truncated");
    expect_error([&] { read({invalid}, {r2}); }, "truncated");
    expect_error([&] { read({r1, empty}, {empty, r2}); }, "per-file");
    const auto late = in.write("late", record("a") + record("c"));
    PairedFastqReader mismatch({r1}, {late});
    check(mismatch.next_batch(a, b, 1) == 1, "first pair not returned");
    expect_error([&] { mismatch.next_batch(a, b, 1); }, "pair 2");
}

void test_interleaved(const Inputs& in) {
    ReadBatch a, b;
    const auto path = in.write("interleaved", record("x/1 desc") + record("x/2", "TT", "I#") +
                               record("y 1:N:0:0") + record("y 2:N:0:0"));
    FastqReader input({path}, 6, 2, true);
    check(input.next_interleaved(a, b, 1) == 1 && a.names == b.names && a.names[0] == "x" &&
          a.raw_seqs[0] == "ACGT" && b.raw_seqs[0] == "TT" && b.raw_quals[0] == "I#", "interleaved data");
    check(input.next_interleaved(a, b, 3) == 1 && a.names == b.names && b.names[0] == "y", "last pair");
    check(!input.next_interleaved(a, b, 1) && !b.count, "interleaved EOF");
    auto read = [&](const string& data) {
        FastqReader({in.write("bad-interleaved", data)}).next_interleaved(a, b, 10);
    };
    expect_error([&] { read(record("x/1")); }, "missing mate");
    expect_error([&] { read(record("x/1") + record("x/1")); }, "wrong mate");
    expect_error([&] { read(record("x/1") + record("y/2")); }, "names");
}

void test_replay(const Inputs& in) {
    const auto first = record("one/1 1:N:0:ACGT");
    const auto last = record("three/1 1:N:0:TGCA");
    const auto a = in.write("replay-a", record("skip") + first);
    const auto b = in.write("replay-b", record("two") + last, "wb");
    ReadOptions options;
    options.skip = 1;
    options.trim5 = 1;
    FastqReader reader({a, b}, 6, 2, false, 2, options);
    std::unique_ptr<FILE, decltype(&std::fclose)> out(std::tmpfile(), std::fclose);
    check(bool(out), "cannot open replay buffer");
    const uint32_t zero[] = {0}, two[] = {2}, missing[] = {3};
    check(reader.copy_selected(zero, out.get()) == std::vector<string>{"one"}, "skipped replay offset");
    check(reader.copy_selected(two, out.get()) == std::vector<string>{"three"}, "replay across lanes");
    expect_error([&] { reader.copy_selected(two, out.get()); }, "order");
    expect_error([&] { reader.copy_selected(missing, out.get()); }, "ended");
    std::rewind(out.get());
    char data[256];
    const auto n = std::fread(data, 1, sizeof(data), out.get());
    check(string(data, n) == first + last, "replay lost FASTQ comments or applied trimming early");
}
} // namespace

int main() {
    try {
        Inputs in;
        test_encoding(in);
        test_boundaries(in);
        test_parallel_members(in);
        test_bulk_records_and_options(in);
        test_invalid(in);
        test_pipeline(in);
        test_pairs(in);
        test_interleaved(in);
        test_replay(in);
        std::cout << "[PASS] FASTQ decoding, file integrity and paired reads\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] FASTQ: " << e.what() << '\n';
        return 1;
    }
}
