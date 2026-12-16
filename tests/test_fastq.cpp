// Host-only regression tests for the FASTQ decoder and paired stream validation.
#include "nvichip/fastq_reader.hpp"
#include "fastp.hpp"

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

string rc_seq(std::string_view s) {
    string out(s.size(), 'N');
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[s.size() - 1 - i];
        out[i] = c == 'A' ? 'T' : c == 'T' ? 'A' : c == 'C' ? 'G' : c == 'G' ? 'C' : 'N';
    }
    return out;
}

void test_native_trim(const Inputs& in) {
    const string ad1 = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCA";
    const string ad2 = "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT";
    const string frag50 = "ACGTACGTACGTACGTTGCATGCATGCATGCATGCAACGTTGCATGCTAA";
    const string frag40 = "TGCATGCATGCATGCATGCAACGTTGCATGCATGCATGCA";
    const string frag80 = frag50 + "CGATCGATCGATCGATCGATCGATCGATCG";

    // SE: explicit adapter, poly-G auto (@NS header), dimer, Q15/40%, >5 N, length filter
    string se_data;
    se_data += record("NS1:pass_trim", frag40 + ad1.substr(0, 20), string(60, 'I'));
    se_data += record("NS1:dimer", "AC" + ad1 + string(25, 'A'), string(60, 'I'));
    se_data += record("NS1:polyg", frag40 + string(20, 'G'), string(60, 'I'));
    se_data += record("NS1:too_short", frag40.substr(0, 30) + ad1.substr(0, 30), string(60, 'I'));
    se_data += record("NS1:lowq", frag50 + "ACGTACGTAC", string(25, '/') + string(35, '0'));
    se_data += record("NS1:passq", frag50 + "ACGTACGTAC", string(24, '/') + string(36, '0'));
    se_data += record("NS1:manyn", "NNNNNN" + frag50.substr(6) + "ACGTACGTAC", string(60, 'I'));
    se_data += record("NS1:passn", "NNNNN" + frag50.substr(5) + "ACGTACGTAC", string(60, 'I'));
    const auto se_path = in.write("trim_se.fq.gz", se_data, "wb");

    FastpOptions opt;
    opt.builtin = true;
    opt.adapter = ad1;
    opt.poly_g = "auto";
    opt.min_length = 35;
    opt.report = in.dir / "se.fastp.json";
    opt.html = in.dir / "se.fastp.html";
    AlignConfig cfg;
    cfg.emit_sam = true;
    cfg.threads = 2;

    {
        FastqPipeline pipe(cfg, {se_path}, {}, &opt);
        double io = 0;
        std::vector<string> kept_names, kept_seqs;
        while (const auto* b = pipe.next(io)) {
            for (uint32_t i = 0; i < b->first.count; ++i) {
                kept_names.push_back(b->first.names[i]);
                kept_seqs.push_back(b->first.raw_seqs[i]);
            }
        }
        check(kept_names.size() == 4, "native SE kept count");
        check(kept_names[0] == "NS1:pass_trim" && kept_seqs[0] == frag40, "native SE adapter trim");
        // frag40 ends in "...GCA", so fastp's 1-mismatch-per-8 poly-G scan reaches the G at index 37.
        check(kept_names[1] == "NS1:polyg" && kept_seqs[1] == frag40.substr(0, 37), "native SE poly-G auto trim");
        check(kept_names[2] == "NS1:passq" && kept_seqs[2].size() == 60, "native SE quality boundary");
        check(kept_names[3] == "NS1:passn" && kept_seqs[3].size() == 60, "native SE N-base boundary");
    }
    {
        std::ifstream jf(opt.report);
        string text((std::istreambuf_iterator<char>(jf)), {});
        check(text.find("\"trimmer\": \"nvichip\"") != string::npos, "native trimmer provenance");
        check(text.find("\"fastp_compat_version\": \"1.3.6\"") != string::npos, "fastp compat version");
        check(text.find("\"passed_filter_reads\": 4") != string::npos, "SE passed count");
        check(text.find("\"low_quality_reads\": 1") != string::npos, "SE lowq count");
        check(text.find("\"too_many_N_reads\": 1") != string::npos, "SE N count");
        check(text.find("\"adapter_dimer_reads\": 1") != string::npos, "SE dimer count");
        check(text.find("\"too_short_reads\": 1") != string::npos, "SE short count");
        check(fs::file_size(opt.html) > 0, "SE HTML report");
    }

    // PE: overlap read-through trimming, Mint-ChIP prefixes, insert_size peak=80, singleton count
    string pe1, pe2;
    for (int i = 0; i < 12; ++i) {
        // 80 bp insert, 60 bp reads -> overlap_len = 40 -> offset = +20, insert_size = 80
        pe1 += record("p" + std::to_string(i) + "/1", frag80.substr(0, 60), string(60, 'I'));
        pe2 += record("p" + std::to_string(i) + "/2", rc_seq(frag80.substr(20, 60)), string(60, 'I'));
    }
    // Short 45 bp insert read-through -> overlap trims 15 bp of adapter from both mates
    const string ins45 = frag50.substr(0, 45);
    pe1 += record("rt/1", ins45 + ad1.substr(0, 15), string(60, 'I'));
    pe2 += record("rt/2", rc_seq(ins45) + ad2.substr(0, 15), string(60, 'I'));
    // Singleton: R1 passes, R2 fails low quality
    pe1 += record("sing/1", frag80.substr(0, 60), string(60, 'I'));
    pe2 += record("sing/2", rc_seq(frag80.substr(20, 60)), string(60, '#'));

    const auto p1 = in.write("pe1.fq.gz", pe1, "wb");
    const auto p2 = in.write("pe2.fq.gz", pe2, "wb");
    FastpOptions pe_opt;
    pe_opt.builtin = true;
    pe_opt.adapter = ad1;
    pe_opt.adapter2 = ad2;
    pe_opt.poly_g = "off";
    pe_opt.min_length = 35;
    pe_opt.report = in.dir / "pe.fastp.json";
    pe_opt.html = in.dir / "pe.fastp.html";
    AlignConfig pe_cfg;
    pe_cfg.paired = true;
    pe_cfg.emit_sam = true;
    pe_cfg.threads = 2;

    {
        FastqPipeline pipe(pe_cfg, {p1}, {p2}, &pe_opt);
        double io = 0;
        uint32_t total = 0;
        string last1, last2;
        while (const auto* b = pipe.next(io)) {
            total += b->first.count;
            check(b->first.count == b->second.count, "native PE mate counts");
            if (b->first.count) {
                last1 = b->first.raw_seqs.back();
                last2 = b->second.raw_seqs.back();
            }
        }
        check(total == 13, "native PE retained pairs");
        check(last1 == ins45 && last2 == rc_seq(ins45), "native PE overlap adapter trim");
    }
    {
        std::ifstream jf(pe_opt.report);
        string text((std::istreambuf_iterator<char>(jf)), {});
        check(text.find("\"peak\": 80") != string::npos, "native PE insert_size peak");
        check(text.find("\"singletons_discarded\": 1") != string::npos, "native PE singleton count");
    }

    // Mint-ChIP prefixes (front1=4, front2=2) with overlap trimming
    FastpOptions mint_opt = pe_opt;
    mint_opt.front1 = 4;
    mint_opt.front2 = 2;
    mint_opt.report = in.dir / "mint.fastp.json";
    mint_opt.html = in.dir / "mint.fastp.html";
    {
        FastqPipeline pipe(pe_cfg, {p1}, {p2}, &mint_opt);
        double io = 0;
        uint32_t total = 0;
        while (const auto* b = pipe.next(io)) {
            total += b->first.count;
            check(b->first.raw_seqs[0].size() == 56 && b->second.raw_seqs[0].size() == 58, "Mint-ChIP front trim");
        }
        check(total == 13, "Mint-ChIP retained pairs");
    }

    // Early destruction (cancellation) must not hang or throw
    { FastqPipeline cancelled(pe_cfg, {p1}, {p2}, &pe_opt); }

    // Empty input must succeed and write zero-read report
    const auto empty = in.write("empty_trim.fq", "");
    FastpOptions empty_opt = opt;
    empty_opt.report = in.dir / "empty.fastp.json";
    empty_opt.html = in.dir / "empty.fastp.html";
    {
        FastqPipeline pipe(cfg, {empty}, {}, &empty_opt);
        double io = 0;
        check(!pipe.next(io), "empty native trim should return EOF");
    }

    // Strict raw validation must fail even when short reads would fail filtering
    const auto short1 = in.write("short1.fq", record("x/1", "ACGT", "IIII"));
    auto expect_pe_err = [&](const string& r2_data, std::string_view msg) {
        const auto bad2 = in.write("bad2.fq", r2_data);
        expect_error([&] {
            FastqPipeline pipe(pe_cfg, {short1}, {bad2}, &pe_opt);
            double io = 0;
            while (pipe.next(io)) {}
        }, msg);
    };
    expect_pe_err(record("y/2", "ACGT", "IIII"), "differ");
    expect_pe_err("", "mismatch");
    expect_pe_err(record("x/1", "ACGT", "IIII"), "wrong mate");
    expect_pe_err("@x/2\nACGT\n+\nII", "length mismatch");
    expect_pe_err("@x/2\nACGT\n+", "truncated");
    expect_pe_err(record("x/2", "AC!T", "IIII"), "invalid");
    const auto rev1 = in.write("rev1.fq", record("x 2:N:0:0", "ACGT", "IIII"));
    const auto rev2 = in.write("rev2.fq", record("x 1:N:0:0", "ACGT", "IIII"));
    expect_error([&] {
        FastqPipeline pipe(pe_cfg, {rev1}, {rev2}, &pe_opt);
        double io = 0;
        while (pipe.next(io)) {}
    }, "Illumina mate");
    const auto trunc_gz = in.write("trunc.fq.gz", se_data, "wb");
    fs::resize_file(trunc_gz, fs::file_size(trunc_gz) - 2);
    expect_error([&] {
        FastqPipeline pipe(cfg, {trunc_gz}, {}, &opt);
        double io = 0;
        while (pipe.next(io)) {}
    }, "gzip");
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
        test_native_trim(in);
        std::cout << "[PASS] FASTQ decoding, file integrity and paired reads\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] FASTQ: " << e.what() << '\n';
        return 1;
    }
}
