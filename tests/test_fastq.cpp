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
    check(input.capacity() == 1, "skipped pairs must not inflate GPU batch capacity");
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
    AlignConfig limited;
    limited.input.upto = 3;
    FastqPipeline single(limited, {f});
    const auto* reads = single.next(t);
    check(single.capacity() == 3 && reads && reads->first.count == 3 && !single.next(t),
          "single-end batch capacity must respect --upto");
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
    opt.poly_g = {"auto"};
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
    pe_opt.poly_g = {"off"};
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

void test_native_trim_multifile_and_prefix(const Inputs& in) {
    const string ad1 = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCA";
    const string ad2 = "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT";
    const string frag40 = "TGCATGCATGCATGCATGCAACGTTGCATGCATGCATGCA";
    const string frag50 = "ACGTACGTACGTACGTTGCATGCATGCATGCATGCAACGTTGCATGCTAA";

    auto make_rand_seq = [](uint64_t seed, int len) {
        static constexpr char B[4] = {'A', 'C', 'G', 'T'};
        string s(static_cast<size_t>(len), 'A');
        uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        for (int i = 0; i < len; ++i) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            s[static_cast<size_t>(i)] = B[(x * 2685821657736338717ULL) >> 62];
        }
        return s;
    };

    // 1. Multi-file SE: independent auto-adapter detection, per-file poly-G (auto & explicit list),
    //    independent duplication Bloom filter, empty file in list, exact equivalence to per-file runs.
    string se_a, se_b, se_c;
    // File A: @NS header (auto poly-G ON), 10200 reads, 15% with ad1 (auto-detected as ad1), plus poly-G tail
    for (int i = 0; i < 10200; ++i) {
        string seq = make_rand_seq(1000 + i, 60);
        if (i == 0) seq = frag40 + string(20, 'G');
        else if (i % 7 == 0) seq = make_rand_seq(1000 + i, 40) + ad1.substr(0, 20);
        se_a += record("NS1:a" + std::to_string(i), seq, string(60, 'I'));
    }
    // File B: @SRR header (auto poly-G OFF), 10200 reads, 15% with ad2 (auto-detected as ad2), plus poly-G tail
    for (int i = 0; i < 10200; ++i) {
        string seq = make_rand_seq(50000 + i, 60);
        if (i == 0) seq = frag40 + string(20, 'G');
        else if (i % 7 == 0) seq = make_rand_seq(50000 + i, 40) + ad2.substr(0, 20);
        se_b += record("SRR1:b" + std::to_string(i), seq, string(60, 'I'));
    }
    // File C: @NS header, 10200 clean reads (no adapter detected), plus poly-G tail
    for (int i = 0; i < 10200; ++i) {
        string seq = make_rand_seq(90000 + i, 60);
        if (i == 0) seq = frag40 + string(20, 'G');
        se_c += record("NS2:c" + std::to_string(i), seq, string(60, 'I'));
    }
    const auto fa = in.write("mf_a.fq.gz", se_a, "wb");
    const auto fb = in.write("mf_b.fq.gz", se_b, "wb");
    const auto fc = in.write("mf_c.fq.gz", se_c, "wb");
    const auto f_empty = in.write("mf_empty.fq", "");

    auto collect_se = [&](const std::vector<string>& paths, const FastpOptions& opt, AlignConfig cfg) {
        FastqPipeline pipe(cfg, paths, {}, &opt);
        double io = 0;
        std::vector<std::pair<string, string>> out;
        while (const auto* b = pipe.next(io)) {
            for (uint32_t i = 0; i < b->first.count; ++i)
                out.emplace_back(b->first.names[i], b->first.raw_seqs[i]);
        }
        return out;
    };

    AlignConfig cfg;
    cfg.emit_sam = true;
    cfg.threads = 4;
    cfg.batch_size = 4096;

    // Auto poly-G & auto adapter across 4 files (including an empty file)
    FastpOptions mf_opt;
    mf_opt.builtin = true;
    mf_opt.adapter = "auto";
    mf_opt.poly_g = {"auto"};
    mf_opt.min_length = 35;
    mf_opt.report = in.dir / "mf_auto.json";
    mf_opt.html = in.dir / "mf_auto.html";
    auto mf_reads = collect_se({fa, f_empty, fb, fc}, mf_opt, cfg);

    // Compare against running each file independently and concatenating.
    std::vector<std::pair<string, string>> concat_reads;
    for (const auto& p : {fa, f_empty, fb, fc}) {
        FastpOptions one = mf_opt;
        one.report = in.dir / "one.json";
        one.html = in.dir / "one.html";
        auto part = collect_se({p}, one, cfg);
        concat_reads.insert(concat_reads.end(), part.begin(), part.end());
    }
    check(mf_reads == concat_reads, "multi-file SE must match independent per-file runs exactly");
    // Verify file 0 (NS -> poly-G ON) trimmed read 0 to 37 bp, file 2 (SRR -> poly-G OFF) kept 60 bp,
    // file 3 (NS -> poly-G ON) trimmed read 0 to 37 bp.
    check(mf_reads[0].first == "NS1:a0" && mf_reads[0].second == frag40.substr(0, 37), "file 0 auto poly-G ON");
    check(mf_reads[10200].first == "SRR1:b0" && mf_reads[10200].second.size() == 60, "file 2 auto poly-G OFF");
    check(mf_reads[20400].first == "NS2:c0" && mf_reads[20400].second == frag40.substr(0, 37), "file 3 auto poly-G ON");
    {
        std::ifstream jf(mf_opt.report);
        string text((std::istreambuf_iterator<char>(jf)), {});
        check(text.find("\"files\": [") != string::npos, "multi-file report missing files array");
        check(text.find("\"read1_adapter_sequence\": \"" + ad1 + "\"") != string::npos, "file 0 detected ad1");
        check(text.find("\"read1_adapter_sequence\": \"" + ad2 + "\"") != string::npos, "file 2 detected ad2");
        check(text.find("\"read1_adapter_sequence\": \"multiple\"") != string::npos, "top-level multiple adapters");
        check(text.find("\"input1\": \"" + f_empty + "\"") != string::npos, "empty file reported in files array");
        check(fs::file_size(mf_opt.html) > 0, "multi-file HTML report");
    }

    // Per-file explicit poly-G override: off,on,off (inverts every file's header!)
    FastpOptions pg_opt = mf_opt;
    pg_opt.poly_g = {"off", "on", "off"};
    pg_opt.report = in.dir / "mf_pg.json";
    pg_opt.html = in.dir / "mf_pg.html";
    auto pg_reads = collect_se({fa, fb, fc}, pg_opt, cfg);
    check(pg_reads[0].second.size() == 60, "per-file poly-g off overrode @NS");
    check(pg_reads[10200].second == frag40.substr(0, 37), "per-file poly-g on overrode @SRR");
    check(pg_reads[20400].second.size() == 60, "per-file poly-g off overrode @NS on file 2");

    // Independent per-file duplication Bloom filter: identical unique reads in two files -> 0% dup in each.
    string dup_data;
    for (int i = 0; i < 200; ++i)
        dup_data += record("r" + std::to_string(i), make_rand_seq(777 + i, 60), string(60, 'I'));
    const auto dup0 = in.write("dup0.fq", dup_data);
    const auto dup1 = in.write("dup1.fq", dup_data);
    FastpOptions dup_opt;
    dup_opt.builtin = true;
    dup_opt.adapter = "none";
    dup_opt.poly_g = {"off"};
    dup_opt.min_length = 35;
    dup_opt.report = in.dir / "dup.json";
    dup_opt.html = in.dir / "dup.html";
    collect_se({dup0, dup1}, dup_opt, cfg);
    {
        std::ifstream jf(dup_opt.report);
        string text((std::istreambuf_iterator<char>(jf)), {});
        // Every duplication rate (top-level and both files) must be 0.
        size_t pos = 0;
        int rate_count = 0;
        while ((pos = text.find("\"rate\": ", pos)) != string::npos) {
            check(text.compare(pos, 10, "\"rate\": 0\n") == 0, "per-file Bloom filter leaked across files");
            ++rate_count;
            pos += 8;
        }
        check(rate_count == 3, "expected top-level + 2 per-file duplication rates");
    }

    // 2. Multi-file PE: independent insert-size sampling reset per file, independent poly-G, exact concat match.
    //    Each pair has 1500 pairs so Pair 1 would sample 0 pairs if frag_idx didn't reset per file.
    string pe0_1, pe0_2, pe1_1, pe1_2;
    for (int i = 0; i < 1500; ++i) {
        string frag80 = make_rand_seq(100000 + i, 80);
        string s1 = frag80.substr(0, 60);
        string s2 = rc_seq(frag80.substr(20, 60));
        if (i == 0) s1 = frag40 + string(20, 'G');
        pe0_1 += record("NS1:p0_" + std::to_string(i) + "/1", s1, string(60, 'I'));
        pe0_2 += record("NS1:p0_" + std::to_string(i) + "/2", s2, string(60, 'I'));

        string frag85 = make_rand_seq(200000 + i, 85);
        string t1 = frag85.substr(0, 60);
        string t2 = rc_seq(frag85.substr(25, 60));
        if (i == 0) t1 = frag40 + string(20, 'G');
        string q2 = (i == 1) ? string(60, '#') : string(60, 'I'); // 1 singleton in pair 1
        pe1_1 += record("SRR1:p1_" + std::to_string(i) + "/1", t1, string(60, 'I'));
        pe1_2 += record("SRR1:p1_" + std::to_string(i) + "/2", t2, q2);
    }
    const auto p0_1 = in.write("mp0_1.fq.gz", pe0_1, "wb");
    const auto p0_2 = in.write("mp0_2.fq.gz", pe0_2, "wb");
    const auto p1_1 = in.write("mp1_1.fq.gz", pe1_1, "wb");
    const auto p1_2 = in.write("mp1_2.fq.gz", pe1_2, "wb");

    AlignConfig pe_cfg = cfg;
    pe_cfg.paired = true;
    FastpOptions mpe_opt;
    mpe_opt.builtin = true;
    mpe_opt.adapter = ad1;
    mpe_opt.adapter2 = ad2;
    mpe_opt.poly_g = {"auto"};
    mpe_opt.min_length = 35;
    mpe_opt.report = in.dir / "mpe.json";
    mpe_opt.html = in.dir / "mpe.html";

    auto collect_pe = [&](const std::vector<string>& r1, const std::vector<string>& r2, const FastpOptions& opt) {
        FastqPipeline pipe(pe_cfg, r1, r2, &opt);
        double io = 0;
        std::vector<std::tuple<string, string, string>> out;
        while (const auto* b = pipe.next(io)) {
            check(b->first.count == b->second.count, "multi-file PE mate batch counts");
            for (uint32_t i = 0; i < b->first.count; ++i)
                out.emplace_back(b->first.names[i], b->first.raw_seqs[i], b->second.raw_seqs[i]);
        }
        return out;
    };

    auto mpe_reads = collect_pe({p0_1, p1_1}, {p0_2, p1_2}, mpe_opt);
    std::vector<std::tuple<string, string, string>> mpe_concat;
    for (int k = 0; k < 2; ++k) {
        FastpOptions one = mpe_opt;
        one.report = in.dir / ("mpe_one" + std::to_string(k) + ".json");
        one.html = in.dir / ("mpe_one" + std::to_string(k) + ".html");
        auto part = collect_pe({k == 0 ? p0_1 : p1_1}, {k == 0 ? p0_2 : p1_2}, one);
        mpe_concat.insert(mpe_concat.end(), part.begin(), part.end());
    }
    check(mpe_reads == mpe_concat, "multi-file PE must match independent per-file runs exactly");
    check(mpe_reads.size() == 2999, "multi-file PE total retained pairs");
    check(std::get<1>(mpe_reads[0]) == frag40.substr(0, 37), "PE pair 0 auto poly-G ON");
    check(std::get<1>(mpe_reads[1500]).size() == 60, "PE pair 1 auto poly-G OFF");
    {
        std::ifstream jf(mpe_opt.report);
        string text((std::istreambuf_iterator<char>(jf)), {});
        check(text.find("\"peak\": 80") != string::npos, "PE pair 0 insert_size peak 80");
        check(text.find("\"peak\": 85") != string::npos, "PE pair 1 insert_size peak 85 (proves per-file sampling reset)");
        check(text.find("\"singletons_discarded\": 1") != string::npos, "PE pair 1 singleton count");
    }

    // 3. --trim-prefix SEQ (single-end, strips before poly-G/adapter/filtering, fails with exact record number)
    string pref_a, pref_b;
    // Normal + adapter after prefix
    pref_a += record("NS1:p0", "GATC" + frag40 + ad1.substr(0, 16), string(60, 'I'));
    // Low quality ONLY inside the 4-bp prefix (////): must PASS after stripping prefix, like fastp --trim_front1 4
    pref_a += record("NS1:p1", "GATC" + frag50.substr(0, 40), "////" + string(40, 'I'));
    // Poly-G tail after prefix (60 bp raw -> 56 bp after prefix -> poly-G trimmed to 37 bp)
    pref_a += record("NS1:p2", "GATC" + frag40 + string(16, 'G'), string(60, 'I'));
    // Adapter dimer after prefix (GATC + AC + adapter)
    pref_a += record("NS1:p3", "GATCAC" + ad1 + string(21, 'A'), string(60, 'I'));
    // Read of exact length 4 matching prefix -> rlen == 0 -> too_short_reads
    pref_a += record("NS1:p4", "GATC", "IIII");
    // Second file
    pref_b += record("NS1:p5", "GATC" + frag50, string(54, 'I'));
    const auto pa_file = in.write("pref_a.fq.gz", pref_a, "wb");
    const auto pb_file = in.write("pref_b.fq.gz", pref_b, "wb");

    FastpOptions pref_opt;
    pref_opt.builtin = true;
    pref_opt.adapter = ad1;
    pref_opt.poly_g = {"auto"};
    pref_opt.prefix = "GATC";
    pref_opt.min_length = 35;
    pref_opt.report = in.dir / "pref.json";
    pref_opt.html = in.dir / "pref.html";

    auto pref_reads = collect_se({pa_file, pb_file}, pref_opt, cfg);
    check(pref_reads.size() == 4, "prefix kept count");
    check(pref_reads[0].second == frag40, "prefix stripped before adapter trim");
    check(pref_reads[1].second == frag50.substr(0, 40), "prefix stripped before quality filter");
    check(pref_reads[2].second == frag40.substr(0, 37), "prefix stripped before poly-G trim");
    check(pref_reads[3].second == frag50, "prefix stripped in second file");
    {
        std::ifstream jf(pref_opt.report);
        string text((std::istreambuf_iterator<char>(jf)), {});
        check(text.find("\"trim_prefix\": \"GATC\"") != string::npos, "trim_prefix in JSON");
        check(text.find("\"total_reads\": 6") != string::npos, "before_filtering total reads");
        check(text.find("\"total_bases\": 282") != string::npos, "before_filtering includes prefix bases");
        check(text.find("\"adapter_dimer_reads\": 1") != string::npos, "prefix dimer count");
        check(text.find("\"too_short_reads\": 1") != string::npos, "prefix exact-length read fails too_short");
    }

    // Prefix of GGGG followed by 6 Gs (10 Gs raw, 6 Gs after strip -> must NOT trigger 10-bp poly-G trim!)
    const string g4_data = record("NS1:g4", "GGGG" + frag40.substr(0, 35) + "GGGGGG", string(45, 'I'));
    const auto g4_file = in.write("g4.fq", g4_data);
    FastpOptions g4_opt = pref_opt;
    g4_opt.prefix = "GGGG";
    g4_opt.adapter = "none";
    g4_opt.poly_g = {"on"};
    g4_opt.report = in.dir / "g4.json";
    g4_opt.html = in.dir / "g4.html";
    auto g4_reads = collect_se({g4_file}, g4_opt, cfg);
    check(g4_reads.size() == 1 && g4_reads[0].second == frag40.substr(0, 35) + "GGGGGG",
          "prefix GGGG must be stripped before poly-G check");

    // Prefix mismatch errors: exact 1-based record number in file 1, file 2, short read, and parallel chunk.
    const auto bad_r1 = in.write("bad_p1.fq", record("r1", "GATT" + frag40, string(44, 'I')));
    expect_error([&] { collect_se({bad_r1}, pref_opt, cfg); }, "FASTQ record 1");

    const auto bad_short = in.write("bad_pshort.fq", record("r1", "GATC" + frag40, string(44, 'I')) +
                                                     record("r2", "GAT", "III"));
    expect_error([&] { collect_se({bad_short}, pref_opt, cfg); }, "FASTQ record 2");

    const auto bad_file2 = in.write("bad_pf2.fq", record("r1", "GATC" + frag40, string(44, 'I')) +
                                                  record("r2", "GATC" + frag40, string(44, 'I')) +
                                                  record("r3", "TGCA" + frag40, string(44, 'I')));
    expect_error([&] { collect_se({pa_file, bad_file2}, pref_opt, cfg); }, "bad_pf2.fq (FASTQ record 3)");

    // Deterministic earliest failing record in a large parallel chunk (> 4096 reads with multiple bad records)
    string par_bad;
    for (int i = 1; i <= 5000; ++i) {
        string pfx = (i == 17 || i == 4500) ? "TTTT" : "GATC";
        par_bad += record("r" + std::to_string(i), pfx + frag40, string(44, 'I'));
    }
    const auto par_bad_file = in.write("par_bad.fq", par_bad);
    expect_error([&] { collect_se({par_bad_file}, pref_opt, cfg); }, "FASTQ record 17");

    // 4. Async streaming gzip stress test (> 300 KiB compressed to trigger double-buffered async reader)
    //    Compare plain vs gzipped SE and PE outputs bit-for-bit.
    string big1, big2;
    big1.reserve(4000000);
    big2.reserve(4000000);
    for (int i = 0; i < 16000; ++i) {
        string frag = make_rand_seq(500000 + i, 110);
        string s1 = frag.substr(0, 80);
        string s2 = rc_seq(frag.substr(30, 80));
        if (i % 19 == 0) {
            string sh = make_rand_seq(600000 + i, 45);
            s1 = (sh + ad1 + "AA").substr(0, 80);
            s2 = (rc_seq(sh) + ad2 + "TT").substr(0, 80);
        }
        big1 += record("NS1:big" + std::to_string(i) + "/1", s1, string(80, 'I'));
        big2 += record("NS1:big" + std::to_string(i) + "/2", s2, string(80, 'I'));
    }
    const auto big1_plain = in.write("big1.fq", big1);
    const auto big2_plain = in.write("big2.fq", big2);
    const auto big1_gz = in.write("big1.fq.gz", big1, "wb1");
    const auto big2_gz = in.write("big2.fq.gz", big2, "wb1");
    FastpOptions big_opt = mpe_opt;
    big_opt.report = in.dir / "big_plain.json";
    big_opt.html = in.dir / "big_plain.html";
    auto res_plain = collect_pe({big1_plain}, {big2_plain}, big_opt);
    big_opt.report = in.dir / "big_gz.json";
    big_opt.html = in.dir / "big_gz.html";
    auto res_gz = collect_pe({big1_gz}, {big2_gz}, big_opt);
    check(res_plain == res_gz && res_plain.size() == 16000, "async streaming PE gzip must match plain mmap bit-for-bit");

    // 5. Reference scalar fastp verification across diverse adapter lengths, 1-indel, tails,
    //    poly-G boundaries, and paired overlaps (verifying vertical AVX2 == scalar fastp 1.3.6).
    auto ref_trim_adapter = [](string& seq, const string& ad) -> bool {
        const int rlen = static_cast<int>(seq.size());
        const int alen = static_cast<int>(ad.size());
        if (alen < 4) return false;
        int start = (alen >= 16) ? -4 : (alen >= 12) ? -3 : (alen >= 8) ? -2 : 0;
        int found_pos = 0;
        bool found = false;
        for (int pos = start; pos < rlen - 4; ++pos) {
            const int cmplen = std::min(rlen - pos, alen);
            const int allowed = cmplen / 8;
            int mm = 0;
            if (pos < 0) {
                for (int i = -pos; i < cmplen; ++i) mm += (ad[i] != seq[i + pos]);
            } else {
                for (int i = 0; i < cmplen; ++i) mm += (ad[i] != seq[pos + i]);
            }
            if (mm <= allowed) { found_pos = pos; found = true; break; }
        }
        auto match1ins = [](const char* ins, const char* norm, int cmplen, int lim) {
            if (lim < 0 || cmplen < 2) return false;
            for (int k = 1; k < cmplen; ++k) {
                int mm = 0;
                for (int i = 0; i < k; ++i) mm += (ins[i] != norm[i]);
                for (int i = k; i < cmplen; ++i) mm += (ins[i + 1] != norm[i]);
                if (mm <= lim) return true;
            }
            return false;
        };
        if (!found) {
            for (int pos = 0; pos < rlen - 5; ++pos) {
                const int cmplen = std::min(rlen - pos - 1, alen);
                if (match1ins(seq.data(), ad.data(), cmplen, cmplen / 8 - 1)) { found_pos = pos; found = true; break; }
            }
        }
        if (!found) {
            for (int pos = 0; pos < rlen - 4; ++pos) {
                const int cmplen = std::min(rlen - pos, alen - 1);
                if (match1ins(ad.data(), seq.data(), cmplen, cmplen / 8 - 1)) { found_pos = pos; found = true; break; }
            }
        }
        if (!found) return false;
        seq.resize(found_pos < 0 ? 0 : static_cast<size_t>(found_pos));
        return true;
    };
    auto ref_trim_polyg = [](string& seq) {
        int rlen = static_cast<int>(seq.size());
        int mm = 0, i = 0, first_g = rlen - 1;
        for (i = 0; i < rlen; ++i) {
            if (seq[rlen - i - 1] != 'G') ++mm;
            else first_g = rlen - i - 1;
            if (mm > 5 || (mm > (i + 1) / 8 && i >= 9)) break;
        }
        if (i >= 10) seq.resize(static_cast<size_t>(first_g));
    };

    const std::vector<string> test_adapters = {
        "AGATC",                                                              // 5 bp (< 8)
        "AGATCGGA",                                                           // 8 bp
        "AGATCGGAAGAG",                                                       // 12 bp
        "AGATCGGAAGAGCAC",                                                    // 15 bp (< 16)
        "AGATCGGAAGAGCACA",                                                   // 16 bp
        "AGATCGGAAGAGCACACGTC",                                               // 20 bp
        "AGATCGGAAGAGCACACGTCTGAACTCCAGTC",                                   // 32 bp
        ad1,                                                                  // 33 bp (TruSeq)
        "CTGTCTCTTATACACATCTCCGAGCCCACGAGAC",                                 // 34 bp (Nextera)
        ad1 + "CGTACGTACGTACGT",                                              // 48 bp
        ad1 + ad2.substr(0, 25),                                              // 58 bp (tail max_allowed > 6)
        ad1 + ad2.substr(0, 31),                                              // 64 bp
        ad1 + ad2 + "ACGTAG"                                                  // 72 bp (> 64)
    };
    for (size_t ai = 0; ai < test_adapters.size(); ++ai) {
        const string& ad = test_adapters[ai];
        string fq_in;
        std::vector<std::pair<string, string>> expected;
        for (int r = 0; r < 180; ++r) {
            const int rlen = 40 + (r * 13) % 130;
            string s = make_rand_seq(700000 + ai * 1000 + r, rlen);
            // Plant diverse adapter hits: internal, overlapped full_end, 3' tails 5..35, neg offsets -4..-1, 1-ins, poly-G
            if (r % 8 == 1 && rlen > 50) {
                int pos = 36 + (r % (rlen - 40));
                for (int k = 0; k < static_cast<int>(ad.size()) && pos + k < rlen; ++k) s[pos + k] = ad[k];
                if (pos + 2 < rlen) s[pos + 2] = (s[pos + 2] == 'A') ? 'C' : 'A';
            } else if (r % 8 == 2 && rlen > 45) {
                int tail = 5 + (r % 30);
                int pos = rlen - tail;
                for (int k = 0; k < tail && k < static_cast<int>(ad.size()); ++k) s[pos + k] = ad[k];
                if (tail >= 8 && (r % 16 == 2)) s[pos + 1] = (s[pos + 1] == 'A') ? 'C' : 'A';
            } else if (r % 8 == 3 && rlen > 50) {
                string planted = ad.substr(0, 3) + "T" + ad.substr(3);
                for (size_t k = 0; k < planted.size() && k < s.size(); ++k) s[k] = planted[k];
            } else if (r % 8 == 4 && rlen > 50) {
                int glen = 9 + (r % 12);
                for (int k = 0; k < glen; ++k) s[rlen - 1 - k] = 'G';
                if (r % 16 == 4) s[rlen - 3] = 'A';
                if (r % 16 == 12) { s[rlen - 3] = 'A'; s[rlen - 6] = 'C'; }
            } else if (r % 8 == 5 && ad.size() >= 8) {
                int soff = 1 + (r % std::min<int>(4, static_cast<int>(ad.size()) - 4));
                for (size_t k = 0; k + static_cast<size_t>(soff) < ad.size() && k < s.size(); ++k)
                    s[k] = ad[k + static_cast<size_t>(soff)];
            } else if (r % 8 == 6 && rlen > static_cast<int>(ad.size()) + 1) {
                // Plant right at full_end (tests overlapped vertical tail)
                int pos = rlen - static_cast<int>(ad.size()) - (r % 3);
                if (pos >= 0) {
                    for (size_t k = 0; k < ad.size() && pos + static_cast<int>(k) < rlen; ++k)
                        s[pos + k] = ad[k];
                }
            }
            string nm = "e" + std::to_string(r);
            fq_in += record(nm, s, string(s.size(), 'I'));
            string exp = s;
            ref_trim_polyg(exp);
            ref_trim_adapter(exp, ad);
            if (static_cast<int>(exp.size()) >= 35) expected.emplace_back(nm, exp);
        }
        const auto ef = in.write("edge_" + std::to_string(ai) + ".fq", fq_in);
        FastpOptions eo;
        eo.builtin = true;
        eo.adapter = ad;
        eo.poly_g = {"on"};
        eo.min_length = 35;
        eo.report = in.dir / ("edge_" + std::to_string(ai) + ".json");
        eo.html = in.dir / ("edge_" + std::to_string(ai) + ".html");
        auto got = collect_se({ef}, eo, cfg);
        check(got == expected, "SIMD trim_by_sequence / trim_poly_g disagreed with scalar fastp reference");
    }

    // Paired overlap scalar fastp reference check (positive/negative offsets, 5 vs 6 mismatches, varied lengths)
    auto ref_overlap = [&](const string& s1, const string& s2) -> std::tuple<bool, int, int> {
        const int l1 = static_cast<int>(s1.size()), l2 = static_cast<int>(s2.size());
        const string rc2 = rc_seq(s2);
        for (int off = 0; off < l1 - 30; ++off) {
            int ov = std::min(l1 - off, l2);
            int lim = std::min(5, static_cast<int>(ov * 0.20));
            int pref = std::min(ov, 50);
            int mm = 0;
            for (int i = 0; i < pref; ++i) mm += (s1[off + i] != rc2[i]);
            if (mm <= lim) return {true, off, ov};
        }
        for (int neg = (l1 > 30 ? 1 : 0); neg < l2 - 30; ++neg) {
            int ov = std::min(l1, l2 - neg);
            int lim = std::min(5, static_cast<int>(ov * 0.20));
            int pref = std::min(ov, 50);
            int mm = 0;
            for (int i = 0; i < pref; ++i) mm += (s1[i] != rc2[neg + i]);
            if (mm <= lim) return {true, -neg, ov};
        }
        return {false, 0, 0};
    };
    string ov_r1, ov_r2;
    std::vector<std::tuple<string, string, string>> ov_expected;
    for (int r = 0; r < 1500; ++r) {
        const int rlen = 45 + (r % 115);
        string s1, s2;
        if (r % 4 == 0) {
            // Negative overlap (read-through into adapter): insert length 35..rlen-5
            int ins = 35 + (r % std::max(1, rlen - 40));
            string frag = make_rand_seq(800000 + r, ins);
            s1 = (frag + make_rand_seq(810000 + r, rlen)).substr(0, static_cast<size_t>(rlen));
            s2 = (rc_seq(frag) + make_rand_seq(820000 + r, rlen)).substr(0, static_cast<size_t>(rlen));
            // Introduce 0..6 mismatches to stress the exact 5-mismatch boundary
            int nm = r % 7;
            for (int m = 0; m < nm && m * 4 < ins; ++m) {
                char& c = s1[m * 4];
                c = (c == 'A') ? 'C' : 'A';
            }
        } else if (r % 4 == 1) {
            // Positive overlap: insert length rlen + 1 .. 2*rlen - 32
            int ins = rlen + 1 + (r % std::max(1, rlen - 33));
            string frag = make_rand_seq(830000 + r, ins);
            s1 = frag.substr(0, static_cast<size_t>(rlen));
            s2 = rc_seq(frag.substr(static_cast<size_t>(ins - rlen), static_cast<size_t>(rlen)));
        } else {
            s1 = make_rand_seq(840000 + r, rlen);
            s2 = make_rand_seq(850000 + r, rlen);
        }
        string nm = "ov" + std::to_string(r);
        ov_r1 += record(nm + "/1", s1, string(s1.size(), 'I'));
        ov_r2 += record(nm + "/2", s2, string(s2.size(), 'I'));
        auto [hit, off, ov] = ref_overlap(s1, s2);
        string e1 = s1, e2 = s2;
        if (hit && off < 0) {
            e1.resize(static_cast<size_t>(std::min(static_cast<int>(e1.size()), ov)));
            e2.resize(static_cast<size_t>(std::min(static_cast<int>(e2.size()), ov)));
        }
        if (e1.size() >= 35 && e2.size() >= 35) ov_expected.emplace_back(nm, e1, e2);
    }
    const auto ov1_f = in.write("ov1.fq", ov_r1);
    const auto ov2_f = in.write("ov2.fq", ov_r2);
    FastpOptions ov_opt;
    ov_opt.builtin = true;
    ov_opt.adapter = "auto";
    ov_opt.poly_g = {"off"};
    ov_opt.min_length = 35;
    ov_opt.report = in.dir / "ov.json";
    ov_opt.html = in.dir / "ov.html";
    auto ov_got = collect_pe({ov1_f}, {ov2_f}, ov_opt);
    check(ov_got == ov_expected, "SIMD analyze_overlap disagreed with scalar fastp reference");
}
// Streamed gzip buffer boundaries, and report fields that follow fastp's rules for odd reads.
void test_native_trim_streaming_and_reports(const Inputs& in) {
    AlignConfig cfg;
    cfg.threads = 8;
    FastpOptions opt;
    opt.builtin = true;
    opt.poly_g = {"off"};
    opt.min_length = 35;
    opt.report = in.dir / "stream.json";
    opt.html = in.dir / "stream.html";
    auto count = [&](const string& r1, const string& r2 = "") {
        cfg.paired = !r2.empty();
        FastqPipeline pipe(cfg, {r1}, r2.empty() ? std::vector<string>{} : std::vector<string>{r2}, &opt);
        double io = 0;
        size_t n = 0;
        while (const auto* b = pipe.next(io)) n += b->first.count;
        return n;
    };
    auto report_has = [&](std::string_view text) {
        std::ifstream f(opt.report);
        const string json((std::istreambuf_iterator<char>(f)), {});
        return json.find(text) != string::npos;
    };
    // Two members with the first one tiny, so the file takes the streaming path. Stored members
    // keep the file large enough for background decompression.
    auto two_members = [&](const string& name, const string& data, size_t split) {
        in.write(name, data.substr(0, split), "wb0");
        return in.write(name, data.substr(split), "ab0");
    };

    const string line = record("r", string(60, 'C') + string(40, 'A'), string(100, 'I'));

    // Check the optional gzip header CRC for both whole-file and multi-member decoding.
    std::ifstream gz(in.write("header.gz", line, "wb"), std::ios::binary);
    string member((std::istreambuf_iterator<char>(gz)), {});
    check(member.size() >= 18 && member[3] == 0, "expected a simple gzip header");
    member[3] |= 0x02; // FHCRC
    const auto crc = crc32(0, reinterpret_cast<const Bytef*>(member.data()), 10);
    member.insert(10, {static_cast<char>(crc), static_cast<char>(crc >> 8)});
    string corrupt = member;
    corrupt[10] ^= 1;
    for (const auto& prefix : {string{}, member}) {
        check(count(in.write("valid.gz", prefix + member)) == (prefix.empty() ? 1u : 2u),
              "valid gzip header CRC rejected");
        expect_error([&] { count(in.write("corrupt.gz", prefix + corrupt)); }, "header crc mismatch");
    }

    // The unterminated last record straddles the end of the first 16 MiB buffer, whether or not
    // the tiny first member was decoded on its own.
    const size_t full = (16ULL << 20) / line.size();
    string data;
    for (size_t i = 0; i < full; ++i) data += line;
    string last = line.substr(0, line.size() - 1);
    last.insert(2, (16ULL << 20) - data.size() + line.size(), 'x');
    data += last;
    for (const char* adapter : {"auto", "none"}) {
        opt.adapter = adapter;
        check(count(two_members("straddle.fq.gz", data, line.size())) == full + 1,
              "last streamed record was dropped");
        expect_error([&] { count(two_members("cut.fq.gz", data.substr(0, data.size() - 102), line.size())); },
                     "truncated record");
    }

    // Oversized records must fail cleanly at any buffer position.
    string oversized;
    for (int i = 0; i < 150; ++i) {
        const size_t n = 30000 + 977 * static_cast<size_t>(i % 180);
        oversized += line + record("long", string(n, 'G'), string(n, 'I'));
    }
    opt.adapter = "auto";
    expect_error([&] { count(two_members("long.fq.gz", oversized, line.size())); }, "512 bases");

    // The second 1000-pair pack skips insert-size sampling. A short R1 can match
    // both offset zero and a negative offset, but only the first match counts.
    string pad;
    for (int i = 0; i < 1000; ++i) pad += record("pad");
    const string q(40, 'I'), a(40, 'A');
    opt.poly_g = {"on"};
    opt.min_length = 20;
    const string targets1 = record("empty", string(40, 'G'), q)
        + record("low", "T" + string(39, 'G'), q) + record("dimer", "T" + string(39, 'G'), q)
        + record("kept", string(30, 'T') + string(10, 'G'), q);
    const string targets2 = record("empty", a, q) + record("low", a, string(40, '#'))
        + record("dimer", string(39, 'A') + "C", q) + record("kept", a, q);
    const auto short1 = in.write("short1.fq", pad + targets1);
    const auto long2 = in.write("long2.fq", pad + targets2);
    check(count(short1, long2) == 1 && report_has("\"total_bases\": 70,"),
          "zero offset must leave the kept mate intact");
    check(report_has("\"adapter_dimer_reads\": 2,") && report_has("\"low_quality_reads\": 2,") &&
          report_has("\"too_short_reads\": 2002,") && report_has("\"singletons_discarded\": 1,"),
          "short R1 overlap precedence");

    // At 35 bp all four pairs fail. Insert-size sampling must not change the
    // reason for rejection or whether the surviving mate counts as a singleton.
    opt.min_length = 35;
    for (bool sampled : {true, false}) {
        const auto r1 = sampled ? in.write("sample1.fq", targets1 + pad) : short1;
        const auto r2 = sampled ? in.write("sample2.fq", targets2 + pad) : long2;
        check(count(r1, r2) == 0 && report_has("\"adapter_dimer_reads\": 2,") &&
              report_has("\"low_quality_reads\": 2,") && report_has("\"too_short_reads\": 2004,") &&
              report_has("\"singletons_discarded\": 2,"), "discarded short R1 accounting");
    }
    opt.poly_g = {"off"};

    // A mate as long as its fixed prefix becomes empty, but fastp still samples its insert size.
    opt.adapter = "none";
    opt.front1 = 8;
    opt.front2 = 0;
    const auto r1 = in.write("empty1.fq", record("p", string(8, 'A'), string(8, 'I')));
    const auto r2 = in.write("empty2.fq", record("p", string(20, 'A'), string(20, 'I')));
    check(count(r1, r2) == 0 && report_has("\"unknown\": 1,"), "empty mate left the insert-size sample");
    opt.front1.reset();
    opt.front2.reset();

    // fastp counts GC from the low three bits of each base, so S and K count and N does not.
    const string iupac = string(10, 'S') + string(10, 'K') + string(10, 'A') + string(10, 'N');
    opt.min_length = 1;
    count(in.write("iupac.fq", record("i", iupac, string(40, 'I'))));
    check(report_has("\"gc_content\": 0.5\n"), "GC content differs from fastp on ambiguity codes");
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
        test_native_trim_multifile_and_prefix(in);
        test_native_trim_streaming_and_reports(in);
        std::cout << "[PASS] FASTQ decoding, file integrity and paired reads\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] FASTQ: " << e.what() << '\n';
        return 1;
    }
}
