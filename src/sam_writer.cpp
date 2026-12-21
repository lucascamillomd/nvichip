#include "sam_writer.hpp"
#include "sam_trace.hpp"
#include "version.hpp"

#include <algorithm>
#include <stdexcept>
#include <cstdlib>
#include <exception>
#include <cstring>
#ifdef NVICHIP_HTS
#include <htslib/sam.h>
#endif
#include <unistd.h>

namespace nvichip {

namespace {
std::string revcomp(const std::string& s) {
    std::string out(s.size(), 'N');
    for (size_t i = 0; i < s.size(); ++i) {
        switch (s[s.size() - 1 - i]) {
            case 'A': case 'a': out[i] = 'T'; break;
            case 'C': case 'c': out[i] = 'G'; break;
            case 'G': case 'g': out[i] = 'C'; break;
            case 'T': case 't': out[i] = 'A'; break;
        }
    }
    return out;
}
} // namespace

// Keep HTSlib types out of the CUDA translation unit. Feed bounded SAM
// blocks directly to the BAM encoder so traceback and optional tags have a
// single implementation. HTSlib parallelizes compression in output order.
struct SamWriter::BamOutput {
#ifdef NVICHIP_HTS
    std::unique_ptr<htsFile, decltype(&hts_close)> stream{nullptr, hts_close};
    std::unique_ptr<sam_hdr_t, decltype(&sam_hdr_destroy)> header{nullptr, sam_hdr_destroy};
    std::unique_ptr<bam1_t, decltype(&bam_destroy1)> record{bam_init1(), bam_destroy1};

    BamOutput(const AlignConfig& cfg, const std::string& text) {
        header.reset(sam_hdr_parse(text.size(), text.c_str()));
        if (!record || !header || !sam_hdr_nref(header.get()))
            throw std::runtime_error("Invalid BAM header");
        stream.reset(hts_open(cfg.sam_path.c_str(), "wb"));
        if (!stream || (cfg.threads > 1 && hts_set_threads(stream.get(), cfg.threads) < 0) ||
            sam_hdr_write(stream.get(), header.get()) < 0)
            throw std::runtime_error("Cannot initialize BAM output: " + cfg.sam_path);
    }

    void write(char* data, size_t bytes) {
        while (bytes) {
            auto* nl = static_cast<char*>(std::memchr(data, '\n', bytes));
            if (!nl) throw std::runtime_error("Unterminated alignment record");
            *nl = 0;
            const size_t n = nl - data;
            kstring_t line{n, n + 1, data};
            if (sam_parse1(&line, header.get(), record.get()) < 0 ||
                sam_write1(stream.get(), header.get(), record.get()) < 0)
                throw std::runtime_error("Failed encoding or writing BAM record");
            data = nl + 1;
            bytes -= n + 1;
        }
    }

    void close() {
        if (stream && hts_close(stream.release()) != 0)
            throw std::runtime_error("Failed finalizing BAM output");
    }
#else
    BamOutput(const AlignConfig&, const std::string&) {
        throw std::runtime_error("BAM output requires HTSlib");
    }
    void write(char*, size_t) {}
    void close() {}
#endif
};

SamWriter::~SamWriter() = default;

SamWriter::SamWriter(const Bt2Index& idx, const AlignConfig& config) : index(idx), cfg(config) {
    if (!cfg.emit_sam) return;
    index.map_reference();
    std::string header;
    if (!cfg.no_header) {
        header = "@HD\tVN:1.6\tSO:unsorted\n";
        if (!cfg.no_sq) for (const auto& c : idx.contigs())
            header += "@SQ\tSN:" + c.name + "\tLN:" + std::to_string(c.length) + "\n";
        header += "@RG\tID:" + cfg.read_group_id;
        header += cfg.rg_fields.empty() ? "\tSM:" + cfg.sample_id + "\tLB:" + cfg.sample_id : cfg.rg_fields;
        header += "\n@PG\tID:nvichip\tPN:nvichip\tVN:";
        header += version;
        header += '\n';
    }
    if (cfg.emit_bam) {
        bam = std::make_unique<BamOutput>(cfg, header);
        return;
    }
    if (cfg.sam_path == "-") {
        int fd = dup(fileno(stdout));
        if (fd >= 0) {
            output.reset(fdopen(fd, "w"));
            if (!output) ::close(fd);
        }
    } else output.reset(std::fopen(cfg.sam_path.c_str(), "wb"));
    if (!output) throw std::runtime_error("Cannot open SAM output: " + cfg.sam_path);
    auto* sam = output.get();
    std::setvbuf(sam, nullptr, _IOFBF, 1 << 20);
    if (std::fwrite(header.data(), 1, header.size(), sam) != header.size())
        throw std::runtime_error("Failed writing SAM header: " + cfg.sam_path);
}

void SamWriter::write(const ReadBatch& first, const std::vector<AlignedFragment>& fragments,
                      const ReadBatch* second, const PairTrace* details) {
    if (!output && !bam) return;
    auto format = [&](FILE* sam, uint32_t start, uint32_t end) {
        const char* rg = cfg.read_group_id.c_str();
        for (uint32_t i = start; i < end; ++i) {
            const auto& f = fragments[i];
            if (f.tid < 0 && cfg.no_unal) continue;
            const char* name = first.names[i].c_str();
            if (f.tid < 0) {
                auto unmapped = [&](const ReadBatch& b, int flag) {
                    std::fprintf(sam, "%s\t%d\t*\t0\t0\t*\t*\t0\t0\t%s\t%s\tRG:Z:%s\n",
                                 name, flag, b.raw_seqs[i].c_str(), b.raw_quals[i].c_str(), rg);
                };
                unmapped(first, second ? 77 : 4);
                if (second) unmapped(*second, 141);
                continue;
            }
            const auto& chrom = index.contigs().at(f.tid).name;
            auto mapped = [&](const ReadBatch& b, const AlignedFragment& hit, int flag,
                              int mate_pos, int tlen, int mate_score) {
                const bool reverse = (flag & 16) != 0;
                auto trace = trace_sam(index, cfg, b, i, hit);
                std::string seq, qual;
                if (reverse) {
                    seq = revcomp(b.raw_seqs[i]);
                    qual.assign(b.raw_quals[i].rbegin(), b.raw_quals[i].rend());
                }
                std::fprintf(sam, "%s\t%d\t%s\t%d\t%u\t%s\t%s\t%d\t%d\t%s\t%s\tAS:i:%d",
                             name, flag, chrom.c_str(), hit.start + 1, unsigned(f.mapq_min), trace.cigar.c_str(),
                             second ? "=" : "*", mate_pos, tlen, reverse ? seq.c_str() : b.raw_seqs[i].c_str(),
                             reverse ? qual.c_str() : b.raw_quals[i].c_str(), trace.score);
                std::fprintf(sam, "\tXM:i:%d\tXO:i:%d\tXG:i:%d\tNM:i:%d\tMD:Z:%s",
                             trace.mismatches, trace.gap_opens, trace.gap_bases, trace.edit_distance(), trace.md.c_str());
                if (second) std::fprintf(sam, "\tYS:i:%d", mate_score);
                std::fprintf(sam, "\tRG:Z:%s\n", rg);
            };
            const bool rev = f.flags & FRAG_REVERSE;
            if (!second) {
                mapped(first, f, rev ? 16 : 0, 0, 0, 0);
                continue;
            }
            const auto& m = details[i];
            AlignedFragment a = f, b = f;
            a.span = m.span1;
            b.span = m.span2;
            a.start = f.r1_5p - (rev ? a.span : 0);
            b.start = f.r2_5p - (rev ? 0 : b.span);
            a.score = m.score1;
            b.score = m.score2;
            b.flags ^= FRAG_REVERSE;
            const int tlen = (a.start < b.start || (a.start == b.start && !rev)) ? f.span : -f.span;
            mapped(first, a, rev ? 83 : 99, b.start + 1, tlen, b.score);
            mapped(*second, b, rev ? 163 : 147, a.start + 1, -tlen, a.score);
        }
    };

    // Traceback can dominate SAM export on reads with indels. Format a
    // bounded block per worker and commit the blocks in original FASTQ order.
    constexpr uint32_t chunk = 2048;
    const int blocks = (first.count + chunk - 1) / chunk;
    if (!bam && (blocks < 2 || cfg.threads <= 1)) {
        format(output.get(), 0, first.count);
    } else {
        std::exception_ptr error;
        #pragma omp parallel for ordered schedule(dynamic, 1) num_threads(std::min(cfg.threads, blocks))
        for (int block = 0; block < blocks; ++block) {
            struct Block {
                char* data = nullptr;
                size_t bytes = 0;
                ~Block() { std::free(data); }
            } buffer;
            std::exception_ptr failed;
            try {
                std::unique_ptr<FILE, decltype(&std::fclose)> stream(
                    open_memstream(&buffer.data, &buffer.bytes), std::fclose);
                if (!stream) throw std::bad_alloc();
                format(stream.get(), block * chunk, std::min(first.count, (block + 1) * chunk));
                if (std::ferror(stream.get()) || std::fclose(stream.release()))
                    throw std::runtime_error("Failed formatting SAM data");
            } catch (...) {
                failed = std::current_exception();
            }
            #pragma omp ordered
            {
                if (!error) {
                    if (failed) error = failed;
                    else try {
                        if (bam) bam->write(buffer.data, buffer.bytes);
                        else if (std::fwrite(buffer.data, 1, buffer.bytes, output.get()) != buffer.bytes)
                            throw std::runtime_error("Failed writing SAM: " + cfg.sam_path);
                    } catch (...) { error = std::current_exception(); }
                }
            }
        }
        if (error) std::rethrow_exception(error);
    }
    if (output && std::ferror(output.get())) throw std::runtime_error("Failed writing SAM: " + cfg.sam_path);
}

void SamWriter::close() {
    if (bam) bam->close();
    if (output && std::fclose(output.release()) != 0)
        throw std::runtime_error("Failed closing SAM: " + cfg.sam_path);
}

} // namespace nvichip
