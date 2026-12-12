#include "sam_trace.hpp"

#include <algorithm>
#include <stdexcept>

namespace nvichip {

// Only the optional SAM writer needs a traceback. Reconstruct it inside the
// selected reference interval, without allocating a traceback per GPU seed.
SamTrace trace_sam(const Bt2Index& index, const AlignConfig& cfg, const ReadBatch& batch,
                   uint32_t id, const AlignedFragment& f) {
    const int n = batch.lengths[id], m = f.span;
    const bool local = cfg.mode == AlignMode::Local;
    const int two_gaps = cfg.rdg_open + cfg.rdg_ext + cfg.rfg_open + cfg.rfg_ext;
    // A maximum score proves an exact match only with nonzero penalties.
    if (n == m && f.score == cfg.match_bonus * n && cfg.mismatch_min && cfg.np_penalty)
        return {std::to_string(n) + (cfg.xeq ? '=' : 'M'), f.score, std::to_string(n)};

    const auto ref = index.reference_bases(f.tid, f.start, m);
    const bool rev = f.flags & FRAG_REVERSE;
    // Traceback writes the path backwards. Generate CIGAR and MD together
    // in reference order, counting inserted/deleted bases once for NM.
    auto describe = [&](const std::string& path, int score) {
        SamTrace result{};
        result.score = score;
        int q = 0, r = 0, matches = 0, run = 0;
        char previous = 0;
        auto flush = [&] {
            if (run) result.cigar += std::to_string(run) + previous;
            run = 0;
        };
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            char op = *it;
            if (op == 'M') {
                auto b = batch.seq[batch.offsets[id] + (rev ? n - 1 - q : q)];
                if (rev && b < 4) b = 3 - b;
                const bool same = b < 4 && b == ref[r];
                if (same) ++matches;
                else {
                    ++result.mismatches;
                    result.md += std::to_string(matches) + "ACGTN"[ref[r]];
                    matches = 0;
                }
                if (cfg.xeq) op = same ? '=' : 'X';
            } else if (op == 'D' || op == 'I') {
                ++result.gap_bases;
                if (op != previous) ++result.gap_opens;
                if (op == 'D') {
                    if (previous != 'D') {
                        result.md += std::to_string(matches) + '^';
                        matches = 0;
                    }
                    result.md += "ACGTN"[ref[r]];
                }
            }
            q += op != 'D';
            r += op != 'S' && op != 'I';
            if (previous != op) flush();
            previous = op;
            ++run;
        }
        flush();
        result.md += std::to_string(matches);
        return result;
    };
    if (n == m && !local && f.score > -two_gaps)
        return describe(std::string(n, 'M'), f.score);
    // A high mismatch count can also give a low score with no gaps.
    // Verify that case in linear time before allocating a traceback.
    if (!local && n == m) {
        int score = 0;
        for (int i = 0; i < n && score >= f.score; ++i) {
            const size_t k = batch.offsets[id] + (rev ? n - 1 - i : i);
            uint8_t b = batch.seq[k];
            if (rev && b < 4) b = 3 - b;
            if (b >= 4 || ref[i] >= 4) score -= cfg.np_penalty;
            else if (b != ref[i]) score -= batch.pen[k];
        }
        if (score == f.score) return describe(std::string(n, 'M'), score);
    }
    constexpr int unavailable = -1000000;
    struct Cell {
        int best = unavailable, ins = unavailable, del = unavailable;
        char op = 0;
        bool extend_i = false, extend_d = false;
    };
    std::vector<Cell> table((n + 1) * (m + 1));
    auto cell = [&](int i, int j) -> Cell& { return table[i * (m + 1) + j]; };
    cell(0, 0).best = 0;
    int end = n;
    for (int i = 1; i <= n; ++i) {
        if (local) cell(i, 0).best = 0;
        const size_t read_pos = batch.offsets[id] + (rev ? n - i : i - 1);
        auto base = batch.seq[read_pos];
        if (rev && base < 4) base = 3 - base;
        const bool allow_ins = i > cfg.gbar && i <= n - cfg.gbar;
        const bool allow_del = i >= cfg.gbar && i <= n - cfg.gbar;
        for (int j = 1; j <= m; ++j) {
            auto& c = cell(i, j);
            const auto r = ref[j - 1];
            const int sub = (base >= 4 || r >= 4) ? -cfg.np_penalty :
                            (base == r ? cfg.match_bonus : -int(batch.pen[read_pos]));
            c.best = cell(i - 1, j - 1).best + sub;
            c.op = 'M';
            if (allow_ins) {
                const auto& up = cell(i - 1, j);
                c.extend_i = up.ins > up.best - cfg.rfg_open;
                c.ins = (c.extend_i ? up.ins : up.best - cfg.rfg_open) - cfg.rfg_ext;
                if (c.ins > c.best) { c.best = c.ins; c.op = 'I'; }
            }
            if (allow_del) {
                const auto& left = cell(i, j - 1);
                c.extend_d = left.del > left.best - cfg.rdg_open;
                c.del = (c.extend_d ? left.del : left.best - cfg.rdg_open) - cfg.rdg_ext;
                if (c.del > c.best) { c.best = c.del; c.op = 'D'; }
            }
        }
        if (local && cell(i, m).best > cell(end, m).best) end = i;
    }

    int i = end, j = m;
    std::string ops(n - i, 'S');
    char gap = 0;
    while (j > 0) {
        const auto& c = cell(i, j);
        char op = gap ? gap : c.op;
        gap = 0;
        switch (op) {
            case 'M': --i; --j; break;
            case 'I': --i; if (c.extend_i) gap = op; break;
            case 'D': --j; if (c.extend_d) gap = op; break;
            default: throw std::runtime_error("Invalid traceback for " + batch.names[id]);
        }
        ops.push_back(op);
    }
    if (i && !local) throw std::runtime_error("Incomplete end-to-end traceback for " + batch.names[id]);
    ops.append(i, 'S');
    return describe(ops, cell(end, m).best);
}

} // namespace nvichip
