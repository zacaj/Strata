// include/strata/spec/draft_tally.hpp - the drafting figures of one request, for its DONE line (every Strata engine):
//   drafts_depth=min:max:rounds:sum   drafts_pos=accepted:tested,accepted:tested,...
// A round is one verify that drafted at least one token; its depth is the drafts it carried.  Position d (0-based) is
// tested in a round that drafted past it, and accepted when the round's accepted run did (the same counts as llama's
// timings.draft_pos).  The server reads these by key; an engine that does not record them leaves them off the line.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace strata::spec {

struct DraftTally {
    static constexpr int kPositions = 16;

    std::int64_t rounds = 0, sum = 0, dmin = 0, dmax = 0;
    std::int64_t tested[kPositions] = {}, ok[kPositions] = {};

    // one verify round: `depth` drafts went in, `accepted` of them (a prefix) were accepted
    void record(std::int64_t depth, std::int64_t accepted) {
        if (depth <= 0) return;
        dmin = rounds == 0 ? depth : std::min(dmin, depth);
        dmax = std::max(dmax, depth);
        sum += depth;
        ++rounds;
        for (std::int64_t d = 0; d < depth && d < kPositions; ++d) {
            ++tested[d];
            ok[d] += d < accepted ? 1 : 0;
        }
    }

    // the same figures from an engine's histograms: k_hist[k] = verify cycles with k drafts (k = 0: no drafts, ignored),
    // acc_hist[a] = cycles that accepted a drafts (a >= 1 only in drafted cycles).  Both clamped at n - 1 by the engine.
    // A position's counts are the cycles past it: tested[d] = cycles with more than d drafts, ok[d] = cycles accepting more than d.
    template <class K, class A>
    void from_histograms(const K* k_hist, const A* acc_hist, int n) {
        *this = DraftTally{};
        for (int k = 1; k < n; ++k) {
            const std::int64_t c = static_cast<std::int64_t>(k_hist[k]);
            if (c <= 0) continue;
            dmin = rounds == 0 ? k : std::min<std::int64_t>(dmin, k);
            dmax = std::max<std::int64_t>(dmax, k);
            sum += c * k;
            rounds += c;
        }
        for (int d = 0; d < kPositions; ++d) {
            for (int k = d + 1; k < n; ++k) tested[d] += static_cast<std::int64_t>(k_hist[k]);
            for (int a = d + 1; a < n; ++a) ok[d] += static_cast<std::int64_t>(acc_hist[a]);
        }
    }

    // " drafts_depth=... drafts_pos=..." for the DONE line; empty when no round drafted
    std::string tail() const {
        if (rounds <= 0) return {};
        std::string s = " drafts_depth=" + std::to_string(dmin) + ":" + std::to_string(dmax) + ":" +
                        std::to_string(rounds) + ":" + std::to_string(sum) + " drafts_pos=";
        const std::int64_t width = std::min<std::int64_t>(dmax, kPositions);
        for (std::int64_t d = 0; d < width; ++d) {
            if (d) s += ",";
            s += std::to_string(ok[d]) + ":" + std::to_string(tested[d]);
        }
        return s;
    }
};

}  // namespace strata::spec
