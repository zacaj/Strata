// The `used=` token every serve engine appends to its DONE / BDONE line: what that generation ACTUALLY ran with,
// after the engine's own parsing, clamps and fallbacks (terminal/serve: strata_effective reads it and guesses nothing).
// A field the engine leaves unset is left out.
#pragma once
#include <cstdio>
#include <string>

namespace strata {

struct ServeUsed {
    std::string s;
    void add(const char* key, const char* v) {
        s += s.empty() ? " used=" : ",";
        s += key;
        s += ':';
        s += v;
    }
    ServeUsed& num(const char* key, double v) { char b[32]; std::snprintf(b, sizeof b, "%.6g", v); add(key, b); return *this; }
    ServeUsed& count(const char* key, unsigned long long v) { add(key, std::to_string(v).c_str()); return *this; }
    ServeUsed& word(const char* key, const char* v) { add(key, v); return *this; }
    /// The drafter this generation drafted with ("off" when none ran) and its draft length.
    ServeUsed& draft(const char* kind, int max) {
        add("draft", kind);
        if (max > 0) count("draft_max", (unsigned long long) max);
        return *this;
    }
    /// The sampler fields of an engine's options struct (temperature top_p top_k min_p rep freq pres last_n seed: hy4's
    /// SampleOpts and its relatives).  seed 0: none drawn yet (a request cancelled in its prompt), so left out.
    template <class S>
    ServeUsed& sampling(const S& o) {
        num("temperature", o.temperature).num("top_p", o.top_p).count("top_k", (unsigned long long) o.top_k).num("min_p", o.min_p)
            .num("penalty_repeat", o.rep).num("penalty_freq", o.freq).num("penalty_present", o.pres).num("penalty_last_n", o.last_n);
        if (o.seed != 0) count("seed", o.seed);
        return *this;
    }
    const char* c_str() const { return s.c_str(); }
};

template <class S>
std::string used_tail(const S& o, const char* drafter, int draft_max) {
    ServeUsed u;
    u.sampling(o).draft(drafter, draft_max);
    return u.s;
}

}  // namespace strata
