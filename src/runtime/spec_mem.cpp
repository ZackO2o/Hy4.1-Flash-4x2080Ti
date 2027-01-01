#include "huateng/spec_mem.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace huateng {

constexpr int32_t SpecMemDrafter::kOrders[SpecMemDrafter::kNumOrders];
constexpr int32_t SpecMemDrafter::kTageOrders[SpecMemDrafter::kTageTables];

namespace {

inline bool is_media_pseudo_tok(int32_t t) { return t >= 120118 && t <= 120123; }

// Shared read-only vocabulary syntax bitset + dot-prefixed member projection table (built ONCE at load).
std::once_flag g_vocab_syntax_once;
std::vector<uint8_t> g_vocab_is_lit;
std::vector<int32_t> g_vocab_dot_tok;      // id("foo") -> id(".foo") for O(1) member rename projection
std::vector<uint8_t> g_vocab_is_rec_sep;   // 1 if token ends a line/JSON record ('\n' or '},')

inline std::string trim_leading_space_marker(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++i;
            continue;
        }
        // UTF-8 BPE space marker U+0120 (0xC4 0xA0) or SentencePiece U+2581 (0xE2 0x96 0x81)
        if (i + 1 < s.size() && static_cast<unsigned char>(s[i]) == 0xC4 && static_cast<unsigned char>(s[i + 1]) == 0xA0) {
            i += 2;
            continue;
        }
        if (i + 2 < s.size() && static_cast<unsigned char>(s[i]) == 0xE2 &&
            static_cast<unsigned char>(s[i + 1]) == 0x96 && static_cast<unsigned char>(s[i + 2]) == 0x81) {
            i += 3;
            continue;
        }
        break;
    }
    return s.substr(i);
}

inline uint64_t splitmix64_fast(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

} // namespace

void SpecMemDrafter::init_vocab_syntax(const std::vector<std::string>& id_to_piece) {
    std::call_once(g_vocab_syntax_once, [&]() {
        static const std::unordered_set<std::string> kSyntaxKeywords = {
            "def", "class", "return", "if", "elif", "else", "for", "while", "in", "not",
            "and", "or", "None", "True", "False", "self", "cls", "pass", "break", "continue",
            "import", "from", "as", "try", "except", "finally", "with", "yield", "raise", "lambda",
            "async", "await", "assert", "del", "global", "nonlocal", "is",
            "const", "auto", "int", "int32_t", "int64_t", "uint32_t", "uint64_t", "size_t",
            "float", "double", "bool", "void", "char", "struct", "enum", "union", "public",
            "private", "protected", "virtual", "override", "template", "typename", "namespace",
            "static", "inline", "constexpr", "nullptr", "true", "false", "switch", "case",
            "default", "new", "delete", "sizeof", "std", "this", "using", "typedef",
            "function", "let", "var", "export", "null", "undefined", "typeof", "instanceof",
            "SELECT", "FROM", "WHERE", "INSERT", "INTO", "VALUES", "DELETE", "UPDATE", "SET",
            "ORDER", "BY", "GROUP", "HAVING", "JOIN", "LEFT", "RIGHT", "INNER", "ON", "LIMIT",
            "CONFLICT", "DO", "EXCLUDED", "AND", "OR", "NOT", "AS", "CREATE", "TABLE",
            "dict", "list", "str", "tuple", "set", "Optional", "List", "Dict", "Any", "Tuple",
            "len", "range", "print", "super", "init", "__init__", "ttl", "key", "row", "items",
        };
        g_vocab_is_lit.assign(id_to_piece.size(), 0);
        g_vocab_dot_tok.assign(id_to_piece.size(), -1);
        g_vocab_is_rec_sep.assign(id_to_piece.size(), 0);
        std::unordered_map<std::string, int32_t> dot_piece_to_id;
        dot_piece_to_id.reserve(id_to_piece.size() / 8);
        for (size_t id = 0; id < id_to_piece.size(); ++id) {
            const std::string& p = id_to_piece[id];
            if (p.size() >= 2 && p[0] == '.' && (std::isalpha(static_cast<unsigned char>(p[1])) || p[1] == '_')) {
                dot_piece_to_id.emplace(p.substr(1), static_cast<int32_t>(id));
            }
            if (!p.empty() && (p.back() == '\n' || (p.size() >= 2 && p[p.size() - 2] == '}' && p.back() == ','))) {
                g_vocab_is_rec_sep[id] = 1;
            }
        }
        for (size_t id = 0; id < id_to_piece.size(); ++id) {
            const std::string& p = id_to_piece[id];
            if (p.empty()) { g_vocab_is_lit[id] = 1; continue; }
            // Special tags like <think>, </think>, <|im_end|>, <tool_call:opensource>
            if (p.size() >= 3 && p.front() == '<' && p.back() == '>') {
                g_vocab_is_lit[id] = 1;
                continue;
            }
            std::string core = trim_leading_space_marker(p);
            if (core.empty()) {
                // Pure whitespace / indentation token
                g_vocab_is_lit[id] = 1;
                continue;
            }
            // JSON-escaped control tokens (\\n, \\t, \\", \\\\) act as skeleton literals for Agent tool-call edits!
            if (core == "\\n" || core == "\\t" || core == "\\\"" || core == "\\\\" ||
                core == "\\n\\n" || core == "\":" || core == "\"," || core == "\\\",") {
                g_vocab_is_lit[id] = 1;
                continue;
            }
            // Pure ASCII punctuation / operators / brackets / quotes / digits
            bool all_punct_or_space = true;
            for (unsigned char c : core) {
                if (c >= 0x80 || std::isalpha(c) || c == '_') {
                    all_punct_or_space = false;
                    break;
                }
            }
            if (all_punct_or_space) {
                g_vocab_is_lit[id] = 1;
                continue;
            }
            // Map plain identifier token -> its ".ident" sibling for O(1) member rename projection
            auto dit = dot_piece_to_id.find(core);
            if (dit != dot_piece_to_id.end()) {
                g_vocab_dot_tok[id] = dit->second;
            }
            // Strip trailing simple punctuation for keyword check (e.g. "return:" or "self.")
            std::string kw = core;
            while (!kw.empty() && (kw.back() == ':' || kw.back() == '.' || kw.back() == '(' ||
                                   kw.back() == ',' || kw.back() == ';' || kw.back() == ')')) {
                kw.pop_back();
            }
            if (!kw.empty() && kSyntaxKeywords.count(kw)) {
                g_vocab_is_lit[id] = 1;
            }
        }
    });
}

bool SpecMemDrafter::is_skeleton_literal(int32_t tok) {
    if (tok < 0 || static_cast<size_t>(tok) >= g_vocab_is_lit.size()) return false;
    return g_vocab_is_lit[static_cast<size_t>(tok)] != 0;
}

SpecMemDrafter::SpecMemDrafter() {
    for (int32_t oi = 0; oi < kNumOrders; ++oi) {
        tables_[oi].resize(kSetsPerOrder);
    }
    pld_table_.resize(kPldSets);
    ring_buckets_.resize(kRingBuckets);
    skel_buckets_.resize(kSkelBuckets);
    for (int32_t ti = 0; ti < kTageTables; ++ti) {
        tage_[ti].resize(kTageSets);
    }
}

void SpecMemDrafter::index_pld_pos(size_t pos, int32_t ord) {
    if (pos + static_cast<size_t>(ord) + 2 > history_.size()) return;
    for (int32_t k = 0; k < ord + 2; ++k) {
        if (is_media_pseudo_tok(history_[pos + static_cast<size_t>(k)])) return;
    }
    const uint64_t tag = hash_ngram(&history_[pos], ord, (ord == 12) ? 7 : 6);
    const size_t set_idx = static_cast<size_t>(tag) & (kPldSets - 1);
    auto& set = pld_table_[set_idx];
    for (int32_t w = 0; w < kPldWays; ++w) {
        if (set[w].tag == tag || set[w].tag == 0) {
            set[w].tag = tag;
            set[w].pos = static_cast<int32_t>(pos);
            set[w].ord = static_cast<uint8_t>(ord);
            ++pld_indexed_count_;
            return;
        }
    }
    set[1] = set[0];
    set[0].tag = tag;
    set[0].pos = static_cast<int32_t>(pos);
    set[0].ord = static_cast<uint8_t>(ord);
    ++pld_indexed_count_;
}

uint64_t SpecMemDrafter::hash_ngram(const int32_t* p, int32_t len, int32_t order_idx) {
    uint64_t h = 0xCBF29CE484222325ULL ^ (static_cast<uint64_t>(order_idx + 1) * 0x9E3779B97F4A7C15ULL);
    for (int32_t i = 0; i < len; ++i) {
        uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(p[i]));
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0x100000001B3ULL;
    }
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33);
    return (h == 0) ? 1ULL : h;
}

uint64_t SpecMemDrafter::hash_skeleton_win(const int32_t* p, int32_t win, int32_t& out_lit_cnt) {
    uint64_t h = 0x84222325CBF29CE4ULL ^ (static_cast<uint64_t>(win) * 0xBF58476D1CE4E5B9ULL);
    int32_t lits = 0;
    for (int32_t i = 0; i < win; ++i) {
        const int32_t tok = p[i];
        uint64_t sym = 0;
        if (is_skeleton_literal(tok)) {
            ++lits;
            sym = (1ULL << 32) | static_cast<uint32_t>(tok);
        } else {
            // Canonical variable encoding: relative distance to prior occurrence in window (0 if first)
            uint32_t dist = 0;
            for (int32_t j = i - 1; j >= 0; --j) {
                if (p[j] == tok) {
                    dist = static_cast<uint32_t>(i - j);
                    break;
                }
            }
            sym = (2ULL << 32) | dist;
        }
        h = splitmix64_fast(h ^ sym);
    }
    out_lit_cnt = lits;
    return (h == 0) ? 1ULL : h;
}

void SpecMemDrafter::update_tage_at(size_t pos) {
    // Update GeoTage tables for predicting history_[pos] from preceding contexts
    if (pos < 1 || pos >= history_.size()) return;
    const int32_t actual = history_[pos];
    if (is_media_pseudo_tok(actual)) return;
    for (int32_t ti = 0; ti < kTageTables; ++ti) {
        const int32_t ord = kTageOrders[ti];
        if (pos < static_cast<size_t>(ord)) continue;
        const uint64_t h = hash_ngram(&history_[pos - static_cast<size_t>(ord)], ord, 16 + ti);
        const uint32_t idx = static_cast<uint32_t>(h) & kTageMask;
        const uint32_t t32 = static_cast<uint32_t>(h >> 32) | 1u;
        auto& ways = tage_[ti][idx];
        if (ways[0].gen == seq_gen_ && ways[0].tag32 == t32) {
            if (ways[0].pred == actual) {
                if (ways[0].conf < 3) ++ways[0].conf;
            } else {
                if (ways[0].conf > 0) --ways[0].conf;
                if (ways[0].conf == 0) { ways[0].pred = actual; ways[0].conf = 1; }
            }
            continue;
        }
        if (ways[1].gen == seq_gen_ && ways[1].tag32 == t32) {
            if (ways[1].pred == actual) {
                if (ways[1].conf < 3) ++ways[1].conf;
            } else {
                if (ways[1].conf > 0) --ways[1].conf;
                if (ways[1].conf == 0) { ways[1].pred = actual; ways[1].conf = 1; }
            }
            continue;
        }
        // Allocate into stale/weaker way
        int w = (ways[0].gen != seq_gen_) ? 0
              : ((ways[1].gen != seq_gen_) ? 1
              : ((ways[0].conf <= ways[1].conf) ? 0 : 1));
        ways[w].gen = seq_gen_;
        ways[w].tag32 = t32;
        ways[w].pred = actual;
        ways[w].conf = 1;
    }
}

void SpecMemDrafter::index_fast_structures(size_t start_idx) {
    const size_t n = history_.size();
    const bool has_syntax = !g_vocab_is_lit.empty();

    // 1. O(1) 4-Gram Exact Ring (last 16K tokens; fast O(N) on tail)
    const size_t ring_floor = (n > 16384) ? (n - 16384) : 0;
    const size_t r_beg = std::max(start_idx, ring_floor);
    if (n >= 6) {
        const size_t r_lim = n - 5;
        for (size_t i = r_beg; i <= r_lim; ++i) {
            if (is_media_pseudo_tok(history_[i]) || is_media_pseudo_tok(history_[i + 4])) continue;
            const uint64_t h = hash_ngram(&history_[i], 4, 31);
            auto& b = ring_buckets_[static_cast<uint32_t>(h) & kRingBMask];
            b.gen = seq_gen_;
            b.pos = static_cast<int32_t>(i);
        }
    }

    // 2. Parameterized Skeleton Index (6-token & 4-token windows over last 6K tokens -> < 1 ms reset!)
    if (has_syntax && n >= 8) {
        const size_t sk_floor = (n > 6144) ? (n - 6144) : 0;
        const size_t s_beg = std::max(start_idx, sk_floor);
        for (int32_t win : {kSkelWinLong, kSkelWinShort}) {
            if (n <= static_cast<size_t>(win) + 2) continue;
            const size_t s_lim = n - static_cast<size_t>(win) - 2;
            const int32_t min_lits = (win == kSkelWinLong) ? 3 : 2;
            for (size_t i = s_beg; i <= s_lim; ++i) {
                if (is_media_pseudo_tok(history_[i])) continue;
                int32_t lits = 0;
                const uint64_t h = hash_skeleton_win(&history_[i], win, lits);
                if (lits < min_lits || lits >= win) continue; // Only index genuine mixed skeleton+variable patterns!
                auto& b = skel_buckets_[static_cast<uint32_t>(h) & kSkelBMask];
                b.gen = seq_gen_;
                b.tag32 = static_cast<uint32_t>(h >> 32) | 1u;
                b.pos = static_cast<int32_t>(i);
                b.win = static_cast<uint8_t>(win);
            }
        }
    }

    // 3. Geometric TAGE online update (bounded to recent 2K tail during reset -> < 2 ms TTFT overhead!)
    const size_t t_floor = (n > 2048) ? (n - 2048) : 1;
    const size_t t_beg = std::max(start_idx, t_floor);
    for (size_t i = t_beg; i < n; ++i) {
        update_tage_at(i);
    }
}

void SpecMemDrafter::reset_sequence(const std::vector<int32_t>& prompt_tokens,
                                    const std::vector<float>* group_gate_opt) {
    history_ = prompt_tokens;
    std::fill(pld_table_.begin(), pld_table_.end(), std::array<PldAnchorSlot, kPldWays>{});
    pld_indexed_count_ = 0;
    skel_attempts_ = 0;
    skel_accepts_  = 0;
    rename_n_      = 0;

    // O(1) generation bump resets ring_buckets_, skel_buckets_, and tage_ with ZERO memset!
    if (++seq_gen_ == 0) {
        seq_gen_ = 1;
        std::fill(ring_buckets_.begin(), ring_buckets_.end(), RingBucket{});
        std::fill(skel_buckets_.begin(), skel_buckets_.end(), SkelBucket{});
        for (int32_t ti = 0; ti < kTageTables; ++ti) {
            std::fill(tage_[ti].begin(), tage_[ti].end(), std::array<TageWay, 2>{});
        }
    }

    const size_t n = history_.size();

    // Full-1M Noise-Gated Long-Range Prompt Lookup Index (n = 8, 12)
    if (n >= 14) {
        const size_t pld_lim = n - 12;
        const size_t stride = (n <= 65536) ? 1 : ((n <= 262144) ? 2 : 4);
        for (size_t i = 0; i < pld_lim; i += stride) {
            if (group_gate_opt && !group_gate_opt->empty()) {
                const size_t g = i >> 2;
                if (g < group_gate_opt->size() && (*group_gate_opt)[g] < -0.5f) {
                    i = ((g + 1) << 2) - stride;
                    continue;
                }
            }
            index_pld_pos(i, 12);
            if ((i & 1) == 0) index_pld_pos(i, 8);
        }
    }

    if (n <= 16384) {
        index_range(0);
        index_fast_structures(0);
        return;
    }

    // Long-context Shingle Habituation + Rare-Anchor Preserving Indexing
    constexpr uint32_t kShingleBits = 16384;
    std::array<uint8_t, kShingleBits / 8> seen{};
    const size_t tail_beg = n - 12288;
    for (size_t blk = 0; blk < tail_beg; blk += 64) {
        const size_t blk_end = std::min(tail_beg, blk + 64);
        if (blk_end < blk + 16) continue;
        int novel = 0, total = 0;
        for (size_t p = blk; p + 8 <= blk_end; p += 8) {
            uint64_t h = hash_ngram(&history_[p], 8, 2);
            uint32_t b0 = static_cast<uint32_t>(h & (kShingleBits - 1));
            uint32_t b1 = static_cast<uint32_t>((h >> 16) & (kShingleBits - 1));
            bool was = ((seen[b0 >> 3] & (1u << (b0 & 7u))) != 0) &&
                       ((seen[b1 >> 3] & (1u << (b1 & 7u))) != 0);
            seen[b0 >> 3] |= static_cast<uint8_t>(1u << (b0 & 7u));
            seen[b1 >> 3] |= static_cast<uint8_t>(1u << (b1 & 7u));
            ++total;
            if (!was) ++novel;
        }
        if (novel * 4 >= total) {
            for (int32_t oi = 1; oi < kNumOrders; ++oi) {
                const int32_t ord = kOrders[oi];
                const size_t lim = (blk_end > static_cast<size_t>(ord) + 2) ? (blk_end - static_cast<size_t>(ord) - 1) : blk;
                for (size_t i = blk; i < lim; i += 2) {
                    const uint64_t tag = hash_ngram(&history_[i], ord, oi);
                    const size_t set_idx = static_cast<size_t>(tag) & (kSetsPerOrder - 1);
                    auto& set = tables_[oi][set_idx];
                    const int32_t avail = static_cast<int32_t>(
                        std::min<size_t>(static_cast<size_t>(kMaxCont), n - (i + static_cast<size_t>(ord))));
                    if (avail < 3) continue;
                    int32_t found = -1, victim = 0;
                    uint32_t min_sc = 0xFFFFFFFFu;
                    for (int32_t w = 0; w < kWays; ++w) {
                        if (set[w].tag == tag) { found = w; break; }
                        if (set[w].tag == 0) { victim = w; min_sc = 0; break; }
                        uint32_t sc = static_cast<uint32_t>(set[w].hits) + static_cast<uint32_t>(set[w].accepts) * 4u;
                        if (sc < min_sc) { min_sc = sc; victim = w; }
                    }
                    auto& e = set[(found >= 0) ? found : victim];
                    e.tag = tag;
                    for (int32_t j = 0; j < avail; ++j) e.cont[j] = history_[i + static_cast<size_t>(ord) + j];
                    e.len = static_cast<uint8_t>(avail);
                    if (found >= 0) { if (e.hits < 65535) ++e.hits; }
                    else { e.hits = 1; e.attempts = 0; e.accepts = 0; }
                }
            }
        }
    }
    index_range(tail_beg);
    index_fast_structures(tail_beg);
}

void SpecMemDrafter::reset_or_extend(const std::vector<int32_t>& prompt_tokens,
                                     const std::vector<float>* group_gate_opt) {
    const size_t old_n = history_.size();
    const size_t new_n = prompt_tokens.size();
    if (old_n >= 1024 && new_n >= old_n && new_n - old_n <= 4096 &&
        std::memcmp(history_.data(), prompt_tokens.data(), old_n * sizeof(int32_t)) == 0) {
        if (new_n > old_n) {
            std::vector<int32_t> delta(prompt_tokens.begin() + static_cast<ptrdiff_t>(old_n), prompt_tokens.end());
            append_accepted(delta);
        }
        return;
    }
    reset_sequence(prompt_tokens, group_gate_opt);
}

void SpecMemDrafter::seed_prediction(const std::vector<int32_t>& pred_tokens) {
    const size_t n = pred_tokens.size();
    if (n < 4) return;
    for (int32_t oi = 0; oi < kNumOrders; ++oi) {
        const int32_t ord = kOrders[oi];
        if (n <= static_cast<size_t>(ord) + 1) continue;
        const size_t lim = n - static_cast<size_t>(ord);
        for (size_t i = 0; i < lim; ++i) {
            const uint64_t tag = hash_ngram(&pred_tokens[i], ord, oi);
            const size_t set_idx = static_cast<size_t>(tag) & (kSetsPerOrder - 1);
            auto& set = tables_[oi][set_idx];
            const int32_t avail = static_cast<int32_t>(
                std::min<size_t>(static_cast<size_t>(kMaxCont), n - (i + static_cast<size_t>(ord))));
            if (avail < 2) continue;
            int32_t found = -1, victim = 0;
            uint32_t min_sc = 0xFFFFFFFFu;
            for (int32_t w = 0; w < kWays; ++w) {
                if (set[w].tag == tag) { found = w; break; }
                if (set[w].tag == 0) { victim = w; min_sc = 0; break; }
                uint32_t sc = static_cast<uint32_t>(set[w].hits) + static_cast<uint32_t>(set[w].accepts) * 4u;
                if (sc < min_sc) { min_sc = sc; victim = w; }
            }
            auto& e = set[(found >= 0) ? found : victim];
            e.tag = tag;
            for (int32_t j = 0; j < avail; ++j) e.cont[j] = pred_tokens[i + static_cast<size_t>(ord) + j];
            e.len = static_cast<uint8_t>(avail);
            e.hits = 8;
            e.attempts = 0;
            e.accepts = 0;
        }
    }
}

void SpecMemDrafter::append_accepted(const std::vector<int32_t>& accepted_tokens) {
    if (accepted_tokens.empty()) return;
    const size_t prev = history_.size();
    history_.insert(history_.end(), accepted_tokens.begin(), accepted_tokens.end());
    const size_t back = static_cast<size_t>(kOrders[kNumOrders - 1] + kMaxCont);
    const size_t start = (prev > back) ? (prev - back) : 0;
    index_range(start);
    const size_t fast_start = (prev > 8) ? (prev - 8) : 0;
    index_fast_structures(fast_start);
    const size_t pld_start = (prev > 14) ? (prev - 14) : 0;
    const size_t n = history_.size();
    for (size_t i = pld_start; i + 12 < n; ++i) {
        index_pld_pos(i, 12);
        index_pld_pos(i, 8);
    }
}

void SpecMemDrafter::index_range(size_t start_idx) {
    const size_t n = history_.size();
    if (n < 5) return;
    for (int32_t oi = 0; oi < kNumOrders; ++oi) {
        const int32_t ord = kOrders[oi];
        if (n <= static_cast<size_t>(ord) + 1) continue;
        const size_t limit = n - static_cast<size_t>(ord) - 1;
        for (size_t i = start_idx; i < limit; ++i) {
            const uint64_t tag = hash_ngram(&history_[i], ord, oi);
            const size_t set_idx = static_cast<size_t>(tag) & (kSetsPerOrder - 1);
            auto& set = tables_[oi][set_idx];
            const int32_t avail = static_cast<int32_t>(
                std::min<size_t>(static_cast<size_t>(kMaxCont), n - (i + static_cast<size_t>(ord))));
            if (avail < 2) continue;

            int32_t found = -1;
            int32_t victim = 0;
            uint32_t min_score = 0xFFFFFFFFu;
            for (int32_t w = 0; w < kWays; ++w) {
                if (set[w].tag == tag) { found = w; break; }
                if (set[w].tag == 0) { victim = w; min_score = 0; break; }
                uint32_t sc = static_cast<uint32_t>(set[w].hits) + static_cast<uint32_t>(set[w].accepts) * 4u;
                if (sc < min_score) { min_score = sc; victim = w; }
            }
            if (found >= 0) {
                auto& e = set[found];
                if (e.hits < 65535) ++e.hits;
                for (int32_t j = 0; j < avail; ++j) e.cont[j] = history_[i + static_cast<size_t>(ord) + j];
                e.len = static_cast<uint8_t>(avail);
            } else {
                auto& e = set[victim];
                e.tag = tag;
                for (int32_t j = 0; j < avail; ++j) e.cont[j] = history_[i + static_cast<size_t>(ord) + j];
                e.len = static_cast<uint8_t>(avail);
                e.hits = 1;
                e.attempts = 0;
                e.accepts = 0;
            }
        }
    }
}

int32_t SpecMemDrafter::query_ring4_virtual(const int32_t* tail4, int32_t max_draft,
                                            std::vector<int32_t>& out) const {
    const size_t n = history_.size();
    if (n < 6 || max_draft <= 0) return 0;
    const uint64_t h = hash_ngram(tail4, 4, 31);
    const auto& b = ring_buckets_[static_cast<uint32_t>(h) & kRingBMask];
    if (b.gen != seq_gen_ || b.pos < 0) return 0;
    const size_t pos = static_cast<size_t>(b.pos);
    if (pos + 6 > n) return 0;
    if (std::memcmp(&history_[pos], tail4, 4 * sizeof(int32_t)) != 0) return 0;
    const int32_t avail = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(max_draft), n - (pos + 4)));
    out.clear();
    out.reserve(static_cast<size_t>(avail));
    for (int32_t k = 0; k < avail; ++k) {
        const int32_t t = history_[pos + 4 + static_cast<size_t>(k)];
        if (is_media_pseudo_tok(t)) break;
        out.push_back(t);
    }
    return static_cast<int32_t>(out.size());
}

int32_t SpecMemDrafter::query_skeleton_virtual(const int32_t* suffix, int32_t suffix_len,
                                               int32_t max_draft, std::vector<int32_t>& out,
                                               bool require_sub) const {
    out.clear();
    if (g_vocab_is_lit.empty() || max_draft <= 0 || history_.size() < 10) return 0;
    // Adaptive safety gate if skeleton matches underperform on an unusual prompt
    if (skel_attempts_ >= 6 && skel_accepts_ * 100u < skel_attempts_ * 35u) return 0;

    const size_t n = history_.size();
    for (int32_t win : {kSkelWinLong, kSkelWinShort}) {
        if (suffix_len < win) continue;
        const int32_t* needle = suffix + (suffix_len - win);
        int32_t lits = 0;
        const uint64_t h = hash_skeleton_win(needle, win, lits);
        const int32_t min_lits = (win == kSkelWinLong) ? 3 : 2;
        if (lits < min_lits || lits >= win) continue;
        const auto& b = skel_buckets_[static_cast<uint32_t>(h) & kSkelBMask];
        const uint32_t want_tag = static_cast<uint32_t>(h >> 32) | 1u;
        if (b.gen != seq_gen_ || b.tag32 != want_tag || b.win != static_cast<uint8_t>(win) || b.pos < 0) continue;

        const size_t pos = static_cast<size_t>(b.pos);
        if (pos + static_cast<size_t>(win) + 2 > n) continue;

        // Verify exact skeleton match AND construct bijection src_var -> dst_var over extended lookback!
        int32_t map_src[16], map_dst[16];
        int32_t map_n = 0;
        bool valid = true;
        bool has_renamed_var = false;

        auto bind_pair = [&](int32_t s_tok, int32_t d_tok) -> bool {
            for (int32_t i = 0; i < map_n; ++i) {
                if (map_src[i] == s_tok) return map_dst[i] == d_tok;
                if (map_dst[i] == d_tok) return map_src[i] == s_tok;
            }
            if (map_n < 16) {
                map_src[map_n] = s_tok;
                map_dst[map_n] = d_tok;
                ++map_n;
            }
            if (s_tok != d_tok) has_renamed_var = true;
            return true;
        };

        for (int32_t i = 0; i < win; ++i) {
            const int32_t st = history_[pos + static_cast<size_t>(i)];
            const int32_t dt = needle[i];
            const bool sl = is_skeleton_literal(st);
            const bool dl = is_skeleton_literal(dt);
            if (sl != dl) { valid = false; break; }
            if (sl) {
                if (st != dt) { valid = false; break; }
            } else {
                if (!bind_pair(st, dt)) { valid = false; break; }
            }
        }
        if (!valid) continue;

        // Opportunistically harvest extra variable bindings up to 16 tokens before the matched anchor
        // (e.g. class/method name renamed 10 tokens earlier -> unlocks whole method bodies!)
        const int32_t lookback = std::min<int32_t>(
            std::min<int32_t>(static_cast<int32_t>(pos), suffix_len - win), 16);
        for (int32_t back = 1; back <= lookback; ++back) {
            const int32_t st = history_[pos - static_cast<size_t>(back)];
            const int32_t dt = suffix[suffix_len - win - back];
            const bool sl = is_skeleton_literal(st);
            const bool dl = is_skeleton_literal(dt);
            if (sl != dl) break;
            if (sl) {
                if (st != dt) break;
            } else {
                if (!bind_pair(st, dt)) break;
            }
        }

        if (require_sub && !has_renamed_var) continue;

        // Record learned rename pairs + project ".member" spellings into the session rename table
        auto record_session_rename = [&](int32_t s_tok, int32_t d_tok) {
            if (s_tok == d_tok || s_tok < 0 || d_tok < 0) return;
            for (int32_t ri = 0; ri < rename_n_; ++ri) {
                if (rename_src_[ri] == s_tok) {
                    if (rename_dst_[ri] == d_tok) {
                        if (rename_hits_[ri] < 255) ++rename_hits_[ri];
                    } else if (rename_hits_[ri] <= 1) {
                        rename_dst_[ri] = d_tok;
                        rename_hits_[ri] = 1;
                    }
                    return;
                }
            }
            if (rename_n_ < kMaxSessionRenames) {
                rename_src_[rename_n_]  = s_tok;
                rename_dst_[rename_n_]  = d_tok;
                rename_hits_[rename_n_] = 1;
                ++rename_n_;
            }
        };
        for (int32_t m = 0; m < map_n; ++m) {
            if (map_src[m] != map_dst[m]) {
                record_session_rename(map_src[m], map_dst[m]);
                if (static_cast<size_t>(map_src[m]) < g_vocab_dot_tok.size() &&
                    static_cast<size_t>(map_dst[m]) < g_vocab_dot_tok.size()) {
                    const int32_t ds = g_vocab_dot_tok[static_cast<size_t>(map_src[m])];
                    const int32_t dd = g_vocab_dot_tok[static_cast<size_t>(map_dst[m])];
                    if (ds >= 0 && dd >= 0 && ds != dd) record_session_rename(ds, dd);
                }
            }
        }

        // Roll forward from pos + win translating local + session-learned variables and copying literals
        const size_t avail = std::min<size_t>(static_cast<size_t>(max_draft), n - (pos + static_cast<size_t>(win)));
        out.reserve(avail);
        for (size_t k = 0; k < avail; ++k) {
            const int32_t st = history_[pos + static_cast<size_t>(win) + k];
            if (is_media_pseudo_tok(st)) break;
            if (is_skeleton_literal(st)) {
                out.push_back(st);
            } else {
                int32_t mapped = -1;
                for (int32_t m = 0; m < map_n; ++m) {
                    if (map_src[m] == st) { mapped = map_dst[m]; break; }
                }
                if (mapped < 0) {
                    for (int32_t ri = 0; ri < rename_n_; ++ri) {
                        if (rename_src_[ri] == st) { mapped = rename_dst_[ri]; break; }
                    }
                }
                if (mapped < 0) break; // Strict unmapped-variable stop!
                out.push_back(mapped);
            }
        }
        if (static_cast<int32_t>(out.size()) >= 2) {
            return win;
        }
        out.clear();
    }
    return 0;
}

int32_t SpecMemDrafter::query_tage_rollout(const std::vector<int32_t>& extra_toks,
                                           int32_t max_draft, std::vector<int32_t>& out,
                                           uint8_t min_conf) const {
    out.clear();
    if (max_draft <= 0 || history_.empty()) return 0;

    // Build tiny stack ring of last 13 + max_draft tokens (zero heap allocations!)
    int32_t buf[48];
    int32_t len = 0;
    const int32_t need_hist = std::max<int32_t>(0, 14 - static_cast<int32_t>(extra_toks.size()));
    const size_t h_take = std::min<size_t>(history_.size(), static_cast<size_t>(need_hist));
    for (size_t i = history_.size() - h_take; i < history_.size(); ++i) buf[len++] = history_[i];
    const size_t e_start = (extra_toks.size() > 14) ? (extra_toks.size() - 14) : 0;
    for (size_t i = e_start; i < extra_toks.size() && len < 32; ++i) buf[len++] = extra_toks[i];

    int32_t max_ord_hit = 0;
    for (int32_t step = 0; step < max_draft && len < 48; ++step) {
        int32_t pred = -1;
        int32_t hit_ord = 0;
        for (int32_t ti = kTageTables - 1; ti >= 0; --ti) {
            const int32_t ord = kTageOrders[ti];
            if (len < ord) continue;
            const uint64_t h = hash_ngram(&buf[len - ord], ord, 16 + ti);
            const uint32_t idx = static_cast<uint32_t>(h) & kTageMask;
            const uint32_t t32 = static_cast<uint32_t>(h >> 32) | 1u;
            const auto& ways = tage_[ti][idx];
            for (int w = 0; w < 2; ++w) {
                if (ways[w].gen == seq_gen_ && ways[w].tag32 == t32 && ways[w].conf >= min_conf &&
                    ways[w].pred >= 0 && !is_media_pseudo_tok(ways[w].pred)) {
                    pred = ways[w].pred;
                    hit_ord = ord;
                    break;
                }
            }
            if (pred >= 0) break;
        }
        if (pred < 0) break;
        if (step == 0) max_ord_hit = hit_ord;
        out.push_back(pred);
        buf[len++] = pred;
    }
    return max_ord_hit;
}

SpecMemDrafter::ProposeHit SpecMemDrafter::propose(
    int32_t max_draft, std::vector<int32_t>& out_draft, int32_t min_order) const {
    out_draft.clear();
    const size_t n = history_.size();
    if (n < 3 || max_draft <= 0) return {};

    // 1. Fast recent-window exact suffix match for long verbatim copies (orders 12 -> max(min_order, 6))
    const int32_t scan_min_ord = std::max<int32_t>(min_order, 6);
    const int32_t max_ord = std::min<int32_t>(12, static_cast<int32_t>(n) - 1);
    const int64_t scan_floor = std::max<int64_t>(0, static_cast<int64_t>(n) - 8192);
    for (int32_t ord = max_ord; ord >= scan_min_ord; --ord) {
        const int32_t* needle = &history_[n - static_cast<size_t>(ord)];
        for (int64_t pos = static_cast<int64_t>(n) - ord - 1; pos >= scan_floor; --pos) {
            if (history_[static_cast<size_t>(pos)] == needle[0] &&
                std::memcmp(&history_[static_cast<size_t>(pos)], needle,
                            static_cast<size_t>(ord) * sizeof(int32_t)) == 0) {
                int32_t avail = static_cast<int32_t>(
                    std::min<int64_t>(max_draft, static_cast<int64_t>(n) - (pos + ord)));
                int32_t safe_avail = 0;
                while (safe_avail < avail && !is_media_pseudo_tok(history_[static_cast<size_t>(pos + ord + safe_avail)])) {
                    ++safe_avail;
                }
                if (safe_avail >= 2) {
                    out_draft.assign(history_.begin() + pos + ord, history_.begin() + pos + ord + safe_avail);
                    return {ord, -1, 0, false};
                }
            }
        }
    }

    // 1B. O(1) Full-1M Noise-Gated Long-Range PLD Anchor Lookup (ord = 12, then 8)
    if (pld_indexed_count_ > 0 && n > 8192) {
        const int32_t pld_ords[2] = {12, 8};
        for (int32_t p_i = 0; p_i < 2; ++p_i) {
            const int32_t ord = pld_ords[p_i];
            if (ord < min_order || n <= static_cast<size_t>(ord) + 2) continue;
            const int32_t* needle = &history_[n - static_cast<size_t>(ord)];
            const uint64_t tag = hash_ngram(needle, ord, (ord == 12) ? 7 : 6);
            const size_t set_idx = static_cast<size_t>(tag) & (kPldSets - 1);
            const auto& set = pld_table_[set_idx];
            for (int32_t w = 0; w < kPldWays; ++w) {
                if (set[w].tag == tag && set[w].ord == static_cast<uint8_t>(ord) && set[w].pos >= 0) {
                    const size_t pos = static_cast<size_t>(set[w].pos);
                    if (pos + static_cast<size_t>(ord) + 2 <= n &&
                        std::memcmp(&history_[pos], needle, static_cast<size_t>(ord) * sizeof(int32_t)) == 0) {
                        const int32_t avail = static_cast<int32_t>(
                            std::min<size_t>(static_cast<size_t>(max_draft), n - (pos + static_cast<size_t>(ord))));
                        int32_t safe_avail = 0;
                        while (safe_avail < avail && !is_media_pseudo_tok(history_[pos + static_cast<size_t>(ord) + static_cast<size_t>(safe_avail)])) {
                            ++safe_avail;
                        }
                        if (safe_avail >= 2) {
                            out_draft.assign(history_.begin() + pos + ord, history_.begin() + pos + ord + safe_avail);
                            return {ord, -1, 0, false};
                        }
                    }
                }
            }
        }
    }

    // 1C. O(1) Generation-Stamped 4-Gram Exact Ring (fast prompt + <think> echo!)
    if (min_order <= 4 && n >= 6) {
        if (query_ring4_virtual(&history_[n - 4], max_draft, out_draft) >= 3) {
            return {4, -1, 0, false};
        }
        out_draft.clear();
    }

    // 2. O(1) 4-Way Multi-Order {12 -> 8 -> 5 -> 3} LFU lookup with confidence gating
    for (int32_t oi = kNumOrders - 1; oi >= 0; --oi) {
        const int32_t ord = kOrders[oi];
        if (ord < min_order || n < static_cast<size_t>(ord)) continue;
        const uint64_t tag = hash_ngram(&history_[n - static_cast<size_t>(ord)], ord, oi);
        const size_t set_idx = static_cast<size_t>(tag) & (kSetsPerOrder - 1);
        const auto& set = tables_[oi][set_idx];
        for (int32_t w = 0; w < kWays; ++w) {
            const auto& e = set[w];
            if (e.tag == tag && e.len >= 2) {
                if (e.attempts >= 4 && static_cast<uint32_t>(e.accepts) * 100u < static_cast<uint32_t>(e.attempts) * 35u) {
                    continue;
                }
                if (ord == 3 && e.hits < 2 && e.accepts == 0) continue;
                const int32_t take = std::min<int32_t>(max_draft, static_cast<int32_t>(e.len));
                out_draft.assign(e.cont, e.cont + take);
                return {ord, oi, tag, false};
            }
        }
    }

    // 3. Parameterized Skeleton Matcher (catches renamed variables/fields in Code Refactor & JSON!)
    if (n >= 10) {
        const size_t take_suf = std::min<size_t>(n, 24);
        const int32_t sk_win = query_skeleton_virtual(
            &history_[n - take_suf], static_cast<int32_t>(take_suf), max_draft, out_draft, true);
        if (sk_win >= kSkelWinShort && static_cast<int32_t>(out_draft.size()) >= 3) {
            return {sk_win, -2, 0, true};
        }
        out_draft.clear();
    }

    // 3B. 3-Record Repeating Structural Prefix Predictor (JSON arrays, bullet/numbered lists, zero extra RAM!)
    if (n >= 16) {
        const int32_t tmpl_n = query_record_template(std::min<int32_t>(max_draft, 8), out_draft);
        if (tmpl_n >= 2) {
            return {tmpl_n, -1, 0, false};
        }
        out_draft.clear();
    }

    // 4. High-Confidence Geometric TAGE Rollout (catches repeated prose phrases & JSON key sequences)
    if (min_order <= 3) {
        static const std::vector<int32_t> kEmptyExtra;
        const int32_t t_ord = query_tage_rollout(kEmptyExtra, std::min<int32_t>(max_draft, 6), out_draft, 2);
        if (t_ord >= 2 && static_cast<int32_t>(out_draft.size()) >= 2) {
            return {t_ord, -3, 0, false};
        }
        out_draft.clear();
    }
    return {};
}

int32_t SpecMemDrafter::propose_tail_chain(const std::vector<int32_t>& extra_toks,
                                           int32_t max_ext,
                                           std::vector<int32_t>& out_ext) const {
    out_ext.clear();
    if (max_ext <= 0 || extra_toks.empty() || history_.size() < 6) return 0;

    // Build virtual suffix [history_tail || extra_toks] on stack (zero heap alloc!)
    int32_t suf[40];
    int32_t slen = 0;
    const int32_t e_n = static_cast<int32_t>(extra_toks.size());
    const int32_t h_need = std::max<int32_t>(0, 24 - e_n);
    const size_t h_take = std::min<size_t>(history_.size(), static_cast<size_t>(h_need));
    for (size_t i = history_.size() - h_take; i < history_.size(); ++i) suf[slen++] = history_[i];
    const int32_t e_beg = (e_n > 24) ? (e_n - 24) : 0;
    for (int32_t i = e_beg; i < e_n && slen < 40; ++i) suf[slen++] = extra_toks[static_cast<size_t>(i)];

    // 1. Exact O(1) 4-gram ring continuation after DFly2.1 leaf
    if (slen >= 4 && query_ring4_virtual(&suf[slen - 4], max_ext, out_ext) >= 2) {
        return static_cast<int32_t>(out_ext.size());
    }
    out_ext.clear();

    // 2. Parameterized Skeleton continuation after DFly2.1 leaf (gold for code refactoring & JSON!)
    if (slen >= kSkelWinShort && query_skeleton_virtual(suf, slen, max_ext, out_ext, false) >= kSkelWinShort &&
        static_cast<int32_t>(out_ext.size()) >= 2) {
        return static_cast<int32_t>(out_ext.size());
    }
    out_ext.clear();

    // 3. High-confidence GeoTage (conf >= 2, order >= 3) rollout after DFly2.1 leaf
    const int32_t t_ord = query_tage_rollout(extra_toks, max_ext, out_ext, 2);
    if (t_ord >= 3 && static_cast<int32_t>(out_ext.size()) >= 2) {
        return static_cast<int32_t>(out_ext.size());
    }
    out_ext.clear();
    return 0;
}

int32_t SpecMemDrafter::query_record_template(int32_t max_draft, std::vector<int32_t>& out) const {
    out.clear();
    const size_t n = history_.size();
    if (n < 16 || max_draft < 2 || g_vocab_is_rec_sep.empty()) return 0;
    const int32_t last_tok = history_[n - 1];
    if (last_tok < 0 || static_cast<size_t>(last_tok) >= g_vocab_is_rec_sep.size() ||
        g_vocab_is_rec_sep[static_cast<size_t>(last_tok)] == 0) {
        return 0;
    }
    // Locate the previous 2 identical record boundaries within the last 512 tokens
    size_t seps[2] = {};
    int found = 0;
    const size_t floor = (n > 512) ? (n - 512) : 0;
    for (size_t i = n - 2; i > floor && found < 2; --i) {
        if (history_[i] == last_tok) {
            seps[found++] = i;
        }
    }
    if (found < 2) return 0;
    const size_t r1 = seps[0] + 1;
    const size_t r0 = seps[1] + 1;
    const size_t len1 = (n - 1) - r1;
    const size_t len0 = seps[0] - r0;
    const size_t lim = std::min<size_t>(static_cast<size_t>(max_draft), std::min(len0, len1));
    if (lim < 2) return 0;
    size_t match = 0;
    while (match < lim && history_[r0 + match] == history_[r1 + match] &&
           !is_media_pseudo_tok(history_[r1 + match])) {
        ++match;
    }
    if (match < 2) return 0;
    out.assign(history_.begin() + static_cast<ptrdiff_t>(r1),
               history_.begin() + static_cast<ptrdiff_t>(r1 + match));
    return static_cast<int32_t>(match);
}

void SpecMemDrafter::observe_feedback(const ProposeHit& hit, bool accepted_any) {
    if (hit.is_skeleton || hit.order_idx == -2) {
        ++skel_attempts_;
        if (accepted_any) ++skel_accepts_;
        return;
    }
    if (hit.order_idx < 0 || hit.order_idx >= kNumOrders || hit.tag == 0) return;
    const size_t set_idx = static_cast<size_t>(hit.tag) & (kSetsPerOrder - 1);
    auto& set = tables_[hit.order_idx][set_idx];
    for (int32_t w = 0; w < kWays; ++w) {
        if (set[w].tag == hit.tag) {
            if (set[w].attempts < 65535) ++set[w].attempts;
            if (accepted_any && set[w].accepts < 65535) ++set[w].accepts;
            break;
        }
    }
}

} // namespace huateng
