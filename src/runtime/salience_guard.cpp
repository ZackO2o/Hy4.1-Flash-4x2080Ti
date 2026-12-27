#include "huateng/salience_guard.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <random>

namespace huateng {

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t process_tenant_nonce() {
    static const uint64_t kNonce = []() {
        std::random_device rd;
        uint64_t a = static_cast<uint64_t>(rd());
        uint64_t b = static_cast<uint64_t>(rd());
        return splitmix64((a << 32) ^ b ^ 0xA5C3F19D27E4B801ULL);
    }();
    return kNonce;
}

inline bool is_sym_char(unsigned char c) {
    return std::isalnum(c) || c == '_' || c == '-' || c >= 0x80;
}

// Compute 0th-order Shannon byte entropy H0 in bits/byte over [data, data + len).
float byte_shannon_h0(const uint8_t* data, size_t len) {
    if (len < 16) return 0.0f;
    uint32_t freq[256] = {};
    for (size_t i = 0; i < len; ++i) ++freq[data[i]];
    const float inv_n = 1.0f / static_cast<float>(len);
    float h = 0.0f;
    for (int b = 0; b < 256; ++b) {
        if (freq[b] > 0) {
            float p = static_cast<float>(freq[b]) * inv_n;
            h -= p * std::log2(p);
        }
    }
    return h;
}

// Check if a decoded token or short span looks like a high-leverage identifier/number/polarity anchor.
bool is_salient_symbol(const std::string& sym) {
    if (sym.size() < 3) return false;
    bool has_digit = false;
    bool has_alpha = false;
    bool has_sep = false;
    bool has_upper = false;
    bool has_non_ascii = false;
    for (unsigned char c : sym) {
        if (std::isdigit(c)) has_digit = true;
        else if (std::isalpha(c)) {
            has_alpha = true;
            if (std::isupper(c)) has_upper = true;
        } else if (c == '-' || c == '_') has_sep = true;
        else if (c >= 0x80) has_non_ascii = true;
    }
    // Structured IDs / codes / hex / UUID fragments / version pins (e.g. HT-32K-5519, CTR-8841, a1b2c3d4)
    if (has_digit && (has_alpha || has_sep) && sym.size() >= 4) return true;
    // Pure multi-digit exact numeric facts (dates, counts, ports, amounts >= 4 digits)
    if (has_digit && !has_alpha && sym.size() >= 4) return true;
    // Long ALL_CAPS or Camel/snake identifiers (constants, function/variable names)
    if ((has_sep && has_alpha && sym.size() >= 6) || (has_upper && has_alpha && sym.size() >= 6)) return true;
    // Rare CJK multi-character entities (>= 2 CJK chars = >= 6 UTF-8 bytes)
    if (has_non_ascii && sym.size() >= 6) return true;
    return false;
}

bool is_polarity_or_logic_piece(const std::string& piece) {
    if (piece.find(">=") != std::string::npos || piece.find("<=") != std::string::npos ||
        piece.find("!=") != std::string::npos || piece.find("==") != std::string::npos) {
        return true;
    }
    // Lowercase ASCII check for compact high-stakes polarity/guard tokens
    std::string lo;
    lo.reserve(piece.size());
    for (unsigned char c : piece) {
        if (std::isalpha(c)) lo.push_back(static_cast<char>(std::tolower(c)));
    }
    if (lo == "false" || lo == "deny" || lo == "reject" || lo == "forbid" ||
        lo == "prohibit" || lo == "prohibited" || lo == "never" || lo == "unless" ||
        lo == "except" || lo == "void" || lo == "revoke" || lo == "revoked" ||
        lo == "override" || lo == "admin") {
        return true;
    }
    if (piece.find("\xE7\xA6\x81\xE6\xAD\xA2") != std::string::npos || // 禁止
        piece.find("\xE4\xB8\x8D\xE5\xBE\x97") != std::string::npos || // 不得
        piece.find("\xE5\xBF\x85\xE9\xA1\xBB") != std::string::npos || // 必须
        piece.find("\xE5\xBC\x82\xE5\xB8\xB8") != std::string::npos) { // 异常
        return true;
    }
    return false;
}

void extract_whole_symbols_from_text(const std::string& text,
                                     std::vector<std::pair<std::string, size_t>>& out) {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        while (i < n && !is_sym_char(static_cast<unsigned char>(text[i]))) ++i;
        size_t beg = i;
        while (i < n && is_sym_char(static_cast<unsigned char>(text[i]))) ++i;
        if (i > beg) {
            size_t b = beg, e = i;
            while (b < e && (text[b] == '-' || text[b] == '_')) ++b;
            while (e > b && (text[e - 1] == '-' || text[e - 1] == '_')) --e;
            if (e > b) {
                std::string s = text.substr(b, e - b);
                if (is_salient_symbol(s)) out.push_back({std::move(s), (b + e) >> 1});
            }
        }
    }
}

} // namespace

uint64_t hash_whole_symbol_64(const std::string& raw) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : raw) {
        unsigned char lc = (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + 32) : c;
        h ^= lc;
        h *= 1099511628211ULL;
    }
    uint64_t res = splitmix64(h);
    return (res == 0) ? 1ULL : res;
}

uint64_t compute_tenant_isolation_tag(const std::string& tenant_key) {
    if (tenant_key.empty()) return 0ULL;
    uint64_t h = process_tenant_nonce() ^ 0x517CC1B727220A95ULL;
    for (unsigned char c : tenant_key) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    uint64_t tag = splitmix64(h ^ process_tenant_nonce());
    return (tag == 0) ? 1ULL : tag;
}

void EvictionSymbolBloom::clear() {
    bits_.fill(0);
    set_bits_ = 0;
    evicted_count_ = 0;
    saturated_ = false;
    anchor_pos_.clear();
}

void EvictionSymbolBloom::insert_evicted(uint64_t sym_hash, int32_t tok_pos) {
    if (sym_hash == 0) return;
    const uint32_t h1 = static_cast<uint32_t>(sym_hash & (kBloomBits - 1));
    const uint32_t h2 = (static_cast<uint32_t>((sym_hash >> 32) & (kBloomBits - 1)) | 1u);
    for (int k = 0; k < kNumProbes; ++k) {
        const uint32_t bit = (h1 + static_cast<uint32_t>(k) * h2) & (kBloomBits - 1);
        const uint8_t mask = static_cast<uint8_t>(1u << (bit & 7u));
        uint8_t& byte = bits_[bit >> 3];
        if ((byte & mask) == 0) {
            byte |= mask;
            ++set_bits_;
        }
    }
    ++evicted_count_;
    if (fill_ratio() > kSatLimit) saturated_ = true;
    if (anchor_pos_.size() < kMaxAnchors) {
        anchor_pos_[sym_hash] = tok_pos;
    }
}

bool EvictionSymbolBloom::contains(uint64_t sym_hash) const {
    if (sym_hash == 0 || evicted_count_ == 0) return false;
    const uint32_t h1 = static_cast<uint32_t>(sym_hash & (kBloomBits - 1));
    const uint32_t h2 = (static_cast<uint32_t>((sym_hash >> 32) & (kBloomBits - 1)) | 1u);
    for (int k = 0; k < kNumProbes; ++k) {
        const uint32_t bit = (h1 + static_cast<uint32_t>(k) * h2) & (kBloomBits - 1);
        if ((bits_[bit >> 3] & static_cast<uint8_t>(1u << (bit & 7u))) == 0) return false;
    }
    return true;
}

float EvictionSymbolBloom::fill_ratio() const {
    return static_cast<float>(set_bits_) / static_cast<float>(kBloomBits);
}

bool EvictionSymbolBloom::probe_query_anchors(const std::vector<int32_t>& query_ids,
                                              const BpeTokenizer& tok,
                                              std::vector<int32_t>& out_hit_tok_positions,
                                              size_t max_hits) const {
    out_hit_tok_positions.clear();
    if (evicted_count_ == 0 || query_ids.empty()) return false;
    // Decode only the trailing query slice (<= 512 tokens -> < 20 us!)
    const size_t beg = (query_ids.size() > 512) ? (query_ids.size() - 512) : 0;
    std::string qtxt;
    qtxt.reserve((query_ids.size() - beg) * 5);
    for (size_t i = beg; i < query_ids.size(); ++i) {
        qtxt += tok.decode_token(query_ids[i]);
    }
    std::vector<std::pair<std::string, size_t>> syms;
    extract_whole_symbols_from_text(qtxt, syms);
    for (const auto& sp : syms) {
        if (out_hit_tok_positions.size() >= max_hits) break;
        const uint64_t h = hash_whole_symbol_64(sp.first);
        if (contains(h)) {
            auto it = anchor_pos_.find(h);
            if (it != anchor_pos_.end()) {
                if (std::find(out_hit_tok_positions.begin(), out_hit_tok_positions.end(), it->second) ==
                    out_hit_tok_positions.end()) {
                    out_hit_tok_positions.push_back(it->second);
                }
            }
        }
    }
    return saturated_;
}

PromptSalienceProfile analyze_prompt_salience_cpu(const std::vector<int32_t>& ids,
                                                  const BpeTokenizer& tok,
                                                  int32_t max_groups) {
    PromptSalienceProfile prof;
    const int32_t L = static_cast<int32_t>(ids.size());
    const int32_t G = std::min<int32_t>(max_groups, L >> 2);
    if (G <= 0) return prof;
    prof.group_gate.assign(static_cast<size_t>(G), 0.0f);

    // Bounded 8,192-bit ephemeral 8-token shingle table (1 KB stack/heap!) for boilerplate habituation.
    constexpr uint32_t kShingleBits = 16384;
    std::array<uint8_t, kShingleBits / 8> seen_shingles{};
    auto test_and_mark_shingle = [&](int32_t pos) -> bool {
        if (pos + 8 > L) return true; // novel
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int k = 0; k < 8; ++k) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(ids[pos + k])) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            h *= 0x100000001B3ULL;
        }
        const uint32_t b0 = static_cast<uint32_t>(h & (kShingleBits - 1));
        const uint32_t b1 = static_cast<uint32_t>((h >> 16) & (kShingleBits - 1));
        const bool seen = ((seen_shingles[b0 >> 3] & (1u << (b0 & 7u))) != 0) &&
                          ((seen_shingles[b1 >> 3] & (1u << (b1 & 7u))) != 0);
        seen_shingles[b0 >> 3] |= static_cast<uint8_t>(1u << (b0 & 7u));
        seen_shingles[b1 >> 3] |= static_cast<uint8_t>(1u << (b1 & 7u));
        return !seen;
    };

    // Process in 64-token (16-group) blocks: O(L) with zero regex overhead!
    constexpr int32_t kBlockGroups = 16; // 64 tokens
    std::vector<uint8_t> raw_noise(static_cast<size_t>(G), 0);
    std::unordered_map<uint64_t, int32_t> sym_freq;
    sym_freq.reserve(4096);

    std::string blk_txt;
    blk_txt.reserve(512);
    std::vector<std::pair<std::string, size_t>> syms;
    syms.reserve(32);
    std::vector<SalienceAnchor> cand_anchors;
    cand_anchors.reserve(4096);

    for (int32_t g0 = 0; g0 < G; g0 += kBlockGroups) {
        const int32_t g1 = std::min<int32_t>(G, g0 + kBlockGroups);
        const int32_t t0 = g0 * 4;
        const int32_t t1 = g1 * 4;

        // 1. Check block shingle novelty (8-token stride-4 shingles; <10% protects short needles in logs!)
        int novel_cnt = 0, total_cnt = 0;
        for (int32_t t = t0; t + 8 <= t1; t += 4) {
            ++total_cnt;
            if (test_and_mark_shingle(t)) ++novel_cnt;
        }
        const bool is_boilerplate = (g0 > 0 && total_cnt >= 4 && novel_cnt * 100 < total_cnt * 10);
        if (is_boilerplate) {
            prof.boilerplate_groups += (g1 - g0);
            continue;
        }

        // 2. Decode 64-token block once to measure Shannon H0 + whitespace + non-ASCII + structural punctuation
        blk_txt.clear();
        size_t ws_cnt = 0;
        size_t non_ascii_cnt = 0;
        size_t struct_punct_cnt = 0;
        bool blk_has_flip[kBlockGroups] = {};
        size_t tok_byte_end[kBlockGroups * 4] = {};
        const int32_t blk_toks = t1 - t0;
        for (int32_t g = g0; g < g1; ++g) {
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t loc_t = (g - g0) * 4 + j;
                const std::string piece = tok.decode_token(ids[g * 4 + j]);
                blk_txt += piece;
                tok_byte_end[loc_t] = blk_txt.size();
                for (unsigned char c : piece) {
                    if (c == ' ' || c == '\n' || c == '\t') ++ws_cnt;
                    else if (c >= 0x80) ++non_ascii_cnt;
                    else if (c == '{' || c == '}' || c == '[' || c == ']' ||
                             c == ':' || c == ';' || c == '"' || c == ',' ||
                             c == '(' || c == ')') ++struct_punct_cnt;
                }
                if (is_polarity_or_logic_piece(piece)) blk_has_flip[g - g0] = true;
            }
        }

        const float h0 = byte_shannon_h0(reinterpret_cast<const uint8_t*>(blk_txt.data()), blk_txt.size());
        const float inv_sz = blk_txt.empty() ? 0.0f : (1.0f / static_cast<float>(blk_txt.size()));
        const float ws_ratio        = static_cast<float>(ws_cnt) * inv_sz;
        const float non_ascii_ratio = static_cast<float>(non_ascii_cnt) * inv_sz;
        const float struct_ratio    = static_cast<float>(struct_punct_cnt) * inv_sz;
        // Strict incompressible ASCII noise filter (base64 / random token floods ONLY!):
        //   - NEVER misclassifies UTF-8 CJK/Chinese prose (non_ascii_ratio >= 0.02)
        //   - NEVER misclassifies compact JSON / XML / PowerShell / code (struct_ratio >= 0.04)
        if (blk_txt.size() >= 64 && non_ascii_ratio < 0.02f &&
            ws_ratio < 0.02f && struct_ratio < 0.04f && h0 > 5.65f) {
            for (int32_t g = g0; g < g1; ++g) raw_noise[static_cast<size_t>(g)] = 1;
            continue;
        }

        // 3. Mark logic-flip groups & collect rare whole-symbol anchors
        for (int32_t g = g0; g < g1; ++g) {
            if (blk_has_flip[g - g0]) {
                prof.group_gate[static_cast<size_t>(g)] = 1.0f;
                ++prof.anchor_groups;
            }
        }
        syms.clear();
        extract_whole_symbols_from_text(blk_txt, syms);
        for (const auto& sp : syms) {
            const uint64_t sh = hash_whole_symbol_64(sp.first);
            int32_t& cnt = sym_freq[sh];
            ++cnt;
            if (cnt <= 2 && cand_anchors.size() < 32768) {
                // Exact token position inside the 64-token block (eliminates +-32 midpoint slicing!)
                int32_t loc_t = 0;
                while (loc_t + 1 < blk_toks && tok_byte_end[loc_t] <= sp.second) ++loc_t;
                const int32_t exact_tok = t0 + loc_t;
                const int32_t exact_g   = exact_tok >> 2;
                cand_anchors.push_back({sh, exact_tok, exact_g});
            }
        }
    }

    // 2-Pass Document-Wide Rarity Filter: keep ONLY symbols with final doc-wide freq <= 2
    // (eliminates repeated boilerplate keys/metrics whose first 2 appearances polluted group_gate),
    // and evenly stride-subsample if > 4096 so the back half of 52K-1M prompts is never starved!
    std::vector<SalienceAnchor> rare_anchors;
    rare_anchors.reserve(cand_anchors.size());
    for (const auto& ca : cand_anchors) {
        auto it = sym_freq.find(ca.sym_hash);
        if (it != sym_freq.end() && it->second <= 2) {
            rare_anchors.push_back(ca);
        }
    }
    const size_t n_rare = rare_anchors.size();
    if (n_rare <= 4096) {
        prof.anchors = std::move(rare_anchors);
    } else {
        prof.anchors.reserve(4096);
        for (size_t i = 0; i < 4096; ++i) {
            prof.anchors.push_back(rare_anchors[(i * n_rare) / 4096]);
        }
    }
    for (const auto& a : prof.anchors) {
        for (int32_t dg = -1; dg <= 1; ++dg) {
            const int32_t ng = a.group_id + dg;
            if (ng >= 0 && ng < G && prof.group_gate[static_cast<size_t>(ng)] <= 0.0f) {
                prof.group_gate[static_cast<size_t>(ng)] = 1.0f;
                ++prof.anchor_groups;
            }
        }
    }

    // Only confirm sustained noise where BOTH left & right neighbor blocks are also noisy (protects isolated UUIDs!)
    for (int32_t g = 0; g < G; ++g) {
        if (!raw_noise[static_cast<size_t>(g)]) continue;
        const bool l_noisy = (g >= kBlockGroups) ? (raw_noise[static_cast<size_t>(g - kBlockGroups)] != 0) : false;
        const bool r_noisy = (g + kBlockGroups < G) ? (raw_noise[static_cast<size_t>(g + kBlockGroups)] != 0) : false;
        if (l_noisy && r_noisy) {
            prof.group_gate[static_cast<size_t>(g)] = -1.0f;
            ++prof.noise_groups;
        }
    }
    return prof;
}

void build_eviction_bloom_from_selection(const PromptSalienceProfile& prof,
                                         const std::vector<uint8_t>& kept_group_mask,
                                         EvictionSymbolBloom& out_bloom) {
    out_bloom.clear();
    const size_t n_mask = kept_group_mask.size();
    for (const auto& a : prof.anchors) {
        const size_t g = static_cast<size_t>(std::max<int32_t>(0, a.group_id));
        const bool kept = (g < n_mask) ? (kept_group_mask[g] != 0) : false;
        if (!kept) {
            out_bloom.insert_evicted(a.sym_hash, a.tok_pos);
        }
    }
}

} // namespace huateng
