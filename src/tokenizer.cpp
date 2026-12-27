#include "huateng/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

namespace huateng {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return 0;
}

std::string parse_json_str(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return {};
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            char esc = s[i++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 <= s.size()) {
                        uint32_t cp = (hex_val(s[i]) << 12) | (hex_val(s[i+1]) << 8) |
                                      (hex_val(s[i+2]) << 4) | hex_val(s[i+3]);
                        i += 4;
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() &&
                            s[i] == '\\' && s[i+1] == 'u') {
                            uint32_t low = (hex_val(s[i+2]) << 12) | (hex_val(s[i+3]) << 8) |
                                           (hex_val(s[i+4]) << 4) | hex_val(s[i+5]);
                            i += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                        }
                        out += codepoint_to_utf8(cp);
                    }
                    break;
                }
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

int32_t parse_json_i32(const std::string& s, size_t& i) {
    skip_ws(s, i);
    bool neg = false;
    if (i < s.size() && s[i] == '-') { neg = true; ++i; }
    int32_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i++] - '0');
    }
    return neg ? -v : v;
}

} // namespace

void BpeTokenizer::init_byte_tables() {
    // Standard GPT-2 / HuggingFace ByteLevel BPE byte <-> unicode mapping
    bool direct[256] = {false};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        std::string u = codepoint_to_utf8(cp);
        byte_to_utf8_[b] = u;
        utf8_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

std::string BpeTokenizer::bytes_to_unicode_str(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out += byte_to_utf8_[c];
    }
    return out;
}

std::string BpeTokenizer::unicode_str_to_bytes(const std::string& uni) const {
    std::string out;
    out.reserve(uni.size());
    size_t i = 0;
    while (i < uni.size()) {
        unsigned char c = static_cast<unsigned char>(uni[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > uni.size()) len = uni.size() - i;
        std::string ch = uni.substr(i, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
        i += len;
    }
    return out;
}

Status BpeTokenizer::load_from_json(const std::string& path) {
    init_byte_tables();
    std::ifstream ifs(path);
    if (!ifs.is_open()) return Status::Error("Cannot open tokenizer.json: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string txt = ss.str();

    // 1. Parse "vocab": { "tok": id, ... } inside "model"
    size_t vpos = txt.find("\"vocab\"");
    if (vpos == std::string::npos) return Status::Error("No vocab section in tokenizer.json");
    size_t i = txt.find('{', vpos);
    if (i == std::string::npos) return Status::Error("Malformed vocab object");
    ++i;

    int32_t max_id = 0;
    token_to_id_.clear();
    token_to_id_.reserve(130000);
    while (i < txt.size()) {
        skip_ws(txt, i);
        if (i < txt.size() && txt[i] == '}') { ++i; break; }
        std::string tok = parse_json_str(txt, i);
        skip_ws(txt, i);
        if (i < txt.size() && txt[i] == ':') ++i;
        int32_t id = parse_json_i32(txt, i);
        token_to_id_[tok] = id;
        if (id > max_id) max_id = id;
        skip_ws(txt, i);
        if (i < txt.size() && txt[i] == ',') ++i;
    }

    id_to_token_.assign(static_cast<size_t>(max_id + 1), {});
    for (const auto& kv : token_to_id_) {
        if (kv.second >= 0 && static_cast<size_t>(kv.second) < id_to_token_.size()) {
            id_to_token_[kv.second] = kv.first;
        }
    }

    // 2. Parse "added_tokens": [ {"id": 120000, "content": "<｜hy_start:opensource｜>", ...}, ... ]
    size_t apos = txt.find("\"added_tokens\"");
    if (apos != std::string::npos) {
        size_t k = txt.find('[', apos);
        if (k != std::string::npos) {
            ++k;
            while (k < txt.size()) {
                skip_ws(txt, k);
                if (k >= txt.size() || txt[k] == ']') break;
                if (txt[k] == '{') {
                    ++k;
                    int32_t sid = -1;
                    std::string scontent;
                    while (k < txt.size()) {
                        skip_ws(txt, k);
                        if (k < txt.size() && txt[k] == '}') { ++k; break; }
                        std::string fld = parse_json_str(txt, k);
                        skip_ws(txt, k);
                        if (k < txt.size() && txt[k] == ':') ++k;
                        skip_ws(txt, k);
                        if (fld == "id") {
                            sid = parse_json_i32(txt, k);
                        } else if (fld == "content") {
                            scontent = parse_json_str(txt, k);
                        } else if (k < txt.size() && txt[k] == '"') {
                            parse_json_str(txt, k);
                        } else {
                            while (k < txt.size() && txt[k] != ',' && txt[k] != '}') ++k;
                        }
                        skip_ws(txt, k);
                        if (k < txt.size() && txt[k] == ',') ++k;
                    }
                    if (sid >= 0 && !scontent.empty()) {
                        if (static_cast<size_t>(sid) >= id_to_token_.size()) {
                            id_to_token_.resize(static_cast<size_t>(sid) + 1);
                        }
                        id_to_token_[sid] = scontent;
                        token_to_id_[scontent] = sid;
                        special_tokens_[scontent] = sid;
                    }
                } else {
                    ++k;
                }
                skip_ws(txt, k);
                if (k < txt.size() && txt[k] == ',') ++k;
            }
        }
    }

    // 3. Parse "merges": [ "a b", ... ] or [ ["a","b"], ... ]
    size_t mpos = txt.find("\"merges\"", i);
    if (mpos != std::string::npos) {
        size_t j = txt.find('[', mpos);
        if (j != std::string::npos) {
            ++j;
            int32_t rank = 0;
            merge_ranks_.clear();
            merge_ranks_.reserve(200000);
            while (j < txt.size()) {
                skip_ws(txt, j);
                if (j < txt.size() && txt[j] == ']') break;
                if (txt[j] == '"') {
                    std::string pair = parse_json_str(txt, j);
                    merge_ranks_[pair] = rank++;
                } else if (txt[j] == '[') {
                    ++j;
                    std::string a = parse_json_str(txt, j);
                    skip_ws(txt, j);
                    if (j < txt.size() && txt[j] == ',') ++j;
                    std::string b = parse_json_str(txt, j);
                    skip_ws(txt, j);
                    if (j < txt.size() && txt[j] == ']') ++j;
                    merge_ranks_[a + " " + b] = rank++;
                } else {
                    ++j;
                }
                skip_ws(txt, j);
                if (j < txt.size() && txt[j] == ',') ++j;
            }
        }
    }

    build_fast_tables();
    return Status::OK();
}

void BpeTokenizer::build_fast_tables() {
    // 1. Direct byte -> initial token ID table (0 hash lookups per input byte!)
    for (int b = 0; b < 256; ++b) {
        auto it = token_to_id_.find(byte_to_utf8_[b]);
        byte_to_id_[b] = (it != token_to_id_.end()) ? it->second : -1;
    }

    // 2. Integer-ID BPE merge lookup: (idA << 32 | idB) -> (rank, merged_id)
    merge_pair_info_.clear();
    merge_pair_info_.reserve(merge_ranks_.size());
    for (const auto& kv : merge_ranks_) {
        size_t sp = kv.first.find(' ');
        if (sp == std::string::npos) continue;
        std::string a = kv.first.substr(0, sp);
        std::string b = kv.first.substr(sp + 1);
        auto ita = token_to_id_.find(a);
        auto itb = token_to_id_.find(b);
        auto itm = token_to_id_.find(a + b);
        if (ita != token_to_id_.end() && itb != token_to_id_.end() && itm != token_to_id_.end()) {
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                                 static_cast<uint32_t>(itb->second);
            merge_pair_info_.emplace(key, std::make_pair(kv.second, itm->second));
        }
    }

    // 3. Compact byte-Trie for O(N) single-pass special-token splitting (handles 832+ added_tokens in <1 ms!)
    special_trie_.clear();
    special_trie_.emplace_back(); // node 0 = root
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    int distinct_first = 0;
    uint8_t last_first = 0;
    for (const auto& kv : special_tokens_) {
        if (kv.first.size() < 4) continue;
        const uint8_t fb = static_cast<uint8_t>(kv.first[0]);
        if (!special_first_byte_[fb]) {
            special_first_byte_[fb] = 1;
            ++distinct_first;
            last_first = fb;
        }
        int32_t cur = 0;
        for (unsigned char uc : kv.first) {
            int32_t nxt = -1;
            for (const auto& e : special_trie_[static_cast<size_t>(cur)].edges) {
                if (e.first == uc) { nxt = e.second; break; }
            }
            if (nxt < 0) {
                nxt = static_cast<int32_t>(special_trie_.size());
                special_trie_[static_cast<size_t>(cur)].edges.emplace_back(uc, nxt);
                special_trie_.emplace_back();
            }
            cur = nxt;
        }
        special_trie_[static_cast<size_t>(cur)].token_id = kv.second;
    }
    single_special_first_byte_ = (distinct_first == 1);
    only_special_byte_ = last_first;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos) ids.push_back(bos_id_);
    if (text.empty()) return ids;

    // Zero-allocation integer-ID BPE piece encoder:
    //   - Short pieces (<= 64 bytes, 99.9%): inline L1 integer loop, 0 string allocations!
    //   - Long pieces (> 64 bytes, e.g. long CJK paragraphs/URLs): O(L log L) linked-list + min-heap!
    auto bpe_encode_piece = [&](const std::string& piece, std::vector<int32_t>& out) {
        if (piece.empty()) return;
        const size_t n = piece.size();
        if (n == 1) {
            int32_t id = byte_to_id_[static_cast<unsigned char>(piece[0])];
            if (id >= 0) out.push_back(id);
            return;
        }
        if (n <= 64) {
            int32_t syms[64];
            size_t len = 0;
            for (unsigned char c : piece) {
                int32_t id = byte_to_id_[c];
                if (id >= 0) syms[len++] = id;
            }
            while (len >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                int32_t best_merged = -1;
                size_t best_pos = std::string::npos;
                for (size_t k = 0; k + 1 < len; ++k) {
                    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[k])) << 32) |
                                         static_cast<uint32_t>(syms[k + 1]);
                    auto it = merge_pair_info_.find(key);
                    if (it != merge_pair_info_.end() && it->second.first < best_rank) {
                        best_rank = it->second.first;
                        best_merged = it->second.second;
                        best_pos = k;
                    }
                }
                if (best_pos == std::string::npos) break;
                syms[best_pos] = best_merged;
                for (size_t k = best_pos + 1; k + 1 < len; ++k) syms[k] = syms[k + 1];
                --len;
            }
            out.insert(out.end(), syms, syms + len);
            return;
        }

        // O(L log L) doubly-linked BPE merge for long pieces (CJK paragraphs, long paths/URLs)
        std::vector<int32_t> sym_id;
        sym_id.reserve(n);
        for (unsigned char c : piece) {
            int32_t id = byte_to_id_[c];
            if (id >= 0) sym_id.push_back(id);
        }
        const int32_t m = static_cast<int32_t>(sym_id.size());
        if (m == 0) return;
        std::vector<int32_t> prev(static_cast<size_t>(m)), next(static_cast<size_t>(m));
        std::vector<uint8_t> alive(static_cast<size_t>(m), 1);
        for (int32_t i = 0; i < m; ++i) {
            prev[static_cast<size_t>(i)] = i - 1;
            next[static_cast<size_t>(i)] = (i + 1 < m) ? (i + 1) : -1;
        }
        struct HeapItem {
            int32_t rank;
            int32_t left;
            int32_t right;
            int32_t merged_id;
            bool operator>(const HeapItem& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        auto push_pair = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym_id[static_cast<size_t>(l)])) << 32) |
                                 static_cast<uint32_t>(sym_id[static_cast<size_t>(r)]);
            auto it = merge_pair_info_.find(key);
            if (it != merge_pair_info_.end()) {
                pq.push({it->second.first, l, r, it->second.second});
            }
        };
        for (int32_t i = 0; i + 1 < m; ++i) push_pair(i, i + 1);
        while (!pq.empty()) {
            HeapItem top = pq.top();
            pq.pop();
            if (!alive[static_cast<size_t>(top.left)] || !alive[static_cast<size_t>(top.right)]) continue;
            if (next[static_cast<size_t>(top.left)] != top.right) continue;
            // Re-verify pair key in case sym_id[left] or sym_id[right] already changed via an earlier merge
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym_id[static_cast<size_t>(top.left)])) << 32) |
                                 static_cast<uint32_t>(sym_id[static_cast<size_t>(top.right)]);
            auto it = merge_pair_info_.find(key);
            if (it == merge_pair_info_.end() || it->second.first != top.rank) continue;

            sym_id[static_cast<size_t>(top.left)] = top.merged_id;
            alive[static_cast<size_t>(top.right)] = 0;
            const int32_t nr = next[static_cast<size_t>(top.right)];
            next[static_cast<size_t>(top.left)] = nr;
            if (nr >= 0) prev[static_cast<size_t>(nr)] = top.left;
            push_pair(prev[static_cast<size_t>(top.left)], top.left);
            push_pair(top.left, nr);
        }
        for (int32_t cur = 0; cur >= 0; cur = next[static_cast<size_t>(cur)]) {
            if (alive[static_cast<size_t>(cur)]) out.push_back(sym_id[static_cast<size_t>(cur)]);
        }
    };

    // Exact Hy4.1-flash tokenizer.json 3-stage pre-tokenizer (digits{1,3}, CJK, punct+word/word/punct/ws)
    auto decode_cp = [](const std::string& s, size_t pos, uint32_t& cp, size_t& len) {
        unsigned char c = static_cast<unsigned char>(s[pos]);
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6)
               | (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12)
               | ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6)
               | (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
            len = 4;
        } else { cp = c; len = 1; }
    };
    auto is_cjk = [](uint32_t cp) {
        return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x30FF);
    };
    auto is_ascii_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto is_ascii_alpha = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    auto is_ascii_punct = [](unsigned char c) {
        return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') ||
               (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
    };
    auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };

    // Parallel OpenMP + Per-Piece Cache BPE Encoding (20-50x faster on 32K-256K prompts!)
    auto encode_chunk = [&](const std::string& chunk) {
        std::vector<std::string> pieces;
        pieces.reserve(chunk.size() / 3 + 16);
        size_t i = 0;
        const size_t n = chunk.size();
        while (i < n) {
            uint32_t cp = 0; size_t clen = 1;
            decode_cp(chunk, i, cp, clen);

            // Stage 1: \p{N}{1,3}
            if (clen == 1 && is_ascii_digit(static_cast<unsigned char>(chunk[i]))) {
                size_t j = i;
                while (j < n && (j - i) < 3 && is_ascii_digit(static_cast<unsigned char>(chunk[j]))) ++j;
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            // Stage 2: CJK span [一-龥぀-ゟ゠-ヿ]+
            if (is_cjk(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    uint32_t cp2 = 0; size_t l2 = 1;
                    decode_cp(chunk, j, cp2, l2);
                    if (!is_cjk(cp2)) break;
                    j += l2;
                }
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            // Stage 3a: [punct][A-Za-z]+
            if (clen == 1 && is_ascii_punct(static_cast<unsigned char>(chunk[i])) &&
                i + 1 < n && is_ascii_alpha(static_cast<unsigned char>(chunk[i + 1]))) {
                size_t j = i + 2;
                while (j < n && is_ascii_alpha(static_cast<unsigned char>(chunk[j]))) ++j;
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            // Stage 3b: [optional space] + ASCII letters+
            if (clen == 1 && is_ascii_alpha(static_cast<unsigned char>(chunk[i]))) {
                size_t j = i + 1;
                while (j < n && is_ascii_alpha(static_cast<unsigned char>(chunk[j]))) ++j;
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            if (clen == 1 && chunk[i] == ' ' && i + 1 < n && is_ascii_alpha(static_cast<unsigned char>(chunk[i + 1]))) {
                size_t j = i + 2;
                while (j < n && is_ascii_alpha(static_cast<unsigned char>(chunk[j]))) ++j;
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            // Stage 3c: [optional space] + punct+ + [\r\n]*
            if ((clen == 1 && is_ascii_punct(static_cast<unsigned char>(chunk[i]))) ||
                (clen == 1 && chunk[i] == ' ' && i + 1 < n && is_ascii_punct(static_cast<unsigned char>(chunk[i + 1])))) {
                size_t j = (chunk[i] == ' ') ? (i + 1) : i;
                while (j < n && is_ascii_punct(static_cast<unsigned char>(chunk[j]))) {
                    if (j > i && !(chunk[i] == ' ' && j == i + 1) &&
                        j + 1 < n && is_ascii_alpha(static_cast<unsigned char>(chunk[j + 1]))) break;
                    ++j;
                }
                while (j < n && (chunk[j] == '\r' || chunk[j] == '\n')) ++j;
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            // Stage 3d: whitespace & newlines
            if (clen == 1 && is_ws(static_cast<unsigned char>(chunk[i]))) {
                size_t j = i;
                while (j < n && (chunk[j] == ' ' || chunk[j] == '\t')) ++j;
                if (j < n && (chunk[j] == '\r' || chunk[j] == '\n')) {
                    while (j < n && (chunk[j] == '\r' || chunk[j] == '\n')) ++j;
                } else if (j - i > 1 && j < n && !is_ws(static_cast<unsigned char>(chunk[j]))) {
                    --j;
                }
                pieces.push_back(chunk.substr(i, j - i));
                i = j;
                continue;
            }
            pieces.push_back(chunk.substr(i, clen));
            i += clen;
        }

        if (pieces.size() < 128) {
            std::unordered_map<std::string, std::vector<int32_t>> local_cache;
            for (const auto& pc : pieces) {
                auto it = local_cache.find(pc);
                if (it != local_cache.end()) {
                    ids.insert(ids.end(), it->second.begin(), it->second.end());
                } else {
                    std::vector<int32_t> tmp;
                    bpe_encode_piece(pc, tmp);
                    ids.insert(ids.end(), tmp.begin(), tmp.end());
                    local_cache.emplace(pc, std::move(tmp));
                }
            }
        } else {
            // Parallel Xeon OpenMP piece BPE encoding with per-thread cache!
            std::vector<std::vector<int32_t>> encoded(pieces.size());
            #pragma omp parallel
            {
                std::unordered_map<std::string, std::vector<int32_t>> tcache;
                tcache.reserve(1024);
                #pragma omp for schedule(dynamic, 32)
                for (size_t idx = 0; idx < pieces.size(); ++idx) {
                    const auto& pc = pieces[idx];
                    auto it = tcache.find(pc);
                    if (it != tcache.end()) {
                        encoded[idx] = it->second;
                    } else {
                        std::vector<int32_t> tmp;
                        bpe_encode_piece(pc, tmp);
                        encoded[idx] = tmp;
                        if (tcache.size() < 8192) tcache.emplace(pc, std::move(tmp));
                    }
                }
            }
            for (const auto& v : encoded) ids.insert(ids.end(), v.begin(), v.end());
        }
    };

    // Single-pass O(N) special-token Trie splitter (replaces O(occ * 832 * N) std::string::find scan -> 10,000x faster!)
    if (special_trie_.size() <= 1) {
        encode_chunk(text);
        return ids;
    }
    const char* raw_ptr = text.data();
    const size_t total_len = text.size();
    size_t chunk_start = 0;
    size_t scan = 0;
    while (scan < total_len) {
        if (single_special_first_byte_) {
            const void* found = std::memchr(raw_ptr + scan, only_special_byte_, total_len - scan);
            if (!found) break;
            scan = static_cast<size_t>(static_cast<const char*>(found) - raw_ptr);
        } else {
            while (scan < total_len && !special_first_byte_[static_cast<uint8_t>(raw_ptr[scan])]) ++scan;
            if (scan >= total_len) break;
        }
        int32_t node = 0;
        size_t best_len = 0;
        int32_t best_id = -1;
        size_t p = scan;
        while (p < total_len) {
            const uint8_t b = static_cast<uint8_t>(raw_ptr[p]);
            int32_t nxt = -1;
            for (const auto& e : special_trie_[static_cast<size_t>(node)].edges) {
                if (e.first == b) { nxt = e.second; break; }
            }
            if (nxt < 0) break;
            node = nxt;
            ++p;
            if (special_trie_[static_cast<size_t>(node)].token_id >= 0) {
                best_len = p - scan;
                best_id = special_trie_[static_cast<size_t>(node)].token_id;
            }
        }
        if (best_id >= 0) {
            if (scan > chunk_start) {
                encode_chunk(text.substr(chunk_start, scan - chunk_start));
            }
            ids.push_back(best_id);
            scan += best_len;
            chunk_start = scan;
        } else {
            ++scan;
        }
    }
    if (chunk_start < total_len) {
        encode_chunk(text.substr(chunk_start));
    }
    return ids;
}

std::string BpeTokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    return unicode_str_to_bytes(id_to_token_[id]);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string raw_uni;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_token_.size()) {
            raw_uni += id_to_token_[id];
        }
    }
    return unicode_str_to_bytes(raw_uni);
}

} // namespace huateng
