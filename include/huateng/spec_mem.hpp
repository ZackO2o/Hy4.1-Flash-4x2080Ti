#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace huateng {

// Zero-Latency Xeon CPU Hybrid Micro-Predictor (SpecMem v2 — 100% TVD=0 Lossless):
//   1. O(1) Generation-Stamped 4-Gram Exact Ring (prompt tail + <think> + output, ~5 ns/tok, zero memset!)
//   2. Parameterized Skeleton Matcher (Baker alpha-renaming via runtime-classified vocab syntax table:
//      matches code refactoring, JSON templates & repeated tests even when variable/identifier names change!)
//   3. 6-Table Geometric Tagged Context Predictor (GeoTage orders {1,2,3,5,8,13} with 2-bit confidence)
//   4. 4-Way Multi-Order {3,5,8,12} LFU + Full-1M Noise-Gated Long-Range PLD Anchors
//   5. Read-Only Post-DFly2.1 Tail-Chaining (propose_tail_chain: extends GPU drafts by 2..5 tokens at <3 us!)
class SpecMemDrafter {
public:
    static constexpr int32_t kNumOrders = 4;
    static constexpr int32_t kOrders[kNumOrders] = {3, 5, 8, 12};
    static constexpr int32_t kWays = 4;
    static constexpr size_t  kSetsPerOrder = 4096; // 4096 * 4 * 4 = 65,536 slots
    static constexpr int32_t kMaxCont = 16;

    // Full-1M Noise-Gated Long-Range Prompt Lookup Index
    static constexpr size_t  kPldSets = 65536;
    static constexpr int32_t kPldWays = 2;

    // O(1) Generation-Stamped 4-Gram Exact Ring (32K window, 64K buckets -> ~512 KiB L2/L3 resident)
    static constexpr uint32_t kRingCap     = 32768u;
    static constexpr uint32_t kRingMask    = kRingCap - 1u;
    static constexpr uint32_t kRingBuckets = 65536u;
    static constexpr uint32_t kRingBMask   = kRingBuckets - 1u;

    // Parameterized Skeleton Matcher (16K recent window, 32K buckets, O(1) gen-stamped)
    static constexpr uint32_t kSkelBuckets = 32768u;
    static constexpr uint32_t kSkelBMask   = kSkelBuckets - 1u;
    static constexpr int32_t  kSkelWinLong = 6;
    static constexpr int32_t  kSkelWinShort = 4;

    // 6-Table Geometric Tagged Predictor (orders {1, 2, 3, 5, 8, 13}, 2-way x 4096 = ~768 KiB)
    static constexpr int32_t  kTageTables = 6;
    static constexpr int32_t  kTageOrders[kTageTables] = {1, 2, 3, 5, 8, 13};
    static constexpr uint32_t kTageSets   = 4096u;
    static constexpr uint32_t kTageMask   = kTageSets - 1u;

    struct ProposeHit {
        int32_t  order = 0;         // matched n-gram / skeleton length (0 = no match)
        int32_t  order_idx = -1;    // 0..3 if LFU, -1 if suffix/PLD/ring, -2 if skeleton, -3 if GeoTage
        uint64_t tag = 0;           // LFU tag for online accept/reject confidence feedback
        bool     is_skeleton = false;
    };

    // Build shared read-only syntax classification table ONCE at model load from Tokenizer pieces.
    static void init_vocab_syntax(const std::vector<std::string>& id_to_piece);

    SpecMemDrafter();

    // Optional group_gate (per-4-token salience gate from salience_guard): groups < -0.5f are skipped so
    // base64/lockfile noise never pollutes the full-1M PLD anchor index.
    void reset_sequence(const std::vector<int32_t>& prompt_tokens,
                        const std::vector<float>* group_gate_opt = nullptr);
    // Incremental multi-turn fast path: if prompt_tokens extends existing history_ (len >= 1024),
    // appends ONLY the new suffix tokens (<0.05 ms vs ~15 ms full 100K re-index!).
    void reset_or_extend(const std::vector<int32_t>& prompt_tokens,
                         const std::vector<float>* group_gate_opt = nullptr);
    // Index OpenAI Predicted Outputs tokens into LFU without polluting prompt/output history!
    void seed_prediction(const std::vector<int32_t>& pred_tokens);
    void append_accepted(const std::vector<int32_t>& accepted_tokens);

    // Proposes up to `max_draft` tokens with matched order >= `min_order` (literal, skeleton, or GeoTage).
    ProposeHit propose(int32_t max_draft, std::vector<int32_t>& out_draft, int32_t min_order = 3) const;

    // Read-only Post-DFly2.1 Tail-Chaining: given hypothetical draft chain `extra_toks` appended after
    // current `history_`, proposes up to `max_ext` high-confidence continuation tokens (< 3 us, zero mutation!).
    int32_t propose_tail_chain(const std::vector<int32_t>& extra_toks,
                               int32_t max_ext,
                               std::vector<int32_t>& out_ext) const;

    // Online confidence feedback for LFU & Skeleton entries
    void observe_feedback(const ProposeHit& hit, bool accepted_any);

    const std::vector<int32_t>& history() const { return history_; }

private:
    struct LfuSlot {
        uint64_t tag = 0;
        int32_t  cont[kMaxCont] = {};
        uint8_t  len = 0;
        uint16_t hits = 0;
        uint16_t attempts = 0;
        uint16_t accepts = 0;
    };

    struct PldAnchorSlot {
        uint64_t tag = 0;
        int32_t  pos = -1;
        uint8_t  ord = 0;
    };

    struct RingBucket {
        uint32_t gen = 0;
        int32_t  pos = -1; // index into history_ where 4-gram starts
    };

    struct SkelBucket {
        uint32_t gen = 0;
        uint32_t tag32 = 0;
        int32_t  pos = -1; // index into history_ where skeleton window starts
        uint8_t  win = 0;
    };

    struct TageWay {
        uint32_t gen = 0;
        uint32_t tag32 = 0;
        int32_t  pred = -1;
        uint8_t  conf = 0; // 0..3 saturating confidence counter
    };

    static bool is_skeleton_literal(int32_t tok);
    static uint64_t hash_ngram(const int32_t* p, int32_t len, int32_t order_idx);
    static uint64_t hash_skeleton_win(const int32_t* p, int32_t win, int32_t& out_lit_cnt);

    void index_range(size_t start_idx);
    void index_pld_pos(size_t pos, int32_t ord);
    void index_fast_structures(size_t start_idx);
    void update_tage_at(size_t pos);

    int32_t query_ring4_virtual(const int32_t* tail4, int32_t max_draft, std::vector<int32_t>& out) const;
    int32_t query_skeleton_virtual(const int32_t* suffix, int32_t suffix_len,
                                   int32_t max_draft, std::vector<int32_t>& out,
                                   bool require_sub) const;
    int32_t query_tage_rollout(const std::vector<int32_t>& extra_toks,
                               int32_t max_draft, std::vector<int32_t>& out,
                               uint8_t min_conf) const;

    std::vector<int32_t> history_;
    std::array<std::vector<std::array<LfuSlot, kWays>>, kNumOrders> tables_;
    std::vector<std::array<PldAnchorSlot, kPldWays>> pld_table_;
    uint64_t pld_indexed_count_ = 0;

    // O(1) generation-stamped fast tables (zero memset between sequences!)
    uint32_t seq_gen_ = 1;
    std::vector<RingBucket> ring_buckets_;
    std::vector<SkelBucket> skel_buckets_;
    std::array<std::vector<std::array<TageWay, 2>>, kTageTables> tage_;

    // Online adaptive gate for parameterized skeleton matches + persistent session rename table (0278/0306)
    uint32_t skel_attempts_ = 0;
    uint32_t skel_accepts_  = 0;
    static constexpr int32_t kMaxSessionRenames = 16;
    mutable int32_t rename_src_[kMaxSessionRenames] = {};
    mutable int32_t rename_dst_[kMaxSessionRenames] = {};
    mutable uint8_t rename_hits_[kMaxSessionRenames] = {};
    mutable int32_t rename_n_ = 0;

    int32_t query_record_template(int32_t max_draft, std::vector<int32_t>& out) const;
};

} // namespace huateng
