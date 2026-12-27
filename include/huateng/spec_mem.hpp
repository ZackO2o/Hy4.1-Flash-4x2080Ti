#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace huateng {

// Zero-Latency Xeon CPU 4-Way Set-Associative Multi-Order {3, 5, 8, 12} LFU SpecMem
//   - O(1) lookup (< 1 us, 0 GPU overhead), confidence-gated (suppresses noisy entries < 35% acc)
//   - Longest-order-first (12 -> 8 -> 5 -> 3) with `min_order` control so high-p neural DFly2.1
//     bursts are only overridden by long exact matches (>= 8) while Prose uses full {3, 5, 8, 12}!
//   - Recent-history exact suffix matcher for up to 128-token verbatim spans (TC Verify!).
class SpecMemDrafter {
public:
    static constexpr int32_t kNumOrders = 4;
    static constexpr int32_t kOrders[kNumOrders] = {3, 5, 8, 12};
    static constexpr int32_t kWays = 4;
    static constexpr size_t  kSetsPerOrder = 4096; // 4096 * 4 * 4 = 65,536 slots (~5.5 MB RAM)
    static constexpr int32_t kMaxCont = 16;
    // Full-1M Noise-Gated Long-Range Prompt Lookup Index (2-way x 65,536 buckets = ~2 MiB Host RAM, 0 VRAM!)
    static constexpr size_t  kPldSets = 65536;
    static constexpr int32_t kPldWays = 2;

    struct ProposeHit {
        int32_t  order = 0;        // matched n-gram length (0 = no match)
        int32_t  order_idx = -1;   // 0..3 if from LFU table, -1 if from exact suffix/PLD scan
        uint64_t tag = 0;          // LFU tag for online accept/reject confidence feedback
    };

    SpecMemDrafter();

    // Optional group_gate (per-4-token salience gate from salience_guard): groups < -0.5f are skipped so
    // base64/lockfile noise never pollutes the full-1M PLD anchor index.
    void reset_sequence(const std::vector<int32_t>& prompt_tokens,
                        const std::vector<float>* group_gate_opt = nullptr);
    // Index OpenAI Predicted Outputs tokens into LFU without polluting prompt/output history!
    void seed_prediction(const std::vector<int32_t>& pred_tokens);
    void append_accepted(const std::vector<int32_t>& accepted_tokens);

    // Proposes up to `max_draft` tokens with matched order >= `min_order`.
    ProposeHit propose(int32_t max_draft, std::vector<int32_t>& out_draft, int32_t min_order = 3) const;

    // Online confidence feedback for LFU entries (automatically gates out noisy n-grams)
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

    static uint64_t hash_ngram(const int32_t* p, int32_t len, int32_t order_idx);
    void index_range(size_t start_idx);
    void index_pld_pos(size_t pos, int32_t ord);

    std::vector<int32_t> history_;
    std::array<std::vector<std::array<LfuSlot, kWays>>, kNumOrders> tables_;
    std::vector<std::array<PldAnchorSlot, kPldWays>> pld_table_;
    uint64_t pld_indexed_count_ = 0;
};

} // namespace huateng
