#pragma once

#include "huateng/tokenizer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace huateng {

// =============================================================================
// 100% ORIGINAL CLEAN-ROOM SALIENCE GUARD & EVICTION SYMBOL BLOOM
//   - O(L) Xeon CPU token-stream pre-scanner:
//       1) Sustained high-entropy noise detector (0th-order Shannon H0 byte clamp)
//       2) Low-surprisal polarity/operator & exact identifier anchor detector
//       3) Bounded 8-token shingle novelty filter (suppresses repetitive boilerplate)
//   - 1 KB (8,192-bit) Whole-Symbol Eviction Bloom Filter (FNV-1a + SplitMix64, k=3)
//     with 45% saturation fuse + bounded exact anchor index (<= 2,048 evicted symbols)
//     for < 0.5 ms targeted Hot-VRAM refresh on multi-turn follow-ups!
//   - Keyed 64-bit Per-Tenant Cache Isolation Tag for Tier-3 Prefix Pool.
// =============================================================================

struct SalienceAnchor {
    uint64_t sym_hash = 0;
    int32_t  tok_pos  = 0;
    int32_t  group_id = 0;
};

struct PromptSalienceProfile {
    // Per-4-token-group gate: -1.0f = sustained noise, 0.0f = normal, +1.0f = rare anchor/flip
    std::vector<float>          group_gate;
    std::vector<SalienceAnchor> anchors;
    int32_t                     noise_groups = 0;
    int32_t                     anchor_groups = 0;
    int32_t                     boilerplate_groups = 0;
};

class EvictionSymbolBloom {
public:
    static constexpr size_t   kBloomBytes = 1024;           // 8,192 bits
    static constexpr uint32_t kBloomBits  = kBloomBytes * 8;
    static constexpr int      kNumProbes  = 3;
    static constexpr float    kSatLimit   = 0.45f;          // 45% popcount saturation fuse
    static constexpr size_t   kMaxAnchors = 2048;

    EvictionSymbolBloom() { clear(); }

    void clear();
    void insert_evicted(uint64_t sym_hash, int32_t tok_pos);
    bool contains(uint64_t sym_hash) const;
    bool saturated() const { return saturated_; }
    float fill_ratio() const;
    size_t evicted_count() const { return evicted_count_; }

    // Look up exact evicted token positions for symbols present in `query_ids`.
    // Returns true if saturated (caller should fail-closed or refresh broadly).
    bool probe_query_anchors(const std::vector<int32_t>& query_ids,
                             const BpeTokenizer& tok,
                             std::vector<int32_t>& out_hit_tok_positions,
                             size_t max_hits = 16) const;

private:
    std::array<uint8_t, kBloomBytes> bits_{};
    uint32_t set_bits_      = 0;
    size_t   evicted_count_ = 0;
    bool     saturated_     = false;
    std::unordered_map<uint64_t, int32_t> anchor_pos_;
};

// Normalize and hash a whole symbol string using FNV-1a + SplitMix64 finalizer.
uint64_t hash_whole_symbol_64(const std::string& raw);

// Scan an input prompt in O(L) on CPU: outputs per-group noise/anchor gates and whole-symbol anchors.
PromptSalienceProfile analyze_prompt_salience_cpu(const std::vector<int32_t>& ids,
                                                  const BpeTokenizer& tok,
                                                  int32_t max_groups);

// Build an EvictionSymbolBloom containing all prompt anchors whose 4-token groups were NOT kept in Hot-VRAM.
void build_eviction_bloom_from_selection(const PromptSalienceProfile& prof,
                                         const std::vector<uint8_t>& kept_group_mask,
                                         EvictionSymbolBloom& out_bloom);

// Compute keyed 64-bit isolation tag for multi-tenant Tier-3 prefix cache separation.
uint64_t compute_tenant_isolation_tag(const std::string& tenant_key);

} // namespace huateng
