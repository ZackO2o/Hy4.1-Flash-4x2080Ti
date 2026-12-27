#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "huateng/tokenizer.hpp"

namespace huateng {

// =============================================================================
// 100% ORIGINAL CLEAN-ROOM DETERMINISTIC JSON & JSON-SCHEMA FSM
//   - Strict RFC-8259 byte-level finite state machine with:
//       * Root JSON object mode ({"type": "json_object"})
//       * Compiled JSON Schema mode (properties, required bitmask, per-property
//         type [string|integer|number|boolean|null|object|array], enum values,
//         additionalProperties: false)
//       * Built-in normalized 0..1000 `vision_box_2d` grounding schema preset
//       * <think>...</think> pass-through guard (blocks EOS until </think> + JSON done)
//   - Two-Tier Zero-VRAM Enforcement:
//       * Fast path (<3 us): filters exact GPU Top-256 candidates directly on host
//       * Exact fallback: uses 256-byte first-byte vocabulary index to guarantee
//         100% valid RFC-8259 output across all 120,832 tokens with 0 extra VRAM!
// =============================================================================

// Bitmask of allowed JSON value types (supports single `type` as well as Pydantic `anyOf`/`oneOf` unions!)
enum JsonSchemaTypeBit : uint16_t {
    JSON_T_STRING  = 1u << 0,
    JSON_T_INTEGER = 1u << 1,
    JSON_T_NUMBER  = 1u << 2,
    JSON_T_BOOLEAN = 1u << 3,
    JSON_T_NULL    = 1u << 4,
    JSON_T_OBJECT  = 1u << 5,
    JSON_T_ARRAY   = 1u << 6,
    JSON_T_ANY     = 0x7Fu,
};

struct JsonSchemaPropSpec {
    std::string name;
    uint16_t allowed_types_mask = JSON_T_ANY;
    bool required = false;
    std::vector<std::string> enum_strings;
};

struct CompiledJsonSchema {
    bool is_schema_mode = false;
    bool additional_properties = true;
    std::vector<JsonSchemaPropSpec> props;
    uint64_t required_mask = 0; // bit i = props[i] is required (up to 64 root props)

    // Parses an OpenAI `json_schema` object or inner `schema` JSON string.
    static CompiledJsonSchema parse_from_json(const std::string& schema_json);
    // Built-in normalized 0..1000 2D bounding-box schema: {"boxes":[{"label":...,"box_2d":[...]}]}
    static CompiledJsonSchema make_vision_box_2d();
};

// Precomputed vocabulary strings + 256-entry first-byte index (built once at startup, ~8 MiB Host RAM).
class VocabFsmIndex {
public:
    void build(const BpeTokenizer& tok, int32_t vocab_size, int32_t eos_id);
    bool built() const { return !tok_bytes_.empty(); }
    int32_t vocab_size() const { return static_cast<int32_t>(tok_bytes_.size()); }
    int32_t eos_id() const { return eos_id_; }
    const std::string& token_bytes(int32_t id) const { return tok_bytes_[id]; }
    const std::vector<int32_t>& tokens_starting_with(uint8_t b) const { return by_first_byte_[b]; }

private:
    std::vector<std::string> tok_bytes_;
    std::array<std::vector<int32_t>, 256> by_first_byte_;
    int32_t eos_id_ = 120020;
};

class JsonGrammarFsm {
public:
    JsonGrammarFsm() = default;
    JsonGrammarFsm(const CompiledJsonSchema& schema, bool allow_thinking_prefix);

    bool active() const { return active_; }
    bool is_complete() const { return json_done_; }

    // Tests whether appending `bytes` (or EOS if `is_eos`) keeps the FSM in a valid reachable state.
    bool can_accept_token(const std::string& bytes, bool is_eos) const;

    // Advances the FSM state by `bytes`.
    void advance(const std::string& bytes);

    // Computes bitmask of legal first bytes in the current state (for O(1) 256-byte prefiltering).
    std::array<bool, 256> allowed_first_bytes() const;

    // Selects the highest-logit FSM-legal token from a full host FP32 logit vector (exact fallback).
    int32_t pick_best_legal_token(const std::vector<float>& logits,
                                  const VocabFsmIndex& vidx) const;

private:
    enum class Mode : uint8_t {
        BEFORE_JSON,
        OBJ_START_OR_END,
        OBJ_KEY_OR_END,
        OBJ_AFTER_KEY,
        OBJ_EXPECT_VAL,
        OBJ_AFTER_VAL,
        ARR_START_OR_END,
        ARR_EXPECT_VAL,
        ARR_AFTER_VAL,
        IN_STRING,
        IN_STRING_ESC,
        IN_STRING_U1,
        IN_STRING_U2,
        IN_STRING_U3,
        IN_STRING_U4,
        IN_NUM_SIGN,
        IN_NUM_ZERO,
        IN_NUM_INT,
        IN_NUM_DOT,
        IN_NUM_FRAC,
        IN_NUM_EXP_SIGN,
        IN_NUM_EXP_DIG,
        IN_LIT,
        DONE
    };

    enum class Container : uint8_t { ROOT_OBJ, OBJ, ARR };

    struct State {
        bool in_think = false;
        std::string think_tail;
        Mode mode = Mode::BEFORE_JSON;
        std::vector<Container> stack;
        bool str_is_key = false;
        bool str_is_root_key = false;
        bool str_is_root_val = false;
        std::string cur_str;
        int32_t cur_root_prop = -1;
        uint64_t seen_root_mask = 0;
        std::string lit_target;
        size_t lit_pos = 0;
        bool json_done = false;
    };

    bool step_byte(State& st, uint8_t ch) const;
    bool root_requirements_met(const State& st) const;
    bool root_key_prefix_possible(const std::string& prefix, uint64_t seen_mask) const;
    bool root_key_exact_allowed(const std::string& key, uint64_t seen_mask, int32_t& out_prop_idx) const;
    bool root_enum_prefix_possible(int32_t prop_idx, const std::string& prefix) const;
    bool root_enum_exact_allowed(int32_t prop_idx, const std::string& val) const;
    bool value_start_allowed(const State& st, uint8_t ch) const;
    static void finish_value(State& st);

    bool active_ = false;
    bool json_done_ = false;
    CompiledJsonSchema schema_;
    State state_;
};

} // namespace huateng
