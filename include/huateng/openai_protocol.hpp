#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "huateng/sampler.hpp"

namespace huateng {
namespace protocol {

// Schema-aware tool parameter type registry: tool_name -> { arg_name -> json_schema_type }
using ToolParamTypes = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

// UTF-8 & RFC-8259 JSON utilities
std::string sanitize_utf8(const std::string& s);
std::string pop_complete_utf8_prefix(std::string& buf);
std::string json_escape(const std::string& raw);
std::string parse_json_str_at(const std::string& s, size_t& pos);
void skip_json_val(const std::string& s, size_t& pos);
bool find_top_level_json_val(const std::string& body, const std::string& key,
                             size_t& out_start, size_t& out_end);

// Single-pass zero-copy index of all top-level JSON object keys (avoids ~25x full-body scans on 100K-1M payloads!).
struct TopLevelJsonIndex {
    const std::string* body = nullptr;
    std::unordered_map<std::string, std::pair<size_t, size_t>> slices;

    bool parse(const std::string& json_body, size_t obj_start = 0, size_t obj_end = std::string::npos);
    bool find(const std::string& key, size_t& out_start, size_t& out_end) const;
    std::string str(const std::string& key, const std::string& def) const;
    int32_t     i32(const std::string& key, int32_t def) const;
    bool        u64(const std::string& key, uint64_t& out) const;
    float       f32(const std::string& key, float def) const;
    int32_t     tristate_bool(const std::string& key) const;
    bool        boolean(const std::string& key, bool def) const;
    bool        pos_int_or_null(const std::string& key, bool& out_present_non_null, int32_t& out_val) const;
};

// Typed top-level JSON field extractors
std::string top_json_str(const std::string& body, const std::string& key, const std::string& def);
int32_t     top_json_int(const std::string& body, const std::string& key, int32_t def);
bool        top_json_u64(const std::string& body, const std::string& key, uint64_t& out);
float       top_json_float(const std::string& body, const std::string& key, float def);
int32_t     top_json_tristate_bool(const std::string& body, const std::string& key);
bool        top_json_bool(const std::string& body, const std::string& key, bool def);
bool        parse_top_json_pos_int_or_null(const std::string& body, const std::string& key,
                                           bool& out_present_non_null, int32_t& out_val);
bool        contains_hy41_image_special_token(const std::string& text);

// OpenAI Chat / Tools / Stop / Thinking / Error protocol helpers
void parse_tools_array(const std::string& body, std::vector<std::string>& out_tool_defs,
                       const TopLevelJsonIndex* idx_opt = nullptr);
ToolParamTypes extract_tool_param_types(const std::vector<std::string>& tool_defs);
size_t find_tool_tag_start(const std::string& s, size_t* out_match_len = nullptr, bool include_generic_xml = false);
size_t tool_tag_prefix_holdback_pos(const std::string& s, bool include_generic_xml = false);
void parse_chat_messages(const std::string& body,
                         std::vector<ChatMessage>& out_msgs,
                         std::vector<std::string>& out_img_urls,
                         bool* out_has_injected_img_tok = nullptr,
                         const TopLevelJsonIndex* idx_opt = nullptr);
bool is_json_literal_value(const std::string& v);
void parse_stop_sequences(const std::string& body, std::vector<std::string>& out_stops,
                          const TopLevelJsonIndex* idx_opt = nullptr);
bool trim_at_stop_sequences(std::string& text, const std::vector<std::string>& stops);
std::string make_openai_error_json(const std::string& msg,
                                   const std::string& type = "invalid_request_error",
                                   const std::string& code = "");
bool validate_response_format_obj(const std::string& rf_obj,
                                  bool allow_flat_schema,
                                  std::string& out_type,
                                  std::string& out_schema_str,
                                  std::string& out_err_msg,
                                  std::string& out_err_code);
bool parse_hy41_tool_calls(const std::string& content_in,
                           std::string& out_clean_content,
                           std::vector<ToolCallItem>& out_calls,
                           const ToolParamTypes* param_types = nullptr,
                           bool* out_truncated = nullptr,
                           bool allow_fallback_formats = true);
std::string strip_hy41_tool_blocks(const std::string& content_in, bool include_generic_xml = false);
std::string serialize_tool_calls_json(const std::vector<ToolCallItem>& calls, bool with_index);
void split_hy41_thinking(const std::string& raw, bool enable_thinking,
                         std::string& out_reasoning, std::string& out_content);
void parse_anthropic_request(const std::string& body,
                             std::vector<ChatMessage>& out_msgs,
                             std::vector<std::string>& out_tool_defs,
                             std::vector<std::string>& out_img_urls);

// Multimodal Base64 / PPM / Sandboxed PIL Image decoder (SSRF-safe)
std::vector<uint8_t> decode_base64(const std::string& in);
bool parse_ppm_bytes(const uint8_t* data, size_t len,
                     std::vector<float>& out_rgb, int32_t& out_h, int32_t& out_w);
bool load_image_from_url_or_path(const std::string& url,
                                 std::vector<float>& out_rgb, int32_t& out_h, int32_t& out_w);

// Shared HTTP route helpers (single source of truth for /v1/chat/completions, /v1/messages & /v1/responses)
RequestPriority parse_priority_str(const std::string& p);
bool parse_response_format_fsm(const std::string& body,
                               const std::string& key,
                               bool allow_flat_schema,
                               std::shared_ptr<const CompiledJsonSchema>& out_fsm,
                               std::string& out_sys_hint,
                               std::string& out_err_msg,
                               std::string& out_err_code,
                               const TopLevelJsonIndex* idx_opt = nullptr);
void resolve_thinking_params(const std::string& body,
                             int32_t max_new_tokens,
                             bool& out_enable_thinking,
                             int32_t& out_think_budget,
                             const TopLevelJsonIndex* idx_opt = nullptr);
bool finalize_assistant_reply(const std::string& raw_reply,
                              bool enable_thinking,
                              const std::vector<std::string>& stop_sequences,
                              bool has_tools,
                              bool suppress_tool_tags,
                              const ToolParamTypes* param_types,
                              std::string& out_reasoning,
                              std::string& out_content,
                              std::vector<ToolCallItem>& out_calls,
                              bool& out_stopped,
                              bool suppressed_tool_attempt = false);

} // namespace protocol
} // namespace huateng
