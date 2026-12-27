#include "huateng/json_fsm.hpp"
#include "huateng/openai_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>

namespace huateng {

namespace {

inline bool is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
inline bool is_hex(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

uint16_t parse_prop_type_bit(const std::string& t) {
    if (t == "string")  return JSON_T_STRING;
    if (t == "integer") return JSON_T_INTEGER;
    if (t == "number")  return JSON_T_NUMBER;
    if (t == "boolean") return JSON_T_BOOLEAN;
    if (t == "null")    return JSON_T_NULL;
    if (t == "object")  return JSON_T_OBJECT;
    if (t == "array")   return JSON_T_ARRAY;
    return 0;
}

void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && is_ws(static_cast<uint8_t>(s[pos]))) ++pos;
}

// Parse local "$defs" or "definitions" map: name -> raw JSON object string
void collect_schema_defs(const std::string& schema_str,
                         const std::string& key,
                         std::unordered_map<std::string, std::string>& out_defs) {
    size_t ds = 0, de = 0;
    if (!protocol::find_top_level_json_val(schema_str, key, ds, de) || ds >= de || schema_str[ds] != '{') return;
    size_t pos = ds + 1;
    while (pos < de) {
        skip_ws(schema_str, pos);
        if (pos >= de || schema_str[pos] == '}') break;
        if (schema_str[pos] != '"') { ++pos; continue; }
        std::string dname = protocol::parse_json_str_at(schema_str, pos);
        skip_ws(schema_str, pos);
        if (pos < de && schema_str[pos] == ':') ++pos;
        skip_ws(schema_str, pos);
        size_t vs = pos;
        protocol::skip_json_val(schema_str, pos);
        size_t ve = std::min(pos, de);
        if (!dname.empty() && vs < ve && schema_str[vs] == '{') {
            out_defs[dname] = schema_str.substr(vs, ve - vs);
        }
        skip_ws(schema_str, pos);
        if (pos < de && schema_str[pos] == ',') ++pos;
    }
}

// Resolve local "#/$defs/Foo" or "#/definitions/Foo" recursively (cycle-safe depth <= 8).
std::string resolve_local_ref(const std::string& obj,
                              const std::unordered_map<std::string, std::string>& defs,
                              int depth = 0) {
    if (depth >= 8) return obj;
    std::string ref = protocol::top_json_str(obj, "$ref", "");
    if (ref.empty()) return obj;
    std::string target;
    static const std::string kP1 = "#/$defs/";
    static const std::string kP2 = "#/definitions/";
    if (ref.rfind(kP1, 0) == 0) target = ref.substr(kP1.size());
    else if (ref.rfind(kP2, 0) == 0) target = ref.substr(kP2.size());
    else return obj;
    auto it = defs.find(target);
    if (it == defs.end()) return obj;
    return resolve_local_ref(it->second, defs, depth + 1);
}

// Extract union type bitmask + string enums from a property schema (supporting $ref, type, type[], anyOf, oneOf).
void extract_prop_constraints(const std::string& raw_obj,
                              const std::unordered_map<std::string, std::string>& defs,
                              uint16_t& out_mask,
                              std::vector<std::string>& out_enums,
                              int depth = 0) {
    if (depth >= 8) return;
    std::string pobj = resolve_local_ref(raw_obj, defs, depth);

    // 1. Direct "type": "string" or "type": ["string", "null"]
    size_t ts = 0, te = 0;
    if (protocol::find_top_level_json_val(pobj, "type", ts, te) && ts < te) {
        if (pobj[ts] == '"') {
            size_t q = ts;
            out_mask |= parse_prop_type_bit(protocol::parse_json_str_at(pobj, q));
        } else if (pobj[ts] == '[') {
            size_t p = ts + 1;
            while (p < te) {
                skip_ws(pobj, p);
                if (p >= te || pobj[p] == ']') break;
                if (pobj[p] == '"') out_mask |= parse_prop_type_bit(protocol::parse_json_str_at(pobj, p));
                else protocol::skip_json_val(pobj, p);
                skip_ws(pobj, p);
                if (p < te && pobj[p] == ',') ++p;
            }
        }
    }
    // 2. Implicit object if it defines "properties" without explicit "type"
    size_t pps = 0, ppe = 0;
    if (out_mask == 0 && protocol::find_top_level_json_val(pobj, "properties", pps, ppe) && pps < ppe) {
        out_mask |= JSON_T_OBJECT;
    }
    // 3. Direct string "enum": [...]
    size_t es = 0, ee = 0;
    if (protocol::find_top_level_json_val(pobj, "enum", es, ee) && es < ee && pobj[es] == '[') {
        size_t ep = es + 1;
        while (ep < ee) {
            skip_ws(pobj, ep);
            if (ep >= ee || pobj[ep] == ']') break;
            if (pobj[ep] == '"') {
                out_enums.push_back(protocol::parse_json_str_at(pobj, ep));
                out_mask |= JSON_T_STRING;
            } else {
                protocol::skip_json_val(pobj, ep);
            }
            skip_ws(pobj, ep);
            if (ep < ee && pobj[ep] == ',') ++ep;
        }
    }
    // 4. Pydantic v2 "anyOf" / "oneOf" union branches (e.g. Optional[int], Union[str, int], $ref branches)
    for (const char* ukey : {"anyOf", "oneOf"}) {
        size_t us = 0, ue = 0;
        if (protocol::find_top_level_json_val(pobj, ukey, us, ue) && us < ue && pobj[us] == '[') {
            size_t p = us + 1;
            while (p < ue) {
                skip_ws(pobj, p);
                if (p >= ue || pobj[p] == ']') break;
                size_t bs = p;
                protocol::skip_json_val(pobj, p);
                size_t be = std::min(p, ue);
                if (bs < be && pobj[bs] == '{') {
                    extract_prop_constraints(pobj.substr(bs, be - bs), defs, out_mask, out_enums, depth + 1);
                }
                skip_ws(pobj, p);
                if (p < ue && pobj[p] == ',') ++p;
            }
        }
    }
}

} // namespace

CompiledJsonSchema CompiledJsonSchema::make_vision_box_2d() {
    CompiledJsonSchema cs;
    cs.is_schema_mode = true;
    cs.additional_properties = false;
    JsonSchemaPropSpec p;
    p.name = "boxes";
    p.allowed_types_mask = JSON_T_ARRAY;
    p.required = true;
    cs.props.push_back(std::move(p));
    cs.required_mask = 1ULL;
    return cs;
}

CompiledJsonSchema CompiledJsonSchema::parse_from_json(const std::string& raw_json) {
    CompiledJsonSchema cs;
    std::string schema_str = raw_json;
    // Unwrap outer {"name":..., "schema":{...}} if passed directly from OpenAI response_format.json_schema
    size_t ss = 0, se = 0;
    if (protocol::find_top_level_json_val(raw_json, "schema", ss, se) && ss < se && raw_json[ss] == '{') {
        schema_str = raw_json.substr(ss, se - ss);
    }

    // Collect local "$defs" / "definitions" and resolve root "$ref" (full Pydantic v2 parity!)
    std::unordered_map<std::string, std::string> defs;
    collect_schema_defs(schema_str, "$defs", defs);
    collect_schema_defs(schema_str, "definitions", defs);
    schema_str = resolve_local_ref(schema_str, defs, 0);

    // Check additionalProperties: false
    int32_t ap = protocol::top_json_tristate_bool(schema_str, "additionalProperties");
    if (ap == 0) cs.additional_properties = false;

    // Parse required: ["a", "b", ...]
    std::vector<std::string> req_names;
    size_t rs = 0, re = 0;
    if (protocol::find_top_level_json_val(schema_str, "required", rs, re) && rs < re && schema_str[rs] == '[') {
        size_t pos = rs + 1;
        while (pos < re) {
            skip_ws(schema_str, pos);
            if (pos >= re || schema_str[pos] == ']') break;
            if (schema_str[pos] == '"') {
                req_names.push_back(protocol::parse_json_str_at(schema_str, pos));
            } else {
                protocol::skip_json_val(schema_str, pos);
            }
            skip_ws(schema_str, pos);
            if (pos < re && schema_str[pos] == ',') ++pos;
        }
    }

    // Parse properties: { "k": { "type" | "$ref" | "anyOf" | "oneOf" | "enum": ... }, ... }
    size_t ps = 0, pe = 0;
    if (protocol::find_top_level_json_val(schema_str, "properties", ps, pe) && ps < pe && schema_str[ps] == '{') {
        cs.is_schema_mode = true;
        size_t pos = ps + 1;
        while (pos < pe && cs.props.size() < 64) {
            skip_ws(schema_str, pos);
            if (pos >= pe || schema_str[pos] == '}') break;
            if (schema_str[pos] != '"') { ++pos; continue; }
            std::string pname = protocol::parse_json_str_at(schema_str, pos);
            skip_ws(schema_str, pos);
            if (pos < pe && schema_str[pos] == ':') ++pos;
            skip_ws(schema_str, pos);
            size_t vs = pos;
            protocol::skip_json_val(schema_str, pos);
            size_t ve = std::min(pos, pe);
            std::string pobj = (vs < ve) ? schema_str.substr(vs, ve - vs) : "";

            JsonSchemaPropSpec spec;
            spec.name = pname;
            uint16_t tmask = 0;
            extract_prop_constraints(pobj, defs, tmask, spec.enum_strings, 0);
            spec.allowed_types_mask = (tmask != 0) ? tmask : static_cast<uint16_t>(JSON_T_ANY);
            spec.required = (std::find(req_names.begin(), req_names.end(), pname) != req_names.end());

            if (spec.required) cs.required_mask |= (1ULL << cs.props.size());
            cs.props.push_back(std::move(spec));
            skip_ws(schema_str, pos);
            if (pos < pe && schema_str[pos] == ',') ++pos;
        }
    }
    return cs;
}

void VocabFsmIndex::build(const BpeTokenizer& tok, int32_t vocab_size, int32_t eos_id) {
    eos_id_ = eos_id;
    tok_bytes_.resize(static_cast<size_t>(vocab_size));
    for (auto& b : by_first_byte_) b.clear();

    for (int32_t id = 0; id < vocab_size; ++id) {
        if (id == eos_id) continue;
        std::string piece = tok.decode_token(id);
        if (piece.empty()) continue;
        uint8_t fb = static_cast<uint8_t>(piece[0]);
        tok_bytes_[static_cast<size_t>(id)] = std::move(piece);
        by_first_byte_[fb].push_back(id);
    }
}

JsonGrammarFsm::JsonGrammarFsm(const CompiledJsonSchema& schema, bool allow_thinking_prefix)
    : active_(true), json_done_(false), schema_(schema) {
    state_ = State{};
    state_.in_think = allow_thinking_prefix;
    state_.mode = Mode::BEFORE_JSON;
}

bool JsonGrammarFsm::root_requirements_met(const State& st) const {
    if (!schema_.is_schema_mode) return true;
    return (st.seen_root_mask & schema_.required_mask) == schema_.required_mask;
}

bool JsonGrammarFsm::root_key_prefix_possible(const std::string& prefix, uint64_t seen_mask) const {
    if (!schema_.is_schema_mode || schema_.additional_properties) return true;
    for (size_t i = 0; i < schema_.props.size(); ++i) {
        if (seen_mask & (1ULL << i)) continue;
        const auto& nm = schema_.props[i].name;
        if (nm.size() >= prefix.size() && nm.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

bool JsonGrammarFsm::root_key_exact_allowed(const std::string& key, uint64_t seen_mask, int32_t& out_prop_idx) const {
    out_prop_idx = -1;
    if (!schema_.is_schema_mode) return true;
    for (size_t i = 0; i < schema_.props.size(); ++i) {
        if (schema_.props[i].name == key) {
            if (seen_mask & (1ULL << i)) return false; // duplicate root key forbidden
            out_prop_idx = static_cast<int32_t>(i);
            return true;
        }
    }
    return schema_.additional_properties;
}

bool JsonGrammarFsm::root_enum_prefix_possible(int32_t prop_idx, const std::string& prefix) const {
    if (prop_idx < 0 || static_cast<size_t>(prop_idx) >= schema_.props.size()) return true;
    const auto& enums = schema_.props[static_cast<size_t>(prop_idx)].enum_strings;
    if (enums.empty()) return true;
    for (const auto& ev : enums) {
        if (ev.size() >= prefix.size() && ev.compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
}

bool JsonGrammarFsm::root_enum_exact_allowed(int32_t prop_idx, const std::string& val) const {
    if (prop_idx < 0 || static_cast<size_t>(prop_idx) >= schema_.props.size()) return true;
    const auto& enums = schema_.props[static_cast<size_t>(prop_idx)].enum_strings;
    if (enums.empty()) return true;
    return std::find(enums.begin(), enums.end(), val) != enums.end();
}

bool JsonGrammarFsm::value_start_allowed(const State& st, uint8_t ch) const {
    uint16_t mask = JSON_T_ANY;
    if (schema_.is_schema_mode && st.stack.size() == 1 && st.stack.back() == Container::ROOT_OBJ &&
        st.cur_root_prop >= 0 && static_cast<size_t>(st.cur_root_prop) < schema_.props.size()) {
        mask = schema_.props[static_cast<size_t>(st.cur_root_prop)].allowed_types_mask;
    }
    if (ch == '"')                              return (mask & JSON_T_STRING) != 0;
    if (ch == '-' || (ch >= '0' && ch <= '9'))  return (mask & (JSON_T_INTEGER | JSON_T_NUMBER)) != 0;
    if (ch == 't' || ch == 'f')                 return (mask & JSON_T_BOOLEAN) != 0;
    if (ch == 'n')                              return (mask & JSON_T_NULL) != 0;
    if (ch == '{')                              return (mask & JSON_T_OBJECT) != 0;
    if (ch == '[')                              return (mask & JSON_T_ARRAY) != 0;
    return false;
}

void JsonGrammarFsm::finish_value(State& st) {
    if (st.stack.empty()) {
        st.mode = Mode::DONE;
        st.json_done = true;
    } else if (st.stack.back() == Container::ARR) {
        st.mode = Mode::ARR_AFTER_VAL;
    } else {
        st.mode = Mode::OBJ_AFTER_VAL;
        if (st.stack.size() == 1 && st.stack.back() == Container::ROOT_OBJ) {
            st.cur_root_prop = -1;
        }
    }
}

bool JsonGrammarFsm::step_byte(State& st, uint8_t ch) const {
    // Support BOTH official Hy4.1 `</think:opensource>` (19 B) AND generic `</think>` (8 B)!
    if (st.in_think) {
        st.think_tail.push_back(static_cast<char>(ch));
        if (st.think_tail.size() > 24) st.think_tail.erase(0, st.think_tail.size() - 24);
        static const std::string kThinkEnd1 = "</think:opensource>";
        static const std::string kThinkEnd2 = "</think>";
        auto ends_with = [](const std::string& s, const std::string& suf) {
            return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
        };
        if (ends_with(st.think_tail, kThinkEnd1) || ends_with(st.think_tail, kThinkEnd2)) {
            st.in_think = false;
            st.think_tail.clear();
        }
        return true;
    }

    auto start_val = [&](uint8_t c) -> bool {
        if (!value_start_allowed(st, c)) return false;
        if (c == '"') {
            st.mode = Mode::IN_STRING;
            st.str_is_key = false;
            st.str_is_root_key = false;
            st.str_is_root_val = (schema_.is_schema_mode && st.stack.size() == 1 &&
                                  st.stack.back() == Container::ROOT_OBJ && st.cur_root_prop >= 0);
            st.cur_str.clear();
            return true;
        }
        if (c == '{') {
            st.stack.push_back(Container::OBJ);
            st.mode = Mode::OBJ_START_OR_END;
            return true;
        }
        if (c == '[') {
            st.stack.push_back(Container::ARR);
            st.mode = Mode::ARR_START_OR_END;
            return true;
        }
        if (c == '-') { st.mode = Mode::IN_NUM_SIGN; return true; }
        if (c == '0') { st.mode = Mode::IN_NUM_ZERO; return true; }
        if (c >= '1' && c <= '9') { st.mode = Mode::IN_NUM_INT; return true; }
        if (c == 't') { st.mode = Mode::IN_LIT; st.lit_target = "true";  st.lit_pos = 1; return true; }
        if (c == 'f') { st.mode = Mode::IN_LIT; st.lit_target = "false"; st.lit_pos = 1; return true; }
        if (c == 'n') { st.mode = Mode::IN_LIT; st.lit_target = "null";  st.lit_pos = 1; return true; }
        return false;
    };

    switch (st.mode) {
        case Mode::BEFORE_JSON:
            if (is_ws(ch)) return true;
            if (ch == '{') {
                st.stack.push_back(Container::ROOT_OBJ);
                st.mode = Mode::OBJ_START_OR_END;
                return true;
            }
            return false;

        case Mode::OBJ_START_OR_END:
            if (is_ws(ch)) return true;
            if (ch == '}') {
                if (st.stack.empty()) return false;
                if (st.stack.back() == Container::ROOT_OBJ && !root_requirements_met(st)) return false;
                st.stack.pop_back();
                finish_value(st);
                return true;
            }
            if (ch == '"') {
                st.mode = Mode::IN_STRING;
                st.str_is_key = true;
                st.str_is_root_key = (!st.stack.empty() && st.stack.size() == 1 && st.stack.back() == Container::ROOT_OBJ);
                st.str_is_root_val = false;
                st.cur_str.clear();
                return true;
            }
            return false;

        case Mode::OBJ_KEY_OR_END:
            if (is_ws(ch)) return true;
            if (ch == '"') {
                st.mode = Mode::IN_STRING;
                st.str_is_key = true;
                st.str_is_root_key = (!st.stack.empty() && st.stack.size() == 1 && st.stack.back() == Container::ROOT_OBJ);
                st.str_is_root_val = false;
                st.cur_str.clear();
                return true;
            }
            return false;

        case Mode::OBJ_AFTER_KEY:
            if (is_ws(ch)) return true;
            if (ch == ':') { st.mode = Mode::OBJ_EXPECT_VAL; return true; }
            return false;

        case Mode::OBJ_EXPECT_VAL:
            if (is_ws(ch)) return true;
            return start_val(ch);

        case Mode::OBJ_AFTER_VAL:
            if (is_ws(ch)) return true;
            if (ch == ',') {
                // In strict root schema with additionalProperties=false, disallow ',' if all properties already seen
                if (schema_.is_schema_mode && !schema_.additional_properties &&
                    st.stack.size() == 1 && st.stack.back() == Container::ROOT_OBJ) {
                    const uint64_t all_mask = (schema_.props.size() == 64) ? ~0ULL : ((1ULL << schema_.props.size()) - 1ULL);
                    if ((st.seen_root_mask & all_mask) == all_mask) return false;
                }
                st.mode = Mode::OBJ_KEY_OR_END;
                return true;
            }
            if (ch == '}') {
                if (st.stack.empty()) return false;
                if (st.stack.back() == Container::ROOT_OBJ && !root_requirements_met(st)) return false;
                st.stack.pop_back();
                finish_value(st);
                return true;
            }
            return false;

        case Mode::ARR_START_OR_END:
            if (is_ws(ch)) return true;
            if (ch == ']') {
                if (st.stack.empty()) return false;
                st.stack.pop_back();
                finish_value(st);
                return true;
            }
            return start_val(ch);

        case Mode::ARR_EXPECT_VAL:
            if (is_ws(ch)) return true;
            return start_val(ch);

        case Mode::ARR_AFTER_VAL:
            if (is_ws(ch)) return true;
            if (ch == ',') { st.mode = Mode::ARR_EXPECT_VAL; return true; }
            if (ch == ']') {
                if (st.stack.empty()) return false;
                st.stack.pop_back();
                finish_value(st);
                return true;
            }
            return false;

        case Mode::IN_STRING:
            if (ch < 0x20) return false; // RFC 8259 forbids unescaped control characters
            if (ch == '"') {
                if (st.str_is_key) {
                    if (st.str_is_root_key) {
                        int32_t pidx = -1;
                        if (!root_key_exact_allowed(st.cur_str, st.seen_root_mask, pidx)) return false;
                        st.cur_root_prop = pidx;
                        if (pidx >= 0) st.seen_root_mask |= (1ULL << pidx);
                    }
                    st.str_is_key = false;
                    st.str_is_root_key = false;
                    st.cur_str.clear();
                    st.mode = Mode::OBJ_AFTER_KEY;
                    return true;
                }
                if (st.str_is_root_val) {
                    if (!root_enum_exact_allowed(st.cur_root_prop, st.cur_str)) return false;
                    st.str_is_root_val = false;
                }
                st.cur_str.clear();
                finish_value(st);
                return true;
            }
            if (ch == '\\') {
                if (st.str_is_root_key && schema_.is_schema_mode && !schema_.additional_properties) return false;
                st.mode = Mode::IN_STRING_ESC;
                return true;
            }
            if (st.str_is_root_key || st.str_is_root_val) {
                st.cur_str.push_back(static_cast<char>(ch));
                if (st.str_is_root_key && !root_key_prefix_possible(st.cur_str, st.seen_root_mask)) return false;
                if (st.str_is_root_val && !root_enum_prefix_possible(st.cur_root_prop, st.cur_str)) return false;
            }
            return true;

        case Mode::IN_STRING_ESC:
            if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' || ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
                st.mode = Mode::IN_STRING;
                return true;
            }
            if (ch == 'u') { st.mode = Mode::IN_STRING_U1; return true; }
            return false;

        case Mode::IN_STRING_U1: if (is_hex(ch)) { st.mode = Mode::IN_STRING_U2; return true; } return false;
        case Mode::IN_STRING_U2: if (is_hex(ch)) { st.mode = Mode::IN_STRING_U3; return true; } return false;
        case Mode::IN_STRING_U3: if (is_hex(ch)) { st.mode = Mode::IN_STRING_U4; return true; } return false;
        case Mode::IN_STRING_U4: if (is_hex(ch)) { st.mode = Mode::IN_STRING;    return true; } return false;

        case Mode::IN_NUM_SIGN:
            if (ch == '0') { st.mode = Mode::IN_NUM_ZERO; return true; }
            if (ch >= '1' && ch <= '9') { st.mode = Mode::IN_NUM_INT; return true; }
            return false;

        case Mode::IN_NUM_ZERO:
        case Mode::IN_NUM_INT: {
            bool is_int_only = false;
            if (schema_.is_schema_mode && st.stack.size() == 1 &&
                st.stack.back() == Container::ROOT_OBJ && st.cur_root_prop >= 0) {
                const uint16_t m = schema_.props[static_cast<size_t>(st.cur_root_prop)].allowed_types_mask;
                is_int_only = ((m & JSON_T_INTEGER) != 0) && ((m & JSON_T_NUMBER) == 0);
            }
            if (st.mode == Mode::IN_NUM_INT && ch >= '0' && ch <= '9') return true;
            if (!is_int_only && ch == '.') { st.mode = Mode::IN_NUM_DOT; return true; }
            if (!is_int_only && (ch == 'e' || ch == 'E')) { st.mode = Mode::IN_NUM_EXP_SIGN; return true; }
            // Delimiter finishes number -> re-dispatch byte in parent container!
            finish_value(st);
            return step_byte(st, ch);
        }

        case Mode::IN_NUM_DOT:
            if (ch >= '0' && ch <= '9') { st.mode = Mode::IN_NUM_FRAC; return true; }
            return false;

        case Mode::IN_NUM_FRAC:
            if (ch >= '0' && ch <= '9') return true;
            if (ch == 'e' || ch == 'E') { st.mode = Mode::IN_NUM_EXP_SIGN; return true; }
            finish_value(st);
            return step_byte(st, ch);

        case Mode::IN_NUM_EXP_SIGN:
            if (ch == '+' || ch == '-') { st.mode = Mode::IN_NUM_EXP_DIG; return true; }
            if (ch >= '0' && ch <= '9') { st.mode = Mode::IN_NUM_EXP_DIG; return true; }
            return false;

        case Mode::IN_NUM_EXP_DIG:
            if (ch >= '0' && ch <= '9') return true;
            finish_value(st);
            return step_byte(st, ch);

        case Mode::IN_LIT:
            if (st.lit_pos < st.lit_target.size() && static_cast<char>(ch) == st.lit_target[st.lit_pos]) {
                ++st.lit_pos;
                if (st.lit_pos == st.lit_target.size()) finish_value(st);
                return true;
            }
            return false;

        case Mode::DONE:
            return is_ws(ch);
    }
    return false;
}

bool JsonGrammarFsm::can_accept_token(const std::string& bytes, bool is_eos) const {
    if (!active_) return true;
    if (is_eos) {
        return !state_.in_think && state_.json_done;
    }
    if (bytes.empty()) return false;
    State tmp = state_;
    for (unsigned char c : bytes) {
        if (!step_byte(tmp, c)) return false;
    }
    return true;
}

void JsonGrammarFsm::advance(const std::string& bytes) {
    if (!active_) return;
    for (unsigned char c : bytes) {
        if (!step_byte(state_, c)) break;
    }
    json_done_ = state_.json_done;
}

std::array<bool, 256> JsonGrammarFsm::allowed_first_bytes() const {
    std::array<bool, 256> ok{};
    if (!active_ || state_.in_think) {
        ok.fill(true);
        return ok;
    }
    for (int c = 0; c < 256; ++c) {
        State tmp = state_;
        ok[static_cast<size_t>(c)] = step_byte(tmp, static_cast<uint8_t>(c));
    }
    return ok;
}

int32_t JsonGrammarFsm::pick_best_legal_token(const std::vector<float>& logits,
                                              const VocabFsmIndex& vidx) const {
    const int32_t V = std::min<int32_t>(static_cast<int32_t>(logits.size()), vidx.vocab_size());
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t best_id = vidx.eos_id();

    // Check EOS first if JSON is complete
    if (can_accept_token("", true) && vidx.eos_id() < V) {
        best_v = logits[static_cast<size_t>(vidx.eos_id())];
        best_id = vidx.eos_id();
    }

    // 256-byte first-byte prefilter: only inspect vocab tokens whose first byte is structurally legal!
    const auto fb_ok = allowed_first_bytes();
    for (int b = 0; b < 256; ++b) {
        if (!fb_ok[static_cast<size_t>(b)]) continue;
        for (int32_t id : vidx.tokens_starting_with(static_cast<uint8_t>(b))) {
            if (id >= V) continue;
            const float lv = logits[static_cast<size_t>(id)];
            if (lv <= best_v || !std::isfinite(lv)) continue;
            if (can_accept_token(vidx.token_bytes(id), false)) {
                best_v = lv;
                best_id = id;
            }
        }
    }
    return best_id;
}

} // namespace huateng
