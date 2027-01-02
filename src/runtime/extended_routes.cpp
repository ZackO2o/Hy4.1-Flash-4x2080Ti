#include "huateng/extended_routes.hpp"
#include "huateng/json_fsm.hpp"
#include "huateng/openai_protocol.hpp"
#include "huateng/salience_guard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace huateng {

using namespace protocol;

namespace {

struct StoredResponseItem {
    std::string id;
    std::string model;
    int64_t created_at = 0;
    std::string output_text;
    std::string reasoning_text;
    std::vector<ChatMessage> history;
    int32_t input_tokens = 0;
    int32_t output_tokens = 0;
    std::string status = "completed";
};

struct ResponsesStore {
    static constexpr size_t kMaxEntries = 128;
    std::mutex mu;
    std::deque<std::string> order;
    std::unordered_map<std::string, StoredResponseItem> map;

    void put(StoredResponseItem item) {
        std::lock_guard<std::mutex> lk(mu);
        if (map.count(item.id) == 0) {
            order.push_back(item.id);
            while (order.size() > kMaxEntries) {
                map.erase(order.front());
                order.pop_front();
            }
        }
        map[item.id] = std::move(item);
    }

    bool get(const std::string& id, StoredResponseItem& out) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(id);
        if (it == map.end()) return false;
        out = it->second;
        return true;
    }

    bool erase(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu);
        return map.erase(id) > 0;
    }
};

void append_or_prepend_system(std::vector<ChatMessage>& msgs, const std::string& note) {
    if (note.empty()) return;
    if (!msgs.empty() && msgs.front().role == "system") {
        if (!msgs.front().content.empty()) msgs.front().content += "\n\n";
        msgs.front().content += note;
    } else {
        msgs.insert(msgs.begin(), {"system", note, "", "", {}});
    }
}

} // namespace

OpenAIServer::ExtraRouteHandler make_extended_route_handler(
    Hy41Tp4Runner& tp4,
    AdapterManager& adapters,
    const SamplingParams& default_sp,
    bool use_graph,
    bool use_spec,
    std::atomic<uint64_t>& total_requests,
    std::atomic<uint64_t>& total_prompt_tokens,
    std::atomic<uint64_t>& total_completion_tokens,
    std::atomic<uint64_t>& req_id_seq) {

    auto resp_store = std::make_shared<ResponsesStore>();

    return [&, resp_store](const std::string& method, const std::string& path,
                           const std::string& body, const OpenAIServer::StreamEmitFn& emit,
                           int& out_code, std::string& out_body, bool& out_streamed) -> bool {
        out_streamed = false;
        const int cfd = OpenAIServer::current_client_fd();
        auto make_cancel_probe = [cfd]() -> std::function<bool()> {
            if (cfd < 0) return nullptr;
            return [cfd]() { return OpenAIServer::peer_socket_disconnected(cfd); };
        };

        // ---------------------------------------------------------------------
        // 1. POST /v1/nll — Exact 120,832-Vocab FP64 NLL / PPL Self-Audit
        // ---------------------------------------------------------------------
        if (method == "POST" && path == "/v1/nll") {
            std::string prompt = top_json_str(body, "prompt", "");
            std::string cont   = top_json_str(body, "continuation", "");
            if (prompt.empty() || cont.empty()) {
                out_code = 400;
                out_body = make_openai_error_json("Both 'prompt' and 'continuation' are required");
                return true;
            }
            std::string req_model = top_json_str(body, "model", "Hy4.1-flash-INT4");
            const int32_t req_unc = -1;
            auto sel = AdapterManager::parse_model_spec(req_model);
            double nll = 0.0, sum_lp = 0.0;
            int32_t ctoks = 0;
            Status st = tp4.eval_continuation_nll(prompt, cont, req_unc, adapters, sel, nll, sum_lp, ctoks);
            if (!st) {
                out_code = 400;
                out_body = make_openai_error_json(st.message);
                return true;
            }
            std::ostringstream oss;
            oss.precision(8);
            oss << std::fixed
                << "{\"object\":\"nll_audit\",\"model\":\"" << json_escape(req_model)
                << "\",\"uncensored\":" << (tp4.resolve_uncensor(req_unc) ? "true" : "false")
                << ",\"continuation_tokens\":" << ctoks
                << ",\"sum_logprob\":" << sum_lp
                << ",\"nll\":" << nll
                << ",\"ppl\":" << std::exp(std::min(nll, 50.0)) << "}";
            out_code = 200;
            out_body = oss.str();
            return true;
        }

        // ---------------------------------------------------------------------
        // 2. POST /v1/context/analyze — Zero-GPU O(L) Salience / Noise / Anchor Radar
        // ---------------------------------------------------------------------
        if (method == "POST" && path == "/v1/context/analyze") {
            std::string text = top_json_str(body, "text", "");
            if (text.empty()) text = top_json_str(body, "prompt", "");
            if (text.empty()) {
                out_code = 400;
                out_body = make_openai_error_json("Missing non-empty 'text' or 'prompt'");
                return true;
            }
            auto ids = tp4.tokenizer().encode(text, false);
            auto prof = analyze_prompt_salience_cpu(ids, tp4.tokenizer(), 262144);
            const int32_t total_g = static_cast<int32_t>(prof.group_gate.size());
            const double noise_pct = (total_g > 0) ? (100.0 * prof.noise_groups / total_g) : 0.0;
            std::ostringstream oss;
            oss << "{\"object\":\"context_analysis\",\"tokens\":" << ids.size()
                << ",\"total_groups\":" << total_g
                << ",\"noise_groups\":" << prof.noise_groups
                << ",\"anchor_groups\":" << prof.anchor_groups
                << ",\"boilerplate_groups\":" << prof.boilerplate_groups
                << ",\"estimated_noise_percent\":" << noise_pct
                << ",\"estimated_clean_tokens\":" << std::max<int32_t>(0, static_cast<int32_t>(ids.size()) - prof.noise_groups * 4)
                << ",\"anchors_detected\":" << prof.anchors.size() << "}";
            out_code = 200;
            out_body = oss.str();
            return true;
        }

        // ---------------------------------------------------------------------
        // 3. POST /v1/cache/pin | POST /v1/cache/unpin | GET /v1/cache/pins
        // ---------------------------------------------------------------------
        if (method == "GET" && path == "/v1/cache/pins") {
            out_code = 200;
            out_body = tp4.list_pinned_prefixes_json();
            return true;
        }
        if (method == "POST" && path == "/v1/cache/pin") {
            std::string label = top_json_str(body, "label", "");
            std::string text  = top_json_str(body, "prompt", "");
            if (text.empty()) text = top_json_str(body, "text", "");
            int64_t ttl = static_cast<int64_t>(top_json_int(body, "ttl_secs", 3600));
            std::string tenant = top_json_str(body, "user", "");
            const int32_t req_unc = -1;
            int32_t n_toks = 0;
            Status st = tp4.pin_prefix_text(label, text, ttl, tenant, req_unc, n_toks);
            if (!st) {
                out_code = 400;
                out_body = make_openai_error_json(st.message);
                return true;
            }
            out_code = 200;
            out_body = "{\"status\":\"pinned\",\"label\":\"" + json_escape(label) +
                       "\",\"tokens\":" + std::to_string(n_toks) +
                       ",\"ttl_secs\":" + std::to_string(ttl) + "}";
            return true;
        }
        if (method == "POST" && path == "/v1/cache/unpin") {
            std::string label = top_json_str(body, "label", "");
            bool ok = tp4.unpin_prefix_label(label);
            out_code = ok ? 200 : 404;
            out_body = ok ? ("{\"status\":\"unpinned\",\"label\":\"" + json_escape(label) + "\"}")
                          : make_openai_error_json("Pin label not found", "not_found_error");
            return true;
        }

        // ---------------------------------------------------------------------
        // 4. POST /v1/state/fanout (and /v1/swarm/fanout) — Prefill Once, CoW Fork N
        // ---------------------------------------------------------------------
        if (method == "POST" && (path == "/v1/state/fanout" || path == "/v1/swarm/fanout")) {
            std::string shared = top_json_str(body, "shared_prefix", "");
            const bool raw_mode = top_json_bool(body, "raw", false);
            size_t bs = 0, be = 0;
            if (!find_top_level_json_val(body, "branches", bs, be) || bs >= be || body[bs] != '[') {
                out_code = 400;
                out_body = make_openai_error_json("Missing 'branches' array");
                return true;
            }
            // By default (raw=false), wrap shared_prefix in official Hy4.1 chat template header so ALL
            // branches share 100% of the exact same KV prefix while entering proper instruction mode!
            static const std::string kHyS = "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>";
            static const std::string kHyM = "<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>";
            static const std::string kHyE = "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>";
            static const std::string kHyR = "<\xef\xbd\x9creasoning_mode:opensource\xef\xbd\x9c>";
            const std::string eff_shared = raw_mode
                ? shared
                : (kHyS + "system" + kHyM + kHyR + "reasoning_effort:no_think" + kHyE +
                   kHyS + "user" + kHyM + shared);

            std::vector<Hy41Tp4Runner::FanoutBranch> branches;
            size_t p = bs + 1;
            while (p < be) {
                while (p < be && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
                if (p >= be || body[p] == ']') break;
                size_t os = p;
                skip_json_val(body, p);
                std::string bobj = body.substr(os, std::min(p, be) - os);

                Hy41Tp4Runner::FanoutBranch br;
                std::string raw_suf = top_json_str(bobj, "suffix", "");
                if (raw_suf.empty()) raw_suf = top_json_str(bobj, "prompt", "");
                br.suffix_prompt = raw_mode
                    ? raw_suf
                    : ("\n" + raw_suf + kHyE + kHyS + "assistant" + kHyM + "<think:opensource></think:opensource>");
                br.sp = default_sp;
                float t = top_json_float(bobj, "temperature", 0.0f);
                br.sp.temperature = std::clamp(std::isfinite(t) ? t : 0.0f, 0.0f, 4.0f);
                br.sp.greedy = (br.sp.temperature <= 1e-5f);
                br.sp.max_new_tokens = std::clamp(top_json_int(bobj, "max_tokens", 256), 1, Hy41Tp4Runner::kMaxOutputTokens);
                br.sp.tenant_scope = top_json_str(bobj, "user", top_json_str(body, "user", ""));
                br.sp.priority = parse_priority_str(top_json_str(bobj, "priority", "worker"));
                br.sp.cancel_check = make_cancel_probe();
                std::string rf_hint, rf_err, rf_code;
                if (!parse_response_format_fsm(bobj, "response_format", false, br.sp.json_schema_fsm, rf_hint, rf_err, rf_code)) {
                    out_code = 400;
                    out_body = make_openai_error_json(rf_err, "invalid_request_error", rf_code);
                    return true;
                }
                br.uncensor_override = -1;
                std::string bmod = top_json_str(bobj, "model", "Hy4.1-flash-INT4");
                br.sel = AdapterManager::parse_model_spec(bmod);
                branches.push_back(std::move(br));
            }
            if (branches.empty()) {
                out_code = 400;
                out_body = make_openai_error_json("'branches' must be non-empty");
                return true;
            }
            std::vector<Hy41Tp4Runner::FanoutBranchResult> res;
            int32_t shared_toks = 0;
            auto t0 = std::chrono::steady_clock::now();
            Status st = tp4.execute_swarm_fanout(eff_shared, branches, adapters, res, &shared_toks);
            double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!st) {
                out_code = 400;
                out_body = make_openai_error_json(st.message);
                return true;
            }
            std::ostringstream oss;
            oss << "{\"object\":\"swarm.fanout\",\"shared_prefix_tokens\":" << shared_toks
                << ",\"wall_ms\":" << (wall_s * 1000.0) << ",\"results\":[";
            for (size_t i = 0; i < res.size(); ++i) {
                if (i > 0) oss << ",";
                oss << "{\"index\":" << i
                    << ",\"ok\":" << (res[i].status ? "true" : "false")
                    << ",\"text\":\"" << json_escape(res[i].text)
                    << "\",\"cached_tokens\":" << res[i].outcome.cached_tokens
                    << ",\"prompt_tokens\":" << res[i].outcome.prompt_tokens
                    << ",\"completion_tokens\":" << res[i].outcome.completion_tokens
                    << ",\"tok_per_sec\":" << res[i].tok_per_sec << "}";
            }
            oss << "]}";
            out_code = 200;
            out_body = oss.str();
            return true;
        }

        // ---------------------------------------------------------------------
        // 5. POST /v1/messages/count_tokens & POST /v1/messages (Anthropic Native API)
        // ---------------------------------------------------------------------
        if (method == "POST" && path == "/v1/messages/count_tokens") {
            std::vector<ChatMessage> msgs;
            std::vector<std::string> tool_defs, img_urls;
            parse_anthropic_request(body, msgs, tool_defs, img_urls);
            if (msgs.empty()) {
                out_code = 400;
                out_body = make_openai_error_json("messages must be a non-empty array");
                return true;
            }
            std::string formatted = TokenSampler::format_hy41_messages(msgs, false, tool_defs);
            int32_t cnt = static_cast<int32_t>(tp4.tokenizer().encode(formatted, false).size());
            out_code = 200;
            out_body = "{\"input_tokens\":" + std::to_string(cnt) + "}";
            return true;
        }

        if (method == "POST" && path == "/v1/messages") {
            bool has_mt = false;
            int32_t req_max = 0;
            if (!parse_top_json_pos_int_or_null(body, "max_tokens", has_mt, req_max) || !has_mt || req_max <= 0) {
                out_code = 400;
                out_body = make_openai_error_json("Anthropic /v1/messages requires positive integer 'max_tokens'");
                return true;
            }
            std::vector<ChatMessage> msgs;
            std::vector<std::string> tool_defs, img_urls;
            parse_anthropic_request(body, msgs, tool_defs, img_urls);
            if (msgs.empty()) {
                out_code = 400;
                out_body = make_openai_error_json("messages must be a non-empty array");
                return true;
            }

            // Support Anthropic tool_choice: {"type":"auto"|"any"|"none"|"tool", "name":"..."}
            // Keep tool_defs in rendered prompt when type=="none" to preserve 100% Prefix Cache hits!
            bool anthropic_tools_disabled = false;
            {
                size_t tcs = 0, tce = 0;
                if (find_top_level_json_val(body, "tool_choice", tcs, tce) && tcs < tce && body[tcs] == '{') {
                    std::string tc_obj = body.substr(tcs, tce - tcs);
                    std::string tc_type = top_json_str(tc_obj, "type", "auto");
                    if (tc_type == "none") {
                        anthropic_tools_disabled = true;
                        bool has_prior_tool_msg = false;
                        for (const auto& m : msgs) {
                            if (m.role == "tool" || !m.tool_calls.empty()) { has_prior_tool_msg = true; break; }
                        }
                        if (!has_prior_tool_msg) tool_defs.clear();
                        append_or_prepend_system(msgs, "Tool calling is disabled for this turn (tool_choice=\"none\"). Do NOT call any function, do NOT say you will call a tool, and do NOT output tool-call JSON or markup. Answer the user directly in plain text.");
                    } else if (tc_type == "any" && !tool_defs.empty()) {
                        append_or_prepend_system(msgs, "You MUST call at least one of the provided functions in your response.");
                    } else if (tc_type == "tool" && !tool_defs.empty()) {
                        std::string forced = top_json_str(tc_obj, "name", "");
                        if (!forced.empty()) {
                            append_or_prepend_system(msgs, "You MUST call the function \"" + forced + "\" in your response.");
                        }
                    }
                }
            }
            const bool allow_tools_exec = (!anthropic_tools_disabled && !tool_defs.empty());
            const ToolParamTypes tool_param_types = allow_tools_exec ? extract_tool_param_types(tool_defs) : ToolParamTypes{};

            std::string req_model = top_json_str(body, "model", "Hy4.1-flash-INT4");
            SamplingParams rsp = default_sp;
            rsp.max_new_tokens = std::clamp(req_max, 1, Hy41Tp4Runner::kMaxOutputTokens);
            float t = top_json_float(body, "temperature", default_sp.greedy ? 0.0f : default_sp.temperature);
            rsp.temperature = std::clamp(std::isfinite(t) ? t : 0.0f, 0.0f, 4.0f);
            rsp.greedy = (rsp.temperature <= 1e-5f);
            bool enable_think = false;
            int32_t think_budget = 0;
            resolve_thinking_params(body, rsp.max_new_tokens, enable_think, think_budget);
            rsp.enable_thinking = enable_think;
            rsp.max_thinking_tokens = think_budget;
            rsp.suppress_tool_tags = !allow_tools_exec;
            rsp.priority = parse_priority_str(top_json_str(body, "priority", "interactive"));
            rsp.cancel_check = make_cancel_probe();
            // Anthropic stop_sequences
            {
                size_t ss = 0, se = 0;
                if (find_top_level_json_val(body, "stop_sequences", ss, se) && ss < se && body[ss] == '[') {
                    size_t sp = ss + 1;
                    while (sp < se && rsp.stop_sequences.size() < 8) {
                        while (sp < se && (body[sp] == ' ' || body[sp] == '\t' || body[sp] == '\n' || body[sp] == '\r' || body[sp] == ',')) ++sp;
                        if (sp >= se || body[sp] == ']') break;
                        if (body[sp] == '"') {
                            std::string s = parse_json_str_at(body, sp);
                            if (!s.empty()) rsp.stop_sequences.push_back(std::move(s));
                        } else {
                            skip_json_val(body, sp);
                        }
                    }
                }
            }

            const int32_t req_unc = -1;
            auto sel = AdapterManager::parse_model_spec(req_model);
            TokenSampler::LoopGuardAction lg_act{};
            std::string formatted = TokenSampler::format_hy41_messages(
                msgs, enable_think, tool_defs, rsp.loop_guard ? &lg_act : nullptr);
            if (lg_act.stage != TokenSampler::LoopGuardAction::NONE) {
                rsp.greedy = false;
                rsp.temperature = std::max(rsp.temperature, 0.75f);
                rsp.top_p = std::max(rsp.top_p, 0.95f);
                rsp.top_k = 256;
                if (lg_act.enable_micro_think) {
                    enable_think = true;
                    rsp.enable_thinking = true;
                    rsp.max_thinking_tokens = 320;
                }
                if (lg_act.force_suppress_tools) {
                    rsp.suppress_tool_tags = true;
                    tool_defs.clear();
                }
            }
            const bool want_stream = top_json_bool(body, "stream", false);

            std::string reply;
            double tps = 0.0;
            Hy41Tp4Runner::GenerateOutcome oc{};
            Status gst = Status::OK();
            if (!img_urls.empty() && tp4.vit_loaded()) {
                std::vector<Hy41Tp4Runner::VisionImage> vimgs;
                for (const auto& u : img_urls) {
                    Hy41Tp4Runner::VisionImage vi;
                    if (!load_image_from_url_or_path(u, vi.rgb_hw3, vi.height, vi.width)) {
                        out_code = 400;
                        out_body = make_openai_error_json("Invalid image block in Anthropic /v1/messages");
                        return true;
                    }
                    vimgs.push_back(std::move(vi));
                }
                gst = tp4.generate_multimodal(formatted, vimgs, rsp, adapters, sel, reply, &tps, req_unc, nullptr, &oc);
            } else {
                gst = tp4.generate_concurrent(formatted, rsp, adapters, sel, reply, &tps, use_graph, use_spec, req_unc, nullptr, &oc);
            }
            if (!gst) {
                out_code = 400;
                out_body = make_openai_error_json(gst.message);
                return true;
            }

            std::string reasoning_str, content_str;
            std::vector<ToolCallItem> parsed_calls;
            bool stopped = false;
            const bool has_calls = finalize_assistant_reply(
                reply, enable_think, rsp.stop_sequences,
                allow_tools_exec, !allow_tools_exec, &tool_param_types,
                reasoning_str, content_str, parsed_calls, stopped,
                oc.suppressed_tool_attempt);

            const std::string msg_id = "msg_ht_" + std::to_string(req_id_seq.fetch_add(1, std::memory_order_relaxed));
            const char* stop_reason = has_calls ? "tool_use" : (stopped ? "stop_sequence" : ((oc.hit_length || oc.hit_loop) ? "max_tokens" : "end_turn"));
            total_requests.fetch_add(1, std::memory_order_relaxed);
            total_prompt_tokens.fetch_add(static_cast<uint64_t>(std::max(0, oc.prompt_tokens)), std::memory_order_relaxed);
            total_completion_tokens.fetch_add(static_cast<uint64_t>(std::max(0, oc.completion_tokens)), std::memory_order_relaxed);

            if (want_stream) {
                out_streamed = true;
                (void)emit("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + msg_id +
                           "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(req_model) +
                           "\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":" + std::to_string(oc.prompt_tokens) +
                           ",\"cache_read_input_tokens\":" + std::to_string(oc.cached_tokens) + ",\"output_tokens\":0}}}\n\n");
                int idx = 0;
                if (!reasoning_str.empty()) {
                    (void)emit("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(idx) +
                               ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n");
                    (void)emit("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(idx) +
                               ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + json_escape(reasoning_str) + "\"}}\n\n");
                    (void)emit("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}\n\n");
                    ++idx;
                }
                if (!content_str.empty() || !has_calls) {
                    (void)emit("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(idx) +
                               ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
                    if (!content_str.empty()) {
                        (void)emit("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(idx) +
                                   ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + json_escape(content_str) + "\"}}\n\n");
                    }
                    (void)emit("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}\n\n");
                    ++idx;
                }
                for (const auto& tc : parsed_calls) {
                    (void)emit("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(idx) +
                               ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + json_escape(tc.id) +
                               "\",\"name\":\"" + json_escape(tc.name) + "\",\"input\":{}}}\n\n");
                    (void)emit("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(idx) +
                               ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" + json_escape(tc.arguments_json) + "\"}}\n\n");
                    (void)emit("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}\n\n");
                    ++idx;
                }
                (void)emit("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                           std::string(stop_reason) + "\"},\"usage\":{\"output_tokens\":" + std::to_string(oc.completion_tokens) + "}}\n\n");
                (void)emit("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
                return true;
            }

            std::ostringstream oss;
            oss << "{\"id\":\"" << msg_id << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                << json_escape(req_model) << "\",\"content\":[";
            bool first_blk = true;
            if (!reasoning_str.empty()) {
                oss << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(reasoning_str) << "\"}";
                first_blk = false;
            }
            if (!content_str.empty() || !has_calls) {
                if (!first_blk) oss << ",";
                oss << "{\"type\":\"text\",\"text\":\"" << json_escape(content_str) << "\"}";
                first_blk = false;
            }
            for (const auto& tc : parsed_calls) {
                if (!first_blk) oss << ",";
                oss << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id)
                    << "\",\"name\":\"" << json_escape(tc.name)
                    << "\",\"input\":" << (tc.arguments_json.empty() ? "{}" : tc.arguments_json) << "}";
                first_blk = false;
            }
            oss << "],\"stop_reason\":\"" << stop_reason << "\",\"usage\":{\"input_tokens\":" << oc.prompt_tokens
                << ",\"cache_read_input_tokens\":" << oc.cached_tokens
                << ",\"output_tokens\":" << oc.completion_tokens << "}}";
            out_code = 200;
            out_body = oss.str();
            return true;
        }

        // ---------------------------------------------------------------------
        // 6. Stateful OpenAI /v1/responses + GET/DELETE /v1/responses/{id}
        // ---------------------------------------------------------------------
        if (path.rfind("/v1/responses/", 0) == 0 && (method == "GET" || method == "DELETE")) {
            std::string rid = path.substr(14);
            if (method == "DELETE") {
                bool ok = resp_store->erase(rid);
                out_code = ok ? 200 : 404;
                out_body = ok ? ("{\"id\":\"" + json_escape(rid) + "\",\"object\":\"response\",\"deleted\":true}")
                              : make_openai_error_json("Response ID not found", "not_found_error");
                return true;
            }
            StoredResponseItem item;
            if (!resp_store->get(rid, item)) {
                out_code = 404;
                out_body = make_openai_error_json("Response ID not found", "not_found_error");
                return true;
            }
            std::ostringstream oss;
            oss << "{\"id\":\"" << json_escape(item.id) << "\",\"object\":\"response\",\"created_at\":" << item.created_at
                << ",\"status\":\"" << item.status << "\",\"model\":\"" << json_escape(item.model)
                << "\",\"output_text\":\"" << json_escape(item.output_text)
                << "\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\""
                << json_escape(item.output_text) << "\"}]}],\"usage\":{\"input_tokens\":" << item.input_tokens
                << ",\"output_tokens\":" << item.output_tokens << ",\"total_tokens\":" << (item.input_tokens + item.output_tokens) << "}}";
            out_code = 200;
            out_body = oss.str();
            return true;
        }

        if (method == "POST" && path == "/v1/responses") {
            std::vector<ChatMessage> msgs;
            std::string prev_id = top_json_str(body, "previous_response_id", "");
            if (!prev_id.empty()) {
                StoredResponseItem prev;
                if (!resp_store->get(prev_id, prev)) {
                    out_code = 404;
                    out_body = make_openai_error_json("previous_response_id not found", "not_found_error");
                    return true;
                }
                msgs = prev.history;
            }
            std::string instr = top_json_str(body, "instructions", "");
            if (!instr.empty()) append_or_prepend_system(msgs, instr);

            // Parse `input`: string OR array of message items
            size_t ins = 0, ine = 0;
            if (!find_top_level_json_val(body, "input", ins, ine) || ins >= ine) {
                out_code = 400;
                out_body = make_openai_error_json("Missing required field 'input'");
                return true;
            }
            if (body[ins] == '"') {
                size_t p = ins;
                std::string txt = parse_json_str_at(body, p);
                if (txt.empty()) {
                    out_code = 400;
                    out_body = make_openai_error_json("'input' must not be empty");
                    return true;
                }
                msgs.push_back({"user", txt, "", "", {}});
            } else if (body[ins] == '[') {
                size_t p = ins + 1;
                while (p < ine) {
                    while (p < ine && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
                    if (p >= ine || body[p] == ']') break;
                    size_t os = p;
                    skip_json_val(body, p);
                    std::string item = body.substr(os, std::min(p, ine) - os);
                    std::string role = top_json_str(item, "role", "user");
                    std::string content = top_json_str(item, "content", "");
                    if (!content.empty()) msgs.push_back({role, content, "", "", {}});
                }
            }
            if (msgs.empty()) {
                out_code = 400;
                out_body = make_openai_error_json("'input' produced no messages");
                return true;
            }

            std::vector<std::string> resp_tool_defs;
            parse_tools_array(body, resp_tool_defs);
            const ToolParamTypes resp_tool_param_types = extract_tool_param_types(resp_tool_defs);

            std::string req_model = top_json_str(body, "model", "Hy4.1-flash-INT4");
            SamplingParams rsp = default_sp;
            bool has_mot = false;
            int32_t mot_v = 0;
            (void)parse_top_json_pos_int_or_null(body, "max_output_tokens", has_mot, mot_v);
            rsp.max_new_tokens = std::clamp(has_mot ? mot_v : 2048, 1, Hy41Tp4Runner::kMaxOutputTokens);
            float t = top_json_float(body, "temperature", default_sp.greedy ? 0.0f : default_sp.temperature);
            rsp.temperature = std::clamp(std::isfinite(t) ? t : 0.0f, 0.0f, 4.0f);
            rsp.greedy = (rsp.temperature <= 1e-5f);
            bool resp_enable_think = false;
            int32_t resp_think_budget = 0;
            resolve_thinking_params(body, rsp.max_new_tokens, resp_enable_think, resp_think_budget);
            rsp.enable_thinking = resp_enable_think;
            rsp.max_thinking_tokens = resp_think_budget;
            rsp.suppress_tool_tags = resp_tool_defs.empty();
            rsp.cancel_check = make_cancel_probe();
            // Optional text.format JSON Schema (fail-closed HTTP 400 on missing/invalid schema!)
            {
                size_t ts = 0, te = 0;
                if (find_top_level_json_val(body, "text", ts, te) && ts < te && body[ts] == '{') {
                    std::string rf_hint, rf_err, rf_code;
                    if (!parse_response_format_fsm(body.substr(ts, te - ts), "format", true,
                                                   rsp.json_schema_fsm, rf_hint, rf_err, rf_code)) {
                        out_code = 400;
                        out_body = make_openai_error_json(rf_err, "invalid_request_error", rf_code);
                        return true;
                    }
                    if (!rf_hint.empty()) append_or_prepend_system(msgs, rf_hint);
                }
            }

            const int32_t req_unc = -1;
            auto sel = AdapterManager::parse_model_spec(req_model);
            TokenSampler::LoopGuardAction lg_act{};
            std::string formatted = TokenSampler::format_hy41_messages(
                msgs, resp_enable_think, resp_tool_defs, rsp.loop_guard ? &lg_act : nullptr);
            if (lg_act.stage != TokenSampler::LoopGuardAction::NONE) {
                rsp.greedy = false;
                rsp.temperature = std::max(rsp.temperature, 0.75f);
                rsp.top_p = std::max(rsp.top_p, 0.95f);
                rsp.top_k = 256;
                if (lg_act.enable_micro_think) {
                    resp_enable_think = true;
                    rsp.enable_thinking = true;
                    rsp.max_thinking_tokens = 320;
                }
                if (lg_act.force_suppress_tools) {
                    rsp.suppress_tool_tags = true;
                    resp_tool_defs.clear();
                }
            }
            std::string reply;
            double tps = 0.0;
            Hy41Tp4Runner::GenerateOutcome oc{};
            Status gst = tp4.generate_concurrent(formatted, rsp, adapters, sel, reply, &tps, use_graph, use_spec, req_unc, nullptr, &oc);
            if (!gst) {
                out_code = 400;
                out_body = make_openai_error_json(gst.message);
                return true;
            }
            std::string reasoning_str, content_str;
            std::vector<ToolCallItem> parsed_calls;
            bool resp_stopped = false;
            const bool has_calls = finalize_assistant_reply(
                reply, resp_enable_think, rsp.stop_sequences,
                !resp_tool_defs.empty(), true, &resp_tool_param_types,
                reasoning_str, content_str, parsed_calls, resp_stopped,
                oc.suppressed_tool_attempt);

            const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const std::string rid = "resp_ht_" + std::to_string(now_ts) + "_" +
                                    std::to_string(req_id_seq.fetch_add(1, std::memory_order_relaxed));
            const std::string rstatus = (oc.hit_length || oc.hit_loop) ? "incomplete" : "completed";

            msgs.push_back({"assistant", content_str, reasoning_str, "", parsed_calls});
            resp_store->put({rid, req_model, now_ts, content_str, reasoning_str, msgs, oc.prompt_tokens, oc.completion_tokens, rstatus});
            total_requests.fetch_add(1, std::memory_order_relaxed);
            total_prompt_tokens.fetch_add(static_cast<uint64_t>(std::max(0, oc.prompt_tokens)), std::memory_order_relaxed);
            total_completion_tokens.fetch_add(static_cast<uint64_t>(std::max(0, oc.completion_tokens)), std::memory_order_relaxed);

            std::ostringstream out_arr;
            out_arr << "[";
            bool first_out = true;
            if (!content_str.empty() || !has_calls) {
                out_arr << "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\""
                        << json_escape(content_str) << "\"}]}";
                first_out = false;
            }
            for (const auto& tc : parsed_calls) {
                if (!first_out) out_arr << ",";
                out_arr << "{\"type\":\"function_call\",\"id\":\"fc_" << json_escape(tc.id)
                        << "\",\"call_id\":\"" << json_escape(tc.id)
                        << "\",\"name\":\"" << json_escape(tc.name)
                        << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}";
                first_out = false;
            }
            out_arr << "]";

            if (top_json_bool(body, "stream", false)) {
                out_streamed = true;
                if (!content_str.empty()) {
                    (void)emit("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"" +
                               json_escape(content_str) + "\"}\n\n");
                }
                for (size_t ci = 0; ci < parsed_calls.size(); ++ci) {
                    const auto& tc = parsed_calls[ci];
                    (void)emit("event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":" +
                               std::to_string(ci + (content_str.empty() ? 0 : 1)) +
                               ",\"item\":{\"type\":\"function_call\",\"id\":\"fc_" + json_escape(tc.id) +
                               "\",\"call_id\":\"" + json_escape(tc.id) +
                               "\",\"name\":\"" + json_escape(tc.name) +
                               "\",\"arguments\":\"" + json_escape(tc.arguments_json) + "\"}}\n\n");
                }
                (void)emit("event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"" +
                           rid + "\",\"status\":\"" + rstatus + "\",\"output_text\":\"" + json_escape(content_str) +
                           "\",\"output\":" + out_arr.str() + "}}\n\n");
                return true;
            }

            std::ostringstream oss;
            oss << "{\"id\":\"" << rid << "\",\"object\":\"response\",\"created_at\":" << now_ts
                << ",\"status\":\"" << rstatus << "\",\"model\":\"" << json_escape(req_model)
                << "\",\"output_text\":\"" << json_escape(content_str)
                << "\",\"output\":" << out_arr.str() << ",\"usage\":{\"input_tokens\":" << oc.prompt_tokens
                << ",\"output_tokens\":" << oc.completion_tokens
                << ",\"output_tokens_details\":{\"reasoning_tokens\":" << oc.reasoning_tokens << "}"
                << ",\"total_tokens\":" << (oc.prompt_tokens + oc.completion_tokens) << "}}";
            out_code = 200;
            out_body = oss.str();
            return true;
        }

        return false;
    };
}

} // namespace huateng
