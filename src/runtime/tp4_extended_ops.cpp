#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/openai_protocol.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

namespace huateng {

namespace {

int64_t now_epoch_secs() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// Compute exact log-softmax log P(target_id) and optional Top-5 (id, logprob) in FP64.
void compute_exact_logprob_fp64(const std::vector<float>& logits,
                                int32_t target_id,
                                float& out_lp,
                                std::vector<std::pair<int32_t, float>>* out_top5) {
    const size_t V = logits.size();
    double max_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < V; ++i) {
        double v = static_cast<double>(logits[i]);
        if (std::isfinite(v) && v > max_v) max_v = v;
    }
    if (!std::isfinite(max_v)) {
        out_lp = -100.0f;
        return;
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < V; ++i) {
        double v = static_cast<double>(logits[i]);
        if (std::isfinite(v)) sum_exp += std::exp(v - max_v);
    }
    const double lse = max_v + std::log(std::max(sum_exp, 1e-300));
    if (target_id >= 0 && static_cast<size_t>(target_id) < V && std::isfinite(logits[static_cast<size_t>(target_id)])) {
        out_lp = static_cast<float>(static_cast<double>(logits[static_cast<size_t>(target_id)]) - lse);
    } else {
        out_lp = -100.0f;
    }
    if (out_top5) {
        out_top5->clear();
        std::array<std::pair<float, int32_t>, 5> top;
        for (auto& t : top) t = {-std::numeric_limits<float>::infinity(), -1};
        for (size_t i = 0; i < V; ++i) {
            float v = logits[i];
            if (!std::isfinite(v) || v <= top[4].first) continue;
            top[4] = {v, static_cast<int32_t>(i)};
            for (int k = 4; k > 0 && top[k].first > top[k - 1].first; --k) {
                std::swap(top[k], top[k - 1]);
            }
        }
        for (const auto& t : top) {
            if (t.second >= 0) {
                out_top5->push_back({t.second, static_cast<float>(static_cast<double>(t.first) - lse)});
            }
        }
    }
}

} // namespace

// =============================================================================
// Named TTL Prefix Pinning (POST /v1/cache/pin | unpin | GET /v1/cache/pins)
// =============================================================================
Status Hy41Tp4Runner::pin_prefix_text(const std::string& label,
                                      const std::string& prompt,
                                      int64_t ttl_secs,
                                      const std::string& tenant_scope,
                                      int32_t uncensor_override,
                                      int32_t& out_tokens) {
    if (!loaded_) return Status::Error("Model not loaded");
    if (label.empty() || prompt.empty()) return Status::Error("pin requires non-empty label and prompt");
    auto ids = tokenizer_.encode(prompt, false);
    if (ids.size() < 64) return Status::Error("Pinned prefix must be at least 64 tokens");
    const int32_t vram_max = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
    if (static_cast<int32_t>(ids.size()) > vram_max) {
        return Status::Error("Pinned prefix exceeds Tier-1 VRAM pin limit (" + std::to_string(vram_max) + " tokens)");
    }

    // Acquire exclusive GPU access safely
    {
        std::unique_lock<std::mutex> lk(req_mu_);
        req_cv_.wait(lk, [&]() { return !engine_busy_; });
        engine_busy_ = true;
        active_slots_telemetry_.store(1);
    }
    struct ExclGuard {
        Hy41Tp4Runner* self;
        ~ExclGuard() {
            bool drain = false;
            {
                std::unique_lock<std::mutex> lk(self->req_mu_);
                if (!self->pending_reqs_.empty()) drain = true;
                else {
                    self->engine_busy_ = false;
                    self->active_slots_telemetry_.store(0);
                    self->req_cv_.notify_all();
                }
            }
            if (drain) self->run_continuous_scheduler();
        }
    } guard{this};

    const bool eff_unc = resolve_uncensor(uncensor_override);
    set_uncensor_runtime_flag(eff_unc);
    std::string adp_key;
    if (!tenant_scope.empty()) {
        char tbuf[24];
        std::snprintf(tbuf, sizeof(tbuf), "T:%016llx;",
                      static_cast<unsigned long long>(compute_tenant_isolation_tag(tenant_scope)));
        adp_key += tbuf;
    }
    adp_key += eff_unc ? "U:1;" : "U:0;";

    use_uva_kv_ = false;
    invalidate_mm_prefix_cache();
    invalidate_l1_uva_cache();
    for (int r = 0; r < num_ranks_; ++r) kv_caches_[r]->reset_sequence();
    int32_t next_tok = prefill_tokens_batched(ids, 0, true, nullptr);
    save_tier3_prefix(ids, adp_key, next_tok);

    const int64_t expire_at = now_epoch_secs() + std::clamp<int64_t>(ttl_secs > 0 ? ttl_secs : 3600, 10, 86400);
    for (auto& e : tier3_cache_) {
        if (e.adapter_key == adp_key && e.tokens == ids && !e.tainted) {
            e.pin_label = label;
            e.pin_expire_unix = expire_at;
            e.salience_class = 2; // Protect pinned contract as anchor class
            break;
        }
    }
    out_tokens = static_cast<int32_t>(ids.size());
    return Status::OK();
}

bool Hy41Tp4Runner::unpin_prefix_label(const std::string& label) {
    std::unique_lock<std::mutex> lk(req_mu_);
    req_cv_.wait(lk, [&]() { return !engine_busy_; });
    bool found = false;
    for (auto& e : tier3_cache_) {
        if (e.pin_label == label) {
            e.pin_label.clear();
            e.pin_expire_unix = 0;
            found = true;
        }
    }
    return found;
}

std::string Hy41Tp4Runner::list_pinned_prefixes_json() {
    std::unique_lock<std::mutex> lk(req_mu_);
    req_cv_.wait(lk, [&]() { return !engine_busy_; });
    const int64_t now_s = now_epoch_secs();
    std::ostringstream oss;
    oss << "{\"pins\":[";
    bool first = true;
    for (auto& e : tier3_cache_) {
        if (e.pin_expire_unix > 0 && e.pin_expire_unix <= now_s) {
            e.pin_label.clear();
            e.pin_expire_unix = 0;
        }
        if (e.pin_expire_unix > now_s && !e.pin_label.empty()) {
            if (!first) oss << ",";
            first = false;
            oss << "{\"label\":\"" << protocol::json_escape(e.pin_label)
                << "\",\"tokens\":" << e.num_tokens
                << ",\"ttl_remaining_secs\":" << (e.pin_expire_unix - now_s)
                << ",\"salience_class\":" << static_cast<int>(e.salience_class) << "}";
        }
    }
    oss << "],\"tier3_total\":" << tier3_cache_.size() << "}";
    return oss.str();
}

// =============================================================================
// Exact 120,832-Vocab FP64 Logprobs / NLL & 0-ULP Confidence Audit
// =============================================================================
Status Hy41Tp4Runner::eval_prompt_logprobs(const std::string& prompt,
                                           int32_t uncensor_override,
                                           const AdapterManager& adapters,
                                           const AdapterSelection& sel,
                                           std::vector<int32_t>& out_ids,
                                           std::vector<float>& out_logprobs,
                                           std::vector<std::vector<std::pair<int32_t, float>>>* out_top_lp,
                                           double* out_nll_fp64,
                                           int32_t eval_start_idx) {
    if (!loaded_) return Status::Error("Model not loaded");
    out_ids = tokenizer_.encode(prompt, false);
    if (out_ids.size() < 2) return Status::Error("Prompt must contain at least 2 tokens for logprobs evaluation");
    const int32_t vram_max = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
    if (static_cast<int32_t>(out_ids.size()) > vram_max - 4) {
        return Status::Error("Prompt exceeds exact logprobs evaluation window (" + std::to_string(vram_max) + " tokens)");
    }

    {
        std::unique_lock<std::mutex> lk(req_mu_);
        req_cv_.wait(lk, [&]() { return !engine_busy_; });
        engine_busy_ = true;
        active_slots_telemetry_.store(1);
    }
    struct ExclGuard {
        Hy41Tp4Runner* self;
        ~ExclGuard() {
            bool drain = false;
            {
                std::unique_lock<std::mutex> lk(self->req_mu_);
                if (!self->pending_reqs_.empty()) drain = true;
                else {
                    self->engine_busy_ = false;
                    self->active_slots_telemetry_.store(0);
                    self->req_cv_.notify_all();
                }
            }
            if (drain) self->run_continuous_scheduler();
        }
    } guard{this};

    const bool eff_unc = resolve_uncensor(uncensor_override);
    set_uncensor_runtime_flag(eff_unc);
    use_uva_kv_ = false;
    hot_vram_active_ = false;
    hot_kv_i8_active_ = false;
    invalidate_mm_prefix_cache();
    invalidate_l1_uva_cache();
    if (h_step_) { h_step_->rope_delta = 0; h_step_->hot_kv_i8 = 0; }
    for (int r = 0; r < num_ranks_; ++r) kv_caches_[r]->reset_sequence();

    const int32_t N = static_cast<int32_t>(out_ids.size());
    const int32_t start_eval = std::clamp<int32_t>(eval_start_idx, 1, N - 1);
    out_logprobs.assign(static_cast<size_t>(N), 0.0f);
    if (out_top_lp) out_top_lp->assign(static_cast<size_t>(N), {});

    std::vector<float> logits(static_cast<size_t>(cfg_.vocab_size));
    int32_t pos = 0;

    // Fast batched prefill only for long prefixes (>256 tok); for <=256 tok use zero-atomic M=1 sequential
    // steps so /v1/nll & echo logprobs are 100% bit-exact (0.00000000 repeat diff)!
    if (start_eval > 256 && sel.empty()) {
        std::vector<int32_t> prefix(out_ids.begin(), out_ids.begin() + (start_eval - 1));
        (void)prefill_tokens_batched(prefix, 0, true, nullptr, 0, false, 0, false);
        pos = start_eval - 1;
    } else {
        for (int32_t i = 0; i < start_eval - 1; ++i) {
            (void)run_single_token(out_ids[static_cast<size_t>(i)], pos++, true, false, false, adapters, sel, nullptr);
        }
    }

    double sum_lp = 0.0;
    int32_t cnt = 0;
    for (int32_t i = start_eval - 1; i + 1 < N; ++i) {
        touch_progress();
        (void)run_single_token(out_ids[static_cast<size_t>(i)], pos++, false, false, false, adapters, sel, &logits);
        float lp = 0.0f;
        std::vector<std::pair<int32_t, float>>* top_ptr = out_top_lp ? &((*out_top_lp)[static_cast<size_t>(i + 1)]) : nullptr;
        compute_exact_logprob_fp64(logits, out_ids[static_cast<size_t>(i + 1)], lp, top_ptr);
        out_logprobs[static_cast<size_t>(i + 1)] = lp;
        sum_lp += static_cast<double>(lp);
        ++cnt;
    }

    cached_prefix_tokens_.clear();
    cached_kv_end_pos_ = 0;
    if (out_nll_fp64) {
        *out_nll_fp64 = (cnt > 0) ? (-sum_lp / static_cast<double>(cnt)) : 0.0;
    }
    return Status::OK();
}

Status Hy41Tp4Runner::eval_continuation_nll(const std::string& prompt,
                                            const std::string& continuation,
                                            int32_t uncensor_override,
                                            const AdapterManager& adapters,
                                            const AdapterSelection& sel,
                                            double& out_nll,
                                            double& out_sum_lp,
                                            int32_t& out_cont_tokens) {
    auto p_ids = tokenizer_.encode(prompt, false);
    auto full_ids = tokenizer_.encode(prompt + continuation, false);
    if (p_ids.empty() || full_ids.size() <= p_ids.size()) {
        return Status::Error("Invalid prompt/continuation for NLL audit");
    }
    int32_t eval_start = static_cast<int32_t>(p_ids.size());
    std::vector<int32_t> ids;
    std::vector<float> lps;
    double nll = 0.0;
    Status st = eval_prompt_logprobs(prompt + continuation, uncensor_override, adapters, sel,
                                     ids, lps, nullptr, &nll, eval_start);
    if (!st) return st;
    out_cont_tokens = std::max<int32_t>(0, static_cast<int32_t>(ids.size()) - eval_start);
    out_sum_lp = 0.0;
    for (int32_t i = eval_start; i < static_cast<int32_t>(lps.size()); ++i) {
        out_sum_lp += static_cast<double>(lps[static_cast<size_t>(i)]);
    }
    out_nll = (out_cont_tokens > 0) ? (-out_sum_lp / static_cast<double>(out_cont_tokens)) : 0.0;
    return Status::OK();
}

Status Hy41Tp4Runner::audit_generation_confidence(const std::string& prompt,
                                                  const std::string& reply,
                                                  int32_t uncensor_override,
                                                  const AdapterManager& adapters,
                                                  const AdapterSelection& sel,
                                                  ConfidenceAuditResult& out_res) {
    out_res = ConfidenceAuditResult{};
    if (reply.empty()) return Status::OK();
    auto p_ids = tokenizer_.encode(prompt, false);
    std::vector<int32_t> ids;
    std::vector<float> lps;
    double nll = 0.0;
    const int32_t start_i = std::max<int32_t>(1, static_cast<int32_t>(p_ids.size()));
    Status st = eval_prompt_logprobs(prompt + reply, uncensor_override, adapters, sel,
                                     ids, lps, nullptr, &nll, start_i);
    if (!st) return st;

    const int32_t N = static_cast<int32_t>(ids.size());
    double prob_sum = 0.0;
    double min_lp = 0.0;
    int32_t audited = 0;

    // Identify contiguous low-confidence spans (token prob < 0.25 -> lp < -1.386)
    int32_t span_s = -1;
    double span_p_sum = 0.0;
    for (int32_t i = start_i; i < N; ++i) {
        const double lp = static_cast<double>(lps[static_cast<size_t>(i)]);
        const double p = std::exp(std::max(lp, -50.0));
        prob_sum += p;
        if (audited == 0 || lp < min_lp) min_lp = lp;
        ++audited;

        if (p < 0.25) {
            if (span_s < 0) { span_s = i; span_p_sum = 0.0; }
            span_p_sum += p;
        } else if (span_s >= 0) {
            const int32_t slen = i - span_s;
            if (slen >= 1 && out_res.low_spans.size() < 16) {
                std::vector<int32_t> sub(ids.begin() + span_s, ids.begin() + i);
                out_res.low_spans.push_back({span_s - start_i, i - start_i, span_p_sum / slen, tokenizer_.decode(sub)});
            }
            span_s = -1;
        }
    }
    if (span_s >= 0 && out_res.low_spans.size() < 16) {
        const int32_t slen = N - span_s;
        std::vector<int32_t> sub(ids.begin() + span_s, ids.end());
        out_res.low_spans.push_back({span_s - start_i, N - start_i, span_p_sum / slen, tokenizer_.decode(sub)});
    }
    out_res.audited_tokens = audited;
    out_res.mean_prob = (audited > 0) ? (prob_sum / static_cast<double>(audited)) : 1.0;
    out_res.min_logprob = min_lp;
    return Status::OK();
}

// =============================================================================
// Swarm-Native CoW Fanout (POST /v1/state/fanout)
//   Prefill shared_prefix ONCE into Tier-3 / Slot-0 KV, then execute N heterogeneous
//   branches with 100% shared KV prefix reuse (eliminating (N-1)x redundant prefill!).
// =============================================================================
Status Hy41Tp4Runner::execute_swarm_fanout(const std::string& shared_prefix,
                                           const std::vector<FanoutBranch>& branches,
                                           const AdapterManager& adapters,
                                           std::vector<FanoutBranchResult>& out_results,
                                           int32_t* out_shared_tokens) {
    if (!loaded_) return Status::Error("Model not loaded");
    if (branches.empty()) return Status::Error("fanout requires at least 1 branch");
    if (branches.size() > 16) return Status::Error("fanout supports up to 16 branches per call");

    auto shared_ids = tokenizer_.encode(shared_prefix, false);
    if (out_shared_tokens) *out_shared_tokens = static_cast<int32_t>(shared_ids.size());

    // Pin shared_prefix once into Tier-3 (if >= 64 tokens) so EVERY branch hits warm KV!
    if (shared_ids.size() >= 64) {
        int32_t pinned_n = 0;
        const std::string& tscope = branches[0].sp.tenant_scope;
        const int32_t base_unc = branches[0].uncensor_override;
        (void)pin_prefix_text("__fanout_shared__", shared_prefix, 120, tscope, base_unc, pinned_n);
    }

    out_results.resize(branches.size());
    for (size_t i = 0; i < branches.size(); ++i) {
        const auto& br = branches[i];
        std::string full_prompt = shared_prefix + br.suffix_prompt;
        std::string rep;
        double tps = 0.0;
        GenerateOutcome oc{};
        // Run each branch through the solo engine (which attaches the pinned Tier-3 shared prefix in ~10 ms!)
        {
            std::unique_lock<std::mutex> lk(req_mu_);
            req_cv_.wait(lk, [&]() { return !engine_busy_; });
            engine_busy_ = true;
            active_slots_telemetry_.store(1);
        }
        Status st = generate(full_prompt, br.sp, adapters, br.sel, rep, &tps, true, false, true,
                             br.uncensor_override, nullptr, &oc);
        {
            std::unique_lock<std::mutex> lk(req_mu_);
            engine_busy_ = false;
            active_slots_telemetry_.store(0);
            req_cv_.notify_all();
        }
        out_results[i] = {st, std::move(rep), tps, oc};
    }

    if (shared_ids.size() >= 64) {
        (void)unpin_prefix_label("__fanout_shared__");
    }
    bool drain = false;
    {
        std::unique_lock<std::mutex> lk(req_mu_);
        if (!engine_busy_ && !pending_reqs_.empty()) {
            engine_busy_ = true;
            drain = true;
        }
    }
    if (drain) run_continuous_scheduler();
    return Status::OK();
}

} // namespace huateng
