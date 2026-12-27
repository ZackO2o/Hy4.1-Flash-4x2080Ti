#include "huateng/config.hpp"

#include <fstream>
#include <sstream>

namespace huateng {

Hy41Config Hy41Config::DefaultOfficial() {
    Hy41Config c;
    // Exact 42-layer schedule from ModelScope Tencent-Hunyuan/Hy4.1-flash config.json
    // 12 DSA MLA layers: {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
    // 30 SWA-512 layers: all others
    static constexpr int kSwaPattern[42] = {
        0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
        1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
        1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0
    };
    c.layer_attn_types.resize(42);
    for (int i = 0; i < 42; ++i) {
        c.layer_attn_types[i] = (kSwaPattern[i] == 0)
            ? LayerAttnType::DSA_MLA
            : LayerAttnType::SLIDING_SWA;
    }

    // Exact per-layer (0-indexed: 1, 11, 21, 31), per-ngram-order, per-head prime vocab sizes
    c.engram_vocab_primes[1] = {{
        {10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147},
        {10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259}
    }};
    c.engram_vocab_primes[11] = {{
        {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453},
        {10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571}
    }};
    c.engram_vocab_primes[21] = {{
        {10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747},
        {10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903}
    }};
    c.engram_vocab_primes[31] = {{
        {10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057},
        {10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201}
    }};

    return c;
}

Status Hy41Config::LoadFromJsonFile(const std::string& path, Hy41Config& out) {
    out = DefaultOfficial();
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return Status::Error("Failed to open config.json: " + path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    // Detect official compressed-tensors INT4 checkpoint automatically
    if (text.find("\"quant_method\": \"compressed-tensors\"") != std::string::npos ||
        text.find("\"moe_int4\"") != std::string::npos) {
        out.is_int4_checkpoint = true;
        out.expert_dtype = DType::INT4_G128;
    } else {
        out.is_int4_checkpoint = false;
        out.expert_dtype = DType::BF16;
    }
    return Status::OK();
}

bool Hy41Config::is_engram_layer(int32_t layer_id) const {
    for (int32_t id : engram_layer_ids) {
        if (id == layer_id) return true;
    }
    return false;
}

} // namespace huateng
