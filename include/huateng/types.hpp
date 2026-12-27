#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace huateng {

enum class DType : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    FP8_E4M3_B128 = 3,   // 128x128 block-scaled FP8 (Hy4.1-flash-INT4 linear_fp8 / dfly)
    INT8_G128 = 4,       // Group-128 symmetric INT8 + FP16 scale
    INT4_G128 = 5,       // Group-128 symmetric INT4 packed uint32 (8x 4-bit) + FP16/BF16 scale (Hy4.1-flash-INT4 moe_int4)
    MXFP4_B32 = 6,       // Block-32 E2M1 + E8M0 scale (DeepSeek-V4.1-Flash future extension)
};

enum class DeviceTier : uint8_t {
    VRAM = 0,            // L0: GPU GDDR6/GDDR7
    RAM_NUMA = 1,        // L1: Host NUMA-bound DDR4/DDR5
    NVME_DIRECT = 2,     // L2: Direct-I/O 4KB-aligned NVMe file
};

enum class ParallelMode : uint8_t {
    CED_PP2_EP2 = 0,     // Socket 0: L0..20 (GPU0,1 + CPU0), Socket 1: L21..41 (GPU2,3 + CPU1)
    GLOBAL_EP4 = 1,      // All 4 GPUs hold 128/512 experts per layer, Intra-socket TP=2 non-expert
};

inline constexpr size_t dtype_element_bits(DType dt) {
    switch (dt) {
        case DType::FP32:          return 32;
        case DType::FP16:          return 16;
        case DType::BF16:          return 16;
        case DType::FP8_E4M3_B128: return 8;
        case DType::INT8_G128:     return 8;
        case DType::INT4_G128:     return 4;
        case DType::MXFP4_B32:     return 4;
    }
    return 0;
}

// Lightweight non-owning tensor descriptor used across CUDA & CPU kernels
struct TensorView {
    void* data = nullptr;
    void* scales = nullptr;       // Block/group scales for INT4_G128 / FP8_E4M3_B128 / MXFP4_B32
    DType dtype = DType::FP16;
    DeviceTier tier = DeviceTier::VRAM;
    int32_t device_id = 0;        // GPU id or NUMA node id
    int32_t ndim = 0;
    int64_t shape[4] = {0, 0, 0, 0};
    int32_t group_size = 128;

    int64_t numel() const {
        if (ndim <= 0) return 0;
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }

    size_t weight_bytes() const {
        return (static_cast<size_t>(numel()) * dtype_element_bits(dtype)) / 8;
    }
};

struct Status {
    bool ok = true;
    std::string message;

    static Status OK() { return {true, {}}; }
    static Status Error(std::string msg) { return {false, std::move(msg)}; }
    explicit operator bool() const { return ok; }
};

// Packed binary file format header (.htw = HuaTeng Weight Pack)
struct alignas(64) HtwHeader {
    uint64_t magic;              // 0x474E455441554801ULL ("HUATENG\x01")
    uint32_t version;            // 1
    uint32_t model_arch;         // 1 = Hy4.1-flash, 2 = DeepSeek-V4.1-Flash
    uint32_t weight_dtype;       // Primary expert DType
    uint32_t num_tensors;
    uint64_t data_offset;        // 4096-byte aligned start of tensor payloads
    uint64_t total_bytes;
    uint8_t  reserved[24];
};

struct alignas(64) HtwTensorEntry {
    char     name[128];
    uint64_t data_offset;        // 4096-byte aligned offset from file start
    uint64_t data_bytes;
    uint64_t scale_offset;       // 0 if unquantized
    uint64_t scale_bytes;
    int64_t  shape[4];
    int32_t  ndim;
    uint8_t  dtype;
    uint8_t  tier_hint;          // 0=VRAM, 1=RAM, 2=NVMe
    int16_t  layer_id;           // -1 for global tensors
    int16_t  expert_id;          // -1 for non-expert tensors
    uint16_t group_size;
    uint8_t  pad[12];
};

static constexpr uint64_t HTW_MAGIC = 0x474E455441554801ULL;

} // namespace huateng
