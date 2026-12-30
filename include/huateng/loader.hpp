#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "huateng/types.hpp"

namespace huateng {

// Zero-copy mmap descriptor for a tensor inside either a .safetensors shard or .htw pack
struct MappedTensor {
    std::string name;
    const void* host_ptr = nullptr;
    size_t      nbytes = 0;
    DType       dtype = DType::BF16;
    std::vector<int64_t> shape;
    int32_t     shard_idx = -1;
};

// Clean-room zero-dependency safetensors & .htw memory-mapped weight loader
class WeightLoader {
public:
    WeightLoader() = default;
    ~WeightLoader();

    WeightLoader(const WeightLoader&) = delete;
    WeightLoader& operator=(const WeightLoader&) = delete;

    // Opens a ModelScope/HF directory containing model.safetensors.index.json and shards
    Status open_safetensors_dir(const std::string& model_dir);

    // Opens a single .safetensors file (useful for single-shard verification)
    Status open_safetensors_file(const std::string& file_path);

    // Opens a HuaTeng 4KB-aligned .htw packed binary
    Status open_htw(const std::string& htw_path);

    const MappedTensor* find(const std::string& name) const;
    size_t num_tensors() const { return tensors_.size(); }
    size_t total_mapped_bytes() const { return total_bytes_; }

    // Unmaps and drops Linux Page Cache (MADV_DONTNEED + POSIX_FADV_DONTNEED) for all shards
    // not listed in `keep_shard_indices` (e.g. frees ~82.6 GiB of GPU-uploaded weight cache on 192 GB hosts!).
    size_t release_unused_shards(const std::vector<int32_t>& keep_shard_indices);

    // Copies and converts an INT4_G128 tensor [N, K/8] uint32 from contiguous safetensors
    // packing into HuaTeng lane-strided layout on the fly (zero external dependency!)
    static void repack_int4_g128_lane_strided(
        const uint32_t* src, uint32_t* dst, int64_t num_rows, int32_t K);

    // Converts BF16 scales [N, K/128] -> FP16 scales [N, K/128] for SM75 & AVX-512
    static void convert_bf16_to_fp16(const uint16_t* src_bf16, uint16_t* dst_fp16, size_t count);

private:
    Status map_and_parse_safetensors(const std::string& path);

    struct MappedFile {
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };

    std::vector<MappedFile> files_;
    std::unordered_map<std::string, MappedTensor> tensors_;
    size_t total_bytes_ = 0;
};

} // namespace huateng
