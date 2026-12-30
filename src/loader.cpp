#include "huateng/loader.hpp"

#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace huateng {

namespace {

DType parse_st_dtype(const std::string& s) {
    if (s == "BF16")    return DType::BF16;
    if (s == "F16")     return DType::FP16;
    if (s == "F32")     return DType::FP32;
    if (s == "F8_E4M3") return DType::FP8_E4M3_B128;
    if (s == "I32" || s == "U32") return DType::INT4_G128;
    if (s == "I8" || s == "U8")   return DType::INT8_G128;
    return DType::BF16;
}

// Minimal fast JSON parser specialized for safetensors header & weight_map index
void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

std::string parse_json_string(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return {};
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
        }
        out.push_back(s[i++]);
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

int64_t parse_json_int(const std::string& s, size_t& i) {
    skip_ws(s, i);
    bool neg = false;
    if (i < s.size() && s[i] == '-') { neg = true; ++i; }
    int64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i++] - '0');
    }
    return neg ? -v : v;
}

void skip_json_value(const std::string& s, size_t& i);

void skip_json_object(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '{') return;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return; }
        parse_json_string(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ':') ++i;
        skip_json_value(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
}

void skip_json_array(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return; }
        skip_json_value(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
}

void skip_json_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { parse_json_string(s, i); }
    else if (s[i] == '{') { skip_json_object(s, i); }
    else if (s[i] == '[') { skip_json_array(s, i); }
    else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
    }
}

inline uint16_t bf16_to_fp16_scalar(uint16_t bf16) {
    uint32_t f32_bits = static_cast<uint32_t>(bf16) << 16;
    uint32_t sign = (f32_bits >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((f32_bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = (f32_bits >> 13) & 0x3FFU;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

} // namespace

WeightLoader::~WeightLoader() {
    for (auto& f : files_) {
        if (f.base && f.base != MAP_FAILED) munmap(f.base, f.size);
        if (f.fd >= 0) close(f.fd);
    }
    files_.clear();
}

size_t WeightLoader::release_unused_shards(const std::vector<int32_t>& keep_shard_indices) {
    std::vector<uint8_t> keep(files_.size(), 0);
    for (int32_t idx : keep_shard_indices) {
        if (idx >= 0 && static_cast<size_t>(idx) < keep.size()) keep[static_cast<size_t>(idx)] = 1;
    }
    size_t released = 0;
    for (size_t i = 0; i < files_.size(); ++i) {
        if (keep[i]) continue;
        auto& f = files_[i];
        if (f.base && f.base != MAP_FAILED) {
            (void)madvise(f.base, f.size, MADV_DONTNEED);
            munmap(f.base, f.size);
            f.base = nullptr;
        }
        if (f.fd >= 0) {
            (void)posix_fadvise(f.fd, 0, 0, POSIX_FADV_DONTNEED);
            close(f.fd);
            f.fd = -1;
        }
        released += f.size;
        f.size = 0;
    }
    for (auto it = tensors_.begin(); it != tensors_.end(); ) {
        const int32_t si = it->second.shard_idx;
        if (si >= 0 && static_cast<size_t>(si) < keep.size() && !keep[static_cast<size_t>(si)]) {
            it = tensors_.erase(it);
        } else {
            ++it;
        }
    }
    if (released <= total_bytes_) total_bytes_ -= released;
    else total_bytes_ = 0;
    return released;
}

Status WeightLoader::open_safetensors_file(const std::string& file_path) {
    return map_and_parse_safetensors(file_path);
}

Status WeightLoader::open_safetensors_dir(const std::string& model_dir) {
    std::string idx_path = model_dir + "/model.safetensors.index.json";
    std::ifstream ifs(idx_path);
    if (!ifs.is_open()) {
        return Status::Error("Cannot open " + idx_path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    // Extract unique shard filenames from "weight_map"
    size_t pos = text.find("\"weight_map\"");
    if (pos == std::string::npos) {
        return Status::Error("No weight_map found in index json");
    }
    pos = text.find('{', pos);
    if (pos == std::string::npos) return Status::Error("Malformed weight_map");

    std::set<std::string> shards;
    size_t i = pos + 1;
    while (i < text.size()) {
        skip_ws(text, i);
        if (i < text.size() && text[i] == '}') break;
        parse_json_string(text, i); // key
        skip_ws(text, i);
        if (i < text.size() && text[i] == ':') ++i;
        std::string shard = parse_json_string(text, i);
        if (!shard.empty()) shards.insert(shard);
        skip_ws(text, i);
        if (i < text.size() && text[i] == ',') ++i;
    }

    for (const auto& s : shards) {
        Status st = map_and_parse_safetensors(model_dir + "/" + s);
        if (!st) return st;
    }
    return Status::OK();
}

Status WeightLoader::map_and_parse_safetensors(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return Status::Error("open() failed: " + path);

    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        close(fd);
        return Status::Error("Invalid safetensors size: " + path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return Status::Error("mmap() failed: " + path);
    }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, 8);
    if (8 + hdr_len > fsize) {
        munmap(base, fsize);
        close(fd);
        return Status::Error("Corrupt safetensors header: " + path);
    }

    int32_t shard_idx = static_cast<int32_t>(files_.size());
    files_.push_back({fd, base, fsize});
    total_bytes_ += fsize;

    const uint8_t* payload_base = static_cast<const uint8_t*>(base) + 8 + hdr_len;
    std::string hdr(reinterpret_cast<const char*>(base) + 8, static_cast<size_t>(hdr_len));

    size_t i = 0;
    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == '{') ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] == '}') break;
        std::string tname = parse_json_string(hdr, i);
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ':') ++i;

        if (tname == "__metadata__") {
            skip_json_value(hdr, i);
        } else {
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == '{') ++i;
            MappedTensor mt;
            mt.name = tname;
            mt.shard_idx = shard_idx;
            uint64_t off0 = 0, off1 = 0;
            while (i < hdr.size()) {
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                std::string field = parse_json_string(hdr, i);
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ':') ++i;
                if (field == "dtype") {
                    mt.dtype = parse_st_dtype(parse_json_string(hdr, i));
                } else if (field == "shape") {
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == '[') ++i;
                    while (i < hdr.size()) {
                        skip_ws(hdr, i);
                        if (hdr[i] == ']') { ++i; break; }
                        mt.shape.push_back(parse_json_int(hdr, i));
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (field == "data_offsets") {
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == '[') ++i;
                    off0 = static_cast<uint64_t>(parse_json_int(hdr, i));
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ',') ++i;
                    off1 = static_cast<uint64_t>(parse_json_int(hdr, i));
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    skip_json_value(hdr, i);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            mt.host_ptr = payload_base + off0;
            mt.nbytes = static_cast<size_t>(off1 - off0);
            tensors_[mt.name] = std::move(mt);
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return Status::OK();
}

Status WeightLoader::open_htw(const std::string& htw_path) {
    int fd = open(htw_path.c_str(), O_RDONLY);
    if (fd < 0) return Status::Error("open() failed: " + htw_path);
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(HtwHeader))) {
        close(fd);
        return Status::Error("Invalid .htw file: " + htw_path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return Status::Error("mmap() failed: " + htw_path);
    }
    const auto* hdr = static_cast<const HtwHeader*>(base);
    if (hdr->magic != HTW_MAGIC) {
        munmap(base, fsize);
        close(fd);
        return Status::Error("Bad HTW magic in " + htw_path);
    }

    int32_t shard_idx = static_cast<int32_t>(files_.size());
    files_.push_back({fd, base, fsize});
    total_bytes_ += fsize;

    const auto* entries = reinterpret_cast<const HtwTensorEntry*>(
        static_cast<const uint8_t*>(base) + sizeof(HtwHeader));
    for (uint32_t idx = 0; idx < hdr->num_tensors; ++idx) {
        const auto& e = entries[idx];
        MappedTensor mt;
        mt.name = e.name;
        mt.host_ptr = static_cast<const uint8_t*>(base) + e.data_offset;
        mt.nbytes = e.data_bytes;
        mt.dtype = static_cast<DType>(e.dtype);
        mt.shard_idx = shard_idx;
        for (int d = 0; d < e.ndim; ++d) mt.shape.push_back(e.shape[d]);
        tensors_[mt.name] = std::move(mt);
    }
    return Status::OK();
}

const MappedTensor* WeightLoader::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

void WeightLoader::repack_int4_g128_lane_strided(
    const uint32_t* src, uint32_t* dst, int64_t num_rows, int32_t K) {
    const int32_t groups = K / 128;
    const int32_t words_per_row = K / 8;
    uint8_t nib[128];

    for (int64_t r = 0; r < num_rows; ++r) {
        const uint32_t* srow = src + r * words_per_row;
        uint32_t* drow = dst + r * words_per_row;
        for (int32_t g = 0; g < groups; ++g) {
            const uint32_t* sg = srow + g * 16;
            uint32_t* dg = drow + g * 16;
            for (int w = 0; w < 16; ++w) {
                uint32_t v = sg[w];
                for (int b = 0; b < 8; ++b) {
                    nib[w * 8 + b] = static_cast<uint8_t>((v >> (b * 4)) & 0xFu);
                }
            }
            for (int j = 0; j < 16; ++j) {
                uint32_t out = 0;
                for (int n = 0; n < 8; ++n) {
                    out |= static_cast<uint32_t>(nib[n * 16 + j]) << (n * 4);
                }
                dg[j] = out;
            }
        }
    }
}

void WeightLoader::convert_bf16_to_fp16(const uint16_t* src_bf16, uint16_t* dst_fp16, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        dst_fp16[i] = bf16_to_fp16_scalar(src_bf16[i]);
    }
}

} // namespace huateng
