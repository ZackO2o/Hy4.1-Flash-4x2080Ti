#pragma once

#include <cmath>
#include <cstdint>

namespace huateng {
namespace cuda_ops {

// High-precision FP64 RoPE phase evaluation for 1M-context stability (< 1e-7 deg phase drift at pos = 1,000,000).
// Uses IEEE-754 FP64 inverse-frequency and exact binary-fractional sincospi range reduction to avoid FP32
// catastrophic cancellation on high-frequency pairs while keeping register pressure minimal on SM75.
__device__ __forceinline__ void ht_rope_sincos_f64(
    int32_t pos, int32_t pair, int32_t rope_dim, float rope_theta,
    float& out_sin, float& out_cos) {
    constexpr double kInvPi = 0.318309886183790671537767526745028724;
    const double inv_freq = exp(-log(static_cast<double>(rope_theta)) *
                                (static_cast<double>(pair * 2) / static_cast<double>(rope_dim)));
    const double half_turns = static_cast<double>(pos) * inv_freq * kInvPi;
    double sd = 0.0, cd = 1.0;
    sincospi(half_turns, &sd, &cd);
    out_sin = static_cast<float>(sd);
    out_cos = static_cast<float>(cd);
}

} // namespace cuda_ops
} // namespace huateng
