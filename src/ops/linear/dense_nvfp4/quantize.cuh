// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once
// NVFP4 encoders: BF16 activations into the shared activation planes (nvfp4_activation.h), and
// FP8 row-scaled weights into the panel layout (weight.h). The kernels have internal linkage so
// that several translation units of one relocatable-device-code library can include this header.
#include "ops/linear/dense_nvfp4/weight.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::detail::dense_nvfp4::encode {

// Value of a non-negative finite E4M3 code (0..126).
__device__ __forceinline__ float e4m3_value(unsigned code) {
    const unsigned e = (code >> 3) & 15U, m = code & 7U;
    return e ? __uint_as_float(((e + 120U) << 23) | (m << 20))
             : static_cast<float>(m) * (1.0F / 512.0F);
}

__device__ __forceinline__ unsigned e4m3_rn(float value) {
    return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

// Eight E2M1 codes (round to nearest even, saturating), v[0] in the lowest nibble.
__device__ __forceinline__ unsigned e2m1x8_rn(const float (&v)[8]) {
    unsigned packed;
    asm("{\n.reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n}"
        : "=r"(packed)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return packed;
}

__device__ __forceinline__ float e2m1_value(unsigned code) {
    const unsigned m = code & 7U;
    const float magnitude = m < 4 ? 0.5F * static_cast<float>(m)
                                  : (m == 4 ? 2.0F : (m == 5 ? 3.0F : (m == 6 ? 4.0F : 6.0F)));
    return (code & 8U) ? -magnitude : magnitude;
}

// Byte offset of (row, 16-k group) in the BlockScaleK16M128x4 scale plane.
__device__ __forceinline__ std::int64_t activation_scale_offset(int row, int group, int k) {
    return (static_cast<std::int64_t>(row / 128) * (k / 64) + group / 4) * 512 + (row & 31) * 16 +
           ((row & 127) >> 5) * 4 + (group & 3);
}

// The 16-value activation block encoder of the shared planes (nvfp4_activation.h). Candidates,
// in order: c6, c6 - 1, c6 + 1, c4, c4 - 1, c4 + 1, where cN = E4M3_rn_sat(amax / (N gs)); codes
// outside 1..126 are skipped. Candidate scale S = e4m3(c) gs encodes the block as
// E2M1_rn_sat(v rcp(S)) and is scored by block_sse; the first candidate with the smallest score
// wins. An all-zero block gets scale 0 and zero codes. Every operation is a single IEEE
// round-to-nearest step in a fixed order, so other producers of the planes can match bit for bit.
__device__ __forceinline__ uint2 block_encode(const float (&v)[16], float scale) {
    const float inverse = __frcp_rn(scale);
    float lower[8], upper[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        lower[i] = __fmul_rn(v[i], inverse);
        upper[i] = __fmul_rn(v[8 + i], inverse);
    }
    return make_uint2(e2m1x8_rn(lower), e2m1x8_rn(upper));
}

// Byte `B` of `word` (two E2M1 codes) as two floats.
template <int B>
__device__ __forceinline__ float2 e2m1x2_values(unsigned word) {
    unsigned pair;
    if constexpr (B == 0)
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, a;\n}"
            : "=r"(pair) : "r"(word));
    else if constexpr (B == 1)
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, b;\n}"
            : "=r"(pair) : "r"(word));
    else if constexpr (B == 2)
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, c;\n}"
            : "=r"(pair) : "r"(word));
    else
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, d;\n}"
            : "=r"(pair) : "r"(word));
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xFFFF0000U));
}

// sum_i (v_i - q_i S)^2 as four sequential FMA chains over i = 4j .. 4j + 3, combined as
// (e0 + e1) + (e2 + e3).
__device__ __forceinline__ float block_sse(const float (&v)[16], uint2 packed, float scale) {
    float q[16];
    const unsigned words[2] = {packed.x, packed.y};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const float2 p0 = e2m1x2_values<0>(words[w]), p1 = e2m1x2_values<1>(words[w]);
        const float2 p2 = e2m1x2_values<2>(words[w]), p3 = e2m1x2_values<3>(words[w]);
        q[8 * w + 0] = p0.x, q[8 * w + 1] = p0.y, q[8 * w + 2] = p1.x, q[8 * w + 3] = p1.y;
        q[8 * w + 4] = p2.x, q[8 * w + 5] = p2.y, q[8 * w + 6] = p3.x, q[8 * w + 7] = p3.y;
    }
    float e[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0F;
#pragma unroll
        for (int i = 4 * j; i < 4 * j + 4; ++i) {
            const float d = __fmaf_rn(-q[i], scale, v[i]);
            acc           = i == 4 * j ? __fmul_rn(d, d) : __fmaf_rn(d, d, acc);
        }
        e[j] = acc;
    }
    return __fadd_rn(__fadd_rn(e[0], e[1]), __fadd_rn(e[2], e[3]));
}

__device__ __forceinline__ unsigned activation_block(const float (&v)[16], float amax,
                                                     float global_scale, uint2& codes) {
    codes = make_uint2(0, 0);
    if (!(amax > 0.0F)) return 0;
    const int c6 = static_cast<int>(e4m3_rn(__fdiv_rn(amax, __fmul_rn(6.0F, global_scale))));
    const int c4 = static_cast<int>(e4m3_rn(__fdiv_rn(amax, __fmul_rn(4.0F, global_scale))));
    const int candidates[6] = {c6, c6 - 1, c6 + 1, c4, c4 - 1, c4 + 1};
    unsigned best    = 0;
    float best_error = 0.0F;
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        const int c = candidates[t];
        if (c < 1 || c > 126) continue;
        const float scale  = __fmul_rn(e4m3_value(static_cast<unsigned>(c)), global_scale);
        const uint2 packed = block_encode(v, scale);
        const float error  = block_sse(v, packed, scale);
        if (best == 0 || error < best_error) {
            best       = static_cast<unsigned>(c);
            best_error = error;
            codes      = packed;
        }
    }
    return best;
}

// One thread per (row, 16-k group) of rows_padded x K. Rows >= m get zero codes and scales.
// Threads 4j .. 4j + 3 hold the four groups of one scale word, which thread 4j stores.
static __global__ void __launch_bounds__(256)
    activation_kernel(const __nv_bfloat16* __restrict__ x, int m, int k, float global_scale,
                      std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    const int groups = k / 16;
    const int index  = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int row = index / groups, group = index - row * groups;
    uint2 packed   = make_uint2(0, 0);
    unsigned scale = 0;
    if (row < m) {
        const auto* p = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(row) * k +
                                                       group * 16);
        const uint4 v0 = __ldg(p), v1 = __ldg(p + 1);
        const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float values[16];
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[2 * i]     = __uint_as_float(words[i] << 16);
            values[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000U);
            amax = fmaxf(amax, fmaxf(fabsf(values[2 * i]), fabsf(values[2 * i + 1])));
        }
        scale = activation_block(values, amax, global_scale, packed);
    }
    *reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(row) * (k / 2) + group * 8) = packed;
    const unsigned word = scale | (__shfl_down_sync(0xFFFFFFFFU, scale, 1) << 8) |
                          (__shfl_down_sync(0xFFFFFFFFU, scale, 2) << 16) |
                          (__shfl_down_sync(0xFFFFFFFFU, scale, 3) << 24);
    if ((group & 3) == 0)
        *reinterpret_cast<unsigned*>(scales + activation_scale_offset(row, group, k)) = word;
}

// ---- Weights: FP8 E4M3 codes [N, K] with one BF16 scale per row -> panel layout. ----

static __global__ void fp8_rows_amax_kernel(const std::uint8_t* __restrict__ codes,
                                     const __nv_bfloat16* __restrict__ row_scales, int k,
                                     unsigned* __restrict__ amax_bits) {
    const int row = static_cast<int>(blockIdx.x);
    unsigned top  = 0;
    const auto* r = codes + static_cast<std::int64_t>(row) * k;
    for (int j = static_cast<int>(threadIdx.x) * 16; j < k; j += blockDim.x * 16) {
        const uint4 v         = *reinterpret_cast<const uint4*>(r + j);
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const unsigned c = (w[i] >> (8 * b)) & 0x7FU;
                top              = max(top, c == 0x7FU ? 0U : c);
            }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) top = max(top, __shfl_xor_sync(0xFFFFFFFFU, top, o));
    if ((threadIdx.x & 31) == 0)
        atomicMax(amax_bits,
                  __float_as_uint(e4m3_value(top) * fabsf(__bfloat162float(row_scales[row]))));
}

// One thread per (row, 64-k slice). Values are taken in units of the weight global scale
// (amax / 2688, so the largest block scale is 448). Each 16-k block tries the E4M3 scales from
// three codes below the smallest one that does not clip (ceil(amax / 6)) to one above, and keeps
// the one with the least squared error.
static __global__ void __launch_bounds__(128)
    fp8_rows_to_panels_kernel(const std::uint8_t* __restrict__ codes,
                              const __nv_bfloat16* __restrict__ row_scales, int n, int k,
                              const unsigned* __restrict__ amax_bits,
                              std::uint8_t* __restrict__ panels, double* __restrict__ error_sums) {
    const int slices = k / kSliceK;
    const int index  = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    double error2 = 0.0, value2 = 0.0;
    if (index < n * slices) {
        const int row = index / slices, slice = index - row * slices;
        const float amax   = __uint_as_float(*amax_bits);
        const float global = amax > 0.0F ? amax / 2688.0F : 1.0F;
        const float factor = __bfloat162float(row_scales[row]) / global;
        const auto* source = codes + static_cast<std::int64_t>(row) * k + slice * kSliceK;
        std::uint8_t* base = panels + slice_offset(row / kPanelRows, slice, k);
        const int rr = row & 127, strip = rr >> 5, half = (rr >> 4) & 1, upper = (rr >> 3) & 1;
        const int r8 = rr & 7;
        unsigned scale_word = 0;
#pragma unroll 1
        for (int group = 0; group < 4; ++group) {
            const uint4 raw = *reinterpret_cast<const uint4*>(source + group * 16);
            const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
            float v[16];
            float block_max = 0.0F;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned c = (w[i >> 2] >> (8 * (i & 3))) & 0xFFU;
                const float mag  = (c & 0x7FU) == 0x7FU ? 0.0F : e4m3_value(c & 0x7FU);
                v[i]             = ((c & 0x80U) ? -mag : mag) * factor;
                block_max        = fmaxf(block_max, fabsf(v[i]));
            }
            unsigned best = 0;
            if (block_max > 0.0F) {
                const float target = block_max / 6.0F;
                unsigned top       = min(e4m3_rn(target), 126U);
                if (e4m3_value(top) < target && top < 126U) ++top;
                float best_error = 3.4e38F;
                const int lowest = max(1, static_cast<int>(top) - 3);
                const int highest = min(126, static_cast<int>(top) + 1);
                for (int c = highest; c >= lowest; --c) {
                    const float scale = e4m3_value(static_cast<unsigned>(c));
                    const float e     = block_sse(v, block_encode(v, scale), scale);
                    if (e < best_error) {
                        best_error = e;
                        best       = static_cast<unsigned>(c);
                    }
                }
            }
            scale_word |= best << (8 * group);
            const float scale  = e4m3_value(best);
            const uint2 chosen = best ? block_encode(v, scale) : make_uint2(0, 0);
            const unsigned packed[2] = {chosen.x, chosen.y};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const unsigned code = (packed[i >> 3] >> (4 * (i & 7))) & 15U;
                const float d       = v[i] - e2m1_value(code) * scale;
                error2 += static_cast<double>(d) * d;
                value2 += static_cast<double>(v[i]) * v[i];
            }
            // k octets 2 * group and 2 * group + 1 of the slice.
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int octet = 2 * group + h, lane = 4 * r8 + (octet & 3);
                *reinterpret_cast<unsigned*>(base + (2 * strip + half) * 512 + lane * 16 +
                                             upper * 8 + (octet >> 2) * 4) = packed[h];
            }
        }
        *reinterpret_cast<unsigned*>(base + kSliceCodeBytes + strip * 128 + r8 * 16 +
                                     ((rr >> 3) & 3) * 4) = scale_word;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        error2 += __shfl_xor_sync(0xFFFFFFFFU, error2, o);
        value2 += __shfl_xor_sync(0xFFFFFFFFU, value2, o);
    }
    if ((threadIdx.x & 31) == 0 && error_sums) {
        atomicAdd(error_sums, error2);
        atomicAdd(error_sums + 1, value2);
    }
}

} // namespace ninfer::ops::detail::dense_nvfp4::encode
