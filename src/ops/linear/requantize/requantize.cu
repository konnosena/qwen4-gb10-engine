// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear/requantize/requantize.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::detail::requantize {
namespace {

constexpr int kGroup = 64;

__host__ __device__ constexpr int high_bytes(int bits) { return bits == 4 ? 0 : bits == 5 ? 8 : 16; }

__device__ __forceinline__ float fp8_value(std::uint8_t code) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return float(value);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    return value;
}

// One warp per (row, group): lane l owns inputs 2l and 2l + 1.
template <int Bits>
__global__ void groupwise_kernel(const std::uint8_t* __restrict__ codes,
                                 const __nv_bfloat16* __restrict__ row_scales, int rows, int k,
                                 std::uint8_t* __restrict__ low, std::uint8_t* __restrict__ high,
                                 __half* __restrict__ scales) {
    constexpr int kMax  = (1 << (Bits - 1)) - 1;
    constexpr int kHigh = high_bytes(Bits);
    const int groups    = k / kGroup;
    const std::int64_t item =
        (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (item >= std::int64_t(rows) * groups) return;
    const int lane       = threadIdx.x & 31;
    const auto row       = item / groups;
    const auto group     = item % groups;
    const float scale    = __bfloat162float(row_scales[row]);
    const auto* source   = codes + row * k + group * kGroup + 2 * lane;
    const float v0       = fp8_value(source[0]) * scale;
    const float v1       = fp8_value(source[1]) * scale;
    float amax           = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
    const auto quantize = [](float v, float inverse) {
        return int(fminf(fmaxf(rintf(v * inverse), float(-kMax - 1)), float(kMax)));
    };
    __half stored     = __float2half_rn(0.0F);
    float best        = INFINITY;
    for (int c = 0; c <= 8 && amax > 0.0F; ++c) {
        const __half candidate = __float2half_rn(amax / (float(kMax) + 0.125F * float(c)));
        const float s          = __half2float(candidate);
        if (!(s > 0.0F)) continue;
        const float inverse = 1.0F / s;
        const float e0 = v0 - float(quantize(v0, inverse)) * s;
        const float e1 = v1 - float(quantize(v1, inverse)) * s;
        const float error = warp_sum(e0 * e0 + e1 * e1);
        if (error < best) {
            best   = error;
            stored = candidate;
        }
    }
    const float s       = __half2float(stored);
    const float inverse = s > 0.0F ? 1.0F / s : 0.0F;
    const int q0 = quantize(v0, inverse), q1 = quantize(v1, inverse);
    low[item * 32 + lane] = std::uint8_t((q0 & 15) | ((q1 & 15) << 4));
    if constexpr (Bits == 5) {
        // High byte h holds bit 4 of inputs 8h..8h+7.
        unsigned bits = unsigned(((q0 >> 4) & 1) | (((q1 >> 4) & 1) << 1)) << (2 * (lane & 3));
        bits |= __shfl_xor_sync(0xffffffffU, bits, 1);
        bits |= __shfl_xor_sync(0xffffffffU, bits, 2);
        if ((lane & 3) == 0) high[item * kHigh + lane / 4] = std::uint8_t(bits);
    } else if constexpr (Bits == 6) {
        // High byte h holds bits 4-5 of inputs 4h..4h+3.
        unsigned bits = unsigned(((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2)) << (4 * (lane & 1));
        bits |= __shfl_xor_sync(0xffffffffU, bits, 1);
        if ((lane & 1) == 0) high[item * kHigh + lane / 2] = std::uint8_t(bits);
    }
    if (lane == 0) scales[item] = stored;
}

int target_bits(QType target) {
    switch (target) {
    case QType::Q4_G64_FP16:
        return 4;
    case QType::Q5_G64_FP16:
        return 5;
    case QType::Q6_G64_FP16:
        return 6;
    default:
        return 0;
    }
}

} // namespace

std::optional<Weight> groupwise_from_fp8_rows(const Weight& fp8, QType target) {
    const int bits = target_bits(target);
    if (!bits || fp8.device.type() != DeviceType::CUDA ||
        fp8.qtype != QType::FP8_E4M3FN_ROW_BF16 || !fp8.qdata || !fp8.scales || fp8.qhigh ||
        fp8.ndim != 2 || fp8.n <= 0 || fp8.k <= 0 || fp8.k % kGroup != 0 ||
        fp8.padded_shape[1] != fp8.k)
        return std::nullopt;
    const std::size_t groups = std::size_t(fp8.n) * (fp8.k / kGroup);
    const std::size_t high   = std::size_t(high_bytes(bits));
    void* low                = nullptr;
    void* high_plane         = nullptr;
    void* scales             = nullptr;
    CUDA_CHECK(cudaMalloc(&low, groups * 32));
    if (high) CUDA_CHECK(cudaMalloc(&high_plane, groups * high));
    CUDA_CHECK(cudaMalloc(&scales, groups * sizeof(__half)));
    const auto threads = std::int64_t(groups) * 32;
    const unsigned blocks = unsigned((threads + 255) / 256);
    const auto* codes     = static_cast<const std::uint8_t*>(fp8.qdata);
    const auto* rows      = static_cast<const __nv_bfloat16*>(fp8.scales);
    auto* l               = static_cast<std::uint8_t*>(low);
    auto* h               = static_cast<std::uint8_t*>(high_plane);
    auto* s               = static_cast<__half*>(scales);
    if (bits == 4)
        groupwise_kernel<4><<<blocks, 256>>>(codes, rows, fp8.n, fp8.k, l, h, s);
    else if (bits == 5)
        groupwise_kernel<5><<<blocks, 256>>>(codes, rows, fp8.n, fp8.k, l, h, s);
    else
        groupwise_kernel<6><<<blocks, 256>>>(codes, rows, fp8.n, fp8.k, l, h, s);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    Weight w;
    w.device           = fp8.device;
    w.payload          = low;
    w.payload_bytes    = groups * (32 + high + sizeof(__half));
    w.high_plane_bytes = groups * high;
    w.qtype            = target;
    w.group_size       = kGroup;
    w.shape[0] = w.padded_shape[0] = fp8.n;
    w.shape[1] = w.padded_shape[1] = fp8.k;
    w.ndim                         = 2;
    w.qdata                        = low;
    w.qhigh                        = high_plane;
    w.scales                       = scales;
    w.n                            = fp8.n;
    w.k                            = fp8.k;
    w.group                        = kGroup;
    w.layout                       = QuantLayout::RowSplit;
    w.scale_dtype                  = DType::FP16;
    w.scale_ne[0]                  = fp8.k / kGroup;
    w.scale_ne[1]                  = fp8.n;
    return w;
}

} // namespace ninfer::ops::detail::requantize
