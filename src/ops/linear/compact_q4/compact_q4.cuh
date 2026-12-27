// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "ops/common/numeric/math.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/q4/q4_sliced_k_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

// Q4_G64_FP16 projections for a few activation columns (the speculative proposal network runs
// 4 columns per row). Weights are converted once from Q8_G32_FP16 on the device.
namespace ninfer::ops::detail::compact_q4 {

constexpr int kGroupK = 64;

// One warp per (row, 64-value group). Lane l owns values 2l and 2l+1, which form code byte l.
// The FP16 group scale is the candidate (absmax / d, d in [7, 8]) with the least squared error.
__device__ __forceinline__ void q4_store_group(float v0, float v1, std::int64_t warp, int lane,
                                               std::uint8_t* __restrict__ out_codes,
                                               __half* __restrict__ out_scales) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float best_scale = 0.0F, best_error = 3.4e38F;
    if (amax > 0.0F) {
#pragma unroll
        for (int c = 0; c < 9; ++c) {
            const float scale = __half2float(__float2half_rn(amax / (7.0F + 0.125F * c)));
            if (!(scale > 0.0F)) continue;
            const float q0 = fminf(fmaxf(rintf(v0 / scale), -8.0F), 7.0F);
            const float q1 = fminf(fmaxf(rintf(v1 / scale), -8.0F), 7.0F);
            float error    = (v0 - q0 * scale) * (v0 - q0 * scale) +
                          (v1 - q1 * scale) * (v1 - q1 * scale);
#pragma unroll
            for (int o = 16; o; o >>= 1) error += __shfl_xor_sync(0xffffffffu, error, o);
            if (error < best_error) {
                best_error = error;
                best_scale = scale;
            }
        }
    }
    int q0 = 0, q1 = 0;
    if (best_scale > 0.0F) {
        q0 = int(fminf(fmaxf(rintf(v0 / best_scale), -8.0F), 7.0F));
        q1 = int(fminf(fmaxf(rintf(v1 / best_scale), -8.0F), 7.0F));
    }
    out_codes[warp * 32 + lane] = std::uint8_t((q0 & 15) | ((q1 & 15) << 4));
    if (lane == 0) out_scales[warp] = __float2half_rn(best_scale);
}

__global__ void q4_from_q8_kernel(const std::int8_t* __restrict__ codes,
                                  const __half* __restrict__ scales, int rows, int k, int padded_k,
                                  std::uint8_t* __restrict__ out_codes,
                                  __half* __restrict__ out_scales) {
    const std::int64_t warp = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane          = threadIdx.x & 31;
    const int groups        = k / kGroupK;
    if (warp >= std::int64_t(rows) * groups) return;
    const int row = int(warp / groups), group = int(warp % groups);
    const int e   = group * kGroupK + 2 * lane;
    const auto* source = codes + std::int64_t(row) * padded_k + e;
    const float s      = __half2float(scales[std::int64_t(row) * (padded_k / 32) + e / 32]);
    q4_store_group(float(source[0]) * s, float(source[1]) * s, warp, lane, out_codes, out_scales);
}

__global__ void q4_from_bf16_kernel(const __nv_bfloat16* __restrict__ values, int rows, int k,
                                    std::uint8_t* __restrict__ out_codes,
                                    __half* __restrict__ out_scales) {
    const std::int64_t warp = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane          = threadIdx.x & 31;
    if (warp >= std::int64_t(rows) * (k / kGroupK)) return;
    const auto pair = reinterpret_cast<const __nv_bfloat162*>(values)[warp * 32 + lane];
    q4_store_group(__low2float(pair), __high2float(pair), warp, lane, out_codes, out_scales);
}

// Gate rows [0, I) and up rows [I, 2I): a 16-row tile holds 8 gate rows and the matching up rows.
template <int Intermediate>
struct PairedRows {
    static constexpr int kOutputRowsPerCta = 8;

    __host__ __device__ int output_rows(int rows) const { return rows / 2; }

    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        return output_row0 + (local_row & 7) + (local_row >= 8 ? Intermediate : 0);
    }
};

// Rows [0, a) go to the first output, [a, a + b) to the second and the rest to the third.
struct SplitOutput {
    __nv_bfloat16 *first, *second, *third;
    int first_rows, second_rows, third_rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const auto v = __float2bfloat16_rn(value);
        if (row < first_rows) {
            first[std::int64_t(token) * first_rows + row] = v;
            return;
        }
        row -= first_rows;
        if (row < second_rows)
            second[std::int64_t(token) * second_rows + row] = v;
        else
            third[std::int64_t(token) * third_rows + row - second_rows] = v;
    }
};

struct SwiGluEpilogue {
    template <class Output>
    __device__ __forceinline__ void store_fragment(const Output& output, int row, int token,
                                                   float4 projected, int rows,
                                                   int token_end) const {
        if (row >= rows / 2) return;
        if (token < token_end) output.store(row, token, common::silu(projected.x) * projected.z);
        if (token + 1 < token_end)
            output.store(row, token + 1, common::silu(projected.y) * projected.w);
    }
};

template <int Columns>
constexpr int min_blocks() {
    return Columns <= 8 ? 6 : Columns <= 16 ? 4 : Columns <= 24 ? 3 : 2;
}

template <int K, int Columns, int KWarps = 8, int Stages = 1>
using SwiGluSchedule =
    Q4A16SlicedKMmaSchedule<16, (Columns + 7) / 8 * 8, KWarps, Stages, Cache::cg, Cache::ca,
                            min_blocks<Columns>(), K, Columns, Q4SlicedKReduction::Pairwise>;

template <int K, int Columns, int KWarps = 8, int Stages = 1>
using ProjectionSchedule =
    Q4A16SlicedKMmaSchedule<16, (Columns + 7) / 8 * 8, KWarps, Stages, Cache::cg, Cache::ca,
                            min_blocks<Columns>(), K, Columns, Q4SlicedKReduction::Pairwise>;

template <class Schedule, int Intermediate>
void launch_swiglu(const Q4LinearOperands& operands, __nv_bfloat16* out, cudaStream_t stream) {
    launch_q4_a16_sliced_k_mma<Schedule>(operands, LinearBf16Output{out, Intermediate},
                                         SwiGluEpilogue{}, stream, PairedRows<Intermediate>{});
}

template <class Schedule>
void launch_projection(const Q4LinearOperands& operands, __nv_bfloat16* out,
                       cudaStream_t stream) {
    launch_q4_a16_sliced_k_mma<Schedule>(operands, LinearBf16Output{out, operands.rows},
                                         LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void launch_split(const Q4LinearOperands& operands, SplitOutput out, cudaStream_t stream) {
    launch_q4_a16_sliced_k_mma<Schedule>(operands, out, LinearIdentityEpilogue{}, stream);
}

} // namespace ninfer::ops::detail::compact_q4
