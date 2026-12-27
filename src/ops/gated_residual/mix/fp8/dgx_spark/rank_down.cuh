// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/math.cuh"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {

// Down projection a = W_down z for a 64-token tile. A cluster of four CTAs splits K by stream,
// so each CTA applies its own per-token stream scale before the partial sums meet in
// distributed shared memory. Each CTA then finishes 16 tokens: SiLU(a/4) and the per-token
// E4M3 encoding of u for the up projection.
struct RankDownArgs {
    const float* z_scales;            // [tokens][4]
    float* partials;                  // [tokens][4][256] scratch
    const __nv_bfloat16* row_scales;  // [256]
    std::uint8_t* u_codes;            // [tokens][256] in fragment order (see the epilogue)
    float* u_scales;                  // [tokens]
    int tokens;
};

struct alignas(64) RankDownMaps {
    CUtensorMap z; // E4M3 [tokens][8192], box 64 x 64, 64-byte swizzle
    CUtensorMap w; // E4M3 [256][8192], box 64 x 256, 64-byte swizzle
};

inline constexpr int kDownTokens      = 64;
inline constexpr int kDownRank        = 256;
inline constexpr int kDownStep        = 64;
inline constexpr int kDownStages      = 4;
inline constexpr int kDownStageBytes  = (kDownTokens + kDownRank) * kDownStep;
inline constexpr int kDownStride      = kDownRank + 8;
inline constexpr int kDownSharedBytes = kDownStages * kDownStageBytes + 64;

// TMA 64-byte swizzle of 64-byte rows: 16-byte chunks XOR address bits 7-8.
__device__ __forceinline__ int swizzle64(int row, int byte) {
    return row * 64 + (byte ^ (((row >> 1) & 3) << 4));
}


__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(288, 1)
    rank_down(const __grid_constant__ RankDownMaps maps, RankDownArgs a) {
    extern __shared__ __align__(1024) unsigned char shared[];
    auto* full  = reinterpret_cast<std::uint64_t*>(shared + kDownStages * kDownStageBytes);
    auto* empty = full + kDownStages;
    namespace cg     = cooperative_groups;
    const auto cluster = cg::this_cluster();
    const int stream = blockIdx.x & 3, t0 = (blockIdx.x >> 2) * kDownTokens;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int Steps = 2048 / kDownStep;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kDownStages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            common::cta_mbarrier_init(empty + s, 8);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    float acc[2][8][4]{};
    const int wt = warp & 1, wr = warp >> 1;
    if (warp == 8) {
        if (lane == 0) {
            // The weight tiles of the first stages are constant and go out before the grid
            // waits for the codes of its producer.
#pragma unroll
            for (int kt = 0; kt < kDownStages; ++kt) {
                common::cta_mbarrier_arrive_expect_tx(full + kt, kDownStageBytes);
                common::tma_load_2d(shared + kt * kDownStageBytes + kDownTokens * kDownStep, &maps.w,
                                    stream * 2048 + kt * kDownStep, 0, full + kt);
            }
            pdl::wait_for_dependencies();
            pdl::trigger_dependents();
#pragma unroll
            for (int kt = 0; kt < kDownStages; ++kt)
                common::tma_load_2d(shared + kt * kDownStageBytes, &maps.z, stream * 2048 + kt * kDownStep,
                                    t0, full + kt);
            for (int kt = kDownStages; kt < Steps; ++kt) {
                const int s = kt % kDownStages;
                common::cta_mbarrier_wait(empty + s, 1U ^ ((kt / kDownStages) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + s, kDownStageBytes);
                auto* stage = shared + s * kDownStageBytes;
                const int k = stream * 2048 + kt * kDownStep;
                common::tma_load_2d(stage, &maps.z, k, t0, full + s);
                common::tma_load_2d(stage + kDownTokens * kDownStep, &maps.w, k, 0, full + s);
            }
        }
    } else {
        pdl::wait_for_dependencies();
        for (int kt = 0; kt < Steps; ++kt) {
            const int s = kt % kDownStages;
            common::cta_mbarrier_wait(full + s, (kt / kDownStages) & 1U);
            const auto* z = shared + s * kDownStageBytes;
            const auto* w = z + kDownTokens * kDownStep;
#pragma unroll
            for (int ks = 0; ks < kDownStep / 32; ++ks) {
                unsigned af[2][4], bf[8][2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int row = wt * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int col = ks * 32 + (lane >> 4) * 16;
                    common::ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                        common::smem_addr(z + swizzle64(row, col)));
                }
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int row = wr * 64 + np * 16 + (lane & 7) + (lane >> 4) * 8;
                    const int col = ks * 32 + ((lane >> 3) & 1) * 16;
                    common::ldmatrix_x4(bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0],
                                        bf[2 * np + 1][1], common::smem_addr(w + swizzle64(row, col)));
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt)
                        common::mma_fp8_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                             acc[mt][nt][3], af[mt][0], af[mt][1], af[mt][2],
                                             af[mt][3], bf[nt][0], bf[nt][1]);
            }
            __syncwarp();
            if (lane == 0) common::cta_mbarrier_arrive(empty + s);
        }
    }
    __syncthreads();
    // The four stream partials of a token meet in L2: each CTA stages its scaled partial tile in
    // shared memory and stores the rows the other CTAs finish; after the cluster barrier CTA c
    // sums tokens 16c..16c+15 of all four streams, its own partial read from shared memory.
    auto* partial = reinterpret_cast<float*>(shared);
    if (warp < 8) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int token   = wt * 32 + mt * 16 + (lane >> 2) + half * 8;
                const float scale = t0 + token < a.tokens ? a.z_scales[(t0 + token) * 4 + stream] : 0.F;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int r = wr * 64 + nt * 8 + 2 * (lane & 3);
                    *reinterpret_cast<float2*>(partial + token * kDownStride + r) =
                        make_float2(acc[mt][nt][half * 2] * scale, acc[mt][nt][half * 2 + 1] * scale);
                }
            }
    }
    __syncthreads();
    if (warp < 8) {
#pragma unroll 3
        for (int i = warp; i < kDownTokens - 16; i += 8) {
            const int token = i + (i >= 16 * stream ? 16 : 0);
            float* row = a.partials + (std::int64_t(t0 + token) * 4 + stream) * kDownRank;
#pragma unroll
            for (int h = 0; h < 2; ++h)
                __stcg(reinterpret_cast<float4*>(row + h * 128 + lane * 4),
                       *reinterpret_cast<const float4*>(partial + token * kDownStride + h * 128 + lane * 4));
        }
    }
    cluster.sync();
    if (warp < 8) {
        // Warp w finishes tokens 16c + 2w and 16c + 2w + 1 of the tile (c = this CTA's rank);
        // lane l owns ranks 4l..4l+3 and 128+4l..128+4l+3.
        float sum[2][8]{};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int token = stream * 16 + warp * 2 + k;
            const auto* rows = a.partials + std::int64_t(t0 + token) * 4 * kDownRank;
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float4 x =
                        q == stream
                            ? *reinterpret_cast<const float4*>(partial + token * kDownStride + h * 128 + lane * 4)
                            : __ldcg(reinterpret_cast<const float4*>(rows + q * kDownRank + h * 128 + lane * 4));
                    sum[k][h * 4] += x.x;
                    sum[k][h * 4 + 1] += x.y;
                    sum[k][h * 4 + 2] += x.z;
                    sum[k][h * 4 + 3] += x.w;
                }
        }
        float rs[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint2 w = common::load_ldg<uint2>(a.row_scales + h * 128 + lane * 4);
            rs[h * 4]     = __uint_as_float(w.x << 16);
            rs[h * 4 + 1] = __uint_as_float(w.x & 0xFFFF0000U);
            rs[h * 4 + 2] = __uint_as_float(w.y << 16);
            rs[h * 4 + 3] = __uint_as_float(w.y & 0xFFFF0000U);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float maximum = 0.F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = sum[k][i] * rs[i] * .25F;
                sum[k][i]     = x * common::sigmoid_approx(x);
                maximum       = fmaxf(maximum, fabsf(sum[k][i]));
            }
            maximum                = common::warp_max<32>(maximum);
            const float scale      = maximum / 448.F;
            const float multiplier = scale > 0.F ? 1.F / scale : 0.F;
            const int t            = t0 + stream * 16 + warp * 2 + k;
            if (t < a.tokens) {
                // Fragment order for the up projection: within each 64-byte block of the row,
                // word 16m + 4c + e holds rank word 16m + 4e + c.
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int word = 32 * h + lane, r = word & 15;
                    const int slot = (word & ~15) | ((r & 3) << 2) | (r >> 2);
                    const std::uint32_t lo = __nv_cvt_float2_to_fp8x2(
                        make_float2(sum[k][h * 4] * multiplier, sum[k][h * 4 + 1] * multiplier), __NV_SATFINITE, __NV_E4M3);
                    const std::uint32_t hi = __nv_cvt_float2_to_fp8x2(
                        make_float2(sum[k][h * 4 + 2] * multiplier, sum[k][h * 4 + 3] * multiplier), __NV_SATFINITE, __NV_E4M3);
                    *reinterpret_cast<std::uint32_t*>(a.u_codes + std::int64_t(t) * kDownRank + slot * 4) =
                        lo | (hi << 16);
                }
                if (lane == 0) a.u_scales[t] = scale;
            }
        }
    }
}

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
