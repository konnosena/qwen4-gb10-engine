// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once
#include "ops/softmax_attention/qsa/indexer/pool.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"

#include <algorithm>
#include <climits>

namespace ninfer::ops::detail::qsa {

// Pooled windows (Block-16 pooling, indexer/pool.cuh) of up to kIndexerPoolWindow consecutive
// prefill queries of one sequence, in three passes:
// 1. indexer_pool_score_kernel writes one score row per pool (compact row p for pool p): the
//    members' maximum below the smallest member frontier and kIndexerPoolForced up to the
//    representative's frontier (the last member), and the pool's frontier as a position.
// 2. The select passes run on the pool view, a rectangular window of one slot per pool whose ids
//    and counts land in the pool scratch.
// 3. indexer_pool_expand_kernel gives each member the pool's selection minus the local groups it
//    cannot see yet, and each row without enough history all of its groups.
// The pools, scores and selections are those of 128-query windows with the 128-query score
// kernel; one pooled window replaces up to sixteen of them, and its select passes see only the
// representatives.
struct IndexerPoolView {
    std::int32_t *positions, *valid, *counts, *ids;

    static IndexerPoolView in(std::int32_t* scratch) {
        constexpr int n = kIndexerMaxWindowQueries;
        return {scratch, scratch + n, scratch + 2 * n, scratch + 3 * n};
    }
};

// One pool per warp and four pools per CTA. The MMA rows are sixteen keys and the columns a
// pool's 64 query-head rows (16 queries x 4 heads): the head sum is one add and one shuffle, and
// the maximum over the sixteen queries stays in registers. Both operands are E4M3 with one FP32
// scale per row: the keys come from the cache's E4M3 mirror (QsaIndexCacheView::key_codes, amax /
// 448 per key), and the query rows are quantized the same way once per CTA into fragments that
// stay in registers. A 64-key stage (codes and scales) serves the CTA's four pools. The query
// scales (positive) are applied to the FP32 dots after the ReLU, the key scale (positive, common
// to all columns) to the pooled maximum. Non-member queries have zero fragments (scores are >= 0,
// so they never win the maximum).
inline constexpr int kPoolScoreWarps     = 4;
inline constexpr int kPoolScoreKeys      = 64;
inline constexpr int kPoolScoreStages    = 3;
inline constexpr int kPoolScoreStageBytes = kPoolScoreKeys * (kIndexHeadDim + int(sizeof(float)));
inline constexpr int kPoolScoreSharedBytes = kPoolScoreStages * kPoolScoreStageBytes;

__device__ __forceinline__ unsigned indexer_pack_e4m3x4(float a, float b, float c, float d) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return unsigned(lo) | (unsigned(hi) << 16);
}

__device__ __forceinline__ void indexer_mma_e4m3(float (&c)[4], unsigned a0, unsigned a1,
                                                 unsigned a2, unsigned a3, unsigned b0,
                                                 unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <class Arguments>
__global__ __launch_bounds__(kPoolScoreWarps * 32, 2) void indexer_pool_score_kernel(
    const __grid_constant__ Arguments a, IndexerPoolView view, int splits) {
    static_assert(!Arguments::ragged);
    extern __shared__ __align__(128) unsigned char pool_stages[];
    __shared__ int pool_range;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, split = blockIdx.x;
    const int pools = (a.width + kIndexerPool - 1) / kIndexerPool;
    const int pool = blockIdx.y * kPoolScoreWarps + warp, first = pool * kIndexerPool;
    if (split == 0 && blockIdx.y == 0 && tid == 0) *view.valid = pools;
    if (tid == 0) pool_range = 0;
    int v = 0;
    if (lane < kIndexerPool && pool < pools && first + lane < a.width) v = a.visible(first + lane);
    v                      = v > kIndexerSelected ? v : 0;
    const unsigned members = __ballot_sync(0xffffffffu, v > 0);
    int boundary           = v > 0 ? v : INT_MAX;
#pragma unroll
    for (int o = 8; o; o >>= 1) boundary = min(boundary, __shfl_xor_sync(0xffffffffu, boundary, o));
    boundary         = members ? __shfl_sync(0xffffffffu, boundary, 0) : 0;
    const int widest = __shfl_sync(0xffffffffu, v, members ? 31 - __clz(members) : 0);
    if (split == 0 && lane == 0 && pool < pools)
        view.positions[pool] = members ? 4 * widest - 1 : -1;
    float* out = a.scores + std::int64_t(pool) * a.columns;
    for (int g = boundary + split * 32 + lane; g < widest; g += splits * 32)
        out[g] = kIndexerPoolForced;
    __syncthreads();
    if (lane == 0 && members) atomicMax(&pool_range, boundary);
    __syncthreads();
    const int range = pool_range, tiles = (range + kPoolScoreKeys - 1) / kPoolScoreKeys;
    if (split >= tiles) return;

    const auto stage = [&](int tile, int buffer) {
        if (tile < tiles) {
            auto* codes     = pool_stages + buffer * kPoolScoreStageBytes;
            auto* scales    = codes + kPoolScoreKeys * kIndexHeadDim;
            const int chunk = tid % 8;
#pragma unroll
            for (int row = tid / 8; row < kPoolScoreKeys; row += kPoolScoreWarps * 4) {
                const int g     = tile * kPoolScoreKeys + row;
                const bool live = g < range;
                common::cp_async_zfill<16, Cache::cg>(
                    codes + row * kIndexHeadDim + ((chunk ^ (row & 7)) * 16),
                    live ? a.code(0, g) + chunk * 16 : a.key_codes, live ? 16 : 0);
            }
            // Four keys per copy: a live first key keeps the copy inside its page.
            if (tid < kPoolScoreKeys / 4) {
                const int g     = tile * kPoolScoreKeys + tid * 4;
                const bool live = g < range;
                common::cp_async_zfill<16, Cache::cg>(scales + tid * 16,
                                                      live ? a.key_scale(0, g) : a.key_scales,
                                                      live ? 16 : 0);
            }
        }
        common::cp_commit();
    };
#pragma unroll
    for (int s = 0; s < kPoolScoreStages - 1; ++s) stage(split + s * splits, s);

    // Query row nt*8 + lane/4 (query 2nt + lane/16, head lane/4 % 4), dims 32ks + 4(lane%4) and
    // +16: the B fragment {b0, b1} of k-step ks.
    unsigned qb[8][4][2];
    float qs[8][2]; // scales of this thread's columns 2(lane%4), +1 of tile nt
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int t       = 2 * nt + lane / 16;
        const bool member = members >> t & 1u;
        const auto* q     = reinterpret_cast<const uint2*>(
            a.query + (member ? a.column(first + t) * (kIndexHeads * kIndexHeadDim) : 0) +
            (lane / 4 % 4) * kIndexHeadDim + 4 * (lane % 4));
        float x[4][2][4];
        float amax = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint2 u   = member ? __ldg(q + ks * 8 + half * 4) : make_uint2(0, 0);
                const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                x[ks][half][0]  = lo.x;
                x[ks][half][1]  = lo.y;
                x[ks][half][2]  = hi.x;
                x[ks][half][3]  = hi.y;
#pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(x[ks][half][i]));
            }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inverse = amax > 0.f ? 448.f / amax : 0.f, scale = amax * (1.f / 448.f);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int half = 0; half < 2; ++half)
                qb[nt][ks][half] =
                    indexer_pack_e4m3x4(x[ks][half][0] * inverse, x[ks][half][1] * inverse,
                                        x[ks][half][2] * inverse, x[ks][half][3] * inverse);
        qs[nt][0] = __shfl_sync(0xffffffffu, scale, 8 * (lane % 4));
        qs[nt][1] = __shfl_sync(0xffffffffu, scale, 8 * (lane % 4) + 4);
    }

    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    for (int step = 0, tile = split; tile < tiles; tile += splits, ++step) {
        common::cp_wait<kPoolScoreStages - 2>();
        __syncthreads();
        // Every warp is past step - 1: its buffer takes the tile kPoolScoreStages - 1 ahead.
        stage(tile + (kPoolScoreStages - 1) * splits, (step + kPoolScoreStages - 1) % kPoolScoreStages);
        const auto* codes  = pool_stages + (step % kPoolScoreStages) * kPoolScoreStageBytes;
        const auto* scales = reinterpret_cast<const float*>(codes + kPoolScoreKeys * kIndexHeadDim);
#pragma unroll 1
        for (int sub = 0; sub < kPoolScoreKeys / 16; ++sub) {
            const int g0 = tile * kPoolScoreKeys + sub * 16;
            if (g0 >= boundary) break;
            float acc[8][4]{};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned a0, a1, a2, a3;
                const int row = sub * 16 + a_row, chunk = ks * 2 + lane / 16;
                common::ldmatrix_x4(
                    a0, a1, a2, a3,
                    common::smem_addr(codes + row * kIndexHeadDim + ((chunk ^ (row & 7)) * 16)));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                    indexer_mma_e4m3(acc[nt], a0, a1, a2, a3, qb[nt][ks][0], qb[nt][ks][1]);
            }
            // Columns 2(lane%4), +1 of tile nt: query 2nt + (lane%4)/2, heads 2(lane%2), +1.
            float lo = 0.f, hi = 0.f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float vl = fmaxf(acc[nt][0], 0.f) * qs[nt][0] + fmaxf(acc[nt][1], 0.f) * qs[nt][1];
                const float vh = fmaxf(acc[nt][2], 0.f) * qs[nt][0] + fmaxf(acc[nt][3], 0.f) * qs[nt][1];
                lo = fmaxf(lo, vl + __shfl_xor_sync(0xffffffffu, vl, 1));
                hi = fmaxf(hi, vh + __shfl_xor_sync(0xffffffffu, vh, 1));
            }
            lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, 2));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, 2));
            const int key = sub * 16 + lane / 4 + (lane & 1) * 8, g = tile * kPoolScoreKeys + key;
            if ((lane & 2) == 0 && g < boundary) out[g] = (lane & 1 ? hi : lo) * scales[key];
        }
    }
}

// One warp per window slot.
template <class Arguments>
__global__ void __launch_bounds__(256) indexer_pool_expand_kernel(const __grid_constant__ Arguments a,
                                                                  const std::int32_t* pooled) {
    const int lane = threadIdx.x % 32, slot = blockIdx.x * 8 + threadIdx.x / 32;
    if (slot >= a.width) return;
    const int visible = a.visible(slot);
    const auto column = a.column(slot);
    int* output       = a.ids + column * kIndexerSelected;
    if (visible <= kIndexerSelected) {
        for (int i = lane; i < visible; i += 32) output[i] = i;
        if (lane == 0) a.counts[column] = visible;
        return;
    }
    const int* input = pooled + (slot / kIndexerPool) * kIndexerSelected;
    int count        = 0;
#pragma unroll 4
    for (int i = lane; i < kIndexerSelected; i += 32) {
        const int id        = input[i];
        const bool keep     = id < visible;
        const unsigned kept = __ballot_sync(0xffffffffu, keep);
        if (keep) output[count + __popc(kept & ((1u << lane) - 1u))] = id;
        count += __popc(kept);
    }
    if (lane == 0) a.counts[column] = count;
}

// Scores a pooled window (one sequence, batch 1) and returns its pool view.
template <class Arguments>
Arguments launch_indexer_pool_score(const Arguments& a, int sms, cudaStream_t stream) {
    constexpr auto kernel = indexer_pool_score_kernel<Arguments>;
    const int shared      = common::prepare_shared<kPoolScoreSharedBytes, kernel, true>();
    const auto view       = IndexerPoolView::in(a.pool_scratch);
    const int pools       = (a.width + kIndexerPool - 1) / kIndexerPool;
    const int groups      = (pools + kPoolScoreWarps - 1) / kPoolScoreWarps;
    // One wave of CTAs (two per SM): each quantizes its pools' queries once for more key tiles.
    const int splits      = std::max(1, 2 * sms / groups);
    kernel<<<dim3(splits, groups), kPoolScoreWarps * 32, shared, stream>>>(a, view, splits);
    auto pooled      = a;
    pooled.positions = view.positions;
    pooled.valid     = view.valid;
    pooled.ids       = view.ids;
    pooled.counts    = view.counts;
    pooled.tokens = pooled.width = pools;
    pooled.begin                 = 0;
    pooled.batch                 = 1;
    return pooled;
}

template <class Arguments>
void launch_indexer_pool_expand(const Arguments& a, cudaStream_t stream) {
    indexer_pool_expand_kernel<<<(a.width + 7) / 8, 256, 0, stream>>>(
        a, IndexerPoolView::in(a.pool_scratch).ids);
}
} // namespace ninfer::ops::detail::qsa
