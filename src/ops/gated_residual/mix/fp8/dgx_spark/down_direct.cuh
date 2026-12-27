// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {

// Register-direct variant of stage_down_a16 for decode (same grid, same partial layout).
//
// Each warp owns the sixteen rows of its CTA and an interleaved set of 128-wide K chunks of the
// CTA's segment. No other warp consumes those codes, so every chunk is issued straight from global
// memory into registers before the first MMA, instead of one 64-wide K step per CTA barrier pair.
// Within a chunk each lane reads a contiguous 32-byte range of its two rows, and it reads the
// activation B fragments with the same K permutation, so every product pairs the same weight and
// activation elements as stage_down_a16; only FP32 accumulation order differs. The four injection
// rows keep their BF16 values.
template <class G, int Tokens, int Parts, int Warps>
__global__ __launch_bounds__(Warps * 32) void stage_down_direct(Fp8A16Operands a,
                                                                const Bf* injection,
                                                                float* partials) {
    constexpr int ChunkK = 128, LaneK = ChunkK / 4, Segment = G::kTotal / Parts;
    constexpr int Stride = G::kRank + G::kStreams, Step = Warps * ChunkK;
    constexpr int Chunks = Segment / Step, TokenMmas = Tokens / 8;
    constexpr int Depth  = Chunks < 4 ? Chunks : 4;
    static_assert(Segment % Step == 0 && Chunks >= 1 && Tokens % 8 == 0 && TokenMmas <= 4);
    static_assert(G::kRank % 16 == 0 && G::kStreams <= 8);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, gid = lane / 4, lid = lane % 4;
    const int row = blockIdx.x * 16, token = blockIdx.y * Tokens;
    const bool inject = blockIdx.x == G::kRank / 16;
    const int lane_k  = blockIdx.z * Segment + warp * ChunkK + lid * LaneK;
    if (tid == 0) pdl::trigger_dependents();

    // FP8 rows: [0..1] top row, [2..3] bottom row. Injection: [0..3] BF16 top row (rows >= 8 are 0).
    uint4 weight[Depth][4];
    const auto* top    = a.codes + std::int64_t(row + gid) * G::kTotal + lane_k;
    const auto* bottom = a.codes + std::int64_t(row + gid + 8) * G::kTotal + lane_k;
    const Bf* inj      = injection + std::int64_t(gid < G::kStreams ? gid : 0) * G::kTotal + lane_k;
    const auto load_weight = [&](int slot, int chunk) {
        if (inject) {
#pragma unroll
            for (int v = 0; v < 4; ++v)
                weight[slot][v] = gid < G::kStreams
                                      ? common::load_ldg<uint4>(inj + chunk * Step + v * 8)
                                      : uint4{};
        } else {
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                weight[slot][v]     = common::load_ldg<uint4>(top + chunk * Step + v * 16);
                weight[slot][2 + v] = common::load_ldg<uint4>(bottom + chunk * Step + v * 16);
            }
        }
    };
#pragma unroll
    for (int i = 0; i < Depth; ++i) load_weight(i, i);
    // The weights do not depend on the producer; the activations do.
    pdl::wait_for_dependencies();

    const Bf* x_lane[TokenMmas];
    bool x_live[TokenMmas];
#pragma unroll
    for (int t = 0; t < TokenMmas; ++t) {
        const int column = token + t * 8 + gid;
        x_live[t]        = column < a.tokens;
        x_lane[t]        = a.x + std::int64_t(x_live[t] ? column : 0) * G::kTotal + lane_k;
    }
    uint4 x[2][TokenMmas][4];
    const auto load_x = [&](int buffer, int chunk) {
#pragma unroll
        for (int t = 0; t < TokenMmas; ++t)
#pragma unroll
            for (int v = 0; v < 4; ++v)
                x[buffer][t][v] =
                    x_live[t] ? common::load_vec<uint4>(x_lane[t] + chunk * Step + v * 8) : uint4{};
    };
    const auto word = [](const uint4& v, int i) {
        return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
    };

    float acc[TokenMmas][4]{};
    load_x(0, 0);
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk) {
        const int slot = chunk % Depth, buffer = chunk & 1;
        if (chunk + 1 < Chunks) load_x(buffer ^ 1, chunk + 1);
#pragma unroll
        for (int s = 0; s < LaneK / 4; ++s) {
            unsigned a0, a1, a2, a3;
            if (inject) {
                a0 = word(weight[slot][(2 * s) / 4], (2 * s) % 4);
                a2 = word(weight[slot][(2 * s + 1) / 4], (2 * s + 1) % 4);
                a1 = a3 = 0;
            } else {
                const unsigned hi = word(weight[slot][s / 4], s % 4);
                const unsigned lo = word(weight[slot][2 + s / 4], s % 4);
                a0                = common::fp8_e4m3x2_to_bf16x2_bits(hi & 0xffffU);
                a2                = common::fp8_e4m3x2_to_bf16x2_bits(hi >> 16);
                a1                = common::fp8_e4m3x2_to_bf16x2_bits(lo & 0xffffU);
                a3                = common::fp8_e4m3x2_to_bf16x2_bits(lo >> 16);
            }
#pragma unroll
            for (int t = 0; t < TokenMmas; ++t) {
                const unsigned b0 = word(x[buffer][t][(2 * s) / 4], (2 * s) % 4);
                const unsigned b1 = word(x[buffer][t][(2 * s + 1) / 4], (2 * s + 1) % 4);
                common::mma_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0,
                                 b1);
            }
        }
        if (chunk + Depth < Chunks) load_weight(slot, chunk + Depth);
    }

    if constexpr (Warps > 1) {
        __shared__ float4 sums[Warps - 1][TokenMmas][32];
        if (warp != 0) {
#pragma unroll
            for (int t = 0; t < TokenMmas; ++t)
                sums[warp - 1][t][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int w = 0; w < Warps - 1; ++w) {
#pragma unroll
            for (int t = 0; t < TokenMmas; ++t) {
                const auto v = sums[w][t][lane];
                acc[t][0] += v.x;
                acc[t][1] += v.y;
                acc[t][2] += v.z;
                acc[t][3] += v.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TokenMmas; ++t) {
        const int column = token + 8 * t + 2 * lid;
        const int r0     = row + gid;
        if (column < a.tokens && (!inject || r0 < G::kRank + G::kStreams)) {
            auto* dst = partials + (std::int64_t(blockIdx.z) * a.tokens + column) * Stride;
            dst[r0]   = acc[t][0];
            if (!inject) dst[r0 + 8] = acc[t][2];
            if (column + 1 < a.tokens) {
                dst[Stride + r0] = acc[t][1];
                if (!inject) dst[Stride + r0 + 8] = acc[t][3];
            }
        }
    }
}
} // namespace ninfer::ops::detail::hc::mix::fp8
