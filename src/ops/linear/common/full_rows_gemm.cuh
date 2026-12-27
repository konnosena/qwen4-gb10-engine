// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

// Skinny-N BF16 projection for large prefill: one CTA owns 64 tokens and every output row
// (N <= 272), so the BF16 activations stream from DRAM exactly once while the small weight
// stays L2 resident. Used by the MoE router (N=257) and the GDN control projection (N=64).
// K accumulates in sequential k16 order in FP32, like the tiled MMA kernels it replaces.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::full_rows {

constexpr int kTokens  = 64; // per CTA
constexpr int kThreads = 256;

// Depth: K per stage, 32 (64-byte smem rows) or 64 (128-byte rows).
template <int Rows, int Stages, int Depth = 32>
struct Geometry {
    static constexpr int kRows       = Rows;
    static constexpr int kStages     = Stages;
    static constexpr int kDepth      = Depth;
    static constexpr int kChunks     = Depth / 8; // 16-byte chunks per smem row
    static constexpr int kRowWarps   = 2; // warps along rows
    static constexpr int kTokenWarps = 8 / kRowWarps;      // warps along tokens
    static constexpr int kWarpTokens = kTokens / kTokenWarps;
    static constexpr int kWarpRows   = Rows / kRowWarps;
    static constexpr int kN8         = kWarpRows / 8;
    static constexpr int kM16        = kWarpTokens / 16;
    static constexpr int kStageBytes = (kTokens + Rows) * kDepth * 2;
    static constexpr int kSharedBytes = Stages * kStageBytes;
    static_assert(Rows % (8 * kRowWarps) == 0 && kWarpTokens % 16 == 0);
    static_assert(Depth == 32 || Depth == 64);
};

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

// Rows of four (or eight) 16-byte chunks; XOR keeps ldmatrix row groups conflict free.
template <int Chunks>
__device__ __forceinline__ int swizzle(int row, int chunk) {
    if constexpr (Chunks == 4)
        return row * 4 + (chunk ^ ((row >> 1) & 3));
    else
        return row * 8 + (chunk ^ (row & 7));
}

__device__ __forceinline__ void cp_async16(std::uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async16(std::uint32_t dst, const void* src, std::uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "l"(policy));
}

__device__ __forceinline__ void ldsm_x4(std::uint32_t addr, std::uint32_t& a, std::uint32_t& b,
                                        std::uint32_t& c, std::uint32_t& d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x2(std::uint32_t addr, std::uint32_t& a, std::uint32_t& b) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(a), "=r"(b)
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const std::uint32_t (&a)[4],
                                         std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Optional consumer of the activation tile: stage(state, tile, scratch, token0, k0, tokens) sees
// every swizzled [kTokens][Depth] BF16 stage once (all threads, after the stage barrier),
// finish(state, scratch, token0, tokens) runs after the epilogue. scratch is the side's own
// kSharedBytes of dynamic shared memory after the pipeline stages (no static __shared__, whose
// relocatable-device-code layout is shared by every kernel of the module that uses it).
struct NoSide {
    static constexpr int kSharedBytes = 0;
    // Whether the side reads the CTA's activation rows again after the main loop: they are then
    // kept in L2 (evict_last); otherwise the single pass streams them (evict_first).
    __device__ __forceinline__ bool rereads_input() const { return false; }
    struct State {};
    template <class G>
    __device__ __forceinline__ void stage(State&, const unsigned char*, unsigned char*, int, int,
                                          int) const {}
    __device__ __forceinline__ void finish(State&, unsigned char*, int, int) const {}
};

// An epilogue with kStaged receives the CTA's tile through shared memory instead (the pipeline
// stages are reused once the main loop is done): stage2(tile, local_token, row, v0, v1) for every
// local_token < kTokens, then finish(tile, token0, tokens) after a barrier, before Side::finish.
template <class Epilogue>
constexpr bool staged_epilogue = requires { requires Epilogue::kStaged; };

// Weights: Source::row(r) returns the BF16 row r (r < Source::rows, larger rows are clamped).
// Epilogue: store2(token, row, v0, v1) for the row pair (row, row + 1), row even.
template <class G, int Hidden, class Source, class Epilogue, class Side = NoSide>
__global__ __launch_bounds__(kThreads) void full_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                                             Source source, Epilogue epilogue,
                                                             int tokens, Side side = {}) {
    constexpr int kDepth = G::kDepth, C = G::kChunks;
    static_assert(Hidden % kDepth == 0);
    extern __shared__ __align__(128) unsigned char shared[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // Last token blocks first: the producer of x wrote them last, so they are the part of x
    // still in L2, and the following forward reader of x then finds the first blocks there.
    const int token0     = (gridDim.x - 1 - blockIdx.x) * kTokens;
    const int warp_token = (warp % G::kTokenWarps) * G::kWarpTokens;
    const int warp_row   = (warp / G::kTokenWarps) * G::kWarpRows;

    const auto stage_a = [&](int s) { return shared + s * G::kStageBytes; };
    const auto stage_b = [&](int s) { return shared + s * G::kStageBytes + kTokens * kDepth * 2; };

    std::uint64_t x_policy;
    if (side.rereads_input())
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(x_policy));
    else
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(x_policy));
    const auto load = [&](int s, int k0) {
        const std::uint32_t a = smem_u32(stage_a(s)), b = smem_u32(stage_b(s));
#pragma unroll
        for (int i = tid; i < kTokens * C; i += kThreads) {
            const int r = i / C, c = i % C;
            const int t = min(token0 + r, tokens - 1);
            cp_async16(a + swizzle<C>(r, c) * 16, x + std::int64_t(t) * Hidden + k0 + c * 8,
                       x_policy);
        }
#pragma unroll
        for (int i = tid; i < G::kRows * C; i += kThreads) {
            const int r = i / C, c = i % C;
            cp_async16(b + swizzle<C>(r, c) * 16, source.row(r) + k0 + c * 8);
        }
    };

    float acc[G::kM16][G::kN8][4];
#pragma unroll
    for (int m = 0; m < G::kM16; ++m)
#pragma unroll
        for (int n = 0; n < G::kN8; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.F;

    constexpr int steps = Hidden / kDepth;
#pragma unroll
    for (int s = 0; s < G::kStages - 1; ++s) {
        load(s, s * kDepth);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    typename Side::State side_state{};
    const int q = lane / 8, r8 = lane % 8;
    const int a_row = warp_token + (q & 1) * 8 + r8, a_chunk = q >> 1;
    const int b_row = (q >> 1) * 8 + r8, b_chunk = q & 1;

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(G::kStages - 2));
        __syncthreads();
        const int next = step + G::kStages - 1;
        if (next < steps) load(next % G::kStages, next * kDepth);
        asm volatile("cp.async.commit_group;\n" ::);

        const int s = step % G::kStages;
        side.template stage<G>(side_state, stage_a(s), shared + G::kSharedBytes, token0,
                               step * kDepth, tokens);
        const std::uint32_t a_base = smem_u32(stage_a(s)), b_base = smem_u32(stage_b(s));
#pragma unroll
        for (int kk = 0; kk < kDepth / 16; ++kk) {
            std::uint32_t af[G::kM16][4];
#pragma unroll
            for (int m = 0; m < G::kM16; ++m)
                ldsm_x4(a_base + swizzle<C>(a_row + m * 16, kk * 2 + a_chunk) * 16, af[m][0], af[m][1],
                        af[m][2], af[m][3]);
#pragma unroll
            for (int p = 0; p < G::kN8 / 2; ++p) {
                std::uint32_t b0, b1, b2, b3;
                ldsm_x4(b_base + swizzle<C>(warp_row + p * 16 + b_row, kk * 2 + b_chunk) * 16, b0, b1,
                        b2, b3);
#pragma unroll
                for (int m = 0; m < G::kM16; ++m) {
                    mma16816(acc[m][2 * p], af[m], b0, b1);
                    mma16816(acc[m][2 * p + 1], af[m], b2, b3);
                }
            }
            if constexpr (G::kN8 % 2) {
                std::uint32_t b0, b1;
                ldsm_x2(b_base + swizzle<C>(warp_row + (G::kN8 - 1) * 8 + r8, kk * 2 + (q & 1)) * 16,
                        b0, b1);
#pragma unroll
                for (int m = 0; m < G::kM16; ++m) mma16816(acc[m][G::kN8 - 1], af[m], b0, b1);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    const int g = lane / 4, c2 = (lane % 4) * 2;
    if constexpr (staged_epilogue<Epilogue>) {
        static_assert(Epilogue::kTileBytes <= G::kSharedBytes);
        __syncthreads(); // every warp is done with the last stage
#pragma unroll
        for (int m = 0; m < G::kM16; ++m)
#pragma unroll
            for (int n = 0; n < G::kN8; ++n) {
                const int row = warp_row + n * 8 + c2;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    epilogue.stage2(shared, warp_token + m * 16 + g + h * 8, row, acc[m][n][2 * h],
                                    acc[m][n][2 * h + 1]);
            }
        __syncthreads();
        epilogue.finish(shared, token0, tokens);
    } else {
#pragma unroll
        for (int m = 0; m < G::kM16; ++m)
#pragma unroll
            for (int n = 0; n < G::kN8; ++n) {
                const int row = warp_row + n * 8 + c2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int t = token0 + warp_token + m * 16 + g + h * 8;
                    if (t < tokens) epilogue.store2(t, row, acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                }
            }
    }
    side.finish(side_state, shared + G::kSharedBytes, token0, tokens);
}

// Contiguous [rows][Hidden] BF16 weight, rows clamped to the last real row.
template <int Hidden>
struct ContiguousRows {
    const __nv_bfloat16* weight;
    int rows;
    __device__ __forceinline__ const __nv_bfloat16* row(int r) const {
        return weight + std::int64_t(min(r, rows - 1)) * Hidden;
    }
};

// FP32 scores[token * Stride + row] for row < rows.
template <int Stride>
struct FloatScores {
    float* scores;
    int rows;
    __device__ __forceinline__ void store2(int token, int row, float v0, float v1) const {
        float* out = scores + std::int64_t(token) * Stride + row;
        if (row + 1 < rows)
            *reinterpret_cast<float2*>(out) = make_float2(v0, v1);
        else if (row < rows)
            out[0] = v0;
    }
};

template <class G, int Hidden, class Source, class Epilogue, class Side = NoSide>
void launch(const __nv_bfloat16* x, Source source, Epilogue epilogue, int tokens,
            cudaStream_t stream, Side side = {}) {
    const auto kernel        = full_rows_kernel<G, Hidden, Source, Epilogue, Side>;
    constexpr int shared     = G::kSharedBytes + Side::kSharedBytes;
    static const bool configured = [&] {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        return true;
    }();
    (void)configured;
    kernel<<<(tokens + kTokens - 1) / kTokens, kThreads, shared, stream>>>(x, source, epilogue,
                                                                          tokens, side);
}

} // namespace ninfer::ops::detail::full_rows
