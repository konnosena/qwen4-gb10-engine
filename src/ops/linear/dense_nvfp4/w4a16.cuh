// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once
// Decode W4A16 contraction over the NVFP4 panel weights (weight.h); activations stay BF16.
//
// Numerics: E2M1 code x E4M3 scale needs at most six significand bits, so the BF16 dequantization
// is exact; mma.m16n8k16 accumulates the exact products in FP32 and the weight's global scale is
// applied once to the finished sum.
//
// Fragment mapping. The warp that owns a 32-row strip reads, per 64-k slice, the strip's two
// 16-row halves as one 16-byte word per lane: lane (r8 = lane / 4, q = lane % 4) gets rows r8 and
// r8 + 8 of the half, k 8q .. 8q + 7 (word .x / .z) and k 32 + 8q .. 32 + 8q + 7 (.y / .w), plus
// the four E4M3 scale words of rows r8, r8 + 8, r8 + 16, r8 + 24. MMA step s (0..3) of a half
// consumes byte s of each code word. A dot product is invariant under one K permutation applied
// to both operands, so the B fragment of step s is x[token][8q + 2s, + 1] and
// x[token][32 + 8q + 2s, + 1], i.e. word s of the two 16-byte activation loads at 8q and 32 + 8q.
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/linear/dense_nvfp4/weight.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::dense_w4a16 {

inline constexpr int kK      = 2048; // both decode input projections contract K = 2048
inline constexpr int kSlices = kK / dense_nvfp4::kSliceK;

__device__ __forceinline__ uint4 load_weight(const std::uint8_t* p) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_x(const __nv_bfloat16* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

// Byte B of `word` (two E2M1 codes, low nibble = lower k) -> BF16x2 times the BF16x2 scale.
template <int B>
__device__ __forceinline__ unsigned dequant(unsigned word, unsigned scale) {
    unsigned v, r;
    if constexpr (B == 0)
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, a;\n}"
            : "=r"(v)
            : "r"(word));
    else if constexpr (B == 1)
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, b;\n}"
            : "=r"(v)
            : "r"(word));
    else if constexpr (B == 2)
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, c;\n}"
            : "=r"(v)
            : "r"(word));
    else
        asm("{.reg .b8 a, b, c, d;\nmov.b32 {a, b, c, d}, %1;\ncvt.rn.bf16x2.e2m1x2 %0, d;\n}"
            : "=r"(v)
            : "r"(word));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(scale));
    return r;
}

// Byte `index` of a scale word as a BF16x2 pair.
__device__ __forceinline__ unsigned scale_pair(unsigned word, int index) {
    const unsigned byte = (word >> (8 * index)) & 0xFFU;
    return common::fp8_e4m3x2_to_bf16x2_bits(byte | (byte << 8));
}

// One prefetched 64-k slice for SPW strips and NT eight-token tiles.
template <int SPW, int NT>
struct Stage {
    uint4 codes[SPW][2];
    uint4 scales[SPW];
    uint4 x[NT][2];
};

template <int SPW, int NT>
struct Mainloop {
    using StageT = Stage<SPW, NT>;
    const std::uint8_t* weight;
    int strip0; // first strip of this warp
    const __nv_bfloat16* x;
    int tokens; // live activation columns; columns >= tokens read as zero
    int lane;

    __device__ __forceinline__ void load(StageT& st, int slice) const {
        const int r8 = lane >> 2, q = lane & 3;
#pragma unroll
        for (int sp = 0; sp < SPW; ++sp) {
            const int strip     = strip0 + sp;
            const std::uint8_t* base =
                weight + dense_nvfp4::slice_offset(strip >> 2, slice, kK);
            const std::uint8_t* codes = base + (strip & 3) * 1024 + lane * 16;
            st.codes[sp][0]           = load_weight(codes);
            st.codes[sp][1]           = load_weight(codes + 512);
            st.scales[sp] =
                load_weight(base + dense_nvfp4::kSliceCodeBytes + (strip & 3) * 128 + r8 * 16);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int token = nt * 8 + r8;
            if (token < tokens) {
                const auto* p =
                    x + static_cast<std::int64_t>(token) * kK + slice * 64 + 8 * q;
                st.x[nt][0] = load_x(p);
                st.x[nt][1] = load_x(p + 32);
            } else {
                st.x[nt][0] = make_uint4(0, 0, 0, 0);
                st.x[nt][1] = make_uint4(0, 0, 0, 0);
            }
        }
    }

    // acc[sp][half][nt]: rows 16 half + r8 (c0, c1) and 16 half + r8 + 8 (c2, c3) of strip sp,
    // tokens 8 nt + 2q and + 1.
    __device__ __forceinline__ void compute(const StageT& st, float (&acc)[SPW][2][NT][4]) const {
        const int group = (lane & 3) >> 1; // 16-k group of k 8q .. 8q + 7 within 0..31
#pragma unroll
        for (int sp = 0; sp < SPW; ++sp) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 c       = st.codes[sp][half];
                const unsigned w0   = half ? st.scales[sp].z : st.scales[sp].x;
                const unsigned w1   = half ? st.scales[sp].w : st.scales[sp].y;
                const unsigned s0lo = scale_pair(w0, group), s0hi = scale_pair(w0, group + 2);
                const unsigned s1lo = scale_pair(w1, group), s1hi = scale_pair(w1, group + 2);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    unsigned a0, a1, a2, a3;
                    if (s == 0) {
                        a0 = dequant<0>(c.x, s0lo), a2 = dequant<0>(c.y, s0hi);
                        a1 = dequant<0>(c.z, s1lo), a3 = dequant<0>(c.w, s1hi);
                    } else if (s == 1) {
                        a0 = dequant<1>(c.x, s0lo), a2 = dequant<1>(c.y, s0hi);
                        a1 = dequant<1>(c.z, s1lo), a3 = dequant<1>(c.w, s1hi);
                    } else if (s == 2) {
                        a0 = dequant<2>(c.x, s0lo), a2 = dequant<2>(c.y, s0hi);
                        a1 = dequant<2>(c.z, s1lo), a3 = dequant<2>(c.w, s1hi);
                    } else {
                        a0 = dequant<3>(c.x, s0lo), a2 = dequant<3>(c.y, s0hi);
                        a1 = dequant<3>(c.z, s1lo), a3 = dequant<3>(c.w, s1hi);
                    }
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const uint4 lo = st.x[nt][0], hi = st.x[nt][1];
                        const unsigned b0 =
                            s == 0 ? lo.x : s == 1 ? lo.y : s == 2 ? lo.z : lo.w;
                        const unsigned b1 =
                            s == 0 ? hi.x : s == 1 ? hi.y : s == 2 ? hi.z : hi.w;
                        common::mma_bf16(acc[sp][half][nt][0], acc[sp][half][nt][1],
                                         acc[sp][half][nt][2], acc[sp][half][nt][3], a0, a1, a2,
                                         a3, b0, b1);
                    }
                }
            }
        }
    }

    // Slices [slice0, slice0 + Count), D - 1 slices in flight ahead of the one being multiplied.
    template <int Count, int D>
    __device__ __forceinline__ void run(int slice0, float (&acc)[SPW][2][NT][4]) const {
        static_assert(D >= 2);
        StageT st[D];
#pragma unroll
        for (int d = 0; d < D - 1; ++d)
            if (d < Count) load(st[d], slice0 + d);
#pragma unroll
        for (int j = 0; j < Count; ++j) {
            if (j + D - 1 < Count) load(st[(j + D - 1) % D], slice0 + j + D - 1);
            compute(st[j % D], acc);
        }
    }
};

// CTA = WS strip-warps x KS K-split warps; warp (ws, ks) owns strips [SPW ws, SPW (ws + 1)) of
// the CTA and slices [ks Count, (ks + 1) Count). The KS partial sums meet in shared memory;
// `finish(row_in_cta, token)` then yields the complete sum times alpha.
template <int SPW, int NT, int WS, int KS>
struct CtaShape {
    static constexpr int kWarps   = WS * KS;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kRows    = WS * SPW * 32;
    static constexpr int kTokens  = NT * 8;
    static constexpr int kCount   = kSlices / KS;
    static constexpr int kPitch   = kTokens + 1;
    static_assert(kSlices % KS == 0);

    struct Shared {
        float partial[KS][kRows][kPitch];
    };

    template <int D>
    __device__ __forceinline__ static void contract(const std::uint8_t* weight, int cta_strip0,
                                                    const __nv_bfloat16* x, int tokens,
                                                    Shared& shared) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int ws = warp % WS, ks = warp / WS;
        const Mainloop<SPW, NT> loop{weight, cta_strip0 + ws * SPW, x, tokens, lane};
        float acc[SPW][2][NT][4] = {};
        loop.template run<kCount, D>(ks * kCount, acc);
        const int r8 = lane >> 2, q = lane & 3;
#pragma unroll
        for (int sp = 0; sp < SPW; ++sp)
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int row = (ws * SPW + sp) * 32 + half * 16 + r8;
                    const int tok = nt * 8 + 2 * q;
                    shared.partial[ks][row][tok]         = acc[sp][half][nt][0];
                    shared.partial[ks][row][tok + 1]     = acc[sp][half][nt][1];
                    shared.partial[ks][row + 8][tok]     = acc[sp][half][nt][2];
                    shared.partial[ks][row + 8][tok + 1] = acc[sp][half][nt][3];
                }
        __syncthreads();
    }

    __device__ __forceinline__ static float finish(const Shared& shared, int row, int token,
                                                   float alpha) {
        float sum = 0.0F;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) sum += shared.partial[ks][row][token];
        return sum * alpha;
    }
};

} // namespace ninfer::ops::detail::dense_w4a16
