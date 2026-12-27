// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once
// Prefill W4A4 GEMM over the panel layout (weight.h): y[m, n] = sum_k x[m, k] W[n, k] with x the
// NVFP4 activation planes (ninfer/ops/nvfp4_activation.h) and BF16 outputs, or FP8 E4M3 outputs
// with one FP32 scale (amax / 448 of the BF16-rounded values) per 128 rows of a token.
//
// Persistent CTAs (one per SM) walk tiles of 256 tokens x one 128-row panel. The panels are taken
// in groups of kPanelGroup; inside a group consecutive tiles take the panels of one token tile,
// then those of the next. A group's weights (about 8 MB) stay in L2 while the activation streams
// through once per group, so the activation may exceed L2 (32K-token calls). A group width that
// does not divide the grid rotates which CTAs share an activation tile from one round to the
// next, which measured faster than widths of 24 or 48. K runs in stages of 128 (two weight slices).
// Eight warps in a 4 (tokens) x 2 (rows) grid each own 64 x 64 of a tile: per k64 step 4 x 8
// mma.m16n8k64 (e2m1, one E4M3 scale per 16 k). The activation codes arrive by a 2D tensor copy
// (64-byte swizzle, read with ldmatrix), their scales and the weight slices by bulk copies.
// Thread 0 keeps kStages - 1 stages in flight across tile boundaries, so the next tile's
// operands load while the current tile's accumulators go straight from registers to global
// memory (quad transposes, 16-byte stores marked evict-first). The output stream is the
// floor of this GEMM on GB10, and this keeps it overlapped with the tensor work. A panel is one
// FP8 scale block: the two warps of a token range exchange their row maxima through shared
// memory, then write half the bytes of the BF16 form.
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/linear/dense_nvfp4/weight.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::detail::dense_nvfp4::gemm {

inline constexpr int kMaxSegments = 6;
inline constexpr int kPanelGroup  = 56;
inline constexpr int kBlockTokens = 256;
inline constexpr int kStageK      = 128;
inline constexpr int kStages      = 3;
inline constexpr int kThreads     = 256;
inline constexpr int kACodeBytes  = kBlockTokens * kStageK / 2;  // 16384
inline constexpr int kAScaleBytes = kBlockTokens * kStageK / 16; // 2048
inline constexpr int kWBytes      = 2 * kSliceBytes;             // 9216
inline constexpr int kStageBytes  = kACodeBytes + kAScaleBytes + kWBytes;
inline constexpr int kExchangeBytes = 2 * kBlockTokens * 4; // FP8 outputs: per-warp row maxima
inline constexpr int kSmemBytes     = kStages * kStageBytes + 64 + kExchangeBytes + 1024;
static_assert(kStageBytes % 1024 == 0);

struct Segments {
    void* data[kMaxSegments];   // BF16 [rows, M], or FP8 E4M3 codes [rows, M] when scales are set
    float* scales[kMaxSegments]; // FP8 outputs: FP32 [rows / 128, M]; null: BF16 output
    std::int32_t begin[kMaxSegments + 1];
    std::int32_t count;
};

struct Args {
    const std::uint8_t* a_scales; // BlockScaleK16M128x4 scales of the activation planes
    const std::uint8_t* weight;   // panel layout
    std::int32_t k;
    std::int32_t panels;
    std::int32_t tokens;
    std::int32_t rows_padded;
    std::int32_t token_tiles;
    float alpha;
    Segments out;
};

__device__ __forceinline__ void bulk_load(void* destination, const void* source, unsigned bytes,
                                          std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], "
                 "%2, [%3];"
                 :
                 : "r"(common::smem_addr(destination)), "l"(source), "r"(bytes),
                   "r"(common::smem_addr(barrier))
                 : "memory");
}

__device__ __forceinline__ void store_evict_first(void* destination, uint4 v,
                                                  std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :
                 : "l"(destination), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ unsigned pick4(const unsigned (&v)[4], int index) {
    const unsigned lo = (index & 1) ? v[1] : v[0];
    const unsigned hi = (index & 1) ? v[3] : v[2];
    return (index & 2) ? hi : lo;
}

// v[j] holds this lane's two columns (8j + 2q, + 1) of 8-column tiles j = 0..3 for one token
// row. Returns columns 8q .. 8q + 7 of that row, gathered from the quad.
__device__ __forceinline__ uint4 quad_transpose(const unsigned (&v)[4], int q) {
    unsigned out[4] = {v[0], v[1], v[2], v[3]};
    const unsigned own = pick4(v, q);
    out[0] = q == 0 ? own : out[0];
    out[1] = q == 1 ? own : out[1];
    out[2] = q == 2 ? own : out[2];
    out[3] = q == 3 ? own : out[3];
#pragma unroll
    for (int r = 1; r < 4; ++r) {
        // The partner q ^ r sends its column pair of tile q.
        const unsigned got = __shfl_xor_sync(0xFFFFFFFFU, pick4(v, q ^ r), r);
        const int slot     = q ^ r;
        out[0]             = slot == 0 ? got : out[0];
        out[1]             = slot == 1 ? got : out[1];
        out[2]             = slot == 2 ? got : out[2];
        out[3]             = slot == 3 ? got : out[3];
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

template <class T>
__device__ __forceinline__ T pick_segment(const T (&values)[kMaxSegments + 1], int index) {
    T v = values[0];
#pragma unroll
    for (int s = 1; s <= kMaxSegments; ++s) v = index == s ? values[s] : v;
    return v;
}

// Panel and first token of a tile in the walk order described at the top.
__device__ __forceinline__ void tile_origin(int tile, const Args& args, int& panel, int& token0) {
    const int per   = kPanelGroup * args.token_tiles;
    const int group = tile / per;
    const int local = tile - group * per;
    const int width = min(kPanelGroup, args.panels - group * kPanelGroup);
    const int tt    = local / width;
    panel           = group * kPanelGroup + (local - tt * width);
    token0          = tt * kBlockTokens;
}

__device__ __forceinline__ float bf16_low(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_high(unsigned v) { return __uint_as_float(v & 0xFFFF0000U); }

template <bool Fp8Out>
__global__ void __launch_bounds__(kThreads, 1)
    gemm_kernel(const __grid_constant__ CUtensorMap a_codes, const Args args) {
    extern __shared__ std::uint8_t smem_raw[];
    const unsigned misalign = common::smem_addr(smem_raw) & 1023U;
    std::uint8_t* smem      = smem_raw + ((1024U - misalign) & 1023U);
    auto* full              = reinterpret_cast<std::uint64_t*>(smem + kStages * kStageBytes);
    auto* exchange          = reinterpret_cast<float*>(smem + kStages * kStageBytes + 64);

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int r8 = lane >> 2, q = lane & 3;
    const int k      = args.k;
    const int ktiles = k / kStageK;
    const int tiles  = args.token_tiles * args.panels;
    const int first  = static_cast<int>(blockIdx.x), stride = static_cast<int>(gridDim.x);
    const int mine   = first < tiles ? (tiles - first + stride - 1) / stride : 0;
    const int steps  = mine * ktiles;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) common::cta_mbarrier_init(&full[s], 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const auto issue = [&](int step) {
        const int tile    = first + (step / ktiles) * stride;
        const int kt      = step % ktiles;
        int panel, token0;
        tile_origin(tile, args, panel, token0);
        const int group0  = token0 / 128;
        const int groups  = min(2, args.rows_padded / 128 - group0);
        const int s       = step % kStages;
        std::uint8_t* st  = smem + s * kStageBytes;
        common::cta_mbarrier_arrive_expect_tx(
            &full[s], static_cast<unsigned>(kACodeBytes + groups * 1024 + kWBytes));
        common::tma_load_2d(st, &a_codes, kt * (kStageK / 2), token0, &full[s]);
        for (int g = 0; g < groups; ++g)
            bulk_load(st + kACodeBytes + g * 1024,
                      args.a_scales +
                          (static_cast<std::int64_t>(group0 + g) * (k / 64) + 2 * kt) * 512,
                      1024, &full[s]);
        bulk_load(st + kACodeBytes + kAScaleBytes, args.weight + slice_offset(panel, 2 * kt, k),
                  kWBytes, &full[s]);
    };
    if (tid == 0)
        for (int s = 0; s < kStages - 1 && s < steps; ++s) issue(s);

    // Per-lane shared offsets of the A operand (independent of the stage).
    int a_row[4], a_scale[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a_row[i]       = wm * 64 + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int srow = wm * 64 + i * 16 + r8 + 8 * (q & 1);
        a_scale[i]     = (srow >> 7) * 1024 + (srow & 31) * 16 + ((srow & 127) >> 5) * 4;
    }
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));

    int step = 0;
#pragma unroll 1
    for (int t = 0; t < mine; ++t) {
        const int tile   = first + t * stride;
        int panel, token0;
        tile_origin(tile, args, panel, token0);

        float acc[4][8][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0F;

#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt, ++step) {
            if (tid == 0 && step + kStages - 1 < steps) issue(step + kStages - 1);
            const int s = step % kStages;
            common::cta_mbarrier_wait(&full[s], static_cast<unsigned>((step / kStages) & 1));
            const std::uint8_t* st = smem + s * kStageBytes;
            const std::uint8_t* sa = st + kACodeBytes;
            const std::uint8_t* sw = st + kACodeBytes + kAScaleBytes;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned a[4][4], sfa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row   = a_row[i];
                    const int chunk = 2 * h + (lane >> 4);
                    common::ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                                        common::smem_addr(st + row * 64 +
                                                          ((chunk ^ ((row >> 1) & 3)) << 4)));
                    sfa[i] = *reinterpret_cast<const unsigned*>(sa + a_scale[i] + h * 512);
                }
                const std::uint8_t* slice = sw + h * kSliceBytes;
                uint4 b[4], sb[2];
#pragma unroll
                for (int x = 0; x < 4; ++x)
                    b[x] = *reinterpret_cast<const uint4*>(slice + (wn * 4 + x) * 512 + lane * 16);
#pragma unroll
                for (int y = 0; y < 2; ++y)
                    sb[y] = *reinterpret_cast<const uint4*>(slice + kSliceCodeBytes +
                                                            (wn * 2 + y) * 128 + r8 * 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint4 bj    = b[j >> 1];
                    const unsigned b0 = (j & 1) ? bj.z : bj.x;
                    const unsigned b1 = (j & 1) ? bj.w : bj.y;
                    const uint4 sj    = sb[j >> 2];
                    const unsigned sfb =
                        (j & 3) == 0 ? sj.x : (j & 3) == 1 ? sj.y : (j & 3) == 2 ? sj.z : sj.w;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        common::mma_nvfp4_e4m3(acc[i][j][0], acc[i][j][1], acc[i][j][2],
                                               acc[i][j][3], a[i][0], a[i][1], a[i][2], a[i][3],
                                               b0, b1, sfa[i], sfb);
                }
            }
            __syncthreads();
        }

        // Registers -> global: each quad gathers 8 consecutive columns per lane.
        const int row0 = panel * kPanelRows;
        int seg        = 0;
#pragma unroll
        for (int s = 1; s < kMaxSegments; ++s)
            seg += (s < args.out.count && row0 >= args.out.begin[s]) ? 1 : 0;
        void* data_list[kMaxSegments + 1];
#pragma unroll
        for (int s = 0; s < kMaxSegments; ++s) data_list[s] = args.out.data[s];
        data_list[kMaxSegments] = nullptr;
        const int begin   = pick_segment(args.out.begin, seg);
        const int width   = pick_segment(args.out.begin, seg + 1) - begin;
        const float alpha = args.alpha;
        if constexpr (Fp8Out) {
            float* scale_list[kMaxSegments + 1];
#pragma unroll
            for (int s = 0; s < kMaxSegments; ++s) scale_list[s] = args.out.scales[s];
            scale_list[kMaxSegments] = nullptr;
            float* scales = pick_segment(scale_list, seg);
            if (scales) {
                scales += (row0 - begin) / kPanelRows;
                auto* codes = static_cast<std::uint8_t*>(pick_segment(data_list, seg)) +
                              (row0 - begin) + wn * 64 + 16 * q;
                const int blocks = width / kPanelRows;
                // Row maxima of this warp's 64 columns, then of the panel with the partner warp.
                float amax[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        float m = 0.0F;
#pragma unroll
                        for (int jj = 0; jj < 8; ++jj) {
                            const unsigned v = pack_bf16x2(acc[i][jj][2 * half] * alpha,
                                                           acc[i][jj][2 * half + 1] * alpha);
                            m = fmaxf(m, fmaxf(fabsf(bf16_low(v)), fabsf(bf16_high(v))));
                        }
                        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, 2));
                        amax[i][half]   = m;
                        const int local = wm * 64 + i * 16 + r8 + 8 * half;
                        if (q == 0) exchange[wn * kBlockTokens + local] = m;
                    }
                // The two warps of this token range; the next write follows a CTA-wide barrier
                // of the next tile's main loop.
                asm volatile("bar.sync %0, 64;" : : "r"(1 + wm) : "memory");
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int local = wm * 64 + i * 16 + r8 + 8 * half;
                        const int token = token0 + local;
                        const float m =
                            fmaxf(amax[i][half], exchange[(wn ^ 1) * kBlockTokens + local]);
                        float scale = m / 448.F;
                        float inv   = scale > 0.F ? 1.F / scale : 0.F;
                        if (isinf(inv)) scale = inv = 0.F;
                        unsigned w[4];
#pragma unroll
                        for (int x = 0; x < 4; ++x) {
                            const float* lo = acc[i][2 * x] + 2 * half;
                            const float* hi = acc[i][2 * x + 1] + 2 * half;
                            const unsigned l = pack_bf16x2(lo[0] * alpha, lo[1] * alpha);
                            const unsigned h = pack_bf16x2(hi[0] * alpha, hi[1] * alpha);
                            const unsigned c0 = __nv_cvt_float2_to_fp8x2(
                                make_float2(bf16_low(l) * inv, bf16_high(l) * inv),
                                __NV_SATFINITE, __NV_E4M3);
                            const unsigned c1 = __nv_cvt_float2_to_fp8x2(
                                make_float2(bf16_low(h) * inv, bf16_high(h) * inv),
                                __NV_SATFINITE, __NV_E4M3);
                            w[x] = c0 | (c1 << 16);
                        }
                        // After the transpose lane q holds columns 16q + {0,1,8,9}, {2,3,10,11},
                        // {4,5,12,13}, {6,7,14,15}; the byte permutes put them in order.
                        const uint4 t   = quad_transpose(w, q);
                        const uint4 row = make_uint4(
                            __byte_perm(t.x, t.y, 0x5410), __byte_perm(t.z, t.w, 0x5410),
                            __byte_perm(t.x, t.y, 0x7632), __byte_perm(t.z, t.w, 0x7632));
                        if (token < args.tokens) {
                            const auto at = static_cast<std::int64_t>(token);
                            store_evict_first(codes + at * width, row, policy);
                            if (wn == 0 && q == 0) scales[at * blocks] = scale;
                        }
                    }
                continue;
            }
        }
        __nv_bfloat16* base = static_cast<__nv_bfloat16*>(pick_segment(data_list, seg)) +
                              (row0 - begin) + wn * 64 + 8 * q;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int token = token0 + wm * 64 + i * 16 + r8 + 8 * half;
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    unsigned v[4];
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj)
                        v[jj] = pack_bf16x2(acc[i][4 * part + jj][2 * half] * alpha,
                                            acc[i][4 * part + jj][2 * half + 1] * alpha);
                    const uint4 row = quad_transpose(v, q);
                    if (token < args.tokens)
                        store_evict_first(base + static_cast<std::int64_t>(token) * width + 32 * part,
                                          row, policy);
                }
            }
    }
}

} // namespace ninfer::ops::detail::dense_nvfp4::gemm
