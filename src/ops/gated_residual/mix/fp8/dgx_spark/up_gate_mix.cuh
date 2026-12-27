// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/quant/nvfp4.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {

// Up projection g = W_up u with the stream gates folded into the block input:
//   block_input[t, d] = BF16(sum_s sigmoid(g[t, s*2048 + d]) * z[t, s, d] / 4),
// where z is the E4M3 normalized input with its per-token stream scale. The gate sigmoid uses
// the hardware tanh. On request the kernel also writes the NVFP4 planes of its BF16 block input.
struct UpGateArgs {
    const std::uint8_t* u_codes;      // [tokens][256], fragment order (rank_down.cuh)
    const float* u_scales;            // [tokens]
    const std::uint8_t* z_codes;      // [tokens][8192]
    const float* z_scales;            // [tokens][4]
    const std::uint8_t* weight;       // E4M3 [8192][256]
    const __nv_bfloat16* row_scales;  // [8192]
    __nv_bfloat16* x;                 // [tokens][2048]; null: only the planes are written
    int tokens;
    // Optional NVFP4 planes of x for the whole call; row0 is this slab's first call row.
    std::uint8_t* plane_codes;
    std::uint8_t* plane_scales;
    int row0, rows, rows_padded;
    float plane_scale;
};

inline constexpr int kUpFeatures    = 128; // features per CTA, each with its four stream rows
inline constexpr int kUpSubtile     = 16;
inline constexpr int kUpSubtiles    = kUpFeatures / kUpSubtile;
inline constexpr int kUpWarps       = 16; // at most; each warp owns 16 tokens
inline constexpr int kUpThreads     = 32 * kUpWarps;
inline constexpr int kUpStages      = 2;
inline constexpr int kUpStageBytes  = 4 * kUpSubtile * 256;
inline constexpr int kUpZBytes      = 2 * 16 * 4 * 32; // a warp's z: two slots of two subtiles
inline constexpr int kUpScaleBytes  = 4 * kUpFeatures * 2;
inline constexpr int kUpStepBytes   = 128 * 8;
inline constexpr int kUpSharedBytes = kUpStages * kUpStageBytes + kUpWarps * kUpZBytes + kUpScaleBytes + kUpStepBytes + 64;

// Tokens per CTA: three token blocks cover the slab (one CTA per SM for a full 768-token slab).
// With planes, the blocks also cover the zero rows up to the next multiple of 128.
__host__ __device__ constexpr int up_covered_tokens(int tokens, bool planes) {
    return planes ? (tokens + 127) / 128 * 128 : tokens;
}
__host__ __device__ constexpr int up_token_block(int tokens, bool planes) {
    const int cover = up_covered_tokens(tokens, planes);
    const int block = ((cover + 2) / 3 + 15) / 16 * 16;
    return block < 16 * kUpWarps ? block : 16 * kUpWarps;
}

// E2M1 rounding (round to nearest, saturating) of y0, y1: the code byte (y0 in the low nibble)
// and the two decoded values.
__device__ __forceinline__ void up_e2m1_pair(float y0, float y1, std::uint32_t& byte, float& q0, float& q1) {
    asm("{\n"
        ".reg .b8 t;\n"
        ".reg .b32 h;\n"
        ".reg .f16 l, u;\n"
        "cvt.rn.satfinite.e2m1x2.f32 t, %4, %3;\n"
        "cvt.rn.f16x2.e2m1x2 h, t;\n"
        "mov.b32 {l, u}, h;\n"
        "cvt.f32.f16 %1, l;\n"
        "cvt.f32.f16 %2, u;\n"
        "cvt.u32.u8 %0, t;\n"
        "}\n"
        : "=r"(byte), "=f"(q0), "=f"(q1)
        : "f"(y0), "f"(y1));
}

// NVFP4 activation rule of nvfp4_activation.h for 16 BF16 words.
// Lanes l and l ^ 1 share one 16-value NVFP4 group, lane l holding values 8h..8h+7 with
// h = l % 2. The scale byte is the candidate among E4M3(amax/6)+{0,-1,+1} and
// E4M3(amax/4)+{0,-1,+1} (bytes 1..126, in that order) with the smallest squared error, summed
// as ((values 0-3) + (4-7)) + ((8-11) + (12-15)); a later candidate wins only when strictly
// smaller. Every lane of the warp must call it.
// steps[c] = {E4M3(c) * global, 1 / that} (both rounded to nearest) for scale bytes c = 1..126.
__device__ __forceinline__ void quantize_plane_part(uint4 words, float global, const float2* steps,
                                                    std::uint32_t& codes, std::uint8_t& scale) {
    const std::uint32_t w[4]{words.x, words.y, words.z, words.w};
    float v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[2 * k]     = __uint_as_float(w[k] << 16);
        v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000U);
    }
    float maximum = 0.F;
#pragma unroll
    for (int k = 0; k < 8; ++k) maximum = fmaxf(maximum, fabsf(v[k]));
    maximum      = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, 1));
    const int c6 = __nv_cvt_float_to_fp8(__fdiv_rn(maximum, __fmul_rn(6.F, global)), __NV_SATFINITE, __NV_E4M3);
    const int c4 = __nv_cvt_float_to_fp8(__fdiv_rn(maximum, __fmul_rn(4.F, global)), __NV_SATFINITE, __NV_E4M3);
    const int candidates[6]{c6, c6 - 1, c6 + 1, c4, c4 - 1, c4 + 1};
    float best_error = 0.F;
    int best         = 0;
    std::uint32_t kept[4]{};
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int c      = candidates[k];
        const bool valid = c >= 1 && c <= 126;
        const float2 sr  = steps[valid ? c : 1];
        const float step = sr.x, r = sr.y;
        std::uint32_t q[4];
        float e[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float a0, a1, a2, a3;
            up_e2m1_pair(__fmul_rn(v[4 * h], r), __fmul_rn(v[4 * h + 1], r), q[2 * h], a0, a1);
            up_e2m1_pair(__fmul_rn(v[4 * h + 2], r), __fmul_rn(v[4 * h + 3], r), q[2 * h + 1], a2, a3);
            const float d0 = __fmaf_rn(-a0, step, v[4 * h]), d1 = __fmaf_rn(-a1, step, v[4 * h + 1]);
            const float d2 = __fmaf_rn(-a2, step, v[4 * h + 2]), d3 = __fmaf_rn(-a3, step, v[4 * h + 3]);
            e[h] = __fmaf_rn(d3, d3, __fmaf_rn(d2, d2, __fmaf_rn(d1, d1, __fmul_rn(d0, d0))));
        }
        float error = __fadd_rn(e[0], e[1]);
        error       = __fadd_rn(error, __shfl_xor_sync(0xFFFFFFFFU, error, 1));
        if (valid && (best == 0 || error < best_error)) {
            best_error = error;
            best       = c;
#pragma unroll
            for (int i = 0; i < 4; ++i) kept[i] = q[i];
        }
    }
    const bool nonzero = maximum > 0.F;
    codes = nonzero ? kept[0] | (kept[1] << 8) | (kept[2] << 16) | (kept[3] << 24) : 0U;
    scale = nonzero ? std::uint8_t(best) : std::uint8_t(0);
}

__device__ __forceinline__ void up_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    common::mma_fp8_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}

// A CTA owns token_block tokens (16 per warp) and 128 features. The weights of each 16-feature
// subtile (64 rows: four streams) arrive by TMA in a two-stage ring. With more than four warps,
// two warp groups alternate on the tensor cores (the MMA of one group overlaps the gate and
// quantization work of the other) and a stage is refilled once both groups are past its MMA;
// smaller CTAs refill from the last warp to drain a stage. Per warp, u is the register A
// operand (tokens are the MMA rows) and the weights are B: n-tile (q, s) holds features
// 8q..8q+7 of stream s, so a thread's accumulators cover all four streams of its features.
// Each warp stages its own z, two subtiles per request, two requests ahead, with cp.async.
template <bool kX, bool kPlanes>
__global__ __launch_bounds__(kUpThreads, 1) void up_gate_mix(const __grid_constant__ CUtensorMap weights,
                                                              UpGateArgs a, int token_block) {
    extern __shared__ __align__(1024) unsigned char shared[];
    auto* zbase   = shared + kUpStages * kUpStageBytes;
    auto* scales  = reinterpret_cast<__nv_bfloat16*>(zbase + kUpWarps * kUpZBytes);
    auto* steps   = reinterpret_cast<float2*>(scales + 4 * kUpFeatures);
    auto* full    = reinterpret_cast<std::uint64_t*>(steps + 128);
    auto* drained = reinterpret_cast<unsigned*>(full + kUpStages);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int f0 = blockIdx.x * kUpFeatures, t0 = blockIdx.y * token_block;
    const int real   = a.tokens - t0 < token_block ? a.tokens - t0 : token_block;
    const int active = real > 0 ? (real + 15) >> 4 : 0;

    const auto issue_weights = [&](int j) {
        const int s  = j % kUpStages;
        auto* stage  = shared + s * kUpStageBytes;
        common::cta_mbarrier_arrive_expect_tx(full + s, kUpStageBytes);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh)
#pragma unroll
            for (int stream = 0; stream < 4; ++stream)
                common::tma_load_2d(stage + kh * 8192 + stream * 2048, &weights, kh * 128,
                                    stream * 2048 + f0 + j * kUpSubtile, full + s);
    };
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kUpStages; ++s) {
            common::cta_mbarrier_init(full + s, 1);
            drained[s] = 0;
        }
        common::cta_mbarrier_fence_init();
    }
    // Small CTAs have as few as 32 threads.
    for (int i = tid; i < 64; i += blockDim.x) {
        const int stream = i >> 4, chunk = i & 15;
        *reinterpret_cast<uint4*>(scales + stream * kUpFeatures + chunk * 8) =
            common::load_ldg<uint4>(a.row_scales + stream * 2048 + f0 + chunk * 8);
    }
    if (kPlanes)
        for (int code = tid; code < 128; code += blockDim.x) {
            const float step =
                __fmul_rn(common::decode_e4m3(std::uint8_t(code >= 1 && code <= 126 ? code : 1)), a.plane_scale);
            steps[code] = make_float2(step, __frcp_rn(step));
        }
    __syncthreads();
    // The weights are constant: the first stage goes out before the grid waits. The other
    // stages and z follow u, which the first MMA needs, so that u is not queued behind them.
    if (tid == 0 && active > 0) issue_weights(0);
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();

    const int tw = t0 + warp * 16; // first token of the warp
    if (warp >= active) {
        // Rows past the slab: zero planes up to the padded row count.
        if (kPlanes) {
            const int t = tw + (lane >> 1), half = lane & 1, row = a.row0 + t;
            if (row < a.rows_padded) {
                auto* codes = a.plane_codes + std::int64_t(row) * 1024 + f0 / 2 + half * 32;
                reinterpret_cast<uint4*>(codes)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(codes)[1] = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<std::uint32_t*>(
                    a.plane_scales + common::nvfp4_scale_byte_offset(row, f0 / 16 + half * 4, 2048)) = 0U;
            }
        }
        return;
    }

    // u as A fragments: rows g and g + 8 of the warp's 16 tokens. In fragment order, the 16 bytes
    // at 64m + 16tig of a row are this thread's words of k-steps 2m and 2m + 1.
    const int ta = tw + g, tb = ta + 8;
    const bool oka = ta < a.tokens, okb = tb < a.tokens;
    unsigned ua[8][4];
    {
        const auto* ra = a.u_codes + std::int64_t(ta) * 256 + tig * 16;
        const auto* rb = a.u_codes + std::int64_t(tb) * 256 + tig * 16;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint4 x = oka ? common::load_ldg<uint4>(ra + m * 64) : make_uint4(0, 0, 0, 0);
            const uint4 y = okb ? common::load_ldg<uint4>(rb + m * 64) : make_uint4(0, 0, 0, 0);
            ua[2 * m][0]     = x.x;
            ua[2 * m][2]     = x.y;
            ua[2 * m + 1][0] = x.z;
            ua[2 * m + 1][2] = x.w;
            ua[2 * m][1]     = y.x;
            ua[2 * m][3]     = y.y;
            ua[2 * m + 1][1] = y.z;
            ua[2 * m + 1][3] = y.w;
        }
    }
    // us folds the tanh half-angle; zs the 1/4 mix (the sigmoid's 1/2 is applied at the end).
    const float us[2]{oka ? .5F * a.u_scales[ta] : 0.F, okb ? .5F * a.u_scales[tb] : 0.F};
    float zs[2][4];
    {
        const float4 za = oka ? common::load_ldg<float4>(a.z_scales + ta * 4) : make_float4(0.F, 0.F, 0.F, 0.F);
        const float4 zb = okb ? common::load_ldg<float4>(a.z_scales + tb * 4) : make_float4(0.F, 0.F, 0.F, 0.F);
        zs[0][0] = .25F * za.x;
        zs[0][1] = .25F * za.y;
        zs[0][2] = .25F * za.z;
        zs[0][3] = .25F * za.w;
        zs[1][0] = .25F * zb.x;
        zs[1][1] = .25F * zb.y;
        zs[1][2] = .25F * zb.z;
        zs[1][3] = .25F * zb.w;
    }

    // z of the warp for subtiles 2p, 2p+1 in slot p % 2: token rows of 128 bytes, 16-byte chunk
    // (s, half) XOR-swizzled by token % 8. A pair is requested two subtiles before its use.
    auto* zw = zbase + warp * kUpZBytes;
    const auto issue_z = [&](int p) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int q = lane + 32 * n, t = q >> 3, chunk = q & 7;
            auto* target = zw + (p & 1) * 2048 + t * 128 + ((chunk ^ (t & 7)) << 4);
            if (tw + t < a.tokens)
                common::cp_async<16, Cache::cg>(target, a.z_codes + std::int64_t(tw + t) * 8192 +
                                                            (chunk >> 1) * 2048 + f0 + p * 32 + (chunk & 1) * 16);
            else
                *reinterpret_cast<uint4*>(target) = make_uint4(0, 0, 0, 0);
        }
        common::cp_commit();
    };
    if (tid == 0)
#pragma unroll
        for (int j = 1; j < kUpStages; ++j) issue_weights(j);

    // Two warp groups (two warps of each per scheduler) take turns on the tensor cores: group 1
    // runs subtile j while group 0 does the gates of j, then group 0 runs j + 1. Named barrier 1
    // marks "group 0 done with the MMA of j", barrier 2 "group 1 done with j".
    const int group      = (warp >> 2) & 1;
    const bool alternate = active > 4;
    const unsigned turn  = 32U * unsigned(active);
    const int b = tig >> 1, c = tig & 1; // transpose roles: token half and feature half
    std::uint32_t kc0 = 0, kc1 = 0, kc2 = 0, kc3 = 0, kept_scales = 0;
#pragma unroll 1
    for (int j = 0; j < kUpSubtiles; ++j) {
        const int s = j % kUpStages;
        common::cta_mbarrier_wait(full + s, (j / kUpStages) & 1);
        if (alternate) {
            if (group == 1) {
                asm volatile("bar.sync 1, %0;" ::"r"(turn) : "memory");
                if (j == 0) issue_z(0);
            } else if (j > 0) {
                asm volatile("bar.sync 2, %0;" ::"r"(turn) : "memory");
                // Both groups are past the MMA of subtile j - 1: its stage can be refilled.
                if (tid == 0 && j + kUpStages - 1 < kUpSubtiles) issue_weights(j + kUpStages - 1);
            }
        }
        const auto* stage = shared + s * kUpStageBytes;
        float acc[2][4][4]{};
        // B fragments of (k-step, q) are loaded one half-step ahead of their MMAs.
        const auto load_b = [&](unsigned (&bf)[4][2], int ks, int q) {
            const int kh = ks >> 2, mi = lane >> 3, n = lane & 7;
            const int chunk = (ks & 3) * 2 + (mi & 1);
#pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int stream = 2 * sp + (mi >> 1);
                common::ldmatrix_x4(bf[2 * sp][0], bf[2 * sp][1], bf[2 * sp + 1][0], bf[2 * sp + 1][1],
                                    common::smem_addr(stage + kh * 8192 + stream * 2048 + (8 * q + n) * 128 +
                                                      ((chunk ^ n) << 4)));
            }
        };
        unsigned b0[4][2], b1[4][2];
        load_b(b0, 0, 0);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            load_b(b1, ks, 1);
#pragma unroll
            for (int st = 0; st < 4; ++st) up_mma(acc[0][st], ua[ks], b0[st][0], b0[st][1]);
            if (ks < 7) load_b(b0, ks + 1, 0);
#pragma unroll
            for (int st = 0; st < 4; ++st) up_mma(acc[1][st], ua[ks], b1[st][0], b1[st][1]);
        }
        if (alternate) {
            if (group == 0)
                asm volatile("bar.arrive 1, %0;" ::"r"(turn) : "memory");
            else if (j + 1 < kUpSubtiles)
                asm volatile("bar.arrive 2, %0;" ::"r"(turn) : "memory");
        }
        if (j == 0 && !(alternate && group == 1)) issue_z(0);
        __syncwarp();
        if (!alternate && lane == 0) {
            unsigned before;
            asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;"
                         : "=r"(before)
                         : "r"(common::smem_addr(drained + s))
                         : "memory");
            // The counter only grows: use u of a stage is drained at (u + 1) * active arrivals.
            if (int(before) == (j / kUpStages + 1) * active - 1 && j + kUpStages < kUpSubtiles)
                issue_weights(j + kUpStages);
        }
        const int jsub = j & 1;
        if (jsub == 0) {
            // Pairs in flight: pair j/2 + 1 may stay pending except around the first and last.
            if (j == 0 || j == kUpSubtiles - 2)
                common::cp_wait<0>();
            else
                common::cp_wait<1>();
            __syncwarp();
        }
        const auto* zp = zw + ((j >> 1) & 1) * 2048;

        // Gate: thread holds tokens g, g + 8 (T) and features 16j + 8q + 2tig + {0, 1}.
        std::uint32_t word[2][2]; // [T][q]
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            float wsv[4][2];
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const std::uint32_t bits = *reinterpret_cast<const std::uint32_t*>(
                    scales + st * kUpFeatures + j * kUpSubtile + 8 * q + 2 * tig);
                wsv[st][0] = __uint_as_float(bits << 16);
                wsv[st][1] = __uint_as_float(bits & 0xFFFF0000U);
            }
#pragma unroll
            for (int T = 0; T < 2; ++T) {
                const int t = g + 8 * T;
                float term[4][2];
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const std::uint16_t zz = *reinterpret_cast<const std::uint16_t*>(
                        zp + t * 128 + ((((st << 1) | jsub) ^ (t & 7)) << 4) + 8 * q + 2 * tig);
                    const float2 zv = common::fp8_code2_to_float2(zz);
                    const float zf[2]{zv.x, zv.y};
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float th;
                        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(acc[q][st][2 * T + e] * wsv[st][e] * us[T]));
                        // sigmoid(x) = (1 + tanh(x/2)) / 2; the halves and the 1/4 mix are in the scales.
                        const float p = zf[e] * zs[T][st];
                        term[st][e]   = fmaf(th, p, p);
                    }
                }
                const float x0 = (term[0][0] + term[2][0]) + (term[1][0] + term[3][0]);
                const float x1 = (term[0][1] + term[2][1]) + (term[1][1] + term[3][1]);
                word[T][q] = common::pack_bf16x2(.5F * x0, .5F * x1);
            }
        }
        // Pair 1 goes to the free slot; pair (j + 3) / 2 replaces the pair finished at odd j.
        if (j == 0)
            issue_z(1);
        else if (jsub == 1 && j + 3 < kUpSubtiles) {
            __syncwarp();
            issue_z((j + 3) >> 1);
        }

        // Quad transpose: lane (b, c) gathers token g + 8b, features 8c..8c+7 of the subtile.
        std::uint32_t v[4];
        {
            const std::uint32_t keep0 = b ? word[1][0] : word[0][0], keep1 = b ? word[1][1] : word[0][1];
            const std::uint32_t send0 = b ? word[0][0] : word[1][0], send1 = b ? word[0][1] : word[1][1];
            const std::uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFU, send0, 2);
            const std::uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFU, send1, 2);
            const std::uint32_t own = c ? keep1 : keep0, mate = c ? r1 : r0;
            const std::uint32_t own_out = c ? keep0 : keep1, mate_out = c ? r0 : r1;
            const std::uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFU, own_out, 1);
            const std::uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFU, mate_out, 1);
            // val[i ^ lane bits] by source lane: own (tig), s0 (tig ^ 1), mate (tig ^ 2), s1 (tig ^ 3).
            std::uint32_t p0 = c ? s0 : own, p1 = c ? own : s0, p2 = c ? s1 : mate, p3 = c ? mate : s1;
            v[0] = b ? p2 : p0;
            v[1] = b ? p3 : p1;
            v[2] = b ? p0 : p2;
            v[3] = b ? p1 : p3;
        }
        const uint4 words = make_uint4(v[0], v[1], v[2], v[3]);
        const int t       = tw + g + 8 * b;
        if (kX && t < a.tokens)
            *reinterpret_cast<uint4*>(a.x + std::int64_t(t) * 2048 + f0 + j * kUpSubtile + c * 8) = words;
        if (kPlanes) {
            std::uint32_t codes;
            std::uint8_t scale;
            quantize_plane_part(words, a.plane_scale, steps, codes, scale);
            const int row = a.row0 + t;
            const bool in = row < a.rows;
            const int jm = j & 3;
            const std::uint32_t kept = in ? codes : 0U;
            kc0 = jm == 0 ? kept : kc0;
            kc1 = jm == 1 ? kept : kc1;
            kc2 = jm == 2 ? kept : kc2;
            kc3 = jm == 3 ? kept : kc3;
            kept_scales |= std::uint32_t(in ? scale : 0) << (8 * jm);
            if (jm == 3) {
                // Four subtiles make 32 code bytes and four scale bytes of the row: lane c = 0
                // stores code words 0-3 and the scales, lane c = 1 code words 4-7.
                const std::uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFU, c ? kc0 : kc2, 1);
                const std::uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFU, c ? kc1 : kc3, 1);
                const uint4 out = c ? make_uint4(r0, kc2, r1, kc3) : make_uint4(kc0, r0, kc1, r1);
                if (row < a.rows_padded) {
                    const int feature = f0 + (j - 3) * kUpSubtile;
                    *reinterpret_cast<uint4*>(a.plane_codes + std::int64_t(row) * 1024 + feature / 2 + c * 16) = out;
                    if (c == 0)
                        *reinterpret_cast<std::uint32_t*>(
                            a.plane_scales + common::nvfp4_scale_byte_offset(row, feature / 16, 2048)) = kept_scales;
                }
                kept_scales = 0;
            }
        }
    }
}

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
