// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {

// Up projection g = W_up u with the stream gates folded into the block input:
//   block_input[t, d] = BF16(sum_s sigmoid(g[t, s*2048 + d]) * z[t, s, d] / 4),
// where z is the E4M3 normalized input with its per-token stream scale. The gate sigmoid uses
// the hardware tanh. On request the kernel also writes the NVFP4 planes of its BF16 block input.
struct UpGateArgs {
    const std::uint8_t* u_codes;      // [tokens][256]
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

inline constexpr int kUpTokens      = 128;
inline constexpr int kUpFeatures    = 128;
inline constexpr int kUpSubtile     = 16;
inline constexpr int kUpThreads     = 256;
inline constexpr int kUpStages      = 2;
inline constexpr int kUpWeightBytes = 4 * kUpSubtile * 256;
inline constexpr int kUpStageBytes  = kUpWeightBytes + kUpTokens * 4 * kUpSubtile;
inline constexpr int kUpScaleBytes  = 4 * kUpFeatures * 2;
inline constexpr int kUpSharedBytes = kUpStages * kUpStageBytes + kUpScaleBytes;

// Stage row R (0..63) holds the weight row of fragment row r = R % 16 of m-tile i = R / 16.
// Fragment rows 0-7 are streams 0,1 and rows 8-15 streams 2,3, each with feature 4*(r%4) + i
// of the subtile, so a thread's accumulators cover four consecutive features of two streams.
// Rows are 256 bytes with 16-byte chunks XOR-swizzled by R % 8.
__device__ __forceinline__ int up_stage_row_source(int row) {
    const int tile = row >> 4, r = row & 15;
    const int stream  = ((r & 7) >> 2) + ((r >> 3) << 1);
    const int feature = ((r & 3) << 2) + tile;
    return stream * 2048 + feature;
}

__device__ __forceinline__ int up_stage_offset(int row, int chunk) {
    return row * 256 + ((chunk ^ (row & 7)) << 4);
}

// z bytes of a stage: token rows of 64 bytes, stream chunks XOR-swizzled by (token / 2) % 4.
__device__ __forceinline__ int up_z_offset(int token, int stream) {
    return kUpWeightBytes + token * 64 + ((stream ^ ((token >> 1) & 3)) << 4);
}

// NVFP4 activation rule of nvfp4_activation.h for 16 BF16 words.
// Lanes l and l ^ 1 share one 16-value NVFP4 group, lane l holding values 8h..8h+7 with
// h = l % 2. The scale byte is the candidate among E4M3(amax/6)+{0,-1,+1} and
// E4M3(amax/4)+{0,-1,+1} (bytes 1..126, in that order) with the smallest squared error, summed
// as ((values 0-3) + (4-7)) + ((8-11) + (12-15)); a later candidate wins only when strictly
// smaller. Every lane of the warp must call it.
__device__ __forceinline__ void quantize_plane_part(uint4 words, float global, std::uint32_t& codes,
                                                    std::uint8_t& scale) {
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
    float best_error         = 0.F;
    int best                 = 0;
    std::uint32_t best_codes = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int c      = candidates[k];
        const bool valid = c >= 1 && c <= 126;
        const float step = __fmul_rn(common::decode_e4m3(std::uint8_t(valid ? c : 1)), global);
        const float r    = __frcp_rn(step);
        std::uint32_t q;
        asm("{\n"
            ".reg .b8 b0, b1, b2, b3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
            "mov.b32 %0, {b0, b1, b2, b3};\n"
            "}\n"
            : "=r"(q)
            : "f"(__fmul_rn(v[0], r)), "f"(__fmul_rn(v[1], r)), "f"(__fmul_rn(v[2], r)), "f"(__fmul_rn(v[3], r)),
              "f"(__fmul_rn(v[4], r)), "f"(__fmul_rn(v[5], r)), "f"(__fmul_rn(v[6], r)), "f"(__fmul_rn(v[7], r)));
        float e[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 q01 = common::decode_nvfp4_e2m1x2(std::uint8_t(q >> (16 * h)));
            const float2 q23 = common::decode_nvfp4_e2m1x2(std::uint8_t(q >> (16 * h + 8)));
            const float d0 = __fmaf_rn(-q01.x, step, v[4 * h]), d1 = __fmaf_rn(-q01.y, step, v[4 * h + 1]);
            const float d2 = __fmaf_rn(-q23.x, step, v[4 * h + 2]), d3 = __fmaf_rn(-q23.y, step, v[4 * h + 3]);
            e[h] = __fmaf_rn(d3, d3, __fmaf_rn(d2, d2, __fmaf_rn(d1, d1, __fmul_rn(d0, d0))));
        }
        float error = __fadd_rn(e[0], e[1]);
        error       = __fadd_rn(error, __shfl_xor_sync(0xFFFFFFFFU, error, 1));
        if (valid && (best == 0 || error < best_error)) {
            best_error = error;
            best       = c;
            best_codes = q;
        }
    }
    const bool nonzero = maximum > 0.F;
    codes = nonzero ? best_codes : 0U;
    scale = nonzero ? std::uint8_t(best) : std::uint8_t(0);
}

// A CTA owns 128 tokens and 128 features. Each 16-feature subtile stages the 64 weight rows of
// all four streams and the matching E4M3 z bytes of the CTA's tokens in a two-stage cp.async
// ring; warp w owns tokens 16w..16w+15 with u as register B fragments. The weights of the first
// two subtiles are requested before the grid waits for its producers.
__global__ __launch_bounds__(kUpThreads, 2) void up_gate_mix(UpGateArgs a) {
    extern __shared__ __align__(1024) unsigned char shared[];
    auto* row_scales = reinterpret_cast<__nv_bfloat16*>(shared + kUpStages * kUpStageBytes);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int f0 = blockIdx.x * kUpFeatures, t0 = blockIdx.y * kUpTokens;
    const int g = lane >> 2, tig = lane & 3;
    constexpr int Subtiles = kUpFeatures / kUpSubtile;

    const auto issue_weights = [&](int j) {
        auto* stage  = shared + (j % kUpStages) * kUpStageBytes;
        const int fs = f0 + j * kUpSubtile;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int q = tid + n * kUpThreads, row = q >> 4, chunk = q & 15;
            const auto* source = a.weight + std::int64_t(up_stage_row_source(row) + fs) * 256 + chunk * 16;
            common::cp_async<16, Cache::cg>(stage + up_stage_offset(row, chunk), source);
        }
    };
    const auto issue_z = [&](int j) {
        auto* stage  = shared + (j % kUpStages) * kUpStageBytes;
        const int fs = f0 + j * kUpSubtile;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int q = tid + n * kUpThreads, token = q >> 2, stream = q & 3;
            auto* target = stage + up_z_offset(token, stream);
            if (t0 + token < a.tokens)
                common::cp_async<16, Cache::cg>(
                    target, a.z_codes + std::int64_t(t0 + token) * 8192 + stream * 2048 + fs);
            else
                *reinterpret_cast<uint4*>(target) = make_uint4(0, 0, 0, 0);
        }
    };
    issue_weights(0);
    issue_weights(1);
    common::cp_commit();
    if (tid < 64) {
        const int stream = tid >> 4, chunk = tid & 15;
        *reinterpret_cast<uint4*>(row_scales + stream * kUpFeatures + chunk * 8) =
            common::load_ldg<uint4>(a.row_scales + stream * 2048 + f0 + chunk * 8);
    }
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    issue_z(0);
    common::cp_commit();
    issue_z(1);
    common::cp_commit();

    // u as B fragments: n-tile nt holds tokens 16w + 8nt + g.
    unsigned ub[2][8][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int t = t0 + warp * 16 + nt * 8 + g;
        const auto* row = a.u_codes + std::int64_t(t) * 256 + tig * 4;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            ub[nt][ks][0] = t < a.tokens ? common::load_ldg<unsigned>(row + ks * 32) : 0U;
            ub[nt][ks][1] = t < a.tokens ? common::load_ldg<unsigned>(row + ks * 32 + 16) : 0U;
        }
    }
    // Accumulator tokens 16w + 8nt + 2tig + jj; streams lo = g/4 and lo + 2; features fq..fq+3.
    const int lo = g >> 2, fq = (g & 3) * 4;
    float us[2][2], zs[2][2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int t   = t0 + warp * 16 + nt * 8 + 2 * tig + jj;
            const bool ok = t < a.tokens;
            us[nt][jj]     = ok ? .5F * a.u_scales[t] : 0.F;
            zs[nt][jj][0]  = ok ? .25F * a.z_scales[t * 4 + lo] : 0.F;
            zs[nt][jj][1]  = ok ? .25F * a.z_scales[t * 4 + lo + 2] : 0.F;
        }

    for (int j = 0; j < Subtiles; ++j) {
        if (j == 0)
            common::cp_wait<1>();
        else
            common::cp_wait<0>();
        __syncthreads(); // stage j is visible and stage j-1 is free
        if (j >= 1 && j + 1 < Subtiles) {
            issue_weights(j + 1);
            issue_z(j + 1);
            common::cp_commit();
        }

        auto* stage = shared + (j % kUpStages) * kUpStageBytes;
        float acc[4][2][4]{};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            unsigned af[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row   = i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                const int chunk = ks * 2 + (lane >> 4);
                common::ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3],
                                    common::smem_addr(stage + up_stage_offset(row, chunk)));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    common::mma_fp8_e4m3(acc[i][nt][0], acc[i][nt][1], acc[i][nt][2], acc[i][nt][3],
                                         af[i][0], af[i][1], af[i][2], af[i][3], ub[nt][ks][0],
                                         ub[nt][ks][1]);
        }

        const int fl = j * kUpSubtile + fq;
        const uint2 wl = *reinterpret_cast<const uint2*>(row_scales + lo * kUpFeatures + fl);
        const uint2 wh = *reinterpret_cast<const uint2*>(row_scales + (lo + 2) * kUpFeatures + fl);
        const float wsl[4]{__uint_as_float(wl.x << 16), __uint_as_float(wl.x & 0xFFFF0000U),
                           __uint_as_float(wl.y << 16), __uint_as_float(wl.y & 0xFFFF0000U)};
        const float wsh[4]{__uint_as_float(wh.x << 16), __uint_as_float(wh.x & 0xFFFF0000U),
                           __uint_as_float(wh.y << 16), __uint_as_float(wh.y & 0xFFFF0000U)};
        std::uint32_t zl[2][2], zh[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int token = warp * 16 + nt * 8 + 2 * tig + jj;
                zl[nt][jj] = *reinterpret_cast<const std::uint32_t*>(stage + up_z_offset(token, lo) + fq);
                zh[nt][jj] = *reinterpret_cast<const std::uint32_t*>(stage + up_z_offset(token, lo + 2) + fq);
            }
        // The warp's z rows (16 x 64 bytes) now stage its [16 tokens][16 features] BF16 output;
        // lanes 0-15 write n-tile 0 and lanes 16-31 n-tile 1 after the stream halves meet.
        auto* tile = reinterpret_cast<std::uint32_t*>(stage + kUpWeightBytes + warp * 16 * 64);
        __syncwarp();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float part[2][4];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const float2 zl01 = common::fp8_code2_to_float2(std::uint16_t(zl[nt][jj]));
                const float2 zl23 = common::fp8_code2_to_float2(std::uint16_t(zl[nt][jj] >> 16));
                const float2 zh01 = common::fp8_code2_to_float2(std::uint16_t(zh[nt][jj]));
                const float2 zh23 = common::fp8_code2_to_float2(std::uint16_t(zh[nt][jj] >> 16));
                const float zlv[4]{zl01.x, zl01.y, zl23.x, zl23.y};
                const float zhv[4]{zh01.x, zh01.y, zh23.x, zh23.y};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float tl, th;
                    asm("tanh.approx.f32 %0, %1;" : "=f"(tl) : "f"(acc[i][nt][jj] * wsl[i] * us[nt][jj]));
                    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(acc[i][nt][2 + jj] * wsh[i] * us[nt][jj]));
                    // sigmoid(x) = (1 + tanh(x/2)) / 2; the halves and the 1/4 mix are in the scales.
                    const float pl = zlv[i] * zs[nt][jj][0], ph = zhv[i] * zs[nt][jj][1];
                    part[jj][i] = fmaf(tl, pl, pl) + fmaf(th, ph, ph);
                    part[jj][i] += __shfl_xor_sync(0xFFFFFFFFU, part[jj][i], 16);
                }
            }
            if ((lane >> 4) == nt) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int token = nt * 8 + 2 * tig + jj;
                    const std::uint32_t w0 = common::pack_bf16x2(.5F * part[jj][0], .5F * part[jj][1]);
                    const std::uint32_t w1 = common::pack_bf16x2(.5F * part[jj][2], .5F * part[jj][3]);
                    // Row stride 64 bytes; the 32-byte halves alternate with the token pair.
                    *reinterpret_cast<uint2*>(tile + token * 16 + (((token >> 1) & 1) << 3) + fq / 2) =
                        make_uint2(w0, w1);
                }
            }
        }
        __syncwarp();
        // Lanes 2k and 2k+1 finish token k: 16 bytes of x and half of its NVFP4 group.
        const int feature = f0 + j * kUpSubtile;
        {
            const int token = lane >> 1, half = lane & 1;
            const int t     = t0 + warp * 16 + token;
            const uint4 v =
                *reinterpret_cast<const uint4*>(tile + token * 16 + (((token >> 1) & 1) << 3) + half * 4);
            if (a.x && t < a.tokens)
                *reinterpret_cast<uint4*>(a.x + std::int64_t(t) * 2048 + feature + half * 8) = v;
            if (a.plane_codes) {
                std::uint32_t codes;
                std::uint8_t scale;
                quantize_plane_part(v, a.plane_scale, codes, scale);
                const int row_index = a.row0 + t;
                if (row_index < a.rows_padded) {
                    const bool real = row_index < a.rows;
                    *reinterpret_cast<std::uint32_t*>(a.plane_codes + std::int64_t(row_index) * 1024 +
                                                      feature / 2 + half * 4) = real ? codes : 0U;
                    if (half == 0)
                        a.plane_scales[common::nvfp4_scale_byte_offset(row_index, feature / 16, 2048)] =
                            real ? scale : std::uint8_t(0);
                }
            }
        }
    }
}

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
