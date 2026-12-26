// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/gated_residual/mix/fp8/dgx_spark/packed_residual.cuh"
#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {

struct CombineEncodeArgs {
    const std::uint8_t* residual;   // token slots of kSlotBytes
    std::uint8_t* updated;          // token slots; may equal residual
    const __nv_bfloat16* block;     // [tokens][2048]
    const float* previous;          // [tokens][4]; null for unit coefficients
    const __nv_bfloat16* gain;      // norm weight [4][2048]
    const __nv_bfloat16* injection; // [4][8192]; null without next
    float* next;                    // [tokens][4]
    std::uint8_t* codes;            // E4M3 z [tokens][8192]
    float* scales;                  // z scale [tokens][4]
    float epsilon;
    int tokens;
};

__device__ __forceinline__ float bf16_low(std::uint32_t word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float bf16_high(std::uint32_t word) { return __uint_as_float(word & 0xFFFF0000U); }

// Value i of 16 BF16 words held in two uint4.
__device__ __forceinline__ float bf16_at(const uint4 (&w)[2], int i) {
    const std::uint32_t word = (&w[i >> 3].x)[(i >> 1) & 3];
    return (i & 1) ? bf16_high(word) : bf16_low(word);
}

// Sums (or maxima) of four values over a warp; lane l returns the total of value l / 8.
template <bool Max>
__device__ __forceinline__ float warp_reduce4(float x0, float x1, float x2, float x3) {
    const auto op   = [](float a, float b) { return Max ? fmaxf(a, b) : a + b; };
    const int lane  = threadIdx.x & 31;
    const bool high = lane & 16, odd = lane & 8;
    const float y0  = op(high ? x2 : x0, __shfl_xor_sync(0xFFFFFFFFU, high ? x0 : x2, 16));
    const float y1  = op(high ? x3 : x1, __shfl_xor_sync(0xFFFFFFFFU, high ? x1 : x3, 16));
    float z         = op(odd ? y1 : y0, __shfl_xor_sync(0xFFFFFFFFU, odd ? y0 : y1, 8));
    z               = op(z, __shfl_xor_sync(0xFFFFFFFFU, z, 4));
    z               = op(z, __shfl_xor_sync(0xFFFFFFFFU, z, 2));
    return op(z, __shfl_xor_sync(0xFFFFFFFFU, z, 1));
}

// Shared stage of the next token's slot bytes and previous coefficients, filled by bulk copies.
// It stays small so the L1 cache keeps the norm gains and injection rows (80 KiB) of every token.
template <int InBits>
struct CombineStage {
    static constexpr int kSlot     = SlotCodec<InBits>::kBytes;
    static constexpr int kPrevious = (kSlot + 127) / 128 * 128;
    static constexpr int kBytes    = kPrevious + 128;
    static constexpr int kStages   = 1;
    static constexpr int kShared   = kStages * kBytes + 64;
};

// A persistent CTA of 128 threads walks tokens; thread t owns features [16t, 16t+16) of all four
// streams, so it reads its block words once and every reduction is a single pass over four
// warps. The next token's slot is in flight in shared memory and its block words in registers.
template <bool Unit, bool Inject, int InBits, int OutBits>
__global__ __launch_bounds__(kSlotThreads, 3) void combine_encode(CombineEncodeArgs a) {
    constexpr int H = 2048;
    using In    = SlotCodec<InBits>;
    using Out   = SlotCodec<OutBits>;
    using Stage = CombineStage<InBits>;
    extern __shared__ __align__(128) unsigned char ring[];
    auto* full    = reinterpret_cast<std::uint64_t*>(ring + Stage::kStages * Stage::kBytes);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d0  = tid * kThreadValues;
    __shared__ float4 sums[2][4], maxima[4], dots[4];
    const auto first = common::l2_streaming_policy();
    const auto last  = common::l2_retained_policy();

    const auto fetch = [&](int token, int stage) {
        auto* base = ring + stage * Stage::kBytes;
        common::cta_mbarrier_arrive_expect_tx(full + stage, Stage::kSlot + (Unit ? 0 : 16));
        bulk_load(base, a.residual + std::int64_t(token) * kSlotBytes, Stage::kSlot, full + stage, first);
        if constexpr (!Unit) bulk_load(base + Stage::kPrevious, a.previous + std::int64_t(token) * 4, 16, full + stage, first);
    };
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < Stage::kStages; ++s) common::cta_mbarrier_init(full + s, 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    if (tid == 0)
#pragma unroll
        for (int s = 0; s < Stage::kStages; ++s)
            if (blockIdx.x + s * gridDim.x < a.tokens) fetch(blockIdx.x + s * gridDim.x, s);
    const auto fetch_block = [&](int token, uint4 (&b)[2]) {
        if (token < a.tokens)
#pragma unroll
            for (int h = 0; h < 2; ++h) b[h] = load_hinted(a.block + std::int64_t(token) * H + d0 + h * 8, first);
    };
    uint4 ahead[2];
    fetch_block(blockIdx.x, ahead);

    int it = 0;
    for (int t = blockIdx.x; t < a.tokens; t += gridDim.x, ++it) {
        const int stage = it % Stage::kStages;
        const int p     = it & 1;
        const uint4 block[2]{ahead[0], ahead[1]};
        fetch_block(t + gridDim.x, ahead);
        common::cta_mbarrier_wait(full + stage, (it / Stage::kStages) & 1);
        const auto* base = ring + stage * Stage::kBytes;
        const auto raw   = In::load_shared(base, tid);
        float j[4];
        if constexpr (Unit) {
            j[0] = j[1] = j[2] = j[3] = 1.F;
        } else {
            const float4 q = *reinterpret_cast<const float4*>(base + Stage::kPrevious);
            j[0] = q.x, j[1] = q.y, j[2] = q.z, j[3] = q.w;
        }

        // updated = BF16(residual + j * block), with the double-rounding repair of the BF16
        // combine contract; a power-of-two coefficient keeps the FP32 sum exact.
        float v[4][16], square[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            In::decode(raw, s, v[s]);
            if constexpr (Unit) {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[s][i] = __fadd_rn(v[s][i], bf16_at(block, i));
            } else {
                bool midpoint = false;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[s][i] = __fmaf_rn(j[s], bf16_at(block, i), v[s][i]);
                    midpoint |= (__float_as_uint(v[s][i]) & 0xFFFFU) == 0x8000U;
                }
                if (midpoint && (__float_as_uint(j[s]) & 0x7FFFFFU) != 0) {
                    float r[16];
                    In::decode(raw, s, r);
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        if ((__float_as_uint(v[s][i]) & 0xFFFFU) == 0x8000U)
                            v[s][i] = __bfloat162float(__double2bfloat16(
                                __dadd_rn(double(r[i]), __dmul_rn(double(j[s]), double(bf16_at(block, i))))));
                }
            }
            square[s] = 0.F;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[s][i]   = __bfloat162float(__float2bfloat16_rn(v[s][i]));
                square[s] = fmaf(v[s][i], v[s][i], square[s]);
            }
        }
        Out::store(a.updated + std::int64_t(t) * kSlotBytes, tid, v, first);
        {
            const float total = warp_reduce4<false>(square[0], square[1], square[2], square[3]);
            if ((lane & 7) == 0) reinterpret_cast<float*>(&sums[p][warp])[lane >> 3] = total;
        }
        __syncthreads(); // every thread has read this stage
        if (tid == 0 && t + Stage::kStages * int(gridDim.x) < a.tokens)
            fetch(t + Stage::kStages * gridDim.x, stage);
        float inverse[4];
        {
            const float4 s0 = sums[p][0], s1 = sums[p][1], s2 = sums[p][2], s3 = sums[p][3];
            inverse[0] = rsqrtf((s0.x + s1.x + s2.x + s3.x) * (1.F / H) + a.epsilon);
            inverse[1] = rsqrtf((s0.y + s1.y + s2.y + s3.y) * (1.F / H) + a.epsilon);
            inverse[2] = rsqrtf((s0.z + s1.z + s2.z + s3.z) * (1.F / H) + a.epsilon);
            inverse[3] = rsqrtf((s0.w + s1.w + s2.w + s3.w) * (1.F / H) + a.epsilon);
        }

        // z = BF16(updated * inverse * (1 + gain)) in place of v.
        float maximum[4], dot[4]{};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 gain[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) gain[h] = common::load_ldg<uint4>(a.gain + s * H + d0 + h * 8);
            maximum[s] = 0.F;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[s][i]    = __bfloat162float(__float2bfloat16_rn(v[s][i] * inverse[s] * (1.F + bf16_at(gain, i))));
                maximum[s] = fmaxf(maximum[s], fabsf(v[s][i]));
            }
            if constexpr (Inject) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint4 w[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        w[h] = common::load_ldg<uint4>(a.injection + n * 8192 + s * H + d0 + h * 8);
#pragma unroll
                    for (int i = 0; i < 16; ++i) dot[n] = fmaf(v[s][i], bf16_at(w, i), dot[n]);
                }
            }
        }
        {
            const float m = warp_reduce4<true>(maximum[0], maximum[1], maximum[2], maximum[3]);
            if ((lane & 7) == 0) reinterpret_cast<float*>(&maxima[warp])[lane >> 3] = m;
            if constexpr (Inject) {
                const float d = warp_reduce4<false>(dot[0], dot[1], dot[2], dot[3]);
                if ((lane & 7) == 0) reinterpret_cast<float*>(&dots[warp])[lane >> 3] = d;
            }
        }
        __syncthreads();
        float mx[4];
        {
            const float4 m0 = maxima[0], m1 = maxima[1], m2 = maxima[2], m3 = maxima[3];
            mx[0] = fmaxf(fmaxf(m0.x, m1.x), fmaxf(m2.x, m3.x));
            mx[1] = fmaxf(fmaxf(m0.y, m1.y), fmaxf(m2.y, m3.y));
            mx[2] = fmaxf(fmaxf(m0.z, m1.z), fmaxf(m2.z, m3.z));
            mx[3] = fmaxf(fmaxf(m0.w, m1.w), fmaxf(m2.w, m3.w));
        }
        if constexpr (Inject) {
            if (tid < 4) {
                const auto* d = reinterpret_cast<const float*>(dots);
                const float b = d[tid] + d[4 + tid] + d[8 + tid] + d[12 + tid];
                a.next[std::int64_t(t) * 4 + tid] = 2.F * common::sigmoid(b * .25F);
            }
        }
        // maxima and dots are rewritten only after the next token's first barrier.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float scale      = mx[s] / 448.F;
            const float multiplier = scale > 0.F ? 1.F / scale : 0.F;
            if (tid == s) a.scales[std::int64_t(t) * 4 + s] = scale;
            std::uint32_t words[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint32_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[s][w * 4] * multiplier, v[s][w * 4 + 1] * multiplier), __NV_SATFINITE, __NV_E4M3);
                const std::uint32_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[s][w * 4 + 2] * multiplier, v[s][w * 4 + 3] * multiplier), __NV_SATFINITE, __NV_E4M3);
                words[w] = lo | (hi << 16);
            }
            store_hinted(a.codes + std::int64_t(t) * kTokenValues + s * H + d0,
                         make_uint4(words[0], words[1], words[2], words[3]), last);
        }
    }
}

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
