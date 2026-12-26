// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
// Fused GatedDeltaNet prefill (conv + recurrence + gated RMSNorm/FP8) for 16x32x128 heads.
// The recurrence fragments follow chunked/chunk_recurrence.cuh and chunked/chunk_prepare.cuh.
#include "ninfer/ops/gdn_prefill_v2.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/workspace.h"
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdlib>

namespace ninfer::ops::detail::gated_delta_net::prefill_v2 {
namespace {

using chunked::ControlChunk;
using chunked::kChunkSize;
using chunked::kNormEps;
using chunked::vector_index;
using rmsnorm::Epilogue;

constexpr int kQkHeads = 16, kValueHeads = 32, kGroup = kValueHeads / kQkHeads;
constexpr int kChannels = 8192, kKeyBase = 2048, kValueBase = 4096, kZWidth = 4096;
constexpr int kRawRows   = kChunkSize + 3;
#ifndef NINFER_GDN_V2_EPILOGUE_WARPS
#define NINFER_GDN_V2_EPILOGUE_WARPS 4
#endif
constexpr int kConsumers = 16, kEpilogueWarps = NINFER_GDN_V2_EPILOGUE_WARPS;
constexpr int kRowsPerEpilogue = kChunkSize / kEpilogueWarps;
constexpr int kControlWarps = 3, kQkBuffers = 2;
constexpr int kRecThreads = (kConsumers + 1 + kEpilogueWarps + kControlWarps) * 32;
constexpr int kXRing = 2;
constexpr int kStages = 2, kRing = 3, kLag = 2;
constexpr int kVPad = kStateDim + 8, kXPad = kStateDim + 8;
static_assert(kRing == kLag + 1);

struct Params {
    const __nv_bfloat16* qkv;
    const __nv_bfloat16* z;
    const __nv_bfloat16* conv_weight;
    const __nv_bfloat16* conv_in;
    const std::int64_t* conv_in_offset;
    __nv_bfloat16* conv_out;
    const std::int64_t* conv_out_offset;
    const float* g;
    const float* beta;
    const void* state_in;
    const std::int64_t* state_in_offset;
    void* state_out;
    const std::int64_t* state_out_offset;
    const __nv_bfloat16* norm_weight;
    float eps;
    float scale;
    int tokens;
    unsigned* amax;
    unsigned* counter;
    std::uint8_t* codes;
    float* scales;
};

__host__ __device__ inline int chunks_of(int tokens) {
    return (tokens + kChunkSize - 1) / kChunkSize;
}

template <class T>
__device__ __forceinline__ T* rebase(T* base, const std::int64_t* byte_offset) {
    if (!byte_offset) return base;
    using Byte = std::conditional_t<std::is_const_v<T>, const char, char>;
    return reinterpret_cast<T*>(reinterpret_cast<Byte*>(base) + *byte_offset);
}

__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }

// SiLU through ex2.approx + approximate division (a few ulp from x / (1 + expf(-x))); the
// precise form dominated the kernel's instruction count.
__device__ __forceinline__ float silu_fast(float x) {
    return __fdividef(x, 1.0F + common::exp2_approx(-x * common::kLog2E));
}

template <Epilogue Gate>
__device__ __forceinline__ float gate_value(float x, float inv, float weight, float z) {
    if constexpr (Gate == Epilogue::SiluGated) return x * inv * weight * silu_fast(z);
    else return rmsnorm::apply_epilogue<Gate>(x, inv, weight, z);
}

// Same FMA order as causal_conv4_silu / the pairs kernel, then BF16 storage rounding.
__device__ __forceinline__ float conv_silu(float w0, float w1, float w2, float w3, float x0,
                                           float x1, float x2, float x3) {
    float c = fmaf(w0, x0, 0.0F);
    c       = fmaf(w1, x1, c);
    c       = fmaf(w2, x2, c);
    c       = fmaf(w3, x3, c);
    return __bfloat162float(__float2bfloat16_rn(silu_fast(c)));
}

__device__ __forceinline__ void conv8(const uint4 (&x)[4], const uint4 (&w)[4], float (&out)[8]) {
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x[0]);
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x[1]);
    const auto* x2 = reinterpret_cast<const __nv_bfloat16*>(&x[2]);
    const auto* x3 = reinterpret_cast<const __nv_bfloat16*>(&x[3]);
    const auto* w0 = reinterpret_cast<const __nv_bfloat16*>(&w[0]);
    const auto* w1 = reinterpret_cast<const __nv_bfloat16*>(&w[1]);
    const auto* w2 = reinterpret_cast<const __nv_bfloat16*>(&w[2]);
    const auto* w3 = reinterpret_cast<const __nv_bfloat16*>(&w[3]);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        out[i] = conv_silu(bf(w0[i]), bf(w1[i]), bf(w2[i]), bf(w3[i]), bf(x0[i]), bf(x1[i]),
                           bf(x2[i]), bf(x3[i]));
}

// Control packet layout of chunked::ControlChunk (tf32 fragment order).
__device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

// ---------------------------------------------------------------------------------------------
// Recurrence: one CTA per value head (all 128 value columns). 1 producer warp streams raw rows.
// 16 consumer warps run the recurrence of chunk c and the Q/K/V convolution of chunk c+1; 3 control
// warps meanwhile build chunk c+1's control packet (register_direct::prepare_kernel math) from that
// Q/K tile; epilogue warps run the gated norm and FP8 encode.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void load_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    common::ldmatrix_x4(a[0], a[1], a[2], a[3],
                        common::smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                           k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_a_t(const __nv_bfloat16* p, int key, int lane,
                                         unsigned (&a)[4]) {
    common::ldmatrix_x4_t(a[0], a[1], a[2], a[3],
                          common::smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8,
                                                             key + ((lane >> 3) & 1) * 8)));
}

__device__ __forceinline__ unsigned transpose_word_v2(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(v) : "r"(pair));
    return v;
}

__device__ __forceinline__ unsigned transposed_pair_v2(float x, float y) {
    return transpose_word_v2(common::pack_bf16x2(x, y));
}

__device__ __forceinline__ void transpose_fp32_v2(float x, float y, unsigned& lo, unsigned& hi) {
    auto a = __float_as_uint(x), b = __float_as_uint(y);
    auto low  = transpose_word_v2(__byte_perm(a, b, 0x5410)),
         high = transpose_word_v2(__byte_perm(a, b, 0x7632));
    lo        = __byte_perm(low, high, 0x5410);
    hi        = __byte_perm(low, high, 0x7632);
}

__device__ __forceinline__ void warp_product_v2(float (&c)[4], const float (&v)[4],
                                                const float* matrix, int lane) {
    unsigned b[4];
    transpose_fp32_v2(v[0], v[1], b[0], b[1]);
    transpose_fp32_v2(v[2], v[3], b[2], b[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 a = common::load_vec<uint4>(matrix + (k * 32 + lane) * 4);
        common::mma_tf32_bits(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, b[2 * k], b[2 * k + 1]);
    }
}

struct alignas(256) Stage {
    __nv_bfloat16 raw_qk[kRawRows][2 * kStateDim]; // token start-3+r; Q (128) | K (128)
    __nv_bfloat16 raw_v[kRawRows][kVPad];
    float g[kChunkSize], beta[kChunkSize];
};

struct RecurrenceShared {
    Stage stage[kStages];
    __nv_bfloat16 q[kQkBuffers][kChunkSize * kStateDim];
    __nv_bfloat16 k[kQkBuffers][kChunkSize * kStateDim];
    __nv_bfloat16 x[kXRing][kChunkSize][kXPad];
    float values[kRing][kChunkSize][kStateDim];
    __nv_bfloat16 halo[3][3 * kStateDim]; // conv history rows: Q | K | V
    __nv_bfloat16 weight_qk[4][2 * kStateDim];
    ControlChunk control[kQkBuffers];
    float kk[kChunkSize * kChunkSize], qk_dot[kChunkSize * kChunkSize];
    float lower[kChunkSize * kChunkSize];
    float query_scale[kQkBuffers][kChunkSize], key_scale[kQkBuffers][kChunkSize];
    float gsum[kChunkSize];
    std::uint64_t full[kStages], empty[kStages], qk_full[kQkBuffers], ctl_full[kQkBuffers];
    std::uint64_t x_full[kXRing], x_empty[kXRing];
};

__device__ __forceinline__ void consumer_barrier() {
    asm volatile("bar.sync 1, %0;" ::"n"(kConsumers * 32) : "memory");
}

__device__ __forceinline__ void control_barrier() {
    asm volatile("bar.sync 2, %0;" ::"n"(kControlWarps * 32) : "memory");
}

__device__ __forceinline__ unsigned load_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned load_relaxed(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Encodes this warp's rows of `chunk` once every head has published its per-token maxima.
__device__ __forceinline__ void encode_rows(RecurrenceShared& sm, const Params& p, int chunk,
                                            int head, int row0, int lane) {
    const int start = chunk * kChunkSize;
    unsigned bits[kRowsPerEpilogue]{};
    if (lane == 0) {
        while (load_acquire(p.counter + chunk) < unsigned(kValueHeads * kChunkSize)) {
        }
#pragma unroll
        for (int r = 0; r < kRowsPerEpilogue; ++r)
            if (start + row0 + r < p.tokens) bits[r] = load_relaxed(p.amax + start + row0 + r);
    }
#pragma unroll
    for (int r = 0; r < kRowsPerEpilogue; ++r) {
        bits[r]         = __shfl_sync(0xffffffffU, bits[r], 0);
        const int token = start + row0 + r;
        if (token >= p.tokens) continue;
        const float maximum = __uint_as_float(bits[r]);
        float scale         = maximum / 448.F;
        float inv           = scale > 0.F ? 1.F / scale : 0.F;
        float lift          = 1.F;
        if (isinf(inv)) { // Subnormal scale: encode through a 2^64 lift (rare, approximate).
            lift = 0x1p64F;
            inv  = 1.F / (scale * 0x1p64F);
        }
        if (head == 0 && lane == 0) p.scales[token] = scale;
        const float4 v = common::load_vec<float4>(&sm.values[chunk % kRing][row0 + r][lane * 4]);
        float a = v.x, b = v.y, c = v.z, d = v.w;
        if (lift != 1.F) {
            a *= lift;
            b *= lift;
            c *= lift;
            d *= lift;
        }
        const unsigned lo =
            __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
        const unsigned hi =
            __nv_cvt_float2_to_fp8x2(make_float2(c * inv, d * inv), __NV_SATFINITE, __NV_E4M3);
        common::store_vec(p.codes + static_cast<std::int64_t>(token) * kZWidth + head * kStateDim +
                              lane * 4,
                          lo | (hi << 16));
    }
}

// Gated RMSNorm of four rows per warp, cross-head amax publication and lagged FP8 encode.
template <Epilogue Gate>
__device__ void epilogue_warp(RecurrenceShared& sm, const Params& p, int head, int ew, int lane) {
    const int T = p.tokens, chunks = chunks_of(T);
    const int row0 = ew * kRowsPerEpilogue;
    float wn[4];
    {
        const uint2 nw = common::load_vec<uint2>(p.norm_weight + lane * 4);
        const auto* nb = reinterpret_cast<const __nv_bfloat16*>(&nw);
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = bf(nb[i]);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int start = chunk * kChunkSize, xs = chunk % kXRing;
        uint2 zr[kRowsPerEpilogue];
#pragma unroll
        for (int r = 0; r < kRowsPerEpilogue; ++r) {
            const int token = start + row0 + r;
            zr[r] = token < T ? __ldg(reinterpret_cast<const uint2*>(
                                    p.z + static_cast<std::int64_t>(token) * kZWidth +
                                    head * kStateDim + lane * 4))
                              : make_uint2(0U, 0U);
        }
        common::cta_mbarrier_wait(&sm.x_full[xs], (chunk / kXRing) & 1);
        uint2 xr[kRowsPerEpilogue];
#pragma unroll
        for (int r = 0; r < kRowsPerEpilogue; ++r)
            xr[r] = common::load_vec<uint2>(&sm.x[xs][row0 + r][lane * 4]);
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&sm.x_empty[xs]);
        float mine = 0.F;
#pragma unroll
        for (int r = 0; r < kRowsPerEpilogue; ++r) {
            const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xr[r]);
            const auto* zb = reinterpret_cast<const __nv_bfloat16*>(&zr[r]);
            float sum      = 0.F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf(xb[i]);
                sum           = fmaf(a, a, sum);
            }
            const float inverse = rsqrtf(common::warp_sum(sum) * (1.F / 128.F) + p.eps);
            float v[4], maximum = 0.F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i]    = gate_value<Gate>(bf(xb[i]), inverse, wn[i], bf(zb[i]));
                maximum = fmaxf(maximum, fabsf(v[i]));
            }
            common::store_vec(&sm.values[chunk % kRing][row0 + r][lane * 4],
                              make_float4(v[0], v[1], v[2], v[3]));
            maximum = common::warp_max(maximum);
            if (lane == r) mine = maximum;
        }
        if (lane < kRowsPerEpilogue && start + row0 + lane < T)
            atomicMax(p.amax + start + row0 + lane, __float_as_uint(mine));
        __syncwarp();
        if (lane == 0) {
            __threadfence();
            atomicAdd(p.counter + chunk, unsigned(kRowsPerEpilogue));
        }
        if (chunk >= kLag) encode_rows(sm, p, chunk - kLag, head, row0, lane);
    }
    for (int e = chunks > kLag ? chunks - kLag : 0; e < chunks; ++e)
        encode_rows(sm, p, e, head, row0, lane);
}

// Control warps: register_direct::prepare_kernel's control packet of chunk c from the Q/K tile the
// consumers convolved during chunk c-1, concurrently with the recurrence of chunk c-1.
__device__ void control_warps(RecurrenceShared& sm, const Params& p, int cw, int lane) {
    const int chunks = chunks_of(p.tokens);
    const int ctid   = cw * 32 + lane;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kStages, b = chunk % kQkBuffers;
        common::cta_mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
        common::cta_mbarrier_wait(&sm.qk_full[b], (chunk / kQkBuffers) & 1);
        const auto& st  = sm.stage[slot];
        const auto* qt  = sm.q[b];
        const auto* kt  = sm.k[b];
        const float* qs = sm.query_scale[b];
        const float* ks = sm.key_scale[b];
        auto& ctl       = sm.control[b];
        for (int tile = cw; tile < 4; tile += kControlWarps) {
            const bool query = tile >= 2;
            const int c0     = (tile & 1) * 8;
            const auto* left = query ? qt : kt;
            float acc[4]{};
#pragma unroll
            for (int kk = 0; kk < kStateDim; kk += 16) {
                unsigned af[4], bfr[2];
                common::ldmatrix_x4(
                    af[0], af[1], af[2], af[3],
                    common::smem_addr(left + vector_index(lane & 15, kk + (lane >> 4) * 8)));
                common::ldmatrix_x2(
                    bfr[0], bfr[1],
                    common::smem_addr(kt + vector_index(c0 + (lane & 7), kk + ((lane >> 3) & 1) * 8)));
                common::mma_bf16(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3], bfr[0],
                                 bfr[1]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = c0 + (lane & 3) * 2 + i % 2;
                (query ? sm.qk_dot : sm.kk)[r * kChunkSize + c] =
                    acc[i] * (query ? qs[r] : ks[r]) * ks[c];
            }
        }
        if (cw == kControlWarps - 1 && lane < kChunkSize) {
            const int lt = lane;
            float gate   = st.g[lt];
#pragma unroll
            for (int stride = 1; stride < 16; stride *= 2) {
                const auto prev = __shfl_up_sync(0xffff, gate, stride, 16);
                if (lt >= stride) gate += prev;
            }
            sm.gsum[lt]          = gate;
            const float prefix   = common::exp2_approx(gate * common::kLog2E);
            ctl.prefix[lt]       = prefix;
            ctl.key_prefix[lt]   = prefix * ks[lt];
            ctl.query_prefix[lt] = prefix * qs[lt];
            const auto last      = __shfl_sync(0xffff, gate, 15, 16);
            ctl.suffix[lt]       = common::exp2_approx((last - gate) * common::kLog2E) * ks[lt];
        }
        control_barrier();
        for (int e = ctid; e < kChunkSize * kChunkSize; e += kControlWarps * 32) {
            const int r = e / 16, c = e % 16;
            const float decay =
                r >= c ? common::exp2_approx((sm.gsum[r] - sm.gsum[c]) * common::kLog2E) : 0.F;
            sm.lower[r * 16 + c] = r > c ? st.beta[r] * sm.kk[r * 16 + c] * decay : 0.F;
            ctl.mqk[control_fragment_index(r, c)] = sm.qk_dot[r * 16 + c] * decay;
        }
        control_barrier();
        // Forward substitution, three rows per half-warp. Steps j > row leave v unchanged exactly
        // (v[j] == +0 there), so the uniform loop matches prepare_kernel's j = row..1 loop.
        {
            constexpr int kHalves = kControlWarps * 2, kRowsPer = (kChunkSize + kHalves - 1) / kHalves;
            const int h = ctid / 16, c = lane & 15;
            float v[kRowsPer];
#pragma unroll
            for (int i = 0; i < kRowsPer; ++i) v[i] = float(c == min(h + kHalves * i, kChunkSize - 1));
#pragma unroll
            for (int j = kChunkSize - 1; j > 0; --j) {
                const float l = sm.lower[j * 16 + c];
#pragma unroll
                for (int i = 0; i < kRowsPer; ++i) {
                    const float coeff = __shfl_sync(0xffffffffU, v[i], j, 16);
                    v[i]              = fmaf(-coeff, l, v[i]);
                }
            }
            const float bc = st.beta[c];
#pragma unroll
            for (int i = 0; i < kRowsPer; ++i) {
                const int r = h + kHalves * i;
                if (r < kChunkSize) ctl.solve[control_fragment_index(r, c)] = v[i] * bc;
            }
        }
        __syncwarp();
        if (!lane) {
            common::cta_mbarrier_arrive(&sm.ctl_full[b]);
            common::cta_mbarrier_arrive(&sm.empty[slot]);
        }
    }
}

// Q/K convolution + L2 norm (power-of-two part applied to the stored rows) of `chunk` into tile
// chunk % kQkBuffers, and the V convolution of this thread's accumulator coordinates (BF16 pairs).
__device__ __forceinline__ void convolve_chunk(RecurrenceShared& sm, const Params& p, int chunk,
                                               int warp, int lane, int col, const unsigned (&wv)[4],
                                               unsigned (&vpack)[2]) {
    const int T = p.tokens, g = lane / 4;
    const int slot = chunk % kStages, b = chunk % kQkBuffers, start = chunk * kChunkSize;
    common::cta_mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
    const auto& st   = sm.stage[slot];
    const bool first = chunk == 0;
    {
        const int row = warp, c = lane * 8;
        uint4 out     = make_uint4(0U, 0U, 0U, 0U);
        float o[8]{};
        if (start + row < T) {
            uint4 x[4], w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = row + j;
                x[j] = (first && rr < 3) ? common::load_vec<uint4>(&sm.halo[rr][c])
                                         : common::load_vec<uint4>(&st.raw_qk[rr][c]);
                w[j] = common::load_vec<uint4>(&sm.weight_qk[j][c]);
            }
            conv8(x, w, o);
        }
        float ss = 0.F;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(o[i], o[i], ss);
        ss             = common::warp_sum<16>(ss);
        const float iv = rsqrtf(ss + kNormEps);
        const float p2 = __uint_as_float(__float_as_uint(iv) & 0x7f800000U);
        if ((lane & 15) == 0)
            (lane < 16 ? sm.query_scale[b] : sm.key_scale[b])[row] =
                __uint_as_float((__float_as_uint(iv) & 0x007fffffU) | 0x3f800000U);
        auto* ow = reinterpret_cast<unsigned*>(&out);
#pragma unroll
        for (int i = 0; i < 4; ++i) ow[i] = common::pack_bf16x2(o[2 * i] * p2, o[2 * i + 1] * p2);
        common::store_vec((lane < 16 ? sm.q[b] : sm.k[b]) + vector_index(row, (lane & 15) * 8), out);
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = g + 8 * half;
        float a0 = 0.F, a1 = 0.F;
        if (start + row < T) {
            float c0 = 0.F, c1 = 0.F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = row + j;
                const unsigned xw =
                    (first && rr < 3)
                        ? *reinterpret_cast<const unsigned*>(&sm.halo[rr][2 * kStateDim + col])
                        : *reinterpret_cast<const unsigned*>(&st.raw_v[rr][col]);
                const auto xp = *reinterpret_cast<const __nv_bfloat162*>(&xw);
                const auto wp = *reinterpret_cast<const __nv_bfloat162*>(&wv[j]);
                if (j == 0) {
                    c0 = fmaf(__low2float(wp), __low2float(xp), 0.0F);
                    c1 = fmaf(__high2float(wp), __high2float(xp), 0.0F);
                } else {
                    c0 = fmaf(__low2float(wp), __low2float(xp), c0);
                    c1 = fmaf(__high2float(wp), __high2float(xp), c1);
                }
            }
            a0 = silu_fast(c0);
            a1 = silu_fast(c1);
        }
        vpack[half] = common::pack_bf16x2(a0, a1);
    }
    __syncwarp();
    if (!lane) {
        common::cta_mbarrier_arrive(&sm.empty[slot]);
        common::cta_mbarrier_arrive(&sm.qk_full[b]);
    }
}

template <class StateT, Epilogue Gate>
__device__ __forceinline__ void consume(RecurrenceShared& sm, const Params& p, int head, int warp,
                                        int lane) {
    const int g = lane / 4, t = lane & 3;
    const int T = p.tokens, chunks = chunks_of(T);
    const auto* state_in =
        rebase(static_cast<const StateT*>(p.state_in), p.state_in_offset) +
        static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    auto* state_out = rebase(static_cast<StateT*>(p.state_out), p.state_out_offset) +
                      static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const int col = warp * 8 + 2 * t;

    float state[kStateDim / 16][4];
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int key = mi * 16 + g;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state[mi][i] =
                common::load_state_scalar(state_in + (col + i % 2) * kStateDim + key + i / 2 * 8);
    }
    unsigned wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wv[j] = *reinterpret_cast<const unsigned*>(p.conv_weight + j * kChannels + kValueBase +
                                                   head * kStateDim + col);
    unsigned vcur[2];
    convolve_chunk(sm, p, 0, warp, lane, col, wv, vcur);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int b = chunk % kQkBuffers;
        unsigned vnext[2]{};
        if (chunk + 1 < chunks) convolve_chunk(sm, p, chunk + 1, warp, lane, col, wv, vnext);
        common::cta_mbarrier_wait(&sm.ctl_full[b], (chunk / kQkBuffers) & 1);
        const auto* qt  = sm.q[b];
        const auto* kt  = sm.k[b];
        const auto& ctl = sm.control[b];
        float vv[4];
        {
            const auto v0 = *reinterpret_cast<const __nv_bfloat162*>(&vcur[0]);
            const auto v1 = *reinterpret_cast<const __nv_bfloat162*>(&vcur[1]);
            vv[0] = __low2float(v0);
            vv[1] = __high2float(v0);
            vv[2] = __low2float(v1);
            vv[3] = __high2float(v1);
        }
        float prediction[4]{}, history[4]{};
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            const int key = mi * 16;
            unsigned kf[4], qf[4];
            load_a(kt, key, lane, kf);
            load_a(qt, key, lane, qf);
            const auto& s     = state[mi];
            const unsigned b0 = transposed_pair_v2(s[0], s[1]), b1 = transposed_pair_v2(s[2], s[3]);
            common::mma_bf16(prediction[0], prediction[1], prediction[2], prediction[3], kf[0],
                             kf[1], kf[2], kf[3], b0, b1);
            common::mma_bf16(history[0], history[1], history[2], history[3], qf[0], qf[1], qf[2],
                             qf[3], b0, b1);
        }
        float r[4]{vv[0] - ctl.key_prefix[g] * prediction[0], vv[1] - ctl.key_prefix[g] * prediction[1],
                   vv[2] - ctl.key_prefix[g + 8] * prediction[2],
                   vv[3] - ctl.key_prefix[g + 8] * prediction[3]};
        float delta[4]{};
        warp_product_v2(delta, r, ctl.solve, lane);
        history[0] *= ctl.query_prefix[g];
        history[1] *= ctl.query_prefix[g];
        history[2] *= ctl.query_prefix[g + 8];
        history[3] *= ctl.query_prefix[g + 8];
        warp_product_v2(history, delta, ctl.mqk, lane);
        const int xs = chunk % kXRing;
        if (chunk >= kXRing) common::cta_mbarrier_wait(&sm.x_empty[xs], ((chunk / kXRing) - 1) & 1);
        common::store_vec(&sm.x[xs][g][col], __floats2bfloat162_rn(history[0] * p.scale, history[1] * p.scale));
        common::store_vec(&sm.x[xs][g + 8][col],
                          __floats2bfloat162_rn(history[2] * p.scale, history[3] * p.scale));
        const unsigned d0 = transposed_pair_v2(delta[0] * ctl.suffix[g], delta[1] * ctl.suffix[g]);
        const unsigned d1 =
            transposed_pair_v2(delta[2] * ctl.suffix[g + 8], delta[3] * ctl.suffix[g + 8]);
        const float decay = ctl.prefix[kChunkSize - 1];
#pragma unroll
        for (int mi = 0; mi < kStateDim / 16; ++mi) {
            auto& s = state[mi];
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] *= decay;
            unsigned af[4];
            load_a_t(kt, mi * 16, lane, af);
            common::mma_bf16(s[0], s[1], s[2], s[3], af[0], af[1], af[2], af[3], d0, d1);
        }
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&sm.x_full[xs]);
        vcur[0] = vnext[0];
        vcur[1] = vnext[1];
        // Tile b is overwritten by the convolution of chunk + 2 in the next iteration.
        consumer_barrier();
    }
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            common::store_state_scalar(state_out + (col + i % 2) * kStateDim + mi * 16 + g + i / 2 * 8,
                                       state[mi][i]);
    }
}

template <class StateT, Epilogue Gate>
__global__ __launch_bounds__(kRecThreads, 1) void recurrence_kernel(Params p) {
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm       = *reinterpret_cast<RecurrenceShared*>(backing);
    const int tid  = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int head = blockIdx.x, qh = head / kGroup;
    const int T = p.tokens, chunks = chunks_of(T);
    {
        const auto* history = rebase(p.conv_in, p.conv_in_offset);
        for (int i = tid; i < 3 * (3 * kStateDim / 2); i += kRecThreads) {
            const int r = i / (3 * kStateDim / 2), c = (i % (3 * kStateDim / 2)) * 2;
            const int ch = c < kStateDim       ? qh * kStateDim + c
                           : c < 2 * kStateDim ? kKeyBase + qh * kStateDim + (c - kStateDim)
                                               : kValueBase + head * kStateDim + (c - 2 * kStateDim);
            *reinterpret_cast<unsigned*>(&sm.halo[r][c]) =
                *reinterpret_cast<const unsigned*>(history + r * kChannels + ch);
        }
        for (int i = tid; i < 4 * kStateDim; i += kRecThreads) {
            const int j = i / kStateDim, c = (i % kStateDim) * 2;
            const int ch = c < kStateDim ? qh * kStateDim + c : kKeyBase + qh * kStateDim + (c - kStateDim);
            *reinterpret_cast<unsigned*>(&sm.weight_qk[j][c]) =
                *reinterpret_cast<const unsigned*>(p.conv_weight + j * kChannels + ch);
        }
    }
    if (!tid) {
        for (int j = 0; j < kStages; ++j) {
            common::cta_mbarrier_init(&sm.full[j], 32);
            common::cta_mbarrier_init(&sm.empty[j], kConsumers + kControlWarps);
        }
        for (int j = 0; j < kQkBuffers; ++j) {
            common::cta_mbarrier_init(&sm.qk_full[j], kConsumers);
            common::cta_mbarrier_init(&sm.ctl_full[j], kControlWarps);
        }
        for (int j = 0; j < kXRing; ++j) {
            common::cta_mbarrier_init(&sm.x_full[j], kConsumers);
            common::cta_mbarrier_init(&sm.x_empty[j], kEpilogueWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (warp == kConsumers) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kStages;
            if (chunk >= kStages) common::cta_mbarrier_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
            auto& st = sm.stage[slot];
            {
                const int lt = lane & 15, tok = chunk * kChunkSize + lt;
                const bool valid = tok < T;
                const float* src = (lane < 16 ? p.g : p.beta) +
                                   (valid ? static_cast<std::int64_t>(tok) * kValueHeads + head : 0);
                common::cp_async_zfill<4>((lane < 16 ? st.g : st.beta) + lt, src, valid ? 4 : 0);
            }
            const int t0 = chunk * kChunkSize - 3;
            for (int i = lane; i < kRawRows * 48; i += 32) {
                const int r = i / 48, v = i % 48, tok = t0 + r;
                if (tok < 0 || tok >= T) continue;
                const auto* src = p.qkv + static_cast<std::int64_t>(tok) * kChannels;
                if (v < 32) {
                    const int c  = v * 8;
                    const int ch = c < kStateDim ? qh * kStateDim + c : kKeyBase + qh * kStateDim + (c - kStateDim);
                    common::cp_async<16, Cache::cg>(&st.raw_qk[r][c], src + ch);
                } else {
                    const int c = (v - 32) * 8;
                    common::cp_async<16, Cache::cg>(&st.raw_v[r][c], src + kValueBase + head * kStateDim + c);
                }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(
                             common::smem_addr(&sm.full[slot]))
                         : "memory");
        }
    } else if (warp < kConsumers) {
        consume<StateT, Gate>(sm, p, head, warp, lane);
    } else if (warp < kConsumers + 1 + kEpilogueWarps) {
        epilogue_warp<Gate>(sm, p, head, warp - kConsumers - 1, lane);
    } else {
        control_warps(sm, p, warp - kConsumers - 1 - kEpilogueWarps, lane);
    }
}

__global__ void conv_state_kernel(Params p) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kChannels) return;
    const auto* in = rebase(p.conv_in, p.conv_in_offset);
    auto* out      = rebase(p.conv_out, p.conv_out_offset);
    __nv_bfloat16 v[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int idx = p.tokens + s;
        v[s] = idx < 3 ? in[static_cast<std::int64_t>(idx) * kChannels + c]
                       : p.qkv[static_cast<std::int64_t>(idx - 3) * kChannels + c];
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) out[static_cast<std::int64_t>(s) * kChannels + c] = v[s];
}

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }

struct ScratchLayout {
    std::size_t amax, counter, total;
};

ScratchLayout scratch_layout(int tokens) {
    const std::size_t chunks = static_cast<std::size_t>(chunks_of(tokens));
    ScratchLayout l{};
    l.amax    = 0;
    l.counter = align256(l.amax + static_cast<std::size_t>(tokens) * sizeof(unsigned));
    l.total   = align256(l.counter + chunks * sizeof(unsigned));
    return l;
}

template <class StateT, Epilogue Gate>
const void* recurrence_entry() {
    return reinterpret_cast<const void*>(recurrence_kernel<StateT, Gate>);
}

template <class StateT, Epilogue Gate>
void configure() {
    static const bool done = [] {
        CUDA_CHECK(cudaFuncSetAttribute(recurrence_entry<StateT, Gate>(),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(RecurrenceShared))));
        return true;
    }();
    (void)done;
}

template <class StateT, Epilogue Gate>
void launch_recurrence(const Params& p, cudaStream_t stream) {
    configure<StateT, Gate>();
    recurrence_kernel<StateT, Gate>
        <<<kValueHeads, kRecThreads, sizeof(RecurrenceShared), stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

bool co_resident() {
    static const bool ok = [] {
        configure<__nv_bfloat16, Epilogue::SiluGated>();
        int device = 0, sms = 0, blocks = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
            return false;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, recurrence_kernel<__nv_bfloat16, Epilogue::SiluGated>, kRecThreads,
                sizeof(RecurrenceShared)) != cudaSuccess)
            return false;
        return blocks * sms >= kValueHeads;
    }();
    return ok;
}

bool aligned(const void* p, std::uintptr_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

} // namespace
} // namespace ninfer::ops::detail::gated_delta_net::prefill_v2

namespace ninfer::ops {
namespace v2 = detail::gated_delta_net::prefill_v2;

bool gdn_prefill_v2_enabled() { return true; }

bool gdn_prefill_v2_supported(const GdnPrefillV2Operands& o) {
    if (o.tokens <= 0) return false;
    if (o.state_dtype != DType::BF16 && o.state_dtype != DType::FP32) return false;
    if (!v2::aligned(o.qkv, 16) || !v2::aligned(o.z, 16) || !v2::aligned(o.conv_weight, 16) ||
        !v2::aligned(o.norm_weight, 16) || !v2::aligned(o.conv_in, 4) || !v2::aligned(o.conv_out, 2))
        return false;
    return v2::co_resident();
}

std::size_t gdn_prefill_v2_scratch_bytes(std::int32_t tokens) {
    return v2::scratch_layout(tokens).total;
}

namespace {
void launch_prefill_v2(const GdnPrefillV2Operands& o, void* scratch, v2::Params p,
                       cudaStream_t stream) {
    const auto layout = v2::scratch_layout(o.tokens);
    auto* base        = static_cast<unsigned char*>(scratch);
    p.qkv              = static_cast<const __nv_bfloat16*>(o.qkv);
    p.z                = static_cast<const __nv_bfloat16*>(o.z);
    p.conv_weight      = static_cast<const __nv_bfloat16*>(o.conv_weight);
    p.conv_in          = static_cast<const __nv_bfloat16*>(o.conv_in);
    p.conv_in_offset   = o.conv_in_offset;
    p.conv_out         = static_cast<__nv_bfloat16*>(o.conv_out);
    p.conv_out_offset  = o.conv_out_offset;
    p.g                = o.g;
    p.beta             = o.beta;
    p.state_in         = o.state_in;
    p.state_in_offset  = o.state_in_offset;
    p.state_out        = o.state_out;
    p.state_out_offset = o.state_out_offset;
    p.norm_weight      = static_cast<const __nv_bfloat16*>(o.norm_weight);
    p.eps              = o.eps;
    p.scale            = 1.0F / std::sqrt(128.0F);
    p.tokens           = o.tokens;
    p.amax             = reinterpret_cast<unsigned*>(base + layout.amax);
    p.counter          = reinterpret_cast<unsigned*>(base + layout.counter);
    CUDA_CHECK(cudaMemsetAsync(base + layout.amax, 0, layout.total - layout.amax, stream));
    using detail::rmsnorm::Epilogue;
    const bool bf16  = o.state_dtype == DType::BF16;
    const bool sigm  = o.gate == GatedRmsNormGate::Sigmoid;
    if (bf16 && !sigm) v2::launch_recurrence<__nv_bfloat16, Epilogue::SiluGated>(p, stream);
    else if (bf16) v2::launch_recurrence<__nv_bfloat16, Epilogue::SigmoidGated>(p, stream);
    else if (!sigm) v2::launch_recurrence<float, Epilogue::SiluGated>(p, stream);
    else v2::launch_recurrence<float, Epilogue::SigmoidGated>(p, stream);
    v2::conv_state_kernel<<<v2::kChannels / 256, 256, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void gdn_prefill_v2(const GdnPrefillV2Operands& o, void* scratch, std::uint8_t* codes,
                    float* scales, cudaStream_t stream) {
    v2::Params p{};
    p.codes  = codes;
    p.scales = scales;
    launch_prefill_v2(o, scratch, p, stream);
}

} // namespace ninfer::ops
