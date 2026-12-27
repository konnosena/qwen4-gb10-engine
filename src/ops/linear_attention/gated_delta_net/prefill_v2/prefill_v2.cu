// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
// Fused GatedDeltaNet prefill (conv + recurrence + gated RMSNorm/FP8) for 16x32x128 heads.
// 32 value CTAs run the V convolution, the recurrence and the epilogue; 16 key CTAs run the Q/K
// convolution and the control packets and hand them over through a small global ring.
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
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstddef>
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
constexpr int kConsumers = 16, kEpilogueWarps = 4;
constexpr int kRowsPerEpilogue = kChunkSize / kEpilogueWarps;
constexpr int kControlWarps = 3, kQkBuffers = 2;
constexpr int kRecThreads = (kConsumers + 1 + kEpilogueWarps + kControlWarps) * 32;
static_assert(kRecThreads >= (kConsumers + 2 + kGroup * kControlWarps) * 32);
static_assert(kRecThreads >= (kConsumers + 2 + kEpilogueWarps + 2) * 32);
constexpr int kXRing = 2;
constexpr int kStages = 2;
// Value CTA epilogue: z rows arrive through a shared ring, norm warps publish the row maxima,
// encode warps (alternating chunks) wait for all heads and write the FP8 codes.
constexpr int kZRing = 3, kValueRing = 4, kEncodeWarps = 2;
constexpr int kValueStages = 3, kPacketBuffers = 2;
// Packets in flight per key head in the global ring (two for calls under 128 tokens, whose
// scratch is smaller).
constexpr int kMaxSlots = 4;
// g / beta of a chunk live in their own ring, so a raw stage is released right after the
// convolution instead of after the control packet.
constexpr int kGateRing = 4;
constexpr int kVPad = kStateDim + 8, kXPad = kStateDim + 8;

struct Packet;

struct Params {
    const __nv_bfloat16* qkv; // FP8 E4M3 codes when qkv_scale is set
    const __nv_bfloat16* z;   // FP8 E4M3 codes when z_scale is set
    const float* qkv_scale;   // [T][64]: Q heads, K heads, V heads (one scale per 128 channels)
    const float* z_scale;     // [T][32]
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
    Packet* ring;        // [kQkHeads][slots]
    unsigned* ready;     // [kQkHeads][slots]: chunk + 1 of the packet in the slot
    unsigned* consumed;  // [kQkHeads][slots]: value-CTA reads of the slot so far
    int slot_shift;      // log2(slots)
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

__device__ __forceinline__ void conv8f(const float (&x)[4][8], const uint4 (&w)[4], float (&out)[8]) {
    const auto* w0 = reinterpret_cast<const __nv_bfloat16*>(&w[0]);
    const auto* w1 = reinterpret_cast<const __nv_bfloat16*>(&w[1]);
    const auto* w2 = reinterpret_cast<const __nv_bfloat16*>(&w[2]);
    const auto* w3 = reinterpret_cast<const __nv_bfloat16*>(&w[3]);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        out[i] = conv_silu(bf(w0[i]), bf(w1[i]), bf(w2[i]), bf(w3[i]), x[0][i], x[1][i], x[2][i],
                           x[3][i]);
}

// Control packet layout of chunked::ControlChunk (tf32 fragment order).
__device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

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

// Q / K tiles and the control packets of one chunk for both value heads of a key head, as the key
// CTA hands them to the value CTAs through the global ring.
struct alignas(256) Packet {
    __nv_bfloat16 q[kChunkSize * kStateDim];
    __nv_bfloat16 k[kChunkSize * kStateDim];
    ControlChunk control[kGroup];
};

// A value CTA's copy of a packet: the shared Q / K tiles and its own control packet.
struct alignas(256) HeadPacket {
    __nv_bfloat16 q[kChunkSize * kStateDim];
    __nv_bfloat16 k[kChunkSize * kStateDim];
    ControlChunk control;
};
constexpr int kTileBytes = 2 * kChunkSize * kStateDim * 2;
static_assert(offsetof(Packet, control) == kTileBytes && offsetof(HeadPacket, control) == kTileBytes);

struct alignas(256) ValueStage {
    __nv_bfloat16 raw_v[kRawRows][kVPad]; // token start-3+r
    float scale[kRawRows];                // FP8 input: V scale of each raw row
};

struct alignas(256) QkStage {
    __nv_bfloat16 raw_qk[kRawRows][2 * kStateDim]; // token start-3+r; Q (128) | K (128)
    float scale[2][kRawRows];                      // FP8 input: Q / K scale of each raw row
};

// FP8 input rows reuse the BF16 row storage: Q | K codes with a 256-byte pitch, V codes with a
// 144-byte pitch (eight rows of an 8-byte column group fall in distinct banks), z codes packed.
constexpr int kQk8Pitch = 2 * kStateDim, kV8Pitch = kStateDim + 16;
static_assert(kRawRows * kQk8Pitch <= int(sizeof(QkStage::raw_qk)));
static_assert(kRawRows * kV8Pitch <= int(sizeof(ValueStage::raw_v)));

template <class S>
__device__ __forceinline__ auto* bytes_of(S& s) {
    using Byte = std::conditional_t<std::is_const_v<S>, const std::uint8_t, std::uint8_t>;
    return reinterpret_cast<Byte*>(&s);
}

__device__ __forceinline__ float2 fp8x2_to_float2(unsigned pair) {
    const __half2_raw h =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffU), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

struct GatePair {
    float g[kChunkSize][kGroup], beta[kChunkSize][kGroup];
};

struct ValueShared {
    ValueStage stage[kValueStages];
    HeadPacket packet[kPacketBuffers];
    __nv_bfloat16 x[kXRing][kChunkSize][kXPad];
    __nv_bfloat16 zrows[kZRing][kChunkSize][kStateDim];
    float zscale[kZRing][kChunkSize]; // FP8 z: scale of each row
    float values[kValueRing][kChunkSize][kStateDim];
    __nv_bfloat16 halo[3][kStateDim]; // V conv history rows
    std::uint64_t full[kValueStages], empty[kValueStages];
    std::uint64_t packet_full[kPacketBuffers], packet_empty[kPacketBuffers];
    std::uint64_t x_full[kXRing], x_empty[kXRing], z_full[kZRing], z_empty[kZRing];
    std::uint64_t values_full[kValueRing], values_empty[kValueRing];
};

struct KeyShared {
    QkStage stage[kStages];
    GatePair gate[kGateRing];
    Packet packet[kQkBuffers];
    float kk[kGroup][kChunkSize * kChunkSize], qk_dot[kGroup][kChunkSize * kChunkSize];
    float lower[kGroup][kChunkSize * kChunkSize];
    float query_scale[kQkBuffers][kChunkSize], key_scale[kQkBuffers][kChunkSize];
    float gsum[kGroup][kChunkSize];
    __nv_bfloat16 halo[3][2 * kStateDim]; // Q | K conv history rows
    __nv_bfloat16 weight_qk[4][2 * kStateDim];
    std::uint64_t full[kStages], empty[kStages], gate_full[kGateRing], gate_empty[kGateRing];
    std::uint64_t qk_full[kQkBuffers], ctl_full[kQkBuffers], packet_empty[kQkBuffers];
};

constexpr std::size_t kSharedBytes =
    sizeof(ValueShared) > sizeof(KeyShared) ? sizeof(ValueShared) : sizeof(KeyShared);

__device__ __forceinline__ void control_barrier(int group) {
    asm volatile("bar.sync %0, %1;" ::"r"(2 + group), "n"(kControlWarps * 32) : "memory");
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

__device__ __forceinline__ void store_release(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void add_release(unsigned* p, unsigned v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void arrive_on_copies(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(common::smem_addr(barrier))
                 : "memory");
}

// ---------------------------------------------------------------------------------------------
// Value CTA (one per value head): V convolution, recurrence, gated norm and FP8 encode.
// ---------------------------------------------------------------------------------------------

// Gated RMSNorm of four rows per warp and the cross-head amax publication. z arrives through the
// shared ring, so the release that publishes the row maxima never waits for a global load.
template <Epilogue Gate>
__device__ void norm_warp(ValueShared& sm, const Params& p, int nw_index, int lane) {
    const int T = p.tokens, chunks = chunks_of(T);
    const int row0 = nw_index * kRowsPerEpilogue;
    float wn[4];
    {
        const uint2 nw = common::load_vec<uint2>(p.norm_weight + lane * 4);
        const auto* nb = reinterpret_cast<const __nv_bfloat16*>(&nw);
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = bf(nb[i]);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int start = chunk * kChunkSize, xs = chunk % kXRing, zs = chunk % kZRing;
        const int vs = chunk % kValueRing;
        common::cta_mbarrier_wait(&sm.z_full[zs], (chunk / kZRing) & 1);
        common::cta_mbarrier_wait(&sm.x_full[xs], (chunk / kXRing) & 1);
        uint2 xr[kRowsPerEpilogue];
        float zf[kRowsPerEpilogue][4];
#pragma unroll
        for (int r = 0; r < kRowsPerEpilogue; ++r) {
            xr[r] = common::load_vec<uint2>(&sm.x[xs][row0 + r][lane * 4]);
            if (p.z_scale) {
                const unsigned code = common::load_vec<unsigned>(
                    bytes_of(sm.zrows[zs]) + (row0 + r) * kStateDim + lane * 4);
                const float zsc = sm.zscale[zs][row0 + r];
                const float2 a = fp8x2_to_float2(code), b = fp8x2_to_float2(code >> 16);
                zf[r][0] = a.x * zsc;
                zf[r][1] = a.y * zsc;
                zf[r][2] = b.x * zsc;
                zf[r][3] = b.y * zsc;
            } else {
                const uint2 zr  = common::load_vec<uint2>(&sm.zrows[zs][row0 + r][lane * 4]);
                const auto* zb = reinterpret_cast<const __nv_bfloat16*>(&zr);
#pragma unroll
                for (int i = 0; i < 4; ++i) zf[r][i] = bf(zb[i]);
            }
        }
        __syncwarp();
        if (!lane) {
            common::cta_mbarrier_arrive(&sm.x_empty[xs]);
            common::cta_mbarrier_arrive(&sm.z_empty[zs]);
        }
        if (chunk >= kValueRing)
            common::cta_mbarrier_wait(&sm.values_empty[vs], ((chunk / kValueRing) - 1) & 1);
        float mine = 0.F;
#pragma unroll
        for (int r = 0; r < kRowsPerEpilogue; ++r) {
            const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xr[r]);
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
                v[i]    = gate_value<Gate>(bf(xb[i]), inverse, wn[i], zf[r][i]);
                maximum = fmaxf(maximum, fabsf(v[i]));
            }
            common::store_vec(&sm.values[vs][row0 + r][lane * 4], make_float4(v[0], v[1], v[2], v[3]));
            maximum = common::warp_max(maximum);
            if (lane == r) mine = maximum;
        }
        if (lane < kRowsPerEpilogue && start + row0 + lane < T)
            atomicMax(p.amax + start + row0 + lane, __float_as_uint(mine));
        __syncwarp();
        if (lane == 0) {
            add_release(p.counter + chunk, unsigned(kRowsPerEpilogue));
            common::cta_mbarrier_arrive(&sm.values_full[vs]);
        }
    }
}

// FP8 encode of whole chunks (alternating between the encode warps) once every head has
// published its per-token maxima.
__device__ void encode_warp(ValueShared& sm, const Params& p, int head, int ew, int lane) {
    const int T = p.tokens, chunks = chunks_of(T);
    for (int chunk = ew; chunk < chunks; chunk += kEncodeWarps) {
        const int start = chunk * kChunkSize, vs = chunk % kValueRing;
        common::cta_mbarrier_wait(&sm.values_full[vs], (chunk / kValueRing) & 1);
        while (load_acquire(p.counter + chunk) < unsigned(kValueHeads * kChunkSize)) {
        }
        unsigned bits = 0;
        if (lane < kChunkSize && start + lane < T) bits = load_relaxed(p.amax + start + lane);
        if (head == 0 && lane < kChunkSize && start + lane < T)
            p.scales[start + lane] = __uint_as_float(bits) / 448.F;
#pragma unroll 4
        for (int r = 0; r < kChunkSize; ++r) {
            const unsigned rb = __shfl_sync(0xffffffffU, bits, r);
            const int token   = start + r;
            if (token >= T) break;
            const float maximum = __uint_as_float(rb);
            const float scale   = maximum / 448.F;
            float inv           = scale > 0.F ? 1.F / scale : 0.F;
            float lift          = 1.F;
            if (isinf(inv)) { // Subnormal scale: encode through a 2^64 lift (rare, approximate).
                lift = 0x1p64F;
                inv  = 1.F / (scale * 0x1p64F);
            }
            const float4 v = common::load_vec<float4>(&sm.values[vs][r][lane * 4]);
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
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&sm.values_empty[vs]);
    }
}

// V convolution of this thread's accumulator coordinates (BF16 pairs) for `chunk`.
__device__ __forceinline__ void convolve_v(ValueShared& sm, const Params& p, int chunk, int lane,
                                           int col, const unsigned (&wv)[4], unsigned (&vpack)[2]) {
    const int T = p.tokens, g = lane / 4;
    const int slot = chunk % kValueStages, start = chunk * kChunkSize;
    common::cta_mbarrier_wait(&sm.full[slot], (chunk / kValueStages) & 1);
    const auto& st   = sm.stage[slot];
    const bool first = chunk == 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = g + 8 * half;
        float a0 = 0.F, a1 = 0.F;
        if (start + row < T) {
            float c0 = 0.F, c1 = 0.F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = row + j;
                float x0, x1;
                if (first && rr < 3) {
                    const unsigned xw = *reinterpret_cast<const unsigned*>(&sm.halo[rr][col]);
                    const auto xp     = *reinterpret_cast<const __nv_bfloat162*>(&xw);
                    x0                = __low2float(xp);
                    x1                = __high2float(xp);
                } else if (p.qkv_scale) {
                    const unsigned code =
                        *reinterpret_cast<const std::uint16_t*>(bytes_of(st.raw_v) + rr * kV8Pitch + col);
                    const float2 a = fp8x2_to_float2(code);
                    x0             = a.x * st.scale[rr];
                    x1             = a.y * st.scale[rr];
                } else {
                    const unsigned xw = *reinterpret_cast<const unsigned*>(&st.raw_v[rr][col]);
                    const auto xp     = *reinterpret_cast<const __nv_bfloat162*>(&xw);
                    x0                = __low2float(xp);
                    x1                = __high2float(xp);
                }
                const auto wp = *reinterpret_cast<const __nv_bfloat162*>(&wv[j]);
                if (j == 0) {
                    c0 = fmaf(__low2float(wp), x0, 0.0F);
                    c1 = fmaf(__high2float(wp), x1, 0.0F);
                } else {
                    c0 = fmaf(__low2float(wp), x0, c0);
                    c1 = fmaf(__high2float(wp), x1, c1);
                }
            }
            a0 = silu_fast(c0);
            a1 = silu_fast(c1);
        }
        vpack[half] = common::pack_bf16x2(a0, a1);
    }
    __syncwarp();
    if (!lane) common::cta_mbarrier_arrive(&sm.empty[slot]);
}

template <class StateT>
__device__ __forceinline__ void consume(ValueShared& sm, const Params& p, int head, int warp,
                                        int lane) {
    const int g = lane / 4, t = lane & 3;
    const int T = p.tokens, chunks = chunks_of(T), qh = head / kGroup;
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
    convolve_v(sm, p, 0, lane, col, wv, vcur);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int b = chunk % kPacketBuffers;
        unsigned vnext[2]{};
        if (chunk + 1 < chunks) convolve_v(sm, p, chunk + 1, lane, col, wv, vnext);
        common::cta_mbarrier_wait(&sm.packet_full[b], (chunk / kPacketBuffers) & 1);
        // The packet is in shared memory: its ring slot may be refilled by the key CTA.
        if (warp == 0 && lane == 0) add_release(p.consumed + (qh << p.slot_shift) + (chunk & ((1 << p.slot_shift) - 1)), 1U);
        const auto* qt  = sm.packet[b].q;
        const auto* kt  = sm.packet[b].k;
        const auto& ctl = sm.packet[b].control;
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
        if (!lane) {
            common::cta_mbarrier_arrive(&sm.x_full[xs]);
            common::cta_mbarrier_arrive(&sm.packet_empty[b]);
        }
        vcur[0] = vnext[0];
        vcur[1] = vnext[1];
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
__device__ __forceinline__ void value_cta(ValueShared& sm, const Params& p, int head) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int qh = head / kGroup, group = head % kGroup;
    const int T = p.tokens, chunks = chunks_of(T);
    {
        const auto* history = rebase(p.conv_in, p.conv_in_offset);
        for (int i = tid; i < 3 * (kStateDim / 2); i += kRecThreads) {
            const int r = i / (kStateDim / 2), c = (i % (kStateDim / 2)) * 2;
            *reinterpret_cast<unsigned*>(&sm.halo[r][c]) = *reinterpret_cast<const unsigned*>(
                history + r * kChannels + kValueBase + head * kStateDim + c);
        }
    }
    if (!tid) {
        for (int j = 0; j < kValueStages; ++j) {
            common::cta_mbarrier_init(&sm.full[j], 32);
            common::cta_mbarrier_init(&sm.empty[j], kConsumers);
        }
        for (int j = 0; j < kPacketBuffers; ++j) {
            common::cta_mbarrier_init(&sm.packet_full[j], 32);
            common::cta_mbarrier_init(&sm.packet_empty[j], kConsumers);
        }
        for (int j = 0; j < kXRing; ++j) {
            common::cta_mbarrier_init(&sm.x_full[j], kConsumers);
            common::cta_mbarrier_init(&sm.x_empty[j], kEpilogueWarps);
        }
        for (int j = 0; j < kZRing; ++j) {
            common::cta_mbarrier_init(&sm.z_full[j], 32);
            common::cta_mbarrier_init(&sm.z_empty[j], kEpilogueWarps);
        }
        for (int j = 0; j < kValueRing; ++j) {
            common::cta_mbarrier_init(&sm.values_full[j], kEpilogueWarps);
            common::cta_mbarrier_init(&sm.values_empty[j], 1);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (warp == kConsumers) {
        // Raw V rows of each chunk (with the three-row conv history) and its z rows.
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kValueStages, zs = chunk % kZRing;
            if (chunk >= kValueStages)
                common::cta_mbarrier_wait(&sm.empty[slot], ((chunk / kValueStages) - 1) & 1);
            auto& st     = sm.stage[slot];
            const int t0 = chunk * kChunkSize - 3;
            if (p.qkv_scale) {
                const auto* codes = reinterpret_cast<const std::uint8_t*>(p.qkv);
                for (int i = lane; i < kRawRows * 8; i += 32) {
                    const int r = i / 8, c = (i % 8) * 16, tok = t0 + r;
                    if (tok < 0 || tok >= T) continue;
                    common::cp_async<16, Cache::cg>(bytes_of(st.raw_v) + r * kV8Pitch + c,
                                                    codes + static_cast<std::int64_t>(tok) * kChannels +
                                                        kValueBase + head * kStateDim + c);
                }
                if (lane < kRawRows && t0 + lane >= 0 && t0 + lane < T)
                    common::cp_async<4>(&st.scale[lane],
                                        p.qkv_scale + static_cast<std::int64_t>(t0 + lane) * 64 +
                                            2 * kQkHeads + head);
            } else {
                for (int i = lane; i < kRawRows * 16; i += 32) {
                    const int r = i / 16, c = (i % 16) * 8, tok = t0 + r;
                    if (tok < 0 || tok >= T) continue;
                    common::cp_async<16, Cache::cg>(&st.raw_v[r][c],
                                                    p.qkv + static_cast<std::int64_t>(tok) * kChannels +
                                                        kValueBase + head * kStateDim + c);
                }
            }
            arrive_on_copies(&sm.full[slot]);
            if (chunk >= kZRing) common::cta_mbarrier_wait(&sm.z_empty[zs], ((chunk / kZRing) - 1) & 1);
            if (p.z_scale) {
                const auto* codes = reinterpret_cast<const std::uint8_t*>(p.z);
                for (int i = lane; i < kChunkSize * 8; i += 32) {
                    const int r = i / 8, c = (i % 8) * 16, tok = chunk * kChunkSize + r;
                    const bool valid = tok < T;
                    common::cp_async_zfill<16, Cache::cg>(
                        bytes_of(sm.zrows[zs]) + r * kStateDim + c,
                        codes + (valid ? static_cast<std::int64_t>(tok) * kZWidth + head * kStateDim + c : 0),
                        valid ? 16 : 0);
                }
                if (lane < kChunkSize) {
                    const int tok    = chunk * kChunkSize + lane;
                    const bool valid = tok < T;
                    common::cp_async_zfill<4>(
                        &sm.zscale[zs][lane],
                        p.z_scale + (valid ? static_cast<std::int64_t>(tok) * kValueHeads + head : 0),
                        valid ? 4 : 0);
                }
            } else {
                for (int i = lane; i < kChunkSize * 16; i += 32) {
                    const int r = i / 16, c = (i % 16) * 8, tok = chunk * kChunkSize + r;
                    const bool valid = tok < T;
                    common::cp_async_zfill<16, Cache::cg>(
                        &sm.zrows[zs][r][c],
                        p.z + (valid ? static_cast<std::int64_t>(tok) * kZWidth + head * kStateDim + c : 0),
                        valid ? 16 : 0);
                }
            }
            arrive_on_copies(&sm.z_full[zs]);
        }
    } else if (warp < kConsumers) {
        consume<StateT>(sm, p, head, warp, lane);
    } else if (warp < kConsumers + 1 + kEpilogueWarps) {
        norm_warp<Gate>(sm, p, warp - kConsumers - 1, lane);
    } else if (warp < kConsumers + 1 + kEpilogueWarps + kEncodeWarps) {
        encode_warp(sm, p, head, warp - kConsumers - 1 - kEpilogueWarps, lane);
    } else if (warp == kConsumers + 1 + kEpilogueWarps + kEncodeWarps) {
        // Packets of the key CTA: Q / K tiles and this head's control packet.
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int b = chunk % kPacketBuffers, s = (qh << p.slot_shift) + (chunk & ((1 << p.slot_shift) - 1));
            if (chunk >= kPacketBuffers)
                common::cta_mbarrier_wait(&sm.packet_empty[b], ((chunk / kPacketBuffers) - 1) & 1);
            while (load_acquire(p.ready + s) < unsigned(chunk + 1)) {
            }
            const auto* src = reinterpret_cast<const unsigned char*>(p.ring + s);
            auto* dst       = reinterpret_cast<unsigned char*>(&sm.packet[b]);
            for (int i = lane; i < kTileBytes / 16; i += 32)
                common::cp_async<16, Cache::cg>(dst + i * 16, src + i * 16);
            const auto* ctl = src + kTileBytes + group * int(sizeof(ControlChunk));
            for (int i = lane; i < int(sizeof(ControlChunk)) / 16; i += 32)
                common::cp_async<16, Cache::cg>(dst + kTileBytes + i * 16, ctl + i * 16);
            arrive_on_copies(&sm.packet_full[b]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Key CTA (one per Q/K head): Q/K convolution + L2 norm, and the control packets of both value
// heads of the group (register_direct::prepare_kernel math), published through the global ring.
// ---------------------------------------------------------------------------------------------

// Q/K convolution + L2 norm (power-of-two part applied to the stored rows) of one row per warp.
__device__ __forceinline__ void convolve_qk(KeyShared& sm, const Params& p, int chunk, int row,
                                            int lane) {
    const int T = p.tokens;
    const int slot = chunk % kStages, b = chunk % kQkBuffers, start = chunk * kChunkSize;
    common::cta_mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
    const auto& st   = sm.stage[slot];
    const bool first = chunk == 0;
    const int c      = lane * 8;
    uint4 out        = make_uint4(0U, 0U, 0U, 0U);
    float o[8]{};
    if (start + row < T) {
        uint4 w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = common::load_vec<uint4>(&sm.weight_qk[j][c]);
        if (p.qkv_scale) {
            float x[4][8];
            const float* sc = st.scale[lane < 16 ? 0 : 1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = row + j;
                if (first && rr < 3) {
                    const uint4 h  = common::load_vec<uint4>(&sm.halo[rr][c]);
                    const auto* hb = reinterpret_cast<const __nv_bfloat16*>(&h);
#pragma unroll
                    for (int i = 0; i < 8; ++i) x[j][i] = bf(hb[i]);
                } else {
                    const uint2 code = common::load_vec<uint2>(bytes_of(st.raw_qk) + rr * kQk8Pitch + c);
                    const float s    = sc[rr];
                    const float2 a = fp8x2_to_float2(code.x), b = fp8x2_to_float2(code.x >> 16);
                    const float2 d = fp8x2_to_float2(code.y), e = fp8x2_to_float2(code.y >> 16);
                    x[j][0] = a.x * s;
                    x[j][1] = a.y * s;
                    x[j][2] = b.x * s;
                    x[j][3] = b.y * s;
                    x[j][4] = d.x * s;
                    x[j][5] = d.y * s;
                    x[j][6] = e.x * s;
                    x[j][7] = e.y * s;
                }
            }
            conv8f(x, w, o);
        } else {
            uint4 x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = row + j;
                x[j] = (first && rr < 3) ? common::load_vec<uint4>(&sm.halo[rr][c])
                                         : common::load_vec<uint4>(&st.raw_qk[rr][c]);
            }
            conv8(x, w, o);
        }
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
    common::store_vec((lane < 16 ? sm.packet[b].q : sm.packet[b].k) + vector_index(row, (lane & 15) * 8),
                      out);
    __syncwarp();
    if (!lane) {
        common::cta_mbarrier_arrive(&sm.empty[slot]);
        common::cta_mbarrier_arrive(&sm.qk_full[b]);
    }
}

// Control packet of value head `group` of the key head for every chunk (three warps per group).
__device__ void control_warps(KeyShared& sm, const Params& p, int group, int cw, int lane) {
    const int chunks = chunks_of(p.tokens);
    const int ctid   = cw * 32 + lane;
    float* kkm       = sm.kk[group];
    float* qkm       = sm.qk_dot[group];
    float* lower     = sm.lower[group];
    float* gsum      = sm.gsum[group];
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int gs = chunk % kGateRing, b = chunk % kQkBuffers;
        common::cta_mbarrier_wait(&sm.gate_full[gs], (chunk / kGateRing) & 1);
        common::cta_mbarrier_wait(&sm.qk_full[b], (chunk / kQkBuffers) & 1);
        const auto& gt  = sm.gate[gs];
        const auto* qt  = sm.packet[b].q;
        const auto* kt  = sm.packet[b].k;
        const float* qs = sm.query_scale[b];
        const float* ks = sm.key_scale[b];
        auto& ctl       = sm.packet[b].control[group];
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
                (query ? qkm : kkm)[r * kChunkSize + c] = acc[i] * (query ? qs[r] : ks[r]) * ks[c];
            }
        }
        if (cw == kControlWarps - 1 && lane < kChunkSize) {
            const int lt = lane;
            float gate   = gt.g[lt][group];
#pragma unroll
            for (int stride = 1; stride < 16; stride *= 2) {
                const auto prev = __shfl_up_sync(0xffff, gate, stride, 16);
                if (lt >= stride) gate += prev;
            }
            gsum[lt]             = gate;
            const float prefix   = common::exp2_approx(gate * common::kLog2E);
            ctl.prefix[lt]       = prefix;
            ctl.key_prefix[lt]   = prefix * ks[lt];
            ctl.query_prefix[lt] = prefix * qs[lt];
            const auto last      = __shfl_sync(0xffff, gate, 15, 16);
            ctl.suffix[lt]       = common::exp2_approx((last - gate) * common::kLog2E) * ks[lt];
        }
        control_barrier(group);
        for (int e = ctid; e < kChunkSize * kChunkSize; e += kControlWarps * 32) {
            const int r = e / 16, c = e % 16;
            const float decay =
                r >= c ? common::exp2_approx((gsum[r] - gsum[c]) * common::kLog2E) : 0.F;
            lower[r * 16 + c] = r > c ? gt.beta[r][group] * kkm[r * 16 + c] * decay : 0.F;
            ctl.mqk[control_fragment_index(r, c)] = qkm[r * 16 + c] * decay;
        }
        control_barrier(group);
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
                const float l = lower[j * 16 + c];
#pragma unroll
                for (int i = 0; i < kRowsPer; ++i) {
                    const float coeff = __shfl_sync(0xffffffffU, v[i], j, 16);
                    v[i]              = fmaf(-coeff, l, v[i]);
                }
            }
            const float bc = gt.beta[c][group];
#pragma unroll
            for (int i = 0; i < kRowsPer; ++i) {
                const int r = h + kHalves * i;
                if (r < kChunkSize) ctl.solve[control_fragment_index(r, c)] = v[i] * bc;
            }
        }
        __syncwarp();
        if (!lane) {
            common::cta_mbarrier_arrive(&sm.ctl_full[b]);
            common::cta_mbarrier_arrive(&sm.gate_empty[gs]);
        }
    }
}

__device__ __forceinline__ void key_cta(KeyShared& sm, const Params& p, int qh) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int T = p.tokens, chunks = chunks_of(T);
    {
        const auto* history = rebase(p.conv_in, p.conv_in_offset);
        for (int i = tid; i < 3 * kStateDim; i += kRecThreads) {
            const int r = i / kStateDim, c = (i % kStateDim) * 2;
            const int ch = c < kStateDim ? qh * kStateDim + c : kKeyBase + qh * kStateDim + (c - kStateDim);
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
            common::cta_mbarrier_init(&sm.empty[j], kConsumers);
        }
        for (int j = 0; j < kGateRing; ++j) {
            common::cta_mbarrier_init(&sm.gate_full[j], 32);
            common::cta_mbarrier_init(&sm.gate_empty[j], kGroup * kControlWarps);
        }
        for (int j = 0; j < kQkBuffers; ++j) {
            common::cta_mbarrier_init(&sm.qk_full[j], kConsumers);
            common::cta_mbarrier_init(&sm.ctl_full[j], kGroup * kControlWarps);
            common::cta_mbarrier_init(&sm.packet_empty[j], 1);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (warp < kConsumers) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int b = chunk % kQkBuffers;
            if (chunk >= kQkBuffers)
                common::cta_mbarrier_wait(&sm.packet_empty[b], ((chunk / kQkBuffers) - 1) & 1);
            convolve_qk(sm, p, chunk, warp, lane);
        }
    } else if (warp == kConsumers) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kStages, gs = chunk % kGateRing;
            if (chunk >= kGateRing)
                common::cta_mbarrier_wait(&sm.gate_empty[gs], ((chunk / kGateRing) - 1) & 1);
            {
                auto& gt         = sm.gate[gs];
                const int lt     = lane & 15, tok = chunk * kChunkSize + lt;
                const bool valid = tok < T;
                const float* src = (lane < 16 ? p.g : p.beta) +
                                   (valid ? static_cast<std::int64_t>(tok) * kValueHeads + qh * kGroup : 0);
                common::cp_async_zfill<8>(lane < 16 ? gt.g[lt] : gt.beta[lt], src, valid ? 8 : 0);
            }
            arrive_on_copies(&sm.gate_full[gs]);
            if (chunk >= kStages) common::cta_mbarrier_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
            auto& st     = sm.stage[slot];
            const int t0 = chunk * kChunkSize - 3;
            if (p.qkv_scale) {
                const auto* codes = reinterpret_cast<const std::uint8_t*>(p.qkv);
                for (int i = lane; i < kRawRows * 16; i += 32) {
                    const int r = i / 16, c = (i % 16) * 16, tok = t0 + r;
                    if (tok < 0 || tok >= T) continue;
                    const int ch = c < kStateDim ? qh * kStateDim + c : kKeyBase + qh * kStateDim + (c - kStateDim);
                    common::cp_async<16, Cache::cg>(bytes_of(st.raw_qk) + r * kQk8Pitch + c,
                                                    codes + static_cast<std::int64_t>(tok) * kChannels + ch);
                }
                for (int i = lane; i < 2 * kRawRows; i += 32) {
                    const int r = i % kRawRows, w = i / kRawRows, tok = t0 + r;
                    if (tok < 0 || tok >= T) continue;
                    common::cp_async<4>(&st.scale[w][r], p.qkv_scale + static_cast<std::int64_t>(tok) * 64 +
                                                             w * kQkHeads + qh);
                }
            } else {
                for (int i = lane; i < kRawRows * 32; i += 32) {
                    const int r = i / 32, c = (i % 32) * 8, tok = t0 + r;
                    if (tok < 0 || tok >= T) continue;
                    const int ch = c < kStateDim ? qh * kStateDim + c : kKeyBase + qh * kStateDim + (c - kStateDim);
                    common::cp_async<16, Cache::cg>(&st.raw_qk[r][c],
                                                    p.qkv + static_cast<std::int64_t>(tok) * kChannels + ch);
                }
            }
            arrive_on_copies(&sm.full[slot]);
        }
    } else if (warp < kConsumers + 1 + kGroup * kControlWarps) {
        const int w = warp - kConsumers - 1;
        control_warps(sm, p, w / kControlWarps, w % kControlWarps, lane);
    } else if (warp == kConsumers + 1 + kGroup * kControlWarps) {
        // Writer: publishes each finished packet into the key head's ring slot.
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int b = chunk % kQkBuffers, s = (qh << p.slot_shift) + (chunk & ((1 << p.slot_shift) - 1));
            common::cta_mbarrier_wait(&sm.ctl_full[b], (chunk / kQkBuffers) & 1);
            if (chunk >= (1 << p.slot_shift)) {
                const unsigned need = unsigned(kGroup * (chunk >> p.slot_shift));
                while (load_acquire(p.consumed + s) < need) {
                }
            }
            const auto* src = reinterpret_cast<const uint4*>(&sm.packet[b]);
            auto* dst       = reinterpret_cast<uint4*>(p.ring + s);
            for (int i = lane; i < int(sizeof(Packet)) / 16; i += 32) dst[i] = src[i];
            __threadfence();
            __syncwarp();
            if (!lane) {
                store_release(p.ready + s, unsigned(chunk + 1));
                common::cta_mbarrier_arrive(&sm.packet_empty[b]);
            }
        }
    }
}

template <class StateT, Epilogue Gate>
__global__ __launch_bounds__(kRecThreads, 1) void recurrence_kernel(Params p) {
    extern __shared__ __align__(256) unsigned char backing[];
    if (blockIdx.x < kValueHeads)
        value_cta<StateT, Gate>(*reinterpret_cast<ValueShared*>(backing), p, blockIdx.x);
    else
        key_cta(*reinterpret_cast<KeyShared*>(backing), p, blockIdx.x - kValueHeads);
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
        if (idx < 3) {
            v[s] = in[static_cast<std::int64_t>(idx) * kChannels + c];
        } else if (p.qkv_scale) {
            const std::int64_t t = idx - 3;
            const unsigned code  = reinterpret_cast<const std::uint8_t*>(p.qkv)[t * kChannels + c];
            v[s] = __float2bfloat16_rn(fp8x2_to_float2(code).x * p.qkv_scale[t * 64 + c / kStateDim]);
        } else {
            v[s] = p.qkv[static_cast<std::int64_t>(idx - 3) * kChannels + c];
        }
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) out[static_cast<std::int64_t>(s) * kChannels + c] = v[s];
}

// BF16 rows -> FP8 E4M3 codes with one scale (amax / 448) per 128 values; one warp per block.
__global__ void quantize_blocks_kernel(const __nv_bfloat16* x, std::int64_t blocks,
                                       std::uint8_t* codes, float* scales) {
    const int lane = threadIdx.x & 31;
    const std::int64_t blk =
        static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (blk >= blocks) return;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + blk * kStateDim + lane * 4));
    const auto* b   = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float v[4], m = 0.F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = bf(b[i]);
        m    = fmaxf(m, fabsf(v[i]));
    }
    m           = common::warp_max(m);
    float scale = m / 448.F;
    float inv   = scale > 0.F ? 1.F / scale : 0.F;
    if (isinf(inv)) scale = inv = 0.F;
    const unsigned lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
    const unsigned hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
    common::store_vec(codes + blk * kStateDim + lane * 4, lo | (hi << 16));
    if (!lane) scales[blk] = scale;
}

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }

struct ScratchLayout {
    std::size_t amax, counter, ready, consumed, ring, total;
    int slot_shift;
};

ScratchLayout scratch_layout(int tokens) {
    const std::size_t chunks = static_cast<std::size_t>(chunks_of(tokens));
    const int shift          = tokens >= 128 ? 2 : 1;
    static_assert(kMaxSlots == 4);
    const std::size_t slots  = static_cast<std::size_t>(kQkHeads) << shift;
    ScratchLayout l{};
    l.slot_shift = shift;
    l.amax     = 0;
    l.counter  = align256(l.amax + static_cast<std::size_t>(tokens) * sizeof(unsigned));
    l.ready    = align256(l.counter + chunks * sizeof(unsigned));
    l.consumed = align256(l.ready + slots * sizeof(unsigned));
    l.ring     = align256(l.consumed + slots * sizeof(unsigned));
    l.total    = align256(l.ring + slots * sizeof(Packet));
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
                                        int(kSharedBytes)));
        return true;
    }();
    (void)done;
}

template <class StateT, Epilogue Gate>
void launch_recurrence(const Params& p, cudaStream_t stream) {
    configure<StateT, Gate>();
    recurrence_kernel<StateT, Gate>
        <<<kValueHeads + kQkHeads, kRecThreads, kSharedBytes, stream>>>(p);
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
                kSharedBytes) != cudaSuccess)
            return false;
        return blocks * sms >= kValueHeads + kQkHeads;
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
    p.qkv_scale        = o.qkv_scale;
    p.z_scale          = o.z_scale;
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
    p.ready            = reinterpret_cast<unsigned*>(base + layout.ready);
    p.consumed         = reinterpret_cast<unsigned*>(base + layout.consumed);
    p.ring             = reinterpret_cast<v2::Packet*>(base + layout.ring);
    p.slot_shift       = layout.slot_shift;
    CUDA_CHECK(cudaMemsetAsync(base + layout.amax, 0, layout.ring - layout.amax, stream));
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

void gdn_prefill_v2_quantize_fp8(const void* x, std::int32_t width, std::int32_t tokens,
                                 std::uint8_t* codes, float* scales, cudaStream_t stream) {
    const std::int64_t blocks = static_cast<std::int64_t>(tokens) * (width / 128);
    v2::quantize_blocks_kernel<<<static_cast<unsigned>((blocks + 7) / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), blocks, codes, scales);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_prefill_v2(const GdnPrefillV2Operands& o, void* scratch, std::uint8_t* codes,
                    float* scales, cudaStream_t stream) {
    v2::Params p{};
    p.codes  = codes;
    p.scales = scales;
    launch_prefill_v2(o, scratch, p, stream);
}

} // namespace ninfer::ops
