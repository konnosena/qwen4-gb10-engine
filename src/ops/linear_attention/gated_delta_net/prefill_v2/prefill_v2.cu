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
#include <type_traits>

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
// Value CTA: each consumer warp owns 16 value columns of the state, held transposed (columns as
// the MMA rows), so the state is the A operand of Q/K·S without any fragment transpose; it also
// convolves the V values its fragments use.
constexpr int kConsumers = 8, kConsumerCols = kStateDim / kConsumers;
constexpr int kEpilogueWarps = 4;
// Key CTA: each convolution warp produces kChunkSize / kConvWarps Q/K rows per chunk.
constexpr int kConvWarps = 8;
constexpr int kRowsPerEpilogue = kChunkSize / kEpilogueWarps;
constexpr int kControlWarps = 3, kQkBuffers = 3;
constexpr int kXRing = 2;
constexpr int kStages = 3;
// Value CTA epilogue: z rows arrive through a shared ring, norm warps publish the row maxima,
// encode warps (alternating chunks) wait for all heads and write the FP8 codes.
constexpr int kZRing = 3, kValueRing = 5, kEncodeWarps = 2;
constexpr int kRecThreads = (kConsumers + 1 + kEpilogueWarps + kEncodeWarps + 1) * 32;
static_assert(kRecThreads == (kConvWarps + 1 + kGroup * kControlWarps + 1) * 32);
static_assert(kConsumerCols == 16 && kChunkSize % kConvWarps == 0);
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
    unsigned* amax; // [T][kValueHeads]: row maxima of each head (FP32 bits)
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

// 1.0F / d as the compiler emits it: one Newton step on the approximate reciprocal, which is the
// correctly rounded result while d and 1/d stay normal (rcp_in_fast_range); other d divide.
__device__ __forceinline__ bool rcp_in_fast_range(float d) {
    return ((__float_as_uint(d) + 0x1800000U) & 0x7f800000U) > 0x1ffffffU;
}

__device__ __forceinline__ float rcp_newton(float d) {
    const float r = common::rcp_approx_ftz(d);
    return fmaf(r, -fmaf(d, r, -1.0F), r);
}

// 1.0F / d with the slow path behind a branch the encode factors almost never take.
__device__ __forceinline__ float rcp_rn(float d) {
    return rcp_in_fast_range(d) ? rcp_newton(d) : 1.0F / d;
}

// x / 448.F for x >= 0, as the compiler emits it: x times a refined reciprocal plus one residual
// step, which is the correctly rounded quotient for zero and for normal x whose quotient is
// normal; other x divide.
__device__ __forceinline__ float div_448(float x) {
    const unsigned e = __float_as_uint(x) >> 23;
    if (x == 0.0F || (e >= 10U && e <= 250U)) {
        const float c   = __uint_as_float(0x3b124925U);
        const float inv = fmaf(fmaf(c, -448.0F, 1.0F), c, c);
        const float q   = fmaf(x, inv, 0.0F);
        return fmaf(fmaf(q, -448.0F, x), inv, q);
    }
    return x / 448.0F;
}

// Gate factors of a lane's R x 4 values, as rmsnorm::apply_epilogue computes them. The sigmoid's
// divisions take the branch-free path together, so the rows overlap instead of each element
// waiting behind its own range check.
template <Epilogue Gate, int R>
__device__ __forceinline__ void gate_factors(const float (&z)[R][4], float (&g)[R][4]) {
    if constexpr (Gate == Epilogue::SigmoidGated) {
        bool fast = true;
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                g[r][i] = 1.0F + expf(-z[r][i]);
                fast    = fast && rcp_in_fast_range(g[r][i]);
            }
        }
        if (fast) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int i = 0; i < 4; ++i) g[r][i] = rcp_newton(g[r][i]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int i = 0; i < 4; ++i) g[r][i] = 1.0F / g[r][i];
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) g[r][i] = silu_fast(z[r][i]);
        }
    }
}

template <Epilogue Gate>
__device__ __forceinline__ float gate_value(float x, float inv, float weight, float g) {
    if constexpr (Gate == Epilogue::SiluGated || Gate == Epilogue::SigmoidGated)
        return x * inv * weight * g;
    else return rmsnorm::apply_epilogue<Gate>(x, inv, weight, g);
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

// Control matrices of chunked::ControlChunk in the order of the tf32 B operand of
// x^T · M^T: lane (row % 8) * 4 + t of row tile row / 8 holds columns 2t, 2t + 1, 8 + 2t, 9 + 2t.
// Within each k-step, tf32 slot t carries token 2t and slot t + 4 token 2t + 1.
__device__ constexpr int control_fragment_index(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (row / 8 * 32 + lane) * 4 + (col / 8) * 2 + col % 2;
}

// B operand pairs (k16 x n8) from a 16-row tile (tokens x 128 keys, swizzled rows) at keys k..k+15.
// load_b contracts over keys: b[0..1] for tokens 0-7, b[2..3] for tokens 8-15.
// load_b_t contracts over tokens: b[0..1] for keys k..k+7, b[2..3] for keys k+8..k+15.
__device__ __forceinline__ void load_b(const __nv_bfloat16* p, int k, int lane, unsigned (&b)[4]) {
    common::ldmatrix_x4(b[0], b[1], b[2], b[3],
                        common::smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8,
                                                           k + ((lane >> 3) & 1) * 8)));
}

__device__ __forceinline__ void load_b_t(const __nv_bfloat16* p, int k, int lane, unsigned (&b)[4]) {
    common::ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                          common::smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                             k + (lane >> 4) * 8)));
}

// c^T += x^T · M^T for a 16x16 control matrix M, with x^T and c^T as two m16n8 accumulator tiles
// (tokens 0-7 and 8-15): the accumulator registers are the tf32 A operand in the slot order above.
__device__ __forceinline__ void control_product(float (&c)[2][4], const float (&x)[2][4],
                                                const float* matrix, int lane) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint4 b = common::load_vec<uint4>(matrix + (n * 32 + lane) * 4);
#pragma unroll
        for (int k = 0; k < 2; ++k)
            common::mma_tf32_bits(c[n][0], c[n][1], c[n][2], c[n][3], __float_as_uint(x[k][0]),
                                  __float_as_uint(x[k][2]), __float_as_uint(x[k][1]),
                                  __float_as_uint(x[k][3]), k ? b.z : b.x, k ? b.w : b.y);
    }
}

// A operand (m16 x k16) from two adjacent m16n8 accumulator tiles.
__device__ __forceinline__ void pack_a(const float (&lo)[4], const float (&hi)[4], unsigned (&a)[4]) {
    a[0] = common::pack_bf16x2(lo[0], lo[1]);
    a[1] = common::pack_bf16x2(lo[2], lo[3]);
    a[2] = common::pack_bf16x2(hi[0], hi[1]);
    a[3] = common::pack_bf16x2(hi[2], hi[3]);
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
    float2 encode_factor[kEncodeWarps][kChunkSize]; // inverse scale, lift of each row
    __nv_bfloat16 halo[3][kStateDim];           // V conv history rows
    std::uint64_t full[kValueStages], empty[kValueStages];
    std::uint64_t packet_full[kPacketBuffers], packet_empty[kPacketBuffers];
    std::uint64_t x_full[kXRing], x_empty[kXRing], z_full[kZRing], z_empty[kZRing];
    std::uint64_t values_full[kValueRing], values_empty[kValueRing];
};

struct KeyShared {
    QkStage stage[kStages];
    GatePair gate[kGateRing];
    Packet packet[kQkBuffers];
    float kk[2][kChunkSize * kChunkSize], qk_dot[2][kChunkSize * kChunkSize]; // by chunk parity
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
static_assert(kSharedBytes <= 101376, "one CTA per SM must fit the opt-in shared memory");

__device__ __forceinline__ void control_barrier(int group) {
    asm volatile("bar.sync %0, %1;" ::"r"(2 + group), "n"(kControlWarps * 32) : "memory");
}

// All control warps of the key CTA (both value heads).
__device__ __forceinline__ void control_barrier_all() {
    asm volatile("bar.sync 4, %0;" ::"n"(kGroup * kControlWarps * 32) : "memory");
}

__device__ __forceinline__ unsigned load_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_relaxed_u4(const unsigned* p) {
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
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

// Causal conv + SiLU of V for one consumer lane: the eight values its recurrence fragments use
// (tokens n * 8 + 2t + j, channels col and col + 1), with the FMA order and BF16 rounding of
// causal_conv4_silu.
struct VLaneRows {
    float x[2][5][2]; // raw rows n * 8 + 2t + i (token start - 3 + row), channels col, col + 1
};

__device__ __forceinline__ void load_v_rows(const ValueShared& sm, const Params& p, int chunk,
                                            int col, int t, VLaneRows& in) {
    const auto& st = sm.stage[chunk % kValueStages];
    const auto bf16_pair = [](const __nv_bfloat16* src, float (&xo)[2]) {
        const auto v = *reinterpret_cast<const __nv_bfloat162*>(src);
        xo[0]        = __low2float(v);
        xo[1]        = __high2float(v);
    };
    const auto fp8_pair = [&](int rr, float (&xo)[2]) {
        const unsigned code =
            *reinterpret_cast<const unsigned short*>(bytes_of(st.raw_v) + rr * kV8Pitch + col);
        const float s  = st.scale[rr];
        const float2 f = fp8x2_to_float2(code);
        xo[0]          = f.x * s;
        xo[1]          = f.y * s;
    };
    if (chunk == 0) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                const int rr = n * 8 + 2 * t + i;
                if (rr < 3) bf16_pair(&sm.halo[rr][col], in.x[n][i]);
                else if (p.qkv_scale) fp8_pair(rr, in.x[n][i]);
                else bf16_pair(&st.raw_v[rr][col], in.x[n][i]);
            }
        }
    } else if (p.qkv_scale) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 5; ++i) fp8_pair(n * 8 + 2 * t + i, in.x[n][i]);
        }
    } else {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 5; ++i) bf16_pair(&st.raw_v[n * 8 + 2 * t + i][col], in.x[n][i]);
        }
    }
}

// Raw rows of a chunk after the first (no conv history from the halo), FP8 or BF16 V.
template <bool kFp8>
__device__ __forceinline__ void load_v_rows_after_first(const ValueShared& sm, int chunk, int col,
                                                        int t, VLaneRows& in) {
    const auto& st = sm.stage[chunk % kValueStages];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int rr = n * 8 + 2 * t + i;
            if constexpr (kFp8) {
                const unsigned code =
                    *reinterpret_cast<const unsigned short*>(bytes_of(st.raw_v) + rr * kV8Pitch + col);
                const float sc   = st.scale[rr];
                const float2 f   = fp8x2_to_float2(code);
                in.x[n][i][0]    = f.x * sc;
                in.x[n][i][1]    = f.y * sc;
            } else {
                const auto v  = *reinterpret_cast<const __nv_bfloat162*>(&st.raw_v[rr][col]);
                in.x[n][i][0] = __low2float(v);
                in.x[n][i][1] = __high2float(v);
            }
        }
    }
}

// v[n][2 * ch + j]: token n * 8 + 2t + j, channel col + ch; rows at or past valid_rows are zero.
__device__ __forceinline__ void convolve_v_lane(const VLaneRows& in, const float (&w)[4][2],
                                                int valid_rows, int t, float (&v)[2][4]) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const bool valid = n * 8 + 2 * t + j < valid_rows;
#pragma unroll
            for (int ch = 0; ch < 2; ++ch) {
                float acc = fmaf(w[0][ch], in.x[n][j][ch], 0.0F);
                acc       = fmaf(w[1][ch], in.x[n][j + 1][ch], acc);
                acc       = fmaf(w[2][ch], in.x[n][j + 2][ch], acc);
                acc       = fmaf(w[3][ch], in.x[n][j + 3][ch], acc);
                const float o    = __bfloat162float(__float2bfloat16_rn(silu_fast(acc)));
                v[n][2 * ch + j] = valid ? o : 0.0F;
            }
        }
    }
}

// Gated RMSNorm of four rows per warp. Each head stores its row maxima in its own column of
// p.amax; the encode warp of the chunk publishes them (the release fence is slow, and the norm
// warps gate the consumers). z arrives through the shared ring.
template <Epilogue Gate>
__device__ void norm_warp(ValueShared& sm, const Params& p, int head, int nw_index, int lane) {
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
        constexpr int R = kRowsPerEpilogue;
        float xf[R][4], zf[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 xr = common::load_vec<uint2>(&sm.x[xs][row0 + r][lane * 4]);
            const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
#pragma unroll
            for (int i = 0; i < 4; ++i) xf[r][i] = bf(xb[i]);
        }
        if (p.z_scale) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned code = common::load_vec<unsigned>(
                    bytes_of(sm.zrows[zs]) + (row0 + r) * kStateDim + lane * 4);
                const float zsc = sm.zscale[zs][row0 + r];
                const float2 a = fp8x2_to_float2(code), b = fp8x2_to_float2(code >> 16);
                zf[r][0] = a.x * zsc;
                zf[r][1] = a.y * zsc;
                zf[r][2] = b.x * zsc;
                zf[r][3] = b.y * zsc;
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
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
        float gate[R][4];
        if constexpr (Gate == Epilogue::SiluGated || Gate == Epilogue::SigmoidGated)
            gate_factors<Gate>(zf, gate);
        else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int i = 0; i < 4; ++i) gate[r][i] = zf[r][i];
            }
        }
        // The rows' butterfly reductions interleave (same per-row order as warp_sum / warp_max).
        float sum[R], maximum[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            sum[r] = 0.F;
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[r] = fmaf(xf[r][i], xf[r][i], sum[r]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int r = 0; r < R; ++r) sum[r] += __shfl_xor_sync(0xffffffffU, sum[r], offset);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float inverse = rsqrtf(sum[r] * (1.F / 128.F) + p.eps);
            float v[4];
            maximum[r] = 0.F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i]       = gate_value<Gate>(xf[r][i], inverse, wn[i], gate[r][i]);
                maximum[r] = fmaxf(maximum[r], fabsf(v[i]));
            }
            common::store_vec(&sm.values[vs][row0 + r][lane * 4], make_float4(v[0], v[1], v[2], v[3]));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int r = 0; r < R; ++r)
                maximum[r] = fmaxf(maximum[r], __shfl_xor_sync(0xffffffffU, maximum[r], offset));
        }
        float mine = 0.F;
#pragma unroll
        for (int r = 0; r < R; ++r) mine = lane == r ? maximum[r] : mine;
        if (lane < kRowsPerEpilogue && start + row0 + lane < T)
            p.amax[static_cast<std::int64_t>(start + row0 + lane) * kValueHeads + head] =
                __float_as_uint(mine);
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(&sm.values_full[vs]);
    }
}

// FP8 encode of whole chunks (alternating between the encode warps) once every head has
// published its per-token maxima.
__device__ void encode_warp(ValueShared& sm, const Params& p, int head, int ew, int lane) {
    const int T = p.tokens, chunks = chunks_of(T);
    for (int chunk = ew; chunk < chunks; chunk += kEncodeWarps) {
        const int start = chunk * kChunkSize, vs = chunk % kValueRing;
        common::cta_mbarrier_wait(&sm.values_full[vs], (chunk / kValueRing) & 1);
        // The norm warps' maxima happen before the barrier, so this release covers them.
        if (!lane) add_release(p.counter + chunk, unsigned(kChunkSize));
        while (load_acquire(p.counter + chunk) < unsigned(kValueHeads * kChunkSize)) {
        }
        // Row maxima over the heads (as FP32 bits; the values are non-negative): lanes 2r and
        // 2r + 1 read row r, heads 0..15 and 16..31.
        const int row = lane / 2;
        unsigned bits = 0;
        if (start + row < T) {
            const unsigned* src = p.amax + static_cast<std::int64_t>(start + row) * kValueHeads + (lane % 2) * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 h = load_relaxed_u4(src + 4 * k);
                bits          = max(bits, max(max(h.x, h.y), max(h.z, h.w)));
            }
        }
        bits = max(bits, __shfl_xor_sync(0xffffffffU, bits, 1));
        // Encode factors of the row, through shared memory so the row loop has no shuffles.
        const float row_scale = div_448(__uint_as_float(bits));
        float row_inv         = row_scale > 0.F ? rcp_rn(row_scale) : 0.F;
        float row_lift        = 1.F;
        if (isinf(row_inv)) { // Subnormal scale: encode through a 2^64 lift (rare, approximate).
            row_lift = 0x1p64F;
            row_inv  = 1.F / (row_scale * 0x1p64F);
        }
        if (lane % 2 == 0) {
            sm.encode_factor[ew][row] = make_float2(row_inv, row_lift);
            if (head == 0 && start + row < T) p.scales[start + row] = row_scale;
        }
        __syncwarp();
        // Full chunks store every row (no per-row branch, so the rows overlap); the last chunk
        // stops at T.
        const auto encode_row = [&](int r) {
            const float2 f = sm.encode_factor[ew][r];
            const float4 v = common::load_vec<float4>(&sm.values[vs][r][lane * 4]);
            const float a = v.x * f.y, b = v.y * f.y, c = v.z * f.y, d = v.w * f.y;
            const unsigned lo =
                __nv_cvt_float2_to_fp8x2(make_float2(a * f.x, b * f.x), __NV_SATFINITE, __NV_E4M3);
            const unsigned hi =
                __nv_cvt_float2_to_fp8x2(make_float2(c * f.x, d * f.x), __NV_SATFINITE, __NV_E4M3);
            common::store_vec(p.codes + static_cast<std::int64_t>(start + r) * kZWidth + head * kStateDim +
                                  lane * 4,
                              lo | (hi << 16));
        };
        if (start + kChunkSize <= T) {
#pragma unroll
            for (int r = 0; r < kChunkSize; ++r) encode_row(r);
        } else {
            for (int r = 0; start + r < T; ++r) encode_row(r);
        }
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&sm.values_empty[vs]);
    }
}

// Recurrence of one consumer warp over its 16 value columns. Accumulator tiles are m16n8 with
// rows g / g + 8 = value columns col / col + 1 (col = warp * 16 + 2g):
//   state[n]   : S^T for keys n * 8 + {2t, 2t + 1}
//   pred / hist: (K S)^T / (Q S)^T for tokens n * 8 + {2t, 2t + 1}
template <class StateT>
__device__ __forceinline__ void consume(ValueShared& sm, const Params& p, int head, int warp,
                                        int lane) {
    const int g = lane / 4, t = lane & 3;
    const int T = p.tokens, chunks = chunks_of(T);
    const auto* state_in =
        rebase(static_cast<const StateT*>(p.state_in), p.state_in_offset) +
        static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const int col = warp * kConsumerCols + 2 * g;
    float wv[4][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto w = *reinterpret_cast<const __nv_bfloat162*>(p.conv_weight + j * kChannels +
                                                                kValueBase + head * kStateDim + col);
        wv[j][0] = __low2float(w);
        wv[j][1] = __high2float(w);
    }

    float state[kStateDim / 8][4];
#pragma unroll
    for (int n = 0; n < kStateDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state[n][i] =
                common::load_state_scalar(state_in + (col + i / 2) * kStateDim + n * 8 + 2 * t + i % 2);
    }

    // V of the first chunk; each later chunk's V is convolved during the previous state update.
    float v[2][4];
    {
        common::cta_mbarrier_wait(&sm.full[0], 0);
        VLaneRows in;
        load_v_rows(sm, p, 0, col, t, in);
        __syncwarp();
        if (!lane) common::cta_mbarrier_arrive(&sm.empty[0]);
        convolve_v_lane(in, wv, T, t, v);
    }
    // All waits of a chunk come first, so its math (including the next chunk's V convolution) has
    // no barrier inside and the scheduler can overlap the FP32 work with the MMAs.
    const auto run = [&](auto fp8) {
        constexpr bool kFp8 = decltype(fp8)::value;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int b = chunk % kPacketBuffers, xs = chunk % kXRing;
            const int ns = (chunk + 1) % kValueStages;
            const bool more = chunk + 1 < chunks;
            if (more) common::cta_mbarrier_wait(&sm.full[ns], ((chunk + 1) / kValueStages) & 1);
            common::cta_mbarrier_wait(&sm.packet_full[b], (chunk / kPacketBuffers) & 1);
            if (chunk >= kXRing) common::cta_mbarrier_wait(&sm.x_empty[xs], ((chunk / kXRing) - 1) & 1);
            const auto* qt  = sm.packet[b].q;
            const auto* kt  = sm.packet[b].k;
            const auto& ctl = sm.packet[b].control;
            float pred[2][4]{}, hist[2][4]{};
            {
                unsigned kf[2][4], qf[2][4];
                load_b(kt, 0, lane, kf[0]);
                load_b(qt, 0, lane, qf[0]);
#pragma unroll
                for (int kb = 0; kb < kStateDim / 16; ++kb) {
                    const int cur = kb & 1;
                    if (kb + 1 < kStateDim / 16) {
                        load_b(kt, (kb + 1) * 16, lane, kf[cur ^ 1]);
                        load_b(qt, (kb + 1) * 16, lane, qf[cur ^ 1]);
                    }
                    unsigned a[4];
                    pack_a(state[2 * kb], state[2 * kb + 1], a);
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        common::mma_bf16(pred[n][0], pred[n][1], pred[n][2], pred[n][3], a[0], a[1],
                                         a[2], a[3], kf[cur][2 * n], kf[cur][2 * n + 1]);
                        common::mma_bf16(hist[n][0], hist[n][1], hist[n][2], hist[n][3], a[0], a[1],
                                         a[2], a[3], qf[cur][2 * n], qf[cur][2 * n + 1]);
                    }
                }
            }
            float r[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float2 kp = common::load_vec<float2>(&ctl.key_prefix[n * 8 + 2 * t]);
                r[n][0]         = v[n][0] - kp.x * pred[n][0];
                r[n][1]         = v[n][1] - kp.y * pred[n][1];
                r[n][2]         = v[n][2] - kp.x * pred[n][2];
                r[n][3]         = v[n][3] - kp.y * pred[n][3];
            }
            float delta[2][4]{};
            control_product(delta, r, ctl.solve, lane);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float2 qp = common::load_vec<float2>(&ctl.query_prefix[n * 8 + 2 * t]);
                hist[n][0] *= qp.x;
                hist[n][1] *= qp.y;
                hist[n][2] *= qp.x;
                hist[n][3] *= qp.y;
            }
            control_product(hist, delta, ctl.mqk, lane);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                common::store_vec(&sm.x[xs][n * 8 + 2 * t][col],
                                  __floats2bfloat162_rn(hist[n][0] * p.scale, hist[n][2] * p.scale));
                common::store_vec(&sm.x[xs][n * 8 + 2 * t + 1][col],
                                  __floats2bfloat162_rn(hist[n][1] * p.scale, hist[n][3] * p.scale));
            }
            unsigned d[4];
            {
                float dl[2][4];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const float2 sf = common::load_vec<float2>(&ctl.suffix[n * 8 + 2 * t]);
                    dl[n][0]        = delta[n][0] * sf.x;
                    dl[n][1]        = delta[n][1] * sf.y;
                    dl[n][2]        = delta[n][2] * sf.x;
                    dl[n][3]        = delta[n][3] * sf.y;
                }
                pack_a(dl[0], dl[1], d);
            }
            const float decay = ctl.prefix[kChunkSize - 1];
            {
                // The last chunk convolves a stale stage; its V is never used.
                VLaneRows in;
                load_v_rows_after_first<kFp8>(sm, chunk + 1, col, t, in);
                convolve_v_lane(in, wv, T - (chunk + 1) * kChunkSize, t, v);
            }
            {
                unsigned af[2][4];
                load_b_t(kt, 0, lane, af[0]);
#pragma unroll
                for (int kb = 0; kb < kStateDim / 16; ++kb) {
                    const int cur = kb & 1;
                    if (kb + 1 < kStateDim / 16) load_b_t(kt, (kb + 1) * 16, lane, af[cur ^ 1]);
                    auto& s0 = state[2 * kb];
                    auto& s1 = state[2 * kb + 1];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s0[i] *= decay;
                        s1[i] *= decay;
                    }
                    common::mma_bf16(s0[0], s0[1], s0[2], s0[3], d[0], d[1], d[2], d[3], af[cur][0],
                                     af[cur][1]);
                    common::mma_bf16(s1[0], s1[1], s1[2], s1[3], d[0], d[1], d[2], d[3], af[cur][2],
                                     af[cur][3]);
                }
            }
            __syncwarp();
            if (!lane) {
                common::cta_mbarrier_arrive(&sm.x_full[xs]);
                common::cta_mbarrier_arrive(&sm.packet_empty[b]);
                if (more) common::cta_mbarrier_arrive(&sm.empty[ns]);
            }
        }
    };
    if (p.qkv_scale)
        run(std::true_type{});
    else
        run(std::false_type{});
    auto* state_out = rebase(static_cast<StateT*>(p.state_out), p.state_out_offset) +
                      static_cast<std::int64_t>(head) * kStateDim * kStateDim;
#pragma unroll
    for (int n = 0; n < kStateDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            common::store_state_scalar(state_out + (col + i / 2) * kStateDim + n * 8 + 2 * t + i % 2,
                                       state[n][i]);
    }
}

template <class StateT, Epilogue Gate>
__device__ __forceinline__ void value_cta(ValueShared& sm, const Params& p, int head) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    constexpr int kLoaderWarp = kConsumers;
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
    if (warp == kLoaderWarp) {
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
    } else if (warp < kLoaderWarp + 1 + kEpilogueWarps) {
        norm_warp<Gate>(sm, p, head, warp - kLoaderWarp - 1, lane);
    } else if (warp < kLoaderWarp + 1 + kEpilogueWarps + kEncodeWarps) {
        encode_warp(sm, p, head, warp - kLoaderWarp - 1 - kEpilogueWarps, lane);
    } else if (warp == kLoaderWarp + 1 + kEpilogueWarps + kEncodeWarps) {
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
            // Once the packet is in shared memory its ring slot may be refilled by the key CTA. The
            // copy has completed (all its reads performed) when packet_full flips, so the count
            // needs no release fence.
            common::cta_mbarrier_wait(&sm.packet_full[b], (chunk / kPacketBuffers) & 1);
            if (!lane) atomicAdd(p.consumed + s, 1U);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Key CTA (one per Q/K head): Q/K convolution + L2 norm, and the control packets of both value
// heads of the group (register_direct::prepare_kernel math), published through the global ring.
// ---------------------------------------------------------------------------------------------

// Q/K convolution + L2 norm (power-of-two part applied to the stored rows) of rows row0,
// row0 + kConvWarps, ... of the chunk.
__device__ __forceinline__ void convolve_qk(KeyShared& sm, const Params& p, int chunk, int row0,
                                            int lane) {
    const int T = p.tokens;
    const int slot = chunk % kStages, b = chunk % kQkBuffers, start = chunk * kChunkSize;
    common::cta_mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
    const auto& st   = sm.stage[slot];
    const bool first = chunk == 0;
    const int c      = lane * 8;
    uint4 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = common::load_vec<uint4>(&sm.weight_qk[j][c]);
    static_assert(kChunkSize % kConvWarps == 0);
#pragma unroll
    for (int ri = 0; ri < kChunkSize / kConvWarps; ++ri) {
        const int row = row0 + ri * kConvWarps;
        uint4 out     = make_uint4(0U, 0U, 0U, 0U);
        float o[8];
        // Rows past T convolve stale stage rows; their outputs are replaced by zeros below.
        {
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
                        for (int e = 0; e < 8; ++e) x[j][e] = bf(hb[e]);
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
            if (start + row >= T) {
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = 0.F;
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
    }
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
    const int tile   = group * kControlWarps + cw; // K·K^T / Q·K^T tile of this warp, if < 4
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
        // The dot products do not depend on the value head: computed once, one tile per warp.
        float* kkm = sm.kk[chunk & 1];
        float* qkm = sm.qk_dot[chunk & 1];
        static_assert(kGroup * kControlWarps >= 4);
        if (tile < 4) {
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
        } else if (lane < kChunkSize) {
            // Gate prefix sums of value head tile - 4, on the warps without a dot tile.
            static_assert(kGroup * kControlWarps - 4 == kGroup);
            const int pg   = tile - 4;
            auto& pctl     = sm.packet[b].control[pg];
            const int lt   = lane;
            float gate     = gt.g[lt][pg];
#pragma unroll
            for (int stride = 1; stride < 16; stride *= 2) {
                const auto prev = __shfl_up_sync(0xffff, gate, stride, 16);
                if (lt >= stride) gate += prev;
            }
            sm.gsum[pg][lt]       = gate;
            const float prefix    = common::exp2_approx(gate * common::kLog2E);
            pctl.prefix[lt]       = prefix;
            pctl.key_prefix[lt]   = prefix * ks[lt];
            pctl.query_prefix[lt] = prefix * qs[lt];
            const auto last       = __shfl_sync(0xffff, gate, 15, 16);
            pctl.suffix[lt]       = common::exp2_approx((last - gate) * common::kLog2E) * ks[lt];
        }
        control_barrier_all();
#pragma unroll
        for (int k = 0; k < (kChunkSize * kChunkSize + kControlWarps * 32 - 1) / (kControlWarps * 32); ++k) {
            const int e = ctid + k * kControlWarps * 32;
            if (e < kChunkSize * kChunkSize) {
                const int r = e / 16, c = e % 16;
                const float decay =
                    r >= c ? common::exp2_approx((gsum[r] - gsum[c]) * common::kLog2E) : 0.F;
                lower[r * 16 + c] = r > c ? gt.beta[r][group] * kkm[r * 16 + c] * decay : 0.F;
                ctl.mqk[control_fragment_index(r, c)] = qkm[r * 16 + c] * decay;
            }
        }
        control_barrier(group);
        // Forward substitution, one row per thread with the row in registers. Step j only changes
        // columns c < j (lower[j][c] is +0 elsewhere, and fmaf(-coeff, +0, v) == v there), and
        // steps j > row have coeff == +0, so this is prepare_kernel's fmaf sequence element by
        // element.
        if (cw == 0 && lane < kChunkSize) {
            const int r = lane;
            float v[kChunkSize];
#pragma unroll
            for (int c = 0; c < kChunkSize; ++c) v[c] = float(c == r);
#pragma unroll
            for (int j = kChunkSize - 1; j > 0; --j) {
                const float coeff = v[j];
#pragma unroll
                for (int c = 0; c < j; ++c) v[c] = fmaf(-coeff, lower[j * 16 + c], v[c]);
            }
#pragma unroll
            for (int c = 0; c < kChunkSize; ++c)
                ctl.solve[control_fragment_index(r, c)] = v[c] * gt.beta[c][group];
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
            common::cta_mbarrier_init(&sm.empty[j], kConvWarps);
        }
        for (int j = 0; j < kGateRing; ++j) {
            common::cta_mbarrier_init(&sm.gate_full[j], 32);
            common::cta_mbarrier_init(&sm.gate_empty[j], kGroup * kControlWarps);
        }
        for (int j = 0; j < kQkBuffers; ++j) {
            common::cta_mbarrier_init(&sm.qk_full[j], kConvWarps);
            common::cta_mbarrier_init(&sm.ctl_full[j], kGroup * kControlWarps);
            common::cta_mbarrier_init(&sm.packet_empty[j], 1);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (warp < kConvWarps) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int b = chunk % kQkBuffers;
            if (chunk >= kQkBuffers)
                common::cta_mbarrier_wait(&sm.packet_empty[b], ((chunk / kQkBuffers) - 1) & 1);
            convolve_qk(sm, p, chunk, warp, lane);
        }
    } else if (warp == kConvWarps) {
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
    } else if (warp < kConvWarps + 1 + kGroup * kControlWarps) {
        const int w = warp - kConvWarps - 1;
        control_warps(sm, p, w / kControlWarps, w % kControlWarps, lane);
    } else if (warp == kConvWarps + 1 + kGroup * kControlWarps) {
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
            static_assert(sizeof(Packet) % (16 * 32) == 0);
#pragma unroll 5
            for (int i = 0; i < int(sizeof(Packet)) / (16 * 32); ++i) dst[lane + 32 * i] = src[lane + 32 * i];
            // The shared buffer is free once every lane has read it. The release by lane 0 covers
            // the other lanes' stores through the warp barrier (release is cumulative).
            __syncwarp();
            if (!lane) {
                common::cta_mbarrier_arrive(&sm.packet_empty[b]);
                store_release(p.ready + s, unsigned(chunk + 1));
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
    l.counter  = 0;
    l.ready    = align256(l.counter + chunks * sizeof(unsigned));
    l.consumed = align256(l.ready + slots * sizeof(unsigned));
    l.ring     = align256(l.consumed + slots * sizeof(unsigned));
    l.amax     = align256(l.ring + slots * sizeof(Packet)); // written before it is read
    l.total    = align256(l.amax + static_cast<std::size_t>(tokens) * kValueHeads * sizeof(unsigned));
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
    CUDA_CHECK(cudaMemsetAsync(base + layout.counter, 0, layout.ring - layout.counter, stream));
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
