// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {

// One token of the four-stream residual: 4 x 2048 values in a 16384-byte slot. The packed
// form keeps every slot at its BF16 position and uses only its leading bytes.
inline constexpr int kSlotBytes    = 4 * 2048 * 2;
inline constexpr int kTokenValues  = 4 * 2048;

// Group scale: unsigned 8-bit float with five exponent bits (bias kScaleBias) and three
// mantissa bits. Code c decodes to 2^((c >> 3) - kScaleBias) * (1 + (c & 7) / 8). Encoders
// round the scale up, so every group value fits the integer range; codes below 8 are unused.
inline constexpr int kScaleBias = 18;

__device__ __forceinline__ float group_scale_value(std::uint32_t code) {
    return __uint_as_float((((code >> 3) + 127U - kScaleBias) << 23) | ((code & 7U) << 20));
}

__device__ __forceinline__ std::uint32_t group_scale_code(float maximum, float inverse_limit) {
    const std::uint32_t bits = (__float_as_uint(maximum * inverse_limit) + 0xFFFFFU) & ~0xFFFFFU;
    const int exponent       = int(bits >> 23) - 127 + kScaleBias;
    if (exponent < 1) return 8U;
    if (exponent > 31) return 255U;
    return (std::uint32_t(exponent) << 3) | ((bits >> 20) & 7U);
}

__device__ __forceinline__ uint4 load_hinted(const void* address, std::uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address), "l"(policy));
    return v;
}

__device__ __forceinline__ std::uint32_t load_hinted_word(const void* address, std::uint64_t policy) {
    std::uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(address), "l"(policy));
    return v;
}

__device__ __forceinline__ void store_hinted(void* address, uint4 v, std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(address),
                 "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ void store_hinted_word(void* address, std::uint32_t v, std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" ::"l"(address), "r"(v), "l"(policy)
                 : "memory");
}

// One-dimensional bulk copy into shared memory, completing on an mbarrier transaction count.
__device__ __forceinline__ void bulk_load(void* destination, const void* source, std::uint32_t bytes,
                                          std::uint64_t* barrier, std::uint64_t policy) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1], %2, [%3], %4;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(destination))),
                 "l"(source), "r"(bytes), "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(barrier))),
                 "l"(policy)
                 : "memory");
}

// Per-thread view of a token slot used by the prefill kernels: 128 threads per token, thread t
// owning features [16t, 16t+16) of all four streams (64 values, v[s][i]).
inline constexpr int kSlotThreads  = 128;
inline constexpr int kThreadValues = 16;

template <int Bits>
struct SlotCodec;

// The plain BF16 slot: stream s of thread t at bytes s*4096 + 32t.
template <>
struct SlotCodec<16> {
    struct Raw {
        uint4 w[4][2];
    };

    __device__ static Raw load(const std::uint8_t* slot, int t, std::uint64_t policy) {
        Raw r;
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int h = 0; h < 2; ++h) r.w[s][h] = load_hinted(slot + s * 4096 + t * 32 + h * 16, policy);
        return r;
    }

    static constexpr int kBytes = kSlotBytes;

    __device__ static Raw load_shared(const std::uint8_t* slot, int t) {
        Raw r;
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int h = 0; h < 2; ++h) r.w[s][h] = *reinterpret_cast<const uint4*>(slot + s * 4096 + t * 32 + h * 16);
        return r;
    }

    __device__ static void decode(const Raw& r, int s, float (&v)[16]) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t words[4]{r.w[s][h].x, r.w[s][h].y, r.w[s][h].z, r.w[s][h].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[h * 8 + e * 2]     = __uint_as_float(words[e] << 16);
                v[h * 8 + e * 2 + 1] = __uint_as_float(words[e] & 0xFFFF0000U);
            }
        }
    }

    // Values are exact BF16 words.
    __device__ static void store(std::uint8_t* slot, int t, const float (&v)[4][16], std::uint64_t policy) {
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                std::uint32_t words[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    words[e] = __byte_perm(__float_as_uint(v[s][h * 8 + e * 2]),
                                           __float_as_uint(v[s][h * 8 + e * 2 + 1]), 0x7632);
                store_hinted(slot + s * 4096 + t * 32 + h * 16,
                             make_uint4(words[0], words[1], words[2], words[3]), policy);
            }
    }
};

// Six-bit offset-binary codes (q + 32, q in [-31, 31]) over groups of 32 values (features
// [32p, 32p+32) of one stream, shared by threads 2p and 2p+1). Thread t stores its 64 codes
// in bytes [48t, 48t+48): per stream, two words of low nibbles and one word of high bit pairs.
// The four group scales of thread pair p follow at 6144 + 4p (byte s for stream s).
template <>
struct SlotCodec<6> {
    static constexpr int kLimit       = 31;
    static constexpr int kScaleOffset = kSlotThreads * 48;
    static constexpr int kBytes       = kScaleOffset + kSlotThreads / 2 * 4;

    struct Raw {
        uint4 c[3];
        std::uint32_t scales;
    };

    __device__ static Raw load(const std::uint8_t* slot, int t, std::uint64_t policy) {
        Raw r;
#pragma unroll
        for (int q = 0; q < 3; ++q) r.c[q] = load_hinted(slot + t * 48 + q * 16, policy);
        r.scales = load_hinted_word(slot + kScaleOffset + (t >> 1) * 4, policy);
        return r;
    }

    __device__ static Raw load_shared(const std::uint8_t* slot, int t) {
        Raw r;
#pragma unroll
        for (int q = 0; q < 3; ++q) r.c[q] = *reinterpret_cast<const uint4*>(slot + t * 48 + q * 16);
        r.scales = *reinterpret_cast<const std::uint32_t*>(slot + kScaleOffset + (t >> 1) * 4);
        return r;
    }

    __device__ static std::uint32_t word(const Raw& r, int i) { return (&r.c[i >> 2].x)[i & 3]; }

    // Codes of values 4k..4k+3 as bytes of one word from the two nibble words and the bit pairs.
    __device__ static void expand(std::uint32_t n0, std::uint32_t n1, std::uint32_t h,
                                  std::uint32_t (&q)[4]) {
        q[0] = (n0 & 0x0F0F0F0FU) | ((h << 4) & 0x30303030U);
        q[1] = ((n0 >> 4) & 0x0F0F0F0FU) | ((h << 2) & 0x30303030U);
        q[2] = (n1 & 0x0F0F0F0FU) | (h & 0x30303030U);
        q[3] = ((n1 >> 4) & 0x0F0F0F0FU) | ((h >> 2) & 0x30303030U);
    }

    __device__ static void decode(const Raw& r, int s, float (&v)[16]) {
        const float scale = group_scale_value((r.scales >> (8 * s)) & 0xFFU);
        std::uint32_t q[4];
        expand(word(r, 3 * s), word(r, 3 * s + 1), word(r, 3 * s + 2), q);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                // 0x4B400000 | code is 1.5 * 2^23 + code.
                const float f = __uint_as_float(__byte_perm(q[k], 0x4B400000U, 0x7650 + b));
                v[4 * k + b]  = (f - 12582944.F) * scale;
            }
    }

    // All four streams; the group maximum meets its partner thread across lane bit 0.
    __device__ static void store(std::uint8_t* slot, int t, const float (&v)[4][16], std::uint64_t policy) {
        std::uint32_t words[12], scales = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float maximum = 0.F;
#pragma unroll
            for (int i = 0; i < 16; ++i) maximum = fmaxf(maximum, fabsf(v[s][i]));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xFFFFFFFFU, maximum, 1));
            const std::uint32_t code = group_scale_code(maximum, 1.F / kLimit);
            const float inverse      = __fdividef(1.F, group_scale_value(code));
            scales |= code << (8 * s);
            std::uint32_t q[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                std::uint32_t b[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    b[e] = __float_as_uint(fmaf(v[s][4 * k + e], inverse, 12582944.F));
                q[k] = __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410);
            }
            words[3 * s]     = (q[0] & 0x0F0F0F0FU) | ((q[1] << 4) & 0xF0F0F0F0U);
            words[3 * s + 1] = (q[2] & 0x0F0F0F0FU) | ((q[3] << 4) & 0xF0F0F0F0U);
            words[3 * s + 2] = ((q[0] >> 4) & 0x03030303U) | ((q[1] >> 2) & 0x0C0C0C0CU) |
                               (q[2] & 0x30303030U) | ((q[3] << 2) & 0xC0C0C0C0U);
        }
#pragma unroll
        for (int c = 0; c < 3; ++c)
            store_hinted(slot + t * 48 + c * 16,
                         make_uint4(words[4 * c], words[4 * c + 1], words[4 * c + 2], words[4 * c + 3]), policy);
        if ((t & 1) == 0) store_hinted_word(slot + kScaleOffset + (t >> 1) * 4, scales, policy);
    }
};

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
