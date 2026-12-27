// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

// QSA prefill block-union attention, version 2 (FP8 E4M3 G128/UE8M0 KV cache).
//
// Consumes the eight-query union descriptors of classify_tiles: every query attends to exactly its
// selected tokens (per-token membership bits).
//
// Numerics: both MMAs run on E4M3 (m16n8k32) with FP32 accumulation.
//  * QK^T: Q is quantized to E4M3 with one FP32 scale per row (amax / 448); K stays in its cache
//    codes and the UE8M0 group exponents are the block scales of a block-scaled MMA.
//  * PV: the probabilities (FP32, against the running maximum, <= 1) are scaled by
//    448 * 2^(e_v - vmax) per token and 128-dim group, where vmax is the warp's running maximum V
//    exponent, and quantized to E4M3; the accumulator is rescaled exactly when vmax grows and
//    unscaled in the epilogue. The softmax sums use the unquantized probabilities.
//
// Schedule:
//  * each warp owns two queries x eight heads = 16 MMA rows;
//  * K/V stay FP8 in shared memory and feed the FP8 MMAs directly (K through ldmatrix.b16, V
//    through ldmatrix.b16.trans plus a byte permute);
//  * a three-stage cp.async ring with a single barrier per 32-key tile, two CTAs per SM;
//  * block descriptors and page-table entries are prefetched by cp.async several tiles ahead, so
//    the copies never wait on a dependent table lookup; 32-key tiles that neither query of a warp
//    selects are skipped by that warp;
//  * unions of up to kLimit blocks (instead of 1280) stay on this path.

#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/cache.cuh"

namespace ninfer::ops::detail::qsa::union_v2 {

inline constexpr int kWarps = 4, kThreads = kWarps * 32, kKeys = 32, kStages = 3;
// Descriptor ring holds tiles t+2 .. t+6, the page ring t+2 .. t+4 (see the main loop).
inline constexpr int kDescStages = 5, kPageStages = 3;
// Largest union the v2 kernel accepts: classify probes a 2048-slot table and checks the limit after
// each round of up to 256 insertions, so limit + 256 must stay below 2048.
inline constexpr int kLimit = 1664;

struct Shared {
    union {
        alignas(16) unsigned char kv[kStages][2][kKeys * 256]; // [stage][K|V][row*256 swizzled]
        struct {                                               // prologue only
            alignas(16) unsigned short queries[8 * 8 * 256];
            float2 rotary[8][32]; // deferred query transform: coefficients per query
        } prologue;
    };
    alignas(16) unsigned char scales[kStages][2][kKeys * 2]; // UE8M0 [stage][K|V][row*2 + group]
    unsigned mask[kStages][kKeys / 4];                       // membership per four-token block
    // Block descriptors (fetched four tiles ahead of the K/V copy) and their page-table entries
    // (two tiles ahead), so the copies never wait on a dependent global load.
    alignas(16) SparseGqaUnionTile::Block desc[kDescStages][kKeys / 4];
    alignas(16) std::int64_t page[kPageStages][kKeys / 4];
};

// Transposed 16x16 byte matrices: thread i addresses row i of matrix i / 16; register pair
// {d0, d1} (matrix 0) and {d2, d3} (matrix 1) hold, per thread, rows 4l .. 4l+3 of columns g
// (d0, d2) and g + 8 (d1, d3): the B fragments of m16n8k32 for k = row.
__device__ __forceinline__ void ldmatrix_b8_x2_t(unsigned& d0, unsigned& d1, unsigned& d2, unsigned& d3,
                                                 unsigned address) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(address));
}

__device__ __forceinline__ unsigned pack_e4m3x4(float a, float b, float c, float d) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return unsigned(lo) | (unsigned(hi) << 16);
}

// Not volatile: lets the compiler interleave independent MMA chains.
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// QK^T with the K group exponents as UE8M0 block scales of B (lane 4g supplies column g from byte 0
// of `scale`); the A (query) scales are one.
__device__ __forceinline__ void mma_e4m3_scaled_keys(float (&c)[4], const unsigned (&a)[4],
                                                     unsigned b0, unsigned b1, unsigned scale) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
        "f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, "
        "{0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7f7f7f7fu),
          "r"(scale));
}

// kv::normalized_hadamard_d256_contiguous_inplace (lane l holds features 8l .. 8l+7) with each lane
// butterfly as one FMA: peer + sign * value, sign = +1 or -1, rounds exactly as value + peer or
// peer - value there, so the result is bit-identical.
__device__ __forceinline__ void hadamard_d256_contiguous(float (&values)[8], int lane) {
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int i = 0; i < span; ++i) {
                const float low = values[base + i], high = values[base + i + span];
                values[base + i]        = __fadd_rn(low, high);
                values[base + i + span] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float sign = (lane & stride) ? -1.f : 1.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            values[i] = __fmaf_rn(sign, values[i], __shfl_xor_sync(0xffffffffu, values[i], stride));
    }
#pragma unroll
    for (float& x : values) x = __fmul_rn(x, 0x1p-4f);
}

template <KvCacheStorage Storage, bool Ragged>
__launch_bounds__(kThreads, 2) __global__
    void prefill_kernel(const __grid_constant__ SparseGqaKernelArguments<EightHeadGeometry, Ragged> a,
                        int queries) {
    using Tile = SparseGqaUnionTile;
    extern __shared__ __align__(16) unsigned char raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(raw_shared);

    // Later prefix tiles have the longest histories; schedule them first.
    const int group = int(gridDim.x) - 1 - int(blockIdx.x), head = blockIdx.z;
    const auto& tile = a.union_tiles[group];
    const int count  = tile.count;
    if (count < 0) return; // fallback and split tiles are handled by the other passes
    const int offset      = a.union_start(group);
    const auto first      = a.begin + offset;
    const int packed      = min(8, a.union_rows() ? a.tokens - offset % a.tokens : queries - offset);
    const auto last       = a.packet_end(first, packed);
    const unsigned active = tile.live;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, l = lane & 3;
    const int tiles = (count * 4 + kKeys - 1) / kKeys;

    const std::int64_t table_base = std::int64_t(a.table_row(first)) * a.table_stride;
    const auto issue_desc = [&](int t, int desc_slot) {
        if (tid < 8) {
            const int ordinal = t * 8 + tid;
            const bool any    = ordinal < count;
            common::cp_async_zfill<8>(&s.desc[desc_slot][tid],
                                      any ? &tile.blocks[ordinal] : tile.blocks, any ? 8 : 0);
        }
    };
    // Reads the landed descriptors of tile t, fetches their page-table entries.
    const auto issue_page = [&](int t, int desc_slot, int page_slot) {
        if (tid < 8) {
            const int ordinal = t * 8 + tid;
            const bool any    = ordinal < count;
            const auto* src   = a.tables + (any ? table_base + s.desc[desc_slot][tid].id / 16 : 0);
            common::cp_async_zfill<8>(&s.page[page_slot][tid], src, any ? 8 : 0);
        }
    };
    // Each thread copies one 16-byte chunk of the four token rows of one block per tile, for K and
    // for V: block tid / 16, chunk tid % 16; the first thread of each block also fetches its
    // membership and scales. K rows b*4 + r land at chunk position chunk ^ (row & 7), V rows at
    // chunk ^ (row & 7) ^ ((row & 8) >> 1): the transposed V reads address keys k and k + 8 in the
    // same eight-lane phase.
    const int copy_block = tid >> 4, copy_chunk = tid & 15;
    const int copy_swizzle  = copy_chunk ^ ((copy_block & 1) << 2);
    const int value_swizzle = copy_swizzle ^ (((copy_block >> 1) & 1) << 2);
    const std::int64_t key_offset   = head * a.key.head + copy_chunk * 16;
    const std::int64_t value_offset = head * a.value.head + copy_chunk * 16;
    // Copies with no selected token keep their (valid: zero-filled descriptors and page entries
    // address the first page) source address and read nothing. The membership words and scales of
    // the tile's eight blocks are fetched by lanes 0..7 of one warp, rotating with the tile.
    const auto issue = [&](int t, int st, int desc_slot, int page_slot) {
        const auto block        = s.desc[desc_slot][copy_block];
        const unsigned member   = block.membership;
        const std::int64_t page = s.page[page_slot][copy_block];
        const int first_row     = int(unsigned(block.id) % 16u) * 4;
        if (warp == (t & 3) && lane < 8) {
            const auto own          = s.desc[desc_slot][lane];
            const std::int64_t base = s.page[page_slot][lane];
            const int row           = int(unsigned(own.id) % 16u) * 4;
            const int bytes         = own.membership != 0 ? 8 : 0;
            s.mask[st][lane]        = own.membership;
            common::cp_async_zfill<8>(&s.scales[st][0][lane * 8],
                                      a.key_scale.data + base + row * a.key_scale.row + head * a.key_scale.head,
                                      bytes);
            common::cp_async_zfill<8>(&s.scales[st][1][lane * 8],
                                      a.value_scale.data + base + row * a.value_scale.row +
                                          head * a.value_scale.head,
                                      bytes);
        }
        const auto* key_src   = a.key.data + page + first_row * a.key.row + key_offset;
        const auto* value_src = a.value.data + page + first_row * a.value.row + value_offset;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int bytes = (member >> (8 * r)) & 0xffu ? 16 : 0;
            const int row   = (copy_block * 4 + r) * 256;
            common::cp_async_zfill<16, Cache::cg>(&s.kv[st][0][row + ((copy_swizzle ^ r) << 4)],
                                                  key_src + r * a.key.row, bytes);
            common::cp_async_zfill<16, Cache::cg>(&s.kv[st][1][row + ((value_swizzle ^ r) << 4)],
                                                  value_src + r * a.value.row, bytes);
        }
    };

    // Prologue: the descriptors of tiles 0..3 load with the queries, the page entries of tiles 0..1
    // while the queries are quantized; then the main loop's issue schedule runs for t = -2, -1 so
    // tiles 0 and 1 are in flight before compute.
#pragma unroll
    for (int t = 0; t < 4; ++t) issue_desc(t, t);
    common::cp_commit();
    if (a.transform.norm) {
        // Deferred query transform. The raw head rows (query row / 8, head row % 8) land in their
        // own 512-byte slots of the query tile by cp.async, all at once, while the rotary
        // coefficients are evaluated; each warp then transforms rows warp + 4k in place.
        const auto live = [&](int local) {
            return local < packed && first + local < last && ((active >> local) & 1u);
        };
        for (int c = tid; c < 8 * 8 * 32; c += kThreads) {
            const int row = c / 32, chunk = c % 32, local = row / 8;
            const bool any = live(local);
            common::cp_async_zfill<16, Cache::cg>(
                s.prologue.queries + row * 256 + chunk * 8,
                any ? a.query + ((first + local) * a.query_heads + head * 8 + row % 8) * 256 +
                          chunk * 8
                    : a.query,
                any ? 16 : 0);
        }
        common::cp_commit();
        // Rotary coefficients of the eight queries, evaluated once for all their heads.
        for (int e = tid; e < 8 * 32; e += kThreads) {
            const int local = e / 32;
            float2 c        = make_float2(0.f, 1.f);
            if (local < packed && first + local < last)
                c = sparse_gqa_query_rotary(a, first + local, e % 32);
            s.prologue.rotary[local][e % 32] = c;
        }
        common::cp_wait<0>();
        __syncthreads();
        // Two rows per step (independent chains). Lane l keeps features 8l .. 8l+7 throughout:
        // the raw words, the BF16 rounding qsa_prepare stores, and the contiguous-layout Hadamard
        // (the same butterflies and rounding as the strided one), so one 16-byte store per row.
#pragma unroll 1
        for (int row = warp; row < 8 * 8; row += 2 * kWarps) {
            uint4 raw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                raw[h] = reinterpret_cast<const uint4*>(s.prologue.queries + (row + h * kWarps) * 256)[lane];
            unsigned packed_row[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int local         = (row + h * kWarps) / 8;
                const unsigned words[4] = {raw[h].x, raw[h].y, raw[h].z, raw[h].w};
                float x[8];
                vector_norm_rotate_words<256, true>(words, a.transform.norm, a.transform.epsilon,
                                                    s.prologue.rotary[local], lane, x);
#pragma unroll
                for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
                hadamard_d256_contiguous(x, lane);
                const bool any = live(local);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 pair = __floats2half2_rn(x[2 * i], x[2 * i + 1]);
                    packed_row[h][i]   = any ? *reinterpret_cast<const unsigned*>(&pair) : 0u;
                }
            }
            __syncwarp(); // every lane has read its raw chunks
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = row + h * kWarps;
                *reinterpret_cast<uint4*>(s.prologue.queries + r * 256 + common::swizzle_xor_64(r, 8 * lane)) =
                    make_uint4(packed_row[h][0], packed_row[h][1], packed_row[h][2], packed_row[h][3]);
            }
        }
        __syncthreads();
    } else {
        sparse_gqa_prepare_query<Storage, kWarps, 8, 8>(a, first, last, head, s.prologue.queries,
                                                        active);
    }
    common::cp_wait<0>();
    __syncthreads();
    issue_page(0, 0, 0);
    issue_page(1, 1, 1);
    common::cp_commit();
    // Rows warp*16 + g (query 2w) and +8 (query 2w+1), head g. Head dims 16c + 4l .. +3 hold the
    // MMA k slots {2l, 2l+1, 2l+8, 2l+9}: the same permutation the FP8 K fragments carry.
    // Q is quantized to E4M3 with one FP32 scale per row (amax / 448): the QK^T MMA runs on FP8
    // (m16n8k32) straight from the FP8 K tile. A fragment of k-step s: rows g / g+8, dims
    // 32s + 4l .. +3 and 32s + 16 + 4l .. +3.
    unsigned qf[8][4];
    float q_scale[2];
    {
        const int r0 = warp * 16 + g, r1 = r0 + 8;
        float x[2][16][4];
        float amax[2] = {0.f, 0.f};
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int d = 16 * c + 4 * l;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r   = h ? r1 : r0;
                const uint2 v = common::load_vec<uint2>(s.prologue.queries + r * 256 + common::swizzle_xor_64(r, d));
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                x[h][c][0] = lo.x;
                x[h][c][1] = lo.y;
                x[h][c][2] = hi.x;
                x[h][c][3] = hi.y;
#pragma unroll
                for (int i = 0; i < 4; ++i) amax[h] = fmaxf(amax[h], fabsf(x[h][c][i]));
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            amax[h]          = fmaxf(amax[h], __shfl_xor_sync(0xffffffffu, amax[h], 1));
            amax[h]          = fmaxf(amax[h], __shfl_xor_sync(0xffffffffu, amax[h], 2));
            q_scale[h]       = amax[h] > 0.f ? amax[h] / 448.f : 1.f;
            const float inv  = 1.f / q_scale[h];
#pragma unroll
            for (int c = 0; c < 16; ++c)
                qf[c / 2][(c & 1) * 2 + h] = pack_e4m3x4(x[h][c][0] * inv, x[h][c][1] * inv,
                                                         x[h][c][2] * inv, x[h][c][3] * inv);
        }
    }
    common::cp_wait<0>();
    __syncthreads(); // page entries landed; the query tile (aliased by the K/V ring) is consumed

#pragma unroll
    for (int t = -2; t < 0; ++t) {
        if (t == -1) __syncthreads(); // desc slot 0 and page slot 0 are reused below
        if (t + 2 < tiles) issue(t + 2, (t + 2) % kStages, (t + 2) % kDescStages, (t + 2) % kPageStages);
        if (t + 4 < tiles) issue_page(t + 4, (t + 4) % kDescStages, (t + 4) % kPageStages);
        if (t + 6 < tiles) issue_desc(t + 6, (t + 6) % kDescStages);
        common::cp_commit();
    }

    // Softmax scale log2(e) / 16 times the row's Q scale: the scores and maxima stay in Q-code units.
    const float row_scale[2] = {common::kLog2E / 16 * q_scale[0], common::kLog2E / 16 * q_scale[1]};
    float acc[32][4]{};
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {0.f, 0.f};
    int vmax[2] = {0, 0}; // running maximum V group exponent per 128-dim half
    const unsigned warp_bits = 0x03030303u << (2 * warp);
    // Key of MMA k slot `lane` in the P fragments: slot 16h + 4l + m holds key
    // 16h + 2l + (m & 1) + 8 (m >> 1).
    const int value_key = 16 * (lane >> 4) + 2 * ((lane >> 2) & 3) + (lane & 1) + 8 * ((lane >> 1) & 1);
    const int value_key_swizzle = (value_key & 7) ^ ((value_key & 8) >> 1);

    // Ring slots: st = t % 3 (K/V, and page entries of t + 3), d2 = (t + 2) % 5, d4 = (t + 4) % 5,
    // d6 = (t + 6) % 5, p1 = (t + 1) % 3 = (t + 4) % 3, p2 = (t + 2) % 3.
    int st = 0, d2 = 2, d4 = 4, d6 = 1, p1 = 1, p2 = 2;
#pragma unroll 1
    for (int t = 0; t < tiles; ++t, st = p1, p1 = p2, p2 = (p2 == 2 ? 0 : p2 + 1),
             d2 = (d2 == 4 ? 0 : d2 + 1), d4 = (d4 == 4 ? 0 : d4 + 1), d6 = (d6 == 4 ? 0 : d6 + 1)) {
        common::cp_wait<kStages - 2>();
        __syncthreads();
        // One group per iteration: K/V of t+2, page entries of t+4, descriptors of t+6. After the
        // wait above every group committed two or more iterations ago has landed, which covers
        // the descriptors and page entries each of these reads. Slots overwritten here were last
        // read before this iteration's barrier.
        if (t + 2 < tiles) issue(t + 2, p2, d2, p2);
        if (t + 4 < tiles) issue_page(t + 4, d4, p1);
        if (t + 6 < tiles) issue_desc(t + 6, d6);
        common::cp_commit();

        const unsigned char* K   = s.kv[st][0];
        const unsigned char* V   = s.kv[st][1];
        const unsigned* mask     = s.mask[st];
        const unsigned char* ksc = s.scales[st][0];
        const unsigned char* vsc = s.scales[st][1];
        if (!(((mask[0] | mask[1] | mask[2] | mask[3] | mask[4] | mask[5] | mask[6] | mask[7]) &
               warp_bits)))
            continue; // neither query of this warp selects a token of this tile

        // K: one ldmatrix.b16 per n-block and 64 head dims gives four k-steps of FP8 codes for
        // key 8j+g. The UE8M0 group exponents of key 8j+g (dims 0..127: byte 0 of kexp[j], dims
        // 128..255: byte 0 of kexp[j] >> 8) are the B block scales of its MMA column, so the FP32
        // scores come out of the MMAs already scaled.
        unsigned kexp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            kexp[j] = *reinterpret_cast<const unsigned short*>(ksc + (8 * j + g) * 2);
        float score[4][4]{};
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            // ldmatrix.b16 on the FP8 rows: r[j][m] = key 8j+g, bytes 16(4c4+m) + 4l .. +3, i.e.
            // the B fragment {b0, b1} of k-step 2c4 + m/2 is {r[j][m], r[j][m+1]} for m = 0, 2.
            unsigned r[4][4];
            const int chunk = 4 * c4 + (lane >> 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = 8 * j + (lane & 7);
                common::ldmatrix_x4(r[j][0], r[j][1], r[j][2], r[j][3],
                                    common::smem_addr(K + row * 256 + ((chunk ^ (row & 7)) << 4)));
            }
#pragma unroll
            for (int m = 0; m < 4; m += 2) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_e4m3_scaled_keys(score[j], qf[2 * c4 + m / 2], r[j][m], r[j][m + 1],
                                         c4 < 2 ? kexp[j] : kexp[j] >> 8);
            }
        }

        // Membership: key 8j + 2l + (i&1) lies in block 2j + (l>>1); row half i>>1 is query
        // bit 2*warp + (i>>1).
        float tile_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = mask[2 * j + (l >> 1)] >> (16 * (l & 1) + 2 * warp);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!((word >> (8 * (i & 1) + (i >> 1))) & 1u)) score[j][i] = -CUDART_INF_F;
                tile_max[i >> 1] = fmaxf(tile_max[i >> 1], score[j][i]);
            }
        }
        float previous[2], reference[2];
        bool grow = false;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = tile_max[r];
            m       = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m       = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float next = fmaxf(maximum[r], m);
            reference[r]     = next == -CUDART_INF_F ? 0.f : next * row_scale[r];
            grow             = grow || next != maximum[r];
            previous[r]      = maximum[r];
            maximum[r]       = next;
        }
        // V group exponents of this thread's keys 8j + 2l + b (zero where no query of the tile
        // selects the token); the warp keeps a running maximum per 128-dim group, vmax.
        int ve[4][2][2];
        int tile_vmax[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned e = *reinterpret_cast<const unsigned*>(vsc + (8 * j + 2 * l) * 2);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int key      = 8 * j + 2 * l + b;
                const bool present = (mask[key >> 2] >> (8 * (key & 3))) & 0xffu;
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    ve[j][b][grp]  = present ? int((e >> (16 * b + 8 * grp)) & 0xffu) : 0;
                    tile_vmax[grp] = max(tile_vmax[grp], ve[j][b][grp]);
                }
            }
        }
        int previous_vmax[2];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            int m = tile_vmax[grp];
            m     = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m     = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
            grow  = grow || m > vmax[grp];
            previous_vmax[grp] = vmax[grp];
            vmax[grp]          = max(vmax[grp], m);
        }

        // Probabilities against the running maximum (<= 1); the FP32 sums use them unquantized.
        float tile_sum[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                score[j][i] =
                    common::exp2_approx_ftz(__fmaf_rn(score[j][i], row_scale[i >> 1], -reference[i >> 1]));
                tile_sum[i >> 1] += score[j][i];
            }
        }
        // Rescale only when a row maximum or a V group exponent of the warp grew in this tile (a
        // warp-uniform branch: most tiles skip it).
        if (__any_sync(0xffffffffu, grow)) {
            float alpha[2], rescale[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                alpha[r] = previous[r] == maximum[r]
                               ? 1.f
                               : common::exp2_approx_ftz(__fmaf_rn(previous[r], row_scale[r], -reference[r]));
                sum[r]   = __fmaf_rn(sum[r], alpha[r], tile_sum[r]);
            }
#pragma unroll
            for (int grp = 0; grp < 2; ++grp)
                rescale[grp] = vmax[grp] > previous_vmax[grp]
                                   ? __int_as_float(max(1, 127 + previous_vmax[grp] - vmax[grp]) << 23)
                                   : 1.f;
#pragma unroll
            for (int n = 0; n < 32; ++n) {
                const float f0 = alpha[0] * rescale[n >> 4], f1 = alpha[1] * rescale[n >> 4];
                acc[n][0] *= f0;
                acc[n][1] *= f0;
                acc[n][2] *= f1;
                acc[n][3] *= f1;
            }
        } else {
            sum[0] += tile_sum[0];
            sum[1] += tile_sum[1];
        }

        // PV on FP8: A = P * 448 * 2^(e_v - vmax) per 128-dim group (E4M3, <= 448), B = the V
        // codes. MMA k slots 4l .. 4l+3 hold keys {2l, 2l+1, 2l+8, 2l+9} (+16 for a2/a3): the C
        // layout of the QK scores, and what ldmatrix.b16.trans plus a byte permute give for V.
        unsigned pa[2][4];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            // 448 * 2^(e - vmax) = 1.75 * 2^(8 + e - vmax), built in the exponent field; it is zero
            // (or a subnormal that the E4M3 rounding below flushes) when e - vmax < -134.
            const int bias = ((135 - vmax[grp]) << 23) + 0x600000;
            float w[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 2; ++b) w[j][b] = __int_as_float(max(0, (ve[j][b][grp] << 23) + bias));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j0 = 2 * h, j1 = 2 * h + 1;
                pa[grp][2 * h]     = pack_e4m3x4(score[j0][0] * w[j0][0], score[j0][1] * w[j0][1],
                                                 score[j1][0] * w[j1][0], score[j1][1] * w[j1][1]);
                pa[grp][2 * h + 1] = pack_e4m3x4(score[j0][2] * w[j0][0], score[j0][3] * w[j0][1],
                                                 score[j1][2] * w[j1][0], score[j1][3] * w[j1][1]);
            }
        }
        // pa[grp] = {a0: row g, k slots 0..15; a1: row g+8; a2: row g, slots 16..31; a3: row g+8}.
        // The transposed byte ldmatrix reads k slot i from the row lane i addresses: lane i
        // addresses the V row of key value_key, so the fragments carry the P slot permutation.
        // acc[2c] holds head dims 16c + n, acc[2c + 1] dims 16c + 8 + n.
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            unsigned r[4];
            ldmatrix_b8_x2_t(r[0], r[1], r[2], r[3],
                             common::smem_addr(V + value_key * 256 + ((c ^ value_key_swizzle) << 4)));
            mma_e4m3(acc[2 * c], pa[c >> 3], r[0], r[2]);
            mma_e4m3(acc[2 * c + 1], pa[c >> 3], r[1], r[3]);
        }
    }

    common::cp_wait<0>();

    // Output gates of both queries, loaded before any store: the compiler cannot rule out that the
    // output aliases the gates, and a load per store serializes the epilogue on global latency.
    unsigned gates[2][32];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local = 2 * warp + r;
        const bool row  = local < packed && first + local < last;
        const auto base = ((first + local) * a.query_heads + head * 8 + g) * 256;
#pragma unroll
        for (int n = 0; n < 32; ++n)
            gates[r][n] = row ? common::load_vec<unsigned>(a.gate + base + 8 * n + 2 * l) : 0u;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int local = 2 * warp + r;
        if (local >= packed) continue;
        const auto q = first + local;
        if (q >= last) continue;
        const bool live_query = (active >> local) & 1u;
        const float inverse   = live_query ? __frcp_rn(sum[r]) : 0.f;
        // Undo the PV operand scaling 448 * 2^(-vmax) per 128-dim group.
        const float unscale[2] = {__int_as_float(max(1, vmax[0]) << 23) * (1.f / 448.f),
                                  __int_as_float(max(1, vmax[1]) << 23) * (1.f / 448.f)};
        const auto base       = (q * a.query_heads + head * 8 + g) * 256;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            // acc[n] columns 2l, 2l + 1: head dims 8n + 2l, +1.
            const int d     = 8 * n + 2 * l;
            const float f   = inverse * unscale[n >> 4];
            const float v0  = acc[n][2 * r] * f, v1 = acc[n][2 * r + 1] * f;
            const float g0 = __uint_as_float(gates[r][n] << 16);
            const float g1 = __uint_as_float(gates[r][n] & 0xffff0000u);
            // Approximate sigmoid gate (MUFU only): the IEEE reciprocal's range checks would
            // multiply the straight-line epilogue code several times over.
            const float o0 = v0 * common::rcp_approx_ftz(1.f + common::exp2_approx_ftz(-g0 * common::kLog2E));
            const float o1 = v1 * common::rcp_approx_ftz(1.f + common::exp2_approx_ftz(-g1 * common::kLog2E));
            common::store_vec(a.out + base + d, common::pack_bf16x2(o0, o1));
        }
    }
}

} // namespace ninfer::ops::detail::qsa::union_v2
