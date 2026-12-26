// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

// Prefill routed-expert contractions for H2048/I512/E256/K8 NVFP4 W4A4 on GB10 (T > 1024).
// Non-persistent cp.async multistage tiles over the existing expert-major jobs and the
// existing affine NVFP4 weight bank (row-major E2M1 codes, 128x4 E4M3 scale atoms); no
// extra weight copy. Gate/up: 128 assignments x 128 rows per branch, 16 warps, three
// stages, one CTA/SM.
// Down: 128 assignments x 128 rows in 8192-token passes over the token-ordered groups
// (pack_ordered / build_passes), each split into 512-row groups. Within a group the jobs
// run with their four row tiles innermost, so a job's packed products are read back to
// back and every expert's weight rows are read once per pass; the group's FP16 routed_sum
// slab (8192 x 512, 8 MB) stays L2 resident and is zeroed in L2 by the CTAs of the
// previous (pass, group). Weights stream with evict_first and 256-byte L2 fills, the
// gate's gathered activations are kept with evict_last, the down's packed products stream
// with evict_first, and the down accumulates into routed_sum (kHalfSum) with bulk L2
// reductions that keep the slab (evict_last).
// Numerics match block_scaled::nvfp4::tma: same MMA, same K order, the gate epilogue is
// tma::emit_tile unchanged and the down applies tma::emit_coalesced's FP32 weighting.

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_activation.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/tma.cuh"
#include "ops/moe/kernels/cuda/launch.h"

namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4::prefill {

namespace contraction = block_scaled::nvfp4::tma;

// Launch mode bits (0 = defaults). Only kWeightLines is used in production; the others are
// kept for A/B measurements.
inline constexpr int kPrefetchSlab   = 1;   // bulk L2 prefetch of each CTA weight slab
inline constexpr int kSkipEpilogue   = 2;   // down: skip the output reduction (timing only)
inline constexpr int kVectorRed      = 4;   // down: tma::emit_coalesced red.v4 epilogue
inline constexpr int kNormalWeights  = 8;   // weights at normal instead of evict_first priority
inline constexpr int kNormalInputs   = 16;  // inputs/products at normal instead of evict_last
inline constexpr int kRetainOutput   = 32;  // down: evict_last hint on the bulk reductions
inline constexpr int kWeightLines128 = 64;  // weights: 128-byte L2 fill per 64-byte row step
inline constexpr int kWeightLines    = 128; // weights: 256-byte L2 fill (four K128 steps per row)
inline constexpr int kHalfSum        = 256; // down: FP16 routed_sum (x kHalfSumScale) reductions
// FP16 routed_sum prescale: keeps |sum| < 1.6e7 finite; the consumers multiply by 256.
inline constexpr float kHalfSumScale = 1.F / 256.F;

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(common::smem_addr(dst)),
                 "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void copy8(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(common::smem_addr(dst)),
                 "l"(src), "r"(valid ? 8 : 0)
                 : "memory");
}
__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid, std::uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(
                     common::smem_addr(dst)),
                 "l"(src), "r"(valid ? 16 : 0), "l"(policy)
                 : "memory");
}
template <int Prefetch>
__device__ __forceinline__ void copy16p(void* dst, const void* src, std::uint64_t policy) {
    if constexpr (Prefetch == 256)
        asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;" ::"r"(
                         common::smem_addr(dst)),
                     "l"(src), "l"(policy)
                     : "memory");
    else if constexpr (Prefetch == 128)
        asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;" ::"r"(
                         common::smem_addr(dst)),
                     "l"(src), "l"(policy)
                     : "memory");
    else
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(
                         common::smem_addr(dst)),
                     "l"(src), "l"(policy)
                     : "memory");
}
__device__ __forceinline__ void copy8(void* dst, const void* src, bool valid, std::uint64_t policy) {
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;" ::"r"(
                     common::smem_addr(dst)),
                 "l"(src), "r"(valid ? 8 : 0), "l"(policy)
                 : "memory");
}
__device__ __forceinline__ std::uint64_t evict_first_policy() {
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ std::uint64_t evict_last_policy() {
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ std::uint64_t evict_normal_policy() {
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ void bulk_prefetch(const void* src, int bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_groups() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// 64-byte rows (one K128 step of E2M1 codes); XOR swizzle of the four 16-byte chunks.
__device__ __forceinline__ int swizzle64(int row, int chunk) {
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

// Down epilogue in FP16: the weighted values of reduce_rows times kHalfSumScale, rounded to
// FP16 and accumulated into an FP16 routed_sum with bulk L2 reductions (half the bytes of
// FP32). Eight routes per element add about a third of one BF16 rounding of the output.
template <class S>
__device__ __forceinline__ void
reduce_rows_half(const contraction::Job job, const ExpertMatrixDeviceView& bank,
                 const contraction::Destinations<S>& destinations,
                 clamped::nvfp4::ActivationScale input_scale, __half* output, float* scratch,
                 int lane, int warp, const float (&acc)[S::mmas_tokens][1][S::mmas_rows][4]) {
    constexpr int rows   = S::warp_features;
    constexpr int stride = rows + 8; // halves; 16-byte aligned token rows
    const int first_col  = (warp / S::row_warps) * S::warp_columns;
    const int first_row  = job.row_begin + (warp % S::row_warps) * rows;
    if (first_col >= job.columns) return;
    const float input_divisor  = input_scale.get(job.expert);
    const float matrix_divisor = bank.matrix_scales[job.physical * bank.matrix_scale_stride];
    const float factor         = kHalfSumScale / (input_divisor * matrix_divisor);
    __half* tile               = reinterpret_cast<__half*>(scratch) + warp * 16 * stride;
    const std::uint64_t keep   = evict_last_policy(); // the routed_sum slab stays in L2
#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        const int base = first_col + m * 16;
        if (base >= job.columns) break;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int fragment_col  = lane / 4 + p * 8;
            const int col           = base + fragment_col;
            const bool live         = col < job.columns;
            const float coefficient = live ? destinations.coefficients[col] : 0;
            const float weighted    = coefficient * factor;
#pragma unroll
            for (int n = 0; n < S::mmas_rows; ++n) {
                const float x = acc[m][0][n][p * 2], y = acc[m][0][n][p * 2 + 1];
                const float2 products =
                    isfinite(weighted)
                        ? make_float2(weighted * x, weighted * y)
                        : make_float2(kHalfSumScale * contraction::scale_wide<S>(
                                                          x, input_divisor, matrix_divisor, coefficient),
                                      kHalfSumScale * contraction::scale_wide<S>(
                                                          y, input_divisor, matrix_divisor, coefficient));
                *reinterpret_cast<__half2*>(tile + fragment_col * stride + n * 8 + (lane & 3) * 2) =
                    __floats2half2_rn(products.x, products.y);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane < 16 && base + lane < job.columns) {
            const int token = destinations.tokens[base + lane];
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.add.noftz.f16 "
                         "[%0], [%1], %2, %3;" ::"l"(output + std::size_t(token) * S::hidden + first_row),
                         "r"(common::smem_addr(tile + lane * stride)), "n"(rows * 2), "l"(keep)
                         : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
        __syncwarp();
    }
}

// Down epilogue: the same weighted FP32 values as tma::emit_coalesced, accumulated into
// routed_sum with one bulk L2 reduction per (token, warp row span) instead of per-thread
// red.global.add.v4 sectors.
template <class S>
__device__ __forceinline__ void
reduce_rows(const contraction::Job job, const ExpertMatrixDeviceView& bank,
            const contraction::Destinations<S>& destinations,
            clamped::nvfp4::ActivationScale input_scale, float* output, float* scratch, int lane,
            int warp, const float (&acc)[S::mmas_tokens][1][S::mmas_rows][4], bool hint = false) {
    const std::uint64_t policy = hint ? evict_last_policy() : 0;
    constexpr int rows   = S::warp_features;
    constexpr int stride = rows + 4;
    const int first_col  = (warp / S::row_warps) * S::warp_columns;
    const int first_row  = job.row_begin + (warp % S::row_warps) * rows;
    if (first_col >= job.columns) return;
    const float input_divisor  = input_scale.get(job.expert);
    const float matrix_divisor = bank.matrix_scales[job.physical * bank.matrix_scale_stride];
    const float factor         = 1.F / (input_divisor * matrix_divisor);
    float* tile                = scratch + warp * 16 * stride;
#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        const int base = first_col + m * 16;
        if (base >= job.columns) break;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int fragment_col  = lane / 4 + p * 8;
            const int col           = base + fragment_col;
            const bool live         = col < job.columns;
            const float coefficient = live ? destinations.coefficients[col] : 0;
            const float weighted    = coefficient * factor;
#pragma unroll
            for (int n = 0; n < S::mmas_rows; ++n) {
                const float x = acc[m][0][n][p * 2], y = acc[m][0][n][p * 2 + 1];
                const float2 products =
                    isfinite(weighted)
                        ? make_float2(weighted * x, weighted * y)
                        : make_float2(
                              contraction::scale_wide<S>(x, input_divisor, matrix_divisor, coefficient),
                              contraction::scale_wide<S>(y, input_divisor, matrix_divisor, coefficient));
                *reinterpret_cast<float2*>(tile + fragment_col * stride + n * 8 + (lane & 3) * 2) =
                    products;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane < 16 && base + lane < job.columns) {
            const int token = destinations.tokens[base + lane];
            if (hint)
                asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.add.f32 "
                             "[%0], [%1], %2, %3;" ::"l"(output + std::size_t(token) * S::hidden +
                                                          first_row),
                             "r"(common::smem_addr(tile + lane * stride)), "n"(rows * 4),
                             "l"(policy)
                             : "memory");
            else
                asm volatile(
                    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(
                        output + std::size_t(token) * S::hidden + first_row),
                    "r"(common::smem_addr(tile + lane * stride)), "n"(rows * 4)
                    : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
        __syncwarp();
    }
}

// Token-ordered grouping for prefill slices. histograms[tile * kExperts + e] counts expert e
// among assignments [tile * kTileAssignments, +kTileAssignments) (count_routes). Every expert's
// assignments are packed in assignment (token) order, deterministically, which also lets the
// down projection run in token passes over contiguous column ranges.
inline constexpr int kExperts = 256, kTileAssignments = 1024, kTopK = 8;
// Down token pass and row group: the routed_sum slab of one (pass, group) stays L2 resident.
inline constexpr int kPassTokens = 8192, kPassTiles = kPassTokens * kTopK / kTileAssignments;
inline constexpr int kPassJobs   = kPassTokens * kTopK / 128 + kExperts;
inline constexpr int kDownGroupRows = 512, kDownGroups = 2048 / kDownGroupRows;
inline int passes(int tokens) { return (tokens + kPassTokens - 1) / kPassTokens; }

__global__ __launch_bounds__(kExperts) void pack_ordered(const int* __restrict__ ids,
                                                         ExpertSubsetKind subset, const int* mask,
                                                         clamped::Groups g,
                                                         const int* __restrict__ histograms,
                                                         int assignments) {
    __shared__ int bases[kExperts];
    __shared__ int warp_bases[kExperts / 32][kExperts];
    const int tile = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int base = g.offsets[tid];
    for (int i = 0; i < tile; ++i) base += histograms[i * kExperts + tid];
    bases[tid] = base;
#pragma unroll 1
    for (int chunk = 0; chunk < kTileAssignments / kExperts; ++chunk) {
        const int a = tile * kTileAssignments + chunk * kExperts + tid;
        int e       = a < assignments ? ids[a] : -1;
        if (e >= 0 && !expert_in_subset(subset, mask, e)) e = -1;
        for (int w = 0; w < kExperts / 32; ++w) warp_bases[w][tid] = 0;
        __syncthreads();
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rank       = __popc(peers & ((1u << lane) - 1));
        if (e >= 0 && rank == 0) warp_bases[warp][e] = __popc(peers);
        __syncthreads();
        int running = bases[tid];
        for (int w = 0; w < kExperts / 32; ++w) {
            const int count  = warp_bases[w][tid];
            warp_bases[w][tid] = running;
            running += count;
        }
        bases[tid] = running;
        __syncthreads();
        if (e >= 0) g.assignments[warp_bases[warp][e] + rank] = a;
        __syncthreads();
    }
}

// Pass q covers tokens [q * kPassTokens, +kPassTokens): per expert one contiguous packed
// range, split into 128-column jobs {expert, packed, columns, relative}.
__global__ __launch_bounds__(kExperts) void build_passes(clamped::Groups g,
                                                         const int* __restrict__ histograms,
                                                         int tiles, int4* jobs, int* counts,
                                                         int* slab_ready = nullptr) {
    __shared__ int totals[kExperts / 32];
    const int q = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5;
    if (slab_ready && e < kDownGroups) slab_ready[q * kDownGroups + e] = 0;
    const int first = q * kPassTiles, last = min(tiles, first + kPassTiles);
    int before = 0, inside = 0;
    for (int i = 0; i < first; ++i) before += histograms[i * kExperts + e];
    for (int i = first; i < last; ++i) inside += histograms[i * kExperts + e];
    const int own = (inside + 127) / 128;
    int scan      = own;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int carry = __shfl_up_sync(0xffffffffu, scan, delta);
        if (lane >= delta) scan += carry;
    }
    if (lane == 31) totals[warp] = scan;
    __syncthreads();
    int start = scan - own;
    for (int w = 0; w < warp; ++w) start += totals[w];
    const int packed = g.offsets[e] + before;
    for (int j = 0; j < own; ++j)
        jobs[q * kPassJobs + start + j] =
            make_int4(e, packed + j * 128, min(128, inside - j * 128), before + j * 128);
    if (e == kExperts - 1) counts[q] = start + own;
}

template <bool Gate, int Columns, int Features, int Stages>
struct Config {
    static constexpr int hidden = 2048, intermediate = 512, top_k = 8;
    static constexpr int k = Gate ? hidden : intermediate, steps = k / 128;
    static constexpr int branches = Gate ? 2 : 1;
    static constexpr int rows     = Gate ? intermediate : hidden;
    static constexpr int token_warps = Columns / 32;
    static constexpr int row_warps   = Gate ? Features / 32 : Features / 64;
    static constexpr int warps = token_warps * row_warps, threads = warps * 32;
    // Same warp roles as the TMA contraction so its epilogues apply unchanged.
    using S = contraction::Shape<hidden, intermediate, top_k, nvfp4_h2048::ExpertProduct, true, Gate,
                                 Columns, Features, 2, row_warps, token_warps, false, 128, !Gate,
                                 false, 1, false>;
    static_assert(S::warps == warps && Features <= 128 && 128 % Features == 0);
    static constexpr int input_scale_stride = Gate ? hidden / 16 : S::product_scale_stride;
    struct alignas(128) Stage {
        std::uint8_t input[Columns * 64];
        std::uint8_t weights[branches][Features * 64];
        unsigned weight_scales[branches][2][128]; // one 128-row atom block per K64 half
        unsigned input_scales[Columns][2];
    };
    static constexpr int epilogue = Gate ? 0
                                         : S::epilogue_columns * (S::warp_features + 4) * warps *
                                               int(sizeof(float));
    static constexpr int shared_bytes =
        (int(sizeof(Stage)) * Stages > epilogue ? int(sizeof(Stage)) * Stages : epilogue) + 128;
};

template <bool Gate, int Columns, int Features, int Stages, int MinBlocks>
__global__ __launch_bounds__(Config<Gate, Columns, Features, Stages>::threads, MinBlocks) void tile(
    const __grid_constant__ ExpertMatrixDeviceView bank, const __grid_constant__ clamped::Groups groups,
    const std::uint8_t* __restrict__ input_codes, const std::uint8_t* __restrict__ input_scales,
    clamped::nvfp4::ActivationScale input_scale, clamped::nvfp4::ActivationScale product_scale,
    const float* __restrict__ coefficients, std::uint8_t* product, std::uint8_t* product_scales,
    float* output, bool row_major, int mode, const int4* __restrict__ pass_jobs,
    const int* __restrict__ pass_counts, int tokens, int* slab_ready) {
    const bool prefetch = mode & 1;
    using C = Config<Gate, Columns, Features, Stages>;
    using S = typename C::S;
    constexpr int K2 = C::k / 2;
    const int jobs = *groups.jobs;
    const int row_tiles = C::rows / Features;
    int job_index, row_tile;
    if (pass_jobs) {
        // Token passes (down): pass-major, row group, then the pass's jobs with their row
        // tiles innermost.
        constexpr int group_tiles = kDownGroupRows / Features, groups = C::rows / kDownGroupRows;
        const int pass = blockIdx.y / groups;
        if (slab_ready && blockIdx.y + 1 < gridDim.y) {
            // Every CTA of group y (pass, row group) zeroes its share of the routed_sum slab
            // of group y + 1 and counts itself in; that slab is then cleared in L2 just before
            // its reductions instead of being streamed to DRAM ahead of the MoE.
            const int next = blockIdx.y + 1, first = (next / groups) * kPassTokens;
            const int count = min(kPassTokens, tokens - first);
            const int bytes = (mode & kHalfSum) ? 2 : 4; // routed_sum element size
            const int vectors = kDownGroupRows * bytes / 16;
            auto* slab = reinterpret_cast<std::uint8_t*>(output) +
                         (std::size_t(first) * C::rows + (next % groups) * kDownGroupRows) * bytes;
            const std::uint64_t keep = evict_last_policy();
            for (int i = blockIdx.x * C::threads + threadIdx.x; i < count * vectors;
                 i += gridDim.x * C::threads) {
                auto* dst = reinterpret_cast<uint4*>(slab + std::size_t(i / vectors) * C::rows * bytes) +
                            i % vectors;
                asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %1, %1, %1}, %2;" ::"l"(dst),
                             "r"(0), "l"(keep)
                             : "memory");
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence();
                atomicAdd(slab_ready + next, 1);
            }
        }
        if (int(blockIdx.x) >= pass_counts[pass] * group_tiles) return;
        job_index = pass * kPassJobs + blockIdx.x / group_tiles;
        row_tile  = (blockIdx.y % groups) * group_tiles + blockIdx.x % group_tiles;
    } else if (row_major) {
        // Grid x walks jobs so a row tile of every expert finishes before the next one;
        // the down output slice of that row tile stays L2 resident across experts.
        // With several parts, each contiguous job range (a disjoint expert set) sweeps all
        // row tiles before the next one, bounding the re-read packed products to L2.
        const int parts = gridDim.y / row_tiles, part = blockIdx.y / row_tiles;
        const int span  = (jobs + parts - 1) / parts;
        if (int(blockIdx.x) >= span) return;
        job_index = part * span + blockIdx.x;
        row_tile  = blockIdx.y % row_tiles;
    } else {
        job_index = blockIdx.y;
        row_tile  = blockIdx.x;
    }
    int expert, relative, packed, columns;
    if (pass_jobs) {
        const int4 entry = pass_jobs[job_index];
        expert = entry.x, packed = entry.y, columns = entry.z, relative = entry.w;
    } else {
        if (job_index >= jobs || row_tile >= row_tiles) return;
        expert   = groups.job_experts[job_index];
        relative = groups.job_columns[job_index];
        packed   = groups.offsets[expert] + relative;
        columns  = min(Columns, groups.counts[expert] - relative);
    }
    const contraction::Job job{expert,
                               relative,
                               packed,
                               columns,
                               row_tile * Features,
                               bank.expert_indices ? bank.expert_indices[expert] : unsigned(expert)};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (job.physical == UINT32_MAX) {
        if constexpr (Gate) {
            for (int v = tid; v < job.columns * (Features / 16); v += C::threads) {
                const int c = job.packed + v / (Features / 16);
                const int r = job.row_begin / 16 + v % (Features / 16);
                *reinterpret_cast<uint2*>(product + c * (S::intermediate / 2) + r * 8) = {};
                product_scales[c * S::product_scale_stride + r]                        = 0;
            }
        }
        return;
    }

    const auto* codes = reinterpret_cast<const std::uint8_t*>(bank.codes) +
                        std::size_t(job.physical) * bank.code_stride;
    const auto* scales = reinterpret_cast<const std::uint8_t*>(bank.scales) +
                         std::size_t(job.physical) * bank.scale_stride;
    const int scale_block = (job.row_begin & ~127);
    // kPrefetchSlab (measured slower, off): stream each contiguous weight slab into L2 up front.
    if (prefetch && lane == 0 && warp < 2 * C::branches) {
        const int b = warp >> 1;
        const int row = b * S::rows + job.row_begin;
        if (warp & 1)
            bulk_prefetch(scales + std::size_t((row / 128) * (C::k / 64)) * 512, (C::k / 64) * 512);
        else
            bulk_prefetch(codes + std::size_t(row) * K2, Features * K2);
    }
    extern __shared__ std::uint8_t raw[];
    auto* stages = reinterpret_cast<typename C::Stage*>(
        (reinterpret_cast<std::uintptr_t>(raw) + 127) & ~std::uintptr_t(127));
    __shared__ int sources[Columns];
    __shared__ contraction::Destinations<S> destinations;
    for (int c = tid; c < Columns; c += C::threads) {
        const bool live = c < job.columns;
        const int a     = live ? groups.assignments[job.packed + c] : 0;
        sources[c]      = Gate ? (live ? a / C::top_k : 0) : job.packed + (live ? c : 0);
        if constexpr (!Gate) {
            if (live) {
                destinations.tokens[c]       = a / C::top_k;
                destinations.coefficients[c] = coefficients[a];
            }
        }
    }
    __syncthreads();

    // Weights stream once (evict_first). The gathered activations are re-read by every row
    // tile and stay L2 resident (evict_last); the packed products of a token pass are read
    // by the adjacent row tiles of their job and then stream (evict_first), so that L2
    // holds the routed_sum slab.
    const std::uint64_t weight_policy = (mode & 8) ? evict_normal_policy() : evict_first_policy();
    const std::uint64_t input_policy  = (mode & 16)              ? evict_normal_policy()
                                        : (!Gate && pass_jobs) ? evict_first_policy()
                                                               : evict_last_policy();
    const auto load = [&](int slot, int kt) {
        auto& st = stages[slot];
        constexpr int input_chunks = Columns * 4;
#pragma unroll
        for (int i = tid; i < input_chunks; i += C::threads) {
            const int c = i >> 2, chunk = i & 3;
            copy16(st.input + swizzle64(c, chunk),
                   input_codes + std::size_t(sources[c]) * K2 + kt * 64 + chunk * 16,
                   c < job.columns, input_policy);
        }
        constexpr int weight_chunks = C::branches * Features * 4;
#pragma unroll
        for (int i = tid; i < weight_chunks; i += C::threads) {
            const int b = i / (Features * 4), r = (i >> 2) % Features, chunk = i & 3;
            const int row = b * S::rows + job.row_begin + r;
            const auto* src = codes + std::size_t(row) * K2 + kt * 64 + chunk * 16;
            if (mode & 128)
                copy16p<256>(st.weights[b] + swizzle64(r, chunk), src, weight_policy);
            else if (mode & 64)
                copy16p<128>(st.weights[b] + swizzle64(r, chunk), src, weight_policy);
            else
                copy16p<0>(st.weights[b] + swizzle64(r, chunk), src, weight_policy);
        }
        constexpr int scale_chunks = C::branches * 2 * 32;
        for (int i = tid; i < scale_chunks; i += C::threads) {
            const int b = i / 64, half = (i >> 5) & 1, chunk = i & 31;
            const int row = b * S::rows + scale_block;
            copy16(&st.weight_scales[b][half][chunk * 4],
                   scales + std::size_t((row / 128) * (C::k / 64) + kt * 2 + half) * 512 + chunk * 16,
                   true);
        }
        for (int c = tid; c < Columns; c += C::threads) {
            copy8(st.input_scales[c],
                  input_scales + std::size_t(sources[c]) * C::input_scale_stride + kt * 8,
                  c < job.columns, input_policy);
        }
    };

    float acc[S::mmas_tokens][S::branches][S::mmas_rows][4]{};
    const int warp_m = warp / S::row_warps, warp_n = warp % S::row_warps;
    const int column_begin = warp_m * S::warp_columns;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) * 8), a_chunk = lane >> 4;
    const int b_row = lane & 7, b_chunk = (lane >> 3) & 1;
    const int a_scale_row = ((lane & 1) * 8) + (lane >> 2), b_scale_row = lane >> 2;
    const bool active = column_begin < job.columns;

#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        if (s < C::steps) load(s, s);
        commit();
    }
#pragma unroll 1
    for (int kt = 0; kt < C::steps; ++kt) {
        wait_groups<Stages - 2>();
        __syncthreads();
        if (kt + Stages - 1 < C::steps) load((kt + Stages - 1) % Stages, kt + Stages - 1);
        commit();
        const auto& st = stages[kt % Stages];
        if (!active) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned a[S::mmas_tokens][4], ax[S::mmas_tokens];
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int base = column_begin + m * 16;
                if (base >= job.columns) continue;
                common::ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                    common::smem_addr(st.input +
                                                      swizzle64(base + a_row, half * 2 + a_chunk)));
                ax[m] = st.input_scales[base + a_scale_row][half];
            }
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const int base = warp_n * S::warp_features + n * 8;
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(st.weights[b] + swizzle64(base + b_row, half * 2 + b_chunk)));
                    const int row = (job.row_begin & 127) + base + b_scale_row;
                    const unsigned bs = st.weight_scales[b][half][(row & 31) * 4 + (row >> 5)];
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        if (column_begin + m * 16 >= job.columns) continue;
                        auto& d = acc[m][b][n];
                        common::mma_nvfp4_e4m3(d[0], d[1], d[2], d[3], a[m][0], a[m][1], a[m][2],
                                               a[m][3], b0, b1, ax[m], bs);
                    }
                }
            }
        }
    }
    wait_groups<0>();
    if constexpr (Gate) {
        contraction::emit_tile<S>(job, bank, destinations, input_scale, product_scale,
                                  nvfp4_h2048::ExpertProduct{}, product, product_scales, output, lane,
                                  warp, acc);
    } else {
        // Group y's slab is zeroed by all CTAs of group y - 1 (group 0's by quantize_input).
        // Lower-indexed CTAs are dispatched first, so the wait cannot deadlock.
        if (slab_ready && pass_jobs && blockIdx.y > 0 && threadIdx.x == 0) {
            const int* flag = slab_ready + blockIdx.y;
            for (;;) {
                int ready;
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(ready) : "l"(flag) : "memory");
                if (ready >= int(gridDim.x)) break;
                __nanosleep(64);
            }
        }
        __syncthreads();
        if (slab_ready) asm volatile("fence.proxy.async.global;" ::: "memory");
        if (mode & 2) return;
        if (mode & kHalfSum)
            reduce_rows_half<S>(job, bank, destinations, input_scale,
                                reinterpret_cast<__half*>(output), reinterpret_cast<float*>(stages),
                                lane, warp, acc);
        else if (mode & 4)
            contraction::emit_coalesced<S>(job, bank, destinations, input_scale, output,
                                           reinterpret_cast<float*>(stages), lane, warp, acc);
        else
            reduce_rows<S>(job, bank, destinations, input_scale, output,
                           reinterpret_cast<float*>(stages), lane, warp, acc, mode & 32);
    }
}

template <bool Gate, int Columns, int Features, int Stages, int MinBlocks>
void launch(const ExpertMatrixDeviceView& bank, const clamped::Storage& s, float gate_divisor,
            float down_divisor, const float* coefficients, int jobs, cudaStream_t stream,
            bool row_major, int mode = 0, int parts = 1, const int4* pass_jobs = nullptr,
            const int* pass_counts = nullptr, int tokens = 0, int* slab_ready = nullptr) {
    using C               = Config<Gate, Columns, Features, Stages>;
    constexpr auto kernel = tile<Gate, Columns, Features, Stages, MinBlocks>;
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        C::shared_bytes));
        return true;
    }();
    (void)configured;
    const int row_tiles = C::rows / Features;
    // With pass_jobs, parts is the number of token passes.
    const dim3 grid = pass_jobs  ? dim3(kPassJobs * (kDownGroupRows / Features), kDownGroups * parts)
                      : row_major ? dim3((jobs + parts - 1) / parts, row_tiles * parts)
                                  : dim3(row_tiles, jobs);
    kernel<<<grid, C::threads, C::shared_bytes, stream>>>(
        bank, s.groups, Gate ? s.input_codes : s.product_codes,
        static_cast<const std::uint8_t*>(Gate ? s.input_scales : s.product_scales),
        {nullptr, Gate ? gate_divisor : down_divisor}, {nullptr, down_divisor}, coefficients,
        s.product_codes, static_cast<std::uint8_t*>(s.product_scales), s.routed_sum, row_major,
        mode, pass_jobs, pass_counts, tokens, slab_ready);
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4::prefill
