// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

// Prefill routed gate/up for H2048/I512/E256/K8 NVFP4 W4A4 on GB10: persistent CTAs (one per
// SM) with a producer warp and eight MMA warps. Work units are (job, 128-row tile) pairs taken
// expert by expert, row tile by row tile, so the CTAs running at the same time read the same
// weight rows (one DRAM read, the rest from L2) and a job's gathered input rows are re-read
// while they are still in L2. The producer keeps kStages K128 stages in flight across unit
// boundaries: weight codes by 2D tensor copies (64-byte swizzle); the 128x4 weight scale atoms,
// the gathered NVFP4 input rows and their scales by cp.async. The MMA warps
// release a stage through an mbarrier and write the products with tma::emit_tile unchanged,
// while the producer already loads the next unit. Same MMA and K order as the cp.async tile.

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_prefill.cuh"
#include "ops/common/cuda/pipeline.cuh"

namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4::prefill::gate_stream {

// Three warpgroups: two of MMA warps and one whose first warp produces (setmaxnreg moves the
// producer group's registers to the MMA warps).
inline constexpr int kMmaWarps = 8, kThreads = (kMmaWarps + 4) * 32, kStages = 3;
inline constexpr int kColumns = 128, kFeatures = 128, kRowTiles = 512 / kFeatures;
inline constexpr int kHidden = 2048, kSteps = kHidden / 128, kCodeRow = kHidden / 2;
inline constexpr int kExpertRows = 2 * 512;
using S = contraction::Shape<2048, 512, 8, nvfp4_h2048::ExpertProduct, true, true, kColumns,
                             kFeatures, 2, 2, 4, false, 128, false, false, 1, false>;
static_assert(S::warps == kMmaWarps && S::mmas_tokens == 2 && S::mmas_rows == 8);

struct alignas(1024) Stage {
    std::uint8_t weights[2][kFeatures * 64]; // gate rows, up rows (tensor copies, 64-byte swizzle)
    std::uint8_t input[kColumns * 64];       // gathered rows, same swizzle
    unsigned weight_scales[2][2][128];       // per branch: the 128x4 atoms of two K64 halves
    unsigned input_scales[kColumns][2];
};
inline constexpr int kWeightBytes = 2 * kFeatures * 64;
inline constexpr int kSharedBytes = kStages * int(sizeof(Stage)) + 1024 + 2 * kStages * 8;

// Unit u: expert-major, then row tile, then the expert's jobs (jobs are expert-major with
// consecutive 128-column offsets).
__device__ __forceinline__ contraction::Job unit_job(const clamped::Groups& groups,
                                                     const ExpertMatrixDeviceView& bank, int u) {
    const int q = u / kRowTiles, e = groups.job_experts[q];
    const int first = q - groups.job_columns[q] / kColumns;
    const int count = groups.counts[e];
    const int jobs  = (count + kColumns - 1) / kColumns;
    const int local = u - first * kRowTiles;
    const int relative = (local % jobs) * kColumns;
    return {e,
            relative,
            groups.offsets[e] + relative,
            min(kColumns, count - relative),
            (local / jobs) * kFeatures,
            bank.expert_indices ? bank.expert_indices[e] : unsigned(e)};
}

__global__ __launch_bounds__(kThreads, 1) void gate_up(
    const __grid_constant__ CUtensorMap weight_map, const __grid_constant__ ExpertMatrixDeviceView bank,
    const __grid_constant__ clamped::Groups groups, const std::uint8_t* __restrict__ input_codes,
    const std::uint8_t* __restrict__ input_scales, clamped::nvfp4::ActivationScale input_scale,
    clamped::nvfp4::ActivationScale product_scale, std::uint8_t* product,
    std::uint8_t* product_scales) {
    extern __shared__ std::uint8_t raw[];
    auto* stages = reinterpret_cast<Stage*>((reinterpret_cast<std::uintptr_t>(raw) + 1023) &
                                            ~std::uintptr_t(1023));
    auto* full  = reinterpret_cast<std::uint64_t*>(stages + kStages);
    auto* empty = full + kStages;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int units = *groups.jobs * kRowTiles;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            common::cta_mbarrier_init(&full[s], 1 + 32);
            common::cta_mbarrier_init(&empty[s], kMmaWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (warp >= kMmaWarps) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (warp != kMmaWarps) return;
        // Producer warp.
        const std::uint64_t keep = evict_last_policy();
        int g = 0;
#pragma unroll 1
        for (int u = blockIdx.x; u < units; u += gridDim.x) {
            const auto job = unit_job(groups, bank, u);
            if (job.physical == UINT32_MAX) continue;
            int token[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = lane + 32 * i;
                token[i] = c < job.columns ? groups.assignments[job.packed + c] / S::top_k : -1;
            }
            const int row = int(job.physical * (bank.code_stride / kCodeRow)) + job.row_begin;
            const auto* scales = reinterpret_cast<const std::uint8_t*>(bank.scales) +
                                 std::size_t(job.physical) * bank.scale_stride;
            const auto* gate_scales = scales + std::size_t(job.row_begin / 128) * (kHidden / 64) * 512;
            const auto* up_scales =
                scales + std::size_t((512 + job.row_begin) / 128) * (kHidden / 64) * 512;
#pragma unroll 1
            for (int kt = 0; kt < kSteps; ++kt, ++g) {
                const int s = g % kStages;
                if (g >= kStages) common::cta_mbarrier_wait(&empty[s], ((g / kStages) + 1) & 1);
                Stage& st = stages[s];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = lane + 32 * i;
                    const bool valid = token[i] >= 0;
                    const std::size_t t = valid ? std::size_t(token[i]) : 0;
#pragma unroll
                    for (int chunk = 0; chunk < 4; ++chunk)
                        copy16(st.input + swizzle64(c, chunk),
                               input_codes + t * kCodeRow + kt * 64 + chunk * 16, valid, keep);
                    copy8(st.input_scales[c], input_scales + t * (kHidden / 16) + kt * 8, valid,
                          keep);
                }
                // Weight scales: 2 x 1 KB of atoms (a non-tensor bulk copy is a call on sm_121).
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int chunk = lane + 32 * i, b = chunk >> 6, offset = (chunk & 63) * 16;
                    copy16(reinterpret_cast<std::uint8_t*>(st.weight_scales[b]) + offset,
                           (b ? up_scales : gate_scales) + kt * 1024 + offset, true);
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(
                                 common::smem_addr(&full[s]))
                             : "memory");
                if (lane == 0) {
                    common::cta_mbarrier_arrive_expect_tx(&full[s], kWeightBytes);
                    common::tma_load_2d(st.weights[0], &weight_map, kt * 64, row, &full[s]);
                    common::tma_load_2d(st.weights[1], &weight_map, kt * 64, row + 512, &full[s]);
                }
            }
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    // MMA warps: 4 (tokens) x 2 (rows), each 32 tokens x 64 rows of both branches.
    const int warp_m = warp / S::row_warps, warp_n = warp % S::row_warps;
    const int column_begin = warp_m * S::warp_columns;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) * 8), a_chunk = lane >> 4;
    const int b_row = (lane & 7) + ((lane >> 4) * 8), b_chunk = (lane >> 3) & 1;
    const int a_scale_row = ((lane & 1) * 8) + (lane >> 2), b_scale_row = lane >> 2;
    contraction::Destinations<S> destinations{};
    int g = 0;
#pragma unroll 1
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const auto job = unit_job(groups, bank, u);
        if (job.physical == UINT32_MAX) {
            for (int v = tid; v < job.columns * (kFeatures / 16); v += kMmaWarps * 32) {
                const int c = job.packed + v / (kFeatures / 16);
                const int r = job.row_begin / 16 + v % (kFeatures / 16);
                *reinterpret_cast<uint2*>(product + c * (S::intermediate / 2) + r * 8) = {};
                product_scales[c * S::product_scale_stride + r]                        = 0;
            }
            continue;
        }
        float acc[S::mmas_tokens][2][S::mmas_rows][4]{};
        const bool active = column_begin < job.columns;
#pragma unroll 1
        for (int kt = 0; kt < kSteps; ++kt, ++g) {
            const int s = g % kStages;
            common::cta_mbarrier_wait(&full[s], (g / kStages) & 1);
            const Stage& st = stages[s];
            if (active) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a[S::mmas_tokens][4], ax[S::mmas_tokens];
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        const int base = column_begin + m * 16;
                        common::ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                            common::smem_addr(st.input +
                                                              swizzle64(base + a_row, half * 2 + a_chunk)));
                        ax[m] = st.input_scales[base + a_scale_row][half];
                    }
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
#pragma unroll
                        for (int n = 0; n < S::mmas_rows; n += 2) {
                            const int base = warp_n * S::warp_features + n * 8;
                            unsigned b0, b1, b2, b3;
                            common::ldmatrix_x4(
                                b0, b1, b2, b3,
                                common::smem_addr(st.weights[b] +
                                                  swizzle64(base + b_row, half * 2 + b_chunk)));
                            const int r0 = base + b_scale_row, r1 = r0 + 8;
                            const unsigned bs0 = st.weight_scales[b][half][(r0 & 31) * 4 + (r0 >> 5)];
                            const unsigned bs1 = st.weight_scales[b][half][(r1 & 31) * 4 + (r1 >> 5)];
#pragma unroll
                            for (int m = 0; m < S::mmas_tokens; ++m) {
                                if (column_begin + m * 16 >= job.columns) continue;
                                auto& d0 = acc[m][b][n];
                                common::mma_nvfp4_e4m3(d0[0], d0[1], d0[2], d0[3], a[m][0], a[m][1],
                                                       a[m][2], a[m][3], b0, b1, ax[m], bs0);
                                auto& d1 = acc[m][b][n + 1];
                                common::mma_nvfp4_e4m3(d1[0], d1[1], d1[2], d1[3], a[m][0], a[m][1],
                                                       a[m][2], a[m][3], b2, b3, ax[m], bs1);
                            }
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) common::cta_mbarrier_arrive(&empty[s]);
        }
        if (active)
            contraction::emit_tile<S>(job, bank, destinations, input_scale, product_scale,
                                      nvfp4_h2048::ExpertProduct{}, product, product_scales,
                                      nullptr, lane, warp, acc);
    }
}

inline CUtensorMap weight_map(const ExpertMatrixDeviceView& bank) {
    const std::uint64_t rows =
        std::uint64_t(bank.physical_count - 1) * (bank.code_stride / kCodeRow) + kExpertRows;
    return contraction::make_map(bank.codes, kCodeRow, rows, 64, kFeatures,
                                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}

// One CTA per SM; the CTAs stride over the units.
inline void launch(const ExpertMatrixDeviceView& bank, const clamped::Storage& s, float gate_divisor,
                   float down_divisor, cudaStream_t stream) {
    static const int grid = [] {
        CUDA_CHECK(cudaFuncSetAttribute(gate_up, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kSharedBytes));
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return sms;
    }();
    const CUtensorMap map = weight_map(bank);
    gate_up<<<grid, kThreads, kSharedBytes, stream>>>(
        map, bank, s.groups, s.input_codes, static_cast<const std::uint8_t*>(s.input_scales),
        {nullptr, gate_divisor}, {nullptr, down_divisor}, s.product_codes,
        static_cast<std::uint8_t*>(s.product_scales));
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4::prefill::gate_stream
