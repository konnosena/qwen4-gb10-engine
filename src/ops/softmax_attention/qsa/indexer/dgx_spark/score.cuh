// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once
#include "ops/softmax_attention/qsa/indexer/pool.cuh"
#include "ops/softmax_attention/qsa/indexer/work_map.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"

#include <climits>

namespace ninfer::ops::detail::qsa {
template <int Capacity>
struct ScoreWorkMap {
    static_assert(Capacity % 32 == 0);
    int length[Capacity], prefix[Capacity + 1], groups;

    template <int Tile>
    __device__ bool build(const IndexerArguments& a) {
        const int tid = threadIdx.x, per_row = (a.width + Tile - 1) / Tile,
                  count = per_row * a.batch;
        int visible     = 0;
        if (tid < count) {
            const int b = tid / per_row, first = tid % per_row * Tile;
            const int end = min(min(a.width, a.valid[b] - a.begin), first + Tile);
            visible       = end > first
                                ? (a.positions[a.begin + end - 1 + std::int64_t(b) * a.tokens] + 1) / 4
                                : 0;
            length[tid]   = visible;
        }
        if (!__syncthreads_or(visible > kIndexerSelected)) return false;
        if (tid < 32) {
            int carry = 0;
#pragma unroll
            for (int part = 0; part < Capacity / 32; ++part) {
                const int group = part * 32 + tid;
                const int n     = part == 0 ? visible : (group < count ? length[group] : 0);
                int sum         = n > kIndexerSelected ? (n + 63) / 64 : 0;
#pragma unroll
                for (int shift = 1; shift < 32; shift *= 2) {
                    const int x = __shfl_up_sync(0xffffffffu, sum, shift);
                    if (tid >= shift) sum += x;
                }
                if (group < count) prefix[group + 1] = carry + sum;
                carry += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) {
                prefix[0] = 0;
                groups    = count;
            }
        }
        __syncthreads();
        return true;
    }

    __device__ int group_for(int job) const {
        int lo = 0, hi = groups;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (prefix[mid] <= job)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }
};

template <int Tile, bool Vector, int Stages, bool RetainKeys = false, int MapCapacity = 32,
          class Arguments = IndexerArguments>
__global__ __launch_bounds__(Tile > 16 ? Tile * 8 : 128) void indexer_score_pipeline_kernel(
    const __grid_constant__ Arguments a) {
    constexpr int Threads = Tile > 16 ? Tile * 8 : 128, KeyGroups = Tile > 16 ? 1 : 16 / Tile,
                  WarpKeys = 64 / KeyGroups, NT = WarpKeys / 8;
    if (a.columns <= kIndexerSelected) return;
    static_assert(Tile >= 4 && Tile <= 128 && (Tile & (Tile - 1)) == 0);
    static_assert(Stages == 1 || Stages == 2);
    __shared__ std::conditional_t<Arguments::ragged, RaggedScoreJobs<MapCapacity>,
                                  ScoreWorkMap<MapCapacity>>
        jobs;
    extern __shared__ __align__(1024) __nv_bfloat16 pipe_keys[];
    // Block-16 pooling (indexer/pool.cuh) with 128-query tiles: pool p is warps 4p .. 4p+3, i.e.
    // tile slots 16p .. 16p+15. Members are its rows with materialized scores; only the
    // representative (last member, the most visible groups) is written: the members' maximum
    // below the smallest member frontier, kIndexerPoolForced up to its own frontier. The other
    // members get their first score set to -(representative slot + 1).
    constexpr bool Poolable = Tile == 128;
    struct PoolState {
        float maxima[Poolable ? 32 : 1][2][64];
        int visible[Poolable ? 128 : 1];
        unsigned members[8];
        int first[8], rep[8], boundary[8], widest[8];
        int enabled; // per group; kept in shared memory so the MMA loop carries no extra registers
    };
    __shared__ PoolState pool;
    if (!jobs.template build<Tile>(a)) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32,
              per_row = (a.width + Tile - 1) / Tile;
    const auto stage  = [&](int job, int buffer) {
        const int group = jobs.group_for(job), b = Arguments::ragged ? 0 : group / per_row,
                  g0      = (job - indexer_score_job_begin(jobs, group)) * 64;
        const int segment = indexer_segment(a, indexer_score_start(jobs, group, 0), b);
        auto* dst    = pipe_keys + buffer * 64 * 128;
        for (int i = tid; i < 64 * 16; i += Threads) {
            const int row = i / 16, d = i % 16 * 8;
            auto* out = dst + row * 128 + (d ^ ((row & 7) << 3));
            if (g0 + row < indexer_score_length(jobs, group)) {
                const auto* in = a.key(segment, g0 + row) + d;
                if constexpr (Vector) {
                    if constexpr (RetainKeys)
                        common::cp_async_cache_hint<Cache::cg>(out, in, 16,
                                                                common::l2_retained_policy());
                    else
                        common::cp_async<16, Cache::cg>(out, in);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) out[j] = in[j];
                }
            } else
                common::store_vec(out, make_int4(0, 0, 0, 0));
        }
        common::cp_commit();
    };
    const int total = indexer_score_jobs(jobs);
    if (blockIdx.x >= total) return;
    if constexpr (Stages == 2) stage(blockIdx.x, 0);
    unsigned qf[8][4];
    int previous = -1, limit[2], slot[2];
    for (int job = blockIdx.x, step_job = 0; job < total; job += gridDim.x, ++step_job) {
        const int group = jobs.group_for(job), b = Arguments::ragged ? 0 : group / per_row,
                  q0     = indexer_score_start(jobs, group, group % per_row * Tile),
                  g0     = (job - indexer_score_job_begin(jobs, group)) * 64;
        const int buffer = Stages == 2 ? step_job % 2 : 0;
        if constexpr (Stages == 1) stage(job, buffer);
        if (group != previous) {
            const int q_end = indexer_score_end(jobs, group, a.width);
            if constexpr (Poolable) {
                bool pooled = a.pool_scores;
                if constexpr (Arguments::ragged) {
                    const int seg = a.token_to_seq[a.column(q0)];
                    pooled = pooled && a.cu_seqlens[seg + 1] - a.cu_seqlens[seg] >= kIndexerPoolMinTokens;
                }
                if (tid == 0) pool.enabled = pooled;
                if (pooled) {
                    if (tid < 128) {
                        const int t = q0 + tid;
                        int v       = 0;
                        if (t < q_end) {
                            if constexpr (Arguments::ragged)
                                v = jobs.tiles[group].visible(t);
                            else
                                v = a.visible(b * a.width + t);
                        }
                        pool.visible[tid] = v > kIndexerSelected ? v : 0;
                    }
                    __syncthreads();
                    if (warp < 8) {
                        const int v            = lane < 16 ? pool.visible[16 * warp + lane] : 0;
                        const unsigned members = __ballot_sync(0xffffffffu, v > 0);
                        int lowest             = v > 0 ? v : INT_MAX;
#pragma unroll
                        for (int o = 8; o; o >>= 1)
                            lowest = min(lowest, __shfl_xor_sync(0xffffffffu, lowest, o));
                        if (lane == 0) {
                            pool.members[warp] = members;
                            pool.first[warp]   = b * a.width + q0 + 16 * warp;
                            if (members) {
                                const int r         = 31 - __clz(members);
                                pool.rep[warp]      = r;
                                pool.boundary[warp] = lowest;
                                pool.widest[warp]   = pool.visible[16 * warp + r];
                            }
                        }
                    }
                    __syncthreads();
                }
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = warp / KeyGroups * 16 + lane / 4 + half * 8, t = q0 + row / 4;
                slot[half]  = b * a.width + t;
                limit[half] = [&] {
                    if (t >= q_end) return 0;
                    if constexpr (Arguments::ragged)
                        return jobs.tiles[group].visible(t);
                    else
                        return a.visible(slot[half]);
                }();
#pragma unroll
                for (int k = 0; k < 8; ++k) {
#pragma unroll
                    for (int col = 0; col < 2; ++col) {
                        const int d = k * 16 + (lane % 4) * 2 + col * 8;
                        qf[k][half + 2 * col] =
                            limit[half] > kIndexerSelected
                                ? __ldg(reinterpret_cast<const unsigned*>(
                                      a.query + a.column(slot[half]) * 512 + row % 4 * 128 + d))
                                : 0;
                    }
                }
            }
            previous = group;
        }
        common::cp_wait<0>();
        __syncthreads();
        if constexpr (Stages == 2)
            if (job + gridDim.x < total) stage(job + gridDim.x, 1 - buffer);
        auto* ks = pipe_keys + buffer * 64 * 128;
        // Two passes of NT / 2 key blocks: the Q fragments (32 registers) stay live across jobs,
        // and 1024-thread CTAs leave 64 registers per thread.
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            constexpr int Half = NT / 2;
            float acc[Half][4]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
#pragma unroll
                for (int i = 0; i < Half; ++i) {
                    const int n = part * Half + i;
                    unsigned bf[2];
                    const int row = warp % KeyGroups * WarpKeys + n * 8 + (lane & 7),
                              d   = k * 16 + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x2(bf[0], bf[1],
                                        common::smem_addr(ks + row * 128 + (d ^ ((row & 7) << 3))));
                    common::mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], qf[k][0], qf[k][1],
                                     qf[k][2], qf[k][3], bf[0], bf[1]);
                }
            }
            if (Poolable && pool.enabled) {
                // Lanes 0-3 / 16-19 hold the head sums of the warp's queries 0, 2 / 1, 3.
#pragma unroll
                for (int i = 0; i < Half; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float v = fmaxf(acc[i][j], 0.f);
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        v = limit[j / 2] > kIndexerSelected ? v : 0.f; // indexer scores are >= 0
                        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                        if (lane < 4)
                            pool.maxima[warp][j / 2][(part * Half + i) * 8 + lane * 2 + j % 2] = v;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < Half; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float v = fmaxf(acc[i][j], 0.f);
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        const int g = g0 + warp % KeyGroups * WarpKeys + (part * Half + i) * 8 +
                                      (lane % 4) * 2 + j % 2;
                        if ((lane / 4) % 4 == 0 && limit[j / 2] > kIndexerSelected && g < limit[j / 2])
                            a.scores[std::int64_t(slot[j / 2]) * a.columns + g] = v;
                    }
                }
            }
        }
        if (Poolable && pool.enabled) {
            __syncthreads();
            if (tid < 512) {
                const int p = tid / 64, k = tid % 64, g = g0 + k;
                const unsigned members = pool.members[p];
                if (members) {
                    const int first = pool.first[p], rep = first + pool.rep[p];
                    if (g < pool.widest[p]) {
                        float v = kIndexerPoolForced;
                        if (g < pool.boundary[p]) {
                            v = 0.f;
#pragma unroll
                            for (int w = 0; w < 4; ++w)
                                v = fmaxf(v, fmaxf(pool.maxima[4 * p + w][0][k], pool.maxima[4 * p + w][1][k]));
                        }
                        a.scores[std::int64_t(rep) * a.columns + g] = v;
                    }
                    if (g == 0)
                        for (unsigned rest = members & ~(1u << pool.rep[p]); rest; rest &= rest - 1)
                            a.scores[std::int64_t(first + __ffs(rest) - 1) * a.columns] = -float(rep + 1);
                }
            }
        }
        __syncthreads();
    }
}
} // namespace ninfer::ops::detail::qsa
