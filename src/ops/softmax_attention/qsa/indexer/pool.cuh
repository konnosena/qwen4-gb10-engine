// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

// Prefill-only Block-16 max-pooled QSA selection (always on for committed prefill rows).
//
// Sixteen consecutive prefill queries share one top-k over the groups that are complete before the earliest of them, ranked by the
// maximum indexer score over the sixteen queries; the few local groups between that boundary and
// a query's own position are always selected. The eight-query attention unions shrink from ~2.2x
// to ~1.0x of one query's selection.
//
// This changes which tokens a query attends to (an approximation of per-query top-k). Pools are
// formed only from committed prefill rows: non-ragged calls with at least kIndexerPoolMinTokens
// queries per sequence and ragged segments at least that long, which excludes speculative verify
// rows (pooling them would let a row depend on later guesses).
//
// The 128-query score kernel (dgx_spark/score.cuh) forms the pools: sixteen consecutive slots of
// a score tile (one sequence). It writes only the representative row (the last member, which has
// the most visible groups): the members' maximum below the smallest member frontier and
// kIndexerPoolForced on the representative's local groups. Every other member gets its first
// score set to -(representative slot + 1); visible() reports 0 for such rows while pooled_select
// is set, so the select passes skip them. indexer_pool_broadcast_kernel then gives each member
// the representative's selection minus the local groups it cannot see yet (causal): the pooled
// top-k plus its own local groups, up to four fewer than kIndexerSelected blocks.

#include "ops/softmax_attention/qsa/indexer/arguments.h"

#include <cstdint>

namespace ninfer::ops::detail::qsa {

inline constexpr int kIndexerPool          = 16;
inline constexpr int kIndexerPoolMinTokens = 64;
// Indexer scores are sums of ReLU dot products (>= 0); local groups get a larger finite score.
inline constexpr float kIndexerPoolForced = 1.0e30f;

// One warp per slot: flagged members copy the representative's ids below their own frontier.
template <class Arguments>
__global__ void __launch_bounds__(256) indexer_pool_broadcast_kernel(Arguments a) {
    a.pooled_select = false;
    const int lane = threadIdx.x % 32, slot = blockIdx.x * 8 + threadIdx.x / 32;
    if (slot >= a.width * a.batch) return;
    const int visible = a.visible(slot);
    if (visible <= kIndexerSelected) return;
    const float flag = a.scores[std::int64_t(slot) * a.columns];
    if (!(flag < 0.f)) return;
    const int rep    = int(-flag) - 1;
    const int* input = a.ids + a.column(rep) * kIndexerSelected;
    int* output      = a.ids + a.column(slot) * kIndexerSelected;
    int count        = 0;
#pragma unroll 4
    for (int i = lane; i < kIndexerSelected; i += 32) {
        const int id        = input[i];
        const bool keep     = id < visible;
        const unsigned kept = __ballot_sync(0xffffffffu, keep);
        if (keep) output[count + __popc(kept & ((1u << lane) - 1u))] = id;
        count += __popc(kept);
    }
    if (lane == 0) a.counts[a.column(slot)] = count;
}

template <class Arguments>
void launch_indexer_pool_broadcast(const Arguments& a, cudaStream_t stream) {
    const int slots = a.width * a.batch;
    indexer_pool_broadcast_kernel<<<(slots + 7) / 8, 256, 0, stream>>>(a);
}

} // namespace ninfer::ops::detail::qsa
