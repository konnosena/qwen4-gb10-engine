// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::qsa {

inline constexpr int kIndexerMaxWindowQueries = 128;
inline constexpr int kIndexHeads              = 4;
inline constexpr int kIndexHeadDim            = 128;
inline constexpr int kIndexerSelected         = 512;
inline constexpr int kIndexerKeyTile          = 64;
// Pooled windows (dgx_spark/pool_score.cuh): up to sixteen 128-query windows, one pool per 16.
inline constexpr int kIndexerPoolWindow  = 16 * kIndexerMaxWindowQueries;
inline constexpr int kIndexerPoolScratch = (3 + kIndexerSelected) * kIndexerMaxWindowQueries;

// Keep each key stage within 16 KiB for both 128- and 256-element heads.
template <int IndexHeadDim>
inline constexpr int kIndexerStageKeys = 8192 / IndexHeadDim;

struct IndexerArguments {
    static constexpr bool ragged = false;
    const __nv_bfloat16 *query, *keys;
    const std::int32_t *positions, *valid, *table_rows;
    const std::int64_t* tables;
    std::int64_t key_row_stride, table_stride;
    float* scores;
    std::uint64_t* candidates;
    std::int32_t *ids, *counts;
    int tokens, batch, begin, width, columns, partitions;
    // Select passes after Block-16 pooling (indexer/pool.cuh): non-representative pool members
    // (always rows with more than kIndexerSelected groups, whose first score is freshly written)
    // are flagged by a negative first score and report no visible groups.
    bool pooled_select = false;
    // The 128-query score kernel forms Block-16 pools (indexer/pool.cuh).
    bool pool_scores = false;
    // kIndexerPoolScratch words: the pool view of a pooled window (dgx_spark/pool_score.cuh).
    std::int32_t* pool_scratch = nullptr;
    // E4M3 mirror of keys (QsaIndexCacheView::key_codes, key_scales) at the same record offsets:
    // 128-byte code rows and one FP32 scale per key. Pooled windows need it.
    const std::uint8_t* key_codes = nullptr;
    const float* key_scales       = nullptr;

    template <class Slot>
    __device__ std::int64_t column(Slot slot) const {
        return begin + slot % width + std::int64_t(slot / width) * tokens;
    }

    template <class Slot>
    __device__ int visible(Slot slot) const {
        const int t = begin + slot % width, b = slot / width;
        if (t >= valid[b]) return 0;
        const int v = (positions[t + std::int64_t(b) * tokens] + 1) / 4;
        return pooled_select && v > kIndexerSelected && scores[std::int64_t(slot) * columns] < 0.f ? 0 : v;
    }

    __device__ IndexerArguments rows(int first, int count) const {
        auto group        = *this;
        const auto column = std::int64_t(first) * tokens;
        const auto slot   = std::int64_t(first) * width;
        group.query += column * kIndexHeads * kIndexHeadDim;
        group.positions += column;
        group.valid += first;
        group.table_rows += first;
        group.scores += slot * columns;
        if (group.candidates) group.candidates += slot * partitions * kIndexerSelected;
        group.ids += column * kIndexerSelected;
        group.counts += column;
        group.batch = count;
        return group;
    }

    __device__ const __nv_bfloat16* key(int b, int g) const {
        const auto offset = tables[g / 16 + std::int64_t(table_rows[b]) * table_stride];
        return reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const std::uint8_t*>(keys) +
                                                      offset) +
               (g % 16) * key_row_stride;
    }

    __device__ const std::uint8_t* code(int b, int g) const {
        const auto offset = tables[g / 16 + std::int64_t(table_rows[b]) * table_stride];
        return key_codes + offset + (g % 16) * kIndexHeadDim;
    }

    __device__ const float* key_scale(int b, int g) const {
        const auto offset = tables[g / 16 + std::int64_t(table_rows[b]) * table_stride];
        return reinterpret_cast<const float*>(reinterpret_cast<const std::uint8_t*>(key_scales) +
                                              offset) +
               g % 16;
    }
};

struct RaggedIndexerArguments : IndexerArguments {
    const int *token_to_seq, *cu_seqlens;
    int segments;
    static constexpr bool ragged = true;

    template <class Slot>
    __device__ std::int64_t column(Slot slot) const {
        return begin + slot;
    }

    template <class Slot>
    __device__ int visible(Slot slot) const {
        const int v = (positions[column(slot)] + 1) / 4;
        return pooled_select && v > kIndexerSelected && scores[std::int64_t(slot) * columns] < 0.f ? 0 : v;
    }
};

template <class Arguments>
__device__ int indexer_segment(const Arguments& a, int slot, int row) {
    if constexpr (Arguments::ragged)
        return a.token_to_seq[a.column(slot)];
    else
        return row;
}

} // namespace ninfer::ops::detail::qsa
