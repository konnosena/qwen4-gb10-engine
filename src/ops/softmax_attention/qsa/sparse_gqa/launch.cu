// Modified in 2026 by Qwen4 GB10 contributors.
#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"
#include "ops/common/host/operands.h"

#include <algorithm>

namespace ninfer::ops::detail::qsa {

namespace {
__global__ void prefix_graph_slot() {}
} // namespace

void launch_sparse_gqa(const Tensor& query, const Tensor& gate,
                       const ConstPagedKVBatchLayerView& cache, const QsaBatchView& batch,
                       const QsaBlockSelection& selected, ContextBucket bucket, SparseGqaPlan plan,
                       const SparseGqaWorkspace& scratch, Tensor& out, CudaExecutionView execution,
                       const Tensor* token_to_seq, std::int64_t window_begin, int window_queries,
                       const SparseGqaQueryTransform* transform) {
    const auto i32  = [](const Tensor& t) { return static_cast<const int*>(t.data); };
    const auto page = [](const ConstPagedPlaneView& t) {
        return SparseGqaPage{static_cast<const std::uint8_t*>(t.data()),
                             std::int64_t(t.row_stride_bytes()),
                             std::int64_t(t.head_stride_bytes())};
    };
    SparseGqaArguments a{static_cast<const __nv_bfloat16*>(query.data),
                         static_cast<const __nv_bfloat16*>(gate.data),
                         static_cast<__nv_bfloat16*>(out.data),
                         page(cache.k_pages),
                         page(cache.v_pages),
                         page(cache.k_scale_pages),
                         page(cache.v_scale_pages),
                         i32(batch.positions),
                         i32(batch.valid_columns),
                         i32(batch.table_rows),
                         static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data),
                         i32(selected.block_ids),
                         i32(selected.block_counts),
                         cache.k_pages.records.page_offsets.nb[1] / 8,
                         static_cast<float*>(scratch.numerator.data),
                         static_cast<float*>(scratch.maximum.data),
                         static_cast<float*>(scratch.sum.data),
                         query.ne[2],
                         query.ne[3],
                         plan.splits,
                         plan.key_rows,
                         0};
    a.union_tiles      = static_cast<SparseGqaUnionTile*>(scratch.union_tiles.data);
    a.min_split_tiles  = plan.min_split_tiles;
    a.direct_single    = plan.direct_single;
    if (transform) a.transform = *transform;
    const auto aligned = [](const ConstPagedPlaneView& t) {
        return common::operand::aligned(t.data(), 16) && t.row_stride_bytes() % 16 == 0 &&
               t.head_stride_bytes() % 16 == 0 && t.plane.tensor.region.alignment % 16 == 0;
    };
    const HeadCounts heads{int(query.ne[1]), cache.num_kv_heads};
    bool vector_cache = aligned(cache.k_pages) && aligned(cache.v_pages);
    auto storage      = cache.storage;
    if (plan.shadow) {
        // One request's visible 4-bit cache becomes an FP8 copy; every kernel of the FP8 plan
        // then reads that copy through a contiguous record table.
        if (token_to_seq || !scratch.shadow.data)
            throw std::logic_error("qsa_sparse_gqa: FP8 shadow without its segment workspace");
        const auto layout =
            SparseGqaShadowLayout::make(cache.num_kv_heads, context_bucket_tokens(bucket));
        auto* shadow = static_cast<std::uint8_t*>(scratch.shadow.data);
        launch_sparse_gqa_shadow(cache.storage, a, layout, shadow, execution.stream());
        const std::int64_t head = 64 * 256, scale_head = 64 * 2;
        a.key          = {shadow + layout.key, 256, head};
        a.value        = {shadow + layout.value, 256, head};
        a.key_scale    = {shadow + layout.key_scale, 2, scale_head};
        a.value_scale  = {shadow + layout.value_scale, 2, scale_head};
        a.tables       = reinterpret_cast<const std::int64_t*>(shadow + layout.table);
        a.table_stride = 0;
        storage        = KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
        vector_cache   = true;
    }
    const int slab           = sparse_gqa_slab(plan);
    const std::int64_t count = token_to_seq ? window_queries : std::int64_t(a.tokens) * a.batch;
    for (std::int64_t offset = 0; offset < count; offset += slab) {
        a.begin         = window_begin + offset;
        const int width = int(std::min<std::int64_t>(slab, count - offset));
        if (token_to_seq)
            launch_sparse_gqa_instance(RaggedSparseGqaArguments{a, i32(*token_to_seq), width},
                                       storage, heads, bucket, plan, width, vector_cache,
                                       execution);
        else
            launch_sparse_gqa_instance(a, storage, heads, bucket, plan, width, vector_cache,
                                       execution);
    }
    if (plan.prefix_graph_slots && !token_to_seq) {
        // Only captured rectangular prefixes need slots for patching to the three
        // additional union stages. Eager K2 uses just its ordinary prefix plan.
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(execution.stream(), &status));
        if (status == cudaStreamCaptureStatusActive) {
            const auto windows = (count + kSparseGqaUnionWindow - 1) / kSparseGqaUnionWindow;
            const auto slabs   = (count + slab - 1) / slab;
            const auto extra =
                windows * (4 + int(plan.merge_node)) - slabs * (1 + int(plan.merge_node));
            for (std::int64_t i = 0; i < extra; ++i)
                prefix_graph_slot<<<1, 1, 0, execution.stream()>>>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::qsa
