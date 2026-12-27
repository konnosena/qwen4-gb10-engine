// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
// FP8 shadow of a 4-bit QSA cache for prefill-shaped attention on GB10.
//
// The block-union v2 tile reads FP8 E4M3 G128 codes directly (block-scaled QK MMA, FP8 PV). For a
// 4-bit cache, one prefill-shaped call first decodes every visible token of its request into an
// FP8 copy in the workspace and then runs the FP8 kernels on that copy. The copy holds the cache's
// own represented values: NVFP4 codes times their UE4M3 scales are exact in FP32, FP8 keys of
// Fp8KeyNvfp4Value are copied bit for bit, and rotated NVFP4 values return to the value basis
// through the same normalized H256/16 transform (an involution) before the FP8 encoder.

#include "ops/common/quant/nvfp4.cuh"
#include "ops/kv_cache/kernels/fp8.cuh"
#include "ops/kv_cache/kernels/hadamard.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"

namespace ninfer::ops::detail::qsa {
namespace {

struct ShadowArguments {
    SparseGqaPage key, value, key_scale, value_scale;
    const std::int64_t* tables;
    std::int64_t table_stride;
    const int *positions, *valid, *table_rows;
    std::uint8_t* shadow;
    SparseGqaShadowLayout layout;
};

constexpr int kShadowWarps = 8;

// Lane l holds features 8l .. 8l+7 of one NVFP4 row (two lanes per G16 group).
__device__ __forceinline__ void decode_nvfp4_row(const std::uint8_t* codes,
                                                 const std::uint8_t* scales, int lane,
                                                 float (&x)[8]) {
    const int4 halves = common::nvfp4_dequant_f16x8(codes + 4 * lane, scales[lane / 2]);
    const auto* pairs = reinterpret_cast<const __half2*>(&halves);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __half22float2(pairs[i]);
        x[2 * i]       = v.x;
        x[2 * i + 1]   = v.y;
    }
}

template <KvCacheStorage Source>
__launch_bounds__(kShadowWarps * 32) __global__
    void shadow_kernel(const __grid_constant__ ShadowArguments a) {
    const int record = blockIdx.x, head = blockIdx.y;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto& l    = a.layout;
    auto* destination = a.shadow + std::int64_t(record) * l.record_bytes;
    if (head == 0 && threadIdx.x == 0)
        reinterpret_cast<std::int64_t*>(a.shadow + l.table)[record] =
            std::int64_t(record) * l.record_bytes;
    const int live = a.valid[0];
    if (live <= 0) return;
    const int end   = a.positions[live - 1] + 1;
    const int first = record * 64;
    if (first >= end) return;
    const auto page = a.tables[std::int64_t(a.table_rows[0]) * a.table_stride + record];
    const int rows  = min(64, end - first);
    for (int row = warp; row < 64; row += kShadowWarps) {
        auto* key_codes    = destination + l.key + (std::int64_t(head) * 64 + row) * 256;
        auto* value_codes  = destination + l.value + (std::int64_t(head) * 64 + row) * 256;
        auto* key_scales   = destination + l.key_scale + (head * 64 + row) * 2;
        auto* value_scales = destination + l.value_scale + (head * 64 + row) * 2;
        if (row >= rows) {
            // Rows past the request's end share a tile with live rows: keep them finite zeros.
            reinterpret_cast<uint2*>(key_codes)[lane]   = make_uint2(0, 0);
            reinterpret_cast<uint2*>(value_codes)[lane] = make_uint2(0, 0);
            if (lane < 2) key_scales[lane] = value_scales[lane] = 127;
            continue;
        }
        const auto* key    = a.key.data + page + head * a.key.head + row * a.key.row;
        const auto* ks     = a.key_scale.data + page + head * a.key_scale.head + row * a.key_scale.row;
        const auto* value  = a.value.data + page + head * a.value.head + row * a.value.row;
        const auto* vs =
            a.value_scale.data + page + head * a.value_scale.head + row * a.value_scale.row;
        if constexpr (Source == KvCacheStorage::Fp8KeyNvfp4Value) {
            reinterpret_cast<uint2*>(key_codes)[lane] = common::load_vec<uint2>(key + 8 * lane);
            if (lane < 2) key_scales[lane] = ks[lane];
        } else {
            static_assert(Source == KvCacheStorage::Nvfp4Group16);
            float x[8];
            decode_nvfp4_row(key, ks, lane, x);
            // Both caches keep keys in the H256/16 basis: no transform here.
            kv::store_fp8_d256_contiguous(x, key_codes, key_scales, lane);
        }
        float v[8];
        decode_nvfp4_row(value, vs, lane, v);
        kv::normalized_hadamard_d256_contiguous_inplace(v, lane);
        kv::store_fp8_d256_contiguous(v, value_codes, value_scales, lane);
    }
}

} // namespace

void launch_sparse_gqa_shadow(KvCacheStorage source, const SparseGqaArguments& a,
                              const SparseGqaShadowLayout& layout, std::uint8_t* shadow,
                              cudaStream_t stream) {
    const ShadowArguments arguments{a.key,      a.value,     a.key_scale,  a.value_scale,
                                    a.tables,   a.table_stride, a.positions, a.valid,
                                    a.table_rows, shadow,    layout};
    const dim3 grid(layout.records, layout.kv_heads);
    switch (source) {
    case KvCacheStorage::Nvfp4Group16:
        shadow_kernel<KvCacheStorage::Nvfp4Group16>
            <<<grid, kShadowWarps * 32, 0, stream>>>(arguments);
        break;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        shadow_kernel<KvCacheStorage::Fp8KeyNvfp4Value>
            <<<grid, kShadowWarps * 32, 0, stream>>>(arguments);
        break;
    default:
        throw std::logic_error("qsa_sparse_gqa: the FP8 shadow reads only 4-bit caches");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::qsa
