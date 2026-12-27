// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear/dense_nvfp4/gemm.h"

#include "core/device.h"
#include "ops/linear/dense_nvfp4/gemm.cuh"
#include "ops/linear/dense_nvfp4/quantize.cuh"

#include <cuda.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::dense_nvfp4 {
namespace {

CUtensorMap activation_code_map(const std::uint8_t* codes, std::int32_t rows_padded,
                                std::int32_t k) {
    CUtensorMap map;
    const cuuint64_t dims[2]    = {static_cast<cuuint64_t>(k / 2),
                                   static_cast<cuuint64_t>(rows_padded)};
    const cuuint64_t strides[1] = {static_cast<cuuint64_t>(k / 2)};
    const cuuint32_t box[2]     = {gemm::kStageK / 2, gemm::kBlockTokens};
    const cuuint32_t steps[2]   = {1, 1};
    const CUresult status       = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(codes), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS)
        throw std::runtime_error("dense NVFP4 GEMM: activation tensor map failed (" +
                                 std::to_string(static_cast<int>(status)) + ")");
    return map;
}

int multiprocessors() {
    static const int count = [] {
        int device = 0, value = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        return value;
    }();
    return count;
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

} // namespace

void quantize_activation(const Tensor& x, const Nvfp4Activation& planes, cudaStream_t stream) {
    const std::int32_t m = x.ne[1], k = x.ne[0];
    if (x.dtype != DType::BF16 || !x.is_contiguous() || !aligned16(x.data) || k % 64 || m <= 0 ||
        planes.rows != m || planes.k != k || planes.rows_padded != nvfp4_activation_rows(m) ||
        !planes.codes || !planes.scales || !aligned16(planes.codes) || !aligned16(planes.scales) ||
        !(planes.global_scale > 0.0F))
        throw std::invalid_argument("dense NVFP4: invalid activation or planes");
    const std::int64_t tasks = std::int64_t(planes.rows_padded) * (k / 16); // multiple of 512
    encode::activation_kernel<<<static_cast<unsigned>(tasks / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), m, k, planes.global_scale, planes.codes,
        planes.scales);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Quantizes x unless `activation` holds its planes, then runs the GEMM into args.out.
template <bool Fp8Out>
void launch(const Tensor& x, const PanelWeight& w, gemm::Args& args, std::int32_t begin,
            std::int32_t count, MemoryArena& arena, cudaStream_t stream,
            const Nvfp4Activation* activation) {
    const std::int32_t m = x.ne[1];
    if (begin != w.n) throw std::invalid_argument("dense NVFP4 GEMM: outputs do not partition N");
    for (std::int32_t i = count; i <= gemm::kMaxSegments; ++i) args.out.begin[i] = begin;
    args.out.count = count;

    auto scope        = arena.scope();
    const auto padded = nvfp4_activation_rows(m);
    Nvfp4Activation planes{};
    if (activation && activation->codes && activation->scales && activation->rows == m &&
        activation->rows_padded == padded && activation->k == w.k &&
        activation->global_scale == w.activation_global) {
        planes = *activation;
    } else {
        planes.codes = static_cast<std::uint8_t*>(
            arena.alloc_bytes(std::size_t(padded) * (w.k / 2), 256).data);
        planes.scales = static_cast<std::uint8_t*>(
            arena.alloc_bytes(std::size_t(padded) * (w.k / 16), 256).data);
        planes.rows         = m;
        planes.rows_padded  = padded;
        planes.k            = w.k;
        planes.global_scale = w.activation_global;
        quantize_activation(x, planes, stream);
    }

    args.a_scales    = planes.scales;
    args.weight      = w.data;
    args.k           = w.k;
    args.panels      = w.n / kPanelRows;
    args.tokens      = m;
    args.rows_padded = padded;
    args.token_tiles = (padded + gemm::kBlockTokens - 1) / gemm::kBlockTokens;
    args.alpha       = w.activation_global * w.weight_global;
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(gemm::gemm_kernel<Fp8Out>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        gemm::kSmemBytes));
        return true;
    }();
    (void)configured;
    const int tiles = args.token_tiles * args.panels;
    gemm::gemm_kernel<Fp8Out><<<std::min(tiles, multiprocessors()), gemm::kThreads,
                                gemm::kSmemBytes, stream>>>(
        activation_code_map(planes.codes, padded, w.k), args);
    CUDA_CHECK(cudaGetLastError());
}

void check_operands(const Tensor& x, const PanelWeight& w, std::size_t outputs) {
    if (!w.data || w.n % kPanelRows || w.k % gemm::kStageK || x.ne[0] != w.k || x.ne[1] <= 0 ||
        outputs == 0 || outputs > static_cast<std::size_t>(gemm::kMaxSegments))
        throw std::invalid_argument("dense NVFP4 GEMM: invalid weight or activation");
}

} // namespace

void project(const Tensor& x, const PanelWeight& w, std::span<const Tensor> outputs,
             MemoryArena& arena, cudaStream_t stream, const Nvfp4Activation* activation) {
    check_operands(x, w, outputs.size());
    const std::int32_t m = x.ne[1];
    gemm::Args args{};
    std::int32_t begin = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const Tensor& o = outputs[i];
        if (o.dtype != DType::BF16 || o.ne[1] != m || o.ne[0] <= 0 || o.ne[0] % kPanelRows ||
            !o.is_contiguous() || !aligned16(o.data))
            throw std::invalid_argument("dense NVFP4 GEMM: invalid output segment");
        args.out.data[i]  = o.data;
        args.out.begin[i] = begin;
        begin += o.ne[0];
    }
    launch<false>(x, w, args, begin, static_cast<std::int32_t>(outputs.size()), arena, stream,
                  activation);
}

void project_fp8(const Tensor& x, const PanelWeight& w, std::span<const SegmentOutput> outputs,
                 MemoryArena& arena, cudaStream_t stream, const Nvfp4Activation* activation) {
    check_operands(x, w, outputs.size());
    gemm::Args args{};
    std::int32_t begin = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const SegmentOutput& o = outputs[i];
        if (o.rows <= 0 || o.rows % kPanelRows || !aligned16(o.data) ||
            reinterpret_cast<std::uintptr_t>(o.fp8_scales) % 4)
            throw std::invalid_argument("dense NVFP4 GEMM: invalid output segment");
        args.out.data[i]   = o.data;
        args.out.scales[i] = o.fp8_scales;
        args.out.begin[i]  = begin;
        begin += o.rows;
    }
    launch<true>(x, w, args, begin, static_cast<std::int32_t>(outputs.size()), arena, stream,
                 activation);
}

} // namespace ninfer::ops::detail::dense_nvfp4
