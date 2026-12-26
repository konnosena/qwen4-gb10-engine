// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
// DGX Spark prefill: row-scaled FP8 copy of the BF16 PLE key/value projection and its A8 GEMM.
#include "ninfer/ops/ple.h"
#include "core/platform.h"
#include "ops/common/host/operands.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int kRows  = 10240; // residual width 8192 (key) + hidden 2048 (value)
constexpr int kInput = 2048;  // PLE embedding width

// One CTA per output row: BF16 scale = amax/448 (rounded to BF16), codes = sat(x / scale).
__global__ void quantize_rows_kernel(const __nv_bfloat16* __restrict__ w, std::uint8_t* codes,
                                     __nv_bfloat16* scales) {
    constexpr int kThreads = 256, kPer = kInput / kThreads;
    const int row = blockIdx.x, tid = threadIdx.x;
    const __nv_bfloat16* src = w + std::size_t(row) * kInput;
    float v[kPer];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = __bfloat162float(src[i * kThreads + tid]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    __shared__ float warp_max[kThreads / 32];
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) warp_max[tid >> 5] = amax;
    __syncthreads();
    amax = warp_max[0];
#pragma unroll
    for (int i = 1; i < kThreads / 32; ++i) amax = fmaxf(amax, warp_max[i]);
    const __nv_bfloat16 scale = __float2bfloat16(amax > 0.f ? amax / 448.f : 1.f);
    const float inverse       = 1.f / __bfloat162float(scale);
    std::uint8_t* dst         = codes + std::size_t(row) * kInput;
#pragma unroll
    for (int i = 0; i < kPer; ++i)
        dst[i * kThreads + tid] = static_cast<std::uint8_t>(
            __nv_cvt_float_to_fp8(v[i] * inverse, __NV_SATFINITE, __NV_E4M3));
    if (tid == 0) scales[row] = scale;
}

using Output   = detail::LinearBf16Output;
using Route    = detail::Fp8A8Route<kRows, kInput, Output>;
constexpr Route kRoutes[]{
    Route::tma<detail::Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1,
                                           detail::Fp8MmaRaster::Grouped, 8>>(Route::kLastToken),
};
using Dispatch = detail::Fp8RowwiseDispatch<1, kRoutes>;
} // namespace

std::optional<Weight> ple_projection_fp8_weight(const Weight& bf16) {
    if (!NINFER_TARGET_SPARK || bf16.qtype != QType::BF16 || bf16.n != kRows || bf16.k != kInput ||
        !bf16.qdata)
        return std::nullopt;
    const std::size_t code_bytes = std::size_t(kRows) * kInput;
    const std::size_t offset     = (code_bytes + 255) / 256 * 256;
    const std::size_t bytes      = offset + std::size_t(kRows) * 2;
    void* payload                = nullptr;
    // Lives for the process, like the other prefill-only weight copies.
    if (cudaMalloc(&payload, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
    auto* codes  = static_cast<std::uint8_t*>(payload);
    auto* scales = reinterpret_cast<__nv_bfloat16*>(codes + offset);
    quantize_rows_kernel<<<kRows, 256>>>(static_cast<const __nv_bfloat16*>(bf16.qdata), codes,
                                         scales);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    Weight w            = bf16;
    w.payload           = payload;
    w.payload_bytes     = bytes;
    w.high_plane_bytes  = 0;
    w.qtype             = QType::FP8_E4M3FN_ROW_BF16;
    w.group_size        = kInput;
    w.ndim              = 2;
    w.qdata             = codes;
    w.qhigh             = nullptr;
    w.scales            = scales;
    w.n                 = kRows;
    w.k                 = kInput;
    w.group             = kInput;
    w.layout            = QuantLayout::RowScale;
    w.scale_dtype       = DType::BF16;
    const std::int32_t shape[4]{kRows, kInput, 1, 1};
    const std::int32_t scale_ne[4]{kRows, 1, 1, 1};
    const std::int64_t scale_nb[4]{2, 2LL * kRows, 2LL * kRows, 2LL * kRows};
    for (int i = 0; i < 4; ++i) {
        w.shape[i] = w.padded_shape[i] = shape[i];
        w.scale_ne[i]                  = scale_ne[i];
        w.scale_nb[i]                  = scale_nb[i];
    }
    w.weight_scale = 0.f;
    w.input_scale  = 0.f;
    w.csf          = {};
    (void)common::validate_fp8_weight(w, "ple_projection_fp8_weight");
    return w;
}

std::size_t ple_projection_fp8_scratch_bytes(std::int32_t tokens) {
    return detail::fp8_a8_workspace_capacity_bytes(tokens, kInput);
}

void ple_projection_fp8(const Tensor& x, const Weight& fp8, Tensor& out, void* scratch,
                        CudaExecutionView execution) {
    if (x.dtype != DType::BF16 || x.ne[0] != kInput || out.ne[0] != kRows ||
        out.ne[1] != x.ne[1] || fp8.n != kRows || fp8.k != kInput || !scratch)
        throw std::invalid_argument("ple_projection_fp8: invalid operands");
    const auto tokens = x.ne[1];
    auto* base        = static_cast<std::uint8_t*>(scratch);
    const std::size_t code_bytes = (std::size_t(tokens) * kInput + 255) / 256 * 256;
    const detail::Fp8A8Workspace work{base, reinterpret_cast<float*>(base + code_bytes), nullptr};
    Dispatch::launch_a8(x, fp8, {static_cast<__nv_bfloat16*>(out.data), kRows}, work,
                        execution.stream());
}
} // namespace ninfer::ops
