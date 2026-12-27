// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/nvfp4_activation.h"
#include "ops/linear/dense_nvfp4/weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

// Prefill W4A4 projection of the dense NVFP4 panel weights (weight.h) on DGX Spark.
namespace ninfer::ops::detail::dense_nvfp4 {

// Calls of at least this many tokens take the W4A4 GEMM; shorter ones keep the FP8 weights
// (decode and verify read the panels as W4A16, dense_w4a16::admits).
inline constexpr std::int32_t kMinPrefillTokens = 512;

// out_s = x W^T for BF16 outputs [rows_s, M] whose rows partition N in multiples of 128 (at most
// six). x: BF16 [K, M], contiguous. When `activation` holds the planes of this x (rows M, width
// K, global scale w.activation_global), the GEMM reads them instead of quantizing x.
void project(const Tensor& x, const PanelWeight& w, std::span<const Tensor> outputs,
             MemoryArena& arena, cudaStream_t stream, const Nvfp4Activation* activation = nullptr);

// Output segment of project_fp8. With fp8_scales: FP8 E4M3 codes [rows, M] (one byte per value,
// rows contiguous per token) and FP32 scales [rows / 128, M], value = code * scale with scale =
// amax / 448 of the BF16-rounded values of each 128-row block (the input format of the FP8 path
// of gdn_prefill_v2). Without: BF16 [rows, M] as in project.
struct SegmentOutput {
    void* data;
    float* fp8_scales;
    std::int32_t rows;
};

// As project, with outputs whose rows partition N in multiples of 128.
void project_fp8(const Tensor& x, const PanelWeight& w, std::span<const SegmentOutput> outputs,
                 MemoryArena& arena, cudaStream_t stream,
                 const Nvfp4Activation* activation = nullptr);

// Writes the NVFP4 activation planes of BF16 x [K, M] into `planes` (rows M, width K,
// rows_padded = nvfp4_activation_rows(M)), padding rows included.
void quantize_activation(const Tensor& x, const Nvfp4Activation& planes, cudaStream_t stream);

} // namespace ninfer::ops::detail::dense_nvfp4
