// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/tensor.h"
#include "ops/linear/dense_nvfp4/weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

// Decode W4A16 projections over the NVFP4 panel weights of the dense input projections (the
// prefill W4A4 weights): x BF16 [K = 2048, M] times the dequantized NVFP4 weight, FP32
// accumulation. Used for the GDN and QSA input projections of decode and speculative verify
// while admits() holds; other M keep the artifact's FP8 path or the prefill GEMM.
namespace ninfer::ops::detail::dense_w4a16 {

// Up to 32 columns: beyond that the FP8 path ran faster end to end at 16 and 32 users.
[[nodiscard]] inline bool admits(const dense_nvfp4::PanelWeight& w, std::int32_t columns) {
    return w.data && w.k == 2048 && w.n % 128 == 0 && columns >= 1 && columns <= 32;
}

// out_s[r, t] = sum_k W[begin_s + r, k] x[k, t] for contiguous outputs [rows_s, M] (all BF16 or
// all FP32) whose rows partition N (at most six segments), 1 <= M <= 32.
void project(const Tensor& x, const dense_nvfp4::PanelWeight& w, std::span<const Tensor> outputs,
             cudaStream_t stream);

} // namespace ninfer::ops::detail::dense_w4a16
