// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <optional>
#include <span>

// Q4_G64_FP16 copies of small Q8_G32_FP16 projections for activations of at most kMaxColumns
// columns. The weights are converted on the device at load time; wider inputs keep the Q8 source.
namespace ninfer::ops::detail::compact_q4 {

constexpr int kMaxColumns = 32;

// Synchronous. The returned weight owns device memory for the rest of the process. Returns
// nullopt for any weight that is not a resident Q8_G32_FP16 RowSplit matrix of a covered shape.
[[nodiscard]] std::optional<Weight> from_q8(const Weight& q8);
// Same for a resident contiguous BF16 matrix whose K is a multiple of 64 (any row count).
[[nodiscard]] std::optional<Weight> from_bf16(const Weight& bf16);

// Gate rows [0, N/2) and up rows [N/2, N): out[N/2, T] = silu(gate x) * (up x). N = 12288, K = 2048.
[[nodiscard]] bool swiglu_supported(const Weight& q4, int columns);
void swiglu(const Tensor& x, const Weight& q4, Tensor& out, cudaStream_t stream);

// out[N, T] = W x for N = 2048 and K in {2048, 6144, 10240}.
[[nodiscard]] bool projection_supported(const Weight& q4, int columns);
void projection(const Tensor& x, const Weight& q4, Tensor& out, cudaStream_t stream);

// W x split by rows into three outputs: N = 2560 = 2048 + 256 + 256, K = 2048.
[[nodiscard]] bool split_supported(const Weight& q4, int columns);
void split_projection(const Tensor& x, const Weight& q4, std::span<const Tensor> outputs,
                      cudaStream_t stream);

} // namespace ninfer::ops::detail::compact_q4
