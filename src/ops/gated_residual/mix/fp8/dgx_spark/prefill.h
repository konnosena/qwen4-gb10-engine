// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/mix/fp8/operands.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {

// Long-sequence route of the fused H=2048, rank-256 combine/norm/mix with A8 down and up.
// Columns run in L2-resident slabs: combine + norm + E4M3 encoding of z, the rank-256 down
// projection, and the up projection with the gated stream sum (and optional NVFP4 planes).
inline constexpr int kSlabTokens = 768;
inline constexpr int kMinTokens  = 160;

[[nodiscard]] bool admits(LinearPolicy down, LinearPolicy up, int columns);
[[nodiscard]] std::size_t capacity(int columns);

// o follows the fused contract (input/residual are the source/updated slots). Returns the
// representation left in o.residual and whether the planes were written.
HcChainResult launch(Weights w, hc::Operands o, Tensor& x, Tensor* next, MemorySpan storage,
                     const HcResidualChain& chain, cudaStream_t stream);

// Expands packed slots back to BF16 words in place.
void unpack(void* residual, int columns, cudaStream_t stream);

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
