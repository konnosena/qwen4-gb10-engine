// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "models/qwen4/execution/parameters.h"

#include <cstdint>
#include <vector>

// NVFP4 copies of the Qwen4 dense input projections on DGX Spark: GdnInput (qkvz N = 12288,
// K = 2048) and the fused QsaInput (N = 9856, K = 2048). They are converted on the GPU at load
// time from the artifact's FP8 weights (ops/linear/dense_nvfp4/convert.h). Prefill chunks of at
// least min_tokens() run them as W4A4 (ops/linear/dense_nvfp4/gemm.h); decode and verify read the
// same panels as W4A16 (ops/linear/dense_nvfp4/w4a16.h). Other M keep the FP8 weights. The QSA
// output projection (N = 2048, K = 4096) is converted too and runs W4A4 for the same prefill
// chunks; other M use its FP8 weights.
namespace ninfer::models::qwen4::execution::dense_nvfp4 {

[[nodiscard]] std::int32_t min_tokens();

// Fills prefill_input of every main text layer whose input projection is converted, and
// prefill_input_control of the GDN layers whose control projection rides along.
void attach(std::vector<BlockParameters>& layers);

} // namespace ninfer::models::qwen4::execution::dense_nvfp4
