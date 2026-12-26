// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "ninfer/ops/gdn_input_conv.h"
#include "ops/linear/dense_nvfp4/weight.h"

#include <cuda_runtime.h>

// GDN input projection + causal convolution + control for the Qwen4 dense parents
// (qkvz N = 12288, K = 2048) read as NVFP4 W4A16 from the dense panel weights.
namespace ninfer::ops::detail::gdn_w4a16 {

inline constexpr int kLastFusedTokens = 8;

// One batch row, 1 <= T <= kLastFusedTokens: projection, convolution epilogue and the BF16
// control rows in one launch, with the outputs of the FP8 fused path.
void launch_control(const Tensor& x, const dense_nvfp4::PanelWeight& weights, const Tensor& conv,
                    ConstStateFieldView source, GdnConvDestination destination, const Tensor& valid,
                    GdnConvOutputs out, const Weight& ctrl_weights, GdnConvControl ctrl,
                    cudaStream_t stream);

} // namespace ninfer::ops::detail::gdn_w4a16

namespace ninfer::ops {
// gdn_input_proj_conv_control with the projection read from `w4` (same geometry as `weights`,
// which still selects the plan, validates operands and covers M beyond the W4A16 range).
void gdn_input_proj_conv_control_w4a16(const Tensor& x, const ProjectionWeights& weights,
                                       const detail::dense_nvfp4::PanelWeight& w4,
                                       const Tensor& conv_weight, ConstStateFieldView source,
                                       GdnConvDestination destination, const Tensor& valid_columns,
                                       GdnConvOutputs outputs, GdnConvControl control,
                                       MemoryArena& workspace, CudaExecutionView execution);
} // namespace ninfer::ops
