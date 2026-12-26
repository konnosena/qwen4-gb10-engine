// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include "models/qwen4/execution/batch.h"
#include "models/qwen4/execution/parameters.h"
#include "core/linear_attention_state.h"
#include "ninfer/ops/nvfp4_activation.h"

namespace ninfer::models::qwen4::execution {

void gdn(const Tensor& input, const GdnConfig& c, const GdnParameters&, const BatchView&,
         const LinearAttentionStateView&, std::uint32_t layer, const StateUpdate&, float epsilon,
         Tensor& output, MemoryArena&, CudaExecutionView,
         const ops::Nvfp4Activation* input_planes = nullptr);

} // namespace ninfer::models::qwen4::execution
