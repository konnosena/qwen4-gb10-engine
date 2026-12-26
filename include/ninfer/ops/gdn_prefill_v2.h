// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/dtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace ninfer::ops {

/**
 * Fused single-sequence GatedDeltaNet prefill for the 16 Q/K heads x 32 value heads x 128
 * geometry. It replaces causal_conv1d_silu_split + gated_delta_net (chunked) + the gated
 * RMSNorm/FP8 encode of gated_rmsnorm_linear with three kernels:
 *   prepare:    conv+SiLU of Q/K from the raw projection, L2 norm, per-chunk solve/mqk control;
 *   recurrence: conv+SiLU of Q/K/V, the chunk-16 recurrence (fp32 state), gated RMSNorm and the
 *               per-token FP8 E4M3 encode used by the A8 out-projection;
 *   conv state: trailing width-3 window.
 * The arithmetic follows the stock path (same conv FMA order, same recurrence fragments, same
 * norm/encode reductions).
 *
 * qkv: BF16 [8192, T], z: BF16 [4096, T], conv_weight: BF16 [8192, 4], conv state BF16 [8192, 3]
 * (optionally rebased by a device I64 byte offset), g/beta FP32 [32, T], recurrent state
 * [128, 128, 32] FP32 or BF16 (optionally rebased by device byte offsets), norm_weight BF16 [128].
 * Conv/recurrent in/out may alias exactly.
 */
struct GdnPrefillV2Operands {
    const void* qkv                     = nullptr;
    const void* z                       = nullptr;
    const void* conv_weight             = nullptr;
    const void* conv_in                 = nullptr;
    const std::int64_t* conv_in_offset  = nullptr;
    void* conv_out                      = nullptr;
    const std::int64_t* conv_out_offset = nullptr;
    const float* g                      = nullptr;
    const float* beta                   = nullptr;
    const void* state_in                = nullptr;
    const std::int64_t* state_in_offset = nullptr;
    void* state_out                     = nullptr;
    const std::int64_t* state_out_offset = nullptr;
    DType state_dtype                   = DType::FP32;
    const void* norm_weight             = nullptr;
    float eps                           = 1e-6F;
    GatedRmsNormGate gate               = GatedRmsNormGate::SiLU;
    std::int32_t tokens                 = 0;
};

// The fused prefill path is always selected.
[[nodiscard]] bool gdn_prefill_v2_enabled();
// Alignment, dtype and co-residency requirements of the fused kernels.
[[nodiscard]] bool gdn_prefill_v2_supported(const GdnPrefillV2Operands& operands);
[[nodiscard]] std::size_t gdn_prefill_v2_scratch_bytes(std::int32_t tokens);
// scratch: gdn_prefill_v2_scratch_bytes(T) bytes, 256-byte aligned. codes: FP8 [4096, T],
// scales: FP32 [T] in the layout of the FP8 A8 activation workspace.
void gdn_prefill_v2(const GdnPrefillV2Operands& operands, void* scratch, std::uint8_t* codes,
                    float* scales, cudaStream_t stream);

// FP8 A8 out-projection whose per-token activation codes/scales are written by `produce`.
// Returns false without calling produce when the A8 route does not apply to this weight/policy.
bool gated_rmsnorm_linear_prequantized(
    std::int32_t tokens, const Weight& weight, Tensor& out, LinearPolicy policy,
    MemoryArena& workspace, CudaExecutionView execution,
    const std::function<void(std::uint8_t* codes, float* scales)>& produce);

} // namespace ninfer::ops
