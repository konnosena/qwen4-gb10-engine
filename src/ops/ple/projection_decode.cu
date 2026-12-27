// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
// DGX Spark decode: the row-scaled FP8 PLE projection copy with BF16 activations.
#include "ninfer/ops/ple.h"
#include "core/platform.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int kRows    = 10240; // residual width 8192 (key) + hidden 2048 (value)
constexpr int kInput   = 2048;  // PLE embedding width
constexpr int kColumns = 32;

template <int Tokens, int Warps, int Stages>
void sliced(const detail::Fp8A16Operands& p, __nv_bfloat16* out, cudaStream_t stream) {
    using S = detail::Fp8ScheduleInstance<detail::Fp8SlicedInstance<Tokens, Warps, Stages>,
                                          kInput, Tokens>;
    detail::launch_fp8_a16_sliced_k_mma<S>(p, detail::LinearBf16Output{out, kRows},
                                           detail::LinearIdentityEpilogue{}, stream);
}
} // namespace

bool ple_projection_fp8_decode_supported(std::int32_t tokens) {
    return NINFER_TARGET_SPARK && tokens >= 1 && tokens <= kColumns;
}

void ple_projection_fp8_decode(const Tensor& x, const Weight& fp8, Tensor& out,
                               CudaExecutionView execution) {
    const auto tokens = x.ne[1];
    if (!ple_projection_fp8_decode_supported(tokens) || x.dtype != DType::BF16 ||
        x.ne[0] != kInput || out.ne[0] != kRows || out.ne[1] != tokens ||
        fp8.qtype != QType::FP8_E4M3FN_ROW_BF16 || fp8.n != kRows || fp8.k != kInput ||
        !x.is_contiguous() || !out.is_contiguous())
        throw std::invalid_argument("ple_projection_fp8_decode: invalid operands");
    const detail::Fp8A16Operands p{static_cast<const __nv_bfloat16*>(x.data),
                                   static_cast<const std::uint8_t*>(fp8.qdata),
                                   static_cast<const __nv_bfloat16*>(fp8.scales), kRows, kInput,
                                   tokens};
    auto* y           = static_cast<__nv_bfloat16*>(out.data);
    const auto stream = execution.stream();
    if (tokens <= 8) return sliced<8, 4, 2>(p, y, stream);
    if (tokens <= 16) return sliced<16, 4, 2>(p, y, stream);
    sliced<32, 4, 2>(p, y, stream);
}

} // namespace ninfer::ops
