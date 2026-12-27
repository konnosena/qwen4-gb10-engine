// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear/projection/q6/q6_shapes.h"
#include "ops/linear/kernels/q6/q6_mma_launch.cuh"
#include "ops/linear/kernels/q6/q6_simt_launch.cuh"

namespace ninfer::ops::detail {
namespace {
// Up to four decode columns: one warp per row streams 16-group stages.
using Simt4 = Q6A16SimtSchedule<8, 4, 1, 16, 2, Cache::ca, 1>;
// Wide verify blocks: a third staged K tile hides the integer expansion.
using Mma128 = Q6A16MmaSchedule<64, 128, 64, 64, 32, 3, 1, Q6MmaFragmentPipeline::Serial,
                                Cache::cg, Cache::cg, Q6ScaleLoad::Pair32, 1>;

LinearBf16Output output(Tensor& out) {
    return {static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
}

void launch_simt4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q6_a16_simt<Simt4>(q6_linear_operands(x, w), output(out), LinearIdentityEpilogue{},
                              stream);
}

void launch_mma128(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q6_a16_mma<Mma128>(q6_linear_operands(x, w), output(out), LinearIdentityEpilogue{},
                              stream);
}
} // namespace

Q6Launch select_q6_n248320_k2048(std::int32_t tokens) {
    // Selected with isolated-Op measurements on DGX Spark.
    if (tokens <= 1) return launch_q6_a16_gemv_r4_w2_g16;
    if (tokens <= 4) return launch_simt4;
    if (tokens <= 16) return launch_q6_a16_sliced_r32_t16_w4_s2;
    if (tokens <= 32) return launch_q6_a16_sliced_r32_t32_w4_s2;
    if (tokens <= 64) return launch_q6_a16_sliced_r32_t64_w2_s1;
    return launch_mma128;
}

} // namespace ninfer::ops::detail
