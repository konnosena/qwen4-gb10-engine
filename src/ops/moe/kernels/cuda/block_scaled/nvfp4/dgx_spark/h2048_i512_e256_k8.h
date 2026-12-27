// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"
#include "ops/moe/kernels/cuda/launch.h"

#include <array>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape       = SwiGLUH2048I512E256K8;
namespace grouped = block_scaled::clamped;

inline constexpr int kDecode        = 1;
inline constexpr int kSingleBlock   = 64;
// Prefill (token-pass) routed_sum is FP16 holding sum / 256; consumers multiply back.
inline constexpr float kRoutedHalfScale = 256.F;
inline constexpr int kSharedA8      = 128;
inline constexpr int kGroupedA4Load = 16, kAdaptiveLast = 256;
inline constexpr std::array kAllocationBoundaries{
    2, kGroupedA4Load, kSingleBlock + 1, kSharedA8, kAdaptiveLast, kAdaptiveLast + 1, 1025};

inline constexpr bool a16_compensated(int tokens) { return tokens <= kAdaptiveLast; }

inline int job_columns(int tokens) {
    return tokens <= 64 ? 16 : tokens <= 256 ? 32 : tokens <= 1024 ? 64 : 128;
}

inline bool shared_a8(int tokens, LinearPolicy policy) {
    return tokens >= kSharedA8 && allows_a8(policy);
}

struct Storage {
    grouped::Storage experts;
    int* histograms      = nullptr;
    int* a4_selected     = nullptr;
    void* decode_product = nullptr;
    Tensor shared_product;
    Fp8A8Workspace shared_quantized;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile& profile, const SwiGLUProfile* shared,
                 int tokens, ExpertSubsetKind subset) {
    Storage s;
    constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
    if (shared) {
        s.shared_product   = arena.alloc(DType::BF16, {I, tokens});
        const int features = shared_a8(tokens, shared->gate_up_policy) ? H
                             : shared_a8(tokens, shared->down_policy)  ? I
                                                                       : 0;
        if (features) s.shared_quantized = allocate_fp8_a8_workspace(arena, tokens, features);
    }
    if (subset == ExpertSubsetKind::None) return s;

    if (tokens == kDecode) {
        s.decode_product = arena.alloc(DType::BF16, {I, K}).data;
        return s;
    }

    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
    };
    auto& e               = s.experts;
    const int assignments = K * tokens;
    const bool allow_a4   = tokens >= kGroupedA4Load && allows_a4(profile.gate_up_policy) &&
                          allows_a4(profile.down_policy);
    const bool compensated = a16_compensated(tokens);
    const int jobs         = assignments / job_columns(tokens) + E;
    e.groups               = {ints(E), ints(E + 1),       ints(E), ints(jobs), ints(jobs),
                              ints(1), ints(assignments), nullptr, ints(3)};
    // A4 and the A16 fallback own mutually exclusive representations.
    static_assert(I * 9 / 16 + H * 9 / 16 / K <= I * sizeof(std::uint16_t));
    const std::size_t product_bytes =
        std::size_t(assignments) * I * (compensated ? sizeof(float) : sizeof(std::uint16_t));
    auto* data = static_cast<std::uint8_t*>(arena.alloc_bytes(product_bytes).data);
    if (data) {
        s.histograms  = reinterpret_cast<int*>(data);
        e.a16_product = {
            reinterpret_cast<std::uint16_t*>(data),
            compensated ? reinterpret_cast<std::uint16_t*>(data) + std::size_t(assignments) * I
                        : nullptr};
        if (allow_a4) {
            e.product_codes  = data;
            e.product_scales = data + std::size_t(assignments) * (I / 2);
            e.input_codes    = static_cast<std::uint8_t*>(e.product_scales) +
                            std::size_t(assignments) * (I / 16);
            e.input_scales = e.input_codes + std::size_t(tokens) * (H / 2);
        }
    }
    if (allow_a4 && tokens <= kAdaptiveLast) s.a4_selected = ints(1);
    e.routed_sum = static_cast<float*>(arena.alloc(DType::FP32, {H, tokens}).data);
    return s;
}

// input_prepared: the router already quantized the input (prefill_router_quantize).
// shared_beside: launch_shared_gate_beside produced the shared product; join it before the down.
// grouped: launch_verify_control already grouped the routes and made the shared product.
void launch(const Tensor&, const SwiGLUProfile&, const CudaSwiGLUExperts&, const ExpertRoutes&,
            ExpertSubset, const ScaledSwiGLUTerm*, MoeEpilogue, Tensor&, const Storage&,
            TokenValidity, CudaExecutionView, bool shared_prepared = false,
            bool input_prepared = false, bool shared_beside = false, bool grouped = false);
// Verify widths: router, route selection, expert grouping and the shared expert's gate/up in one
// kernel (routes bit identical to the separate kernels; the shared product per token as in
// decode). Returns false when the shape or token count is not covered.
inline bool verify_control_tokens(int tokens) { return tokens > kDecode && tokens <= 8; }
bool launch_verify_control(const Tensor& x, const MoeWeights&, const CudaSwiGLUExperts&,
                           const ScaledSwiGLUTerm& shared, const ExpertRoutes&,
                           const Tensor& coefficient, const routing::RouteStorage&, ExpertSubset,
                           const Storage&, TokenValidity, CudaExecutionView);
// Small batches (verify): the shared gate/up runs on a side branch beside the routing and the
// routed gate/up; launch(..., shared_beside = true) joins it before the shared down.
inline bool shared_gate_beside(int tokens) { return tokens > kDecode && tokens <= kSingleBlock; }
void launch_shared_gate_beside(const Tensor&, const ScaledSwiGLUTerm&, const Storage&,
                               cudaStream_t);
// Prefill slices with NVFP4 experts: describes quantize_input's work for the router to do.
bool prefill_router_quantize(const Tensor& x, const CudaSwiGLUExperts&, const ScaledSwiGLUTerm*,
                             const Storage&, routing::RouterInputQuantize&);

// Returns true when it also quantized the product for the A8 down (quantize_product), while the
// product is still L2 resident.
bool launch_shared_gate(const Tensor&, const ScaledSwiGLUTerm&, const Storage&, cudaStream_t,
                        bool input_prequantized = false, bool quantize_product = false);
void launch_shared_down(const Tensor&, const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&,
                        const Storage&, TokenValidity, CudaExecutionView, bool routed_f16 = false,
                        bool product_quantized = false);
void launch_decode_down(const ExpertMatrixDeviceView&, const ExpertRoutes&, ExpertSubset,
                        const ScaledSwiGLUTerm&, MoeEpilogue, Tensor&, const Storage&,
                        TokenValidity, CudaExecutionView);
bool launch_decode_control_shared(const Tensor&, const MoeWeights&, const ExpertRoutes&,
                                  const Tensor&, const routing::RouteStorage&, const Storage&,
                                  TokenValidity, CudaExecutionView);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
