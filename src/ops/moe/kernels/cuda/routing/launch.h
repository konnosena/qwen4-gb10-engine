// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include "ops/moe/kernels/cuda/launch.h"

namespace ninfer::ops::detail::moe_cuda::routing {

enum class RouterAlgorithm : std::uint8_t { Vector, TokenTile, Mma };

struct RouterPlan {
    RouterAlgorithm algorithm = RouterAlgorithm::Vector;
    bool programmatic         = false;
    bool count_assignments    = false;
    int mma_rows              = 16;
    bool network_topk         = false;
};

struct RouteStorage {
    float* scores    = nullptr;
    int* local_ranks = nullptr;
    int* tile_counts = nullptr;
};

// Spark prefill (H=2048): the full-rows router also quantizes its input for the NVFP4 experts
// (G16 codes and E4M3 scales with the gate/up divisor), optionally the row-wise FP8 E4M3 input
// of the A8 shared expert, and clears the first FP16 routed_sum slab, like the experts'
// quantize_input, from its activation tiles instead of another DRAM sweep of x.
struct RouterInputQuantize {
    std::uint8_t* codes      = nullptr; // [tokens][H / 2]
    std::uint8_t* scales     = nullptr; // [tokens][H / 16]
    float divisor            = 1.F;
    std::uint8_t* fp8_codes  = nullptr; // [tokens][H], optional
    float* fp8_scales        = nullptr; // [tokens]
    void* routed_slab        = nullptr; // FP16 [tokens][H]: rows [0, 128) of tokens [0, 4096)
};

// Returns true when the router also applied `quantize`.
bool launch_route(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                  const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                  const MoeExecutionHints& hints, TokenValidity validity,
                  CudaExecutionView execution, const RouterInputQuantize* quantize = nullptr);

void launch_shared_gate(const Tensor& x, const Weight& control, const Tensor& shared,
                        TokenValidity validity, CudaExecutionView execution);

template <class Arena>
RouteStorage allocate_route(Arena& arena, const RouterPlan& plan, int tokens, int experts) {
    const int rows =
        plan.algorithm == RouterAlgorithm::TokenTile ? (experts + 1) * 4 : (experts + 4) / 4 * 4;
    auto scores = arena.alloc(DType::FP32, {rows, tokens});
    return {static_cast<float*>(scores.data)};
}

} // namespace ninfer::ops::detail::moe_cuda::routing
