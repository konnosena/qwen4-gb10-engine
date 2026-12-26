// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "models/qwen4/execution/dense_nvfp4.h"

#include "core/platform.h"
#include "ops/linear/dense_nvfp4/convert.h"
#include "ops/linear/dense_nvfp4/gemm.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

namespace ninfer::models::qwen4::execution::dense_nvfp4 {
namespace {
namespace nvfp4 = ops::detail::dense_nvfp4;

// Main text layers whose input projection runs NVFP4 (bit = layer). Clearing a bit keeps that
// layer on the FP8 weights in every phase.
constexpr std::uint64_t kGdnLayers = ~0ULL;
constexpr std::uint64_t kQsaLayers = ~0ULL;

bool selected(std::uint64_t mask, std::size_t layer) {
    return layer < 64 && ((mask >> layer) & 1ULL);
}
} // namespace

std::int32_t min_tokens() { return nvfp4::kMinPrefillTokens; }

void attach(std::vector<BlockParameters>& layers) {
    if (!NINFER_TARGET_SPARK) return; // the W4A4 GEMM needs the sm_121a block-scaled MMA
    struct Target {
        std::optional<nvfp4::PanelWeight>* slot;
        const Weight* source;
    };
    std::vector<Target> targets;
    std::size_t total = 0, gdn = 0, qsa = 0;
    const auto add = [&](std::optional<nvfp4::PanelWeight>& slot, const Weight& source) {
        if (!nvfp4::convertible(source)) return false;
        targets.push_back({&slot, &source});
        total += (nvfp4::panel_weight_bytes(source.n, source.k) + 255) / 256 * 256;
        return true;
    };
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (auto* g = std::get_if<GdnParameters>(&layers[i].mixer)) {
            const auto* single = std::get_if<ops::SingleProjectionWeight>(&g->input);
            if (single && selected(kGdnLayers, i) && add(g->prefill_input, single->weight)) ++gdn;
        } else if (auto* q = std::get_if<QsaParameters>(&layers[i].mixer)) {
            const auto* fused = std::get_if<LinearParameters>(&q->input);
            if (fused && selected(kQsaLayers, i) && add(q->prefill_input, fused->weight)) ++qsa;
        }
    }
    if (targets.empty()) return;
    // Lives for the process, like the other prefill-only weight copies.
    void* device = nullptr;
    if (cudaMalloc(&device, total) != cudaSuccess)
        throw std::runtime_error("dense NVFP4: device allocation failed");
    std::vector<nvfp4::ConversionJob> jobs;
    std::size_t offset = 0;
    for (const auto& t : targets) {
        jobs.push_back({t.source, static_cast<std::uint8_t*>(device) + offset});
        offset += (nvfp4::panel_weight_bytes(t.source->n, t.source->k) + 255) / 256 * 256;
    }
    double error         = 0.0;
    const auto converted = nvfp4::convert_fp8_rows(jobs, &error);
    for (std::size_t i = 0; i < targets.size(); ++i) *targets[i].slot = converted[i];
    std::fprintf(stderr,
                 "[dense-nvfp4] input projections gdn=%zu qsa=%zu (%.1f MiB device), "
                 "relative RMS error vs FP8 %.4f, min_tokens=%d\n",
                 gdn, qsa, double(total) / 1048576.0, error, min_tokens());
}

} // namespace ninfer::models::qwen4::execution::dense_nvfp4
