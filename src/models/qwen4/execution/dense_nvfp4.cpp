// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "models/qwen4/execution/dense_nvfp4.h"

#include "core/device.h"
#include "core/platform.h"
#include "ops/linear/dense_nvfp4/convert.h"
#include "ops/linear/dense_nvfp4/gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <deque>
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

// FP8 row-scaled source of a GDN input projection followed by one panel of its control rows:
// the 64 BF16 rows (a, then b) quantized per row (scale amax / 448 rounded to BF16, E4M3 codes
// of w / scale), then zero rows. Converting it as one weight keeps the input projection panels
// in place (and bit identical unless a control row holds the largest value).
struct ControlSource {
    Weight weight;
    void* codes  = nullptr;
    void* scales = nullptr;
    float control_amax = 0.0F;
};

const Weight* control_rows(const GdnParameters& g, const Weight& input) {
    const auto* single = std::get_if<ops::SingleProjectionWeight>(&g.control);
    if (!single) return nullptr;
    const Weight& w = single->weight;
    if (w.device.type() != DeviceType::CUDA || w.qtype != QType::BF16 || w.n != 64 ||
        w.k != input.k || !w.qdata)
        return nullptr;
    return &w;
}

void build(ControlSource& out, const Weight& input, const Weight& control) {
    const std::size_t n = input.n, k = input.k, rows = n + nvfp4::kPanelRows;
    if (cudaMalloc(&out.codes, rows * k) != cudaSuccess ||
        cudaMalloc(&out.scales, rows * sizeof(__nv_bfloat16)) != cudaSuccess)
        throw std::runtime_error("dense NVFP4: control source allocation failed");
    CUDA_CHECK(cudaMemcpy(out.codes, input.qdata, n * k, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(out.scales, input.scales, n * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice));
    std::vector<__nv_bfloat16> w(std::size_t(control.n) * k);
    CUDA_CHECK(cudaMemcpy(w.data(), control.qdata, w.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    std::vector<std::uint8_t> codes(std::size_t(nvfp4::kPanelRows) * k, 0);
    std::vector<__nv_bfloat16> scales(nvfp4::kPanelRows, __float2bfloat16(0.0F));
    for (int r = 0; r < control.n; ++r) {
        float amax = 0.0F;
        for (std::size_t j = 0; j < k; ++j)
            amax = std::fmax(amax, std::fabs(__bfloat162float(w[r * k + j])));
        out.control_amax = std::fmax(out.control_amax, amax);
        scales[r]           = __float2bfloat16(amax / 448.0F);
        const float scale   = __bfloat162float(scales[r]);
        if (!(scale > 0.0F)) continue;
        for (std::size_t j = 0; j < k; ++j)
            codes[r * k + j] = __nv_cvt_float_to_fp8(__bfloat162float(w[r * k + j]) / scale,
                                                     __NV_SATFINITE, __NV_E4M3);
    }
    CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(out.codes) + n * k, codes.data(),
                          codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<__nv_bfloat16*>(out.scales) + n, scales.data(),
                          scales.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    out.weight        = input;
    out.weight.qdata  = out.codes;
    out.weight.scales = out.scales;
    out.weight.n      = static_cast<std::int32_t>(rows);
}
} // namespace

std::int32_t min_tokens() { return nvfp4::kMinPrefillTokens; }

void attach(std::vector<BlockParameters>& layers) {
    if (!NINFER_TARGET_SPARK) return; // the W4A4 GEMM needs the sm_121a block-scaled MMA
    struct Target {
        std::optional<nvfp4::PanelWeight>* slot;
        const Weight* source;
        std::optional<nvfp4::PanelWeight>* combined = nullptr; // GDN: input + control panels
        const ControlSource* control                = nullptr;
    };
    std::vector<Target> targets;
    std::deque<ControlSource> controls; // stable addresses for the targets
    std::size_t total = 0, gdn = 0, qsa = 0, qsa_output = 0;
    const auto add = [&](std::optional<nvfp4::PanelWeight>& slot, const Weight& source) {
        if (!nvfp4::convertible(source)) return false;
        targets.push_back({&slot, &source});
        total += (nvfp4::panel_weight_bytes(source.n, source.k) + 255) / 256 * 256;
        return true;
    };
    // The FP8 weights may still be arriving on a loader stream.
    CUDA_CHECK(cudaDeviceSynchronize());
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (auto* g = std::get_if<GdnParameters>(&layers[i].mixer)) {
            const auto* single = std::get_if<ops::SingleProjectionWeight>(&g->input);
            if (!single || !selected(kGdnLayers, i) || !add(g->prefill_input, single->weight))
                continue;
            ++gdn;
            if (const Weight* control = control_rows(*g, single->weight)) {
                auto& source = controls.emplace_back();
                build(source, single->weight, *control);
                auto& t    = targets.back();
                t.source   = &source.weight;
                t.combined = &g->prefill_input_control;
                t.control  = &source;
                total += nvfp4::panel_weight_bytes(source.weight.n, source.weight.k) -
                         nvfp4::panel_weight_bytes(single->weight.n, single->weight.k);
            }
        } else if (auto* q = std::get_if<QsaParameters>(&layers[i].mixer)) {
            const auto* fused = std::get_if<LinearParameters>(&q->input);
            if (fused && selected(kQsaLayers, i) && add(q->prefill_input, fused->weight)) ++qsa;
            if (selected(kQsaLayers, i) && add(q->prefill_output, q->output.weight)) ++qsa_output;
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
    std::size_t combined = 0, control_global = 0;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        auto& t = targets[i];
        if (!t.combined) {
            *t.slot = converted[i];
            continue;
        }
        *t.combined = converted[i];
        auto input  = converted[i];
        input.n -= nvfp4::kPanelRows;
        *t.slot = input;
        ++combined;
        // The global scale is amax / 2688: a control row holding the amax rescales every panel.
        if (t.control->control_amax >= converted[i].weight_global * 2688.0F * 0.999F)
            ++control_global;
    }
    for (auto& c : controls) {
        CUDA_CHECK(cudaFree(c.codes));
        CUDA_CHECK(cudaFree(c.scales));
    }
    std::fprintf(stderr,
                 "[dense-nvfp4] input projections gdn=%zu (control rows in %zu, setting the "
                 "global scale in %zu) qsa=%zu, qsa output projections %zu (%.1f MiB device), "
                 "relative RMS error vs FP8 %.4f, min_tokens=%d\n",
                 gdn, combined, control_global, qsa, qsa_output, double(total) / 1048576.0,
                 error, min_tokens());
}

} // namespace ninfer::models::qwen4::execution::dense_nvfp4
