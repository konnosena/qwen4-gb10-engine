// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear/dense_nvfp4/convert.h"

#include "core/device.h"
#include "ops/linear/dense_nvfp4/quantize.cuh"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops::detail::dense_nvfp4 {

bool convertible(const Weight& w) {
    return w.device.type() == DeviceType::CUDA && w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
           w.qdata && w.scales && w.scale_dtype == DType::BF16 && w.n > 0 && w.n % kPanelRows == 0 &&
           w.k > 0 && w.k % 128 == 0;
}

std::vector<PanelWeight> convert_fp8_rows(std::span<const ConversionJob> jobs,
                                          double* rel_rms_error) {
    std::vector<PanelWeight> out;
    if (jobs.empty()) return out;
    for (const auto& job : jobs)
        if (!job.source || !convertible(*job.source) || !job.destination ||
            reinterpret_cast<std::uintptr_t>(job.destination) % 16)
            throw std::invalid_argument("dense NVFP4: weight not convertible");
    // The FP8 weights may still be arriving on a loader stream that does not order with the
    // legacy stream.
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned* amax = nullptr;
    double* sums   = nullptr;
    CUDA_CHECK(cudaMalloc(&amax, jobs.size() * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&sums, 2 * sizeof(double)));
    CUDA_CHECK(cudaMemset(amax, 0, jobs.size() * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(sums, 0, 2 * sizeof(double)));
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Weight& w = *jobs[i].source;
        encode::fp8_rows_amax_kernel<<<w.n, 128>>>(static_cast<const std::uint8_t*>(w.qdata),
                                                   static_cast<const __nv_bfloat16*>(w.scales),
                                                   w.k, amax + i);
        CUDA_CHECK(cudaGetLastError());
        const int tasks = w.n * (w.k / kSliceK);
        encode::fp8_rows_to_panels_kernel<<<(tasks + 127) / 128, 128>>>(
            static_cast<const std::uint8_t*>(w.qdata), static_cast<const __nv_bfloat16*>(w.scales),
            w.n, w.k, amax + i, jobs[i].destination, sums);
        CUDA_CHECK(cudaGetLastError());
    }
    std::vector<unsigned> bits(jobs.size());
    double totals[2] = {};
    CUDA_CHECK(cudaMemcpy(bits.data(), amax, bits.size() * sizeof(unsigned),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(totals, sums, sizeof totals, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(amax));
    CUDA_CHECK(cudaFree(sums));
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        float value;
        std::memcpy(&value, &bits[i], sizeof value);
        PanelWeight w;
        w.data              = jobs[i].destination;
        w.n                 = jobs[i].source->n;
        w.k                 = jobs[i].source->k;
        w.weight_global     = value > 0.0F ? value / 2688.0F : 1.0F;
        w.activation_global = 1.0F;
        out.push_back(w);
    }
    if (rel_rms_error) *rel_rms_error = totals[1] > 0 ? std::sqrt(totals[0] / totals[1]) : 0.0;
    return out;
}

} // namespace ninfer::ops::detail::dense_nvfp4
