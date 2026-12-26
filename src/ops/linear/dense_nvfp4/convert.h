// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/weight.h"
#include "ops/linear/dense_nvfp4/weight.h"

#include <cstdint>
#include <span>
#include <vector>

// Load-time conversion of FP8 row-scaled weights (FP8_E4M3FN_ROW_BF16, [N, K]) into NVFP4
// panels (weight.h) on the device.
namespace ninfer::ops::detail::dense_nvfp4 {

struct ConversionJob {
    const Weight* source        = nullptr; // FP8_E4M3FN_ROW_BF16 [N, K], N % 128 == 0, K % 128 == 0
    std::uint8_t* destination   = nullptr; // panel_weight_bytes(N, K) device bytes, 16-aligned
};

[[nodiscard]] bool convertible(const Weight& source);

// Synchronous (legacy stream). Each weight gets its own global scale (amax / 2688, so its largest
// block scale is 448); block scales are chosen per 16 values for the least squared error.
// rel_rms_error, when given, receives sqrt(sum err^2 / sum w^2) over all jobs.
std::vector<PanelWeight> convert_fp8_rows(std::span<const ConversionJob> jobs,
                                          double* rel_rms_error = nullptr);

} // namespace ninfer::ops::detail::dense_nvfp4
