// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/weight.h"

#include <optional>

namespace ninfer::ops::detail::requantize {

// Device copy of an FP8 row-scaled matrix as 4-, 5- or 6-bit integers with one FP16 scale per
// 64 inputs (RowSplit planes: low nibbles, high bits, group scales). Each group scale is chosen
// for the least squared error. nullopt when the source or target format does not fit.
[[nodiscard]] std::optional<Weight> groupwise_from_fp8_rows(const Weight& fp8, QType target);

} // namespace ninfer::ops::detail::requantize
