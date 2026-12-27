// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>
#include <optional>
#include <string>

namespace ninfer::ops {

// Language-conditional logit correction (source of the method and data: see NOTICE):
//   p = softmax(D h + b)                      language probabilities from the head input h
//   g = clamp((max p - t0) / (t1 - t0), 0, 1) probe confidence
//   logits[v] += beta * (g * U[c(v)] . p + (1 - g) * agreed[c(v)])
// c(v) is the token's script class and U[c] its per-language penalty. agreed[c] is the mildest
// penalty among the plausible languages (p >= min(rho, max p)), or 0 when no language uses the
// class. A file without a gate applies beta * U[c(v)] . p.
inline constexpr int kLangfixMaxLanguages = 32;
inline constexpr int kLangfixMaxClasses   = 32;

struct LangfixTables {
    const float* probe              = nullptr; // [languages][hidden]
    const float* bias               = nullptr; // [languages]
    const float* penalties          = nullptr; // [classes][languages]
    const std::uint8_t* token_class = nullptr; // [vocabulary]
    float* corrections              = nullptr; // [capacity_columns][kLangfixMaxClasses]
    std::int32_t languages = 0, hidden = 0, classes = 0, vocabulary = 0, capacity_columns = 0;
    float beta = 1.0F, gate_t0 = 0.0F, gate_t1 = 1.0F, gate_rho = 0.0F;
    bool gate = false;
};

// Reads a .nlfx table file (tools/langfix/convert_langfix.py) into device memory owned for the
// process lifetime. Throws on a malformed file.
[[nodiscard]] LangfixTables load_langfix(const std::string& path);

// The tables named by NINFER_LANGFIX: unset uses kLangfixDefaultPath when that file exists;
// "0", "off" or "" disables the correction. Logs the decision once to stderr.
inline constexpr const char* kLangfixDefaultPath = "/opt/qwen4/share/langfix_v4.nlfx";
[[nodiscard]] std::optional<LangfixTables> configured_langfix(std::int32_t vocabulary,
                                                              std::int32_t hidden);

// hidden [hidden, N] BF16 is the head input; logits [rows >= vocabulary, >= N] BF16 or FP32.
// Adds the correction to the first vocabulary rows of the first N columns in place.
void langfix_correct(const LangfixTables& tables, const Tensor& hidden, Tensor& logits,
                     CudaExecutionView execution);

} // namespace ninfer::ops
