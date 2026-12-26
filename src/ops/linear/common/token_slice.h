// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "ops/common/host/launch.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ninfer::ops::common {

// Token-fast GEMM rasters keep the activation operand of one grid in L2 while the weight row
// tiles stream past it. Above a few thousand tokens that operand outgrows L2 and is re-read
// from DRAM once per row tile, so large prefill GEMMs launch at most this many tokens per
// grid (the 4096-token chunk they are tuned at).
inline std::int32_t gemm_token_slice() { return 4096; }

// for_each_token_slice with near-equal slices of at most max_tokens (whole blocks) when
// max_tokens > 0; the grid-y limit still applies.
template <class Launch>
void for_each_gemm_token_slice(std::int32_t tokens, std::int32_t columns_per_block,
                               std::int32_t max_tokens, Launch&& launch) {
    if (max_tokens < columns_per_block || tokens <= max_tokens) {
        for_each_token_slice(tokens, columns_per_block, launch);
        return;
    }
    const std::int32_t slices = (tokens + max_tokens - 1) / max_tokens;
    const std::int32_t even   = (tokens + slices - 1) / slices;
    const std::int32_t size   = (even + columns_per_block - 1) / columns_per_block * columns_per_block;
    for (std::int32_t offset = 0; offset < tokens; offset += size) {
        const std::int32_t count = std::min(size, tokens - offset);
        for_each_token_slice(count, columns_per_block,
                             [&](std::int32_t inner, std::int32_t n) { launch(offset + inner, n); });
    }
}

} // namespace ninfer::ops::common
