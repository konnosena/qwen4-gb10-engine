// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include "models/common/context/request_ledger.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ninfer::models::speculative {

// Most drafts one copied proposal carries: verification takes at most 16 columns per row.
inline constexpr std::uint32_t kCopyDraftLimit = 15;
// Most drafts of a copied proposal verified as the only row of its round (32 columns).
inline constexpr std::uint32_t kSingleRowCopyDraftLimit = 31;

// Proposes, as drafts after the newest token, the tokens that followed an earlier occurrence
// of the request's newest tokens in its prompt or accepted output. The proposal is a
// deterministic function of the accepted text, so verifying it as a one-point proposal law
// keeps the target distribution exactly.
//
// A proposal needs a long exact match before the request enters copying, and a short one
// while consecutive proposals keep being accepted. The verified width doubles after each
// fully accepted proposal, up to 32 columns when the caller's limit allows it, and returns
// to the starting width after a partial one; a proposal rejected at its first token pauses
// copying for a number of rounds that doubles with each consecutive rejection.
class CopyDraftSource {
public:
    // Writes up to `limit` drafts to `out` and returns their count (zero: no proposal).
    std::uint32_t propose(const context::TokenView& tokens, std::size_t prompt_tokens,
                          std::uint32_t limit, std::vector<TokenId>& out);
    // Reports how many of the last proposal's drafts verification accepted.
    void observe(std::uint32_t drafted, std::uint32_t accepted) noexcept;

private:
    void extend(const context::TokenView& tokens);
    [[nodiscard]] std::uint64_t key(std::size_t end) const noexcept;

    std::vector<TokenId> tokens_;
    std::vector<std::uint32_t> previous_;
    std::unordered_map<std::uint64_t, std::uint32_t> latest_;
    std::uint32_t width_ = 0, start_width_ = 0, pause_ = 0, rejections_ = 0;
    // Where the source's next proposal starts when every draft is accepted.
    std::uint32_t continuation_ = UINT32_MAX;
};

} // namespace ninfer::models::speculative
