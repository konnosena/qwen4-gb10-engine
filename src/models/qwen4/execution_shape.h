// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include "models/common/speculative/copy_draft.h"
#include "ninfer/types.h"

#include <algorithm>

namespace ninfer::models::qwen4 {

// Drafts one verification carries per row. DFlash2 rounds also verify copied proposals.
[[nodiscard]] inline std::uint32_t verify_draft_capacity(SpeculativeBackend backend,
                                                         std::uint32_t draft_tokens) noexcept {
    return backend == SpeculativeBackend::DFlash2 && draft_tokens
               ? std::max(draft_tokens, speculative::kCopyDraftLimit)
               : draft_tokens;
}

// Drafts of a copied proposal verified as the only row of its round. Its columns use the
// verification capacity of the other rows, which therefore must hold 32 columns in total.
[[nodiscard]] inline std::uint32_t copy_draft_capacity(SpeculativeBackend backend,
                                                       std::uint32_t draft_tokens,
                                                       std::uint32_t max_concurrency) noexcept {
    const auto drafts = verify_draft_capacity(backend, draft_tokens);
    if (backend != SpeculativeBackend::DFlash2 || !draft_tokens) return drafts;
    return std::uint64_t(max_concurrency) * (drafts + 1) >=
                   speculative::kSingleRowCopyDraftLimit + 1
               ? std::max(drafts, speculative::kSingleRowCopyDraftLimit)
               : drafts;
}

struct ExecutionShape {
    std::uint32_t max_context, max_concurrency, prefill_chunk, draft_tokens;
    KvCacheStorage kv_storage;
    EnginePurpose purpose;
    bool context_cache = false;
    bool cuda_graph    = false;
    bool gpu_timing    = false;
    SpeculativeLengthPolicy length_policy = SpeculativeLengthPolicy::Adaptive;
    LinearStateDType linear_state_dtype   = LinearStateDType::Float32;

    SpeculativeBackend speculative = SpeculativeBackend::None;
    bool narrow_dflash_targets     = false;

    [[nodiscard]] std::uint32_t verify_drafts() const noexcept {
        return verify_draft_capacity(speculative, draft_tokens);
    }

    [[nodiscard]] std::uint32_t copy_drafts() const noexcept {
        return copy_draft_capacity(speculative, draft_tokens, max_concurrency);
    }

    bool operator==(const ExecutionShape&) const = default;
};

} // namespace ninfer::models::qwen4
