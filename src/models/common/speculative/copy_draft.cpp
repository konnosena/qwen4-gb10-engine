// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "models/common/speculative/copy_draft.h"

#include <algorithm>

namespace ninfer::models::speculative {
namespace {

constexpr std::size_t kGram           = 4;
constexpr std::uint32_t kNone         = UINT32_MAX;
// Repeats within the output (lists, headings) diverge more often than quotes of the prompt,
// so they need a longer match to start copying and start narrower.
constexpr std::uint32_t kPromptContext = 8, kOutputContext = 12, kKeepContext = kGram;
constexpr std::uint32_t kMaxContext = 64, kCandidates = 16;
constexpr std::uint32_t kPromptWidth = 8, kOutputWidth = 4;
constexpr std::uint32_t kMaxWidth = kSingleRowCopyDraftLimit + 1;
constexpr std::uint32_t kMinDrafts = 2, kMaxPause = 64;

} // namespace

std::uint64_t CopyDraftSource::key(std::size_t end) const noexcept {
    std::uint64_t h = 0;
    for (std::size_t i = end + 1 - kGram; i <= end; ++i)
        h = (h ^ static_cast<std::uint32_t>(tokens_[i])) * 0x9E3779B97F4A7C15ULL;
    return h;
}

void CopyDraftSource::extend(const context::TokenView& tokens) {
    const auto size = tokens.size();
    if (size < tokens_.size()) {
        tokens_.clear();
        previous_.clear();
        latest_.clear();
    }
    tokens_.reserve(size);
    previous_.reserve(size);
    for (std::size_t i = tokens_.size(); i < size; ++i) {
        tokens_.push_back(tokens[i]);
        if (i + 1 < kGram) {
            previous_.push_back(kNone);
            continue;
        }
        auto [entry, inserted] = latest_.try_emplace(key(i), static_cast<std::uint32_t>(i));
        previous_.push_back(inserted ? kNone : entry->second);
        entry->second = static_cast<std::uint32_t>(i);
    }
}

std::uint32_t CopyDraftSource::propose(const context::TokenView& tokens, std::size_t prompt_tokens,
                                       std::uint32_t limit, std::vector<TokenId>& out) {
    extend(tokens);
    out.clear();
    if (pause_) {
        --pause_;
        return 0;
    }
    const auto n = tokens_.size();
    if (n < kGram + 1 || limit < kMinDrafts) return 0;
    const auto last = n - 1;
    // The earlier occurrence ending at j matches the newest tokens over `context` positions.
    std::uint32_t best = kNone, best_context = 0, visited = 0;
    for (auto j = previous_[last]; j != kNone && visited < kCandidates;
         j = previous_[j], ++visited) {
        std::uint32_t context = 0;
        while (context < kMaxContext && context <= j &&
               tokens_[j - context] == tokens_[last - context])
            ++context;
        if (context >= kGram && context > best_context) {
            best         = j;
            best_context = context;
        }
    }
    const bool prompt = best != kNone && best < prompt_tokens;
    if (best == kNone ||
        best_context < (width_ ? kKeepContext : prompt ? kPromptContext : kOutputContext)) {
        width_ = 0;
        return 0;
    }
    // A different source restarts from its starting width.
    if (!width_ || best != continuation_)
        width_ = start_width_ = prompt ? kPromptWidth : kOutputWidth;
    const auto available = static_cast<std::uint32_t>(last - best);
    const auto count     = std::min({width_ - 1, available, limit});
    if (count < kMinDrafts) return 0;
    out.assign(tokens_.begin() + best + 1, tokens_.begin() + best + 1 + count);
    continuation_ = best + count + 1;
    return count;
}

void CopyDraftSource::observe(std::uint32_t drafted, std::uint32_t accepted) noexcept {
    if (!drafted) return;
    if (accepted == drafted) {
        width_      = std::min(2 * width_, kMaxWidth);
        rejections_ = 0;
    } else if (accepted) {
        width_      = start_width_;
        rejections_ = 0;
    } else {
        width_ = 0;
        pause_ = std::min(2U << std::min(rejections_, 5U), kMaxPause);
        rejections_++;
    }
}

} // namespace ninfer::models::speculative
