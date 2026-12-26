// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include <cstddef>
#include <cstdint>

// NVFP4 weights of the dense projections W [N, K] (N % 128 == 0, K % 128 == 0) in the panel
// layout read by the prefill W4A4 GEMM (gemm.h) and the decode W4A16 kernels (w4a16.h).
//
// W is cut into panels of 128 rows. A panel stores its K/64 slices back to back; a slice
// (128 rows x 64 k, kSliceBytes) holds the E2M1 codes of its four 32-row strips, then their E4M3
// block scales (one per 16 k):
//   codes  (bytes 0-4095): byte (2 * strip + half) * 512 + 16 * lane + i, where lane = 4 * r8 + q
//            covers the rows r0 = 32 * strip + 16 * half + r8 and r1 = r0 + 8:
//              i  0-3  : r0, k 8q .. 8q + 7         i  4-7  : r0, k 32 + 8q .. 32 + 8q + 7
//              i  8-11 : r1, k 8q .. 8q + 7         i 12-15 : r1, k 32 + 8q .. 32 + 8q + 7
//            Two codes per byte, the lower k in the low nibble. Bytes 0-7 and 8-15 of a lane are
//            its mma.m16n8k64 (e2m1) B operands for the 8-row tiles at r0 - r8 and r1 - r8.
//   scales (bytes 4096-4607): byte 4096 + 128 * strip + 16 * r8 + 4 * quarter + group holds the
//            scale of row 32 * strip + 8 * quarter + r8 for k 16 * group .. 16 * group + 15.
// value(n, k) = e2m1(code) * e4m3(scale) * weight_global.
namespace ninfer::ops::detail::dense_nvfp4 {

inline constexpr int kPanelRows      = 128;
inline constexpr int kSliceK         = 64;
inline constexpr int kSliceCodeBytes = 4096;
inline constexpr int kSliceBytes     = 4608;

struct PanelWeight {
    const std::uint8_t* data = nullptr;
    std::int32_t n           = 0;
    std::int32_t k           = 0;
    float weight_global      = 1.0F; // W = e2m1 * e4m3 * weight_global
    float activation_global  = 1.0F; // global scale of the NVFP4 activation planes it reads
};

[[nodiscard]] constexpr std::size_t panel_weight_bytes(std::int32_t n, std::int32_t k) {
    return std::size_t(n / kPanelRows) * std::size_t(k / kSliceK) * kSliceBytes;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
    [[nodiscard]] constexpr std::int64_t
    slice_offset(std::int32_t panel, std::int32_t slice, std::int32_t k) {
    return (std::int64_t(panel) * (k / kSliceK) + slice) * kSliceBytes;
}

} // namespace ninfer::ops::detail::dense_nvfp4
