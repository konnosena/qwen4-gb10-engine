// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/*
 * NVFP4 activation of a dense W4A4 projection input x [M, K] (token-major rows), shared by the
 * producers that quantize x (the projection itself, or the op that computed x) and the W4A4 GEMM.
 *
 *   codes  : rows_padded x K/2 bytes, row-major. Byte j of row m holds x[m, 2j] in bits 0-3 and
 *            x[m, 2j+1] in bits 4-7, each as an E2M1 code.
 *   scales : one E4M3 scale per 16 consecutive k of a row, stored in the block_scale_k16_m128x4_v1
 *            layout that NVFP4 weight scales use (QuantLayout::BlockScaleK16M128x4), with
 *            rows_padded rows and K/16 columns.
 *   value(m, k) = e2m1(code) * e4m3(scale) * global_scale.
 *
 * Quantization of one group of 16 BF16 words v[0..15] (the stored BF16 values of x), with
 * gs = global_scale and IEEE round-to-nearest-even single-precision operations:
 *   amax = max |v[i]|; when amax is not positive the scale and every code are zero.
 *   c6 = E4M3(amax / (6 * gs)), c4 = E4M3(amax / (4 * gs)), round to nearest even, saturating.
 *   Candidates, in order: c6, c6 - 1, c6 + 1, c4, c4 - 1, c4 + 1 as byte values; those outside
 *   1..126 are skipped.
 *   For a candidate c: S = float(c) * gs, R = 1 / S, q[i] = E2M1(v[i] * R) (round to nearest
 *   even, saturating; small negative values keep code 8), d[i] = fma(-float(q[i]), S, v[i]),
 *   e[j] = d[4j]^2 followed by e[j] = fma(d[i], d[i], e[j]) for i = 4j+1, 4j+2, 4j+3, and
 *   err = (e[0] + e[1]) + (e[2] + e[3]).
 *   The first valid candidate is taken, and a later one replaces it only when its err is
 *   strictly smaller; the chosen c is the scale byte and its q[i] are the codes.
 * Every producer follows this rule, so planes written by different producers for the same BF16
 * x are bit-identical. Rows in [M, rows_padded) hold zero codes and zero scales.
 */
struct Nvfp4Activation {
    std::uint8_t* codes      = nullptr;
    std::uint8_t* scales     = nullptr;
    std::int32_t rows        = 0;
    std::int32_t rows_padded = 0;
    std::int32_t k           = 0;
    float global_scale       = 1.0F;
};

[[nodiscard]] constexpr std::int32_t nvfp4_activation_rows(std::int32_t m) {
    return (m + 127) / 128 * 128;
}

// Bytes of codes followed by scales for M rows of width K (K a multiple of 64).
[[nodiscard]] constexpr std::size_t nvfp4_activation_bytes(std::int32_t m, std::int32_t k) {
    const auto rows = std::size_t(nvfp4_activation_rows(m));
    return rows * std::size_t(k) / 2 + rows * std::size_t(k) / 16;
}

} // namespace ninfer::ops
