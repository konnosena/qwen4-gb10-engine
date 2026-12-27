// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear/compact_q4/compact_q4.h"
#include "ops/linear/compact_q4/compact_q4.cuh"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::ops::detail::compact_q4 {
namespace {

bool covered(int n, int k) {
    return (n == 12288 && k == 2048) || (n == 2560 && k == 2048) ||
           (n == 2048 && (k == 2048 || k == 6144 || k == 10240));
}

bool is_q4(const Weight& w) {
    return w.qtype == QType::Q4_G64_FP16 && w.layout == QuantLayout::RowSplit && w.qdata &&
           w.scales && w.padded_shape[1] == w.k && covered(w.n, w.k);
}

int capacity(int columns) {
    return columns <= 4 ? 4 : columns <= 8 ? 8 : columns <= 16 ? 16 : columns <= 24 ? 24 : 32;
}

Q4LinearOperands operands(const Tensor& x, const Weight& w) {
    return {static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            w.n,
            w.k,
            x.ne[1],
            w.k};
}

// Two staged K tiles help the narrowest tile on the long rows.
template <int K, int Columns>
void project(const Q4LinearOperands& o, __nv_bfloat16* out, cudaStream_t stream) {
    launch_projection<ProjectionSchedule<K, Columns, 8, Columns <= 4 && K >= 6144 ? 2 : 1>>(
        o, out, stream);
}

template <int K>
void project_columns(const Q4LinearOperands& o, __nv_bfloat16* out, cudaStream_t stream) {
    switch (capacity(o.tokens)) {
    case 4:
        return project<K, 4>(o, out, stream);
    case 8:
        return project<K, 8>(o, out, stream);
    case 16:
        return project<K, 16>(o, out, stream);
    case 24:
        return project<K, 24>(o, out, stream);
    default:
        return project<K, 32>(o, out, stream);
    }
}

template <int Columns>
void split(const Q4LinearOperands& o, SplitOutput out, cudaStream_t stream) {
    launch_split<ProjectionSchedule<2048, Columns>>(o, out, stream);
}

template <int Columns>
void gate_up(const Q4LinearOperands& o, __nv_bfloat16* out, cudaStream_t stream) {
    launch_swiglu<SwiGluSchedule<2048, Columns, 8, Columns <= 4 ? 2 : 1>, 6144>(o, out, stream);
}
} // namespace

// Allocates the Q4 planes of an n x k weight, runs the conversion and describes the result.
template <class Convert>
Weight quantize(Device device, int n, int k, Convert convert) {
    const std::size_t groups = std::size_t(n) * (k / kGroupK);
    void* codes              = nullptr;
    void* scales             = nullptr;
    CUDA_CHECK(cudaMalloc(&codes, groups * 32));
    CUDA_CHECK(cudaMalloc(&scales, groups * sizeof(__half)));
    const auto threads = std::int64_t(groups) * 32;
    convert(unsigned((threads + 255) / 256), static_cast<std::uint8_t*>(codes),
            static_cast<__half*>(scales));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    Weight w;
    w.device          = device;
    w.payload         = codes;
    w.payload_bytes   = groups * (32 + sizeof(__half));
    w.qtype           = QType::Q4_G64_FP16;
    w.group_size      = kGroupK;
    w.shape[0]        = n;
    w.shape[1]        = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.ndim            = 2;
    w.qdata           = codes;
    w.scales          = scales;
    w.n               = n;
    w.k               = k;
    w.group           = kGroupK;
    w.layout          = QuantLayout::RowSplit;
    w.scale_dtype     = DType::FP16;
    return w;
}

std::optional<Weight> from_q8(const Weight& q8) {
    if (q8.device.type() != DeviceType::CUDA || q8.qtype != QType::Q8_G32_FP16 ||
        q8.layout != QuantLayout::RowSplit || q8.scale_dtype != DType::FP16 ||
        q8.group_size != 32 || q8.qhigh || !q8.qdata || !q8.scales || q8.padded_shape[1] < q8.k ||
        q8.padded_shape[1] % 32 != 0 || !covered(q8.n, q8.k))
        return std::nullopt;
    return quantize(q8.device, q8.n, q8.k, [&](unsigned blocks, std::uint8_t* codes, __half* scales) {
        q4_from_q8_kernel<<<blocks, 256>>>(static_cast<const std::int8_t*>(q8.qdata),
                                           static_cast<const __half*>(q8.scales), q8.n, q8.k,
                                           q8.padded_shape[1], codes, scales);
    });
}

std::optional<Weight> from_bf16(const Weight& bf16) {
    if (bf16.device.type() != DeviceType::CUDA || bf16.qtype != QType::BF16 ||
        bf16.layout != QuantLayout::Contiguous || bf16.ndim != 2 || !bf16.qdata || bf16.qhigh ||
        bf16.scales || bf16.n <= 0 || bf16.k <= 0 || bf16.k % kGroupK != 0 ||
        bf16.padded_shape[1] != bf16.k ||
        bf16.payload_bytes < std::size_t(bf16.n) * bf16.k * sizeof(__nv_bfloat16))
        return std::nullopt;
    return quantize(bf16.device, bf16.n, bf16.k,
                    [&](unsigned blocks, std::uint8_t* codes, __half* scales) {
                        q4_from_bf16_kernel<<<blocks, 256>>>(
                            static_cast<const __nv_bfloat16*>(bf16.qdata), bf16.n, bf16.k, codes,
                            scales);
                    });
}

bool swiglu_supported(const Weight& q4, int columns) {
    return is_q4(q4) && q4.n == 12288 && columns >= 1 && columns <= kMaxColumns;
}

void swiglu(const Tensor& x, const Weight& q4, Tensor& out, cudaStream_t stream) {
    const int columns = x.ne[1];
    if (!swiglu_supported(q4, columns) || x.ne[0] != q4.k || out.ne[0] != q4.n / 2 ||
        out.ne[1] != columns)
        throw std::invalid_argument("compact Q4 swiglu: unsupported operands");
    const auto o = operands(x, q4);
    auto* y      = static_cast<__nv_bfloat16*>(out.data);
    switch (capacity(columns)) {
    case 4:
        return gate_up<4>(o, y, stream);
    case 8:
        return gate_up<8>(o, y, stream);
    case 16:
        return gate_up<16>(o, y, stream);
    case 24:
        return gate_up<24>(o, y, stream);
    default:
        return gate_up<32>(o, y, stream);
    }
}

bool projection_supported(const Weight& q4, int columns) {
    return is_q4(q4) && q4.n == 2048 && columns >= 1 && columns <= kMaxColumns;
}

void projection(const Tensor& x, const Weight& q4, Tensor& out, cudaStream_t stream) {
    const int columns = x.ne[1];
    if (!projection_supported(q4, columns) || x.ne[0] != q4.k || out.ne[0] != q4.n ||
        out.ne[1] != columns)
        throw std::invalid_argument("compact Q4 projection: unsupported operands");
    const auto o = operands(x, q4);
    auto* y      = static_cast<__nv_bfloat16*>(out.data);
    switch (q4.k) {
    case 2048:
        return project_columns<2048>(o, y, stream);
    case 6144:
        return project_columns<6144>(o, y, stream);
    default:
        return project_columns<10240>(o, y, stream);
    }
}

bool split_supported(const Weight& q4, int columns) {
    return is_q4(q4) && q4.n == 2560 && columns >= 1 && columns <= kMaxColumns;
}

void split_projection(const Tensor& x, const Weight& q4, std::span<const Tensor> outputs,
                      cudaStream_t stream) {
    const int columns = x.ne[1];
    if (!split_supported(q4, columns) || x.ne[0] != q4.k || outputs.size() != 3 ||
        outputs[0].ne[0] + outputs[1].ne[0] + outputs[2].ne[0] != q4.n ||
        outputs[1].ne[0] != outputs[2].ne[0] || outputs[0].ne[1] != columns ||
        outputs[1].ne[1] != columns || outputs[2].ne[1] != columns)
        throw std::invalid_argument("compact Q4 split projection: unsupported operands");
    const SplitOutput out{static_cast<__nv_bfloat16*>(outputs[0].data),
                          static_cast<__nv_bfloat16*>(outputs[1].data),
                          static_cast<__nv_bfloat16*>(outputs[2].data), outputs[0].ne[0],
                          outputs[1].ne[0], outputs[2].ne[0]};
    const auto o = operands(x, q4);
    switch (capacity(columns)) {
    case 4:
        return split<4>(o, out, stream);
    case 8:
        return split<8>(o, out, stream);
    case 16:
        return split<16>(o, out, stream);
    case 24:
        return split<24>(o, out, stream);
    default:
        return split<32>(o, out, stream);
    }
}

} // namespace ninfer::ops::detail::compact_q4
