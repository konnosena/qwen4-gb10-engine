// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear/dense_nvfp4/w4a16.h"

#include "core/device.h"
#include "ops/linear/dense_nvfp4/w4a16.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::dense_w4a16 {
namespace {
constexpr int kMaxSegments = 6;
constexpr int kMaxColumns  = 32;

struct Segments {
    void* data[kMaxSegments];
    int begin[kMaxSegments + 1];
    int count;
    int fp32; // every segment FP32 instead of BF16

    __device__ __forceinline__ void store(int row, int token, float value) const {
        int s = 0;
        while (s + 1 < count && row >= begin[s + 1]) ++s;
        const auto at = static_cast<std::int64_t>(token) * (begin[s + 1] - begin[s]) + row - begin[s];
        if (fp32)
            static_cast<float*>(data[s])[at] = value;
        else
            static_cast<__nv_bfloat16*>(data[s])[at] = __float2bfloat16_rn(value);
    }
};

template <int SPW, int NT, int WS, int KS, int D>
__global__ void __launch_bounds__(WS* KS * 32)
    project_kernel(const std::uint8_t* __restrict__ weight, const __nv_bfloat16* __restrict__ x,
                   int tokens, Segments seg, float alpha) {
    using Shape = CtaShape<SPW, NT, WS, KS>;
    __shared__ typename Shape::Shared shared;
    const int strip0 = static_cast<int>(blockIdx.x) * WS * SPW;
    Shape::template contract<D>(weight, strip0, x, tokens, shared);
    const int row0 = strip0 * 32;
    for (int idx = static_cast<int>(threadIdx.x); idx < Shape::kRows * tokens;
         idx += Shape::kThreads) {
        const int token = idx / Shape::kRows, r = idx - token * Shape::kRows;
        seg.store(row0 + r, token, Shape::finish(shared, r, token, alpha));
    }
}

template <int SPW, int NT, int WS, int KS, int D>
void launch(const Tensor& x, const dense_nvfp4::PanelWeight& w, const Segments& seg,
            cudaStream_t stream) {
    constexpr int kStripsPerCta = WS * SPW;
    const int strips            = w.n / 32;
    if (strips % kStripsPerCta)
        throw std::invalid_argument("dense_w4a16: N is not a whole number of CTA tiles");
    project_kernel<SPW, NT, WS, KS, D><<<strips / kStripsPerCta, WS * KS * 32, 0, stream>>>(
        w.data, static_cast<const __nv_bfloat16*>(x.data), x.ne[1], seg, w.weight_global);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void project(const Tensor& x, const dense_nvfp4::PanelWeight& w, std::span<const Tensor> outputs,
             cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (x.dtype != DType::BF16 || x.ne[0] != w.k || w.k != kK || tokens <= 0 ||
        tokens > kMaxColumns || !x.is_contiguous() || w.n % 128 || !w.data || outputs.empty() ||
        outputs.size() > static_cast<std::size_t>(kMaxSegments) ||
        reinterpret_cast<std::uintptr_t>(x.data) % 16)
        throw std::invalid_argument("dense_w4a16: invalid activation or weight");
    Segments seg{};
    seg.count = static_cast<int>(outputs.size());
    seg.fp32  = outputs[0].dtype == DType::FP32;
    int begin = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const Tensor& o = outputs[i];
        if (o.dtype != (seg.fp32 ? DType::FP32 : DType::BF16) || o.ne[1] != tokens ||
            o.ne[0] <= 0 || !o.is_contiguous())
            throw std::invalid_argument("dense_w4a16: invalid output segment");
        seg.data[i]  = o.data;
        seg.begin[i] = begin;
        begin += o.ne[0];
    }
    seg.begin[outputs.size()] = begin;
    if (begin != w.n) throw std::invalid_argument("dense_w4a16: outputs do not partition N");
    // Two strips per CTA with K split in two at M <= 16; one strip per warp with K split in four
    // at M <= 32.
    if (tokens <= 8) return launch<1, 1, 2, 2, 3>(x, w, seg, stream);
    if (tokens <= 16) return launch<1, 2, 2, 2, 3>(x, w, seg, stream);
    return launch<1, 4, 1, 4, 2>(x, w, seg, stream);
}

} // namespace ninfer::ops::detail::dense_w4a16
