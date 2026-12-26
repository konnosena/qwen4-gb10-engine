// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/linear_attention/gated_delta_net/input_conv/w4a16/launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/dense_nvfp4/w4a16.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"

#include <stdexcept>
#include <variant>

namespace ninfer::ops::detail::gdn_w4a16 {
namespace {
using dense_w4a16::CtaShape;

constexpr int kInputRows     = 2048;
constexpr int kProjectedRows = 12288;
constexpr int kValueRows     = 4096;
constexpr int kChannels      = kProjectedRows - kValueRows;
constexpr int kControlRows   = 64; // 32 a rows (-> g) then 32 b rows (-> beta)
constexpr int kHeads         = 32;
using ConvGeometry           = GdnConvGeometry<kValueRows>;

struct Control {
    const __nv_bfloat16* weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

// Each control warp owns two BF16 rows; lanes split K in 16-value chunks (8 KiB per warp, about
// the bytes of one NVFP4 warp, so the control CTAs finish with the projection CTAs).
template <int T, int Warps>
__device__ __forceinline__ void control_rows(const __nv_bfloat16* __restrict__ x, Control c) {
    const int lane = threadIdx.x & 31;
    const int warp = static_cast<int>(blockIdx.x) * Warps + static_cast<int>(threadIdx.x) / 32;
    float acc[2][T] = {};
#pragma unroll
    for (int phase = 0; phase < kInputRows / 512; ++phase) {
        const int k = phase * 512 + lane * 16;
        uint4 w[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const __nv_bfloat16* p = c.weights + static_cast<std::int64_t>(2 * warp + r) * kInputRows + k;
            w[r][0]                = dense_w4a16::load_x(p);
            w[r][1]                = dense_w4a16::load_x(p + 8);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 xv[2] = {dense_w4a16::load_x(x + t * kInputRows + k),
                                 dense_w4a16::load_x(x + t * kInputRows + k + 8)};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned xw[4] = {xv[h].x, xv[h].y, xv[h].z, xv[h].w};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned ww[4] = {w[r][h].x, w[r][h].y, w[r][h].z, w[r][h].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf = common::bf16x2_bits_to_float2(xw[i]);
                        const float2 wf = common::bf16x2_bits_to_float2(ww[i]);
                        acc[r][t]       = fmaf(xf.y, wf.y, fmaf(xf.x, wf.x, acc[r][t]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = 2 * warp + r;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float value = common::warp_reduce_sum(acc[r][t]);
            if (!lane) {
                if (row < kHeads)
                    c.g[t * kHeads + row] =
                        -expf(c.a_log[row]) * common::softplus(value + c.dt_bias[row]);
                else
                    c.beta[t * kHeads + row - kHeads] = common::sigmoid(value);
            }
        }
    }
}

template <int T, int SPW, int WS, int KS, int D, class Output>
__global__ void __launch_bounds__(WS* KS * 32)
    conv_control_kernel(const std::uint8_t* __restrict__ weight, const __nv_bfloat16* __restrict__ x,
                        float alpha, Control control, Output output) {
    constexpr int kWarps        = WS * KS;
    constexpr int kControlCtas  = kControlRows / 2 / kWarps;
    static_assert(kControlRows / 2 % kWarps == 0);
    if (static_cast<int>(blockIdx.x) < kControlCtas) {
        if (control.weights) control_rows<T, kWarps>(x, control);
        return;
    }
    using Shape = CtaShape<SPW, 1, WS, KS>;
    __shared__ typename Shape::Shared shared;
    const int strip0 = (static_cast<int>(blockIdx.x) - kControlCtas) * WS * SPW;
    Shape::template contract<D>(weight, strip0, x, T, shared);
    if (static_cast<int>(threadIdx.x) < Shape::kRows) {
        float values[T];
#pragma unroll
        for (int t = 0; t < T; ++t)
            values[t] = Shape::finish(shared, static_cast<int>(threadIdx.x), t, alpha);
        output.store_row(strip0 * 32 + static_cast<int>(threadIdx.x), values);
    }
}

template <int T, int SPW, int WS, int KS, int D, class Output>
void launch_shape(const dense_nvfp4::PanelWeight& w, const Tensor& x, Control control,
                  const Output& output, cudaStream_t stream) {
    constexpr int kWarps       = WS * KS;
    constexpr int kControlCtas = kControlRows / 2 / kWarps;
    constexpr int kCtas        = kProjectedRows / 32 / (WS * SPW);
    conv_control_kernel<T, SPW, WS, KS, D><<<kControlCtas + kCtas, kWarps * 32, 0, stream>>>(
        w.data, static_cast<const __nv_bfloat16*>(x.data), w.weight_global, control,
        output);
    CUDA_CHECK(cudaGetLastError());
}

template <int T, class Publish>
void launch_fused(const Tensor& x, const dense_nvfp4::PanelWeight& w, const Tensor& conv_weight,
                  const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                  Tensor& query, Tensor& key, Tensor& value, Tensor& z, Publish publish,
                  Control control, cudaStream_t stream) {
    const auto output = make_gdn_conv_output<ConvGeometry, T>(
        conv_weight, conv_states, valid_columns, query, key, value, z, publish);
    // Two strips per CTA, K split in two (fastest of the measured shapes at T = 1 and T = 4:
    // 65-67 us per layer against 64 us of weight traffic).
    launch_shape<T, 1, 2, 2, 3>(w, x, control, output, stream);
}

template <class Launch>
void launch_window(int columns, Launch launch) {
    switch (columns) {
    case 1:
        return launch.template operator()<1>();
    case 2:
        return launch.template operator()<2>();
    case 3:
        return launch.template operator()<3>();
    case 4:
        return launch.template operator()<4>();
    case 5:
        return launch.template operator()<5>();
    case 6:
        return launch.template operator()<6>();
    case 7:
        return launch.template operator()<7>();
    case 8:
        return launch.template operator()<8>();
    default:
        throw std::logic_error("GDN W4A16 fused window received an unplanned width");
    }
}
} // namespace

void launch_control(const Tensor& x, const dense_nvfp4::PanelWeight& weights, const Tensor& conv,
                    ConstStateFieldView source, GdnConvDestination destination, const Tensor& valid,
                    GdnConvOutputs out, const Weight& ctrl_weights, GdnConvControl ctrl,
                    cudaStream_t stream) {
    if (weights.n != kProjectedRows || weights.k != kInputRows || !weights.data)
        throw std::invalid_argument("GDN W4A16: parent geometry");
    const Control c{static_cast<const __nv_bfloat16*>(ctrl_weights.qdata),
                    static_cast<const float*>(ctrl.a_log.data),
                    static_cast<const float*>(ctrl.dt_bias.data),
                    static_cast<float*>(ctrl.out.g.data), static_cast<float*>(ctrl.out.beta.data)};
    const auto run = [&]<int T>(auto publish) {
        launch_fused<T>(x, weights, conv, source, valid, out.query, out.key, out.value, out.z,
                        publish, c, stream);
    };
    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const gdn_input::HistoryDestination dst{
            state->records.storage.data,
            static_cast<const std::int64_t*>(state->records.byte_offsets.data), nullptr,
            state->field.tensor.region.offset, 0};
        return run.template operator()<1>(make_snapshot_history_publish(dst, kChannels));
    }
    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, x.ne[1]};
    launch_window(x.ne[1], [&]<int T>() { run.template operator()<T>(publish); });
}

} // namespace ninfer::ops::detail::gdn_w4a16
