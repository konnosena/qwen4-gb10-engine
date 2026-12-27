// Modified in 2026 by Qwen4 GB10 contributors.
#include "ops/linear_attention/gated_delta_net/control/kernels/mma_launch.cuh"
#include "ops/linear_attention/gated_delta_net/control/kernels/gemv.cuh"
#include "core/platform.h"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/common/full_rows_gemm.cuh"

#include <cstdlib>

namespace ninfer::ops::detail::gdn_control {
namespace {
template <int Columns, int Threads>
void launch_tiled_gemv(const Inputs& in, GdnControlOutputs out, cudaStream_t stream) {
    const int columns = in.x.ne[1];
    const dim3 grid(64, (columns + Columns - 1) / Columns);
    tiled_gemv_kernel<32, 2048, Columns, Threads><<<grid, Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in.x.data), static_cast<const __nv_bfloat16*>(in.a),
        static_cast<const __nv_bfloat16*>(in.b), static_cast<const float*>(in.a_log.data),
        static_cast<const float*>(in.dt_bias.data), static_cast<float*>(out.g.data),
        static_cast<float*>(out.beta.data), columns);
    CUDA_CHECK(cudaGetLastError());
}
// Paired control rows: 0..31 are a, 32..63 are b.
struct PairedRows {
    const __nv_bfloat16 *a, *b;
    __device__ __forceinline__ const __nv_bfloat16* row(int r) const {
        return r < 32 ? a + std::int64_t(r) * 2048 : b + std::int64_t(r - 32) * 2048;
    }
};

struct ControlEpilogue {
    const float *a_log, *dt_bias;
    float *g, *beta;
    __device__ __forceinline__ void store2(int token, int row, float v0, float v1) const {
        if (row < 32) {
            g[token * 32 + row]     = -expf(a_log[row]) * common::softplus(v0 + dt_bias[row]);
            g[token * 32 + row + 1] = -expf(a_log[row + 1]) * common::softplus(v1 + dt_bias[row + 1]);
        } else {
            beta[token * 32 + row - 32] = common::sigmoid(v0);
            beta[token * 32 + row - 31] = common::sigmoid(v1);
        }
    }
};

// Large prefill: one CTA per 64 tokens over all 64 control rows reads x once
bool launch_full_rows(const Inputs& in, GdnControlOutputs out, cudaStream_t stream) {
    const int columns = in.x.ne[1];
    if (!NINFER_TARGET_SPARK || columns < 1024) return false;
    using G = full_rows::Geometry<64, 3, 64>;
    full_rows::launch<G, 2048>(
        static_cast<const __nv_bfloat16*>(in.x.data),
        PairedRows{static_cast<const __nv_bfloat16*>(in.a), static_cast<const __nv_bfloat16*>(in.b)},
        ControlEpilogue{static_cast<const float*>(in.a_log.data),
                        static_cast<const float*>(in.dt_bias.data), static_cast<float*>(out.g.data),
                        static_cast<float*>(out.beta.data)},
        columns, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace

void launch_n64_k2048(const Inputs& in, GdnControlOutputs out, Plan plan, Scratch scratch,
                      CudaExecutionView e) {
    if (plan.kernel != Kernel::TiledGemv && launch_full_rows(in, out, e.stream())) return;
    if (plan.kernel == Kernel::TiledGemv) {
#if NINFER_TARGET_SPARK
        if (plan.tile_cols == 2) return launch_tiled_gemv<2, 128>(in, out, e.stream());
#endif
        return launch_tiled_gemv<1, 256>(in, out, e.stream());
    }
    using Geometry = MmaGeometry<32, 2048, 64>;
#if NINFER_TARGET_SPARK
    if (plan.tile_cols == 32) {
        if (!launch_mma<MmaGeometry<32, 2048, 32>, 16, 4>(in, out, scratch, e))
            (void)launch_mma<Geometry, 1>(in, out, {}, e);
        return;
    }
    if (plan.tile_cols == 128) {
        using Wide = MmaGeometry<32, 2048, 128>;
        if (plan.split_k == 1) {
            (void)launch_mma<Wide, 1>(in, out, {}, e);
        } else if (!launch_mma<Wide, 2>(in, out, scratch, e)) {
            (void)launch_mma<Wide, 1>(in, out, {}, e);
        }
        return;
    }
#endif
    bool launched = false;
    switch (plan.split_k) {
    case 16:
        launched = launch_mma<Geometry, 16>(in, out, scratch, e);
        break;
    case 8:
        launched = launch_mma<Geometry, 8>(in, out, scratch, e);
        break;
    case 4:
        launched = launch_mma<Geometry, 4>(in, out, scratch, e);
        break;
    case 2:
        launched = launch_mma<Geometry, 2>(in, out, scratch, e);
        break;
    case 1:
        launched = launch_mma<Geometry, 1>(in, out, {}, e);
        break;
    default:
        throw std::logic_error("gdn_control: invalid 64x2048 plan");
    }
    if (!launched) (void)launch_mma<Geometry, 1>(in, out, {}, e);
}

bool launch_norm_n64_k2048(const Inputs& in, const Norm& norm, GdnControlOutputs out, NormPlan plan,
                           Scratch scratch, CudaExecutionView e) {
    using Geometry = MmaGeometry<32, 2048, 64>;
    switch (plan.capacity) {
    case 6:
        return launch_mma<Geometry, 32, 8, true, 6>(in, out, scratch, e, &norm);
    case 8:
        return launch_mma<Geometry, 32, 8, true, 8>(in, out, scratch, e, &norm);
    case 12:
        return launch_mma<Geometry, 32, 8, true, 12>(in, out, scratch, e, &norm);
    case 16:
        return launch_mma<Geometry, 32, 8, true, 16>(in, out, scratch, e, &norm);
    }
    throw std::logic_error("gdn_control: invalid normalized column capacity");
}

namespace {
// One thread per (token, eight control rows): ControlEpilogue on BF16 projection rows.
__global__ void __launch_bounds__(256)
    control_from_rows_kernel(const __nv_bfloat16* __restrict__ rows, int stride,
                             const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                             float* __restrict__ g, float* __restrict__ beta, int columns) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int token = index / 8, first = index % 8 * 8;
    if (token >= columns) return;
    const uint4 bits = *reinterpret_cast<const uint4*>(rows + std::int64_t(token) * stride + first);
    const std::uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
    float out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __uint_as_float(i % 2 ? words[i / 2] & 0xFFFF0000U : words[i / 2] << 16);
        const int row = first + i;
        out[i] = row < 32 ? -expf(a_log[row]) * common::softplus(v + dt_bias[row])
                          : common::sigmoid(v);
    }
    float* dst = first < 32 ? g + token * 32 + first : beta + token * 32 + first - 32;
    reinterpret_cast<float4*>(dst)[0] = make_float4(out[0], out[1], out[2], out[3]);
    reinterpret_cast<float4*>(dst)[1] = make_float4(out[4], out[5], out[6], out[7]);
}
} // namespace
} // namespace ninfer::ops::detail::gdn_control

namespace ninfer::ops {
void gdn_control_from_rows(const Tensor& rows, const Tensor& a_log, const Tensor& dt_bias,
                           GdnControlOutputs out, CudaExecutionView execution) {
    const int columns = rows.ne[1];
    if (rows.dtype != DType::BF16 || rows.ne[0] < 64 || !rows.is_contiguous() ||
        a_log.dtype != DType::FP32 || dt_bias.dtype != DType::FP32 ||
        out.g.dtype != DType::FP32 || out.beta.dtype != DType::FP32 || out.g.ne[0] != 32 ||
        out.beta.ne[0] != 32 || out.g.ne[1] != columns || out.beta.ne[1] != columns ||
        a_log.ne[0] < 32 || dt_bias.ne[0] < 32)
        throw std::invalid_argument("gdn_control_from_rows: invalid operands");
    if (columns <= 0) return;
    if (rows.ne[0] % 8 || reinterpret_cast<std::uintptr_t>(rows.data) % 16 ||
        reinterpret_cast<std::uintptr_t>(out.g.data) % 16 ||
        reinterpret_cast<std::uintptr_t>(out.beta.data) % 16)
        throw std::invalid_argument("gdn_control_from_rows: misaligned operands");
    const std::int64_t threads = std::int64_t(columns) * 8;
    detail::gdn_control::control_from_rows_kernel<<<static_cast<unsigned>((threads + 255) / 256),
                                                    256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(rows.data), rows.ne[0],
        static_cast<const float*>(a_log.data), static_cast<const float*>(dt_bias.data),
        static_cast<float*>(out.g.data), static_cast<float*>(out.beta.data), columns);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
