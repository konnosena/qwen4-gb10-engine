// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ops/gated_residual/mix/fp8/dgx_spark/prefill.h"

#include "core/pdl.cuh"
#include "ops/gated_residual/mix/fp8/dgx_spark/combine_encode.cuh"
#include "ops/gated_residual/mix/fp8/dgx_spark/rank_down.cuh"
#include "ops/gated_residual/mix/fp8/dgx_spark/up_gate_mix.cuh"
#include "ops/gated_residual/mix/fp8/kernel/geometry.h"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8::prefill {
namespace {
using Bf = __nv_bfloat16;

// Bits per value of the packed residual between chained calls.
constexpr int kResidualBits = 6;

struct Layout {
    std::size_t codes, scales, u_codes, u_scales, partials, bytes;
};

Layout layout(int slab) {
    std::size_t offset = 0;
    const auto take    = [&](std::size_t bytes) {
        const auto at = offset;
        offset        = (offset + bytes + 255) / 256 * 256;
        return at;
    };
    Layout l{};
    l.codes    = take(std::size_t(slab) * kTokenValues);
    l.scales   = take(std::size_t(slab) * 4 * sizeof(float));
    l.u_codes  = take(std::size_t(slab) * kDownRank);
    l.u_scales = take(std::size_t(slab) * sizeof(float));
    l.partials = take(std::size_t(slab) * 4 * kDownRank * sizeof(float));
    l.bytes    = offset;
    return l;
}

template <auto Kernel, int Bytes>
int resident_ctas() {
    static const int ctas = [] {
        int device = 0, sms = 0, per_sm = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, Kernel, kSlotThreads, Bytes));
        return sms * std::max(per_sm, 1);
    }();
    return ctas;
}

template <bool Unit, bool Inject, int InBits, int OutBits>
void submit_combine(const CombineEncodeArgs& args, cudaStream_t stream) {
    constexpr auto kernel = combine_encode<Unit, Inject, InBits, OutBits>;
    constexpr int bytes   = CombineStage<InBits>::kShared;
    static const bool carveout = [] {
        // Small shared stages leave the L1 cache to the per-token gain and injection reads.
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 32));
        return true;
    }();
    (void)carveout;
    const int shared = common::prepare_shared<bytes, kernel, true>();
    const int grid   = std::min(args.tokens, resident_ctas<kernel, bytes>());
    CUDA_CHECK(pdl::launch_dependent({dim3(grid), dim3(kSlotThreads), std::size_t(shared), stream}, kernel, args));
}

template <bool Unit, bool Inject>
void submit_combine_forms(const CombineEncodeArgs& args, bool packed_in, bool packed_out,
                          cudaStream_t stream) {
    constexpr int P = kResidualBits;
    if (packed_in) {
        if (packed_out)
            submit_combine<Unit, Inject, P, P>(args, stream);
        else
            submit_combine<Unit, Inject, P, 16>(args, stream);
    } else if (packed_out)
        submit_combine<Unit, Inject, 16, P>(args, stream);
    else
        submit_combine<Unit, Inject, 16, 16>(args, stream);
}

__global__ __launch_bounds__(kSlotThreads) void unpack_slots(std::uint8_t* residual) {
    using Codec       = SlotCodec<kResidualBits>;
    auto* slot        = residual + std::int64_t(blockIdx.x) * kSlotBytes;
    const auto policy = common::l2_streaming_policy();
    const auto raw    = Codec::load(slot, threadIdx.x, policy);
    float v[4][16];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        Codec::decode(raw, s, v[s]);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[s][i] = __bfloat162float(__float2bfloat16_rn(v[s][i]));
    }
    __syncthreads();
    SlotCodec<16>::store(slot, threadIdx.x, v, policy);
}
} // namespace

bool admits(LinearPolicy down, LinearPolicy up, int columns) {
    return allows_a8(down) && allows_a8(up) && columns >= kMinTokens;
}

std::size_t capacity(int columns) {
    return layout(std::min(columns, kSlabTokens)).bytes + 256;
}

void unpack(void* residual, int columns, cudaStream_t stream) {
    unpack_slots<<<columns, kSlotThreads, 0, stream>>>(static_cast<std::uint8_t*>(residual));
    CUDA_CHECK(cudaGetLastError());
}

HcChainResult launch(Weights w, hc::Operands o, Tensor& x, Tensor* next, MemorySpan storage,
                     const HcResidualChain& chain, cudaStream_t stream) {
    const int m       = o.columns;
    const auto l      = layout(std::min(m, kSlabTokens));
    auto* base        = reinterpret_cast<std::uint8_t*>(
        (reinterpret_cast<std::uintptr_t>(storage.data) + 255) / 256 * 256);
    if (base + l.bytes > static_cast<std::uint8_t*>(storage.data) + storage.bytes)
        throw std::invalid_argument("hc_combine_norm_mix: prefill workspace too small");
    auto* codes    = base + l.codes;
    auto* scales   = reinterpret_cast<float*>(base + l.scales);
    auto* u_codes  = base + l.u_codes;
    auto* u_scales = reinterpret_cast<float*>(base + l.u_scales);
    auto* partials = reinterpret_cast<float*>(base + l.partials);

    const auto* planes = chain.planes;
    if (planes && (planes->k != Hc2048::kWidth || planes->rows != m ||
                   planes->rows_padded != nvfp4_activation_rows(m) || !planes->codes || !planes->scales))
        planes = nullptr;

    const auto& down = w.down.weight;
    const auto& up   = w.up.weight;
    RankDownMaps maps{};
    maps.w = fp8_tma_map(static_cast<const std::uint8_t*>(down.qdata), kDownRank, Hc2048::kTotal,
                         kDownRank, kDownStep);
    const CUtensorMap up_map =
        fp8_tma_map(static_cast<const std::uint8_t*>(up.qdata), Hc2048::kTotal, kDownRank, kUpSubtile, 128);
    const bool keep = chain.keep_packed;
    for (int offset = 0; offset < m; offset += kSlabTokens) {
        const int count = std::min(kSlabTokens, m - offset);
        const auto first = std::int64_t(offset);
        CombineEncodeArgs c{};
        c.residual  = static_cast<const std::uint8_t*>(o.input) + first * kSlotBytes;
        c.updated   = static_cast<std::uint8_t*>(o.residual) + first * kSlotBytes;
        c.block     = static_cast<const Bf*>(o.block) + first * Hc2048::kWidth;
        c.previous  = o.injection ? o.injection + first * 4 : nullptr;
        c.gain      = static_cast<const Bf*>(o.weight);
        c.injection = next ? static_cast<const Bf*>(w.injection->qdata) : nullptr;
        c.next      = next ? static_cast<float*>(next->data) + first * 4 : nullptr;
        c.codes     = codes;
        c.scales    = scales;
        c.epsilon   = o.epsilon;
        c.tokens    = count;
        if (o.injection) {
            if (next)
                submit_combine_forms<false, true>(c, chain.packed_input, keep, stream);
            else
                submit_combine_forms<false, false>(c, chain.packed_input, keep, stream);
        } else if (next)
            submit_combine_forms<true, true>(c, chain.packed_input, keep, stream);
        else
            submit_combine_forms<true, false>(c, chain.packed_input, keep, stream);

        maps.z = fp8_tma_map(codes, count, Hc2048::kTotal, kDownTokens, kDownStep);
        RankDownArgs d{scales, partials, static_cast<const Bf*>(down.scales), u_codes, u_scales, count};
        {
            constexpr auto kernel = rank_down;
            const int bytes       = common::prepare_shared<kDownSharedBytes, kernel, true>();
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(4 * common::div_up(count, kDownTokens)), dim3(288), std::size_t(bytes), stream}, kernel, maps, d));
        }
        UpGateArgs u{};
        u.u_codes    = u_codes;
        u.u_scales   = u_scales;
        u.z_codes    = codes;
        u.z_scales   = scales;
        u.weight     = static_cast<const std::uint8_t*>(up.qdata);
        u.row_scales = static_cast<const Bf*>(up.scales);
        u.x          = planes && chain.planes_only ? nullptr : static_cast<Bf*>(x.data) + first * Hc2048::kWidth;
        u.tokens     = count;
        if (planes) {
            u.plane_codes  = planes->codes;
            u.plane_scales = planes->scales;
            u.row0         = offset;
            u.rows         = planes->rows;
            u.rows_padded  = planes->rows_padded;
            u.plane_scale  = planes->global_scale;
        }
        {
            const bool with_planes = planes != nullptr;
            const int block        = up_token_block(count, with_planes);
            const dim3 grid(Hc2048::kWidth / kUpFeatures, common::div_up(up_covered_tokens(count, with_planes), block));
            const auto submit = [&]<bool X, bool P>() {
                constexpr auto kernel = up_gate_mix<X, P>;
                const int bytes       = common::prepare_shared<kUpSharedBytes, kernel, true>();
                CUDA_CHECK(pdl::launch_dependent({grid, dim3(32 * (block / 16)), std::size_t(bytes), stream}, kernel,
                                                 up_map, u, block));
            };
            if (!with_planes)
                submit.template operator()<true, false>();
            else if (u.x)
                submit.template operator()<true, true>();
            else
                submit.template operator()<false, true>();
        }
        (void)first;
    }
    return {keep, planes != nullptr};
}

} // namespace ninfer::ops::detail::hc::mix::fp8::prefill
