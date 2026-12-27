// Modified in 2026 by Qwen4 GB10 contributors.
#include "ops/moe/kernels/cuda/routing/launch.h"
#include "core/pdl.cuh"
#include "core/platform.h"
#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
#    include "ops/linear/kernels/bf16/bf16_template_launch.cuh"
#endif
#include "ops/common/numeric/convert.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/routing/router_mma.cuh"
#include "ops/linear/common/full_rows_gemm.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::routing {
namespace {
using namespace common;

__device__ __forceinline__ float dot_eight(const __nv_bfloat16* a, const __nv_bfloat16* b) {
    const uint4 av = load_vec<uint4>(a), bv = load_vec<uint4>(b);
    const float2 a0 = bf16x2_bits_to_float2(av.x), a1 = bf16x2_bits_to_float2(av.y);
    const float2 a2 = bf16x2_bits_to_float2(av.z), a3 = bf16x2_bits_to_float2(av.w);
    const float2 b0 = bf16x2_bits_to_float2(bv.x), b1 = bf16x2_bits_to_float2(bv.y);
    const float2 b2 = bf16x2_bits_to_float2(bv.z), b3 = bf16x2_bits_to_float2(bv.w);
    float sum = fmaf(a0.x, b0.x, 0.0F);
    sum       = fmaf(a0.y, b0.y, sum);
    sum       = fmaf(a1.x, b1.x, sum);
    sum       = fmaf(a1.y, b1.y, sum);
    sum       = fmaf(a2.x, b2.x, sum);
    sum       = fmaf(a2.y, b2.y, sum);
    sum       = fmaf(a3.x, b3.x, sum);
    return fmaf(a3.y, b3.y, sum);
}

__global__ void shared_gate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float* beta,
                            int hidden, int tokens, TokenValidity validity) {
    const int token = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane  = threadIdx.x % 32;
    if (token >= tokens) { return; }
    if (!validity.contains(token)) {
        if (!lane) beta[token] = 0;
        return;
    }
    float sum = 0;
    for (int k = lane * 8; k < hidden; k += 32 * 8) {
        sum += dot_eight(x + std::int64_t(token) * hidden + k, weight + k);
    }
    sum = warp_reduce_sum(sum);
    if (!lane) { beta[token] = 1.0F / (1.0F + __expf(-sum)); }
}

template <class Shape>
__global__ void router_vector(const __nv_bfloat16* x, const __nv_bfloat16* weights, float* scores,
                              MoeExecutionHints hints) {
    __shared__ float partial[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const auto* row = weights + std::int64_t(blockIdx.x) * Shape::hidden;
    float sum       = 0;
#pragma unroll
    for (int k = threadIdx.x * 8; k < Shape::hidden; k += 256 * 8) {
        sum += dot_eight(row + k, x + k);
    }
    sum = warp_reduce_sum(sum);
    if (!lane) { partial[warp] = sum; }
    __syncthreads();
    if (!warp) {
        const float value = warp_reduce_sum<8>(lane < 8 ? partial[lane] : 0);
        if (!lane) { scores[blockIdx.x] = value; }
    }
    common::prefetch_l2(hints.read_ahead, hints.read_ahead_bytes,
                        (std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 128);
}

template <class Shape, int Tokens>
__global__ void router_token_tile(const __nv_bfloat16* x, const __nv_bfloat16* weights,
                                  float* scores, bool programmatic) {
    constexpr int Partitions = 4, Warps = 4;
    __shared__ float partial[Warps][Tokens];
    if (!threadIdx.x && programmatic) { pdl::trigger_dependents(); }
    const int row = blockIdx.x / Partitions, partition = blockIdx.x % Partitions;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k       = partition * (Shape::hidden / Partitions) + threadIdx.x * 4;
    const auto weight = load_vec<uint2>(weights + std::int64_t(row) * Shape::hidden + k);
    const auto w0 = bf16x2_bits_to_float2(weight.x), w1 = bf16x2_bits_to_float2(weight.y);
    float accumulator[Tokens];
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const auto input = load_vec<uint2>(x + std::int64_t(token) * Shape::hidden + k);
        const auto x0 = bf16x2_bits_to_float2(input.x), x1 = bf16x2_bits_to_float2(input.y);
        float sum          = fmaf(w0.x, x0.x, 0.0F);
        sum                = fmaf(w0.y, x0.y, sum);
        sum                = fmaf(w1.x, x1.x, sum);
        accumulator[token] = fmaf(w1.y, x1.y, sum);
    }
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const float sum = warp_reduce_sum(accumulator[token]);
        if (!lane) { partial[warp][token] = sum; }
    }
    __syncthreads();
    if (!warp) {
        for (int token = lane; token < Tokens; token += 32) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { sum += partial[w][token]; }
            scores[(std::int64_t(token) * Shape::control_rows + row) * Partitions + partition] =
                sum;
        }
    }
}

template <class Shape, bool Partial, bool FixedIndices = false>
__global__ void select_routes(const float* scores, int* ids, float* alpha, float* beta,
                              bool programmatic, TokenValidity validity) {
    __shared__ float reduced[Shape::control_rows], selected[Shape::top_k];
    const int token = blockIdx.x, tid = threadIdx.x;
    if (!tid && programmatic) { pdl::trigger_dependents(); }
    if (!validity.contains(token)) {
        if (tid < 32)
            select_experts<Shape>(nullptr, ids + token * Shape::top_k, alpha + token * Shape::top_k,
                                  beta + token, selected, false);
        return;
    }
    if constexpr (Partial) {
        if (programmatic) { pdl::wait_for_dependencies(); }
        for (int row = tid; row < Shape::control_rows; row += blockDim.x) {
            float sum = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                sum += scores[(std::int64_t(token) * Shape::control_rows + row) * 4 + p];
            }
            reduced[row] = sum;
        }
        __syncthreads();
    }
    if (tid < 32) {
        select_experts<Shape, FixedIndices>(
            Partial ? reduced : scores + std::int64_t(token) * Shape::score_rows,
            ids + token * Shape::top_k, alpha + token * Shape::top_k, beta + token, selected, true);
    }
}

template <class Shape>
__global__ void select_count_routes(const float* scores, int* ids, float* alpha, float* beta,
                                    int* local, int* tile_counts, int tokens,
                                    TokenValidity validity) {
    constexpr int TileTokens = 8;
    __shared__ int counts[Shape::experts];
    __shared__ float selected[TileTokens][Shape::top_k];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int e = tid; e < Shape::experts; e += blockDim.x) { counts[e] = 0; }
    __syncthreads();
    const int token = blockIdx.x * TileTokens + warp;
    if (token < tokens) {
        select_experts<Shape>(scores + std::int64_t(token) * Shape::score_rows,
                              ids + token * Shape::top_k, alpha + token * Shape::top_k,
                              beta + token, selected[warp], validity.contains(token));
        __syncwarp();
        if (!lane) {
#pragma unroll
            for (int j = 0; j < Shape::top_k; ++j) {
                const int a = token * Shape::top_k + j;
                local[a]    = ids[a] >= 0 ? atomicAdd(counts + ids[a], 1) : -1;
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < Shape::experts; e += blockDim.x) {
        tile_counts[std::int64_t(blockIdx.x) * Shape::experts + e] = counts[e];
    }
}

#if NINFER_TARGET_SPARK
// RouterInputQuantize from the full-rows activation stages: one 16-byte chunk (8 values) per
// thread, the two halves of a G16 group in adjacent lanes. Same arithmetic as
// quantize_nvfp4_k16 and the experts' quantize_input, so the codes are bit identical. Codes
// and scales of eight stages (K = 256) are staged in shared memory and written as whole
// 128-byte code rows; the row-wise FP8 pass re-reads the CTA's tokens from L2 at the end.
struct QuantizeSide {
    struct State {
        float maximum = 0.F; // running |x| maximum of this thread's token
    };
    RouterInputQuantize q;
    const __nv_bfloat16* x;
    // The down's first routed_sum slab (prefill::kPassTokens x prefill::kDownGroupRows).
    static constexpr int kHidden = 2048, kSlabTokens = 8192, kSlabRows = 512;
    static constexpr int kFlushK = 256; // K per staged flush: 128 code bytes, 16 scales per token
    // Scratch: staged codes [kTokens][kFlushK / 8] words, scales [kTokens][kFlushK / 16] bytes,
    // then the row maxima [kTokens] of finish.
    static constexpr int kCodeBytes   = full_rows::kTokens * kFlushK / 2;
    static constexpr int kScaleBytes  = full_rows::kTokens * kFlushK / 16;
    static constexpr int kSharedBytes = kCodeBytes + kScaleBytes + full_rows::kTokens * 4;
    __device__ __forceinline__ bool rereads_input() const { return q.fp8_codes != nullptr; }

    template <class G>
    __device__ __forceinline__ void stage(State& state, const unsigned char* tile,
                                          unsigned char* scratch, int token0, int k0,
                                          int tokens) const {
        static_assert(full_rows::kTokens * G::kChunks == full_rows::kThreads && G::kDepth == 32);
        const int tid = threadIdx.x, row = tid / G::kChunks, chunk = tid % G::kChunks;
        const uint4 bits = *reinterpret_cast<const uint4*>(
            tile + full_rows::swizzle<G::kChunks>(row, chunk) * 16);
        const std::uint32_t words[4]{bits.x, bits.y, bits.z, bits.w};
        float2 values[4];
        float maximum = 0.F;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            values[pair] = bf16x2_bits_to_float2(words[pair]);
            maximum      = fmaxf(maximum, fabsf(values[pair].x));
            maximum      = fmaxf(maximum, fabsf(values[pair].y));
        }
        maximum       = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
        state.maximum = fmaxf(state.maximum, maximum);
        auto* staged_codes  = reinterpret_cast<std::uint32_t(*)[kFlushK / 8]>(scratch);
        auto* staged_scales = reinterpret_cast<std::uint8_t(*)[kFlushK / 16]>(scratch + kCodeBytes);
        const std::uint8_t scale = nvfp4_activation_scale(maximum, q.divisor);
        std::uint32_t codes      = 0;
        if (scale) {
            const float decoded = decode_e4m3(scale);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair)
                values[pair] = nvfp4_activation_values(values[pair], q.divisor, decoded);
            asm volatile("{\n"
                         ".reg .b8 b0;\n"
                         ".reg .b8 b1;\n"
                         ".reg .b8 b2;\n"
                         ".reg .b8 b3;\n"
                         "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                         "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                         "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
                         "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
                         "mov.b32 %0, {b0,b1,b2,b3};\n"
                         "}\n"
                         : "=r"(codes)
                         : "f"(values[0].x), "f"(values[0].y), "f"(values[1].x), "f"(values[1].y),
                           "f"(values[2].x), "f"(values[2].y), "f"(values[3].x), "f"(values[3].y));
        }
        const int local = (k0 % kFlushK + chunk * 8) / 8; // 4-byte code word within the flush
        staged_codes[row][local] = codes;
        if (!(chunk & 1)) staged_scales[row][local / 2] = scale;
        if ((k0 + G::kDepth) % kFlushK) return;
        __syncthreads();
        // 64 tokens x 128 code bytes: eight lanes per token row; then 16 scale bytes per token.
        const int base = (k0 / kFlushK) * kFlushK;
#pragma unroll
        for (int i = tid; i < full_rows::kTokens * 8; i += full_rows::kThreads) {
            const int r = i / 8, v = i % 8, token = token0 + r;
            if (token < tokens)
                *reinterpret_cast<uint4*>(q.codes + std::int64_t(token) * (kHidden / 2) + base / 2 +
                                          v * 16) = *reinterpret_cast<const uint4*>(&staged_codes[r][v * 4]);
        }
        if (tid < full_rows::kTokens && token0 + tid < tokens)
            *reinterpret_cast<uint4*>(q.scales + std::int64_t(token0 + tid) * (kHidden / 16) +
                                      base / 16) = *reinterpret_cast<const uint4*>(staged_scales[tid]);
    }

    __device__ __forceinline__ void finish(State& state, unsigned char* scratch, int token0,
                                           int tokens) const {
        constexpr int chunks = 4;
        auto* maxima = reinterpret_cast<float*>(scratch + kCodeBytes + kScaleBytes);
        const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
        float maximum = fmaxf(state.maximum, __shfl_xor_sync(0xffffffffu, state.maximum, 2));
        if (tid % chunks == 0) maxima[tid / chunks] = maximum;
        if (q.routed_slab) {
            for (int i = tid; i < full_rows::kTokens * (kSlabRows * 2 / 16); i += full_rows::kThreads) {
                const int token = token0 + i / (kSlabRows * 2 / 16);
                if (token < tokens && token < kSlabTokens)
                    reinterpret_cast<uint4*>(static_cast<__half*>(q.routed_slab) +
                                             std::int64_t(token) * kHidden)[i % (kSlabRows * 2 / 16)] =
                        make_uint4(0, 0, 0, 0);
            }
        }
        if (!q.fp8_codes) return;
        __syncthreads();
        // Row-wise FP8 needs the whole-row maximum: re-read this CTA's tokens, which the main
        // loop kept in L2 (evict_last). This last read demotes them to evict_first, and the FP8
        // codes, read much later, stream past L2.
        constexpr int per_warp = full_rows::kTokens / (full_rows::kThreads / 32);
        std::uint64_t last_read;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(last_read));
        constexpr int vectors = kHidden / 8 / 32; // 16-byte loads per lane and token
#pragma unroll 1
        for (int j = 0; j < per_warp; j += 2) {
            uint4 bits[2][vectors];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int token = token0 + warp * per_warp + j + h;
                const __nv_bfloat16* src = x + std::int64_t(min(token, tokens - 1)) * kHidden;
#pragma unroll
                for (int i = 0; i < vectors; ++i)
                    asm volatile(
                        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                        : "=r"(bits[h][i].x), "=r"(bits[h][i].y), "=r"(bits[h][i].z),
                          "=r"(bits[h][i].w)
                        : "l"(src + (lane + 32 * i) * 8), "l"(last_read));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = warp * per_warp + j + h, token = token0 + row;
                if (token >= tokens) break;
                const float m     = maxima[row];
                const float scale = m > 0.0F ? m / 448.0F : 0.0F;
                const float inv   = scale > 0.0F ? 1.0F / scale : 0.0F;
                if (lane == 0) q.fp8_scales[token] = scale;
#pragma unroll
                for (int i = 0; i < vectors; ++i) {
                    const std::uint32_t w[4]{bits[h][i].x, bits[h][i].y, bits[h][i].z, bits[h][i].w};
                    alignas(8) std::uint16_t packed[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 v = bf16x2_bits_to_float2(w[p]);
                        packed[p] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv),
                                                             __NV_SATFINITE, __NV_E4M3);
                    }
                    __stcs(reinterpret_cast<uint2*>(q.fp8_codes + std::int64_t(token) * kHidden +
                                                    (lane + 32 * i) * 8),
                           *reinterpret_cast<const uint2*>(packed));
                }
            }
        }
    }
};
#endif

// Where the router writes the selected routes when it also selects them (select_routes'
// outputs; fixed_indices is RouterPlan::network_topk).
struct RouteTargets {
    int* ids;
    float* alpha;
    float* beta;
    TokenValidity validity;
    bool fixed_indices;
};

#if NINFER_TARGET_SPARK
// Full-rows router epilogue: the CTA's 64 x 257 scores stay in shared memory and each warp
// selects the routes of eight tokens with select_routes' arithmetic, so the scores never make
// a DRAM round trip.
template <class S, bool FixedIndices>
struct SelectFromTile {
    static constexpr bool kStaged   = true;
    static constexpr int kStride    = S::score_rows + 8; // conflict-free 4-lanes-per-token reads
    static constexpr int kTileBytes = full_rows::kTokens * kStride * int(sizeof(float));
    static constexpr int kParts     = full_rows::kThreads / full_rows::kTokens; // lanes per token
    static_assert(kParts == 4 && S::experts % kParts == 0 && S::top_k == 8);
    RouteTargets out;

    __device__ __forceinline__ void stage2(unsigned char* tile, int local, int row, float v0,
                                           float v1) const {
        float* dst = reinterpret_cast<float*>(tile) + local * kStride + row;
        if (row + 1 < S::control_rows)
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        else if (row < S::control_rows)
            dst[0] = v0;
    }

    // Four adjacent lanes per token: each ranks every fourth expert in registers, then two
    // merge rounds leave the token's top-k in all four lanes. The ranking (score, then lower
    // id) and the softmax arithmetic are select_experts', so the routes are bit identical.
    __device__ __forceinline__ void finish(unsigned char* tile, int token0, int tokens) const {
        constexpr int K = S::top_k, E = S::experts;
        const int tid = threadIdx.x, local = tid / kParts, part = tid % kParts;
        const int token = token0 + local;
        const float* scores = reinterpret_cast<const float*>(tile) + local * kStride;
        RankedExpert run[K];
#pragma unroll
        for (int r = 0; r < K; ++r) run[r] = {-INFINITY, INT_MAX};
#pragma unroll 4
        for (int j = 0; j < E / kParts; ++j) {
            const int id = j * kParts + part;
            RankedExpert value{scores[id], id};
#pragma unroll
            for (int r = 0; r < K; ++r) {
                if (better(value, run[r])) {
                    const auto previous = run[r];
                    run[r]              = value;
                    value               = previous;
                }
            }
        }
#pragma unroll
        for (int partner = 1; partner < kParts; partner <<= 1) {
            RankedExpert merged[K];
#pragma unroll
            for (int r = 0; r < K; ++r) {
                const auto mirror = run[K - 1 - r];
                RankedExpert other{__shfl_xor_sync(0xffffffffu, mirror.score, partner),
                                   __shfl_xor_sync(0xffffffffu, mirror.id, partner)};
                merged[r] = better(run[r], other) ? run[r] : other;
            }
#pragma unroll
            for (int stride = K / 2; stride; stride >>= 1) {
#pragma unroll
                for (int r = 0; r < K; ++r) {
                    if ((r & stride) == 0 && !better(merged[r], merged[r | stride])) {
                        const auto temporary = merged[r];
                        merged[r]            = merged[r | stride];
                        merged[r | stride]   = temporary;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < K; ++r) run[r] = merged[r];
        }
        if (token >= tokens || part) return;
        int* ids     = out.ids + std::int64_t(token) * K;
        float* alpha = out.alpha + std::int64_t(token) * K;
        if (!out.validity.contains(token)) {
            *reinterpret_cast<int4*>(ids)       = make_int4(-1, -1, -1, -1);
            *reinterpret_cast<int4*>(ids + 4)   = make_int4(-1, -1, -1, -1);
            *reinterpret_cast<float4*>(alpha)     = make_float4(0, 0, 0, 0);
            *reinterpret_cast<float4*>(alpha + 4) = make_float4(0, 0, 0, 0);
            out.beta[token] = 0;
            return;
        }
        float numerator[K];
#pragma unroll
        for (int r = 0; r < K; ++r) numerator[r] = expf(run[r].score - run[0].score);
        // warp_reduce_sum's shfl_down order at lane 0 (lanes >= K contribute zeros).
        const float denominator = ((numerator[0] + numerator[4]) + (numerator[2] + numerator[6])) +
                                  ((numerator[1] + numerator[5]) + (numerator[3] + numerator[7]));
        *reinterpret_cast<int4*>(ids)     = make_int4(run[0].id, run[1].id, run[2].id, run[3].id);
        *reinterpret_cast<int4*>(ids + 4) = make_int4(run[4].id, run[5].id, run[6].id, run[7].id);
        *reinterpret_cast<float4*>(alpha) =
            make_float4(numerator[0] / denominator, numerator[1] / denominator,
                        numerator[2] / denominator, numerator[3] / denominator);
        *reinterpret_cast<float4*>(alpha + 4) =
            make_float4(numerator[4] / denominator, numerator[5] / denominator,
                        numerator[6] / denominator, numerator[7] / denominator);
        out.beta[token] = common::sigmoid(scores[E]);
    }
};
#endif

struct RouterLaunch {
    bool quantized = false; // applied RouterInputQuantize
    bool selected  = false; // wrote RouteTargets
};

#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
RouterLaunch launch_router_h2048(const Tensor& x, const Weight& control, float* scores,
                                 cudaStream_t stream, const RouterInputQuantize* quantize,
                                 const RouteTargets* targets) {
    using S      = SwiGLUH2048I512E256K8;
    const auto p = bf16_a16_operands(x, control);
    const LinearFloatTileOutput<S::score_rows> out{scores, 0, 0};
    if (p.tokens <= 192) {
        using Tile = Bf16ScheduleInstance<Bf16RowTailSchedule<Bf16A16SlicedKMmaSchedule<16, 8, 8>>,
                                          S::hidden>;
        launch_bf16_a16_sliced_k_mma<Tile>(p, out, LinearIdentityEpilogue{}, stream);
        return {};
    }
    const auto tma =
        [&]<int Rows, int Tokens, int Depth, int WarpRows, int WarpTokens, int Stages>() {
            using Tile =
                Bf16ScheduleInstance<Bf16RowTailSchedule<Bf16A16TmaMmaSchedule<
                                         Rows, Tokens, Depth, WarpRows, WarpTokens, Stages>>,
                                     S::hidden>;
            launch_bf16_a16_tma_mma<Tile>(p, out, LinearIdentityEpilogue{}, stream);
        };
#if NINFER_TARGET_SPARK
    // Large prefill: one CTA per 64 tokens over all control rows.
    if (p.tokens >= 1024 && p.k == S::hidden && p.rows <= 272) {
        using G = full_rows::Geometry<272, 4>;
        const full_rows::ContiguousRows<S::hidden> rows{p.weight, p.rows};
        const auto run = [&](auto epilogue) {
            if (quantize)
                full_rows::launch<G, S::hidden>(p.x, rows, epilogue, p.tokens, stream,
                                                QuantizeSide{*quantize, p.x});
            else
                full_rows::launch<G, S::hidden>(p.x, rows, epilogue, p.tokens, stream);
        };
        const bool select = targets && p.rows == S::control_rows;
        if (select && targets->fixed_indices)
            run(SelectFromTile<S, true>{*targets});
        else if (select)
            run(SelectFromTile<S, false>{*targets});
        else
            run(full_rows::FloatScores<S::score_rows>{scores, p.rows});
        CUDA_CHECK(cudaGetLastError());
        return {quantize != nullptr, select};
    }
    if (p.tokens <= 512)
        tma.template operator()<32, 32, 64, 16, 16, 3>();
    else
        tma.template operator()<64, 64, 64, 32, 16, 3>();
    return {};
#else
    (void)targets;
    if (p.tokens <= 1024)
        tma.template operator()<64, 32, 128, 32, 16, 3>();
    else if (p.tokens <= 2048)
        tma.template operator()<64, 64, 64, 16, 16, 5>();
    else if (p.tokens <= 3072)
        tma.template operator()<64, 96, 64, 16, 24, 3>();
    else
        tma.template operator()<48, 160, 64, 16, 40, 3>();
    return {};
#endif
}
#endif

template <int Token = 1, class Function>
void token_extent(int tokens, Function&& launch) {
    if (tokens == Token) {
        launch.template operator()<Token>();
        return;
    }
    if constexpr (Token < 64) {
        token_extent<Token + 1>(tokens, launch);
    } else {
        throw std::logic_error("router token tile exceeds its selected extent");
    }
}
} // namespace

template <class S>
bool launch_route_shape(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                        const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                        const MoeExecutionHints& hints, TokenValidity validity,
                        CudaExecutionView execution, const RouterInputQuantize* quantize) {
    bool quantized = false, selected = false;
    const auto* input   = static_cast<const __nv_bfloat16*>(x.data);
    const auto* weights = static_cast<const __nv_bfloat16*>(control.qdata);
    const auto stream   = execution.stream();
    const int tokens    = x.ne[1];
    auto* ids           = static_cast<int*>(routes.ids.data);
    auto* alpha         = static_cast<float*>(routes.coefficients.data);
    auto* beta          = static_cast<float*>(shared.data);
    if (plan.algorithm == RouterAlgorithm::Vector) {
        router_vector<S>
            <<<S::control_rows, 256, 0, stream>>>(input, weights, storage.scores, hints);
    } else if (plan.algorithm == RouterAlgorithm::TokenTile) {
        if constexpr (S::hidden == 2048) {
            token_extent(tokens, [&]<int T>() {
                router_token_tile<S, T><<<S::control_rows * 4, 128, 0, stream>>>(
                    input, weights, storage.scores, plan.programmatic);
            });
        } else {
            throw std::logic_error("router token tile is unsupported for this shape");
        }
#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
    } else if constexpr (S::hidden == 2048) {
        const RouteTargets targets{ids, alpha, beta, validity, plan.network_topk};
        const auto launched = launch_router_h2048(x, control, storage.scores, stream, quantize,
                                                  plan.count_assignments ? nullptr : &targets);
        quantized = launched.quantized;
        selected  = launched.selected;
#endif
    } else {
        if (plan.mma_rows == 64) {
            if constexpr (S::hidden == 2560) {
                router_mma_kernel<S, 64>
                    <<<dim3((S::control_rows + 63) / 64, (tokens + 63) / 64), 128, 0, stream>>>(
                        input, weights, storage.scores, tokens);
            } else {
                throw std::logic_error("router64 is unsupported for this geometry");
            }
        } else if (plan.mma_rows == 16) {
            router_mma_kernel<S>
                <<<dim3((S::control_rows + 15) / 16, (tokens + 63) / 64), 256, 0, stream>>>(
                    input, weights, storage.scores, tokens);
        } else {
            throw std::logic_error("invalid router row tile");
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (selected) return quantized;
    if (plan.count_assignments) {
        select_count_routes<S><<<(tokens + 7) / 8, 256, 0, stream>>>(
            storage.scores, ids, alpha, beta, storage.local_ranks, storage.tile_counts, tokens,
            validity);
        CUDA_CHECK(cudaGetLastError());
    } else if (plan.algorithm == RouterAlgorithm::TokenTile) {
        if (plan.programmatic) {
            CUDA_CHECK(pdl::launch_dependent({dim3(tokens), dim3(128), 0, stream},
                                             select_routes<S, true>, storage.scores, ids, alpha,
                                             beta, true, validity));
        } else {
            select_routes<S, true>
                <<<tokens, 128, 0, stream>>>(storage.scores, ids, alpha, beta, false, validity);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        if (plan.network_topk) {
            select_routes<S, false, true><<<tokens, 32, 0, stream>>>(
                storage.scores, ids, alpha, beta, plan.programmatic, validity);
        } else {
            select_routes<S, false><<<tokens, 32, 0, stream>>>(storage.scores, ids, alpha, beta,
                                                               plan.programmatic, validity);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return quantized;
}

bool launch_route(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                  const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                  const MoeExecutionHints& hints, TokenValidity validity,
                  CudaExecutionView execution, const RouterInputQuantize* quantize) {
    if (control.k == 2560)
        return launch_route_shape<SwiGLUH2560I640E512K10>(x, control, routes, shared, plan, storage,
                                                          hints, validity, execution, nullptr);
    return launch_route_shape<SwiGLUH2048I512E256K8>(x, control, routes, shared, plan, storage,
                                                     hints, validity, execution, quantize);
}

void launch_shared_gate(const Tensor& x, const Weight& control, const Tensor& shared,
                        TokenValidity validity, CudaExecutionView execution) {
    const auto* weights = static_cast<const __nv_bfloat16*>(control.qdata);
    shared_gate<<<(x.ne[1] + 3) / 4, 128, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), weights + (control.n - 1) * control.k,
        static_cast<float*>(shared.data), control.k, x.ne[1], validity);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::moe_cuda::routing
