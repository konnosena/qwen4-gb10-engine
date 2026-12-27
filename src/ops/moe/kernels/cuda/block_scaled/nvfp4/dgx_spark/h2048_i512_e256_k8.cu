// Modified in 2026 by Qwen4 GB10 contributors.
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_i512_e256_k8.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_decode.cuh"
#include <functional>
#include <cstdlib>
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_prefill.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/dgx_spark/h2048_prefill_gate.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_activation.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_vector.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/tma.cuh"
#include "ops/moe/kernels/cuda/block_scaled/clamped/nvfp4/a16.cuh"
#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include <cuda_fp8.h>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
constexpr int kHistogramAssignments = 1024;
constexpr int kPrefillTiles         = 1025;
namespace contraction               = block_scaled::nvfp4::tma;
namespace a16                       = grouped::nvfp4::a16;

// Returns the offset of the calling expert's assignments.
__device__ int publish(grouped::Groups g, int count, int columns, int* selected) {
    __shared__ int scan[E / 32];
    const int expert = threadIdx.x;
    g.counts[expert] = count;
    block_scaled::publish_load_range<E>(g.load_range, count);
    const int end     = block_scaled::inclusive_expert_scan<E>(count, scan);
    g.offsets[expert] = g.cursors[expert] = end - count;
    if (expert == E - 1) g.offsets[E] = end;
    const int jobs    = (count + columns - 1) / columns;
    const int end_job = block_scaled::inclusive_expert_scan<E>(jobs, scan);
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[end_job - jobs + j] = expert;
        g.job_columns[end_job - jobs + j] = j * columns;
    }
    if (expert == E - 1) {
        *g.jobs = end_job;
        if (selected) *selected = g.load_range[1] >= kGroupedA4Load;
    }
    return end - count;
}

struct SmallGrouping {
    int* selected;
    float* routed_sum;
    int tokens;
    bool clear_sum;

    __device__ void wait() const {}

    __device__ void publish_groups(grouped::Groups g, int count, int columns) const {
        publish(g, count, columns, selected);
        if (clear_sum) {
            auto* sums = reinterpret_cast<float4*>(routed_sum);
            for (int i = threadIdx.x; i < tokens * (H / 4); i += E) sums[i] = {};
        }
    }

    __device__ bool pack(grouped::Groups) const { return true; }
};

__device__ __forceinline__ float dot_fp8_eight(uint4 x, uint2 codes, float sum) {
    const unsigned xs[]{x.x, x.y, x.z, x.w};
    const unsigned ws[]{common::fp8_e4m3x2_to_bf16x2_bits(codes.x & 65535),
                        common::fp8_e4m3x2_to_bf16x2_bits(codes.x >> 16),
                        common::fp8_e4m3x2_to_bf16x2_bits(codes.y & 65535),
                        common::fp8_e4m3x2_to_bf16x2_bits(codes.y >> 16)};
    float odd = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        asm("{ .reg .b16 x0, x1, w0, w1;\n"
            "  mov.b32 {x0,x1}, %2;\n"
            "  mov.b32 {w0,w1}, %3;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(sum), "+f"(odd)
            : "r"(xs[j]), "r"(ws[j]));
    }
    return sum + odd;
}

// Arrivals of verify_control's router warps. Decode and verify run on one compute stream, so one
// counter per device suffices; the route CTA resets it.
__device__ unsigned verify_control_arrivals;

constexpr int kVerifyWarps    = 8;
constexpr int kVerifyTasks    = Shape::control_rows + I; // control rows, then shared row pairs
constexpr int kVerifyWorkCtas = (kVerifyTasks + kVerifyWarps - 1) / kVerifyWarps;
static_assert(kVerifyWarps * 32 == E);

// Verify widths, one launch per MoE layer before the experts. Each work warp loads its 4 KiB of
// weights at once:
//  - router warps, one control row each: the row's score for every token, summed in the order of
//    router_token_tile (four partitions of four warps, each warp's four-term chains reduced
//    across the warp, partitions added in order);
//  - shared warps, one FP8 gate/up row pair each: the shared expert's SwiGLU product for every
//    token, as decode_control_shared computes it for one token.
// CTA 0 waits for the router rows, then runs select_routes' ranking and softmax for every token
// and group_small's grouping while the shared rows still stream, so routes and groups are those
// of the separate kernels.
template <int Tokens>
__global__ __launch_bounds__(kVerifyWarps * 32, 3) void verify_control(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    Fp8A16Operands shared, __nv_bfloat16* __restrict__ product, float* scores, int* ids,
    float* alpha, float* beta, TokenValidity validity, ExpertSubsetKind subset, const int* mask,
    grouped::Groups g, SmallGrouping policy, int columns) {
    constexpr int Rows = Shape::control_rows, Partitions = 4, Slices = H / 128;
    constexpr bool RouterFirst = Tokens <= 4;
    static_assert(Tokens <= 8 && Slices == Partitions * 4);
    // The warp index read through a shuffle is warp uniform to the compiler (no collective
    // reconvergence around the shuffles of the roles below).
    const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffff, tid >> 5, 0);
    if (blockIdx.x) {
        const int work = gridDim.x - 1;
        const int task = int(blockIdx.x) - 1 + work * warp;
        if (task < Rows) {
            // Slice s = partition * 4 + warp of router_token_tile covers k = s * 128 + lane * 4.
            // Each round reduces 32 (slice, token) chains across the warp at once: halving
            // exchanges pair lanes 16, 8, 4, 2, 1 apart like warp_reduce_sum, so each sum is
            // bit identical, and lane l ends with chain l of the round.
            constexpr int Padded = Tokens <= 2 ? 2 : Tokens <= 4 ? 4 : 8;
            constexpr int Round  = 32 / Padded; // slices per round
            __shared__ float chains[kVerifyWarps][Slices * Padded];
            const auto* weights = control + std::int64_t(task) * H + lane * 4;
            uint2 w[Slices];
#pragma unroll
            for (int s = 0; s < Slices; ++s) w[s] = common::load_vec<uint2>(weights + s * 128);
            // Up to four tokens the other warps of the CTA load after the router rows (which the
            // ranking waits for) are scored; with more tokens the shared rows' arithmetic needs
            // the overlap, and they only load after the router rows' loads are issued.
            if constexpr (!RouterFirst)
                asm volatile("bar.arrive 1, %0;" ::"n"(kVerifyWarps * 32) : "memory");
#pragma unroll
            for (int r = 0; r < Slices / Round; ++r) {
                float v[32];
#pragma unroll
                for (int i = 0; i < Round; ++i) {
                    const int s = r * Round + i;
                    const auto w0 = common::bf16x2_bits_to_float2(w[s].x);
                    const auto w1 = common::bf16x2_bits_to_float2(w[s].y);
#pragma unroll
                    for (int t = 0; t < Padded; ++t) {
                        float sum = 0;
                        if (t < Tokens) {
                            const auto input = common::load_vec<uint2>(
                                x + std::int64_t(t) * H + s * 128 + lane * 4);
                            const auto x0 = common::bf16x2_bits_to_float2(input.x);
                            const auto x1 = common::bf16x2_bits_to_float2(input.y);
                            sum           = fmaf(w0.x, x0.x, 0.0F);
                            sum           = fmaf(w0.y, x0.y, sum);
                            sum           = fmaf(w1.x, x1.x, sum);
                            sum           = fmaf(w1.y, x1.y, sum);
                        }
                        v[i * Padded + t] = sum;
                    }
                }
#pragma unroll
                for (int b = 16, half = 16; b; b >>= 1, half >>= 1) {
                    const bool upper = lane & b;
#pragma unroll
                    for (int j = 0; j < half; ++j) {
                        const float send = upper ? v[j] : v[j + half];
                        const float keep = upper ? v[j + half] : v[j];
                        v[j]             = keep + __shfl_xor_sync(0xffffffff, send, b);
                    }
                }
                chains[warp][r * 32 + lane] = v[0];
            }
            __syncwarp();
            if (lane < Tokens) {
                float score = 0;
#pragma unroll
                for (int p = 0; p < Partitions; ++p) {
                    float part = 0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) part += chains[warp][(p * 4 + q) * Padded + lane];
                    score += part;
                }
                scores[lane * Rows + task] = score;
                __threadfence();
            }
            __syncwarp();
            if (!lane) {
                __threadfence();
                atomicAdd(&verify_control_arrivals, 1);
            }
            if constexpr (RouterFirst)
                asm volatile("bar.arrive 1, %0;" ::"n"(kVerifyWarps * 32) : "memory");
            return;
        }
        asm volatile("bar.sync 1, %0;" ::"n"(kVerifyWarps * 32) : "memory");
        if (task < Rows + I) {
            constexpr int Steps    = H / 8 / 32;
            const int row          = task - Rows;
            const auto* gate_codes = shared.codes + std::int64_t(row) * H + lane * 8;
            const auto* up_codes   = gate_codes + std::int64_t(I) * H;
            uint2 gc[Steps], uc[Steps];
#pragma unroll
            for (int i = 0; i < Steps; ++i) {
                gc[i] = common::load_vec<uint2>(gate_codes + i * 256);
                uc[i] = common::load_vec<uint2>(up_codes + i * 256);
            }
            const float gate_scale = __bfloat162float(shared.scales[row]);
            const float up_scale   = __bfloat162float(shared.scales[row + I]);
#pragma unroll 1
            for (int t = 0; t < Tokens; ++t) {
                float gate = 0, up = 0;
#pragma unroll
                for (int i = 0; i < Steps; ++i) {
                    const auto values =
                        common::load_vec<uint4>(x + std::int64_t(t) * H + (lane + 32 * i) * 8);
                    gate = dot_fp8_eight(values, gc[i], gate);
                    up   = dot_fp8_eight(values, uc[i], up);
                }
                gate = common::warp_reduce_sum(gate);
                up   = common::warp_reduce_sum(up);
                if (!lane)
                    product[t * I + row] =
                        __float2bfloat16_rn(common::silu(gate * gate_scale) * (up * up_scale));
            }
        }
        return;
    }
    __shared__ float reduced[Tokens][Rows];
    __shared__ float selected[8][K];
    __shared__ int counts[E], ranks[K * Tokens], routes[K * Tokens], offsets[E];
    if (!tid) {
        for (;;) {
            unsigned arrived;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(arrived)
                         : "l"(&verify_control_arrivals)
                         : "memory");
            if (arrived >= unsigned(Rows)) break;
        }
    }
    counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < Tokens * Rows; i += E) reduced[i / Rows][i % Rows] = __ldcg(scores + i);
    __syncthreads();
    // select_routes<Shape, true> (an exact sort ranks the same), keeping the ids here.
    if (const int token = warp; token < Tokens) {
        const bool live = validity.contains(token);
        routing::select_experts<Shape, true>(live ? reduced[token] : nullptr, routes + token * K,
                                             alpha + token * K, beta + token, selected[token],
                                             live);
    }
    __syncthreads();
    // group_small<E, K, kSingleBlock, false> with SmallGrouping.
    for (int a = tid; a < K * Tokens; a += E) {
        const int expert = routes[a];
        ids[a]           = expert;
        ranks[a] = expert_in_subset(subset, mask, expert) ? atomicAdd(counts + expert, 1) : -1;
    }
    __syncthreads();
    offsets[tid] = publish(g, counts[tid], columns, policy.selected);
    if (policy.clear_sum) {
        auto* sums = reinterpret_cast<float4*>(policy.routed_sum);
        for (int i = tid; i < Tokens * (H / 4); i += E) sums[i] = {};
    }
    __syncthreads();
    for (int a = tid; a < K * Tokens; a += E) {
        if (ranks[a] >= 0) {
            const int e    = routes[a];
            const int rank = counts[e] == Tokens ? a / K : ranks[a];
            g.assignments[offsets[e] + rank] = a;
        }
    }
    if (!tid) verify_control_arrivals = 0;
}

template <int Warps>
__global__ __launch_bounds__(Warps * 32, 3) void decode_vector_gate(
    const __nv_bfloat16* x, ExpertMatrixDeviceView bank, const int* ids, ExpertSubsetKind subset,
    const int* mask, __nv_bfloat16* product) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int task = blockIdx.x * Warps + warp; task < K * I; task += gridDim.x * Warps) {
        const int route = task / I, row = task % I;
        const int expert = ids[route];
        if (!expert_in_subset(subset, mask, expert)) continue;
        const auto weight = decode::nvfp4::resolve<true>(bank, expert);
        float gate = 0, up = 0;
        if (weight.codes) {
            float gate_odd = 0, up_odd = 0;
#pragma unroll
            for (int group = lane * 2; group < H / 16; group += 64) {
                const auto g      = decode::load_pairs<H>(weight, row, group);
                const auto u      = decode::load_pairs<H>(weight, row + I, group);
                const auto* input = x + group * 16;
                const auto x0     = common::load_vec<uint4>(input);
                const auto x1     = common::load_vec<uint4>(input + 8);
                const auto x2     = common::load_vec<uint4>(input + 16);
                const auto x3     = common::load_vec<uint4>(input + 24);
                decode::dot_group<0>(g, x0, x1, gate, gate_odd);
                decode::dot_group<1>(g, x2, x3, gate, gate_odd);
                decode::dot_group<0>(u, x0, x1, up, up_odd);
                decode::dot_group<1>(u, x2, x3, up, up_odd);
            }
            gate = common::warp_reduce_sum(gate + gate_odd) / weight.divisor;
            up   = common::warp_reduce_sum(up + up_odd) / weight.divisor;
        }
        if (!lane) product[route * I + row] = __float2bfloat16_rn(ExpertProduct{}(gate, up));
    }
}

__global__ void count_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                             int* histograms, int assignments) {
    __shared__ int counts[E];
    const int tid = threadIdx.x, begin = blockIdx.x * kHistogramAssignments;
    counts[tid] = 0;
    __syncthreads();
    for (int a = begin + tid; a < min(begin + kHistogramAssignments, assignments); a += E) {
        const int e = ids[a];
        if (expert_in_subset(subset, mask, e)) atomicAdd(counts + e, 1);
    }
    __syncthreads();
    histograms[blockIdx.x * E + tid] = counts[tid];
}

__global__ void scan_routes(grouped::Groups g, const int* histograms, int tiles, int columns,
                            int* selected) {
    int count = 0;
    for (int i = 0; i < tiles; ++i) count += histograms[i * E + threadIdx.x];
    publish(g, count, columns, selected);
}

// Quantize each token once into a compact L2-resident NVFP4 buffer (tokens * H * 9/16),
// optionally also producing row-wise FP8 E4M3 activations for the shared expert in the
// same sweep, and clear routed_sum with streaming stores to avoid polluting L2. With token
// passes the down zeroes its own slabs in L2, so only the first slab (pass 0, row tile 0)
// is cleared here.
__global__ void quantize_input(const __nv_bfloat16* x, grouped::Storage e, float divisor,
                               const int* selected, std::uint8_t* fp8_codes, float* fp8_scales,
                               bool first_slab) {
    const int token = blockIdx.x, group = threadIdx.x;
    auto* sums = reinterpret_cast<float4*>(e.routed_sum + std::int64_t(token) * H);
    if (first_slab) {
        // FP16 routed_sum (prefill::kHalfSum): the first row group of the first pass.
        namespace prefill = block_scaled::nvfp4::prefill;
        static_assert(prefill::kDownGroupRows * 2 / 16 <= H / 16);
        if (token < prefill::kPassTokens && group < prefill::kDownGroupRows * 2 / 16)
            reinterpret_cast<uint4*>(reinterpret_cast<__half*>(e.routed_sum) +
                                     std::int64_t(token) * H)[group] = make_uint4(0, 0, 0, 0);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto* dst = sums + group + i * (H / 16);
            asm volatile("st.global.cs.v4.b32 [%0], {0,0,0,0};" ::"l"(dst) : "memory");
        }
    }
    const __nv_bfloat16* src = x + std::int64_t(token) * H + group * 16;
    if (fp8_codes) {
        const auto lo = common::load_vec<uint4>(src);
        const auto hi = common::load_vec<uint4>(src + 8);
        const unsigned words[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float2 vals[8];
        float maximum = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = common::bf16x2_bits_to_float2(words[i]);
            maximum = fmaxf(maximum, fmaxf(fabsf(vals[i].x), fabsf(vals[i].y)));
        }
        maximum = common::warp_max(maximum);
        __shared__ float warp_maxima[4];
        __shared__ float token_inv;
        const int warp = group >> 5, lane = group & 31;
        if (lane == 0) warp_maxima[warp] = maximum;
        __syncthreads();
        if (warp == 0) {
            float m = lane < 4 ? warp_maxima[lane] : 0.0F;
            m       = common::warp_max(m);
            if (lane == 0) {
                const float scale = m > 0.0F ? m / 448.0F : 0.0F;
                fp8_scales[token] = scale;
                token_inv         = scale > 0.0F ? 1.0F / scale : 0.0F;
            }
        }
        __syncthreads();
        const float inv = token_inv;
        alignas(16) std::uint16_t packed[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            packed[i] = __nv_cvt_float2_to_fp8x2(make_float2(vals[i].x * inv, vals[i].y * inv),
                                                 __NV_SATFINITE, __NV_E4M3);
        common::store_vec(fp8_codes + std::int64_t(token) * H + group * 16,
                          common::load_vec<uint4>(packed));
    }
    if (selected && !*selected) return;
    const auto q    = common::quantize_nvfp4_k16(src, divisor);
    const int index = token * (H / 16) + group;
    common::store_vec(e.input_codes + index * 8, make_uint2(q.codes_lo, q.codes_hi));
    static_cast<std::uint8_t*>(e.input_scales)[index] = q.scale;
}

template <class Output>
__global__ void finish(const float* routed, Output out, int tokens, bool routed_f16) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * H) return;
    const int token = index / H;
    const bool live = out.is_live(token);
    const float local =
        routed_f16 ? kRoutedHalfScale * __half2float(reinterpret_cast<const __half*>(routed)[index])
                   : routed[index];
    out.store(index, out.initial(index, live) + (live ? local : 0.F), live);
}

__device__ __forceinline__ void decode_nvfp4_group(int2 codes, unsigned scale_code,
                                                     unsigned (&w)[8]) {
    const unsigned short scale_pair = static_cast<unsigned short>(scale_code * 257);
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[2]{static_cast<unsigned>(codes.x), static_cast<unsigned>(codes.y)};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p >> 2] >> ((p & 3) * 8)) & 255;
        asm("{ .reg .b8 c;\n"
            "  cvt.u8.u32 c, %1;\n"
            "  cvt.rn.bf16x2.e2m1x2 %0, c;\n"
            "  mul.rn.bf16x2 %0, %0, %2; }"
            : "=r"(w[p])
            : "r"(code), "r"(scale));
    }
}

__device__ __forceinline__ void dot_nvfp4_decoded(const unsigned (&w)[8], uint4 x0, uint4 x1,
                                                  float& even, float& odd) {
    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        asm("{ .reg .b16 a0,a1,b0,b1;\n"
            "  mov.b32 {a0,a1}, %2;\n"
            "  mov.b32 {b0,b1}, %3;\n"
            "  fma.rn.f32.bf16 %0, a0, b0, %0;\n"
            "  fma.rn.f32.bf16 %1, a1, b1, %1; }"
            : "+f"(even), "+f"(odd)
            : "r"(xv[p]), "r"(w[p]));
    }
}

// Resident CTAs per SM of the vector gate: a wider MaxLoad needs more registers.
constexpr int vector_gate_ctas(int load) { return load > 2 ? 3 : 4; }

template <int Warps, int MaxLoad>
__global__ __launch_bounds__(Warps * 32, vector_gate_ctas(MaxLoad)) void grouped_vector_gate(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView bank, grouped::Groups groups,
    grouped::A16Product product, int maximum_load, const int* selected) {
    if (selected && *selected != 0) return;
    if (groups.load_range && groups.load_range[0] > maximum_load) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int jobs = *groups.jobs;
    for (int task = blockIdx.x * Warps + warp; task < jobs * I; task += gridDim.x * Warps) {
        const int job = task / I, row = task % I;
        const int expert = groups.job_experts[job];
        const int begin = groups.offsets[expert], end = groups.offsets[expert + 1];
        const int load = end - begin;
        if (load <= 0 || load > maximum_load) continue;
        const auto weight = decode::nvfp4::resolve<true>(bank, expert);
        if (!weight.codes) {
            if (!lane) {
                for (int c = 0; c < load; ++c)
                    a16::store_product<false, true>(product, std::int64_t(begin + c) * I + row, 0.F);
            }
            continue;
        }
        int toks[MaxLoad];
#pragma unroll
        for (int c = 0; c < MaxLoad; ++c)
            toks[c] = c < load ? groups.assignments[begin + c] / K : 0;
        // Issue all 4 contiguous 512B bursts for the entire H=2048 gate+up row together.
        const int g0_idx = lane * 2;
        const int g1_idx = g0_idx + 64;
        const auto g0    = decode::load_pairs<H>(weight, row, g0_idx);
        const auto u0    = decode::load_pairs<H>(weight, row + I, g0_idx);
        const auto g1    = decode::load_pairs<H>(weight, row, g1_idx);
        const auto u1    = decode::load_pairs<H>(weight, row + I, g1_idx);
        float gate_e[MaxLoad]{}, gate_o[MaxLoad]{}, up_e[MaxLoad]{}, up_o[MaxLoad]{};
        const auto contract_pair = [&](decode::GroupPair g, decode::GroupPair u, int base_group) {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int col_off = (base_group + part) * 16;
                const int2 gc = part == 0 ? make_int2(g.codes.x, g.codes.y)
                                          : make_int2(g.codes.z, g.codes.w);
                const int2 uc = part == 0 ? make_int2(u.codes.x, u.codes.y)
                                          : make_int2(u.codes.z, u.codes.w);
                unsigned w[8];
                decode_nvfp4_group(gc, (g.scales >> (8 * part)) & 255, w);
#pragma unroll
                for (int c = 0; c < MaxLoad; ++c) {
                    if (c >= load) break;
                    const auto* xp = x + std::int64_t(toks[c]) * H + col_off;
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(xp),
                                      common::load_vec<uint4>(xp + 8), gate_e[c], gate_o[c]);
                }
                decode_nvfp4_group(uc, (u.scales >> (8 * part)) & 255, w);
#pragma unroll
                for (int c = 0; c < MaxLoad; ++c) {
                    if (c >= load) break;
                    const auto* xp = x + std::int64_t(toks[c]) * H + col_off;
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(xp),
                                      common::load_vec<uint4>(xp + 8), up_e[c], up_o[c]);
                }
            }
        };
        contract_pair(g0, u0, g0_idx);
        contract_pair(g1, u1, g1_idx);
        const float inv_div = 1.0F / weight.divisor;
#pragma unroll
        for (int c = 0; c < MaxLoad; ++c) {
            if (c >= load) break;
            const float g_val = common::warp_reduce_sum(gate_e[c] + gate_o[c]) * inv_div;
            const float u_val = common::warp_reduce_sum(up_e[c] + up_o[c]) * inv_div;
            if (!lane)
                a16::store_product<false, true>(product, std::int64_t(begin + c) * I + row,
                                                ExpertProduct{}(g_val, u_val));
        }
    }
}

template <int Warps, int MaxLoad, int RowsPerHalfWarp = 2>
__global__ __launch_bounds__(Warps * 32, 3) void grouped_vector_down(
    ExpertMatrixDeviceView bank, grouped::Groups groups, grouped::A16Product product,
    const float* __restrict__ coefficients, float* __restrict__ sum, int maximum_load,
    const int* selected) {
    if (selected && *selected != 0) return;
    if (groups.load_range && groups.load_range[0] > maximum_load) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = lane >> 4, sublane = lane & 15, group = sublane * 2;
    const int jobs = *groups.jobs;
    constexpr int kRowTiles = H / (2 * RowsPerHalfWarp);
    for (int task = blockIdx.x * Warps + warp; task < jobs * kRowTiles; task += gridDim.x * Warps) {
        const int job = task / kRowTiles, row_tile = task % kRowTiles;
        const int expert = groups.job_experts[job];
        const int begin = groups.offsets[expert], end = groups.offsets[expert + 1];
        const int load = end - begin;
        if (load <= 0 || load > maximum_load) continue;
        const auto weight = decode::nvfp4::resolve<true>(bank, expert);
        if (!weight.codes) continue;
        const int base_row = row_tile * (2 * RowsPerHalfWarp) + half;
        // Issue contiguous 256B weight bursts for all rows together for high DRAM MLP.
        decode::GroupPair encoded[RowsPerHalfWarp];
#pragma unroll
        for (int r = 0; r < RowsPerHalfWarp; ++r)
            encoded[r] = decode::load_pairs<I>(weight, base_row + r * 2, group);
        const float inv_div = 1.0F / weight.divisor;
        int asgn[MaxLoad];
        float coeff[MaxLoad];
#pragma unroll
        for (int c = 0; c < MaxLoad; ++c) {
            asgn[c]  = c < load ? groups.assignments[begin + c] : 0;
            coeff[c] = c < load ? coefficients[asgn[c]] * inv_div : 0.F;
        }
#pragma unroll
        for (int r = 0; r < RowsPerHalfWarp; ++r) {
            const int row = base_row + r * 2;
            float acc_e[MaxLoad]{}, acc_o[MaxLoad]{};
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int2 c_bits = part == 0 ? make_int2(encoded[r].codes.x, encoded[r].codes.y)
                                              : make_int2(encoded[r].codes.z, encoded[r].codes.w);
                unsigned w[8];
                decode_nvfp4_group(c_bits, (encoded[r].scales >> (8 * part)) & 255, w);
                const int col_off = (group + part) * 16;
#pragma unroll
                for (int c = 0; c < MaxLoad; ++c) {
                    if (c >= load) break;
                    const std::int64_t off = std::int64_t(begin + c) * I + col_off;
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(product.values + off),
                                      common::load_vec<uint4>(product.values + off + 8), acc_e[c],
                                      acc_o[c]);
                    dot_nvfp4_decoded(w, common::load_vec<uint4>(product.residual + off),
                                      common::load_vec<uint4>(product.residual + off + 8), acc_e[c],
                                      acc_o[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < MaxLoad; ++c) {
                if (c >= load) break;
                const float dot = common::warp_sum<16>(acc_e[c] + acc_o[c]);
                if (!sublane)
                    atomicAdd(sum + std::int64_t(asgn[c] / K) * H + row, dot * coeff[c]);
            }
        }
    }
}

template <bool Gate, int Columns, int Rows, bool Compensated>
void project_a16(const Tensor& x, const ExpertMatrixDeviceView& bank, int columns, int jobs,
                 const float* coefficients, const grouped::Storage& s, CudaExecutionView execution,
                 int minimum_load, int maximum_load, const int* selected) {
    constexpr bool kRegisters = Gate && !Compensated;
    constexpr int kStep       = Compensated || kRegisters ? 128 : 64;
    using S = a16::Schedule<I, Gate, Rows, Columns, kStep, 2, false, kRegisters, H, Compensated>;
    constexpr auto kernel = a16::grouped<I, Gate, Rows, Columns, kStep, 2, false, false, kRegisters,
                                         H, ExpertProduct, true, Compensated, K, true>;
    const int subtiles    = common::div_up(std::min(columns, maximum_load), Columns);
    const int max_blocks  = (!Gate && Compensated && Columns == 8) ? 3 : 4;
    const int blocks      = std::min(jobs * ((Gate ? I : H) / S::feature_rows) * subtiles,
                                     max_blocks * execution.multiprocessor_count());
    const int shared      = common::prepare_shared<sizeof(a16::Tile<S>), kernel>();
    kernel<<<blocks, Rows, shared, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data), bank, s.groups, s.a16_product, nullptr,
        coefficients, s.routed_sum, columns, ExpertProduct{}, minimum_load, maximum_load, 0,
        grouped::Nvfp4A16Dispatch{}, selected, 0);
}

// The shared expert's side stream (one per host thread and device): in prefill token passes its
// gate/up runs there while the memory-bound routed down leaves the tensor cores mostly idle; in
// small verify batches it runs beside the routing (launch_shared_gate_beside).
struct SideStream {
    cudaStream_t stream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
};

SideStream& side_stream() {
    constexpr int kDevices = 16;
    thread_local SideStream streams[kDevices];
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device >= kDevices) throw std::logic_error("shared side stream: device index out of range");
    auto& side = streams[device];
    if (!side.stream) {
        // The first use may come during a graph capture (decode / verify branches).
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        int least = 0, greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&side.stream, cudaStreamNonBlocking, greatest));
        CUDA_CHECK(cudaEventCreateWithFlags(&side.fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&side.join, cudaEventDisableTiming));
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    return side;
}

template <int Columns>
void project_a4(const CudaSwiGLUExperts& experts, const grouped::Storage& s, const float* alpha,
                int jobs, int tokens, CudaExecutionView execution, const int* selected,
                const int4* pass_jobs = nullptr, const int* pass_counts = nullptr, int* slab_ready = nullptr,
                const std::function<void()>& before_down = {}) {
    const float gu = experts.activation_calibration.gate_up.scalar_divisor();
    const float dn = experts.activation_calibration.down.scalar_divisor();
    if constexpr (Columns == 128) {
        // Prefill slices (T > 1024): the gate/up is a persistent kernel over (job, row tile)
        // units; the down is cp.async tiles in 8192-token passes (pack_ordered / build_passes
        // in launch_grouped).
        namespace prefill = block_scaled::nvfp4::prefill;
        (void)selected;
        prefill::gate_stream::launch(experts.bank.gate_up, s, gu, dn, execution.stream());
        if (before_down) before_down();
        prefill::launch<false, 128, 128, 2, 2>(experts.bank.down, s, gu, dn, alpha, jobs,
                                               execution.stream(), true,
                                               prefill::kWeightLines | prefill::kHalfSum,
                                               prefill::passes(tokens), pass_jobs, pass_counts, tokens,
                                               slab_ready);
        static_assert(prefill::kHalfSumScale * kRoutedHalfScale == 1.F);
        return;
    } else {
        constexpr int token_warps      = Columns / 16 > 4 ? 4 : Columns / 16;
        constexpr int down_token_warps = Columns > 32 ? 2 : 1;
        using Gate = contraction::Shape<H, I, K, ExpertProduct, true, true, Columns, 64, 3, 2,
                                        token_warps, true, 128, false, false, 2, true>;
        using Down = contraction::Shape<H, I, K, ExpertProduct, true, false, Columns, 128, 2, 4,
                                        down_token_warps, true, 128, true, false, 2, false>;
        contraction::launch<Gate, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, 2>(
            experts.bank.gate_up, {nullptr, gu}, {nullptr, dn}, {}, s, alpha, jobs, tokens, true,
            execution, selected, 1);
        contraction::launch<Down, CU_TENSOR_MAP_L2_PROMOTION_NONE, 2>(
            experts.bank.down, {nullptr, dn}, {nullptr, dn}, {}, s, alpha, jobs, tokens, false,
            execution, selected, 1);
    }
}

// Prefill quantizes the shared product right after its gate/up GEMM, before the routed expert
// weights stream through L2.
bool early_shared_quantize() { return true; }

// The grouped path quantizes the expert inputs to NVFP4 (A4 kernels for heavily loaded experts).
bool input_codes_a4(const CudaSwiGLUExperts& experts, const Storage& s) {
    return s.experts.input_codes && contraction::affine(experts.bank.gate_up, H, 2 * I) &&
           contraction::affine(experts.bank.down, I, H);
}

// Returns true when routed_sum holds FP16 sums (prefill token passes).
bool launch_grouped(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                    ExpertSubset subset, const ScaledSwiGLUTerm* deferred_shared, const Storage& s,
                    CudaExecutionView execution, bool& shared_product_quantized,
                    bool input_prepared, bool grouped) {
    const int tokens = x.ne[1], assignments = tokens * K;
    const int columns = job_columns(tokens), jobs = assignments / columns + E;
    const auto* ids   = static_cast<const int*>(routes.ids.data);
    const auto* mask  = static_cast<const int*>(subset.mask.data);
    const auto* alpha = static_cast<const float*>(routes.coefficients.data);
    const auto stream = execution.stream();
    const auto& e     = s.experts;
    const bool a4     = input_codes_a4(experts, s);
    const bool fuse_shared_fp8 =
        a4 && deferred_shared && shared_a8(tokens, deferred_shared->weights.gate_up.policy);
    auto* selected = a4 ? s.a4_selected : nullptr;
    int4* pass_jobs  = nullptr;
    int* pass_counts = nullptr;
    int* slab_ready  = nullptr;
    if (grouped) {
        // launch_verify_control grouped the routes.
    } else if (tokens <= kSingleBlock) {
        block_scaled::group_small<E, K, kSingleBlock, false><<<1, E, 0, stream>>>(
            ids, subset.kind, mask, e.groups, tokens, columns, nullptr,
            SmallGrouping{selected, e.routed_sum, tokens, !a4});
    } else {
        const int tiles = common::div_up(assignments, kHistogramAssignments);
        count_routes<<<tiles, E, 0, stream>>>(ids, subset.kind, mask, s.histograms, assignments);
        scan_routes<<<1, E, 0, stream>>>(e.groups, s.histograms, tiles, columns, selected);
        if (a4 && columns == 128) {
            // Token-ordered deterministic packing and the down's 8192-token passes. The pass
            // jobs live in the unused tail of the product allocation (A4 uses 432 of its
            // 1024 bytes per assignment).
            namespace prefill = block_scaled::nvfp4::prefill;
            static_assert(kHistogramAssignments == prefill::kTileAssignments);
            prefill::pack_ordered<<<tiles, E, 0, stream>>>(ids, subset.kind, mask, e.groups,
                                                           s.histograms, assignments);
            pass_jobs   = reinterpret_cast<int4*>(static_cast<std::uint8_t*>(e.input_scales) +
                                                std::size_t(tokens) * (H / 16));
            pass_counts = reinterpret_cast<int*>(pass_jobs + prefill::passes(tokens) * prefill::kPassJobs);
            slab_ready  = pass_counts + prefill::passes(tokens); // kDownGroups per pass
            prefill::build_passes<<<prefill::passes(tokens), E, 0, stream>>>(
                e.groups, s.histograms, tiles, pass_jobs, pass_counts, slab_ready);
        } else {
            block_scaled::pack_routes<K, false><<<common::div_up(assignments, E), E, 0, stream>>>(
                ids, subset.kind, mask, e.groups, tokens, nullptr);
        }
    }
    if (a4) {
        const float gu = experts.activation_calibration.gate_up.scalar_divisor();
        // The full-rows router may already have done this (prefill_router_quantize).
        if (!input_prepared || columns != 128 || !slab_ready)
            quantize_input<<<tokens, H / 16, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), e, gu, selected,
                fuse_shared_fp8 ? s.shared_quantized.codes : nullptr,
                fuse_shared_fp8 ? s.shared_quantized.scales : nullptr, slab_ready != nullptr);
        // Prefill token passes: the shared gate/up overlaps the routed down on the side
        // stream. Otherwise it consumes the L2-hot shared FP8 codes before the routed expert
        // weights stream through L2.
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        const bool overlap_shared = deferred_shared && columns == 128 && slab_ready &&
                                    capture == cudaStreamCaptureStatusNone;
        if (deferred_shared && !overlap_shared)
            shared_product_quantized =
                launch_shared_gate(x, *deferred_shared, s, stream, fuse_shared_fp8,
                                   columns == 128 && early_shared_quantize());
        const auto shared_beside_down = [&] {
            auto& side = side_stream();
            CUDA_CHECK(cudaEventRecord(side.fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(side.stream, side.fork, 0));
            shared_product_quantized = launch_shared_gate(x, *deferred_shared, s, side.stream,
                                                          fuse_shared_fp8, early_shared_quantize());
            CUDA_CHECK(cudaEventRecord(side.join, side.stream));
        };
        if (columns == 16)
            project_a4<16>(experts, e, alpha, jobs, tokens, execution, selected);
        else if (columns == 32)
            project_a4<32>(experts, e, alpha, jobs, tokens, execution, selected);
        else if (columns == 64)
            project_a4<64>(experts, e, alpha, jobs, tokens, execution, selected);
        else {
            project_a4<128>(experts, e, alpha, jobs, tokens, execution, selected, pass_jobs,
                            pass_counts, slab_ready,
                            overlap_shared ? std::function<void()>(shared_beside_down) : nullptr);
            if (overlap_shared) CUDA_CHECK(cudaStreamWaitEvent(stream, side_stream().join, 0));
        }
    } else {
        if (deferred_shared) launch_shared_gate(x, *deferred_shared, s, stream, false);
        if (tokens > kSingleBlock) {
            CUDA_CHECK(
                cudaMemsetAsync(e.routed_sum, 0, std::size_t(tokens) * H * sizeof(float), stream));
        }
    }
    // The grouping scan selects the precision on the device. Both launches
    // check the same flag before touching their aliased product storage.
    if (!a4 || selected) {
        const auto project = [&]<int C, int GateRows, bool Compensated>(int first, int last) {
            project_a16<true, C, GateRows, Compensated>(x, experts.bank.gate_up, columns, jobs,
                                                        alpha, e, execution, first, last, selected);
            project_a16<false, C, 128, Compensated>(x, experts.bank.down, columns, jobs, alpha, e,
                                                    execution, first, last, selected);
        };
        if (a16_compensated(tokens)) {
            constexpr int kGateWarps = 8, kDownWarps = 8, kVectorLoad = 2, kDownRows = 2;
            constexpr int kVerifyLoad = 4;
            const int sms       = execution.multiprocessor_count();
            const auto vector_gate = [&]<int Load>() {
                const int grid = std::min(jobs * (I / kGateWarps), vector_gate_ctas(Load) * sms);
                grouped_vector_gate<kGateWarps, Load><<<grid, kGateWarps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data), experts.bank.gate_up, e.groups,
                    e.a16_product, Load, selected);
            };
            const auto vector_down = [&] {
                const int grid = std::min(jobs * (H / (kDownWarps * 2 * kDownRows)), 3 * sms);
                grouped_vector_down<kDownWarps, kVectorLoad, kDownRows>
                    <<<grid, kDownWarps * 32, 0, stream>>>(experts.bank.down, e.groups,
                                                           e.a16_product, alpha, e.routed_sum,
                                                           kVectorLoad, selected);
            };
            if (tokens <= kVerifyLoad) {
                // Verify widths: the vector gate takes every expert (no load exceeds the token
                // count) in place of the tensor-core gate pass; the down keeps the MMA pass for
                // loads above kVectorLoad, which measured faster than a wider vector down.
                vector_gate.template operator()<kVerifyLoad>();
                vector_down();
                if (tokens > kVectorLoad)
                    project_a16<false, 8, 128, true>(x, experts.bank.down, columns, jobs, alpha,
                                                     e, execution, kVectorLoad, 8, selected);
            } else {
                vector_gate.template operator()<kVectorLoad>();
                vector_down();
                project.template operator()<8, 64, true>(kVectorLoad, 8);
                if (tokens > 8) project.template operator()<16, 64, true>(8, tokens);
            }
        } else {
            project.template operator()<32, 128, false>(0, tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return slab_ready != nullptr;
}

} // namespace

bool launch_verify_control(const Tensor& x, const MoeWeights& weights,
                           const CudaSwiGLUExperts& experts, const ScaledSwiGLUTerm& shared,
                           const ExpertRoutes& routes, const Tensor& coefficient,
                           const routing::RouteStorage& router, ExpertSubset subset,
                           const Storage& s, TokenValidity validity, CudaExecutionView execution) {
    const int tokens = x.ne[1];
    if (!verify_control_tokens(tokens) || subset.kind == ExpertSubsetKind::None ||
        weights.control.n != Shape::control_rows || weights.control.k != H)
        return false;
    const auto& e = s.experts;
    // As launch_grouped's group_small.
    const bool a4 = input_codes_a4(experts, s);
    const SmallGrouping policy{a4 ? s.a4_selected : nullptr, e.routed_sum, tokens, !a4};
    const auto launch = [&]<int T>() {
        verify_control<T><<<1 + kVerifyWorkCtas, kVerifyWarps * 32, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weights.control.qdata),
            fp8_a16_operands(x, shared.weights.gate_up.weight),
            static_cast<__nv_bfloat16*>(s.shared_product.data), router.scores,
            static_cast<int*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
            static_cast<float*>(coefficient.data), validity, subset.kind,
            static_cast<const int*>(subset.mask.data), e.groups, policy, job_columns(tokens));
    };
    switch (tokens) {
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    case 7: launch.template operator()<7>(); break;
    default: launch.template operator()<8>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void launch_shared_gate_beside(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                               cudaStream_t stream) {
    auto& side = side_stream();
    CUDA_CHECK(cudaEventRecord(side.fork, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side.stream, side.fork, 0));
    launch_shared_gate(x, term, s, side.stream);
    CUDA_CHECK(cudaEventRecord(side.join, side.stream));
}

bool prefill_router_quantize(const Tensor& x, const CudaSwiGLUExperts& experts,
                             const ScaledSwiGLUTerm* shared, const Storage& s,
                             routing::RouterInputQuantize& q) {
    const int tokens = x.ne[1];
    const auto& e    = s.experts;
    // Same conditions as launch_grouped's token-pass path (a4, columns == 128, FP16 slabs).
    if (tokens <= 1024 || job_columns(tokens) != 128 || !e.input_codes || !e.routed_sum ||
        !contraction::affine(experts.bank.gate_up, H, 2 * I) ||
        !contraction::affine(experts.bank.down, I, H))
        return false;
    const bool shared_fp8 = shared && shared_a8(tokens, shared->weights.gate_up.policy);
    q.codes       = e.input_codes;
    q.scales      = static_cast<std::uint8_t*>(e.input_scales);
    q.divisor     = experts.activation_calibration.gate_up.scalar_divisor();
    q.fp8_codes   = shared_fp8 ? s.shared_quantized.codes : nullptr;
    q.fp8_scales  = shared_fp8 ? s.shared_quantized.scales : nullptr;
    q.routed_slab = e.routed_sum;
    return true;
}

void launch(const Tensor& x, const SwiGLUProfile&, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& s, TokenValidity validity,
            CudaExecutionView execution, bool shared_prepared, bool input_prepared,
            bool shared_beside, bool grouped) {
    const int tokens    = x.ne[1];
    const auto stream   = execution.stream();
    const auto* ids     = static_cast<const int*>(routes.ids.data);
    const auto* mask    = static_cast<const int*>(subset.mask.data);
    const auto* alpha   = static_cast<const float*>(routes.coefficients.data);
    bool routed_f16     = false, shared_product_quantized = false;
    const auto finisher = [&](auto out) {
        finish<<<common::div_up(tokens * H, 256), 256, 0, stream>>>(s.experts.routed_sum, out,
                                                                    tokens, routed_f16);
        CUDA_CHECK(cudaGetLastError());
    };
    const bool defer_shared =
        shared && !shared_prepared && subset.kind != ExpertSubsetKind::None && tokens != kDecode;
    if (shared && !shared_prepared && !defer_shared) launch_shared_gate(x, *shared, s, stream);
    if (subset.kind != ExpertSubsetKind::None) {
        if (tokens == kDecode) {
            constexpr int warps  = 8;
            const int grid       = std::min(K * I / warps, execution.multiprocessor_count() * 3);
            auto* decode_product = static_cast<__nv_bfloat16*>(s.decode_product);
            decode_vector_gate<warps><<<grid, warps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), experts.bank.gate_up, ids, subset.kind,
                mask, decode_product);
            CUDA_CHECK(cudaGetLastError());
            if (shared) {
                launch_decode_down(experts.bank.down, routes, subset, *shared, mode, destination, s,
                                   validity, execution);
            } else {
                with_output(
                    destination, mode,
                    [&](auto out) {
                        decode::launch_down(decode_product, experts.bank.down, ids, alpha,
                                            subset.kind, mask, out, execution);
                    },
                    validity);
            }
            return;
        }
        routed_f16 = launch_grouped(x, experts, routes, subset, defer_shared ? shared : nullptr, s,
                                    execution, shared_product_quantized, input_prepared, grouped);
    }
    if (shared_beside) CUDA_CHECK(cudaStreamWaitEvent(stream, side_stream().join, 0));
    if (shared) {
        launch_shared_down(x, *shared, mode, destination, s, validity, execution, routed_f16,
                           shared_product_quantized);
    } else {
        with_output(destination, mode, [&](auto out) { finisher(out); }, validity);
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
