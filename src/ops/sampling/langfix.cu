// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#include "ninfer/ops/langfix.h"

#include "core/dtype.h"

#include <cuda_bf16.h>

#include <algorithm>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr int kProbeThreads = 256;
constexpr int kApplyThreads = 256;
constexpr int kApplyItems   = 8;
constexpr int kMaxHidden    = 4096;
constexpr int kCapacity     = 4096; // columns per launch pair; wider calls loop

// One block per column: language probabilities, gate and per-class correction.
__global__ void __launch_bounds__(kProbeThreads)
    probe_kernel(LangfixTables t, const __nv_bfloat16* hidden, std::int64_t hidden_stride) {
    __shared__ float h[kMaxHidden];
    __shared__ float z[kLangfixMaxLanguages];
    const int column = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto* x = hidden + column * hidden_stride;
    for (int k = tid; k < t.hidden; k += kProbeThreads) h[k] = __bfloat162float(x[k]);
    __syncthreads();
    for (int l = warp; l < t.languages; l += kProbeThreads / 32) {
        const float* d = t.probe + std::int64_t(l) * t.hidden;
        float sum      = 0.0F;
        for (int k = lane; k < t.hidden; k += 32) sum = fmaf(d[k], h[k], sum);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, o);
        if (lane == 0) z[l] = sum + t.bias[l];
    }
    __syncthreads();
    if (warp != 0) return;
    const bool live = lane < t.languages;
    const float logit = live ? z[lane] : -INFINITY;
    float maximum     = logit;
#pragma unroll
    for (int o = 16; o; o >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, o));
    const float weight = live ? __expf(logit - maximum) : 0.0F;
    float mass         = weight;
#pragma unroll
    for (int o = 16; o; o >>= 1) mass += __shfl_xor_sync(0xffffffffU, mass, o);
    const float p = weight / mass;
    float top     = p;
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffU, top, o));
    const float g =
        t.gate ? fminf(fmaxf((top - t.gate_t0) / (t.gate_t1 - t.gate_t0), 0.0F), 1.0F) : 1.0F;
    const bool plausible = live && p >= fminf(top, t.gate_rho);
    // Lane c owns class c: the full mixture and the mildest plausible penalty.
    float full = 0.0F, agreed = -INFINITY, claimed = -INFINITY;
    for (int l = 0; l < t.languages; ++l) {
        const float pl = __shfl_sync(0xffffffffU, p, l);
        const bool ok  = __shfl_sync(0xffffffffU, plausible, l);
        if (lane < t.classes) {
            const float u = t.penalties[lane * t.languages + l];
            full          = fmaf(u, pl, full);
            claimed       = fmaxf(claimed, u);
            if (ok) agreed = fmaxf(agreed, u);
        }
    }
    if (lane < t.classes) {
        if (!(claimed >= 0.0F) || !isfinite(agreed)) agreed = 0.0F;
        const float correction = t.gate ? g * full + (1.0F - g) * agreed : full;
        t.corrections[column * kLangfixMaxClasses + lane] = t.beta * correction;
    }
}

template <typename T>
__device__ __forceinline__ float load_logit(const T* p) {
    if constexpr (sizeof(T) == 2)
        return __bfloat162float(*p);
    else
        return *p;
}

template <typename T>
__device__ __forceinline__ void store_logit(T* p, float v) {
    if constexpr (sizeof(T) == 2)
        *p = __float2bfloat16(v);
    else
        *p = v;
}

// logits[v, column] += corrections[column][class(v)]; eight consecutive rows per thread.
template <typename T>
__global__ void __launch_bounds__(kApplyThreads)
    apply_kernel(LangfixTables t, T* logits, std::int64_t logits_stride) {
    __shared__ float c[kLangfixMaxClasses];
    const int column = blockIdx.y;
    if (threadIdx.x < kLangfixMaxClasses)
        c[threadIdx.x] = threadIdx.x < t.classes
                             ? t.corrections[column * kLangfixMaxClasses + threadIdx.x]
                             : 0.0F;
    __syncthreads();
    const int first = (blockIdx.x * kApplyThreads + threadIdx.x) * kApplyItems;
    if (first >= t.vocabulary) return;
    T* row = logits + column * logits_stride + first;
    if constexpr (sizeof(T) == 2) {
        if (first + kApplyItems <= t.vocabulary) {
            const uint2 classes = *reinterpret_cast<const uint2*>(t.token_class + first);
            uint4 raw           = *reinterpret_cast<const uint4*>(row);
            auto* v             = reinterpret_cast<__nv_bfloat16*>(&raw);
#pragma unroll
            for (int j = 0; j < kApplyItems; ++j) {
                const unsigned word = j < 4 ? classes.x : classes.y;
                const float add     = c[(word >> (8 * (j & 3))) & 0xffU];
                if (add != 0.0F) v[j] = __float2bfloat16(__bfloat162float(v[j]) + add);
            }
            *reinterpret_cast<uint4*>(row) = raw;
            return;
        }
    }
    const int count = min(kApplyItems, t.vocabulary - first);
    for (int j = 0; j < count; ++j) {
        const float add = c[t.token_class[first + j]];
        if (add != 0.0F) store_logit(row + j, load_logit(row + j) + add);
    }
}

struct FileHeader {
    char magic[4];
    std::uint32_t version, hidden, languages, classes, vocabulary, flags;
    float beta, gate_t0, gate_t1, gate_rho;
};
static_assert(sizeof(FileHeader) == 44);

template <typename T>
T* upload(const void* source, std::size_t count) {
    void* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, count * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(device, source, count * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(device);
}

} // namespace

LangfixTables load_langfix(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("langfix: cannot open " + path);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
    FileHeader h{};
    if (bytes.size() < sizeof h) throw std::runtime_error("langfix: truncated " + path);
    std::memcpy(&h, bytes.data(), sizeof h);
    if (std::memcmp(h.magic, "NLFX", 4) != 0 || h.version != 1)
        throw std::runtime_error("langfix: not a version-1 .nlfx file: " + path);
    if (h.languages == 0 || h.languages > kLangfixMaxLanguages || h.classes == 0 ||
        h.classes > kLangfixMaxClasses || h.hidden == 0 || h.hidden > kMaxHidden ||
        h.vocabulary == 0 || !std::isfinite(h.beta))
        throw std::runtime_error("langfix: unsupported table shape in " + path);
    const std::size_t probe = std::size_t(h.languages) * h.hidden, penalties =
                                                                       std::size_t(h.classes) *
                                                                       h.languages;
    const std::size_t floats = probe + h.languages + penalties;
    if (bytes.size() != sizeof h + floats * 4 + h.vocabulary)
        throw std::runtime_error("langfix: size mismatch in " + path);
    const char* body = bytes.data() + sizeof h;
    const auto* classes =
        reinterpret_cast<const std::uint8_t*>(body + floats * 4);
    for (std::uint32_t v = 0; v < h.vocabulary; ++v)
        if (classes[v] >= h.classes) throw std::runtime_error("langfix: bad token class");
    LangfixTables t;
    t.probe            = upload<float>(body, probe);
    t.bias             = upload<float>(body + probe * 4, h.languages);
    t.penalties        = upload<float>(body + (probe + h.languages) * 4, penalties);
    t.token_class      = upload<std::uint8_t>(classes, h.vocabulary);
    t.languages        = std::int32_t(h.languages);
    t.hidden           = std::int32_t(h.hidden);
    t.classes          = std::int32_t(h.classes);
    t.vocabulary       = std::int32_t(h.vocabulary);
    t.capacity_columns = kCapacity;
    CUDA_CHECK(cudaMalloc(&t.corrections, std::size_t(kCapacity) * kLangfixMaxClasses * 4));
    t.beta     = h.beta;
    t.gate     = (h.flags & 1U) != 0;
    t.gate_t0  = h.gate_t0;
    t.gate_t1  = h.gate_t1;
    t.gate_rho = h.gate_rho;
    if (t.gate && !(t.gate_t1 > t.gate_t0)) throw std::runtime_error("langfix: bad gate");
    return t;
}

std::optional<LangfixTables> configured_langfix(std::int32_t vocabulary, std::int32_t hidden) {
    const char* env = std::getenv("NINFER_LANGFIX");
    std::string path;
    if (env) {
        path = env;
        if (path == "0" || path == "off") path.clear();
    } else if (std::ifstream(kLangfixDefaultPath).good()) {
        path = kLangfixDefaultPath;
    }
    if (path.empty()) {
        std::fprintf(stderr, "[langfix] off\n");
        return std::nullopt;
    }
    auto t = load_langfix(path);
    if (t.hidden != hidden || t.vocabulary > vocabulary)
        throw std::runtime_error("langfix: " + path + " does not match the text head");
    std::fprintf(stderr,
                 "[langfix] %s: %d languages, %d script classes, beta %.2f, gate %s (%.2f, %.2f, "
                 "%.2f)\n",
                 path.c_str(), t.languages, t.classes, double(t.beta), t.gate ? "on" : "off",
                 double(t.gate_t0), double(t.gate_t1), double(t.gate_rho));
    return t;
}

void langfix_correct(const LangfixTables& t, const Tensor& hidden, Tensor& logits,
                     CudaExecutionView execution) {
    const int columns = hidden.ne[1];
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != t.hidden || hidden.nb[0] != 2 ||
        hidden.ne[2] != 1 || hidden.ne[3] != 1)
        throw std::invalid_argument("langfix: hidden must be BF16 [hidden, N]");
    if ((logits.dtype != DType::BF16 && logits.dtype != DType::FP32) ||
        logits.ne[0] < t.vocabulary || logits.ne[1] < columns ||
        logits.nb[0] != std::int64_t(dtype_size(logits.dtype)))
        throw std::invalid_argument("langfix: logits must be BF16/FP32 [>= vocabulary, >= N]");
    if (columns <= 0) return;
    const auto stream = execution.stream();
    const auto element = std::int64_t(dtype_size(logits.dtype));
    if (logits.dtype == DType::BF16 &&
        ((reinterpret_cast<std::uintptr_t>(logits.data) & 15U) != 0 || logits.nb[1] % 16 != 0))
        throw std::invalid_argument("langfix: BF16 logits need 16-byte aligned columns");
    for (int first = 0; first < columns; first += t.capacity_columns) {
        const int n     = std::min(t.capacity_columns, columns - first);
        const auto* h   = static_cast<const __nv_bfloat16*>(hidden.data) + first * (hidden.nb[1] / 2);
        probe_kernel<<<n, kProbeThreads, 0, stream>>>(t, h, hidden.nb[1] / 2);
        CUDA_CHECK(cudaGetLastError());
        const dim3 grid((t.vocabulary + kApplyThreads * kApplyItems - 1) /
                            (kApplyThreads * kApplyItems),
                        n);
        auto* base = static_cast<char*>(logits.data) + std::int64_t(first) * logits.nb[1];
        if (logits.dtype == DType::BF16)
            apply_kernel<__nv_bfloat16><<<grid, kApplyThreads, 0, stream>>>(
                t, reinterpret_cast<__nv_bfloat16*>(base), logits.nb[1] / element);
        else
            apply_kernel<float><<<grid, kApplyThreads, 0, stream>>>(
                t, reinterpret_cast<float*>(base), logits.nb[1] / element);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops
