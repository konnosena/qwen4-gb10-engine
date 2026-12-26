// Modified in 2026 by Qwen4 GB10 contributors.
#include "core/platform.h"
#include "ninfer/ops/ple.h"
#include "ops/common/host/operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {
namespace operand         = common::operand;
constexpr const char* kOp = "ngram_embedding_lookup";
constexpr int kHeads      = 16;

enum class LookupFormat : std::uint8_t { Nf4PagedG16, Q8PagedG32, Bf16Contig };

struct Shard {
    const std::uint8_t* pages;
    const std::uint16_t* decode;
    std::uint32_t begin, rows;
};

struct HashHead {
    std::uint64_t reciprocal;
    std::uint32_t vocab, offset;
    int first, last;
};

struct Arguments {
    const int *ids, *valid, *tail;
    const std::int64_t* state_offsets;
    std::uint32_t* out;
    std::int64_t id_stride;
    int tokens, batch, eos;
    std::uint64_t multipliers[3];
    HashHead heads[kHeads];
    Shard shards[128];
    std::uint32_t shard_rows = 0, shard_reciprocal = 0;
    const std::int32_t *cu_seqlens = nullptr, *token_to_seq = nullptr;
};

static_assert(sizeof(Arguments) <= 4096);

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(std::string(kOp) + ": " + message);
}

LookupFormat resolve_lookup_format(std::span<const PleEmbeddingShard> shards) {
    if (shards.empty()) return LookupFormat::Nf4PagedG16;
    const auto fmt = shards.front().format;
    const auto lay = shards.front().layout;
    for (const auto& s : shards) {
        require(s.format == fmt && s.layout == lay, "mixed shard formats or layouts");
    }
    if (fmt == QType::NF4_G16_E4M3FN && lay == QuantLayout::RowPagedG16_4K)
        return LookupFormat::Nf4PagedG16;
    if (fmt == QType::Q8_G32_FP16 && lay == QuantLayout::RowPagedG32_4K)
        return LookupFormat::Q8PagedG32;
    if (fmt == QType::BF16 && lay == QuantLayout::Contiguous) return LookupFormat::Bf16Contig;
    throw std::invalid_argument(std::string(kOp) + ": unsupported shard format/layout");
}

template <int Width>
Arguments arguments(const Tensor& ids, const Tensor& valid, const NgramTokenTailView& before,
                    const NgramHashParameters& hash, int eos,
                    std::span<const PleEmbeddingShard> shards, LookupFormat format, Tensor& out,
                    CudaExecutionView execution, const RaggedSequenceView* ragged = nullptr) {
    const int tokens = ids.ne[0], batch = ids.ne[1];
    const int rows    = ragged ? ragged->num_seqs() : batch;
    const auto device = execution.device();
    require(tokens > 0 && batch >= 1, "invalid T/B");
    require(eos >= 0 && shards.size() <= 128, "invalid EOS or shard count");
    operand::slotted_tensor(ids, DType::I32, {tokens, batch}, 1, 4, kOp, "token IDs", device);
    require(before.token_ids.field.layers == 1, "tail layer");
    operand::state_field(before.token_ids, DType::I32, {2}, 4, kOp, "tail IDs", device);
    if (!ragged) operand::tensor(valid, DType::I32, {batch}, 4, kOp, "valid columns", device);
    operand::shape(before.token_ids.records.byte_offsets, {rows, 1, 1, 1}, kOp,
                   "tail byte offsets");
    operand::tensor(out, DType::BF16, {kHeads * Width, tokens, batch}, 16, kOp, "embedding",
                    device);
    const auto destination = operand::range(out, kOp);
    for (const auto* input : {&ids, &valid, &before.token_ids.records.byte_offsets})
        require(!operand::overlaps(operand::blocks(*input, kOp), destination), "output alias");

    Arguments a{};
    a.ids           = static_cast<const int*>(ids.data);
    a.valid         = static_cast<const int*>(valid.data);
    a.tail          = operand::state_field_base<const int>(before.token_ids);
    a.state_offsets = static_cast<const std::int64_t*>(before.token_ids.records.byte_offsets.data);
    a.out           = static_cast<std::uint32_t*>(out.data);
    a.id_stride     = ids.nb[1] / 4;
    a.tokens        = tokens;
    a.batch         = batch;
    a.eos           = eos;
    if (ragged) {
        a.cu_seqlens   = static_cast<const std::int32_t*>(ragged->cu_seqlens.data);
        a.token_to_seq = static_cast<const std::int32_t*>(ragged->token_to_seq.data);
    }
    std::copy(hash.multipliers.begin(), hash.multipliers.end(), a.multipliers);
    constexpr int nf4_rows_per_page = 4096 / (Width * 9 / 16);
    constexpr int q8_rows_per_page  = 4096 / (Width + (Width / 32) * 2);
    std::uint64_t previous_end      = 0;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto& shard = shards[i];
        const auto end    = std::uint64_t(shard.row_begin) + shard.rows;
        require(shard.rows && shard.row_begin >= previous_end && end <= (1ULL << 32),
                "overlapping or invalid shard rows");
        previous_end = end;
        operand::device(shard.pages.device, device, kOp, "row pages");
        std::uint64_t bytes = 0;
        if (format == LookupFormat::Nf4PagedG16) {
            bytes =
                ((std::uint64_t(shard.rows) + nf4_rows_per_page - 1) / nf4_rows_per_page) * 4096;
            operand::tensor(shard.decode, DType::BF16, {16, 128}, 2, kOp, "decode table", device);
            operand::disjoint(destination, operand::range(shard.decode, kOp), kOp);
        } else if (format == LookupFormat::Q8PagedG32) {
            bytes = ((std::uint64_t(shard.rows) + q8_rows_per_page - 1) / q8_rows_per_page) * 4096;
            require((reinterpret_cast<std::uintptr_t>(shard.pages.data) & 3) == 0,
                    "Q8 row pages require 4-byte alignment");
            require(!shard.decode.data, "decode table is only valid for NF4 shards");
        } else {
            bytes = std::uint64_t(shard.rows) * Width * sizeof(std::uint16_t);
            require((reinterpret_cast<std::uintptr_t>(shard.pages.data) & 7) == 0,
                    "BF16 rows require 8-byte alignment");
            require(!shard.decode.data, "decode table is only valid for NF4 shards");
        }
        require(shard.pages.data && shard.pages.bytes >= bytes, "truncated row pages");
        operand::disjoint(destination, operand::range(shard.pages.data, shard.pages.bytes, kOp),
                          kOp);
        a.shards[i] = {static_cast<const std::uint8_t*>(shard.pages.data),
                       format == LookupFormat::Nf4PagedG16
                           ? static_cast<const std::uint16_t*>(shard.decode.data)
                           : nullptr,
                       shard.row_begin, shard.rows};
    }
    const bool enable_fast_shard =
        format != LookupFormat::Nf4PagedG16 || (NINFER_TARGET_SPARK && Width == 128);
    if (enable_fast_shard) {
        // A resident table normally has equal, consecutive shards. Partial
        // and irregular tables use the same per-head binary search as before.
        if (!shards.empty() && shards.front().rows > 1) {
            const auto count = shards.front().rows;
            const auto first = std::uint64_t(shards.front().row_begin);
            bool consecutive = true;
            for (std::size_t i = 1; i < shards.size(); ++i)
                consecutive &= shards[i].rows == count && shards[i].row_begin == first + i * count;
            if (consecutive) {
                a.shard_rows       = count;
                a.shard_reciprocal = (1ULL << 32) / count;
            }
        }
    }
    for (int h = 0; h < kHeads; ++h) {
        const auto vocab = hash.vocab_sizes[h], offset = hash.offsets[h];
        const auto end = std::uint64_t(offset) + vocab;
        require(vocab && end <= (1ULL << 32), "invalid hash row domain");
        auto& head  = a.heads[h];
        head.vocab  = vocab;
        head.offset = offset;
        // floor(2^64/vocab), with divisor one handled separately by the kernel.
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        head.reciprocal    = vocab == 1 ? 0 : maximum / vocab + (maximum % vocab == vocab - 1);
        head.first         = int(shards.size());
        head.last          = head.first;
        for (int i = 0; i < int(shards.size()); ++i) {
            const auto& shard = a.shards[i];
            if (std::uint64_t(shard.begin) + shard.rows > offset && shard.begin < end) {
                head.first = std::min(head.first, i);
                head.last  = i + 1;
            }
        }
    }
    return a;
}

__device__ std::uint32_t hash_row(std::uint64_t word, const HashHead& head) {
    const bool negative     = (word >> 63) != 0;
    const auto magnitude    = negative ? 0ULL - word : word;
    std::uint64_t remainder = 0;
    if (head.vocab != 1) {
        const auto quotient = __umul64hi(magnitude, head.reciprocal);
        remainder           = magnitude - quotient * head.vocab;
        if (remainder >= head.vocab) remainder -= head.vocab;
        if (negative && remainder) remainder = head.vocab - remainder;
    }
    return head.offset + static_cast<std::uint32_t>(remainder);
}

template <bool Ragged, bool FastShard>
__device__ __forceinline__ void resolve_owner(const Arguments& a, std::int64_t task, int lane,
                                              int& owner, std::uint32_t& row, int leader = 0) {
    const int head_index = task % kHeads;
    const auto column    = task / kHeads;
    int b = 0, t = 0;
    if constexpr (!Ragged) {
        b = column / a.tokens;
        t = column % a.tokens;
    }
    const auto& head = a.heads[head_index];
    owner            = -1;
    row              = 0;
    if (lane == leader && head.first < head.last && (Ragged || t < a.valid[b])) {
        const int* ids;
        if constexpr (Ragged) {
            b   = a.token_to_seq[column];
            t   = column - a.cu_seqlens[b];
            ids = a.ids + column - t;
        } else {
            ids = a.ids + b * a.id_stride;
        }
        const auto offset   = t < 2 ? a.state_offsets[b] : 0;
        const auto* tail    = a.tail + offset / 4;
        const auto current  = std::uint64_t(ids[t]);
        const auto previous = std::uint64_t(t ? ids[t - 1] : tail[1]);
        const auto older    = std::uint64_t(previous == std::uint64_t(a.eos) ? a.eos
                                            : t >= 2                         ? ids[t - 2]
                                            : t == 1                         ? tail[1]
                                                                             : tail[0]);
        auto word           = current * a.multipliers[0] ^ previous * a.multipliers[1];
        if (head_index >= 8) word ^= older * a.multipliers[2];
        row = hash_row(word, head);
        if constexpr (FastShard) {
            if (a.shard_rows > 0) {
                if (row >= a.shards[0].begin) {
                    const auto relative = row - a.shards[0].begin;
                    auto candidate      = __umulhi(relative, a.shard_reciprocal);
                    candidate += relative - candidate * a.shard_rows >= a.shard_rows;
                    if (candidate < std::uint32_t(head.last)) owner = candidate;
                }
            }
        }
        if (!FastShard || a.shard_rows == 0) {
            int first = head.first, last = head.last;
            while (first < last) {
                const int middle = (first + last) / 2;
                if (a.shards[middle].begin <= row)
                    first = middle + 1;
                else
                    last = middle;
            }
            const int candidate = first - 1;
            if (candidate >= head.first &&
                row - a.shards[candidate].begin < a.shards[candidate].rows)
                owner = candidate;
        }
    }
    owner = __shfl_sync(0xffffffffU, owner, leader);
    row   = __shfl_sync(0xffffffffU, row, leader);
}

// HeadMajor walks the tasks head by head (same output): the rows in flight then fall in one
// head's slice of the table, which keeps the GPU TLB working set small for long gathers.
template <int Width, int Warps, bool Ragged, bool Packed = false, bool HeadMajor = false>
__global__ __launch_bounds__(Warps * 32) void lookup_kernel(const __grid_constant__ Arguments a) {
    constexpr int row_bytes     = Width * 9 / 16;
    constexpr int rows_per_page = 4096 / row_bytes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto columns = std::int64_t(a.tokens) * a.batch;
    const auto tasks   = columns * kHeads;
    for (std::int64_t index = std::int64_t(blockIdx.x) * Warps + warp; index < tasks;
         index += std::int64_t(gridDim.x) * Warps) {
        const auto task   = HeadMajor ? index % columns * kHeads + index / columns : index;
        int owner         = -1;
        std::uint32_t row = 0;
        resolve_owner<Ragged, Packed>(a, task, lane, owner, row);
        const std::uint8_t* encoded = nullptr;
        const std::uint16_t* decode = nullptr;
        if (owner >= 0) {
            const auto& shard = a.shards[owner];
            const auto local  = row - shard.begin;
            encoded           = shard.pages + std::uint64_t(local / rows_per_page) * 4096 +
                      (local % rows_per_page) * row_bytes;
            decode = shard.decode;
        }
        if constexpr (Packed) {
            uint2 words{};
            if (decode) {
                // The two bytes share one scale and produce four consecutive BF16 words.
                const auto codes = (reinterpret_cast<std::uintptr_t>(encoded) & 1)
                                       ? (int(encoded[2 * lane + 1]) << 8) | encoded[2 * lane]
                                       : reinterpret_cast<const std::uint16_t*>(encoded)[lane];
                const auto* lut  = decode + encoded[64 + lane / 4] * 16;
                words.x          = lut[codes & 15] | (std::uint32_t(lut[(codes >> 4) & 15]) << 16);
                words.y          = lut[(codes >> 8) & 15] | (std::uint32_t(lut[codes >> 12]) << 16);
            }
            reinterpret_cast<uint2*>(a.out)[task * 32 + lane] = words;
        } else {
            for (int pair = lane; pair < Width / 2; pair += 32) {
                std::uint32_t value = 0;
                if (owner >= 0) {
                    const auto codes = encoded[pair], scale = encoded[Width / 2 + pair / 8];
                    value = decode[scale * 16 + (codes & 15)] |
                            (std::uint32_t(decode[scale * 16 + (codes >> 4)]) << 16);
                }
                a.out[task * (Width / 2) + pair] = value;
            }
        }
    }
}

// Long NF4 G16 gathers (Width 128, 72-byte rows): four tasks per warp, eight lanes per row and
// one G16 group (8 code bytes, one scale) per lane, so every warp keeps four independent
// TLB-missing row reads in flight instead of one. Same decode and output as the packed walk.
template <int Warps, bool Ragged, bool HeadMajor>
__global__ __launch_bounds__(Warps * 32) void lookup_quad_kernel(const __grid_constant__ Arguments a) {
    constexpr int Width = 128, row_bytes = Width * 9 / 16, rows_per_page = 4096 / row_bytes;
    constexpr int per_warp = 4, lanes = 32 / per_warp;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int sub = lane / lanes, group = lane % lanes;
    const auto columns = std::int64_t(a.tokens) * a.batch;
    const auto tasks   = columns * kHeads;
    for (std::int64_t first = (std::int64_t(blockIdx.x) * Warps + warp) * per_warp; first < tasks;
         first += std::int64_t(gridDim.x) * Warps * per_warp) {
        const auto index  = first + sub;
        const bool live   = index < tasks;
        const auto task   = !live ? 0 : HeadMajor ? index % columns * kHeads + index / columns : index;
        int owner         = -1;
        std::uint32_t row = 0;
        resolve_owner<Ragged, true>(a, task, lane, owner, row, sub * lanes);
        if (!live) continue;
        uint4 out[2]{};
        if (owner >= 0) {
            const auto& shard = a.shards[owner];
            const auto local  = row - shard.begin;
            const auto* encoded = shard.pages + std::uint64_t(local / rows_per_page) * 4096 +
                                  (local % rows_per_page) * row_bytes;
            const auto* decode = shard.decode;
            if (decode) {
                uint2 codes;
                if ((reinterpret_cast<std::uintptr_t>(encoded) & 7) == 0) {
                    codes = reinterpret_cast<const uint2*>(encoded)[group];
                } else {
                    std::uint32_t b[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) b[i] = encoded[group * 8 + i];
                    codes = make_uint2(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24,
                                       b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24);
                }
                const auto* lut = decode + encoded[64 + group] * 16;
                const std::uint32_t c[4]{codes.x & 0xffffU, codes.x >> 16, codes.y & 0xffffU,
                                         codes.y >> 16};
                std::uint32_t words[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    words[2 * j]     = lut[c[j] & 15] | (std::uint32_t(lut[(c[j] >> 4) & 15]) << 16);
                    words[2 * j + 1] = lut[(c[j] >> 8) & 15] | (std::uint32_t(lut[c[j] >> 12]) << 16);
                }
                out[0] = make_uint4(words[0], words[1], words[2], words[3]);
                out[1] = make_uint4(words[4], words[5], words[6], words[7]);
            }
        }
        auto* dst = reinterpret_cast<uint4*>(a.out + task * (Width / 2) + group * 8);
        dst[0]    = out[0];
        dst[1]    = out[1];
    }
}

template <int Width, int Warps, bool Ragged>
__global__ __launch_bounds__(Warps * 32) void lookup_q8_kernel(const __grid_constant__ Arguments a) {
    constexpr int row_bytes     = Width + (Width / 32) * 2;
    constexpr int rows_per_page = 4096 / row_bytes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto tasks = std::int64_t(a.tokens) * a.batch * kHeads;
    for (std::int64_t task = std::int64_t(blockIdx.x) * Warps + warp; task < tasks;
         task += std::int64_t(gridDim.x) * Warps) {
        int owner         = -1;
        std::uint32_t row = 0;
        resolve_owner<Ragged, true>(a, task, lane, owner, row);
        const std::uint8_t* encoded = nullptr;
        if (owner >= 0) {
            const auto& shard = a.shards[owner];
            const auto local  = row - shard.begin;
            encoded           = shard.pages + std::uint64_t(local / rows_per_page) * 4096 +
                      (local % rows_per_page) * row_bytes;
        }
        if constexpr (Width == 128) {
            // Row bytes = 136 (multiple of 8), so every row is 4-byte aligned and each lane
            // decodes 4 consecutive int8 codes sharing one FP16 group scale into 4 BF16 words.
            uint2 words{};
            if (encoded) {
                const auto packed = reinterpret_cast<const std::uint32_t*>(encoded)[lane];
                const auto sbits  = reinterpret_cast<const std::uint16_t*>(encoded + 128)[lane / 8];
                const float scale = __half2float(__ushort_as_half(sbits));
                const auto c0     = static_cast<std::int8_t>(packed & 0xffU);
                const auto c1     = static_cast<std::int8_t>((packed >> 8) & 0xffU);
                const auto c2     = static_cast<std::int8_t>((packed >> 16) & 0xffU);
                const auto c3     = static_cast<std::int8_t>((packed >> 24) & 0xffU);
                const __nv_bfloat162 b01 =
                    __floats2bfloat162_rn(__int2float_rn(int(c0)) * scale,
                                          __int2float_rn(int(c1)) * scale);
                const __nv_bfloat162 b23 =
                    __floats2bfloat162_rn(__int2float_rn(int(c2)) * scale,
                                          __int2float_rn(int(c3)) * scale);
                words.x = *reinterpret_cast<const std::uint32_t*>(&b01);
                words.y = *reinterpret_cast<const std::uint32_t*>(&b23);
            }
            reinterpret_cast<uint2*>(a.out)[task * 32 + lane] = words;
        } else {
            // Row bytes = 170 (multiple of 2, not 4): use 2-byte aligned loads.
            for (int pair = lane; pair < Width / 2; pair += 32) {
                std::uint32_t value = 0;
                if (encoded) {
                    const auto c16    = reinterpret_cast<const std::uint16_t*>(encoded)[pair];
                    const auto sbits  =
                        reinterpret_cast<const std::uint16_t*>(encoded + Width)[pair / 16];
                    const float scale = __half2float(__ushort_as_half(sbits));
                    const auto c0     = static_cast<std::int8_t>(c16 & 0xffU);
                    const auto c1     = static_cast<std::int8_t>(c16 >> 8);
                    const __nv_bfloat162 b01 =
                        __floats2bfloat162_rn(__int2float_rn(int(c0)) * scale,
                                              __int2float_rn(int(c1)) * scale);
                    value = *reinterpret_cast<const std::uint32_t*>(&b01);
                }
                a.out[task * (Width / 2) + pair] = value;
            }
        }
    }
}

template <int Width, int Warps, bool Ragged>
__global__ __launch_bounds__(Warps * 32) void lookup_bf16_kernel(const __grid_constant__ Arguments a) {
    constexpr std::uint64_t row_bytes = Width * sizeof(std::uint16_t);
    constexpr int quads               = Width / 4; // 32 for W=128, 40 for W=160.
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto tasks = std::int64_t(a.tokens) * a.batch * kHeads;
    for (std::int64_t task = std::int64_t(blockIdx.x) * Warps + warp; task < tasks;
         task += std::int64_t(gridDim.x) * Warps) {
        int owner         = -1;
        std::uint32_t row = 0;
        resolve_owner<Ragged, true>(a, task, lane, owner, row);
        const uint2* src = nullptr;
        if (owner >= 0) {
            const auto& shard = a.shards[owner];
            const auto local  = std::uint64_t(row - shard.begin);
            src = reinterpret_cast<const uint2*>(shard.pages + local * row_bytes);
        }
        auto* dst = reinterpret_cast<uint2*>(a.out) + task * quads;
        for (int q = lane; q < quads; q += 32) {
            dst[q] = src ? src[q] : uint2{0, 0};
        }
    }
}

template <int Width, bool Ragged>
void launch_lookup(const Arguments& a, LookupFormat format, CudaExecutionView execution) {
    const auto columns = std::int64_t(a.tokens) * a.batch;
    const auto tasks   = columns * kHeads;
    if (format == LookupFormat::Nf4PagedG16) {
        if constexpr (NINFER_TARGET_SPARK && Width == 128) {
            const auto launch = [&]<int Warps, bool HeadMajor = false>() {
                const int blocks = int(std::min(
                    (tasks + Warps - 1) / Warps,
                    std::int64_t(execution.multiprocessor_count()) * 16));
                lookup_kernel<Width, Warps, Ragged, true, HeadMajor>
                    <<<blocks, Warps * 32, 0, execution.stream()>>>(a);
            };
            // Spread smaller gathers across SMs and keep more warps resident when
            // the large gather reaches the CTA cap.
            if (columns <= 8)
                launch.template operator()<1>();
            else if (columns < 1024)
                launch.template operator()<4>();
            else {
                constexpr int kWarps = 8;
                const int blocks     = int(std::min((tasks + kWarps * 4 - 1) / (kWarps * 4),
                                                std::int64_t(execution.multiprocessor_count()) * 16));
                lookup_quad_kernel<kWarps, Ragged, true><<<blocks, kWarps * 32, 0, execution.stream()>>>(a);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (columns <= 8) {
            lookup_kernel<Width, 1, Ragged><<<int(tasks), 32, 0, execution.stream()>>>(a);
        } else {
            const int blocks = int(
                std::min((tasks + 7) / 8, std::int64_t(execution.multiprocessor_count()) * 16));
            lookup_kernel<Width, 8, Ragged><<<blocks, 256, 0, execution.stream()>>>(a);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto launch_generic = [&](auto dispatch_fn) {
        if constexpr (NINFER_TARGET_SPARK) {
            if (columns <= 8) {
                const int blocks = int(
                    std::min(tasks, std::int64_t(execution.multiprocessor_count()) * 16));
                dispatch_fn.template operator()<1>(blocks);
            } else if (columns < 1024) {
                const int blocks = int(std::min(
                    (tasks + 3) / 4, std::int64_t(execution.multiprocessor_count()) * 16));
                dispatch_fn.template operator()<4>(blocks);
            } else {
                const int blocks = int(std::min(
                    (tasks + 7) / 8, std::int64_t(execution.multiprocessor_count()) * 16));
                dispatch_fn.template operator()<8>(blocks);
            }
        } else if (columns <= 8) {
            dispatch_fn.template operator()<1>(int(tasks));
        } else {
            const int blocks = int(
                std::min((tasks + 7) / 8, std::int64_t(execution.multiprocessor_count()) * 16));
            dispatch_fn.template operator()<8>(blocks);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (format == LookupFormat::Q8PagedG32) {
        launch_generic([&]<int Warps>(int blocks) {
            lookup_q8_kernel<Width, Warps, Ragged>
                <<<blocks, Warps * 32, 0, execution.stream()>>>(a);
        });
    } else {
        launch_generic([&]<int Warps>(int blocks) {
            lookup_bf16_kernel<Width, Warps, Ragged>
                <<<blocks, Warps * 32, 0, execution.stream()>>>(a);
        });
    }
}

template <bool Ragged>
void execute_lookup(const Tensor& ids, const Tensor& valid, const NgramTokenTailView& before,
                    const NgramHashParameters& hash, int eos,
                    std::span<const PleEmbeddingShard> shards, Tensor& out,
                    CudaExecutionView execution, const RaggedSequenceView* ragged = nullptr) {
    require(out.ne[0] == kHeads * 128 || out.ne[0] == kHeads * 160, "unsupported embedding width");
    const auto format = resolve_lookup_format(shards);
    if (out.ne[0] == kHeads * 128)
        launch_lookup<128, Ragged>(
            arguments<128>(ids, valid, before, hash, eos, shards, format, out, execution, ragged),
            format, execution);
    else
        launch_lookup<160, Ragged>(
            arguments<160>(ids, valid, before, hash, eos, shards, format, out, execution, ragged),
            format, execution);
}
} // namespace

void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleEmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution) {
    execute_lookup<false>(token_ids, valid_columns, before, hash, eos, shards, embedding,
                          execution);
}

void ngram_embedding_lookup(const Tensor& token_ids, const RaggedSequenceView& ragged,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const PleEmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution) {
    const auto device = execution.device();
    operand::ragged_sequence(ragged, kOp, device);
    const int n = ragged.total_tokens(), rows = ragged.num_seqs();
    operand::tensor(token_ids, DType::I32, {n}, 4, kOp, "token IDs", device);
    require(embedding.ne[0] == kHeads * 128 || embedding.ne[0] == kHeads * 160,
            "unsupported embedding width");
    operand::tensor(embedding, DType::BF16, {embedding.ne[0], n}, 16, kOp, "embedding", device);
    const auto destination = operand::range(embedding, kOp);
    for (const auto* input : {&ragged.cu_seqlens, &ragged.seq_lengths, &ragged.token_to_seq})
        operand::disjoint(destination, operand::range(*input, kOp), kOp);
    const auto ids = token_ids.view({n, 1});
    if (rows == 1) {
        auto out = embedding.view({embedding.ne[0], n, 1});
        ngram_embedding_lookup(ids, ragged.seq_lengths, before, hash, eos, shards, out, execution);
        return;
    }
    execute_lookup<true>(ids, ragged.seq_lengths, before, hash, eos, shards, embedding, execution,
                         &ragged);
}

} // namespace ninfer::ops
