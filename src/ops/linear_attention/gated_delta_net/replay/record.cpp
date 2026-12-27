// Modified in 2026 by Qwen4 GB10 contributors.
#include "ninfer/ops/gated_delta_net.h"
#include "ops/common/host/operands.h"
#include "ops/linear_attention/gated_delta_net/operands.h"
#include "ops/linear_attention/gated_delta_net/replay/launch.h"
#include <array>
#include <span>

namespace ninfer::ops {
namespace {
using detail::gated_delta_net::kStateDim;

void validate_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, ConstStateFieldView initial_state,
                            const Tensor& valid_columns, const Tensor& key_record,
                            const Tensor& delta_record, const Tensor& alpha_record,
                            const Tensor& out, Device device) {
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const std::int32_t qk_heads    = q.ne[1];
    const std::int32_t value_heads = v.ne[1];
    const std::int32_t width       = q.ne[2];
    const std::int32_t rows        = q.ne[3];
    const bool registered_heads    = (qk_heads == 16 && (value_heads == 48 || value_heads == 32)) ||
                                  (qk_heads == 8 && value_heads == 24);
    if (!registered_heads || width < 2 || width > 32 || rows <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry");
    }


    common::operand::tensor(q, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "q",
                            device);
    common::operand::tensor(k, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp, "k",
                            device);
    common::operand::tensor(v, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "v",
                            device);
    common::operand::tensor(g, DType::FP32, {value_heads, width, rows}, 4, kOp, "g", device);
    common::operand::tensor(beta, DType::FP32, {value_heads, width, rows}, 4, kOp, "beta", device);
    if (initial_state.field.layers != 1)
        throw std::invalid_argument("gated_delta_net_replay_record: select one state layer");
    const DType state_dtype = initial_state.field.tensor.dtype;
    if (!detail::gated_delta_net::is_supported_state_dtype(state_dtype))
        throw std::invalid_argument(
            "gated_delta_net_replay_record: initial state must be FP32 or BF16");
    common::operand::state_field(initial_state, state_dtype, {kStateDim, kStateDim, value_heads},
                                 16, kOp, "initial state", device);
    common::operand::shape(initial_state.records.byte_offsets, {rows, 1, 1, 1}, kOp,
                           "initial state byte offsets");
    if (valid_columns.data != nullptr) {
        common::operand::tensor(valid_columns, DType::I32, {rows}, 4, kOp, "valid columns", device);
    }
    common::operand::tensor(key_record, DType::BF16, {kStateDim, qk_heads, width, rows}, 8, kOp,
                            "key record", device);
    common::operand::tensor(delta_record, DType::FP32, {kStateDim, value_heads, width, rows}, 4,
                            kOp, "delta record", device);
    common::operand::tensor(alpha_record, DType::FP32, {value_heads, width, rows}, 4, kOp,
                            "alpha record", device);
    common::operand::tensor(out, DType::BF16, {kStateDim, value_heads, width, rows}, 2, kOp, "out",
                            device);
    detail::gated_delta_net::require_scale(scale, kOp);

    const std::array<const Tensor*, 11> tensors{&q,
                                                &k,
                                                &v,
                                                &g,
                                                &beta,
                                                &valid_columns,
                                                &initial_state.records.byte_offsets,
                                                &key_record,
                                                &delta_record,
                                                &alpha_record,
                                                &out};
    std::array<common::operand::Blocks, 11> ranges{};
    std::size_t count = 0;
    for (const Tensor* tensor : tensors) {
        if (tensor->data != nullptr) ranges[count++] = common::operand::blocks(*tensor, kOp);
    }
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (common::operand::overlaps(ranges[i], ranges[j]))
                throw std::invalid_argument("gated_delta_net_replay_record: tensors overlap");
}

} // namespace

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   GdnRecurrenceRecordView records, Tensor& out,
                                   CudaExecutionView execution) {
    const auto [key, delta, alpha] = ninfer::detail::GdnReplayRecordAccess::planes(records);
    validate_replay_record(q, k, v, g, beta, scale, initial_state, valid_columns, key, delta, alpha,
                           out, execution.device());
    detail::gated_delta_net::launch_recurrent_record(q, k, v, g, beta, scale, initial_state,
                                                     valid_columns, key, delta, alpha, out, {},
                                                     execution.stream());
}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   ConstStateFieldView initial_state, const Tensor& valid_columns,
                                   GdnRecurrenceRecordView records, Tensor& out,
                                   const GdnPriorCommit& prior, CudaExecutionView execution) {
    if (prior.columns.data == nullptr) {
        gated_delta_net_replay_record(q, k, v, g, beta, scale, initial_state, valid_columns,
                                      records, out, execution);
        return;
    }
    constexpr const char* kOp      = "gated_delta_net_replay_record";
    const auto [key, delta, alpha] = ninfer::detail::GdnReplayRecordAccess::planes(records);
    validate_replay_record(q, k, v, g, beta, scale, initial_state, valid_columns, key, delta, alpha,
                           out, execution.device());
    const auto device = execution.device();
    const std::int32_t rows = q.ne[3];
    common::operand::tensor(prior.columns, DType::I32, {rows}, 4, kOp, "prior columns", device);
    common::operand::tensor(prior.keys, DType::BF16, {kStateDim, q.ne[1], q.ne[2], rows}, 8, kOp,
                            "prior keys", device);
    common::operand::tensor(prior.alphas, DType::FP32, {v.ne[1], q.ne[2], rows}, 4, kOp,
                            "prior alphas", device);
    if (prior.state.records.storage.data != initial_state.records.storage.data ||
        prior.state.field.tensor.region.offset != initial_state.field.tensor.region.offset ||
        prior.state.records.byte_offsets.data != initial_state.records.byte_offsets.data)
        throw std::invalid_argument(std::string(kOp) + ": prior state must alias initial state");
    const std::array<const Tensor*, 3> priors{&prior.columns, &prior.keys, &prior.alphas};
    const std::array<const Tensor*, 9> others{&q,   &k,     &v,     &g,  &beta, &valid_columns,
                                              &key, &delta, &alpha};
    for (const Tensor* a : priors) {
        const auto range = common::operand::blocks(*a, kOp);
        for (const Tensor* b : others)
            if (b->data != nullptr && common::operand::overlaps(range, common::operand::blocks(*b, kOp)))
                throw std::invalid_argument(std::string(kOp) + ": prior tensors overlap");
        if (common::operand::overlaps(range, common::operand::blocks(out, kOp)))
            throw std::invalid_argument(std::string(kOp) + ": prior tensors overlap");
    }
    detail::gated_delta_net::launch_recurrent_record(
        q, k, v, g, beta, scale, initial_state, valid_columns, key, delta, alpha, out,
        {static_cast<const std::int32_t*>(prior.columns.data), prior.keys.data,
         static_cast<const float*>(prior.alphas.data),
         common::operand::state_field_base<std::byte>(prior.state)},
        execution.stream());
}

} // namespace ninfer::ops
