// Modified in 2026 by Qwen4 GB10 contributors.
#include "models/qwen4/execution/gdn.h"
#include "models/qwen4/execution/dense_nvfp4.h"
#include "models/qwen4/execution/workspace.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_conv.h"
#include "ninfer/ops/gdn_prefill_v2.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/linear_split.h"
#include "ops/linear/dense_nvfp4/gemm.h"
#include "ops/linear/dense_nvfp4/w4a16.h"
#include "ops/linear_attention/gated_delta_net/input_conv/w4a16/launch.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <span>
#include <array>
#include "core/device.h"
#include <vector>

namespace ninfer::models::qwen4::execution {
namespace {

void* field_base(const StateFieldView& view) {
    return static_cast<std::byte*>(view.records.storage.data) + view.field.tensor.region.offset;
}

const std::int64_t* field_offsets(const StateFieldView& view) {
    return static_cast<const std::int64_t*>(view.records.byte_offsets.data);
}

std::size_t tensor_bytes(const Tensor& t) {
    const std::size_t elements = std::size_t(t.ne[0]) * t.ne[1] * t.ne[2] * t.ne[3];
    return elements * (t.dtype == DType::FP32 ? 4 : 2);
}

// Fills the fused-prefill operands for the current layer. Returns false when the fused path
// does not apply (geometry, packed multi-segment batches, short calls, alignment).
bool prefill_v2_operands(const GdnConfig& c, const GdnParameters& p, const workspace::GdnBuffers& b,
                         const BatchView& batch, const LinearAttentionStateView& states,
                         std::uint32_t layer, const SequenceState* sequence,
                         const PackedPrefillState* packed, float epsilon, std::int32_t m,
                         ops::GdnPrefillV2Operands& o) {
    if (!ops::gdn_prefill_v2_enabled()) return false;
    if (c.key_heads != 16 || c.value_heads != 32 || c.key_dim != 128 || c.value_dim != 128 ||
        c.conv_width != 4)
        return false;
    if (m < 64) return false;
    if (b.qkv.dtype != DType::BF16 || b.z.dtype != DType::BF16 ||
        p.convolution.dtype != DType::BF16 || p.norm.dtype != DType::BF16)
        return false;
    o.qkv         = b.qkv.data;
    o.z           = b.z.data;
    o.conv_weight = p.convolution.data;
    o.g           = static_cast<const float*>(b.g.data);
    o.beta        = static_cast<const float*>(b.beta.data);
    o.norm_weight = p.norm.data;
    o.eps         = epsilon;
    o.gate        = c.output_gate_type == GdnOutputGate::Sigmoid ? ops::GatedRmsNormGate::Sigmoid
                                                                 : ops::GatedRmsNormGate::SiLU;
    o.tokens      = m;
    if (packed) {
        if (packed->ragged.num_seqs() != 1) return false;
        const auto before = states.layer_view(layer, batch.source_offsets);
        const auto after  = states.layer_view(layer, batch.destination_offsets);
        if (before.conv.field.tensor.dtype != DType::BF16) return false;
        o.conv_in          = field_base(before.conv);
        o.conv_in_offset   = field_offsets(before.conv);
        o.conv_out         = field_base(after.conv);
        o.conv_out_offset  = field_offsets(after.conv);
        o.state_in         = field_base(before.recurrent);
        o.state_in_offset  = field_offsets(before.recurrent);
        o.state_out        = field_base(after.recurrent);
        o.state_out_offset = field_offsets(after.recurrent);
        o.state_dtype      = before.recurrent.field.tensor.dtype;
        if (after.recurrent.field.tensor.dtype != o.state_dtype) return false;
    } else {
        const auto before  = states.conv_tensor(layer, sequence->source);
        const auto after   = states.conv_tensor(layer, sequence->destination);
        const auto initial = states.recurrent_tensor(layer, sequence->source);
        const auto final   = states.recurrent_tensor(layer, sequence->destination);
        if (before.dtype != DType::BF16 || initial.dtype != final.dtype) return false;
        o.conv_in     = before.data;
        o.conv_out    = after.data;
        o.state_in    = initial.data;
        o.state_out   = final.data;
        o.state_dtype = initial.dtype;
    }
    if (ops::gdn_prefill_v2_scratch_bytes(m) > tensor_bytes(b.recurrent)) return false;
    return ops::gdn_prefill_v2_supported(o);
}

bool run_prefill_v2(const ops::GdnPrefillV2Operands& o, const GdnParameters& p,
                    const workspace::GdnBuffers& b, std::int32_t m, Tensor& output,
                    MemoryArena& arena, CudaExecutionView cuda) {
    // The fused path never materializes the BF16 recurrence output; its buffer holds the
    // per-chunk control packets and the FP8 amax exchange instead.
    void* scratch = b.recurrent.data;
    return ops::gated_rmsnorm_linear_prequantized(
        m, p.output.weight, output, p.output.policy, arena, cuda,
        [&](std::uint8_t* codes, float* scales) {
            ops::gdn_prefill_v2(o, scratch, codes, scales, cuda.stream());
        });
}

// W4A4 input projection whose epilogue writes qkv / z as FP8 E4M3 with one scale per 128
// channels (codes in the storage of the BF16 buffers), read by the FP8 path of the fused prefill.
// With `control`, the control panel rides along as BF16 rows and gives g / beta.
bool run_prefill_v2_fp8(const Tensor& input, const ops::Nvfp4Activation* planes, bool control,
                        ops::GdnPrefillV2Operands o, const GdnParameters& p,
                        const workspace::GdnBuffers& b, std::int32_t m, Tensor& output,
                        MemoryArena& arena, CudaExecutionView cuda) {
    namespace nvfp4     = ops::detail::dense_nvfp4;
    auto scope          = arena.scope();
    const auto qkv_rows = b.qkv.ne[0], z_rows = b.z.ne[0];
    auto scales         = arena.alloc(DType::FP32, {(qkv_rows + z_rows) / 128, m});
    auto* qkv_scale     = static_cast<float*>(scales.data);
    auto* z_scale       = qkv_scale + std::size_t(qkv_rows / 128) * m;
    constexpr int panel = nvfp4::kPanelRows;
    const auto rows     = control ? arena.alloc(DType::BF16, {panel, m}) : Tensor{};
    const std::array outputs{nvfp4::SegmentOutput{b.qkv.data, qkv_scale, qkv_rows},
                             nvfp4::SegmentOutput{b.z.data, z_scale, z_rows},
                             nvfp4::SegmentOutput{rows.data, nullptr, panel}};
    {
        auto scratch = arena.scope();
        nvfp4::project_fp8(input, control ? *p.prefill_input_control : *p.prefill_input,
                           std::span(outputs).first(control ? 3 : 2), arena, cuda.stream(),
                           planes);
    }
    if (control) ops::gdn_control_from_rows(rows, p.a_log, p.dt_bias, {b.g, b.beta}, cuda);
    o.qkv_scale = qkv_scale;
    o.z_scale   = z_scale;
    return run_prefill_v2(o, p, b, m, output, arena, cuda);
}

// Decode and verify: the dense NVFP4 panels (W4A16) while M fits its range, else the FP8 parent.
void input_conv_control(const GdnParameters& p, std::int32_t m, const Tensor& x,
                        const Tensor& conv, ConstStateFieldView source,
                        ops::GdnConvDestination destination, const Tensor& valid,
                        ops::GdnConvOutputs out, ops::GdnConvControl control, MemoryArena& arena,
                        CudaExecutionView cuda) {
    if (p.prefill_input && ops::detail::dense_w4a16::admits(*p.prefill_input, m))
        ops::gdn_input_proj_conv_control_w4a16(x, p.input, *p.prefill_input, conv, source,
                                               destination, valid, out, control, arena, cuda);
    else
        ops::gdn_input_proj_conv_control(x, p.input, conv, source, destination, valid, out,
                                         control, arena, cuda);
}

} // namespace

void gdn(const Tensor& input, const GdnConfig& c, const GdnParameters& p, const BatchView& batch,
         const LinearAttentionStateView& states, std::uint32_t layer, const StateUpdate& update,
         float epsilon, Tensor& output, MemoryArena& arena, CudaExecutionView cuda,
         const ops::Nvfp4Activation* input_planes) {
    const auto kd = dimension(c.key_dim), vd = dimension(c.value_dim);
    const auto kh = dimension(c.key_heads), vh = dimension(c.value_heads);
    const auto kw = dimension(c.key_width()), vw = dimension(c.value_width());
    const float scale    = static_cast<float>(1.0 / std::sqrt(double(c.key_dim)));
    auto scope           = arena.scope();
    const auto m         = batch.tokens * batch.batch;
    const auto* sequence = std::get_if<SequenceState>(&update);
    const auto* packed   = std::get_if<PackedPrefillState>(&update);
    auto b               = workspace::gdn(arena, c, m, sequence_update(update));
    const auto gate_type = c.output_gate_type == GdnOutputGate::Sigmoid
                               ? ops::GatedRmsNormGate::Sigmoid
                               : ops::GatedRmsNormGate::SiLU;
    if (sequence || packed) {
        // Long chunks: the W4A4 input projection also emits the control rows (a, b).
        const bool control_rows = p.prefill_input_control && m >= dense_nvfp4::min_tokens();
        if (!control_rows) {
            auto scratch = arena.scope();
            ops::gdn_control_proj(input, p.control, p.a_log, p.dt_bias, {b.g, b.beta}, arena, cuda);
        }
        ops::GdnPrefillV2Operands fused{};
        const bool fused_ok = prefill_v2_operands(c, p, b, batch, states, layer, sequence, packed,
                                                  epsilon, m, fused);
        const bool w4a4     = p.prefill_input && m >= dense_nvfp4::min_tokens();
        if (w4a4 && fused_ok &&
            run_prefill_v2_fp8(input, input_planes, control_rows, fused, p, b, m, output, arena,
                               cuda))
            return;
        {
            auto scratch = arena.scope();
            if (control_rows) {
                constexpr int panel = ops::detail::dense_nvfp4::kPanelRows;
                const auto rows     = arena.alloc(DType::BF16, {panel, m});
                const std::array outputs{b.qkv, b.z, rows};
                ops::detail::dense_nvfp4::project(input, *p.prefill_input_control, outputs, arena,
                                                  cuda.stream(), input_planes);
                ops::gdn_control_from_rows(rows, p.a_log, p.dt_bias, {b.g, b.beta}, cuda);
            } else {
                const std::array outputs{b.qkv, b.z};
                if (w4a4)
                    ops::detail::dense_nvfp4::project(input, *p.prefill_input, outputs, arena,
                                                      cuda.stream(), input_planes);
                else
                    ops::linear_split(input, p.input, outputs, arena, cuda);
            }
        }
        if (fused_ok && run_prefill_v2(fused, p, b, m, output, arena, cuda)) return;

        auto q         = b.query.view({kw, m});
        auto k         = b.key.view({kw, m});
        auto v         = b.value.view({vw, m});
        auto recurrent = b.recurrent.view({vd, vh, m});
        {
            auto scratch = arena.scope();
            if (packed) {
                const auto before = states.layer_view(layer, batch.source_offsets);
                const auto after  = states.layer_view(layer, batch.destination_offsets);
                ops::causal_conv1d_silu_split(b.qkv, p.convolution, packed->ragged, before.conv,
                                              after.conv, q, k, v, cuda);
                ops::gated_delta_net(b.query, b.key, b.value, b.g, b.beta, scale, true,
                                     packed->ragged, arena, before.recurrent, after.recurrent,
                                     recurrent, cuda);
            } else {
                auto before = states.conv_tensor(layer, sequence->source);
                auto after  = states.conv_tensor(layer, sequence->destination);
                ops::causal_conv1d_silu_split(b.qkv, p.convolution, before, after, q, k, v, cuda);
                auto initial = states.recurrent_tensor(layer, sequence->source);
                auto final   = states.recurrent_tensor(layer, sequence->destination);
                ops::gated_delta_net(b.query, b.key, b.value, b.g, b.beta, scale, true, arena,
                                     initial, final, recurrent, cuda);
            }
        }
        ops::gated_rmsnorm_linear(b.recurrent.view({vd, vh, m}), p.norm, b.z.view({vd, vh, m}),
                                  epsilon, gate_type, p.output.weight, output, p.output.policy,
                                  arena, cuda);
        return;
    } else if (const auto* record = std::get_if<VerifyRecords>(&update)) {
        auto state         = states.layer_view(layer, batch.source_offsets);
        const auto records = record->gdn.layer(layer, batch.batch);
        const auto t       = batch.tokens;
        auto q             = b.query.view({kd, kh, t, batch.batch});
        auto k             = b.key.view({kd, kh, t, batch.batch});
        auto v             = b.value.view({vd, vh, t, batch.batch});
        auto z             = b.z.view({vw, t, batch.batch});
        {
            auto scratch = arena.scope();
            input_conv_control(
                p, m, input.view({input.ne[0], t, batch.batch}), p.convolution, state.conv,
                records.conv, batch.valid_columns,
                {q.view({kw, t, batch.batch}), k.view({kw, t, batch.batch}),
                 v.view({vw, t, batch.batch}), z},
                {p.control, p.a_log, p.dt_bias, {b.g, b.beta}}, arena, cuda);
        }
        auto recurrent = b.recurrent.view({vd, vh, t, batch.batch});
        if (record->prior_columns.data) {
            const auto outer = static_cast<std::int32_t>(layer) * record->gdn.spec.record_capacity;
            const ops::GdnPriorCommit prior{record->prior_columns,
                                            record->prior_keys.slice(3, outer, batch.batch),
                                            record->prior_alphas.slice(2, outer, batch.batch),
                                            state.recurrent};
            ops::gated_delta_net_replay_record(
                q, k, v, b.g.view({vh, t, batch.batch}), b.beta.view({vh, t, batch.batch}), scale,
                state.recurrent, batch.valid_columns, records.recurrence, recurrent, prior, cuda);
        } else {
            ops::gated_delta_net_replay_record(
                q, k, v, b.g.view({vh, t, batch.batch}), b.beta.view({vh, t, batch.batch}), scale,
                state.recurrent, batch.valid_columns, records.recurrence, recurrent, cuda);
        }
    } else {
        auto before = states.layer_view(layer, batch.source_offsets);
        auto after  = states.layer_view(layer, batch.destination_offsets);
        auto q      = b.query.view({kd, kh, 1, batch.batch});
        auto k      = b.key.view({kd, kh, 1, batch.batch});
        auto v      = b.value.view({vd, vh, 1, batch.batch});
        auto z      = b.z.view({vw, 1, batch.batch});
        {
            auto scratch = arena.scope();
            input_conv_control(
                p, m, input.view({input.ne[0], 1, batch.batch}), p.convolution, before.conv,
                after.conv, batch.valid_columns,
                {q.view({kw, 1, batch.batch}), k.view({kw, 1, batch.batch}),
                 v.view({vw, 1, batch.batch}), z},
                {p.control, p.a_log, p.dt_bias, {b.g, b.beta}}, arena, cuda);
        }
        auto recurrent = b.recurrent.view({vd, vh, 1, batch.batch});
        ops::gated_delta_net_batch_update(
            q, k, v, b.g.view({vh, 1, batch.batch}), b.beta.view({vh, 1, batch.batch}), scale, true,
            before.recurrent, after.recurrent, batch.valid_columns, recurrent, cuda);
    }
    ops::gated_rmsnorm_linear(b.recurrent.view({vd, vh, m}), p.norm, b.z.view({vd, vh, m}), epsilon,
                              gate_type, p.output.weight, output, p.output.policy, arena, cuda);
}

} // namespace ninfer::models::qwen4::execution
