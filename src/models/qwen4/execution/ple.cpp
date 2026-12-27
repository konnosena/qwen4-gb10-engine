// Modified in 2026 by Qwen4 GB10 contributors.
#include "models/qwen4/execution/ple.h"
#include "models/qwen4/execution/workspace.h"

#include <cstdint>
#include <cstdlib>

namespace ninfer::models::qwen4::execution {

void ple(const Tensor& embedding, const TextConfig& c, const PleParameters& p,
         const BatchView& batch, const ops::PleConvStateView& before,
         std::optional<ops::PleConvStateView> after, ops::PleConvRecordWindowView records,
         const HcParameters& next, Tensor& residual, Tensor& normalized, MemoryArena& arena,
         CudaExecutionView cuda, const PackedPrefillState* packed) {
    const auto h = dimension(c.hidden), streams = dimension(c.hc.streams);
    const auto channels = dimension(c.residual_width());
    auto scope          = arena.scope();
    const auto t = batch.tokens, b = batch.batch, m = t * b;
    auto buffers = workspace::ple(arena, c, m, packed != nullptr);
    {
        auto scratch = arena.scope();
        const auto x = embedding.view({dimension(c.ple->embedding), m});
        // Long packed chunks: FP8 projection, its A8 scratch in the not yet used gated buffer.
        const bool fp8 = p.prefill_projection && packed && m >= 1024 &&
                         reinterpret_cast<std::uintptr_t>(buffers.gated.data) % 256 == 0 &&
                         ops::ple_projection_fp8_scratch_bytes(m) <= buffers.gated.bytes();
        if (fp8)
            ops::ple_projection_fp8(x, *p.prefill_projection, buffers.projection,
                                    buffers.gated.data, cuda);
        else if (p.prefill_projection && !packed && ops::ple_projection_fp8_decode_supported(m))
            ops::ple_projection_fp8_decode(x, *p.prefill_projection, buffers.projection, cuda);
        else
            ops::linear(x, p.projection.weight, buffers.projection, p.projection.policy, arena,
                        cuda);
    }
    const auto parent = buffers.projection.view({dimension(c.residual_width() + c.hidden), t, b});
    Tensor key(parent.data, parent.device, DType::BF16, {h, streams, t, b});
    key.nb[2]            = parent.nb[1];
    key.nb[3]            = parent.nb[2];
    const auto value     = parent.slice(0, channels, h);
    auto residual_view   = residual.view({h, streams, t, b});
    auto normalized_view = normalized.view({h, streams, t, b});
    if (packed) {
        if (!records.values.data)
            records = {buffers.records.view({channels, t, b}), batch.record_offsets};
        const auto values = records.values.view({channels, m});
        // One sequence: the gate keeps only its scale.
        constexpr bool compact = true;
        // The scales reuse the (then unused) gated buffer, so the planned arena is unchanged.
        const auto scales = compact ? Tensor(buffers.gated.data, buffers.gated.device, DType::FP32,
                                             {streams, t, b})
                                    : Tensor{};
        if (!compact ||
            !ops::ple_gate_conv_add_norm_compact(
                {key, value}, residual_view, p.gate, {batch.valid_columns}, records,
                p.convolution, packed->ragged, before, next.norm, p.gate.rms_epsilon,
                residual_view, normalized_view, scales, cuda)) {
            auto gated = buffers.gated.view({h, streams, t, b});
            ops::ple_gate({key, value}, residual_view, p.gate, {batch.valid_columns}, records,
                          gated, cuda);
            ops::ple_conv_add_norm(residual_view, gated, p.convolution, packed->ragged, before,
                                   values, next.norm, p.gate.rms_epsilon, residual_view,
                                   normalized_view, cuda);
        }
        ops::ple_state_extract(before, values, packed->ragged, *after, cuda);
        return;
    }
    const ops::PleConvNormOutput norm{next.norm, p.gate.rms_epsilon, normalized_view};
    const std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate> destination =
        after ? std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{
                    ops::PleConvStateUpdate{*after, batch.live_rows}}
              : std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{records};
    ops::ple_gate_conv_add({key, value}, residual_view, p.gate, p.convolution,
                           {batch.valid_columns}, before, destination, residual_view, &norm, arena,
                           cuda);
}

} // namespace ninfer::models::qwen4::execution
