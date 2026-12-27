// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include "models/qwen4/execution/profile.h"
#include "models/qwen4/model.h"
#include "models/common/moe/execution.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/langfix.h"
#include "ops/linear/dense_nvfp4/weight.h"

#include <optional>

namespace ninfer::models::qwen4::execution {
using LinearParameters = ops::SingleProjectionWeight;

struct HcParameters {
    Tensor norm;
    ops::HcMixWeights mix;
};

struct FinalHcParameters {
    Tensor norm;
    ops::HcFinalMixWeights mix;
};

struct GdnParameters {
    ops::ProjectionWeights input, control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
    // NVFP4 panels of `input` (dense_nvfp4.h): W4A4 for long prefill chunks, W4A16 for decode.
    std::optional<ops::detail::dense_nvfp4::PanelWeight> prefill_input;
    // The same panels followed by one panel of the control rows (a, b, then zero rows), so the
    // long-prefill W4A4 GEMM also projects the control from the shared activation planes.
    std::optional<ops::detail::dense_nvfp4::PanelWeight> prefill_input_control;
};

struct SplitQsaProjection {
    LinearParameters query_gate, kv_index;
};

struct QsaParameters {
    std::variant<SplitQsaProjection, LinearParameters> input;
    ops::QsaPrepareParameters prepare;
    LinearParameters output;
    // NVFP4 panels of the fused `input` (dense_nvfp4.h), as for GdnParameters.
    std::optional<ops::detail::dense_nvfp4::PanelWeight> prefill_input;
    // NVFP4 panels of `output`: W4A4 for long prefill chunks only.
    std::optional<ops::detail::dense_nvfp4::PanelWeight> prefill_output;
};

struct QsaHistoryParameters {
    LinearParameters input;
    ops::QsaKvPrepareParameters prepare;
};

struct MtpHistoryParameters {
    ops::HcFinalMixWeights mix;
    QsaHistoryParameters attention;
};

struct BlockParameters {
    HcParameters attention_hc, ffn_hc;
    std::variant<GdnParameters, QsaParameters> mixer;
    std::variant<ops::SwiGLUWeights, moe::Parameters> ffn;
};

struct PleParameters {
    LinearParameters projection;
    ops::PleGateParameters gate;
    Tensor convolution;
    std::optional<Weight> prefill_projection; // Spark FP8 copy: long prefill chunks, decode
};

struct TextParameters {
    Weight embedding;
    LinearParameters head;
    std::optional<Weight> head_q6; // DGX Spark 6-bit copy for blocks of few columns
    // Language-conditional logit correction applied to every target head output (NINFER_LANGFIX).
    std::optional<ops::LangfixTables> langfix;
    FinalHcParameters final_hc;
    std::vector<BlockParameters> layers;
    std::optional<PleParameters> ple;
};

struct MtpParameters {
    Weight embedding;
    LinearParameters head, fc_embedding, fc_hidden;
    Tensor embedding_norm, hidden_norm;
    BlockParameters layer;
    FinalHcParameters final_hc;
    MtpHistoryParameters history;
};

struct DynamicConvParameters {
    Tensor base;
    LinearParameters projection;
    std::optional<Weight> projection_q4; // Q4 copy for proposal blocks of few columns (DGX Spark)
};

struct DraftLayerParameters {
    Tensor input_norm, post_attention_norm, query_norm, key_norm;
    LinearParameters query_key_value, output, gate_up, down;
    Weight context_key, context_value;
    DynamicConvParameters attention_conv, mlp_conv;
    // Q4 copies of the projections for proposal blocks of few columns (DGX Spark).
    std::optional<Weight> query_key_value_q4, output_q4, gate_up_q4, down_q4;
};

struct DraftParameters {
    Weight embedding;
    LinearParameters feature_projection, head, selector;
    Tensor context_norm, final_norm;
    Weight predecessor_codebook, successor_codebook;
    std::vector<DraftLayerParameters> layers;
    Tensor token_ids{}; // reduced proposal head: global id of each head row (empty = full head)
    std::optional<Weight> feature_projection_q4; // Q4 copy for decode commits (DGX Spark)
};

class Parameters {
public:
    explicit Parameters(const ModelShard&, std::shared_ptr<const ModelProfile>);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    const ModelShard& model;
    const std::shared_ptr<const ModelProfile> profile;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<DraftParameters> draft;
    std::optional<qwen::VisionParameters> vision;
};
} // namespace ninfer::models::qwen4::execution
