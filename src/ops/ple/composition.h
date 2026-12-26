// Modified in 2026 by Qwen4 GB10 contributors.
#pragma once

#include "ninfer/ops/ple.h"

namespace ninfer::ops::detail::ple {

void gate_for_conv(const PleProjectionView&, const Tensor&, const PleGateParameters&,
                   const PleBatchView&, const PleConvRecordWindowView&, const Tensor&,
                   CudaExecutionView);

void conv_from_gate(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const PleBatchView&,
                    const ConstPleConvStateView&, const PleConvRecordWindowView&, Tensor&,
                    const PleConvNormOutput*, CudaExecutionView, bool gated_cta_shape = false);

} // namespace ninfer::ops::detail::ple
