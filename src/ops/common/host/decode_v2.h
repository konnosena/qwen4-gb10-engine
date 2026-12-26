// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Qwen4 GB10 contributors
#pragma once

#include <cstdlib>

namespace ninfer::ops::common {

// Decode kernel generation switch: the v2 decode kernels and schedules are always selected.
inline bool decode_v2_enabled() { return true; }

} // namespace ninfer::ops::common
