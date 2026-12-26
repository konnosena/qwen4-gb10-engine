# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Qwen4 GB10 contributors
# Called from the model layer: these live in ninfer_ops itself.
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/convert.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemm.cu"
)
target_sources(ninfer_ops_non_rdc PRIVATE "${CMAKE_CURRENT_LIST_DIR}/w4a16.cu")
