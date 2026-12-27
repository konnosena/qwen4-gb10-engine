# Modified in 2026 by Qwen4 GB10 contributors.
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/lookup.cu"
  "${CMAKE_CURRENT_LIST_DIR}/operands.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gate.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gate_conv.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection_fp8.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/conv.cu"
  "${CMAKE_CURRENT_LIST_DIR}/state_extract.cu")
