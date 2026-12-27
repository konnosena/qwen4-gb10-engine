# Modified in 2026 by Qwen4 GB10 contributors.
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/q6_dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n248320_k5120.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n1152_k1536.cpp"
)
if(NINFER_TARGET STREQUAL "dgx_spark")
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/dgx_spark/shapes/n248320_k2048.cu")
else()
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/rtx5090/shapes/n248320_k2048.cpp")
endif()
