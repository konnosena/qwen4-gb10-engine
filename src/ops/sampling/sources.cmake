# Modified in 2026 by Qwen4 GB10 contributors.
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/selection.cu"
  "${CMAKE_CURRENT_LIST_DIR}/decision.cu"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_path/entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_path/execute.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_path/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/token_counts.cu"
  "${CMAKE_CURRENT_LIST_DIR}/langfix.cu"
)

include("${CMAKE_CURRENT_LIST_DIR}/markov_head/sources.cmake")
