# Used by both the CUDA build and the standalone syntax-check script.
if(NOT DEFINED TM_CUDA_MATH_OUTPUT)
  message(FATAL_ERROR "TM_CUDA_MATH_OUTPUT must name the generated header")
endif()
file(READ "${CMAKE_CURRENT_LIST_DIR}/../cpp/src/cuda/cuda_math.cuh" TM_CUDA_MATH_SOURCE)
configure_file("${CMAKE_CURRENT_LIST_DIR}/../cpp/src/cuda/cuda_math_source.hpp.in"
               "${TM_CUDA_MATH_OUTPUT}" @ONLY)
