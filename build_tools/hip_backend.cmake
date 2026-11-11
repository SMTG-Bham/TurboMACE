# Do not discover or link any AMD dependency in an ordinary CPU/CUDA/Metal build.
if(NOT TURBOMACE_HIP)
  return()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "turbomace: TURBOMACE_HIP currently requires Linux; native Windows HIP is not supported")
endif()
if(NOT CMAKE_HIP_ARCHITECTURES OR "native" IN_LIST CMAKE_HIP_ARCHITECTURES)
  message(FATAL_ERROR
    "turbomace: set CMAKE_HIP_ARCHITECTURES to explicit gfx targets for the experimental HIP build")
endif()

enable_language(HIP)
if(NOT CMAKE_HIP_COMPILER_ID STREQUAL "Clang")
  message(FATAL_ERROR "turbomace: TURBOMACE_HIP requires the AMD HIP-Clang compiler")
endif()
if(DEFINED CMAKE_HIP_PLATFORM AND NOT CMAKE_HIP_PLATFORM STREQUAL "amd")
  message(FATAL_ERROR "turbomace: TURBOMACE_HIP targets AMD GPUs only")
endif()
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
find_package(hipcub CONFIG REQUIRED)

# Generate a backend-specific view of our generic CUDA algorithms. Checked
# structural rewrites remove NVIDIA-only assembly, JIT and replay. Canonical
# kernels stay in one source tree; the source manifest records every input hash.
set(TM_HIP_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/hip-generated")
file(GLOB TM_HIP_INPUTS CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/cpp/src/cuda/*.cu" "${PROJECT_SOURCE_DIR}/cpp/src/cuda/*.cuh")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${TM_HIP_INPUTS}
  "${PROJECT_SOURCE_DIR}/cpp/include/turbomace/cuda_engine.hpp"
  "${PROJECT_SOURCE_DIR}/cpp/include/turbomace/cuda_neighbors.hpp"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_transpile.py"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_generic_ops.py")
execute_process(COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/build_tools/hip_transpile.py"
  --root "${PROJECT_SOURCE_DIR}" --output "${TM_HIP_GENERATED}"
  COMMAND_ERROR_IS_FATAL ANY)
set(TM_HIP_SOURCES)
foreach(stage engine plan graph offload node_ops radial conv symcon)
  list(APPEND TM_HIP_SOURCES "${TM_HIP_GENERATED}/hip_${stage}.hip"
                             "${TM_HIP_GENERATED}/hip_${stage}_f32.hip")
endforeach()

# HIP compiler flags stay off nanobind and the existing CPU/CUDA targets.
add_library(turbomace_hip STATIC
  ${TM_HIP_SOURCES}
  "${PROJECT_SOURCE_DIR}/cpp/src/common/graph.cpp"
  "${PROJECT_SOURCE_DIR}/cpp/src/cpu/blas.cpp"
  "${PROJECT_SOURCE_DIR}/cpp/src/hip/hip_runtime.hip"
  "${PROJECT_SOURCE_DIR}/cpp/src/hip/hip_precision.hip"
  "${PROJECT_SOURCE_DIR}/cpp/src/hip/hip_precision_f32.hip")
set_target_properties(turbomace_hip PROPERTIES
  HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden)
target_include_directories(turbomace_hip PRIVATE "${TM_HIP_GENERATED}" "${PROJECT_SOURCE_DIR}/cpp/include"
  "${PROJECT_SOURCE_DIR}/cpp/src/hip" "${PROJECT_SOURCE_DIR}/cpp/src/cuda")
target_compile_options(turbomace_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>)
# hip::hipcub transitively links hip::device, which forces '-x hip' onto ordinary
# C++ sources in some ROCm releases. CMake already owns the HIP language here;
# consume the header-only interfaces without that compiler-driver workaround.
target_include_directories(turbomace_hip PRIVATE $<TARGET_PROPERTY:hip::hipcub,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(turbomace_hip PUBLIC hip::host roc::hipblas BLAS::BLAS PRIVATE roc::rocprim)
if(OpenMP_CXX_FOUND AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_definitions(turbomace_hip PRIVATE TURBOMACE_OPENMP)
  target_compile_options(turbomace_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fopenmp>)
  target_link_libraries(turbomace_hip PUBLIC OpenMP::OpenMP_CXX)
endif()
# TODO(perf): threaded host table preparation with a GNU host compiler needs an
# explicitly matched OpenMP runtime. Do not load both libgomp and libomp into the
# same process. The HIP inference kernels themselves are unaffected.
if(OpenMP_CXX_FOUND AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(STATUS "turbomace: HIP host table preparation is serial with a GNU host compiler")
endif()

nanobind_add_module(_hip NB_STATIC NB_DOMAIN turbomace_hip
  "${PROJECT_SOURCE_DIR}/cpp/bindings/hip_binding.cpp"
  "${PROJECT_SOURCE_DIR}/cpp/bindings/hip_engine_binding.cpp")
target_include_directories(_hip PRIVATE "${TM_HIP_GENERATED}" "${PROJECT_SOURCE_DIR}/cpp/include")
target_link_libraries(_hip PRIVATE turbomace_hip)
string(REPLACE ";" "," TM_HIP_TARGETS "${CMAKE_HIP_ARCHITECTURES}")
target_compile_definitions(_hip PRIVATE TM_HIP_TARGETS="${TM_HIP_TARGETS}")
install(TARGETS _hip LIBRARY DESTINATION turbomace)
message(STATUS "turbomace: experimental generic HIP inference enabled (${TM_HIP_TARGETS}); qualified targets are listed in docs/accuracy.md")
