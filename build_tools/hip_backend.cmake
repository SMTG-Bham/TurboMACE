# Do not discover or link any AMD dependency in an ordinary CPU/CUDA/Metal build.
if(NOT TURBOMACE_HIP)
  return()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "turbomace: TURBOMACE_HIP currently requires Linux; native Windows HIP is not supported")
endif()
if(NOT CMAKE_HIP_ARCHITECTURES)
  message(FATAL_ERROR
    "turbomace: set CMAKE_HIP_ARCHITECTURES to explicit gfx targets for the experimental HIP build")
endif()
# Require one literal processor per list entry. Leave processor support and
# feature combinations (including generic gfx families) to the HIP compiler.
foreach(target IN LISTS CMAKE_HIP_ARCHITECTURES)
  if(NOT target MATCHES "^gfx[0-9][a-z0-9-]*(:[a-z0-9_]+[+-])*$")
    message(FATAL_ERROR
      "turbomace: set CMAKE_HIP_ARCHITECTURES to explicit gfx targets. Invalid entry '${target}'")
  endif()
endforeach()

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
  "${PROJECT_SOURCE_DIR}/cpp/include/turbomace/cuda_md.hpp"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_transpile.py"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_generic_ops.py"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_graph_adapter.py"
  "${PROJECT_SOURCE_DIR}/build_tools/hip_reduction_adapter.py")
execute_process(COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/build_tools/hip_transpile.py"
  --root "${PROJECT_SOURCE_DIR}" --output "${TM_HIP_GENERATED}"
  COMMAND_ERROR_IS_FATAL ANY)
set(TM_HIP_SOURCES "${TM_HIP_GENERATED}/hip_neighbors.hip" "${TM_HIP_GENERATED}/hip_md.hip")
foreach(stage engine plan graph offload node_ops radial conv symcon polar)
  list(APPEND TM_HIP_SOURCES "${TM_HIP_GENERATED}/hip_${stage}.hip"
                             "${TM_HIP_GENERATED}/hip_${stage}_f32.hip")
endforeach()

# Both HIP feature precisions use the same double host-side RadialOp. Its table
# preparation must be compiled by CXX so GNU hosts share _core's libgomp runtime;
# AMD Clang's -fopenmp=libgomp accepts the flag but can leave pragmas serial.
# An object target puts preparation and its BLAS helpers in the same archive.
add_library(turbomace_hip_host_tables OBJECT "${PROJECT_SOURCE_DIR}/cpp/src/cpu/radial_prepare.cpp")
set_target_properties(turbomace_hip_host_tables PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
target_include_directories(turbomace_hip_host_tables PRIVATE "${PROJECT_SOURCE_DIR}/cpp/include")
target_compile_options(turbomace_hip_host_tables PRIVATE -O3)
target_compile_definitions(turbomace_hip_host_tables PRIVATE TM_HIP_HOST_TABLES)
target_link_libraries(turbomace_hip_host_tables PUBLIC BLAS::BLAS ${CMAKE_DL_LIBS})
if(TURBOMACE_OPENMP AND OpenMP_CXX_FOUND)
  target_compile_definitions(turbomace_hip_host_tables PRIVATE TM_RADIAL_TABLE_OPENMP)
  target_link_libraries(turbomace_hip_host_tables PUBLIC OpenMP::OpenMP_CXX)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Match the shared inline host definitions in the existing Clang HIP path.
    target_compile_definitions(turbomace_hip_host_tables PRIVATE TURBOMACE_OPENMP)
  endif()
endif()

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
# ${CMAKE_DL_LIBS}: blas.cpp finds the BLAS library at run time with dladdr/dlsym
target_link_libraries(turbomace_hip PUBLIC hip::host roc::hipblas BLAS::BLAS ${CMAKE_DL_LIBS}
  PRIVATE roc::rocprim turbomace_hip_host_tables)
if(TURBOMACE_OPENMP AND OpenMP_CXX_FOUND AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_definitions(turbomace_hip PRIVATE TURBOMACE_OPENMP)
  target_compile_options(turbomace_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fopenmp>)
  target_link_libraries(turbomace_hip PUBLIC OpenMP::OpenMP_CXX)
endif()
if(TURBOMACE_OPENMP AND OpenMP_CXX_FOUND)
  message(STATUS "turbomace: HIP spline preparation uses the ${CMAKE_CXX_COMPILER_ID} host OpenMP runtime")
else()
  message(STATUS "turbomace: HIP spline preparation is serial (host OpenMP disabled or unavailable)")
endif()

nanobind_add_module(_hip NB_STATIC NB_DOMAIN turbomace_hip
  "${PROJECT_SOURCE_DIR}/cpp/bindings/hip_binding.cpp"
  "${PROJECT_SOURCE_DIR}/cpp/bindings/hip_engine_binding.cpp")
target_include_directories(_hip PRIVATE "${TM_HIP_GENERATED}" "${PROJECT_SOURCE_DIR}/cpp/include")
target_link_libraries(_hip PRIVATE turbomace_hip)
string(REPLACE ";" "," TM_HIP_TARGETS "${CMAKE_HIP_ARCHITECTURES}")
set_property(SOURCE "${TM_HIP_GENERATED}/hip_engine.hip" "${TM_HIP_GENERATED}/hip_engine_f32.hip"
             "${PROJECT_SOURCE_DIR}/cpp/src/hip/hip_runtime.hip"
             APPEND PROPERTY COMPILE_DEFINITIONS TM_HIP_TARGETS="${TM_HIP_TARGETS}")
target_compile_definitions(_hip PRIVATE TM_HIP_TARGETS="${TM_HIP_TARGETS}")
install(TARGETS _hip LIBRARY DESTINATION turbomace)
message(STATUS "turbomace: experimental generic HIP inference enabled (${TM_HIP_TARGETS}); qualified targets are listed in docs/accuracy.md")
