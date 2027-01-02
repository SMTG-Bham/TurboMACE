# Native dispersion is built into TurboMACE; no Python Vanderfast dependency.
set(VANDERFAST_VERSION "1.1.2-turbomace")
set(VANDERFAST_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${VANDERFAST_GENERATED}/vanderfast")
foreach(model d3 d4)
  set(blob "${CMAKE_CURRENT_SOURCE_DIR}/data/${model}_reference.bin")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${blob}")
  file(SHA256 "${blob}" hash)
  if(model STREQUAL "d3")
    set(VANDERFAST_REFERENCE_SHA256 "${hash}")
  else()
    set(VANDERFAST_D4_REFERENCE_SHA256 "${hash}")
  endif()
  add_custom_command(
    OUTPUT "${VANDERFAST_GENERATED}/embedded_${model}.cpp"
    COMMAND "${CMAKE_COMMAND}" -DINPUT=${blob}
      -DOUTPUT=${VANDERFAST_GENERATED}/embedded_${model}.cpp
      -DSYMBOL=${model}_reference_blob -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedBinary.cmake"
    DEPENDS "${blob}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedBinary.cmake"
    VERBATIM)
endforeach()
set(VANDERFAST_CUDA_HOST_COMPILER "${CMAKE_CUDA_HOST_COMPILER}")
set(VANDERFAST_CUDA_ARCHITECTURES_RESOLVED "${CMAKE_CUDA_ARCHITECTURES}")
set(VANDERFAST_CUDA_FMAD_VALUE 1)
configure_file(cmake/build_info.hpp.in "${VANDERFAST_GENERATED}/vanderfast/build_info.hpp" @ONLY)
file(GLOB host_sources CONFIGURE_DEPENDS src/core/*.cpp src/host/*.cpp)
# The embedded reference data is compiled once and shared by every host target: listing the generated
# sources in several targets makes parallel Makefile builds run the generator concurrently (a race on
# the same output file).
add_library(turbomace_dispersion_data OBJECT
  "${VANDERFAST_GENERATED}/embedded_d3.cpp" "${VANDERFAST_GENERATED}/embedded_d4.cpp")
set_target_properties(turbomace_dispersion_data PROPERTIES CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
# Host part (no CUDA): reference data, setup, and the OpenMP float64 contexts. Built once per CPU
# module: baseline for _core, and with -march=x86-64-v3/v4 for _core_v3/_core_v4 (hardware FMA and
# AVX2 make the pair and neighbour passes 1.7-3x faster than the baseline build).
function(turbomace_dispersion_host target)
  add_library(${target} STATIC ${host_sources} host_bridge.cpp $<TARGET_OBJECTS:turbomace_dispersion_data>)
  target_include_directories(${target} PUBLIC include ../include PRIVATE src "${VANDERFAST_GENERATED}")
  set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  # NaN/Inf handling and the EEQ residual checks require IEEE arithmetic.
  target_compile_options(${target} PRIVATE -O3 -fno-fast-math ${ARGN})
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${target} PUBLIC OpenMP::OpenMP_CXX)
  endif()
endfunction()
turbomace_dispersion_host(turbomace_dispersion_host ${TM_CORE_ISA_FLAGS})
if(TURBOMACE_NATIVE AND TURBOMACE_LAMMPS_LIB)
  turbomace_dispersion_host(turbomace_dispersion_host_lammps ${TM_BASE_ISA_FLAGS})
endif()
foreach(isa v3 v4)
  if(TARGET _core_${isa})
    turbomace_dispersion_host(turbomace_dispersion_host_${isa} -march=x86-64-${isa} -mprefer-vector-width=256)
  endif()
endforeach()
message(STATUS "turbomace: integrated D3/D4 host dispersion enabled")

if(TM_WITH_CUDA)
  file(GLOB cuda_sources CONFIGURE_DEPENDS src/cuda/*.cu)
  add_library(turbomace_dispersion STATIC ${cuda_sources} bridge.cu batch.cu)
  target_include_directories(turbomace_dispersion PUBLIC include ../include
    PRIVATE src "${VANDERFAST_GENERATED}")
  set_target_properties(turbomace_dispersion PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    CUDA_RUNTIME_LIBRARY Shared CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(turbomace_dispersion PUBLIC CUDA::cudart turbomace_dispersion_host)
  # CUB in a private namespace, as the engine's turbomace_cuda (alias in src/cuda/cub_primitives.cu)
  target_compile_definitions(turbomace_dispersion PRIVATE CUB_WRAPPED_NAMESPACE=turbomace_cub)
  target_compile_options(turbomace_dispersion PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -fno-fast-math>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --prec-div=true --prec-sqrt=true --ftz=false --fmad=true -Xcompiler=-fno-fast-math>)
  message(STATUS "turbomace: integrated D3/D4 CUDA dispersion enabled")
endif()

option(TURBOMACE_BUILD_DISPERSION_TESTS "Build native CUDA dispersion qualification tests" OFF)
if(TURBOMACE_BUILD_DISPERSION_TESTS AND TM_WITH_CUDA)
  enable_testing()
  add_executable(turbomace_dispersion_device_test
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/cpp/test_dispersion_device.cpp")
  target_compile_features(turbomace_dispersion_device_test PRIVATE cxx_std_17)
  target_link_libraries(turbomace_dispersion_device_test PRIVATE turbomace_dispersion)
  add_test(NAME dispersion_device COMMAND turbomace_dispersion_device_test)
  set_tests_properties(dispersion_device PROPERTIES LABELS "cuda;dispersion" TIMEOUT 120)
endif()
