cmake_minimum_required(VERSION 3.24)
project(turbomace LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TURBOMACE_CUDA "AUTO" CACHE STRING "Build the CUDA backend (ON/OFF/AUTO)")
option(TURBOMACE_OPENMP "Use OpenMP on the CPU backend" ON)
option(TURBOMACE_NATIVE "Compile with -march=native (local builds only)" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------- python / nanobind
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# ---------------------------------------------------------------- core sources
file(GLOB TM_CPU_SOURCES CONFIGURE_DEPENDS cpp/src/*.cpp cpp/src/cpu/*.cpp)
nanobind_add_module(_core NB_STATIC cpp/bindings/module.cpp cpp/bindings/engine_f32_binding.cpp ${TM_CPU_SOURCES})
target_include_directories(_core PRIVATE cpp/include)
target_compile_options(_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-unknown-pragmas>)
if(TURBOMACE_NATIVE)
  target_compile_options(_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()

# ---------------------------------------------------------------- BLAS
if(APPLE)
  target_link_libraries(_core PRIVATE "-framework Accelerate")
  target_compile_definitions(_core PRIVATE TURBOMACE_ACCELERATE ACCELERATE_NEW_LAPACK)
else()
  set(BLA_VENDOR_SAVE ${BLA_VENDOR})
  find_package(BLAS REQUIRED)
  target_link_libraries(_core PRIVATE BLAS::BLAS)
endif()

# ---------------------------------------------------------------- OpenMP
if(TURBOMACE_OPENMP)
  if(APPLE AND DEFINED ENV{CONDA_PREFIX} AND NOT OpenMP_ROOT)
    set(OpenMP_ROOT $ENV{CONDA_PREFIX})
  endif()
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(_core PRIVATE TURBOMACE_OPENMP)
    message(STATUS "turbomace: OpenMP enabled")
  else()
    message(WARNING "turbomace: OpenMP not found, CPU backend will be single-threaded")
  endif()
endif()

# ---------------------------------------------------------------- CUDA
set(TM_WITH_CUDA OFF)
if(TURBOMACE_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    set(TM_WITH_CUDA ON)
  endif()
elseif(TURBOMACE_CUDA)
  set(TM_WITH_CUDA ON)
endif()

if(TM_WITH_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # set before enable_language (it installs a default)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # separate static library: keeps nanobind's host-only flags away from nvcc
  file(GLOB TM_CUDA_SOURCES CONFIGURE_DEPENDS cpp/src/cuda/*.cu)
  add_library(turbomace_cuda STATIC ${TM_CUDA_SOURCES})
  set_target_properties(turbomace_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
                        POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
  target_include_directories(turbomace_cuda PRIVATE cpp/include)
  target_compile_options(turbomace_cuda PRIVATE -O3 --expt-relaxed-constexpr -lineinfo)
  target_link_libraries(turbomace_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::nvrtc CUDA::cuda_driver)
  if(OpenMP_CXX_FOUND)
    # host helpers shared with the CPU backend must be compiled identically (ODR)
    target_compile_definitions(turbomace_cuda PRIVATE TURBOMACE_OPENMP)
    target_compile_options(turbomace_cuda PRIVATE -Xcompiler=${OpenMP_CXX_FLAGS})
    target_link_libraries(turbomace_cuda PUBLIC OpenMP::OpenMP_CXX)
  endif()
  target_compile_definitions(_core PRIVATE TURBOMACE_CUDA)
  target_link_libraries(_core PRIVATE turbomace_cuda)
  message(STATUS "turbomace: CUDA backend enabled (${CMAKE_CUDA_ARCHITECTURES})")
endif()

install(TARGETS _core LIBRARY DESTINATION turbomace)
