cmake_minimum_required(VERSION 3.24)
project(turbomace LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TURBOMACE_CUDA "AUTO" CACHE STRING "Build the CUDA backend (ON/OFF/AUTO)")
set(TURBOMACE_METAL "AUTO" CACHE STRING "Build the Metal backend (ON/OFF/AUTO; AUTO = on for macOS)")
option(TURBOMACE_HIP "Build the experimental AMD HIP generic inference backend" OFF)
option(TURBOMACE_OPENMP "Use OpenMP on the CPU backend and host spline preparation" ON)
option(TURBOMACE_LAMMPS_LIB "Build libturbomace_lammps (LAMMPS pair styles)" ON)
option(TURBOMACE_NATIVE "Compile for this machine's CPU: -march=native, -mcpu=native on arm64 (local builds only)" OFF)
option(TURBOMACE_DISPERSION "Build the integrated D3/D4 dispersion (host, plus CUDA or HIP when built)" ON)
option(TURBOMACE_CUDA_MODULE "Put the CUDA engine in its own extension module beside a CPU-only _core (the PyPI wheels)" OFF)
set(TURBOMACE_CUDA_MODULE_NAME "_core_cuda" CACHE STRING
    "Name of that module: _core_cuda13 in the turbomace wheel, _core_cuda12 in the turbomace-cuda12 add-on")
set(TURBOMACE_CUDA_MODULE_DESTINATION "turbomace" CACHE STRING
    "Package directory the CUDA module and its NVRTC helper install to (install component cuda_module)")
option(TURBOMACE_LAMMPS_CUDA_LIB "With TURBOMACE_CUDA_MODULE: also build libturbomace_lammps_cuda" ON)
set(TURBOMACE_SIMD_BYTES "" CACHE STRING
    "Explicit-SIMD vector width of the CPU kernels in bytes (16 or 32; empty: 32 on x86-64, 16 elsewhere)")
if(TURBOMACE_SIMD_BYTES)
  if(NOT TURBOMACE_SIMD_BYTES MATCHES "^(16|32)$")
    message(FATAL_ERROR "TURBOMACE_SIMD_BYTES must be 16 or 32")
  endif()
  # every language (C++, CUDA host, Objective-C++): all files of a module must use one width (cpp/src/cpu/simd.hpp)
  add_compile_definitions(TM_SIMD_BYTES=${TURBOMACE_SIMD_BYTES})
endif()
option(TURBOMACE_PROFILE_CONV "Diagnostic build: split the CPU conv's time in the engine profile (slows the conv)" OFF)
if(TURBOMACE_PROFILE_CONV)
  add_compile_definitions(TM_PROFILE_CONV)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------- python / nanobind
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# ---------------------------------------------------------------- ISA variants: whether they are built
# The ISA variants (section below) are built on x86-64, not on macOS and not for -march=native builds. When they are,
# _core and its libraries are the baseline modules that turbomace/_isa.py falls back to on CPUs without x86-64-v3, so
# they are compiled for x86-64 itself: a compiler whose default target is newer (some distributions default to
# x86-64-v2 or -v3) would otherwise put AVX2 and FMA into the fallback module.
set(TURBOMACE_ISA_VARIANTS "AUTO" CACHE STRING "Extra x86-64 CPU modules _core_v3/_core_v4 (ON/OFF/AUTO)")
set(TM_ISA_BUILD OFF)
if(TURBOMACE_ISA_VARIANTS STREQUAL "AUTO")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT APPLE AND NOT TURBOMACE_NATIVE)
    set(TM_ISA_BUILD ON)
  endif()
elseif(TURBOMACE_ISA_VARIANTS)
  set(TM_ISA_BUILD ON)
endif()
set(TM_BASE_ISA_FLAGS "")
if(TM_ISA_BUILD)
  set(TM_BASE_ISA_FLAGS -march=x86-64 -mtune=generic)
endif()

# On arm64 -mcpu=native sets the instruction set and the tuning (GCC's -march=native there sets the instruction set
# only, and older Clang rejects it). Apple Clang already targets apple-m1 by default on arm64 macOS: on an M1,
# base, -march=native and -mcpu=native builds of _core have identical machine code.
set(TM_NATIVE_FLAG -march=native)
if(TURBOMACE_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-mcpu=native TM_HAVE_MCPU_NATIVE)
  if(TM_HAVE_MCPU_NATIVE)
    set(TM_NATIVE_FLAG -mcpu=native)
  endif()
endif()
# A native Python extension needs the same CPU target in its static libraries.
# The LAMMPS library has its own architecture setting and must stay portable by default.
set(TM_CORE_ISA_FLAGS ${TM_BASE_ISA_FLAGS})
if(TURBOMACE_NATIVE)
  list(APPEND TM_CORE_ISA_FLAGS ${TM_NATIVE_FLAG})
endif()

# ---------------------------------------------------------------- core sources
file(GLOB TM_CPU_SOURCES CONFIGURE_DEPENDS cpp/src/common/*.cpp cpp/src/cpu/*.cpp)
# The MD step's arithmetic gives the same bits in every ISA variant, and those of the PyTorch operations it replaces.
set_source_files_properties(cpp/src/cpu/md_host.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# The relaxation step's arithmetic gives the same bits in every ISA variant, and those of the PyTorch operations it
# replaces.
set_source_files_properties(cpp/src/cpu/relax_host.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# An atom's part of a ring-polymer step rounds alike in the vector loop and its tail.
set_source_files_properties(cpp/src/cpu/pimd_ring.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# Band steps, fixed bond lengths, internal coordinates and symmetry averages have the same bits in every ISA variant.
set_source_files_properties(cpp/src/cpu/band_host.cpp cpp/src/cpu/bonds_host.cpp cpp/src/cpu/internals_host.cpp cpp/src/cpu/symmetry_average.cpp
                            PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# The Nose-Hoover chains, the barostats' matrix functions and the rescaling of whole systems round alike in every ISA
# variant.
set_source_files_properties(cpp/src/cpu/md_chain.cpp cpp/src/cpu/md_cell.cpp cpp/src/cpu/md_couple.cpp
                            PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# TURBOMACE_CUDA_MODULE (the PyPI wheels): the CUDA engine goes into _core_cuda, the same baseline module plus CUDA,
# and _core stays CPU-only, so the package imports on machines without the NVIDIA driver or libraries.
# turbomace/_core_loader.py loads _core_cuda as turbomace._core when it can. TM_CUDA_CORE names the module that
# gets the CUDA backend; TM_BASE_CORES are the modules that get the baseline CPU set-up below.
set(TM_CUDA_CORE _core)
set(TM_BASE_CORES _core)
if(TURBOMACE_CUDA_MODULE)
  set(TM_CUDA_CORE ${TURBOMACE_CUDA_MODULE_NAME})
  list(APPEND TM_BASE_CORES ${TURBOMACE_CUDA_MODULE_NAME})
endif()
foreach(tm_core ${TM_BASE_CORES})
  nanobind_add_module(${tm_core} NB_STATIC cpp/bindings/module.cpp cpp/bindings/engine_f32_binding.cpp cpp/bindings/bricks_binding.cpp ${TM_CPU_SOURCES})
  target_include_directories(${tm_core} PRIVATE cpp/include)
  target_compile_options(${tm_core} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-unknown-pragmas ${TM_CORE_ISA_FLAGS}>)
endforeach()
if(TURBOMACE_CUDA_MODULE)
  target_compile_definitions(${TM_CUDA_CORE} PRIVATE TM_MODULE_NAME=${TM_CUDA_CORE})
endif()
# ---------------------------------------------------------------- BLAS
if(APPLE)
  foreach(tm_core ${TM_BASE_CORES})
    target_link_libraries(${tm_core} PRIVATE "-framework Accelerate")
  endforeach()
  # blas.cpp declares openblas_set_num_threads weak; Mach-O needs the undefined symbol allowed explicitly
  foreach(tm_core ${TM_BASE_CORES})
    target_link_options(${tm_core} PRIVATE "LINKER:-U,_openblas_set_num_threads")
  endforeach()
  foreach(tm_core ${TM_BASE_CORES})
    target_compile_definitions(${tm_core} PRIVATE TURBOMACE_ACCELERATE ACCELERATE_NEW_LAPACK)
  endforeach()
else()
  set(BLA_VENDOR_SAVE ${BLA_VENDOR})
  find_package(BLAS REQUIRED)
  # FindBLAS gives libraries, not headers. Conda puts cblas.h on the default include path, but EL8's
  # openblas-devel (the manylinux_2_28 image that cibuildwheel builds the Linux wheels in) puts it in
  # include/openblas/. Look there only when the compiler cannot find it, so other builds are unchanged.
  include(CheckIncludeFileCXX)
  check_include_file_cxx(cblas.h TM_HAVE_CBLAS_H)
  if(NOT TM_HAVE_CBLAS_H)
    find_path(TM_CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
    if(NOT TM_CBLAS_INCLUDE_DIR)
      message(FATAL_ERROR "cblas.h not found: install the BLAS development headers (e.g. openblas-devel)")
    endif()
    message(STATUS "turbomace: cblas.h from ${TM_CBLAS_INCLUDE_DIR}")
    set_property(TARGET BLAS::BLAS APPEND PROPERTY INTERFACE_INCLUDE_DIRECTORIES ${TM_CBLAS_INCLUDE_DIR})
  endif()
  foreach(tm_core ${TM_BASE_CORES})
    target_link_libraries(${tm_core} PRIVATE BLAS::BLAS)
  endforeach()
  foreach(tm_core ${TM_BASE_CORES})
    target_link_libraries(${tm_core} PRIVATE ${CMAKE_DL_LIBS})  # blas.cpp: dladdr/dlsym find the BLAS at run time
  endforeach()
endif()

# ---------------------------------------------------------------- OpenMP
if(TURBOMACE_OPENMP)
  if(APPLE AND DEFINED ENV{CONDA_PREFIX} AND NOT OpenMP_ROOT)
    set(OpenMP_ROOT $ENV{CONDA_PREFIX})
  endif()
  # Apple clang has no libomp of its own, and Homebrew's (`brew install libomp`, the macOS wheel build's before-all)
  # is keg-only, off the default search paths: without this a wheel or `pip install .` outside Conda built
  # single-threaded. OpenMP_ROOT, as a CMake or an environment variable, still takes precedence.
  if(APPLE AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    find_program(TM_BREW brew)
    if(TM_BREW)
      execute_process(COMMAND ${TM_BREW} --prefix libomp OUTPUT_VARIABLE TM_BREW_LIBOMP RESULT_VARIABLE TM_BREW_RC
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(TM_BREW_RC EQUAL 0 AND EXISTS "${TM_BREW_LIBOMP}/lib/libomp.dylib")
        set(OpenMP_ROOT ${TM_BREW_LIBOMP})
        message(STATUS "turbomace: OpenMP from Homebrew's libomp (${TM_BREW_LIBOMP})")
      endif()
    endif()
  endif()
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    foreach(tm_core ${TM_BASE_CORES})
      target_link_libraries(${tm_core} PRIVATE OpenMP::OpenMP_CXX)
    endforeach()
    foreach(tm_core ${TM_BASE_CORES})
      target_compile_definitions(${tm_core} PRIVATE TURBOMACE_OPENMP)
    endforeach()
    message(STATUS "turbomace: OpenMP enabled")
  else()
    message(WARNING "turbomace: OpenMP not found, CPU backend will be single-threaded")
  endif()
endif()

# Optional native PLUMED context (#852). PLUMED's wrapper loads the user's kernel at runtime, so the default build
# has no PLUMED dependency; pass -DTURBOMACE_PLUMED_ROOT=<PLUMED prefix> (with include/plumed/wrapper/Plumed.h and
# lib/libplumedWrapper.a) to build turbomace._plumed_native.
set(TURBOMACE_PLUMED_ROOT "" CACHE PATH "Optional PLUMED installation with the wrapper header and archive")
if(TURBOMACE_PLUMED_ROOT)
  find_path(TM_PLUMED_INCLUDE plumed/wrapper/Plumed.h PATHS "${TURBOMACE_PLUMED_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_file(TM_PLUMED_WRAPPER libplumedWrapper.a PATHS "${TURBOMACE_PLUMED_ROOT}/lib" "${TURBOMACE_PLUMED_ROOT}/lib64"
            NO_DEFAULT_PATH REQUIRED)
  nanobind_add_module(_plumed_native NB_STATIC cpp/bindings/plumed.cpp)
  target_include_directories(_plumed_native SYSTEM PRIVATE "${TM_PLUMED_INCLUDE}")
  target_link_libraries(_plumed_native PRIVATE "${TM_PLUMED_WRAPPER}" ${CMAKE_DL_LIBS})
  install(TARGETS _plumed_native LIBRARY DESTINATION turbomace COMPONENT plumed)
endif()

# ---------------------------------------------------------------- shared host mesh code
# cpp/src/mesh: the host FFT (FourierD3) and the opt-in particle-mesh path of the MACELES lr_les op. One
# static library per CPU module flavour (baseline and the ISA variants below), compiled with the flags the FourierD3
# FFT always had (default visibility too: hidden symbols let GCC inline across the FFT passes, which changed the
# FourierD3 forces at rounding level, so the flags stay exactly those of the library it came from).
file(GLOB TM_MESH_SOURCES CONFIGURE_DEPENDS cpp/src/mesh/*.cpp)
function(tm_mesh_lib target)
  add_library(${target} STATIC ${TM_MESH_SOURCES})
  target_include_directories(${target} PUBLIC cpp/src/mesh)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_compile_options(${target} PRIVATE -O3 -fno-fast-math ${ARGN})
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${target} PUBLIC OpenMP::OpenMP_CXX)
  endif()
endfunction()
tm_mesh_lib(turbomace_mesh ${TM_CORE_ISA_FLAGS})
foreach(tm_core ${TM_BASE_CORES})
  target_link_libraries(${tm_core} PRIVATE turbomace_mesh)
endforeach()

# ---------------------------------------------------------------- ISA variants (x86-64)
# The CPU engine is also built for x86-64-v3 (AVX2+FMA) and x86-64-v4 (AVX-512) as separate extension
# modules (_core_v3, _core_v4); turbomace/_isa.py imports the best one this CPU supports. Separate
# modules, not separate namespaces: inline functions compiled with different -march flags must never
# be merged by the linker. Not built for -march=native builds, on macOS or on non-x86 targets.
if(TM_ISA_BUILD)
  include(CheckCXXCompilerFlag)
  foreach(isa v3 v4)
    check_cxx_compiler_flag("-march=x86-64-${isa}" TM_HAVE_ISA_${isa})
    if(NOT TM_HAVE_ISA_${isa})
      message(STATUS "turbomace: compiler lacks -march=x86-64-${isa}, skipping _core_${isa}")
      continue()
    endif()
    nanobind_add_module(_core_${isa} NB_STATIC NB_DOMAIN turbomace_${isa}
                        cpp/bindings/module.cpp cpp/bindings/engine_f32_binding.cpp cpp/bindings/bricks_binding.cpp ${TM_CPU_SOURCES})
    target_include_directories(_core_${isa} PRIVATE cpp/include)
    # 256-bit vectors: wider auto-vectorised loops are slower on Ice Lake
    target_compile_options(_core_${isa} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-unknown-pragmas -march=x86-64-${isa} -mprefer-vector-width=256>)
    target_compile_definitions(_core_${isa} PRIVATE TM_MODULE_NAME=_core_${isa})
    target_link_libraries(_core_${isa} PRIVATE BLAS::BLAS ${CMAKE_DL_LIBS})
    tm_mesh_lib(turbomace_mesh_${isa} -march=x86-64-${isa} -mprefer-vector-width=256)
    target_link_libraries(_core_${isa} PRIVATE turbomace_mesh_${isa})
    if(OpenMP_CXX_FOUND)
      target_link_libraries(_core_${isa} PRIVATE OpenMP::OpenMP_CXX)
      target_compile_definitions(_core_${isa} PRIVATE TURBOMACE_OPENMP)
    endif()
    install(TARGETS _core_${isa} LIBRARY DESTINATION turbomace)
    message(STATUS "turbomace: ISA variant _core_${isa} enabled")
  endforeach()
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

if(TURBOMACE_CUDA_MODULE AND NOT TM_WITH_CUDA)
  message(FATAL_ERROR "TURBOMACE_CUDA_MODULE needs the CUDA backend (TURBOMACE_CUDA=ON)")
endif()
if(TM_WITH_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # set before enable_language (it installs a default)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # The JIT receives the same source header that nvcc includes, embedded in the
  # binary rather than read from the source tree at runtime.
  set(TM_CUDA_MATH_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_math_source.hpp")
  include(build_tools/embed_cuda_math.cmake)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS cpp/src/cuda/cuda_math.cuh)
  # separate static library: keeps nanobind's host-only flags away from nvcc
  file(GLOB TM_CUDA_SOURCES CONFIGURE_DEPENDS cpp/src/cuda/*.cu)
  add_library(turbomace_cuda STATIC ${TM_CUDA_SOURCES})
  set_target_properties(turbomace_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
                        POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
  target_include_directories(turbomace_cuda PRIVATE cpp/include "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_options(turbomace_cuda PRIVATE -O3 --expt-relaxed-constexpr -lineinfo)
  # CUB in a private namespace: CUB's cached device count is a function-local static whose guard variable is a
  # GNU unique symbol, shared with any other CUB of the same CCCL version and architectures in the process (a CUDA
  # KOKKOS LAMMPS loading libturbomace_lammps.so). The other copy's guard marked ours initialised, so every CUB call
  # saw zero devices ("invalid device ordinal"). cuda_engine_impl.cuh aliases `cub` to the wrapped namespace.
  target_compile_definitions(turbomace_cuda PRIVATE CUB_WRAPPED_NAMESPACE=turbomace_cub)
  # libnvrtc is loaded at run time (cuda_nvrtc.hpp): without it the engine runs its generic kernels
  target_link_libraries(turbomace_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cuda_driver ${CMAKE_DL_LIBS})
  # Both CUDA archives are shared by Python and LAMMPS. Each consumer links
  # its own host mesh and FourierD3 libraries after the corresponding archive.
  target_link_libraries(turbomace_cuda PUBLIC CUDA::cufft)
  if(OpenMP_CXX_FOUND)
    # host helpers shared with the CPU backend must be compiled identically (ODR)
    target_compile_definitions(turbomace_cuda PRIVATE TURBOMACE_OPENMP)
    target_compile_options(turbomace_cuda PRIVATE -Xcompiler=${OpenMP_CXX_FLAGS})
    target_link_libraries(turbomace_cuda PUBLIC OpenMP::OpenMP_CXX)
  endif()
  target_compile_definitions(${TM_CUDA_CORE} PRIVATE TURBOMACE_CUDA)
  target_link_libraries(${TM_CUDA_CORE} PRIVATE turbomace_cuda turbomace_mesh)
  # NVRTC helper process (cuda_nvrtc_helper.hpp): compiles the background NVRTC programs into the kernel cache,
  # so a process need not wait for them at exit. Host code only; it loads the caller's libnvrtc with dlopen and
  # links no CUDA library. Installed beside _core and libturbomace_lammps, where the engine looks for it.
  if(NOT WIN32)
    find_package(Threads REQUIRED)
    add_executable(turbomace-nvrtc-helper cpp/src/cuda/nvrtc_helper_main.cpp)
    target_include_directories(turbomace-nvrtc-helper PRIVATE cpp/src/cuda cpp/include ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_options(turbomace-nvrtc-helper PRIVATE -O2 -Wall)
    target_link_libraries(turbomace-nvrtc-helper PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_dependencies(${TM_CUDA_CORE} turbomace-nvrtc-helper)
    install(TARGETS turbomace-nvrtc-helper RUNTIME DESTINATION turbomace)
    if(TURBOMACE_CUDA_MODULE)  # beside the CUDA module, where the engine looks for it (the add-on's own copy)
      install(TARGETS turbomace-nvrtc-helper RUNTIME DESTINATION ${TURBOMACE_CUDA_MODULE_DESTINATION}
              COMPONENT cuda_module EXCLUDE_FROM_ALL)
    endif()
  endif()
  message(STATUS "turbomace: CUDA backend enabled (${CMAKE_CUDA_ARCHITECTURES})")
endif()

# ---------------------------------------------------------------- AMD HIP (opt-in, isolated from _core)
include(build_tools/hip_backend.cmake)

# ---------------------------------------------------------------- dispersion
# D3/D4 dispersion: the host (OpenMP, float64) component builds with every backend; the CUDA
# component is added with the CUDA backend (cpp/dispersion/CMakeLists.txt).
if(TURBOMACE_DISPERSION)
  add_subdirectory(cpp/dispersion)
  if(TURBOMACE_HIP)
    include(build_tools/hip_dispersion.cmake)
  endif()
  foreach(tm_core ${TM_BASE_CORES})
    target_sources(${tm_core} PRIVATE cpp/bindings/dispersion_binding.cpp)
  endforeach()
  foreach(tm_core ${TM_BASE_CORES})
    target_compile_definitions(${tm_core} PRIVATE TURBOMACE_HOST_DISPERSION)
  endforeach()
  foreach(tm_core ${TM_BASE_CORES})
    target_link_libraries(${tm_core} PRIVATE turbomace_dispersion_host)
  endforeach()
  foreach(isa v3 v4)
    if(TARGET _core_${isa})
      target_sources(_core_${isa} PRIVATE cpp/bindings/dispersion_binding.cpp)
      target_compile_definitions(_core_${isa} PRIVATE TURBOMACE_HOST_DISPERSION)
      target_link_libraries(_core_${isa} PRIVATE turbomace_dispersion_host_${isa})
    endif()
  endforeach()
  if(TM_WITH_CUDA)
    target_compile_definitions(${TM_CUDA_CORE} PRIVATE TURBOMACE_DISPERSION)
    target_link_libraries(${TM_CUDA_CORE} PRIVATE turbomace_dispersion)
  endif()
  # Native FourierD3 (opt-in reciprocal-space D3): new sources only, in cpp/src/fourier_d3. The host part is
  # built for each CPU module (baseline and the ISA variants); the CUDA part, with cuFFT, joins _core. Its FFT is the
  # shared mesh library's (turbomace_mesh above).
  file(GLOB TM_FD3_HOST_SOURCES CONFIGURE_DEPENDS cpp/src/fourier_d3/*.cpp)
  function(tm_fourier_d3_host target dispersion_host mesh_lib)
    add_library(${target} STATIC ${TM_FD3_HOST_SOURCES})
    target_include_directories(${target} PUBLIC cpp/include cpp/src/fourier_d3)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
    target_compile_options(${target} PRIVATE -O3 -fno-fast-math ${ARGN})
    target_link_libraries(${target} PUBLIC ${dispersion_host} ${mesh_lib})
    if(OpenMP_CXX_FOUND)
      target_link_libraries(${target} PUBLIC OpenMP::OpenMP_CXX)
    endif()
  endfunction()
  tm_fourier_d3_host(turbomace_fourier_d3_host turbomace_dispersion_host turbomace_mesh ${TM_CORE_ISA_FLAGS})
  foreach(tm_core ${TM_BASE_CORES})
    target_sources(${tm_core} PRIVATE cpp/bindings/fourier_d3_binding.cpp)
  endforeach()
  foreach(tm_core ${TM_BASE_CORES})
    target_link_libraries(${tm_core} PRIVATE turbomace_fourier_d3_host)
  endforeach()
  foreach(isa v3 v4)
    if(TARGET _core_${isa})
      tm_fourier_d3_host(turbomace_fourier_d3_host_${isa} turbomace_dispersion_host_${isa} turbomace_mesh_${isa}
                         -march=x86-64-${isa} -mprefer-vector-width=256)
      target_sources(_core_${isa} PRIVATE cpp/bindings/fourier_d3_binding.cpp)
      target_link_libraries(_core_${isa} PRIVATE turbomace_fourier_d3_host_${isa})
    endif()
  endforeach()
  if(TM_WITH_CUDA)
    add_library(turbomace_fourier_d3_cuda STATIC cpp/src/fourier_d3/fd3_cuda.cu)
    target_include_directories(turbomace_fourier_d3_cuda PRIVATE cpp/include cpp/src/fourier_d3)
    set_target_properties(turbomace_fourier_d3_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                          POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(turbomace_fourier_d3_cuda PRIVATE -O3 -lineinfo --prec-div=true --prec-sqrt=true
                           --ftz=false -Xcompiler=-fno-fast-math)
    target_link_libraries(turbomace_fourier_d3_cuda PUBLIC CUDA::cufft CUDA::cudart)
    target_compile_definitions(${TM_CUDA_CORE} PRIVATE TURBOMACE_FOURIER_D3_CUDA)
    target_link_libraries(${TM_CUDA_CORE} PRIVATE turbomace_fourier_d3_cuda turbomace_fourier_d3_host)
  endif()
endif()

# ---------------------------------------------------------------- LAMMPS library
# libturbomace_lammps.so (.dylib on macOS): the C table of turbomace/lammps_api.h with the native .tmace
# reader, for the LAMMPS pair styles; CPU engines always, the CUDA engine with the CUDA backend, the Metal engine
# with the Metal backend (added in the Metal section below); no Python.
option(TURBOMACE_LAMMPS_HIP_LIB "With TURBOMACE_HIP, build the separate libturbomace_lammps_hip" ON)
set(TURBOMACE_LAMMPS_MARCH "" CACHE STRING "-march for libturbomace_lammps's CPU engine (e.g. native, x86-64-v3)")
if(TURBOMACE_LAMMPS_LIB)
  set(TM_LAMMPS_MESH turbomace_mesh)
  set(TM_LAMMPS_FD3 turbomace_fourier_d3_host)
  if(TURBOMACE_NATIVE)
    set(TM_LAMMPS_MESH turbomace_mesh_lammps)
    tm_mesh_lib(${TM_LAMMPS_MESH} ${TM_BASE_ISA_FLAGS})
    if(TURBOMACE_DISPERSION)
      set(TM_LAMMPS_FD3 turbomace_fourier_d3_host_lammps)
      tm_fourier_d3_host(${TM_LAMMPS_FD3} turbomace_dispersion_host_lammps ${TM_LAMMPS_MESH} ${TM_BASE_ISA_FLAGS})
    endif()
  endif()

  # TM_LAMMPS_LIBS: the libraries built. With TURBOMACE_CUDA_MODULE (the wheels) libturbomace_lammps is CPU-only, so it
  # loads without the NVIDIA libraries, and libturbomace_lammps_cuda is the same library with the CUDA engine; a LAMMPS
  # plugin links the one it needs (TURBOMACE_LAMMPS_LIBRARY). Otherwise libturbomace_lammps has the CUDA engine itself.
  set(TM_LAMMPS_LIBS turbomace_lammps)
  if(TARGET turbomace_hip AND TURBOMACE_LAMMPS_HIP_LIB)
    list(APPEND TM_LAMMPS_LIBS turbomace_lammps_hip)
  endif()
  set(TM_LAMMPS_CUDA_LIB turbomace_lammps)
  if(TURBOMACE_CUDA_MODULE)
    set(TM_LAMMPS_CUDA_LIB "")
    if(TURBOMACE_LAMMPS_CUDA_LIB)
      list(APPEND TM_LAMMPS_LIBS turbomace_lammps_cuda)
      set(TM_LAMMPS_CUDA_LIB turbomace_lammps_cuda)
    endif()
  endif()
  foreach(tm_lib ${TM_LAMMPS_LIBS})
    add_library(${tm_lib} SHARED cpp/bindings/lammps_api.cpp cpp/bindings/lammps_cpu.cpp
                cpp/bindings/lammps_cpu_f32.cpp cpp/bindings/lammps_cpu_isa.cpp ${TM_CPU_SOURCES})
    target_include_directories(${tm_lib} PRIVATE cpp/include)
    target_compile_options(${tm_lib} PRIVATE -O3 -Wall -Wno-unknown-pragmas)
    target_link_libraries(${tm_lib} PRIVATE ${TM_LAMMPS_MESH})
    if(NOT TURBOMACE_LAMMPS_MARCH)
      target_compile_options(${tm_lib} PRIVATE ${TM_BASE_ISA_FLAGS})  # the portable library its variants back
    endif()
    if(TURBOMACE_LAMMPS_MARCH)
      target_compile_options(${tm_lib} PRIVATE -march=${TURBOMACE_LAMMPS_MARCH} -mprefer-vector-width=256)
      target_compile_definitions(${tm_lib} PRIVATE TM_LAMMPS_MARCH_NAME="${TURBOMACE_LAMMPS_MARCH}")
    endif()
  endforeach()
  if(TARGET turbomace_lammps_hip)
    target_include_directories(turbomace_lammps_hip PRIVATE "${TM_HIP_GENERATED}")
    target_compile_definitions(turbomace_lammps_hip PRIVATE TURBOMACE_LAMMPS_HIP)
    target_link_libraries(turbomace_lammps_hip PRIVATE turbomace_hip)
  endif()
  # ISA variants of the CPU engines: libturbomace_lammps_v3.so and _v4.so beside the library, built from the
  # same sources for x86-64-v3 / -v4; the library loads the newest one the CPU runs at the first CPU load
  # (cpp/bindings/lammps_cpu_isa.cpp; TM_ISA forces one). Built when the _core ISA variants are (x86-64, not macOS,
  # not TURBOMACE_NATIVE) and no TURBOMACE_LAMMPS_MARCH is set. Hidden symbols and -Bsymbolic: a variant's engine code
  # never binds to the portable library's definitions of the same names.
  set(TM_LAMMPS_VARIANTS "")
  if(TM_ISA_BUILD AND NOT TURBOMACE_LAMMPS_MARCH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(isa v3 v4)
      if(NOT TM_HAVE_ISA_${isa})
        continue()
      endif()
      add_library(turbomace_lammps_${isa} SHARED cpp/bindings/lammps_cpu.cpp cpp/bindings/lammps_cpu_f32.cpp
                  cpp/bindings/lammps_cpu_variant.cpp ${TM_CPU_SOURCES})
      target_include_directories(turbomace_lammps_${isa} PRIVATE cpp/include)
      target_compile_options(turbomace_lammps_${isa} PRIVATE -O3 -Wall -Wno-unknown-pragmas -march=x86-64-${isa}
                             -mprefer-vector-width=256 -fvisibility=hidden -fvisibility-inlines-hidden)
      target_link_options(turbomace_lammps_${isa} PRIVATE "LINKER:-Bsymbolic")
      target_link_libraries(turbomace_lammps_${isa} PRIVATE BLAS::BLAS ${CMAKE_DL_LIBS} turbomace_mesh_${isa})
      if(OpenMP_CXX_FOUND)
        target_link_libraries(turbomace_lammps_${isa} PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(turbomace_lammps_${isa} PRIVATE TURBOMACE_OPENMP)
      endif()
      foreach(tm_lib ${TM_LAMMPS_LIBS})
        add_dependencies(${tm_lib} turbomace_lammps_${isa})  # building the library builds its variants
      endforeach()
      install(TARGETS turbomace_lammps_${isa} LIBRARY DESTINATION turbomace)
      list(APPEND TM_LAMMPS_VARIANTS ${isa})
    endforeach()
  endif()
  foreach(tm_lib ${TM_LAMMPS_LIBS})
    if(TM_LAMMPS_VARIANTS)
      target_compile_definitions(${tm_lib} PRIVATE TM_LAMMPS_ISA_VARIANTS)
    endif()
    if(APPLE)  # Accelerate, as for _core
      target_link_libraries(${tm_lib} PRIVATE "-framework Accelerate")
      target_link_options(${tm_lib} PRIVATE "LINKER:-U,_openblas_set_num_threads")
      target_compile_definitions(${tm_lib} PRIVATE TURBOMACE_ACCELERATE ACCELERATE_NEW_LAPACK)
    else()
      target_link_libraries(${tm_lib} PRIVATE BLAS::BLAS ${CMAKE_DL_LIBS})
    endif()
    if(OpenMP_CXX_FOUND)
      target_link_libraries(${tm_lib} PRIVATE OpenMP::OpenMP_CXX)
      target_compile_definitions(${tm_lib} PRIVATE TURBOMACE_OPENMP)
    endif()
    if(TURBOMACE_DISPERSION)  # the opt-in FourierD3 of pair_style turbomace (fourier_d3 keyword)
      target_compile_definitions(${tm_lib} PRIVATE TURBOMACE_LAMMPS_FD3)
      target_link_libraries(${tm_lib} PRIVATE ${TM_LAMMPS_FD3})
    endif()
    install(TARGETS ${tm_lib} LIBRARY DESTINATION turbomace)
  endforeach()
  if(TM_LAMMPS_VARIANTS)
    message(STATUS "turbomace: libturbomace_lammps ISA variants: ${TM_LAMMPS_VARIANTS}")
  endif()
  if(TM_WITH_CUDA AND TM_LAMMPS_CUDA_LIB)
    target_compile_definitions(${TM_LAMMPS_CUDA_LIB} PRIVATE TURBOMACE_CUDA)
    target_link_libraries(${TM_LAMMPS_CUDA_LIB} PRIVATE turbomace_cuda ${TM_LAMMPS_MESH})
    if(TURBOMACE_DISPERSION)
      target_compile_definitions(${TM_LAMMPS_CUDA_LIB} PRIVATE TURBOMACE_FOURIER_D3_CUDA)
      target_link_libraries(${TM_LAMMPS_CUDA_LIB} PRIVATE turbomace_fourier_d3_cuda ${TM_LAMMPS_FD3})
    endif()
  endif()
endif()

# ---------------------------------------------------------------- Metal (Apple GPUs)
set(TM_WITH_METAL OFF)
if(TURBOMACE_METAL STREQUAL "AUTO")
  if(APPLE)
    set(TM_WITH_METAL ON)
  endif()
elseif(TURBOMACE_METAL)
  set(TM_WITH_METAL ON)
endif()
if(TM_WITH_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "turbomace: the Metal backend needs macOS")
  endif()
  # the spherical-harmonics code is generated C++; reuse it verbatim in the shaders (pointers get the
  # thread address space, nested namespaces are spelled out for MSL)
  file(READ cpp/include/turbomace/math/sph_harm_gen.hpp TM_SPH)
  string(REPLACE "#pragma once" "" TM_SPH "${TM_SPH}")
  string(REPLACE "#include \"turbomace/math/hd.hpp\"" "#define TM_HD" TM_SPH "${TM_SPH}")
  string(REPLACE "T* __restrict__" "thread T*" TM_SPH "${TM_SPH}")
  string(REPLACE "constexpr int kMaxL" "constant constexpr int kMaxL" TM_SPH "${TM_SPH}")
  string(REPLACE "namespace turbomace::sph {" "namespace turbomace { namespace sph {" TM_SPH "${TM_SPH}")
  string(REPLACE "}  // namespace turbomace::sph" "}}" TM_SPH "${TM_SPH}")
  file(WRITE ${CMAKE_BINARY_DIR}/generated/sph_msl.hpp
       "#pragma once\nnamespace turbomace::metal_src { inline const char* const kSph = R\"MSL(${TM_SPH})MSL\"; }\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS cpp/include/turbomace/math/sph_harm_gen.hpp)
  foreach(tm_core ${TM_BASE_CORES})
    target_include_directories(${tm_core} PRIVATE ${CMAKE_BINARY_DIR}/generated)
  endforeach()
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  # shaders are compiled at run time (newLibraryWithSource): only the Metal frameworks are needed
  set(TM_METAL_SOURCES cpp/src/metal/metal_engine.mm cpp/src/metal/metal_pipelines.mm cpp/src/metal/metal_graph.mm
                       cpp/src/metal/metal_encode.mm cpp/src/metal/metal_device.mm
                       cpp/src/metal/metal_radial_exact.mm cpp/src/metal/metal_polar.mm)
  foreach(tm_core ${TM_BASE_CORES})
    target_sources(${tm_core} PRIVATE ${TM_METAL_SOURCES} cpp/bindings/metal_binding.cpp)
  endforeach()
  set_source_files_properties(${TM_METAL_SOURCES} PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-O3")
  target_link_libraries(_core PRIVATE "-framework Metal" "-framework MetalPerformanceShaders"
                                      "-framework Foundation")
  foreach(tm_core ${TM_BASE_CORES})
    target_compile_definitions(${tm_core} PRIVATE TURBOMACE_METAL)
  endforeach()
  if(TARGET turbomace_lammps)  # the Metal engine for pair_style turbomace (device metal)
    target_sources(turbomace_lammps PRIVATE ${TM_METAL_SOURCES})
    target_include_directories(turbomace_lammps PRIVATE ${CMAKE_BINARY_DIR}/generated)
    target_link_libraries(turbomace_lammps PRIVATE "-framework Metal" "-framework MetalPerformanceShaders"
                                                   "-framework Foundation")
    target_compile_definitions(turbomace_lammps PRIVATE TURBOMACE_METAL)
  endif()
  message(STATUS "turbomace: Metal backend enabled")
endif()

# ---------------------------------------------------------------- build provenance
# The source commit, whether the tree had uncommitted changes to tracked files, and the build options are compiled
# into every extension module as a marker string (turbomace_doctor reads it from the file without importing the
# module, so a stale environment can be identified). Read at configure time: edit-only rebuilds keep the old dirty
# flag until the next configure. An sdist or a tree without .git says "unknown".
set(TM_GIT_COMMIT "unknown")
set(TM_GIT_DIRTY "unknown")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} -c safe.directory=* -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse HEAD
                  OUTPUT_VARIABLE TM_GIT_OUT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE TM_GIT_RC)
  if(TM_GIT_RC EQUAL 0)
    set(TM_GIT_COMMIT "${TM_GIT_OUT}")
    execute_process(COMMAND ${GIT_EXECUTABLE} -c safe.directory=* -C "${CMAKE_CURRENT_SOURCE_DIR}" status --porcelain
                            --untracked-files=no
                    OUTPUT_VARIABLE TM_GIT_STATUS OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE TM_GIT_RC2)
    if(TM_GIT_RC2 EQUAL 0)
      if(TM_GIT_STATUS STREQUAL "")
        set(TM_GIT_DIRTY "false")
      else()
        set(TM_GIT_DIRTY "true")
      endif()
    endif()
    # a new commit or a checkout re-runs the configure (HEAD, and the branch's ref file when HEAD names one)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/.git/HEAD")
  endif()
endif()
set(TM_BUILD_VERSION "unknown")
file(STRINGS pyproject.toml TM_PYPROJECT_VERSION_LINE REGEX "^version = \"" LIMIT_COUNT 1)
if(TM_PYPROJECT_VERSION_LINE MATCHES "^version = \"([^\"]+)\"")
  set(TM_BUILD_VERSION "${CMAKE_MATCH_1}")
endif()
macro(tm_json_bool var)
  if(${ARGN})
    set(${var} "true")
  else()
    set(${var} "false")
  endif()
endmacro()
tm_json_bool(TM_J_CUDA TM_WITH_CUDA)
tm_json_bool(TM_J_METAL TM_WITH_METAL)
tm_json_bool(TM_J_HIP TURBOMACE_HIP)
tm_json_bool(TM_J_OPENMP OpenMP_CXX_FOUND)
tm_json_bool(TM_J_DISPERSION TURBOMACE_DISPERSION)
tm_json_bool(TM_J_NATIVE TURBOMACE_NATIVE)
tm_json_bool(TM_J_LAMMPS TARGET turbomace_lammps)
set(TM_J_ISA "")
foreach(isa v3 v4)
  if(TARGET _core_${isa})
    set(TM_J_ISA "${TM_J_ISA}\"${isa}\",")
  endif()
endforeach()
string(REGEX REPLACE ",$" "" TM_J_ISA "${TM_J_ISA}")
set(TM_J_CUDA_ARCH "")
set(TM_J_CUDA_TOOLKIT "")
if(TM_WITH_CUDA)
  string(REPLACE ";" "," TM_J_CUDA_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
  set(TM_J_CUDA_TOOLKIT "${CUDAToolkit_VERSION}")
endif()
set(TM_J_HIP_FIELDS "")
if(TURBOMACE_HIP)
  set(TM_J_HIP_FIELDS "\"hip_architectures\":\"${TM_HIP_TARGETS}\",\"hip_compiler\":\"${CMAKE_HIP_COMPILER_ID} ${CMAKE_HIP_COMPILER_VERSION}\",\"hip_version\":\"${hip_VERSION}\",")
endif()
string(REPLACE ";" "," TM_J_BLAS "${BLAS_LIBRARIES}")
string(REPLACE "\\" "/" TM_J_BLAS "${TM_J_BLAS}")
string(REPLACE "\"" "" TM_J_BLAS "${TM_J_BLAS}")
set(TM_BUILD_JSON "{\"version\":\"${TM_BUILD_VERSION}\",\"commit\":\"${TM_GIT_COMMIT}\",\"dirty\":\"${TM_GIT_DIRTY}\",\"build_type\":\"${CMAKE_BUILD_TYPE}\",\"compiler\":\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",\"cuda\":${TM_J_CUDA},\"cuda_architectures\":\"${TM_J_CUDA_ARCH}\",\"cuda_toolkit\":\"${TM_J_CUDA_TOOLKIT}\",\"metal\":${TM_J_METAL},\"hip\":${TM_J_HIP},${TM_J_HIP_FIELDS}\"openmp\":${TM_J_OPENMP},\"dispersion\":${TM_J_DISPERSION},\"native\":${TM_J_NATIVE},\"isa_variants\":[${TM_J_ISA}],\"lammps_library\":${TM_J_LAMMPS},\"blas\":\"${TM_J_BLAS}\"}")
string(REPLACE "\"" "\\\"" TM_BUILD_JSON_ESC "${TM_BUILD_JSON}")
configure_file(cpp/bindings/build_info.h.in "${CMAKE_BINARY_DIR}/generated/turbomace_build_info.h" @ONLY)
foreach(tgt _core ${TM_CUDA_CORE} _core_v3 _core_v4 _hip turbomace_lammps turbomace_lammps_cuda turbomace_lammps_hip turbomace_lammps_v3 turbomace_lammps_v4)
  if(TARGET ${tgt})
    target_include_directories(${tgt} PRIVATE "${CMAKE_BINARY_DIR}/generated")
  endif()
endforeach()

if(APPLE AND OpenMP_CXX_FOUND)
  include(build_tools/macos_openmp.cmake)
endif()

install(TARGETS _core LIBRARY DESTINATION turbomace)
if(TURBOMACE_CUDA_MODULE)
  # Its own component, so the turbomace-cuda12 add-on installs this module (and the helper) alone
  install(TARGETS ${TM_CUDA_CORE} LIBRARY DESTINATION ${TURBOMACE_CUDA_MODULE_DESTINATION} COMPONENT cuda_module)
endif()

# Intel Gaudi2 backend (turbomace.gaudi): the Synapse runtime wrapper and the TPC kernel glue library that the
# graph compiler loads. The model's kernels are compiled at load time with tpc-clang; no TPC code is built here.
set(TURBOMACE_GAUDI "OFF" CACHE STRING "Build the Gaudi2 runtime libraries (ON/OFF/AUTO; AUTO = when the Habana SDK is found)")
set(TURBOMACE_SYNAPSE_INCLUDE "/usr/include/habanalabs" CACHE PATH "Directory of synapse_api.h")
set(TURBOMACE_SYNAPSE_LIB "/usr/lib/habanalabs" CACHE PATH "Directory of libSynapse.so")
option(TURBOMACE_GAUDI_HCCL "Build optional HCCL domain exchange in the Gaudi runtime" OFF)
set(_tm_gaudi OFF)
if(NOT TURBOMACE_GAUDI STREQUAL "OFF")
  find_path(SYNAPSE_INCLUDE_DIR synapse_api.h HINTS ${TURBOMACE_SYNAPSE_INCLUDE})
  find_library(SYNAPSE_LIBRARY Synapse HINTS ${TURBOMACE_SYNAPSE_LIB})
  if(SYNAPSE_INCLUDE_DIR AND SYNAPSE_LIBRARY AND EXISTS "${SYNAPSE_INCLUDE_DIR}/tpc_kernel_lib_interface.h")
    set(_tm_gaudi ON)
  elseif(TURBOMACE_GAUDI STREQUAL "AUTO")
    message(STATUS "TurboMACE: Gaudi2 backend not built (no Habana SDK: synapse_api.h, libSynapse)")
  else()
    message(FATAL_ERROR "TURBOMACE_GAUDI=${TURBOMACE_GAUDI} but the Habana SDK (synapse_api.h, tpc_kernel_lib_interface.h, libSynapse) was not found; set TURBOMACE_SYNAPSE_INCLUDE / TURBOMACE_SYNAPSE_LIB")
  endif()
endif()
if(TURBOMACE_GAUDI_HCCL AND NOT _tm_gaudi)
  message(FATAL_ERROR "TURBOMACE_GAUDI_HCCL needs TURBOMACE_GAUDI and the Synapse SDK")
endif()
if(_tm_gaudi)
  find_package(Threads REQUIRED)
  get_filename_component(_tm_syn_libdir "${SYNAPSE_LIBRARY}" DIRECTORY)
  add_library(tm_gaudi_rt SHARED cpp/src/gaudi/runtime.cpp)
  if(TURBOMACE_GAUDI_HCCL)
    if(NOT EXISTS "${SYNAPSE_INCLUDE_DIR}/hccl.h")
      message(FATAL_ERROR "TURBOMACE_GAUDI_HCCL needs hccl.h in the Synapse SDK include directory")
    endif()
    target_sources(tm_gaudi_rt PRIVATE cpp/src/gaudi/hccl.cpp)
  endif()
  target_include_directories(tm_gaudi_rt PRIVATE cpp/src/gaudi ${SYNAPSE_INCLUDE_DIR})
  target_compile_features(tm_gaudi_rt PRIVATE cxx_std_17)
  target_link_libraries(tm_gaudi_rt PRIVATE ${SYNAPSE_LIBRARY} ${CMAKE_DL_LIBS} Threads::Threads)
  set_target_properties(tm_gaudi_rt PROPERTIES INSTALL_RPATH "${_tm_syn_libdir}" BUILD_RPATH "${_tm_syn_libdir}")
  # the glue is loaded by Synapse's graph compiler: C ABI only, no C++ runtime (no exceptions or RTTI)
  add_library(tm_bench SHARED cpp/src/gaudi/glue.cpp)
  target_include_directories(tm_bench PRIVATE ${SYNAPSE_INCLUDE_DIR})
  target_compile_options(tm_bench PRIVATE -fno-exceptions -fno-rtti -fvisibility=hidden)
  target_link_libraries(tm_bench PRIVATE Threads::Threads)
  target_link_options(tm_bench PRIVATE -Wl,--no-undefined)
  install(TARGETS tm_gaudi_rt tm_bench LIBRARY DESTINATION turbomace/gaudi/lib)
  message(STATUS "TurboMACE: Gaudi2 runtime libraries (Synapse in ${_tm_syn_libdir})")
endif()
# Parameter tables ship on CPU-only builds too, so their notices always ship.
install(FILES cpp/dispersion/LICENSE cpp/dispersion/THIRD_PARTY_NOTICES.md
  cpp/dispersion/UPSTREAM.json DESTINATION turbomace/licenses/dispersion)
install(DIRECTORY cpp/dispersion/data/licenses/ DESTINATION turbomace/licenses/dispersion)
