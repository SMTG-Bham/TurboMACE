cmake_minimum_required(VERSION 3.24)
project(turbomace LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TURBOMACE_CUDA "AUTO" CACHE STRING "Build the CUDA backend (ON/OFF/AUTO)")
set(TURBOMACE_METAL "AUTO" CACHE STRING "Build the Metal backend (ON/OFF/AUTO; AUTO = on for macOS)")
option(TURBOMACE_HIP "Build the experimental AMD HIP generic inference backend" OFF)
option(TURBOMACE_OPENMP "Use OpenMP on the CPU backend and host spline preparation" ON)
option(TURBOMACE_NATIVE "Compile for this machine's CPU: -march=native, -mcpu=native on arm64 (local builds only)" OFF)
option(TURBOMACE_DISPERSION "Build the integrated D3/D4 dispersion (host, and CUDA with the CUDA backend)" ON)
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

# ---------------------------------------------------------------- core sources
file(GLOB TM_CPU_SOURCES CONFIGURE_DEPENDS cpp/src/common/*.cpp cpp/src/cpu/*.cpp)
nanobind_add_module(_core NB_STATIC cpp/bindings/module.cpp cpp/bindings/engine_f32_binding.cpp ${TM_CPU_SOURCES})
target_include_directories(_core PRIVATE cpp/include)
target_compile_options(_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-unknown-pragmas>)
# On arm64 -mcpu=native sets the instruction set and the tuning (GCC's -march=native there sets the instruction set
# only, and older Clang rejects it). Apple Clang already targets apple-m1 by default on arm64 macOS: base,
# -march=native and -mcpu=native builds of _core had identical machine code on an M1 Max.
set(TM_NATIVE_FLAG -march=native)
if(TURBOMACE_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-mcpu=native TM_HAVE_MCPU_NATIVE)
  if(TM_HAVE_MCPU_NATIVE)
    set(TM_NATIVE_FLAG -mcpu=native)
  endif()
endif()
if(TURBOMACE_NATIVE)
  target_compile_options(_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${TM_NATIVE_FLAG}>)
endif()

# ---------------------------------------------------------------- BLAS
if(APPLE)
  target_link_libraries(_core PRIVATE "-framework Accelerate")
  # blas.cpp declares openblas_set_num_threads weak; Mach-O needs the undefined symbol allowed explicitly
  target_link_options(_core PRIVATE "LINKER:-U,_openblas_set_num_threads")
  target_compile_definitions(_core PRIVATE TURBOMACE_ACCELERATE ACCELERATE_NEW_LAPACK)
else()
  set(BLA_VENDOR_SAVE ${BLA_VENDOR})
  find_package(BLAS REQUIRED)
  target_link_libraries(_core PRIVATE BLAS::BLAS)
  target_link_libraries(_core PRIVATE ${CMAKE_DL_LIBS})  # blas.cpp: dladdr/dlsym find the BLAS at run time (#314)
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

# ---------------------------------------------------------------- ISA variants (x86-64)
# The CPU engine is also built for x86-64-v3 (AVX2+FMA) and x86-64-v4 (AVX-512) as separate extension
# modules (_core_v3, _core_v4); turbomace/_isa.py imports the best one this CPU supports. Separate
# modules, not separate namespaces: inline functions compiled with different -march flags must never
# be merged by the linker. Not built for -march=native builds, on macOS or on non-x86 targets.
set(TURBOMACE_ISA_VARIANTS "AUTO" CACHE STRING "Extra x86-64 CPU modules _core_v3/_core_v4 (ON/OFF/AUTO)")
set(TM_ISA_BUILD OFF)
if(TURBOMACE_ISA_VARIANTS STREQUAL "AUTO")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT APPLE AND NOT TURBOMACE_NATIVE)
    set(TM_ISA_BUILD ON)
  endif()
elseif(TURBOMACE_ISA_VARIANTS)
  set(TM_ISA_BUILD ON)
endif()
if(TM_ISA_BUILD)
  include(CheckCXXCompilerFlag)
  foreach(isa v3 v4)
    check_cxx_compiler_flag("-march=x86-64-${isa}" TM_HAVE_ISA_${isa})
    if(NOT TM_HAVE_ISA_${isa})
      message(STATUS "turbomace: compiler lacks -march=x86-64-${isa}, skipping _core_${isa}")
      continue()
    endif()
    nanobind_add_module(_core_${isa} NB_STATIC NB_DOMAIN turbomace_${isa}
                        cpp/bindings/module.cpp cpp/bindings/engine_f32_binding.cpp ${TM_CPU_SOURCES})
    target_include_directories(_core_${isa} PRIVATE cpp/include)
    # 256-bit vectors: wider auto-vectorised loops were slower on Ice Lake
    target_compile_options(_core_${isa} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-unknown-pragmas -march=x86-64-${isa} -mprefer-vector-width=256>)
    target_compile_definitions(_core_${isa} PRIVATE TM_MODULE_NAME=_core_${isa})
    target_link_libraries(_core_${isa} PRIVATE BLAS::BLAS ${CMAKE_DL_LIBS})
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
  # libnvrtc is loaded at run time (cuda_nvrtc.hpp, #501): without it the engine runs its generic kernels
  target_link_libraries(turbomace_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cuda_driver ${CMAKE_DL_LIBS})
  if(OpenMP_CXX_FOUND)
    # host helpers shared with the CPU backend must be compiled identically (ODR)
    target_compile_definitions(turbomace_cuda PRIVATE TURBOMACE_OPENMP)
    target_compile_options(turbomace_cuda PRIVATE -Xcompiler=${OpenMP_CXX_FLAGS})
    target_link_libraries(turbomace_cuda PUBLIC OpenMP::OpenMP_CXX)
  endif()
  target_compile_definitions(_core PRIVATE TURBOMACE_CUDA)
  target_link_libraries(_core PRIVATE turbomace_cuda)
  # NVRTC helper process (#507, cuda_nvrtc_helper.hpp): compiles the background NVRTC programs into the kernel cache,
  # so a process need not wait for them at exit. Host code only; it loads the caller's libnvrtc with dlopen and
  # links no CUDA library. Installed beside _core and libturbomace_lammps, where the engine looks for it.
  if(NOT WIN32)
    find_package(Threads REQUIRED)
    add_executable(turbomace-nvrtc-helper cpp/src/cuda/nvrtc_helper_main.cpp)
    target_include_directories(turbomace-nvrtc-helper PRIVATE cpp/src/cuda cpp/include ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_options(turbomace-nvrtc-helper PRIVATE -O2 -Wall)
    target_link_libraries(turbomace-nvrtc-helper PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_dependencies(_core turbomace-nvrtc-helper)
    install(TARGETS turbomace-nvrtc-helper RUNTIME DESTINATION turbomace)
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
  target_sources(_core PRIVATE cpp/bindings/dispersion_binding.cpp)
  target_compile_definitions(_core PRIVATE TURBOMACE_HOST_DISPERSION)
  target_link_libraries(_core PRIVATE turbomace_dispersion_host)
  foreach(isa v3 v4)
    if(TARGET _core_${isa})
      target_sources(_core_${isa} PRIVATE cpp/bindings/dispersion_binding.cpp)
      target_compile_definitions(_core_${isa} PRIVATE TURBOMACE_HOST_DISPERSION)
      target_link_libraries(_core_${isa} PRIVATE turbomace_dispersion_host_${isa})
    endif()
  endforeach()
  if(TM_WITH_CUDA)
    target_compile_definitions(_core PRIVATE TURBOMACE_DISPERSION)
    target_link_libraries(_core PRIVATE turbomace_dispersion)
  endif()
endif()

# ---------------------------------------------------------------- LAMMPS library
# libturbomace_lammps.so (#40; .dylib on macOS): the C table of turbomace/lammps_api.h with the native .tmace
# reader, for the LAMMPS pair styles; CPU engines always, the CUDA engine with the CUDA backend, the Metal engine
# with the Metal backend (added in the Metal section below); no Python.
option(TURBOMACE_LAMMPS_LIB "Build libturbomace_lammps (LAMMPS pair styles)" ON)
set(TURBOMACE_LAMMPS_MARCH "" CACHE STRING "-march for libturbomace_lammps's CPU engine (e.g. native, x86-64-v3)")
if(TURBOMACE_LAMMPS_LIB)
  add_library(turbomace_lammps SHARED cpp/bindings/lammps_api.cpp cpp/bindings/lammps_cpu.cpp
              cpp/bindings/lammps_cpu_f32.cpp ${TM_CPU_SOURCES})
  target_include_directories(turbomace_lammps PRIVATE cpp/include)
  target_compile_options(turbomace_lammps PRIVATE -O3 -Wall -Wno-unknown-pragmas)
  if(TURBOMACE_LAMMPS_MARCH)
    target_compile_options(turbomace_lammps PRIVATE -march=${TURBOMACE_LAMMPS_MARCH} -mprefer-vector-width=256)
  endif()
  if(APPLE)  # Accelerate, as for _core
    target_link_libraries(turbomace_lammps PRIVATE "-framework Accelerate")
    target_link_options(turbomace_lammps PRIVATE "LINKER:-U,_openblas_set_num_threads")
    target_compile_definitions(turbomace_lammps PRIVATE TURBOMACE_ACCELERATE ACCELERATE_NEW_LAPACK)
  else()
    target_link_libraries(turbomace_lammps PRIVATE BLAS::BLAS ${CMAKE_DL_LIBS})
  endif()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(turbomace_lammps PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(turbomace_lammps PRIVATE TURBOMACE_OPENMP)
  endif()
  if(TM_WITH_CUDA)
    target_compile_definitions(turbomace_lammps PRIVATE TURBOMACE_CUDA)
    target_link_libraries(turbomace_lammps PRIVATE turbomace_cuda)
  endif()
  install(TARGETS turbomace_lammps LIBRARY DESTINATION turbomace)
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
  target_include_directories(_core PRIVATE ${CMAKE_BINARY_DIR}/generated)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  # shaders are compiled at run time (newLibraryWithSource): only the Metal frameworks are needed
  set(TM_METAL_SOURCES cpp/src/metal/metal_engine.mm cpp/src/metal/metal_pipelines.mm cpp/src/metal/metal_graph.mm
                       cpp/src/metal/metal_encode.mm cpp/src/metal/metal_device.mm
                       cpp/src/metal/metal_radial_exact.mm cpp/src/metal/metal_polar.mm)
  target_sources(_core PRIVATE ${TM_METAL_SOURCES} cpp/bindings/metal_binding.cpp)
  set_source_files_properties(${TM_METAL_SOURCES} PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-O3")
  target_link_libraries(_core PRIVATE "-framework Metal" "-framework MetalPerformanceShaders"
                                      "-framework Foundation")
  target_compile_definitions(_core PRIVATE TURBOMACE_METAL)
  if(TARGET turbomace_lammps)  # the Metal engine for pair_style turbomace (device metal)
    target_sources(turbomace_lammps PRIVATE ${TM_METAL_SOURCES})
    target_include_directories(turbomace_lammps PRIVATE ${CMAKE_BINARY_DIR}/generated)
    target_link_libraries(turbomace_lammps PRIVATE "-framework Metal" "-framework MetalPerformanceShaders"
                                                   "-framework Foundation")
    target_compile_definitions(turbomace_lammps PRIVATE TURBOMACE_METAL)
  endif()
  message(STATUS "turbomace: Metal backend enabled")
endif()

install(TARGETS _core LIBRARY DESTINATION turbomace)
# Parameter tables ship on CPU-only builds too, so their notices always ship.
install(FILES cpp/dispersion/LICENSE cpp/dispersion/THIRD_PARTY_NOTICES.md
  cpp/dispersion/UPSTREAM.json DESTINATION turbomace/licenses/dispersion)
install(DIRECTORY cpp/dispersion/data/licenses/ DESTINATION turbomace/licenses/dispersion)
