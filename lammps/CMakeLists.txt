# LAMMPS plugin for TurboMACE: builds turbomaceplugin.so, loaded with `plugin load turbomaceplugin.so`.
#
#   cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=<lammps>/src \
#         -DTURBOMACE_LAMMPS_LIBRARY=<turbomace build>/libturbomace_lammps.so
#   cmake --build build/lammps
#
# LAMMPS_HEADER_DIR is the src directory of the LAMMPS version the plugin runs in (it needs lammpsplugin.h,
# version.h and the core headers; scripts/lammps/fetch_headers.sh gets them for a release tag). The plugin
# links the requested library, which reads .tmace files natively. Use the separate libturbomace_lammps_hip.so
# for explicit HIP selection. The CPU/CUDA/Metal C table in cpp/include/turbomace/lammps_api.h stays at v13.
# No Python is needed at run time.
#
# For KOKKOS HIP, use the LAMMPS build's hipcc, TURBOMACE_KOKKOS=ON and LAMMPS_BUILD_DIR.
# For KOKKOS CUDA, configure with the LAMMPS build's nvcc_wrapper as the C++ compiler and
#   -DTURBOMACE_KOKKOS=ON -DLAMMPS_BUILD_DIR=<the LAMMPS cmake build directory> -DKokkos_ARCH=sm_80
# The plugin then compiles against that build's KOKKOS configuration and resolves Kokkos from the lmp binary.
cmake_minimum_required(VERSION 3.16)
project(turbomace_lammps LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LAMMPS_HEADER_DIR "" CACHE PATH "LAMMPS src directory matching the LAMMPS build")
if(NOT EXISTS "${LAMMPS_HEADER_DIR}/pair.h" OR NOT EXISTS "${LAMMPS_HEADER_DIR}/lammpsplugin.h")
  message(FATAL_ERROR "set LAMMPS_HEADER_DIR to a LAMMPS src directory (with lammpsplugin.h)")
endif()
set(TURBOMACE_LAMMPS_LIBRARY "" CACHE FILEPATH "libturbomace_lammps.so (.dylib on macOS) from the TurboMACE build")
if(NOT EXISTS "${TURBOMACE_LAMMPS_LIBRARY}")
  message(FATAL_ERROR "set TURBOMACE_LAMMPS_LIBRARY to libturbomace_lammps.so (.dylib on macOS) in the TurboMACE "
                      "build directory")
endif()
find_package(MPI REQUIRED COMPONENTS CXX)

option(TURBOMACE_KOKKOS "Also build pair_style turbomace/kk (needs a KOKKOS LAMMPS build)" OFF)
set(TM_SOURCES turbomaceplugin.cpp pair_turbomace.cpp compute_turbomace_timing.cpp)
if(TURBOMACE_KOKKOS)
  list(APPEND TM_SOURCES pair_turbomace_kokkos.cpp)
endif()
add_library(turbomaceplugin MODULE ${TM_SOURCES})
target_include_directories(turbomaceplugin PRIVATE ${LAMMPS_HEADER_DIR}
                           ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/include)
# must match the LAMMPS build (the default; -DLAMMPS_BIGBIG builds need it here too)
set(LAMMPS_SIZES "LAMMPS_SMALLBIG" CACHE STRING "LAMMPS integer sizes of the LAMMPS build")
target_compile_definitions(turbomaceplugin PRIVATE ${LAMMPS_SIZES})
target_link_libraries(turbomaceplugin PRIVATE MPI::MPI_CXX ${TURBOMACE_LAMMPS_LIBRARY})
find_package(OpenMP COMPONENTS CXX)  # optional: a CPU run chooses its pairs with all threads
if(OpenMP_CXX_FOUND AND NOT TURBOMACE_KOKKOS)
  target_link_libraries(turbomaceplugin PRIVATE OpenMP::OpenMP_CXX)
endif()
get_filename_component(TM_LIB_DIR "${TURBOMACE_LAMMPS_LIBRARY}" DIRECTORY)
set_target_properties(turbomaceplugin PROPERTIES PREFIX "" SUFFIX ".so" BUILD_RPATH "${TM_LIB_DIR}"
                      INSTALL_RPATH "${TM_LIB_DIR}")
if(APPLE)  # the LAMMPS symbols resolve from the lmp binary when the plugin is loaded
  target_link_options(turbomaceplugin PRIVATE "LINKER:-undefined,dynamic_lookup")
endif()

if(TURBOMACE_KOKKOS)
  set(LAMMPS_BUILD_DIR "" CACHE PATH "the KOKKOS LAMMPS cmake build directory (styles/, lib/kokkos/)")
  if(NOT EXISTS "${LAMMPS_BUILD_DIR}/lib/kokkos/KokkosCore_config.h")
    message(FATAL_ERROR "set LAMMPS_BUILD_DIR to the KOKKOS LAMMPS build directory")
  endif()
  set(KK_SRC ${LAMMPS_HEADER_DIR}/../lib/kokkos)
  set(KK_BLD ${LAMMPS_BUILD_DIR}/lib/kokkos)
  target_include_directories(turbomaceplugin PRIVATE ${LAMMPS_HEADER_DIR}/KOKKOS ${LAMMPS_BUILD_DIR}/styles
    ${KK_BLD} ${KK_BLD}/core/src ${KK_BLD}/containers/src ${KK_BLD}/algorithms/src ${KK_BLD}/simd/src
    ${KK_SRC}/core/src ${KK_SRC}/containers/src ${KK_SRC}/algorithms/src ${KK_SRC}/simd/src
    ${KK_SRC}/tpls/desul/include ${KK_SRC}/tpls/mdspan/include)
  # the KOKKOS package's definitions in the LAMMPS build (double precision, GPU, legacy layout)
  set(TURBOMACE_KOKKOS_DEFINES "LMP_KOKKOS;LMP_KOKKOS_GPU;LMP_KOKKOS_DOUBLE_DOUBLE;LMP_KOKKOS_LAYOUT_LEGACY;KOKKOS_DEPENDENCE"
      CACHE STRING "definitions the LAMMPS KOKKOS build compiles with")
  set_target_properties(turbomaceplugin PROPERTIES CXX_STANDARD 20)
  # Read the actual execution space from the LAMMPS build. A CUDA compiler
  # and an AMD pointer must never meet at the C API boundary.
  file(STRINGS "${KK_BLD}/KokkosCore_config.h" KK_HIP REGEX "^#define KOKKOS_ENABLE_HIP( |$)")
  file(STRINGS "${KK_BLD}/KokkosCore_config.h" KK_CUDA REGEX "^#define KOKKOS_ENABLE_CUDA( |$)")
  if(KK_HIP)
    file(STRINGS "${KK_BLD}/KokkosCore_config.h" KK_AMD REGEX "^#define KOKKOS_ARCH_AMD_GPU ")
    if(NOT KK_AMD MATCHES "(gfx[0-9a-f]+)")
      message(FATAL_ERROR "The Kokkos HIP build must specify an AMD architecture")
    endif()
    set(KK_GFX "${CMAKE_MATCH_1}")
    load_cache("${LAMMPS_BUILD_DIR}" READ_WITH_PREFIX LMP_ KOKKOS_LAYOUT KOKKOS_PREC)
    string(TOUPPER "${LMP_KOKKOS_LAYOUT}" KK_LAYOUT)
    string(TOUPPER "${LMP_KOKKOS_PREC}" KK_PREC)
    if(NOT KK_PREC STREQUAL "DOUBLE" OR NOT KK_LAYOUT MATCHES "^(DEFAULT|LEGACY)$")
      message(FATAL_ERROR "Use a double precision LAMMPS HIP build with KOKKOS_LAYOUT=default or legacy")
    endif()
    list(REMOVE_ITEM TURBOMACE_KOKKOS_DEFINES LMP_KOKKOS_LAYOUT_LEGACY LMP_KOKKOS_LAYOUT_DEFAULT)
    list(APPEND TURBOMACE_KOKKOS_DEFINES LMP_KOKKOS_LAYOUT_${KK_LAYOUT})
    message(STATUS "TurboMACE Kokkos HIP device target: ${KK_GFX}")
    target_compile_definitions(turbomaceplugin PRIVATE TM_KOKKOS_HIP)
    target_compile_options(turbomaceplugin PRIVATE -x hip --offload-arch=${KK_GFX})
    target_link_options(turbomaceplugin PRIVATE --offload-arch=${KK_GFX})
  elseif(KK_CUDA)
    set(Kokkos_ARCH "sm_80" CACHE STRING "CUDA architecture of the LAMMPS KOKKOS build")
    target_compile_options(turbomaceplugin PRIVATE -extended-lambda -arch=${Kokkos_ARCH}
                           -Xcudafe --diag_suppress=unrecognized_pragma,--diag_suppress=128,--diag_suppress=186)
  else()
    message(FATAL_ERROR "turbomace/kk requires a CUDA or HIP execution space in the LAMMPS Kokkos build")
  endif()
  target_compile_definitions(turbomaceplugin PRIVATE TM_LAMMPS_KOKKOS ${TURBOMACE_KOKKOS_DEFINES})
endif()
