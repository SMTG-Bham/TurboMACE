# LAMMPS plugin for TurboMACE: builds turbomaceplugin.so, loaded with `plugin load turbomaceplugin.so`.
#
#   cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=<lammps>/src \
#         -DTURBOMACE_LAMMPS_LIBRARY=<turbomace build>/libturbomace_lammps.so
#   cmake --build build/lammps
#
# LAMMPS_HEADER_DIR is the src directory of the LAMMPS version the plugin runs in (it needs lammpsplugin.h,
# version.h and the core headers; scripts/lammps/fetch_headers.sh gets them for a release tag). The plugin
# links libturbomace_lammps.so (built with TurboMACE; CPU engines always, the CUDA engine with the CUDA backend,
# or the separate libturbomace_lammps_hip.so for explicit HIP selection,
# the Metal engine on macOS, where it is libturbomace_lammps.dylib), which reads .tmace files natively and runs
# the engine through the C table in cpp/include/turbomace/lammps_api.h: no Python at run time.
#
# KOKKOS variant (turbomace/kk): configure with the LAMMPS build's nvcc_wrapper as the C++ compiler and
#   -DTURBOMACE_KOKKOS=ON -DLAMMPS_BUILD_DIR=<the LAMMPS cmake build directory> -DKokkos_ARCH=sm_80
# The plugin then compiles against that build's KOKKOS configuration and resolves Kokkos from the lmp binary.
cmake_minimum_required(VERSION 3.16)
project(turbomace_lammps LANGUAGES CXX)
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
get_filename_component(TM_LIB_DIR "${TURBOMACE_LAMMPS_LIBRARY}" DIRECTORY)
set_target_properties(turbomaceplugin PROPERTIES PREFIX "" SUFFIX ".so" BUILD_RPATH "${TM_LIB_DIR}"
                      INSTALL_RPATH "${TM_LIB_DIR}")
if(APPLE)  # the LAMMPS symbols resolve from the lmp binary when the plugin is loaded
  target_link_options(turbomaceplugin PRIVATE "LINKER:-undefined,dynamic_lookup")
endif()

if(TURBOMACE_KOKKOS)
  set(LAMMPS_BUILD_DIR "" CACHE PATH "the KOKKOS LAMMPS cmake build directory (styles/, lib/kokkos/)")
  set(Kokkos_ARCH "sm_80" CACHE STRING "CUDA architecture of the LAMMPS KOKKOS build")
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
  target_compile_definitions(turbomaceplugin PRIVATE TM_LAMMPS_KOKKOS ${TURBOMACE_KOKKOS_DEFINES})
  set_target_properties(turbomaceplugin PROPERTIES CXX_STANDARD 20)
  target_compile_options(turbomaceplugin PRIVATE -extended-lambda -arch=${Kokkos_ARCH}
                         -Xcudafe --diag_suppress=unrecognized_pragma,--diag_suppress=128,--diag_suppress=186)
endif()
