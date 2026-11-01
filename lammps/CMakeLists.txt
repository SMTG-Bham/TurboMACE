# LAMMPS plugin for TurboMACE (#40): builds turbomaceplugin.so, loaded with `plugin load turbomaceplugin.so`.
#
#   cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=<lammps>/src
#   cmake --build build/lammps
#
# LAMMPS_HEADER_DIR is the src directory of the LAMMPS version the plugin runs in (it needs lammpsplugin.h,
# version.h and the core headers in src; scripts/lammps/fetch_headers.sh gets them for a release tag). The plugin
# does not link the engine: it loads the model through Python (turbomace must be importable at run time)
# and calls the engine through the C table in cpp/include/turbomace/lammps_api.h.
cmake_minimum_required(VERSION 3.16)
project(turbomace_lammps LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LAMMPS_HEADER_DIR "" CACHE PATH "LAMMPS src directory matching the LAMMPS build")
if(NOT EXISTS "${LAMMPS_HEADER_DIR}/pair.h" OR NOT EXISTS "${LAMMPS_HEADER_DIR}/lammpsplugin.h")
  message(FATAL_ERROR "set LAMMPS_HEADER_DIR to a LAMMPS src directory (with lammpsplugin.h)")
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(Python3 REQUIRED COMPONENTS Development.Embed)

add_library(turbomaceplugin MODULE turbomaceplugin.cpp pair_turbomace.cpp)
target_include_directories(turbomaceplugin PRIVATE ${LAMMPS_HEADER_DIR}
                           ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/include)
# must match the LAMMPS build (the default; -DLAMMPS_BIGBIG builds need it here too)
set(LAMMPS_SIZES "LAMMPS_SMALLBIG" CACHE STRING "LAMMPS integer sizes of the LAMMPS build")
target_compile_definitions(turbomaceplugin PRIVATE ${LAMMPS_SIZES})
target_link_libraries(turbomaceplugin PRIVATE MPI::MPI_CXX Python3::Python)
set_target_properties(turbomaceplugin PROPERTIES PREFIX "" SUFFIX ".so")
