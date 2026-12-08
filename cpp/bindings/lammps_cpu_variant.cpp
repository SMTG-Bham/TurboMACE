// The table of an ISA variant of the CPU engines (#513): libturbomace_lammps_v3.so / _v4.so, built from
// lammps_cpu.cpp and the CPU engine sources with -march=x86-64-v3 / -v4 and hidden symbols; see TmCpuTable in
// lammps_cpu.hpp. The only exported function.
#include "lammps_cpu.hpp"
#include "turbomace_build_info.h"

// Build provenance (#556), read from the file by turbomace_doctor as in the library itself; without it every
// Linux build's `turbomace doctor` warned "no build provenance in libturbomace_lammps_v3.so, ..._v4.so".
extern "C" __attribute__((visibility("default"), used)) const char tm_lammps_variant_build_info_marker[] =
    "TURBOMACE_BUILD_INFO_BEGIN" TM_BUILD_INFO_JSON "TURBOMACE_BUILD_INFO_END";

extern "C" __attribute__((visibility("default"))) const TmCpuTable* turbomace_lammps_cpu_table(void) {
  static const TmCpuTable t = TM_CPU_TABLE_INIT;
  return &t;
}
