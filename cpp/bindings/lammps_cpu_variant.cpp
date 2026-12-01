// The table of an ISA variant of the CPU engines (#513): libturbomace_lammps_v3.so / _v4.so, built from
// lammps_cpu.cpp and the CPU engine sources with -march=x86-64-v3 / -v4 and hidden symbols; see TmCpuTable in
// lammps_cpu.hpp. The only exported symbol.
#include "lammps_cpu.hpp"

extern "C" __attribute__((visibility("default"))) const TmCpuTable* turbomace_lammps_cpu_table(void) {
  static const TmCpuTable t = TM_CPU_TABLE_INIT;
  return &t;
}
