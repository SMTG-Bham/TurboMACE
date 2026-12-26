#pragma once

// Use the same probe and discovery code in the host, resident and LAMMPS
// boundary tests. The stand-in only checks the selected device and errors.
#define __global__
#define TM_HIP_TARGETS "gfx90a,gfx1100"
#include "hip_runtime.hip"
#undef TM_HIP_TARGETS
#undef __global__
