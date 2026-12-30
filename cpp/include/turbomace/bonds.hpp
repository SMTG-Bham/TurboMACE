#pragma once
// Fixed bond lengths (turbomace.constraints.FixBondLengths): SHAKE and RATTLE for the groups of up to eight connected
// bonds of a batch, in one loop on the CPU (bonds_host) and one kernel on CUDA (bonds_cuda). The arithmetic of a group is
// in math/bond_group.hpp. All addresses are in the memory of the device that reads them.
#include <cstdint>

namespace turbomace {

struct BondArgs {
  int64_t n_groups = 0;
  int64_t maxiter = 0;     // sweeps over a group whose direct solve fails
  double tolerance = 0.0;  // relative, on the lengths and on r.v / (|r| |v|)
  uintptr_t first = 0;     // int64[n_groups + 1], first bond of each group
  uintptr_t pair = 0;      // int64[n_bonds, 2], the atoms i and j of r = x_i - x_j + image . cell
  uintptr_t image = 0;     // double[n_bonds, 3]
  uintptr_t d2 = 0;        // double[n_bonds], squared lengths
  uintptr_t system = 0;    // int64[n_bonds]
  uintptr_t weight = 0;    // double[n_atoms], the metric (inverse masses in MD), 0 for a fixed atom
  uintptr_t cell = 0;      // double[n_systems, 3, 3]
  uintptr_t missed = 0;    // CUDA: double[1], set to the residual of a group that misses the tolerance
};

// What u holds and how it is corrected, along the bonds r of the positions x and to the metric.
enum class BondField : int32_t {
  positions = 0,   // moved from x: put on the lengths
  drift = 1,       // velocities: x + h u is put on the lengths
  velocities = 2,  // the parts along the bonds are removed
  forces = 3,      // the same for u / m
};

// Correct u in place. bonds_host returns the largest residual of the groups that miss the tolerance, or 0.
double bonds_host(const BondArgs& a, BondField field, uintptr_t x, uintptr_t u, double h);
void bonds_cuda(const BondArgs& a, BondField field, uintptr_t x, uintptr_t u, double h, uintptr_t stream);

}  // namespace turbomace
