#pragma once
// Fixed internal coordinates (turbomace.constraints.FixInternals, and FixBondLengths for larger groups of
// bonds): SHAKE and RATTLE for the groups of connected constraints of a batch, in one loop on the CPU (internals_host)
// and one kernel on CUDA (internals_cuda). The arithmetic of a group is in math/internal_group.hpp. All addresses are in
// the memory of the device that reads them.
//
// A constraint holds a sum of terms coef * q at its target, with q a bond length (2 atoms), an angle (3) or a dihedral
// angle (4). A "key" is an atom of a constraint: its gradient is the sum over the constraint's terms. The constraints of
// a group follow one another by colour, where those of one colour share no atom. The keys follow their constraints.
#include <cstdint>

#include "turbomace/bonds.hpp"

namespace turbomace {

struct InternalArgs {
  int64_t n_groups = 0;
  int64_t n_keys = 0;
  int64_t maxiter = 0;       // sweeps over a group whose direct solve fails or that is too large for it
  double tolerance = 0.0;    // on the residuals over their unit, and on the rates relative to gradient and speed
  uintptr_t group_con = 0;   // int64[n_groups + 1], first constraint of each group
  uintptr_t group_row = 0;   // int64[n_groups + 1], first of its atoms in row_atom
  uintptr_t system = 0;      // int64[n_groups]
  uintptr_t colour = 0;      // int64[n_constraints]
  uintptr_t target = 0;      // double[n_constraints]
  uintptr_t period = 0;      // double[n_constraints], 0 for a coordinate without one
  uintptr_t unit = 0;        // double[n_constraints]
  uintptr_t con_term = 0;    // int64[n_constraints + 1], first term of each constraint
  uintptr_t con_key = 0;     // int64[n_constraints + 1], first key of each constraint
  uintptr_t term_atoms = 0;  // int64[n_terms], 2, 3 or 4
  uintptr_t term_key = 0;    // int64[n_terms, 4], the keys of its atoms
  uintptr_t term_image = 0;  // double[n_terms, 4, 3]
  uintptr_t term_coef = 0;   // double[n_terms]
  uintptr_t key_con = 0;     // int64[n_keys]
  uintptr_t key_atom = 0;    // int64[n_keys]
  uintptr_t key_row = 0;     // int64[n_keys], the atom's place in row_atom
  uintptr_t row_atom = 0;    // int64[n_rows], the atoms of all groups
  uintptr_t row_first = 0;   // int64[n_rows + 1], first entry of each atom in row_key
  uintptr_t row_key = 0;     // int64[n_keys], the keys by atom
  uintptr_t weight = 0;      // double[n_atoms], the metric (inverse masses in MD), 0 for a fixed atom
  uintptr_t cell = 0;        // double[n_systems, 3, 3]
  uintptr_t work = 0;        // double[6 * n_keys + 3 * n_rows]
  uintptr_t missed = 0;      // CUDA: double[1], set to the residual of a group that misses the tolerance
};

// Correct u in place (BondField). internals_host returns the largest residual of the groups that miss the tolerance, or 0.
double internals_host(const InternalArgs& a, BondField field, uintptr_t x, uintptr_t u, double h);
void internals_cuda(const InternalArgs& a, BondField field, uintptr_t x, uintptr_t u, double h, uintptr_t stream);

}  // namespace turbomace
