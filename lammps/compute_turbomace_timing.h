/* compute ID group turbomace/timing (#669): where the time of pair_style turbomace (or turbomace/kk, also as a
   sub-style of pair_style hybrid) goes, as a global vector for thermo_style and fix ave/time.

   Milliseconds per pair call, averaged over the pair calls since the compute was last evaluated (from the start of
   the run the first time): 1 total, 2 graph (edges and halo from the neighbour lists, the engine's graph), 3 h2d
   (copies into the engine), 4 forward (energies), 5 backward (forces, virial), 6 d2h (copies out of the engine),
   7 comm_forward (halo exchange of layer inputs), 8 comm_reverse (of their gradients), 9 other (the rest of the pair
   call: total minus 2-8). Then 10 imbalance (the largest rank's total over the mean of the ranks' totals), 11 the
   number of pair calls averaged, 12 the rank whose breakdown 1-9 is reported: the slowest one (largest total), so
   1-9 add up and show the rank the others wait for. Intensive. While no pair call has happened since the last
   evaluation the values stay as they were (zero at first).

   Costs nothing while it is not defined; while it is, the pair style synchronises the GPU at each stage boundary
   (CUDA, KOKKOS fences), which slows the run a little. The group is ignored. */
#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(turbomace/timing,ComputeTurboMACETiming);
// clang-format on
#else

#ifndef LMP_COMPUTE_TURBOMACE_TIMING_H
#define LMP_COMPUTE_TURBOMACE_TIMING_H

#include "compute.h"

namespace LAMMPS_NS {

class ComputeTurboMACETiming : public Compute {
 public:
  ComputeTurboMACETiming(class LAMMPS *, int, char **);
  ~ComputeTurboMACETiming() override;
  void init() override;
  void compute_vector() override;

  enum { kTotal, kGraph, kH2D, kForward, kBackward, kD2H, kCommFwd, kCommRev, kOther, kImbalance, kCalls, kRank,
         kSize };

 private:
  class PairTurboMACE *find_pair(bool required) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
